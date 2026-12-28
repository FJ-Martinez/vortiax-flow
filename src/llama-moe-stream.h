#pragma once

#include "llama-mmap.h"

#include "ggml-cpp.h"

#include <atomic>
#include <cstdarg>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <map>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

// SSD streaming of MoE routed expert weights
//
// Streamed layers do not materialize their ffn_*_exps tensors; instead each weight gets a
// device-side cache tensor of n_slots expert slabs, filled on demand from the GGUF file by an
// id-remapping custom op that runs on the CPU right after the router top-k. The remap only
// changes which cache slot an expert id resolves to - it never changes which experts the router
// selected, so streaming affects latency, not outputs.
//
// Missing experts are loaded by a pool of I/O threads while the remap op waits; eviction is by
// decaying route hotness with an LRU tiebreak. Reads are buffered by default, or O_DIRECT with
// LLAMA_MOE_STREAM_DIRECT=1 (bypasses the page cache; recommended when the model far exceeds RAM).
//
// note: multiple contexts decoding the same streamed model concurrently are not supported -
// one context can evict slots referenced by the other's in-flight graph.

// learned predictors stored inside the GGUF (tensors vx.pred.<kind>, raw bytes): file, offset and size by kind ("n2", "n3",
//   "reuse", ...), filled by the model loader while it reads the tensor list, before the manager is created. A predictor
//   file variable set to "model" reads from here (the CPU staircase maps its files; the GPU ones go through pred_fopen).
struct llama_moe_pred_blob_ref { std::string path; size_t offset = 0; size_t size = 0; };
std::map<std::string, llama_moe_pred_blob_ref> & llama_moe_pred_blob_registry();

struct llama_moe_stream;
struct llama_moe_stream_stats;

enum llama_moe_stream_slot_state : uint8_t {
    LLAMA_MOE_STREAM_SLOT_EMPTY    = 0,
    LLAMA_MOE_STREAM_SLOT_LOADING  = 1, // reserved, load queued or in flight
    LLAMA_MOE_STREAM_SLOT_RESIDENT = 2,
};

// one streamed weight tensor (gate/up/down or fused gate_up) of one layer
struct llama_moe_stream_weight {
    ggml_tensor * cache = nullptr; // cache tensor {ne0, ne1, n_slots}
    ggml_tensor * full  = nullptr; // whole-layer prefill (VX_PF_FULL): {ne0, ne1, n_expert} in the staging buffer of the layer's parity

    uint16_t file_idx  = 0; // GGUF split file index
    size_t   offs      = 0; // file offset of the full exps tensor data
    size_t   nb_expert = 0; // bytes per expert slab
};

struct llama_moe_stream_layer;

// userdata of one wave's custom ops (multi-pass prefill): identifies which pass this is
struct llama_moe_stream_wave {
    llama_moe_stream_layer * sl   = nullptr;
    int32_t                  wave = -1;
};

// per-layer streaming state - also the userdata of the id-remapping custom op
struct llama_moe_stream_layer {
    llama_moe_stream * mgr = nullptr;

    // per-layer decode counters (single-token remaps only), guarded by mgr->mtx; see llama_moe_stream_layer_stats
    struct {
        int64_t calls = 0, hit = 0, miss = 0, late = 0, stall_us = 0, prefetch = 0, prefetch_used = 0;
        int64_t ahead_sum = 0, ahead_n = 0; // reads busy or queued when this layer starts waiting
        // diagnostics of the waits (see llama_moe_stream_layer_stats)
        int64_t late_queued = 0, late_age_us = 0, late_other_ahead = 0;
        int64_t miss_not_cand = 0, miss_low_p = 0, miss_pref_evicted = 0, miss_evicted_recent = 0;
        int64_t ghost = 0;   // misses whose expert was among this layer's last LLAMA_MOE_STREAM_GHOST evictions (slots it would save)
        int64_t stall_late_us = 0, stale_ahead_sum = 0, stale_ahead_n = 0;
        int64_t late_busy_demand = 0, late_busy_sure = 0, late_busy_low = 0; // reads in flight at each late
        // reads (parts) of this layer's experts: from reservation to the start of the read, and the read itself
        int64_t io_n = 0, io_start_us = 0, io_read_us = 0, io_demand_n = 0, io_demand_start_us = 0;
        int64_t a2_issued = 0, a2_used = 0, a2_late = 0; // two-layers-ahead prefetch of this layer
        int64_t promoted = 0; // queued doubtful loads made sure by a later pass (deadline queue)
        int64_t purged   = 0; // queued prefetches of farther passes dropped by a nearer one (LLAMA_MOE_STREAM_PURGE)
        int64_t dropped_passed = 0; // queued prefetches dropped when their layer was decided (LLAMA_MOE_STREAM_DROP_PASSED)
        // by pass (index = layers ahead, 1-3) and P at issue (0: P >= 0.5, 1: 0.15-0.5, 2: < 0.15)
        int64_t cls_issued[4][3] = {};
        int64_t cls_used[4][3]   = {};
        int64_t cls_purged[4][3] = {};
        int64_t cls_regret[4][3] = {}; // purged and then selected by the router in the same token
    } lst;

    int32_t  il       = -1;
    uint32_t n_expert = 0;
    uint32_t n_slots  = 0;
    // dynamic cache (LLAMA_MOE_STREAM_DYN, 2026-11-17): slots [n_base, n_total) are extra slots that hold experts only
    //   while no graph uses the compute-buffer chunks living in their memory (prefill); n_slots is n_total then and
    //   n_base while suspended. The graph sizes its prefill waves with n_base, the capacity that is always there.
    uint32_t n_base   = 0;
    uint32_t n_total  = 0;
    std::vector<uint8_t> slot_writing; // [n_total] reads writing into the slot right now (guarded by mgr->mtx)
    // full layer with expert e in slot e and every expert resident (llama_moe_stream_fix_full_layers): in decode and small
    //   batches the expert GEMMs read the router ids directly and the GPU does not wait for the host op (2026-11-12)
    bool     static_ids = false;
    // draft step of an MTP layer (VX_MTP_DRAFT_READ_K = m, 0 = off): only its m best experts are read and waited for; the others count
    //   if they are already in the cache and read as -1 (zeros) if not, without taking a slot or the disk
    uint32_t draft_read_k = 0;
    // the exact list of the coming stop is known (llama_moe_stream_prefetch_exact ran, cleared at the stop): a guess for this layer that
    //   comes later, from the pass thread (defer_passes), would only read what is not needed
    bool     exact_known = false;
    bool     nowait = false; // draft step of an MTP layer (VX_MTP_DRAFT_NOWAIT): the stop does not wait, missing experts read as -1 (zeros)
    bool     pf_borrowed = false; // its decode cache memory is lent to the whole-layer prefill staging (VX_PF_FULL)

    std::vector<llama_moe_stream_weight> weights; // 2 (fused gate_up + down) or 3 entries

    // residency state, guarded by mgr->mtx
    std::vector<int32_t>                 slot_expert;   // [n_slots] expert id or -1
    std::vector<uint8_t>                 slot_state;    // [n_slots] llama_moe_stream_slot_state
    std::vector<uint8_t>                 slot_claimed;  // [n_slots] a worker owns the load
    // event log (LLAMA_MOE_STREAM_EVLOG): who asked for the slot (0 demand, 1 one-layer-ahead, 2 two-layers-ahead)
    //   and when its read started / finished
    std::vector<uint8_t>                 slot_origin;
    std::vector<float>                   pass_p;       // [n_expert] P of the latest pass that had it as a candidate
    std::vector<int64_t>                 pass_step;    // [n_expert] step of that pass
    std::vector<float>                   slot_issue_p; // [n_slots] P(selected) when the prefetch was issued
    std::vector<int64_t>                 purge_step;   // [n_expert] step of its last purge
    std::vector<uint8_t>                 purge_o, purge_c; // [n_expert] pass and class of that purge
    std::vector<int64_t>                 slot_start_us;
    std::vector<int64_t>                 slot_done_us;
    std::vector<uint8_t>                 slot_parts_left; // [n_slots] weights still being read (split loads)
    std::vector<uint64_t>                slot_gen;      // [n_slots] reservation generation
    std::vector<int64_t>                 slot_last_use; // [n_slots] LRU stamps
    std::unordered_map<int32_t, int32_t> expert_slot;   // RESIDENT and LOADING entries

    std::vector<uint32_t> route_hotness; // [n_expert] decayed selection counts, for eviction
    std::vector<uint8_t>  slot_prefetched; // [n_slots] loaded ahead by a prediction, not yet selected
    std::vector<uint8_t>  seen;          // [n_expert] for cold-miss attribution
    // diagnostics: when each slot's load was reserved, when each expert was last evicted (layer step) and
    //   whether it was then a prefetch not yet used, and the last prediction made for this layer
    std::vector<int64_t> slot_issue_us;     // [n_slots]
    std::vector<int64_t> evict_step;        // [n_expert]
    std::vector<int64_t> evict_seq;         // [n_expert] value of n_evict when it was last evicted
    int64_t              n_evict = 0;       // evictions so far in this layer
    // log P that each expert is used in this layer in the NEXT token, written by the previous layer's stop
    //   (LLAMA_MOE_PRED_REUSE_FILE) for this token's demand-miss evictions; valid while reuse_tok is the manager's decode_tok
    std::vector<float>   reuse_lp;          // [n_expert]
    int64_t              reuse_tok = -1;
    std::vector<uint8_t> evict_was_pref;    // [n_expert]
    std::vector<int32_t> last_cand_e;
    std::vector<float>   last_cand_p;
    int64_t              last_cand_step = -1;
    int64_t use_counter = 0;

    // ranking quality of each prediction kind (LLAMA_MOE_PRED_RECALL, diagnostics): the latest prediction of each kind
    //   for this layer's next decode remap (sorted by score) and, at that remap, how many selected experts it ranked in
    //   its top n_used / top 2*n_used
    int32_t rc_ids[5][32];
    int32_t rc_n[5]     = {0, 0, 0, 0, 0};
    int64_t rc_top1[5]  = {0, 0, 0, 0, 0};
    int64_t rc_top2[5]  = {0, 0, 0, 0, 0};
    int64_t rc_sel[5]   = {0, 0, 0, 0, 0};
    int64_t rc_count[5] = {0, 0, 0, 0, 0};

    // probabilistic prefetch: remap steps on this layer and the step each expert was last selected
    int64_t              step = 0;
    std::vector<int64_t> last_use_step; // [n_expert]
    std::vector<float>   prob_val;      // scratch: value of keeping each slot

    // scratch for the remap callback
    std::vector<int32_t> uniq;
    std::vector<uint8_t> touched;
    std::vector<uint8_t> keep;         // [n_slots] slots the current call must not evict
    std::vector<int32_t> demand_slots; // slots the current call waits on


    // wave plan for multi-pass prefill (guarded by mgr->mtx): the touched experts are split into
    // plan_n_waves passes of at most plan_capacity experts each, run one pass at a time
    uint32_t plan_capacity  = 0;  // experts per wave, set at graph build
    uint32_t plan_n_waves   = 0;  // waves of the current call
    // per-layer prefill counters (waves of multi-token batches, 2026-11-26): calls, distinct experts, waves, hits, misses, wait
    int64_t pf_calls = 0, pf_uniq = 0, pf_waves = 0, pf_hit = 0, pf_miss = 0, pf_stall_us = 0, pf_pred = 0;
    int32_t  plan_next_wave = -1; // wave expected to run next (ordering guard)
    std::vector<uint8_t> expert_wave; // [n_expert] wave each touched expert belongs to, 0xff = untouched
    std::vector<int32_t> plan_pool;   // resident slots the masked-out pairs of this wave park on
    std::vector<int32_t> pool_used;   // scratch: pool slots already used in the current token row

    std::vector<std::unique_ptr<llama_moe_stream_wave>> wave_ud; // stable per-wave op userdata

    // stable userdata for wave w (grows lazily); called at graph build time only
    llama_moe_stream_wave * wave_userdata(int32_t wave, uint32_t capacity);

    // whether the exps tensors passed to build_moe_ffn are this layer's cache tensors
    // (e.g. grovemoe evaluates a second, unstreamed expert group on the same layer index)
    bool matches(const ggml_tensor * gate, const ggml_tensor * up,
                 const ggml_tensor * down, const ggml_tensor * gate_up) const;
};

// one queued expert load
struct llama_moe_stream_work {
    llama_moe_stream_layer * sl = nullptr;

    int32_t  expert = -1;
    int32_t  slot   = -1;
    uint64_t gen    = 0; // stale unless it matches slot_gen[slot]
    int32_t  part   = -1; // -1: whole expert (all weights); >= 0: only weights[part] (split load)
    bool     low    = false; // doubtful prefetch (P below prio_hi): read only when the disk has room
};

// a prefetch-only stop at the end of a dense layer (lfm2moe layers 0-1 have no experts, so the
//   prediction computed there for the next layers had no host op to consume it and layer 2 got no prefetch at all)
struct llama_moe_stream;
// next_streamed: row r of the stop goes to the (r+1)-th STREAMED layer after il instead of layer il+1+r (nemotron_h, where
//   Mamba and attention layers without experts lie between the MoE layers)
struct llama_moe_stream_dense_stop { llama_moe_stream * mgr; int32_t il; bool next_streamed = false; };

struct llama_moe_stream {
    uint32_t n_slots      = 0; // expert cache slots per streamed layer
    int32_t  n_io_threads = 0;
    int32_t  n_busy       = 0; // I/O workers reading right now (guarded by mtx)
    int32_t  n_busy_demand = 0, n_busy_low = 0; // of those, demand loads and doubtful prefetches
    // LLAMA_MOE_STREAM_PRIO_HI = probability from which a prefetch is "sure" (0 = off: one FIFO as before).
    //   Sure prefetches go ahead of doubtful ones in the queue, and at most LLAMA_MOE_STREAM_PRIO_LOW_MAX reads
    //   (parts) of doubtful ones run at once, so they do not take the disk's bandwidth from what this token needs.
    float    prio_hi      = 0.5f;
    std::atomic<uint64_t> work_epoch{0};  // bumped on every queued work notification
    int32_t  prio_low_max = 3;
    // The doubtful cap counts parts and an expert is 3 parts, so prio_low_max = 3 reads one doubtful expert at a time.
    //   LLAMA_MOE_STREAM_PF_ACTIVE: reads of prefetches at once, sure or doubtful (the other I/O threads stay free for
    //   demand loads). Only the timing of the reads changes, never what is read or computed.
    int32_t  pf_active_max = 0;
    bool     slot_limits   = false; // set: every finished read wakes the workers to re-check
    // LLAMA_MOE_STREAM_EVICT_REUSE=1: the demand-miss victim is the resident least likely to be used again (learned offline:
    //   0.803·log1p(heat) − 0.350·log1p(tokens since last use) + 0.871·used in the previous token) instead of the coldest by
    //   heat with recency as tiebreak
    bool     evict_reuse = true;

    // per-layer cache sizes (LLAMA_MOE_STREAM_LAYER_WEIGHTS); [il] = slots, 0 = n_slots. Early layers are
    //   the worst predicted (layer 0 has no previous layer), so they get more slots for the same total bytes
    std::vector<uint32_t> layer_slots;
    uint32_t slots_for(int32_t il) const {
        return il >= 0 && (size_t) il < layer_slots.size() && layer_slots[il] > 0 ? layer_slots[il] : n_slots;
    }
    uint32_t min_slots() const {
        uint32_t m = n_slots;
        for (uint32_t s : layer_slots) { if (s > 0) m = std::min(m, s); }
        return m;
    }

    std::vector<std::unique_ptr<llama_moe_stream_layer>> layers; // [n_layer], null = not streamed
    uint32_t n_layer_trunk = 0; // trunk layers (excludes MTP / nextn layers): whole-layer prefill stops here

    // dynamic cache (LLAMA_MOE_STREAM_DYN="il:extra,..."; 2026-11-17): each listed layer gets `extra` slots on top of its
    //   size. The compute buffer of the first context that asks for it is split in chunks (ggml_gallocr_set_chunk_hook):
    //   the first is a buffer of its own (decode fits in it) and the others live in the extra slots of the listed layers
    //   (one chunk per weight tensor tail, so tails must hold the largest prefill tensor). Before a graph that uses them
    //   runs, the extra slots are emptied (dyn_suspend); the next graph that does not gives them back (dyn_resume).
    //   Memory: the same as the base cache plus a decode-sized compute buffer, with more slots in decode.
    std::vector<uint32_t> dyn_extra; // [n_layer]
    struct dyn_tail { ggml_tensor * cache; size_t offs; size_t size; };
    std::vector<dyn_tail> dyn_tails;
    bool     dyn_claimed   = false; // a context already put its compute buffer here
    bool     dyn_suspended = false; // guarded by mtx
    bool     dyn_log       = false;
    int32_t  dyn_chunks    = 0;     // chunks handed out to the compute buffer
    int64_t  dyn_n_suspend = 0, dyn_n_evicted = 0, dyn_t_wait_us = 0;
    uint32_t dyn_extra_for(int32_t il) const {
        return il >= 0 && (size_t) il < dyn_extra.size() ? dyn_extra[il] : 0;
    }
    bool dyn_enabled() const { return !dyn_tails.empty(); }
    size_t dyn_chunk_size() const; // largest chunk every tail can hold
    ggml_backend_buffer_type_t dyn_buft() const;
    ggml_backend_buffer_t dyn_alloc_chunk(int chunk, size_t size);
    void dyn_build_tails();
    void dyn_suspend();
    void dyn_resume();
    void dyn_disable(); // the compute buffer could not use the extra slots: keep them empty for good

    llama_moe_stream(uint32_t n_layer, uint32_t n_slots, int32_t n_io_threads, bool direct);
    ~llama_moe_stream();

    std::vector<std::unique_ptr<llama_moe_stream_dense_stop>> dense_stops;
    llama_moe_stream_dense_stop * dense_stop_for(int32_t il) {
        for (auto & d : dense_stops) { if (d->il == il) { return d.get(); } }
        dense_stops.emplace_back(new llama_moe_stream_dense_stop{ this, il });
        return dense_stops.back().get();
    }

    llama_moe_stream_layer * layer(int32_t il) const {
        if (il < 0 || (size_t) il >= layers.size()) { return nullptr; }
        if (!layers[il] && (size_t) il < alias.size() && alias[il] >= 0) { return layers[alias[il]].get(); }
        return layers[il].get();
    }

    // looped layers (inkling2_loop): a repeated pass il reads the experts of its physical layer alias[il], so all
    //   passes share that layer's cache (-1 = own layer)
    std::vector<int32_t> alias;
    // looped layers: physical layer of each layer application in execution order (empty = il, il+1, ...), and the
    //   position of the current one, advanced by each stop (consecutive stops of one layer, prefill waves, stay)
    std::vector<int32_t> app_order;
    std::vector<int32_t> app_index; // [il] = position of layer slot il in app_order
    std::vector<int32_t> app_slot;  // [position] = its layer slot (the learned prediction routers are indexed by it)
    int32_t app_pos = -1;
    int32_t advance_app(int32_t il) {
        const int32_t n = (int32_t) app_order.size();
        if (n == 0) { return -1; }
        if (app_pos >= 0 && app_order[app_pos] == il) { return app_pos; }
        for (int32_t i = 1; i <= n; i++) {
            const int32_t j = (app_pos + i) % n;
            if (app_order[j] == il) { app_pos = j; return j; }
        }
        return -1;
    }
    // the layer k applications after layer il (at position pos of app_order when looped)
    // skip_gaps (2026-12-23, NemoChonk): the k-th STREAMED layer after il. Its graph predicts the next MoE block, which can be
    //   two layers away (blocks 6, 11, 16, ... have no experts); layer(il + 1) was null there and the n-1 pass was dropped
    bool skip_gaps = false;
    llama_moe_stream_layer * ahead(int32_t il, int32_t pos, int32_t k) const {
        if (skip_gaps && (app_order.empty() || pos < 0)) {
            for (int32_t j = il + 1; j < (int32_t) layers.size(); j++) {
                if (layer(j) != nullptr && --k == 0) { return layer(j); }
            }
            return nullptr;
        }
        if (app_order.empty() || pos < 0) { return layer(il + k); }
        const int32_t j = pos + k;
        return j < (int32_t) app_order.size() ? layer(app_order[j]) : nullptr;
    }

    // registers a streamed weight of layer il and returns its cache tensor
    ggml_tensor * create_cache_tensor(
            int32_t il, ggml_backend_buffer_type_t buft, const ggml_tensor * meta,
            uint16_t file_idx, size_t offs);

    // allocate the cache tensor buffers (after all create_cache_tensor calls)
    void alloc_bufs(bool no_alloc);

    // reopen the GGUF files for streaming reads
    void open_files(const std::vector<std::string> & paths);

    // A row table left on disk instead of mapped (qwen4exp PLE n-gram embeddings, tens of GB): every ubatch knows on
    //   the CPU which rows it needs, so only those are read with pread into a graph input (see read_rows). Same bytes,
    //   same get_rows as the mapped table; LLAMA_MOE_STREAM_DISK_ROWS=0 keeps the stock lazy mapping.
    struct row_table {
        bool      on       = false;
        ggml_type type     = GGML_TYPE_F32;
        int64_t   ne0      = 0; // row length
        int64_t   ne1      = 0; // rows
        size_t    row_size = 0; // bytes per row
        uint16_t  file_idx = 0;
        size_t    offs     = 0; // file offset of row 0
    } disk_rows;
    void register_disk_rows(const ggml_tensor * meta, uint16_t file_idx, size_t offs);
    // reads rows[0..n) of the table into dst (n*row_size bytes, row i at i*row_size); false on a read error
    bool read_disk_rows(const int32_t * rows, size_t n, uint8_t * dst);
    struct {
        std::atomic<int64_t> n_calls{0}, n_rows{0}, t_us{0};
    } disk_rows_stats;

    size_t size_bufs() const;

    void print_stats() const;

    bool warned_stale_remap = false; // a stale remap was already reported (see remap_impl)
    bool split_parts = true; // read an expert's weights (gate/up/down) on different workers in parallel
    bool use_direct_io = false; // O_DIRECT streaming reads (LLAMA_MOE_STREAM_DIRECT), no page cache

    llama_files files; // privately reopened GGUF files, same indices as the loader's

    size_t  max_nb_expert      = 0;
    int64_t hot_decay_interval = 0; // remap calls between route-hotness halvings (0 = no decay)

    std::vector<std::pair<ggml_backend_buffer_type_t, ggml_context_ptr>> ctxs; // one per buft
    std::vector<ggml_backend_buffer_ptr> bufs;

    // load pool (queue and all layer residency state guarded by mtx)
    mutable std::mutex      mtx;
    std::condition_variable cv_work; // queued work or shutdown
    std::condition_variable cv_done; // a load committed or failed

    std::deque<llama_moe_stream_work> q_demand;
    std::deque<llama_moe_stream_work> q_prefetch; // lower priority: workers take it only when q_demand is empty

    int32_t n_prefetch = 0; // next-layer experts to load ahead per token (0 = off)

    // router copies used ONLY by the next-layer prediction (LLAMA_MOE_PRED_ROUTER=f16 (default) | q8_0 |
    //   f32). The real routing keeps the f32 router, so the output never changes; the prediction just reads
    //   fewer bytes per token. [n_layer], null = use the model's router.
    std::vector<ggml_tensor *> pred_router;
    // routers of the TWO-layers-ahead prediction (only full-attention target layers; see ahead2_k)
    std::vector<ggml_tensor *> pred_router2;
    ggml_context_ptr           pred_router2_ctx;
    ggml_backend_buffer_ptr    pred_router2_buf;
    // LLAMA_MOE_STREAM_FUSED_PRED=1 - per SOURCE layer il, one matrix with the prediction router of il+1 (rows
    //   0..n_expert-1) and, when the two-ahead pass targets il+2, its router (rows n_expert..2*n_expert-1), each with the
    //   post-attention norm weight of its target folded in. The decode graph then runs rms_norm + one matmul per layer
    //   (instead of norm, matmul, softmax, top-k and gathers for each prediction) and the host op does softmax and top-k
    //   on the CPU. Same predictions up to rounding; the model output never depends on them
    bool fused_pred = true;
    // the prefill reads the n-1 rows of the fused matrix instead of the one-ahead copy (kolibri1, when every fused matrix
    //   holds only the n-1 rows and maybe the stacked reuse rows): same weights with the target's norm folded in, so the copy
    //   is freed at load. Set by the loader
    bool pred_n1_from_fused = false;
    // the n-1 rows (the first n_expert) of the fused prediction matrix of layer il, as a view of the weights, when the
    //   one-ahead copy was freed (pred_n1_from_fused); nullptr otherwise. The prefill reads them instead of the copy
    ggml_tensor * pred_n1_rows(ggml_context * ctx, int il, int64_t n_expert) const {
        ggml_tensor * f = pred_n1_from_fused ? pred_fused_for(il) : nullptr;
        if (f == nullptr || f->ne[1] < n_expert) {
            return nullptr;
        }
        return f->ne[1] == n_expert ? f : ggml_view_2d(ctx, f, f->ne[0], n_expert, f->nb[1], 0);
    }
    std::vector<ggml_tensor *> pred_fused;
    ggml_context_ptr           pred_fused_ctx;
    ggml_backend_buffer_ptr    pred_fused_buf;
    std::vector<ggml_tensor *> pred_fused_bias;   // lfm2moe: per-expert biases of the fused targets, same row order
    ggml_tensor * pred_fused_bias_for(int32_t il) const {
        return il >= 0 && (size_t) il < pred_fused_bias.size() ? pred_fused_bias[il] : nullptr;
    }
    ggml_tensor * pred_fused_for(int32_t il) const {
        return il >= 0 && (size_t) il < pred_fused.size() ? pred_fused[il] : nullptr;
    }
    // the reuse prediction of il+1 stacked at the end of pred_fused[il] (LLAMA_MOE_PRED_REUSE_STACK, default on with a
    //   reuse file): n rows per source layer (0 = not stacked, a separate matmul). One matmul per stop instead of two; the
    //   host op splits each output column (prediction rows first, then the reuse rows). Same type as the fused matrix
    std::vector<int32_t> pred_reuse_stacked;
    std::vector<std::vector<ggml_fp16_t>> pred_reuse_src;   // the file's f16 rows per target layer, until the fused build
    int32_t pred_reuse_stacked_for(int32_t il) const {
        return il >= 0 && (size_t) il < pred_reuse_stacked.size() ? pred_reuse_stacked[il] : 0;
    }
    // layer 0 of the NEXT token predicted from the mid-layer state of layer l0_from (LLAMA_MOE_STREAM_L0_FROM, 38) with a
    //   ridge router (LLAMA_MOE_PRED_ROUTER0_FILE, input = rms_norm without weight). Issued as a two-ahead pass with target
    //   layer 0, so it follows its per-layer policy in AHEAD2_LAYERS ("0:K:tau"); lead time = rest of the token + output head
    ggml_tensor *           pred_router0 = nullptr;
    // MTP layer prediction (LLAMA_MOE_PRED_MTP_FILE, VPR1, entry = the nextn layer): logits of the nextn layer's router from
    //   rms(attn_residual) of the last trunk layer, in every row of a verification batch (each row is a possible start of the
    //   next draft); the layer-39 host op prefetches them into the nextn layer like any one-ahead pass
    ggml_tensor *           pred_mtp = nullptr;
    ggml_context_ptr        pred_mtp_ctx;
    ggml_backend_buffer_ptr pred_mtp_buf;
    // pruned LM head stored in the GGUF (output.kept, the token ids in its metadata): the head keeps only those rows and
    //   decode logits of the other tokens are -inf. Saves the bytes of the pruned rows on every token (the head is read
    //   whole per token)
    ggml_tensor *           vocab_head = nullptr;   // [n_embd, n_keep]
    ggml_tensor *           vocab_ids  = nullptr;   // [n_keep] I32
    // copy of the pruned head in fewer bits for the MTP draft step only (LLAMA_MTP_DRAFT_HEAD=q2_K|q3_K|...): same rows and
    //   order as vocab_head, so the compact logits map the same way; the verification keeps vocab_head
    ggml_tensor *           mtp_draft_head = nullptr;
    ggml_context_ptr        mtp_draft_head_ctx;
    ggml_backend_buffer_ptr mtp_draft_head_buf;
    // two-stage shortlist head (LLAMA_HEAD_SHORTLIST=q1_0:1024|q1_0:2048): compact stage-1 copy of vocab_head that selects
    //   head_shortlist_k candidate rows per column on GPU, followed by exact vocab_head evaluation on those candidates only
    ggml_tensor *           head_shortlist   = nullptr;
    int32_t                 head_shortlist_k = 0;
    ggml_context_ptr        head_shortlist_ctx;
    ggml_backend_buffer_ptr head_shortlist_buf;
    ggml_tensor *           vocab_full = nullptr;   // [1, n_vocab] F32, persistent, -inf outside the kept rows
    // compact logits - the graph returns only the n_keep logits of the kept tokens (no scatter into the
    //   full vocabulary, 0.44 ms on the iPhone) and the sampler maps positions to token ids with vocab_ids_host. Set by the
    //   app when its sampler can use them (llama_moe_stream_set_compact_logits); one output per ubatch at most
    std::vector<int32_t>    vocab_ids_host;
    std::atomic<bool>       vocab_compact{false};
    std::atomic<bool>       logits_compact_last{false};   // format of the last logits copied out (the sampler checks it)
    ggml_context_ptr        vocab_ctx;
    ggml_backend_buffer_ptr vocab_buf;
    // generalised: several target layers of the next token (entries of the same file), stacked in one
    //   matrix [n_embd, n_expert * targets] computed with one matmul at l0_from; softmax and top-k run in the host op
    ggml_tensor *           pred_xtok = nullptr;
    std::vector<int32_t>    xtok_targets;
    // early layers of the next token refined with the SAMPLED token (LLAMA_MOE_PRED_TOKEN_FILE, "VPT1").
    //   Per target d: logits = Ba_d · rms(attn_residual[l0_from] of this token) + Be_d · rms(embedding of the sampled token),
    //   fitted jointly offline (layer 0: top-8 54 → 75 %, top-16 69 → 90 %; layer 1: 54 → 68 / 69 → 84 %). The Ba part is
    //   stacked after the xtok targets in pred_xtok (same matmul at l0_from) and saved by the host op; the Be part runs on the
    //   CPU in llama_moe_stream_hint_token(), called after sampling and before the next decode, which issues a one-ahead-like
    //   pass per target. LLAMA_MOE_STREAM_TOKEN_HINT=0 turns the CPU pass off (default on when the file is loaded).
    std::vector<int32_t>    tok_targets;
    std::vector<float>      tok_be;      // [targets][n_expert][n_embd]
    std::vector<float>      tok_x38;     // [targets][n_expert], saved at l0_from of the current token
    bool                    tok_x38_valid = false;
    // the same part for every column of the last small verification batch (MTP): llama_moe_stream_hint_tokens() picks the
    //   column of the token it hints (the one that follows that column), as tok_x38 only keeps the last column
    std::vector<float>      tok_x38_cols;   // [cols][targets][n_expert]
    int32_t                 tok_x38_ncols = 0;
    bool                    tok_hint = true;
    std::atomic<int>        hint_inflight{0};   // asynchronous token hints running (LLAMA_MOE_STREAM_HINT_ASYNC)
    int64_t                 hint_late = 0;      //   of them, targets skipped because the layer already ran
    const ggml_tensor *     tok_embd = nullptr;
    ggml_context_ptr        pred_router0_ctx;
    ggml_backend_buffer_ptr pred_router0_buf;
    int32_t                 l0_from = 38;
    ggml_tensor * pred_router2_for(int32_t il) const {
        return il >= 0 && (size_t) il < pred_router2.size() ? pred_router2[il] : nullptr;
    }
    // LLAMA_MOE_STREAM_AHEAD2=K - on decode, full-attention layers also get their K most probable experts guessed
    //   from the state two layers earlier (on top of the one-layer-ahead prediction, which stays); only candidates
    //   with P >= ahead2_tau (LLAMA_MOE_STREAM_AHEAD2_TAU) are loaded. 0 = off.
    int32_t ahead2_k   = 0;
    float   ahead2_tau = 0.5f;
    // LLAMA_MOE_STREAM_AHEAD2_LAYERS="layer:tau,layer:tau,..." - threshold per TARGET layer (negative = that layer is
    //   left out); layers not listed use ahead2_tau. Without the variable every full-attention layer takes part.
    std::vector<float> ahead2_tau_layer; // -2 = default
    // per-layer policy. AHEAD2_LAYERS also takes "layer:K:tau" (K = how many of its most probable
    //   candidates the two-ahead pass may issue for that target; -1 = ahead2_k). LLAMA_MOE_STREAM_PROB_TAU_LAYERS="layer:tau,..."
    //   sets the one-ahead threshold per target layer (unlisted: prob_tau)
    std::vector<int32_t> ahead2_k_layer;  // -1 = default
    std::vector<float>   prob_tau_layer;  // -2 = default
    // Staircase: the farthest pass moves the most and the nearest only what is still missing. Three layers ahead (n-3):
    //   LLAMA_MOE_STREAM_AHEAD3_LAYERS = "layer:K:tau,..." per TARGET layer (unlisted = off), routers from
    //   LLAMA_MOE_PRED_ROUTER3_FILE (index = target layer, input = rms(attn_residual[il-3]) * gamma of the target, like the
    //   two-ahead ones), computed in one matmul per pass, stacked with the n-2 logits ([n_expert, 2]).
    std::vector<ggml_tensor *> pred_router3;
    ggml_context_ptr           pred_router3_ctx;
    ggml_backend_buffer_ptr    pred_router3_buf;
    std::vector<int32_t>       ahead3_k_layer;
    std::vector<float>         ahead3_tau_layer;
    std::vector<uint8_t>       ahead3_listed;
    bool    pass3 = false;       // the two-ahead machinery is running the three-ahead pass (set by the host op)
    ggml_tensor * pred_router3_for(int32_t il) const {
        return il >= 0 && (size_t) il < pred_router3.size() ? pred_router3[il] : nullptr;
    }
    bool ahead3_graph(int32_t il) const { return il >= 0 && (size_t) il < ahead3_listed.size() && ahead3_listed[il]; }
    // the next-token prediction of layers >= 1 only takes free slots or experts not used in the last xtok_cold_steps tokens
    //   (LLAMA_MOE_STREAM_XTOK_COLD): otherwise its reservations evict experts those layers are still using
    int32_t xtok_cold_steps = 8;
    // idle queue (LLAMA_MOE_STREAM_IDLE_P = p, 0 = off): candidates between p and the pass threshold wait here without a
    //   slot; the slot is taken only when the disk is free (other queues empty and at most idle_busy_max reads in flight), so
    //   what waits evicts nothing. Each pass replaces the entries of its target layer; they die when the layer is decided
    struct idle_item { llama_moe_stream_layer * sl; int32_t expert; float p; uint8_t horizon; };
    std::vector<idle_item> q_idle;
    float   idle_p = 0.0f;
    int32_t idle_busy_max = 3;
    int64_t n_idle_queued = 0, n_idle_issued = 0, n_idle_rejected = 0;
    bool    idle_ready_locked() const;
    void    idle_promote_locked();
    // LLAMA_MOE_PRED_CPU=1: the n-2 and n-3 predictions run on the CPU instead of the GPU, from the VPR1 files mapped read-only
    //   (LLAMA_MOE_PRED_ROUTER2_FILE / ROUTER3_FILE, no Metal memory). The stop copies the router input; a thread of its own
    //   computes the logits without the lock and takes it only to issue the prefetches. Late results are dropped
    bool    pred_cpu = false;
    struct pred_cpu_file { void * map = nullptr; size_t size = 0; std::vector<const uint16_t *> rows; };
    pred_cpu_file pc_f2, pc_f3;
    int32_t pc_n_in = 0, pc_n_out = 0;
    struct pred_cpu_job { int32_t il; std::vector<float> x; int64_t step2, step3; int64_t tok; int64_t t_enq = 0; int32_t n_cols = 1; };   // n_cols: columns of a small verification batch (x holds them one after another)
    std::deque<pred_cpu_job> pc_q;
    // LLAMA_MOE_PRED_REUSE_CPU_FILE (VPR1, one row per expert: router input weights + one bias column; needs LLAMA_MOE_PRED_CPU):
    //   per layer, the share of the next tokens in which each expert is used at that same layer, guessed from this token's
    //   router input. The n-2/n-3 thread computes it when it has nothing more urgent; that layer's evictions use its log
    //   (reuse_lp, evict_w[3]) for the rest of this token and during the next one
    pred_cpu_file pc_fr;
    int32_t pc_r_in = 0;
    std::deque<pred_cpu_job> pc_rq;   // jobs waiting for their reuse pass
    int64_t pc_reuse_done = 0, pc_reuse_stale = 0, pc_reuse_us = 0;
    bool    pc_reuse_on() const { return pc_fr.map != nullptr; }
    std::thread pc_thread;
    std::condition_variable pc_cv;
    bool    pc_stop = false;
    int64_t pc_done = 0, pc_late = 0;
    int64_t pc_us = 0;
    // LLAMA_MOE_STREAM_CPU_STATS (2026-11-18): queue wait, layers of margin when applied, late by pass, peak queue
    int64_t pc_wait_us = 0, pc_jobs = 0, pc_late_d[4] = {0, 0, 0, 0}, pc_done_d[4] = {0, 0, 0, 0};
    int64_t pc_margin[5] = {0, 0, 0, 0, 0};   // 0, 1, 2, 3, 4+ layers before its layer is decided
    size_t  pc_qmax = 0;
    bool    pc_stats = false;
    // LLAMA_MOE_STREAM_CPU_PRECHECK=1 (2026-11-18): a pass whose layer was already decided is dropped before computing it, not
    //   after; LLAMA_MOE_STREAM_CPU_N3_MAXQ=N: no n-3 pass while more than N jobs wait (the start-up backlog)
    bool    pc_precheck = false;
    int32_t pc_n3_maxq = -1;
    int64_t pc_skipped = 0, pc_n3_shed = 0;
    void    pred_cpu_load();
    void    pred_cpu_main();
    const bool pc_t2_batch = [] { const char * v = std::getenv("LLAMA_MOE_PRED_CPU_T2"); return v == nullptr || atoi(v) != 0; }();
    int64_t stats_batch_max = 1; // LLAMA_MOE_STREAM_STATS_BATCH_MAX=N: the per-layer counters also count ubatches of up to N tokens
    bool    drop_passed = false; // LLAMA_MOE_STREAM_DROP_PASSED=1: drop what is still queued for a layer once it is decided
    bool    step_tokens = false; // LLAMA_MOE_STREAM_STEP_TOKENS=1: a small verification batch advances the layer's step by its tokens
    float   purge_p = 0.0f; // LLAMA_MOE_STREAM_PURGE: drop queued farther-pass prefetches a nearer pass finds below this P
    int32_t cold_guard = 0; // set by the caller for one pass
    // prediction kinds for the ranking diagnostics (LLAMA_MOE_PRED_RECALL=1 prints a table when the model is freed)
    enum { PK_N1 = 0, PK_N2, PK_N3, PK_X, PK_T, PK_COUNT };
    bool pred_recall = false;
    void note_pred_locked(llama_moe_stream_layer & tgt, int kind, const int32_t * ids, int32_t n);
    void recall_remap_locked(llama_moe_stream_layer & sl);
    void recall_report() const;
    int32_t ahead2_k_for(int32_t il) const {
        if (pass3) {
            return il >= 0 && (size_t) il < ahead3_k_layer.size() && ahead3_k_layer[il] >= 0 ? ahead3_k_layer[il] : 0;
        }
        const int32_t v = il >= 0 && (size_t) il < ahead2_k_layer.size() ? ahead2_k_layer[il] : -1;
        return v >= 0 ? v : ahead2_k;
    }
    float prob_tau_for(int32_t il) const {
        const float v = il >= 0 && (size_t) il < prob_tau_layer.size() ? prob_tau_layer[il] : -2.0f;
        return v == -2.0f ? prob_tau : v;
    }
    std::vector<uint8_t> ahead2_listed;  // layer named in the variable: it takes part even if it is not a full-attention layer
    float ahead2_tau_for(int32_t il) const {
        if (pass3) {
            const float v3 = il >= 0 && (size_t) il < ahead3_tau_layer.size() ? ahead3_tau_layer[il] : -2.0f;
            return v3 == -2.0f ? 2.0f : v3; // unlisted: nothing passes
        }
        const float v = il >= 0 && (size_t) il < ahead2_tau_layer.size() ? ahead2_tau_layer[il] : -2.0f;
        return v == -2.0f ? ahead2_tau : v;
    }
    bool  ahead2_on(int32_t il) const { return ahead2_k > 0 && ahead2_tau_for(il) >= 0.0f; }
    ggml_context_ptr           pred_router_ctx;
    ggml_backend_buffer_ptr    pred_router_buf;

    // reuse prediction (LLAMA_MOE_PRED_REUSE_FILE, VPR1, index = target layer l): from rms(h) of layer l-1
    //   of this token to the router logits of layer l in the next token, for the eviction (evict_w[3])
    std::vector<ggml_tensor *> pred_reuse;
    // per-layer bias of a file with n_embd + 1 columns: the prediction is then a fraction of use, not logits
    std::vector<std::vector<float>> pred_reuse_bias;
    ggml_context_ptr           pred_reuse_ctx;
    ggml_backend_buffer_ptr    pred_reuse_buf;
    ggml_tensor * pred_reuse_for(int32_t il) const {
        return il >= 0 && (size_t) il < pred_reuse.size() ? pred_reuse[il] : nullptr;
    }
    // learned demand-miss eviction z = w0·log1p(heat) − w1·log1p(recency) + w2·used-last-token
    //   (+ w3·reuse log P when the reuse prediction is loaded); LLAMA_MOE_STREAM_EVICT_W = "w0,w1,w2[,w3[,w4]]" (default: Qwen's).
    //   With w4 (intercept) the same model, as a probability of use in the next tokens, also values the residents when a
    //   prefetch makes room (instead of the built-in reuse model), while this token's reuse prediction is fresh
    float evict_w[5] = { 0.803f, 0.350f, 0.871f, 0.0f, 0.0f };
    bool  evict_w_prob = false;
    // LLAMA_MOE_STREAM_EVICT_REC0=1: the recency of the eviction model one less, so an expert of the previous token has
    //   recency 0 and log1p 0, as tools/predictor/train_*_reuse.py and study_gemma_eviction.py count it when they fit or
    //   simulate these weights (the engine counted it as 1: -w1·ln 2 for every expert of the previous token). Off by default
    int32_t evict_rec_off = 0;
    // the eviction rule counts steps as at the stop, once the layer's step has advanced. llama_moe_stream_prefetch_exact runs
    //   before it: without this the "used by the previous token" term went to the experts of two tokens back (2026-12-23;
    //   VX_EXACT_EVICT_STEP=0 restores it). Only read under mtx
    bool    evict_before_stop = false;
    // LLAMA_MOE_STREAM_PROB_W_HINT: P(used) weights of the next-token passes (hint_pass, set around them with the lock held)
    float prob_w_hint[6] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    bool  prob_w_hint_set = false;
    bool  hint_pass = false;
    // next-token rows of l0_from held until the next block asks for its exact experts (VX_XTOK_HOLD), a column per batch token
    std::vector<float> xt_hold;
    int64_t            xt_hold_cols = 0;
    bool    drop_late_pass = [] { const char * v = std::getenv("VX_DROP_LATE_PASS"); return v == nullptr || atoi(v) != 0; }();
    int64_t n_late_pass = 0, n_late_hold = 0;   // guesses that came after the exact list (exact_known)
    void hold_xtok(const ggml_tensor * x, int64_t n_cols) {
        const size_t n = (size_t) x->ne[0];
        xt_hold.resize(n * n_cols);
        for (int64_t c = 0; c < n_cols; c++) {
            const float * src = (const float *) ((const char *) x->data + c * x->nb[1]);
            std::copy(src, src + n, xt_hold.begin() + c * n);
        }
        xt_hold_cols = n_cols;
    }
    // prefill waves: the pairs of the other waves get id -1 (the expert GEMMs write zeros) instead of a parking slot and a
    //   0/1 mask multiplied afterwards: one host op and one MUL less per wave, same values. VX_WAVE_NEG=0 = the mask
    bool    wave_neg = true;
    ggml_tensor * pred_router_for(int32_t il) const {
        return il >= 0 && (size_t) il < pred_router.size() ? pred_router[il] : nullptr;
    }

    // f16 copies of the REAL routers (LLAMA_MOE_ROUTER_F16=1). The GGUF keeps them in f32 (80 MiB read every
    //   token); in f16 they are 40 MiB and, for these weights, the conversion is lossless (only the accumulation order of
    //   the matmul can differ)
    // routers stored in bf16 by the repacker from weights that are exact in bf16 (GGUF key vortiax.router_bf16, qwen4exp):
    //   the decode multiplies them in bf16 (same sums as f32 in the mat-vec kernel), the prefill casts them to f32 first
    //   (the matrix-matrix bf16 kernel would round the activations), so the result is the f32 one
    bool router_bf16_exact = false;
    std::vector<ggml_tensor *> router_f16;
    ggml_context_ptr           router_f16_ctx;
    ggml_backend_buffer_ptr    router_f16_buf;
    ggml_tensor * router_f16_for(int32_t il) const {
        return il >= 0 && (size_t) il < router_f16.size() ? router_f16[il] : nullptr;
    }
    // softmax and top-k of the prediction passes in the host op from the raw logits (LLAMA_MOE_STREAM_CPU_TOPK,
    //   default on): ~5 small GPU nodes less per pass (argsort, softmax, get_rows, two conts), same candidates
    // prediction passes of a stop with nothing to wait for run on the pass thread after the GPU goes on
    //   (LLAMA_MOE_STREAM_DEFER, default on); the next stop waits for them first, so the decisions and their order are the same
    bool defer_passes = true;
    // VX_MTP_DEFER_PASSES (default on): defer prediction passes to pass_thread also in small verification batches (n_tokens <= mtp_batch_max)
    bool mtp_defer_passes = true;
    // VX_MTP_BATCH_MAX (default 4, up to 8): max verification batch size treated as speculative decode for defer_passes / drop_passed / step_tokens
    int  mtp_batch_max = 4;
    // VX_MTP_PREFETCH_UNION (default on): combine small-batch prediction columns with P_union = 1 - prod(1 - P_t) in one pass
    bool mtp_prefetch_union = true;
    // LLAMA_MOE_STREAM_TWO_BATCH=1 (2026-11-13, decode of one token): the stop does not wait for its loads; the expert GEMMs
    //   run in two batches, first the experts already resident (the others read as -1: zeros) while the loads finish, then
    //   the rest after llama_moe_stream_remap_late waits for them. Same products per pair, summed as x + 0: same results
    bool two_batch = false;
    std::vector<uint8_t> two_batch_app; // LLAMA_MOE_STREAM_TWO_BATCH_APPS: [position] = 1 (empty = every application)
    bool two_batch_at(int32_t pos) const {
        return two_batch && (two_batch_app.empty() || (pos >= 0 && (size_t) pos < two_batch_app.size() && two_batch_app[pos] != 0));
    }
    struct deferred_passes {
        llama_moe_stream_layer * sl = nullptr;
        bool decode1 = false;
        int64_t a_ne1 = 0;
        int32_t app_pos = -1;
        bool has[5] = { false, false, false, false, false };
        ggml_tensor t[5];
        std::vector<uint8_t> buf[5];
    };
    std::deque<deferred_passes> pass_q;
    std::thread                 pass_thread;
    std::condition_variable     cv_pass;
    bool                        pass_stop = false;
    bool                        pass_running = false;
    void pass_thread_main();
    bool cpu_topk = false;   // off by default: the CPU work inside the stop delays the GPU (Mac: 18.9 → 15.6 tok/s)
    // the shared expert's gate and up as ONE matrix [n_embd, 2*n_ff] (LLAMA_MOE_SHEXP_MERGE, default on): the
    //   GGUF stores them back to back, so it is a tensor over the same bytes (no copy). One matmul instead of two per layer;
    //   every row is computed as before and swiglu takes the halves, same result
    std::vector<ggml_tensor *> shexp_gate_up;
    ggml_context_ptr           shexp_gate_up_ctx;
    // DeltaNet qkv + z (gate) as one matrix over the same bytes (needs a GGUF with them back to back:
    //   the repacker), used in single-token decode where the two halves are contiguous views
    std::vector<ggml_tensor *> qkvz;
    // router [n_embd, n_expert] + shared expert gate [n_embd] as one f32 matrix (same bytes, GGUF with
    //   them back to back): one matmul gives the routing logits and the shared gate
    std::vector<ggml_tensor *> router_shgate;
    // DeltaNet alpha + beta (f32, back to back in the GGUF) as one matrix over the same bytes
    std::vector<ggml_tensor *> ssm_ab;
    ggml_tensor * ssm_ab_for(int32_t il) const {
        return il >= 0 && (size_t) il < ssm_ab.size() ? ssm_ab[il] : nullptr;
    }
    ggml_tensor * router_shgate_for(int32_t il) const {
        return il >= 0 && (size_t) il < router_shgate.size() ? router_shgate[il] : nullptr;
    }
    // attention output gate + Q (Inkling: back to back, the gate first, same input) and K + V, as one matrix over the same bytes
    std::vector<ggml_tensor *> gate_q;
    std::vector<ggml_tensor *> kv;
    ggml_tensor * gate_q_for(int32_t il) const {
        return il >= 0 && (size_t) il < gate_q.size() ? gate_q[il] : nullptr;
    }
    ggml_tensor * kv_for(int32_t il) const {
        return il >= 0 && (size_t) il < kv.size() ? kv[il] : nullptr;
    }
    ggml_tensor * qkvz_for(int32_t il) const {
        return il >= 0 && (size_t) il < qkvz.size() ? qkvz[il] : nullptr;
    }
    ggml_tensor * shexp_gate_up_for(int32_t il) const {
        return il >= 0 && (size_t) il < shexp_gate_up.size() ? shexp_gate_up[il] : nullptr;
    }

    // probabilistic prefetch (decode only): the graph passes the next layer's top-32 router
    //   candidates with their softmax probabilities; a logistic model (router prob, rank, hotness,
    //   recency, used last step), fitted offline on routing traces, gives P(selected); candidates with
    //   P >= prob_tau are loaded, evicting the resident expert of lowest value when it is worth it.
    //   LLAMA_MOE_STREAM_PROB=0 restores the top-n_prefetch policy.
    bool  prob_policy = true;
    float prob_tau    = 0.20f;
    // VX_MTP_UNION_TAU (0 = off): minimum n-1 union probability threshold when verifying k>=2 tokens
    //   (prefetch_prob_union_locked). Raises selectivity for k=2/k=3 batches without changing k=1 prob_tau.
    float mtp_union_tau = 0.0f;
    // VX_EXACT_DROP_PARTS (0 = off): also cancel unclaimed split parts (part >= 0) of unwanted prefetched
    //   experts when exact_known/drop_passed runs, and do not let doubtful parts jump ahead of sure reads.
    bool  exact_drop_parts = false;
    // LLAMA_MOE_STREAM_AUTO without LLAMA_MOE_STREAM_PROB_TAU: the threshold follows the disk every 32 decode tokens. Up a step
    //   when the I/O threads are mostly busy or few prefetches get used, down a step when tokens wait on the disk while it
    //   has room. Exact: the threshold only decides what is prefetched
    bool    auto_tau      = false;
    int32_t auto_tau_idx  = 3;
    bool    at_down_pending = false;   // the last step went down: check the next window
    double  at_down_stall   = 0.0;     // wait (ms/token) of the window that made it
    int32_t at_floor        = 0;       // lowest grid step allowed in this run
    std::string auto_state_path;   // LLAMA_MOE_STREAM_AUTO_STATE: the τ reached, for the next load
    void    auto_state_save_locked();
    int64_t at_t0 = 0, at_io0 = 0, at_miss0 = 0, at_pf0 = 0, at_pfu0 = 0, at_stall0 = 0;
    void    auto_tau_step_locked();
    // LLAMA_MOE_STREAM_AUTO_SPEED (default 1 with AUTO): after the first 160 decode tokens the threshold follows the measured
    //   speed instead of the disk (the heat changes what is best): every 64 tokens a window at the current step, then one at
    //   a neighbour step; the neighbour stays if it was at least 2 % faster, else back and the other way next time. A window
    //   with a prefill inside (over 2.5x the last one) is thrown away. Exact: only what is prefetched changes
    bool    auto_speed = false;
    int32_t sp_phase = 0, sp_dir = 1;
    double  sp_base_ms = 0.0, sp_last_ms = 0.0;
    int64_t sp_t0 = 0, sp_tok0 = 0;
    void    auto_tau_speed_locked();
    // LLAMA_MOE_STREAM_LEARN_FILE (fase 2 del autoajuste): per-layer slot weights learned from where the tokens wait. Every
    //   256 decode tokens each layer's weight moves toward its share of the disk wait (more for the layers that wait above
    //   the average, less for the others) and the weights are written to the file; the next load sizes the layers with
    //   them. Exact: only the cache split changes
    std::string         learn_path;
    std::vector<double> learn_w;          // [il] weight, 0 = not streamed
    std::vector<double> learn_w0;         // [il] weight at load: each run moves it by one bounded step
    int64_t             learn_ghost_n = 16; // evictions a miss is counted back over (LLAMA_MOE_STREAM_GHOST)
    int64_t             learn_tok0 = 0;
    void    learn_step_locked();
    static constexpr int32_t prob_candidates = 32;
    static constexpr int32_t prob_union_max  = 64;

    // VX_QWEN_PREFETCH=1: admission for absent experts in small verification batches.
    // One workspace per manager, accessed only under mtx after model load.
    struct qwen_prefetch {
        struct evidence {
            float lp, gap, peak, loghot, logrec;
            uint8_t rank, count, votes;
        };
        evidence by_id[256];
        float rows[4][19]; // logit threshold, four intercepts (k=2..5), fourteen slopes
    };
    std::unique_ptr<qwen_prefetch> qwen_pf;
    void configure_qwen_prefetch();

    void push_prefetch_locked(const llama_moe_stream_work & w);
    void prefetch_prob_issue_locked(llama_moe_stream_layer & sl, const int32_t * cand_e, const float * cand_p, int32_t nc, bool ahead2, int32_t max_issue, int32_t issue_max, float tau_override = -2.0f, const bool * admit = nullptr);
    void prefetch_prob_locked(llama_moe_stream_layer & sl, const int32_t * ids, const float * probs, int64_t n, bool ahead2 = false);
    void prefetch_prob_union_locked(llama_moe_stream_layer & sl, const float * base, size_t nb1, int64_t n_cols, int32_t row_off, bool ahead2 = false);


    // reads paced to emulate a slower device (LLAMA_MOE_STREAM_EMULATE_MBPS), for tuning on a desktop
    double               emulate_bytes_per_us = 0.0;
    std::atomic<int64_t> emulate_next_free_us{0};

    std::vector<std::thread> workers;
    bool workers_started = false;
    bool shutting_down   = false;
    // a read failed twice (worker_loop): the slots hold garbage, decode fails until the model is reloaded
    std::atomic<bool> io_error{false};

    bool debug = false;
    // LLAMA_MOE_STREAM_EVLOG=tokFrom,tokTo - timed log of every prefetch pass and every router decision of the decode
    //   tokens tokFrom..tokTo (counted from the model load), printed to stderr as "[evlog] ..." when the window ends
    // LLAMA_MOE_STREAM_EDF=1 - prefetch queue by deadline: the next layer to decide first (sure, then doubtful), then
    //   the old order (sure before doubtful, nearer layer first inside each class). Workers take the first item they may
    //   start (a doubtful one is skipped while prio_low_max are reading).
    bool    edf = true;
    // VX_EDF_PROMOTE_PARTS (on): a doubtful load found sure later is promoted with all its live items, also the gate/up/down
    //   parts of a load already started, and a worker is woken; before only a whole load not yet claimed was promoted
    bool    edf_promote_parts = true;
    // VX_EDF_PICK_PRUNE (on): the pick drops stale items (purged or passed loads) instead of scanning them every time
    bool    edf_pick_prune = true;
    // VX_LOOP_EDF (on): loop-aware EDF deadlines, token counter, and hotness decay using app_order (Inkling 24x48 loop)
    bool    loop_edf = true;
    int32_t cur_il = 0; // next layer to be decided (the latest remap's layer + 1)
    int32_t cur_app = 0; // next position in app_order (looped models)
    int32_t last_app_pos = 1 << 30;
    std::vector<int32_t> app_dist;      // [cur_app * app_dist_nl + il] (refresh_hot_decay), looped models
    int32_t              app_dist_nl = 0;
    int32_t deadline_of_layer(int32_t il) const {
        if (loop_edf && !app_order.empty()) {
            const int32_t n = (int32_t) app_order.size();
            if (!app_dist.empty() && cur_app >= 0 && cur_app < n && il >= 0 && il < app_dist_nl) {
                return app_dist[(size_t) cur_app * app_dist_nl + il];
            }
            for (int32_t d = 0; d < n; d++) {
                if (app_order[(cur_app + d) % n] == il) { return d; }
            }
            return n;
        }
        const int32_t n = (int32_t) layers.size();
        return n > 0 ? (il - cur_il + n) % n : 0;
    }
    int32_t deadline_of(const llama_moe_stream_work & w) const {
        return deadline_of_layer((int32_t) w.sl->il);
    }
    void    refresh_hot_decay();
    std::deque<llama_moe_stream_work>::iterator prefetch_pick_locked();
    bool    ev_on = false;
    int64_t ev_tok_from = 0, ev_tok_to = -1, ev_tok = -1, ev_t0 = 0;
    int32_t ev_first_il = -1, ev_last_il = -1;
    std::vector<std::string> ev_lines;
    bool ev_active() const { return ev_on && ev_tok >= ev_tok_from && ev_tok <= ev_tok_to; }
    double ev_ms(int64_t t) const { return t ? (double) (t - ev_t0) / 1000.0 : -1.0; }
    void ev_add(const char * fmt, ...);

    struct {
        int64_t n_calls     = 0; // remap invocations
        int64_t n_hit       = 0; // touched experts already resident or loading
        int64_t n_miss      = 0; // demand loads issued
        int64_t n_miss_cold = 0; // first-ever touch of an expert
        int64_t t_stall_us  = 0; // wait time in miss handling

        int64_t n_wave_calls     = 0; // wave-ids invocations (>= n_calls under multi-pass prefill)
        int64_t n_waves_run      = 0; // non-empty waves
        int64_t n_preload_issued = 0; // next-wave loads started during a wave's compute
        int64_t n_preload_ready  = 0; // wave experts already resident from the previous preload
        int64_t t_stall_wave_us  = 0; // wait time in wave miss handling
        // prefill stops (2026-11-27): time inside each wave host op (the GPU waits for it) and between consecutive ones (GPU
        //   work + the round trip of the stop); ids op split into lock wait, plan (wave 0), stage (incl. the disk wait) and emit
        int64_t t_wids_us        = 0;
        int64_t t_wids_lock_us   = 0;
        int64_t t_wids_plan_us   = 0;
        int64_t t_wids_stage_us  = 0;
        int64_t t_wids_emit_us   = 0;
        int64_t n_wmask          = 0;
        int64_t t_wmask_us       = 0;
        int64_t t_wgap_us        = 0; // from the end of a wave host op to the start of the next (< 100 ms apart)
        int64_t n_wgap           = 0;
        int64_t t_wlast_end_us   = 0;

        int64_t n_stale_wave     = 0; // wave callbacks that found invalid expert ids (see llama_moe_stream_wave_ids)
        int64_t n_prefetch       = 0; // next-layer loads issued ahead
        int64_t n_prefetch_used  = 0; // prefetched experts the router then selected
        int64_t bytes_read       = 0;
        int64_t t_io_us          = 0;

        int64_t n_select         = 0; // decode selections
    } stats;

    void get_stats(llama_moe_stream_stats & out) const;
    void reset_stats();
    void wave_gap_locked(int64_t t_now); // caller holds mtx: adds the time since the last wave host op ended
    int32_t get_layer_stats(struct llama_moe_stream_layer_stats * out, int32_t n_max) const;
    // the passes value the residents with all prob_candidates candidates and issue only their best K
    int64_t decode_tok  = 0;     // decode tokens seen (counted when the layer index goes down)
    int32_t last_il     = 1 << 30;

    // queue loads for the predicted experts of the next streamed layer (under mtx)
    // keep (optional, one byte per slot): slots that must not be the victims (the exact prefetch keeps its own list)
    void prefetch_locked(llama_moe_stream_layer & sl, const int32_t * pred, int64_t n_pred, const uint8_t * keep = nullptr, bool to_demand = false);

    // wall-clock profile of the remap op: time inside it, and time between leaving one remap and
    //   entering the next (GPU work of one layer + the GPU<->CPU handshake)
    struct {
        int64_t t_in_us     = 0;
        int64_t t_gap_us    = 0;
        int64_t n_gap       = 0;
        int64_t t_last_exit = 0;
    } prof;

    // internals
    void start_workers_locked();
    void worker_loop();
    int32_t pick_victim_locked(llama_moe_stream_layer & sl, const uint8_t * keep) const;
    void reserve_slot_locked(llama_moe_stream_layer & sl, int32_t expert, int32_t slot);

    // multi-pass prefill helpers (called by llama_moe_stream_wave_ids, all under mtx)
    void plan_waves_locked(llama_moe_stream_layer & sl, const int32_t * ids, int64_t n); // wave 0: build the plan
    void stage_wave_locked(std::unique_lock<std::mutex> & lk, llama_moe_stream_layer & sl, int32_t w, uint32_t n_ids); // make wave w resident + preload next
    void emit_wave_slots(llama_moe_stream_layer & sl, const int32_t * ids, int32_t * out, int32_t w, uint32_t n_ids, int64_t n_tok); // write the slot ids

    // whole-layer prefill (VX_PF_FULL=1, 2026-12-11): for batches of at least pf_full_min tokens every expert of the layer
    //   is read once into one of two staging buffers (by layer parity) with large sequential reads, and the expert GEMMs
    //   read the router ids straight from it: one pass per layer, no waves, no remap. While layer l computes, layer l+1 is
    //   read into the other buffer (the host op of layer l starts it: layer l-1, the last user of that buffer, is done)
    bool     pf_full     = false;
    uint32_t pf_full_min = 1024;
    struct pf_chunk { int region; int fd; uint8_t * dst; size_t len; size_t offs; };
    std::vector<std::string> pf_paths;     // the GGUF files, reopened with F_NOCACHE for the whole-layer reads
    std::vector<int>         pf_fds;
    std::mutex              pf_mtx;
    std::condition_variable pf_cv;
    std::deque<pf_chunk>    pf_q;
    std::vector<std::thread> pf_threads;
    bool    pf_quit       = false;
    // memory regions of the staging: 0 and 1 alternate (by layer parity); in looped models (app_order) the layers applied more
    //   than once can have their own (VX_PF_KEEP), so each batch reads them once and not at every pass
    std::vector<int32_t> pf_region;        // by layer
    std::vector<int32_t> pf_loaded  = { -1, -1 };
    std::vector<int32_t> pf_loading = { -1, -1 };
    std::vector<int32_t> pf_pending = { 0, 0 };
    int32_t pf_pos = -1;                   // position in app_order of the application being computed
    int32_t pf_kept = 0;
    void    pf_prefetch_next(int32_t il);  // start the read of the next layer that needs one
    int64_t pf_bytes = 0, pf_stall_us = 0, pf_reads = 0;
    std::vector<ggml_backend_buffer_t> pf_bufs;
    ggml_context_ptr pf_ctx;
    std::atomic<bool> pf_borrow_active{false}; // the borrowed layers' caches hold staging data (from the first read of a prefill
                                               //   to the first remap of a graph without whole-layer prefill)
    bool    pf_borrow = false;
    void    pf_borrow_begin();
    int32_t pf_warm = 4;                   // VX_PF_WARM: the experts of the last N tokens of each batch go to the decode cache
    int64_t pf_warm_copied = 0, pf_warm_us = 0;
    bool pf_full_for(const llama_moe_stream_layer & sl, int64_t n_tokens) const;
    void pf_warm_layer(llama_moe_stream_layer & sl, const int32_t * ids, int64_t n_used, int64_t n_tok);
    void pf_alloc();                       // staging buffers and the full tensors (after alloc_bufs)
    void pf_request_locked(int32_t il);    // queue the reads of layer il into its parity buffer
    void pf_wait(int32_t il);              // until layer il is in its buffer (queues it if needed)
    void pf_worker();
};

// callback of the id-remapping custom op inserted by build_moe_ffn
void llama_moe_stream_remap(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata);

// same, plus src[1] = the top-k expert ids predicted for the next streamed layer, which are queued as
//   prefetch loads so their reads overlap the rest of this layer and the next layer's attention
void llama_moe_stream_remap_prefetch(ggml_tensor * dst, int ith, int nth, void * userdata);

// callback of the prefetch-only host op of a dense layer: src = the staircase scores of the next layers (same rows as
//   the plain path of the remap), userdata = llama_moe_stream_dense_stop
void llama_moe_stream_prefetch_only(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata);
// Exact early prefetch for architectures whose router input is ready before attention (e.g. NemoChonk shortcut):
//   `a` is an I32 tensor [k, n_tokens] of exact expert ids for layer `userdata` (llama_moe_stream_layer *).
void llama_moe_stream_prefetch_exact(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata);

// callbacks of the multi-pass prefill custom ops inserted by build_moe_ffn when a ubatch touches
// more experts than the cache holds; each src[0] is the contiguous selected ids
//   wave_ids:  makes wave w's expert slice resident and emits slot ids (masked pairs park on a pool)
//   wave_mask: emits 1.0 for pairs belonging to wave w, 0.0 otherwise
// second batch of a two-batch stop (two_batch): src[0] = selected experts, src[1] = the first batch's slots (-1 = not
//   resident yet); waits for those and emits their slots, -1 for the pairs of the first batch
void llama_moe_stream_remap_late(ggml_tensor * dst, int ith, int nth, void * userdata);
void llama_moe_stream_wave_ids (ggml_tensor * dst, int ith, int nth, void * userdata);
void llama_moe_stream_wave_mask(ggml_tensor * dst, int ith, int nth, void * userdata);
// host op of a whole-layer prefill (VX_PF_FULL): src[0] = contiguous selected ids, userdata = the layer; waits for the layer's
//   experts in the staging buffer, starts reading the next streamed layer and copies the ids
void llama_moe_stream_pf_full(ggml_tensor * dst, int ith, int nth, void * userdata);
