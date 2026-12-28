#include "llama-moe-stream.h"

#include <tuple>

#include "llama-impl.h"
#include "llama.h"

#include "ggml-backend.h"

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#ifdef _WIN32
#include <malloc.h>
#else
#include <fcntl.h>
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <pthread.h>
#include <pthread/qos.h>
#endif
#include <unistd.h>
#include <sys/mman.h>
#endif
#if defined(__APPLE__)
#include <sys/resource.h>
// libproc.h is not in the iOS SDK; the symbol is in libSystem on both platforms
extern "C" int proc_pid_rusage(int pid, int flavor, rusage_info_t * buffer);
#endif

// Bytes this process has read from storage according to the kernel (includes page faults), for the event log.
static int64_t llama_moe_stream_os_bytes_read() {
#if defined(__APPLE__)
    struct rusage_info_v2 ri;
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V2, (rusage_info_t *) &ri) == 0) { return (int64_t) ri.ri_diskio_bytesread; }
#endif
    return -1;
}

static bool moe_cache_cpu_writable(const ggml_tensor * cache); // see below

static const uint32_t MOE_STREAM_IO_THREADS_DEFAULT = 9;
static const uint32_t MOE_STREAM_IO_THREADS_MAX     = 18;
static const int64_t  MOE_STREAM_HOT_DECAY_TOKENS   = 64;

// O_DIRECT alignment: 4096 is a multiple of any device logical block size (512/4096), so it is
// universally valid, and reading a few extra KB of head/tail padding per slab is negligible
static const size_t MOE_STREAM_DIRECT_ALIGN = 4096;

// saturating increment - route-hotness counters accumulate over a whole run and must not wrap
static uint32_t sat_inc(uint32_t & c) {
    if (c < UINT32_MAX - 1) {
        c++;
    }
    return c;
}

// page-aligned allocation, required both for O_DIRECT reads and for Metal private-buffer uploads
static void * moe_aligned_alloc(size_t n) {
#ifdef _WIN32
    return _aligned_malloc(n, MOE_STREAM_DIRECT_ALIGN);
#else
    void * p = nullptr;
    if (posix_memalign(&p, MOE_STREAM_DIRECT_ALIGN, n) != 0) {
        p = nullptr;
    }
    return p;
#endif
}

static void moe_aligned_free(void * p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

// read len bytes at file offset offs into staging (thread-safe positional read); staging must have
// room for len (+ 2*MOE_STREAM_DIRECT_ALIGN when direct). returns a pointer to the len bytes
// within staging, or nullptr on failure
static const uint8_t * llama_moe_stream_pread(llama_file & file, uint8_t * staging, size_t len, size_t offs, bool direct) {
#ifdef _WIN32
    GGML_UNUSED(direct);
    // no positional read primitive; serialize the seek+read pairs
    static std::mutex io_mtx;
    std::lock_guard<std::mutex> lock(io_mtx);
    try {
        file.seek(offs, SEEK_SET);
        file.read_raw(staging, len);
        return staging;
    } catch (...) {
        return nullptr;
    }
#else
    const int fd = file.file_id();

    if (direct) {
        // O_DIRECT requires the offset, length, and buffer all block-aligned
        const size_t a     = MOE_STREAM_DIRECT_ALIGN;
        const size_t aoffs = offs & ~(a - 1);
        const size_t head  = offs - aoffs;
        const size_t total = ((head + len + a - 1)/a)*a;
        ssize_t r;
        do {
            r = pread(fd, staging, total, aoffs);
        } while (r < 0 && errno == EINTR);
        if (r < 0 || (size_t) r < head + len) {
            return nullptr;
        }
        return staging + head;
    }

    uint8_t * p    = staging;
    size_t    left = len;
    while (left > 0) {
        const ssize_t r = pread(fd, p, left, offs);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return nullptr;
        }
        if (r == 0) {
            return nullptr; // unexpected EOF
        }
        p    += r;
        offs += (size_t) r;
        left -= (size_t) r;
    }
    return staging;
#endif
}

// true iff all of the given exps tensors are this layer's cache tensors - guards against a second,
// non-streamed expert group on the same layer index (e.g. grovemoe chexps)
bool llama_moe_stream_layer::matches(const ggml_tensor * gate, const ggml_tensor * up,
                                     const ggml_tensor * down, const ggml_tensor * gate_up) const {
    auto is_cache = [this](const ggml_tensor * t) {
        for (const auto & w : weights) {
            if (w.cache == t) {
                return true;
            }
        }
        return false;
    };

    size_t n = 0;
    for (const ggml_tensor * t : { gate, up, down, gate_up }) {
        if (t == nullptr) {
            continue;
        }
        if (!is_cache(t)) {
            return false;
        }
        n++;
    }

    return n > 0 && n == weights.size();
}

// sizes the per-layer table and clamps the I/O thread count; workers are spawned lazily on first use
// coefficients of the P(used) logistic model, fitted offline on routing traces of Qwen3.6-35B-A3B UD-IQ2_XXS (chat
//   conversations; calibrated on held-out ones). LLAMA_MOE_STREAM_PROB_W = "w0,...,w5" replaces them (read when the
//   manager is created): the model is fitted per model
static float k_prob_w[6]  = { 2.2021528f, -0.2212101f, 0.2348497f, -0.1644929f, 0.3942870f, 10.9660151f };

llama_moe_stream::llama_moe_stream(uint32_t n_layer, uint32_t n_slots, int32_t n_io_threads, bool direct) : n_slots(n_slots) {
    layers.resize(n_layer);
    n_layer_trunk = n_layer;

    this->n_io_threads = n_io_threads <= 0 ? MOE_STREAM_IO_THREADS_DEFAULT : n_io_threads;
    this->n_io_threads = std::min<int32_t>(this->n_io_threads, MOE_STREAM_IO_THREADS_MAX);

    debug         = std::getenv("LLAMA_MOE_STREAM_DEBUG") != nullptr;
    pc_stats      = std::getenv("LLAMA_MOE_STREAM_CPU_STATS") != nullptr;
    if (const char * v = std::getenv("LLAMA_MOE_STREAM_CPU_PRECHECK")) { pc_precheck = std::atoi(v) != 0; }
    if (const char * v = std::getenv("LLAMA_MOE_STREAM_CPU_N3_MAXQ")) { pc_n3_maxq = std::atoi(v); }
    use_direct_io = direct;
    if (const char * dy = std::getenv("LLAMA_MOE_STREAM_DYN")) {
        // "il:extra,il:extra": extra slots per layer, lent to the prefill's compute buffer (see dyn_extra)
        dyn_extra.assign(n_layer, 0);
        std::string spec = dy;
        size_t pos = 0;
        while (pos < spec.size()) {
            size_t end = spec.find(',', pos);
            if (end == std::string::npos) { end = spec.size(); }
            const std::string item = spec.substr(pos, end - pos);
            const size_t c = item.find(':');
            if (c != std::string::npos) {
                const int il = std::atoi(item.substr(0, c).c_str());
                const int ex = std::atoi(item.substr(c + 1).c_str());
                if (il >= 0 && (uint32_t) il < n_layer && ex > 0) { dyn_extra[il] = (uint32_t) ex; }
            }
            pos = end + 1;
        }
        dyn_log = std::getenv("LLAMA_MOE_STREAM_DYN_LOG") != nullptr;
    }
    if (const char * prob = std::getenv("LLAMA_MOE_STREAM_PROB")) {
        prob_policy = std::atoi(prob) != 0; // A/B: 0 = top-n_prefetch prediction
    }
    if (const char * dp = std::getenv("LLAMA_MOE_STREAM_DEFER")) {
        defer_passes = std::atoi(dp) != 0;
    }
    if (const char * ct = std::getenv("LLAMA_MOE_STREAM_CPU_TOPK")) {
        cpu_topk = std::atoi(ct) != 0;
    }
    if (const char * ph = std::getenv("LLAMA_MOE_STREAM_PRIO_HI")) {
        prio_hi = (float) std::atof(ph);
    }
    if (const char * pl = std::getenv("LLAMA_MOE_STREAM_PRIO_LOW_MAX")) {
        prio_low_max = std::max(1, std::atoi(pl));
    }
    {
        const int32_t n = this->n_io_threads;
        const char * pf = std::getenv("LLAMA_MOE_STREAM_PF_ACTIVE");
        const char * er = std::getenv("LLAMA_MOE_STREAM_EVICT_REUSE");
        const char * th = std::getenv("LLAMA_MOE_STREAM_TOKEN_HINT");
        pf_active_max = std::clamp(pf ? std::atoi(pf) : n, 1, n);
        evict_reuse   = er == nullptr || std::atoi(er) != 0;
        pred_recall   = std::getenv("LLAMA_MOE_PRED_RECALL") != nullptr && std::atoi(std::getenv("LLAMA_MOE_PRED_RECALL")) != 0;
        tok_hint      = th == nullptr || std::atoi(th) != 0;
        slot_limits   = pf_active_max < n;
        if (evict_reuse) {
            LLAMA_LOG_INFO("%s: demand-miss victim by learned reuse\n", __func__);
        }
        if (slot_limits) {
            LLAMA_LOG_INFO("%s: at most %d of %d I/O threads read prefetches at once\n", __func__, pf_active_max, n);
        }
    }
    if (const char * xc = std::getenv("LLAMA_MOE_STREAM_XTOK_COLD")) { xtok_cold_steps = std::max(0, std::atoi(xc)); }
    if (const char * pg = std::getenv("LLAMA_MOE_STREAM_PURGE")) { purge_p = (float) std::atof(pg); }
    if (const char * dp = std::getenv("LLAMA_MOE_STREAM_DROP_PASSED")) { drop_passed = std::atoi(dp) != 0; }
    // LLAMA_MOE_STREAM_STEP_TOKENS=1: the recency of the eviction value (step - last_use_step) counts tokens, not passes, in the
    //   verification batches of MTP (2-4 tokens per pass): with a pass per step the residents looked ~2x more recent
    if (const char * st = std::getenv("LLAMA_MOE_STREAM_STEP_TOKENS")) { step_tokens = std::atoi(st) != 0; }
    if (const char * tb = std::getenv("LLAMA_MOE_STREAM_TWO_BATCH")) { two_batch = std::atoi(tb) != 0; }
    // LLAMA_MOE_STREAM_TWO_BATCH_APPS=a-b,c,... (2026-11-23): two batches only at these applications (execution positions
    //   in looped models, layer ids otherwise); turns two_batch on. Where a stop rarely misses, the second stop only costs
    if (const char * ta = std::getenv("LLAMA_MOE_STREAM_TWO_BATCH_APPS")) {
        const char * q = ta;
        while (*q) {
            char * end = nullptr;
            const long lo = std::strtol(q, &end, 10);
            if (end == q) { break; }
            long hi = lo;
            q = end;
            if (*q == '-') { q++; hi = std::strtol(q, &end, 10); if (end == q) { break; } q = end; }
            if (lo >= 0 && hi >= lo && hi < 4096) {
                if ((long) two_batch_app.size() <= hi) { two_batch_app.resize(hi + 1, 0); }
                for (long i = lo; i <= hi; i++) { two_batch_app[i] = 1; }
            }
            if (*q == ',') { q++; } else if (*q) { break; }
        }
        if (!two_batch_app.empty()) {
            two_batch = true;
            int n = 0; for (const auto v : two_batch_app) { n += v; }
            LLAMA_LOG_INFO("%s: two-batch stops at %d applications (LLAMA_MOE_STREAM_TWO_BATCH_APPS=%s)\n", __func__, n, ta);
        }
    }
    if (const char * sb = std::getenv("LLAMA_MOE_STREAM_STATS_BATCH_MAX")) { stats_batch_max = std::max(1, std::min(std::atoi(sb), 8)); }
    if (const char * pc = std::getenv("LLAMA_MOE_PRED_CPU")) { pred_cpu = std::atoi(pc) != 0; }
    if (pred_cpu) { pred_cpu_load(); }
    if (const char * ip = std::getenv("LLAMA_MOE_STREAM_IDLE_P")) { idle_p = (float) std::atof(ip); }
    if (const char * ib = std::getenv("LLAMA_MOE_STREAM_IDLE_BUSY")) { idle_busy_max = std::atoi(ib); }
    if (const char * pw = std::getenv("LLAMA_MOE_STREAM_PROB_W")) {
        float w[6];
        if (std::sscanf(pw, "%f,%f,%f,%f,%f,%f", &w[0], &w[1], &w[2], &w[3], &w[4], &w[5]) == 6) {
            std::copy(w, w + 6, k_prob_w);
            LLAMA_LOG_INFO("%s: P(used) model from LLAMA_MOE_STREAM_PROB_W: %s\n", __func__, pw);
        }
    }
    // LLAMA_MOE_STREAM_PROB_W_HINT (2026-12-24): weights of the P(used) model for the next-token passes (the l0_from rows and the
    //   token hint). Their softmax can have another scale than the n-1's: NemoChonk's n-1 is almost flat (p ~0.004) and its
    //   calibrated weight of log p is negative, so the surer the hint, the less it was believed. Unset = LLAMA_MOE_STREAM_PROB_W
    if (const char * pw = std::getenv("LLAMA_MOE_STREAM_PROB_W_HINT")) {
        float w[6];
        if (std::sscanf(pw, "%f,%f,%f,%f,%f,%f", &w[0], &w[1], &w[2], &w[3], &w[4], &w[5]) == 6) {
            std::copy(w, w + 6, prob_w_hint);
            prob_w_hint_set = true;
            LLAMA_LOG_INFO("%s: P(used) model of the next-token passes from LLAMA_MOE_STREAM_PROB_W_HINT: %s\n", __func__, pw);
        }
    }
    if (const char * ew = std::getenv("LLAMA_MOE_STREAM_EVICT_W")) {
        float w[5] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        const int n = std::sscanf(ew, "%f,%f,%f,%f,%f", &w[0], &w[1], &w[2], &w[3], &w[4]);
        if (n >= 3) {
            std::copy(w, w + 5, evict_w);
            evict_w_prob = n >= 5;
            LLAMA_LOG_INFO("%s: demand-miss eviction weights from LLAMA_MOE_STREAM_EVICT_W: %s\n", __func__, ew);
        }
    }
    if (const char * wn = std::getenv("VX_WAVE_NEG")) { wave_neg = std::atoi(wn) != 0; }
    if (const char * ro = std::getenv("LLAMA_MOE_STREAM_EVICT_REC0")) { evict_rec_off = std::atoi(ro) != 0 ? 1 : 0; }
    if (const char * lf = std::getenv("LLAMA_MOE_STREAM_L0_FROM")) {
        l0_from = std::atoi(lf);
    }
    if (const char * fp = std::getenv("LLAMA_MOE_STREAM_FUSED_PRED")) {
        fused_pred = std::atoi(fp) != 0;
    }
    if (const char * ed = std::getenv("LLAMA_MOE_STREAM_EDF")) {
        edf = std::atoi(ed) != 0;
    }
    if (const char * pp = std::getenv("VX_EDF_PROMOTE_PARTS")) {
        edf_promote_parts = std::atoi(pp) != 0;
    }
    if (const char * pr = std::getenv("VX_EDF_PICK_PRUNE")) {
        edf_pick_prune = std::atoi(pr) != 0;
    }
    if (const char * md = std::getenv("VX_MTP_DEFER_PASSES")) {
        mtp_defer_passes = std::atoi(md) != 0;
    }
    if (const char * mb = std::getenv("VX_MTP_BATCH_MAX")) {
        const int v = std::atoi(mb);
        if (v >= 1 && v <= 8) { mtp_batch_max = v; }
    }
    if (const char * mu = std::getenv("VX_MTP_PREFETCH_UNION")) {
        mtp_prefetch_union = std::atoi(mu) != 0;
    }
    if (const char * le = std::getenv("VX_LOOP_EDF")) {
        loop_edf = std::atoi(le) != 0;
    }
    if (const char * ev = std::getenv("LLAMA_MOE_STREAM_EVLOG")) {
        long long a = 0, b = -1;
        if (std::sscanf(ev, "%lld,%lld", &a, &b) == 2 && b >= a) {
            ev_on = true; ev_tok_from = a; ev_tok_to = b;
        }
    }
    if (const char * a2 = std::getenv("LLAMA_MOE_STREAM_AHEAD2")) {
        ahead2_k = std::max(0, std::min(std::atoi(a2), (int) prob_candidates));
    }
    if (const char * a2t = std::getenv("LLAMA_MOE_STREAM_AHEAD2_TAU")) {
        ahead2_tau = (float) std::atof(a2t);
    }
    ahead2_tau_layer.assign(n_layer, -2.0f);
    ahead2_listed.assign(n_layer, 0);
    ahead2_k_layer.assign(n_layer, -1);
    prob_tau_layer.assign(n_layer, -2.0f);
    if (const char * a2l = std::getenv("LLAMA_MOE_STREAM_AHEAD2_LAYERS")) {
        const char * p = a2l;
        while (*p) {
            char * end = nullptr;
            const long il = std::strtol(p, &end, 10);
            if (end == p || *end != ':') { break; }
            p = end + 1;
            float t = (float) std::strtod(p, &end);
            if (end == p) { break; }
            long k = -1;
            if (*end == ':') { // "layer:K:tau"
                k = (long) t;
                p = end + 1;
                t = (float) std::strtod(p, &end);
                if (end == p) { break; }
            }
            if (il >= 0 && il < (long) n_layer) {
                ahead2_tau_layer[il] = t; ahead2_listed[il] = 1;
                if (k >= 0) { ahead2_k_layer[il] = (int32_t) std::min<long>(k, prob_candidates); }
            }
            p = end;
            if (*p == ',') { p++; }
        }
    }
    if (const char * au = std::getenv("LLAMA_MOE_STREAM_AUTO"); au != nullptr && std::atoi(au) != 0 &&
            std::getenv("LLAMA_MOE_STREAM_PROB_TAU") == nullptr) {
        static const float grid[] = { 0.03f, 0.05f, 0.07f, 0.10f, 0.15f, 0.20f, 0.30f, 0.40f, 0.50f };
        auto_tau = true;
        // LLAMA_MOE_STREAM_AUTO_STATE=<file> (2026-11-20): start at the τ the previous run ended at (else 0.10); without it a
        //   short answer goes most of its way at the starting τ (the rule needs ~100 tokens to walk down to 0.03-0.05)
        if (const char * st = std::getenv("LLAMA_MOE_STREAM_AUTO_STATE")) {
            auto_state_path = st;
            if (FILE * f = fopen(st, "r")) {
                float t = 0.0f, fl = 0.0f;
                const int nr = fscanf(f, "tau %f floor %f", &t, &fl);
                auto nearest = [&](float v) {
                    int32_t best = 0;
                    for (int32_t i = 0; i < (int32_t) (sizeof(grid)/sizeof(grid[0])); i++) {
                        if (std::fabs(grid[i] - v) < std::fabs(grid[best] - v)) { best = i; }
                    }
                    return best;
                };
                if (nr >= 1) { auto_tau_idx = nearest(t); }
                if (nr >= 2) { at_floor = nearest(fl); auto_tau_idx = std::max(auto_tau_idx, at_floor); }   // a step down that did not pay
                if (nr >= 1) {
                    LLAMA_LOG_INFO("%s: auto tau starts at %.2f, not below %.2f (previous runs)\n", __func__, grid[auto_tau_idx], grid[at_floor]);
                }
                fclose(f);
            }
        }
        prob_tau = grid[auto_tau_idx];
        const char * sp = std::getenv("LLAMA_MOE_STREAM_AUTO_SPEED");
        auto_speed = sp == nullptr || std::atoi(sp) != 0;
    }
    if (const char * tau = std::getenv("LLAMA_MOE_STREAM_PROB_TAU")) {
        prob_tau = (float) std::atof(tau);
    }
    if (const char * ut = std::getenv("VX_MTP_UNION_TAU")) {
        mtp_union_tau = std::max(0.0f, (float) std::atof(ut));
        if (mtp_union_tau > 0.0f) {
            LLAMA_LOG_INFO("%s: MTP union prefetch tau floor = %.2f (k>=2)\n", __func__, mtp_union_tau);
        }
    }
    if (const char * dp = std::getenv("VX_EXACT_DROP_PARTS")) {
        exact_drop_parts = std::atoi(dp) != 0;
        if (exact_drop_parts) {
            LLAMA_LOG_INFO("%s: cancel unclaimed split parts of unwanted prefetches (VX_EXACT_DROP_PARTS=1)\n", __func__);
        }
    }
    // per-layer list parser: "layer:tau" or "layer:K:tau"
    auto parse_layers = [&](const char * src, std::vector<float> & taus, std::vector<int32_t> * ks, std::vector<uint8_t> * listed) {
        const char * p = src;
        while (*p) {
            char * end = nullptr;
            const long il = std::strtol(p, &end, 10);
            if (end == p || *end != ':') { break; }
            p = end + 1;
            float t = (float) std::strtod(p, &end);
            if (end == p) { break; }
            long k = -1;
            if (*end == ':') { k = (long) t; p = end + 1; t = (float) std::strtod(p, &end); if (end == p) { break; } }
            if (il >= 0 && il < (long) n_layer) {
                taus[il] = t;
                if (listed) { (*listed)[il] = 1; }
                if (ks && k >= 0) { (*ks)[il] = (int32_t) std::min<long>(k, prob_candidates); }
            }
            p = end;
            if (*p == ',') { p++; }
        }
    };
    ahead3_k_layer.assign(n_layer, -1);
    ahead3_tau_layer.assign(n_layer, -2.0f);
    ahead3_listed.assign(n_layer, 0);
    if (const char * a3 = std::getenv("LLAMA_MOE_STREAM_AHEAD3_LAYERS")) { parse_layers(a3, ahead3_tau_layer, &ahead3_k_layer, &ahead3_listed); }
    if (const char * ptl = std::getenv("LLAMA_MOE_STREAM_PROB_TAU_LAYERS")) {
        const char * p = ptl;
        while (*p) {
            char * end = nullptr;
            const long il = std::strtol(p, &end, 10);
            if (end == p || *end != ':') { break; }
            p = end + 1;
            const float t = (float) std::strtod(p, &end);
            if (end == p) { break; }
            if (il >= 0 && il < (long) n_layer) { prob_tau_layer[il] = t; }
            p = end;
            if (*p == ',') { p++; }
        }
    }
    if (const char * split = std::getenv("LLAMA_MOE_STREAM_SPLIT")) {
        split_parts = std::atoi(split) != 0; // A/B: 0 = one worker reads all of an expert's weights
    }

    if (const char * mbps = std::getenv("LLAMA_MOE_STREAM_EMULATE_MBPS")) {
        emulate_bytes_per_us = std::atof(mbps); // MB/s == bytes/us
        LLAMA_LOG_WARN("%s: MoE expert streaming: emulating %.0f MB/s storage (reads paced, page cache bypassed)\n",
                __func__, emulate_bytes_per_us);
    }
}

// stop and join the I/O workers before the cache buffers and files they use are destroyed
llama_moe_stream::~llama_moe_stream() {
    {
        std::lock_guard<std::mutex> lk(pf_mtx);
        pf_quit = true;
    }
    pf_cv.notify_all();
    for (auto & t : pf_threads) { t.join(); }
    if (pf_reads > 0) {
        LLAMA_LOG_INFO("%s: whole-layer prefill: %lld layer reads, %.1f MiB, wait %.1f ms\n", __func__,
                (long long) pf_reads, pf_bytes / 1048576.0, pf_stall_us / 1000.0);
    }
    if (!pf_borrow) { for (auto * b : pf_bufs) { if (b) { ggml_backend_buffer_free(b); } } }
    for (int fd : pf_fds) { ::close(fd); }
    while (hint_inflight.load() > 0) { std::this_thread::sleep_for(std::chrono::microseconds(100)); }   // async token hints
    if (hint_late > 0) { LLAMA_LOG_INFO("%s: token hints too late for %lld targets\n", __func__, (long long) hint_late); }
    if (pred_recall) { recall_report(); }
    {
        std::lock_guard<std::mutex> lock(mtx);
        shutting_down = true;
        q_demand.clear();
        q_prefetch.clear();
    }
    (work_epoch.fetch_add(1), cv_work.notify_all());
    for (auto & w : workers) {
        w.join();
    }
    {
        std::lock_guard<std::mutex> lock(mtx);
        pass_stop = true;
    }
    cv_pass.notify_all();
    if (pass_thread.joinable()) {
        pass_thread.join();
    }
    {
        std::lock_guard<std::mutex> lock(mtx);
        pc_stop = true;
    }
    pc_cv.notify_all();
    if (pc_thread.joinable()) {
        pc_thread.join();
    }
    for (auto * f : { &pc_f2, &pc_f3, &pc_fr }) {
        if (f->map) { munmap(f->map, f->size); }
    }
}

// ---- dynamic cache (LLAMA_MOE_STREAM_DYN, 2026-11-17) ----

static const size_t k_dyn_align = 256; // chunk bases: ggml tensor alignment and Metal buffer offsets

void llama_moe_stream::dyn_build_tails() {
    dyn_tails.clear();
    if (dyn_extra.empty()) {
        return;
    }
    for (auto & up : layers) {
        if (!up || up->n_total <= up->n_base) {
            continue;
        }
        for (const auto & wt : up->weights) {
            size_t a = (size_t) up->n_base*wt.nb_expert;
            size_t b = (size_t) up->n_total*wt.nb_expert;
            const uintptr_t base = (uintptr_t) wt.cache->data;
            a = (size_t) (((base + a + k_dyn_align - 1) & ~(uintptr_t) (k_dyn_align - 1)) - base);
            if (b > a + k_dyn_align) {
                dyn_tails.push_back({ wt.cache, a, (b - a) & ~(k_dyn_align - 1) });
            }
        }
    }
    // largest first: if a tensor needs a bigger chunk, the first chunks are the ones that can take it
    std::stable_sort(dyn_tails.begin(), dyn_tails.end(), [](const dyn_tail & x, const dyn_tail & y) { return x.size > y.size; });
    size_t total = 0;
    for (const auto & t : dyn_tails) { total += t.size; }
    LLAMA_LOG_INFO("%s: dynamic cache: %zu tails, %.2f MiB lent to the prefill's compute buffer (chunks of %.2f MiB)\n",
            __func__, dyn_tails.size(), total/1024.0/1024.0, dyn_chunk_size()/1024.0/1024.0);
}

size_t llama_moe_stream::dyn_chunk_size() const {
    size_t m = SIZE_MAX;
    for (const auto & t : dyn_tails) { m = std::min(m, t.size); }
    return dyn_tails.empty() ? 0 : m;
}

ggml_backend_buffer_type_t llama_moe_stream::dyn_buft() const {
    return dyn_tails.empty() || dyn_tails[0].cache->buffer == nullptr ? nullptr : ggml_backend_buffer_get_type(dyn_tails[0].cache->buffer);
}

ggml_backend_buffer_t llama_moe_stream::dyn_alloc_chunk(int chunk, size_t size) {
    const int i = chunk - 1;
    if (i < 0 || (size_t) i >= dyn_tails.size() || size > dyn_tails[i].size) {
        LLAMA_LOG_WARN("%s: dynamic cache: compute chunk %d of %.2f MiB does not fit (%zu tails)\n",
                __func__, chunk, size/1024.0/1024.0, dyn_tails.size());
        return nullptr;
    }
    const auto & t = dyn_tails[i];
    ggml_backend_buffer_t parent = t.cache->buffer;
    using alias_fn_t = ggml_backend_buffer_t (*)(ggml_backend_buffer_t, size_t, size_t);
    static alias_fn_t alias_fn = nullptr;
    if (alias_fn == nullptr) {
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(parent));
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        alias_fn = reg ? (alias_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_buffer_alias") : nullptr;
    }
    if (alias_fn == nullptr) {
        LLAMA_LOG_WARN("%s: dynamic cache: the cache's backend cannot alias buffers\n", __func__);
        return nullptr;
    }
    const size_t offs = (size_t) ((uint8_t *) t.cache->data + t.offs - (uint8_t *) ggml_backend_buffer_get_base(parent));
    ggml_backend_buffer_t b = alias_fn(parent, offs, size);
    if (b) {
        dyn_chunks = std::max(dyn_chunks, chunk);
    }
    return b;
}

void llama_moe_stream::dyn_suspend() {
    std::unique_lock<std::mutex> lk(mtx);
    if (dyn_suspended) {
        return;
    }
    dyn_suspended = true;
    const int64_t t0 = ggml_time_us();
    int64_t n_ev = 0;
    for (auto & up : layers) {
        if (!up || up->n_total <= up->n_base) {
            continue;
        }
        auto & sl = *up;
        for (uint32_t s = sl.n_base; s < sl.n_total; s++) {
            const int32_t e = sl.slot_expert[s];
            if (e >= 0) {
                auto it = sl.expert_slot.find(e);
                if (it != sl.expert_slot.end() && it->second == (int32_t) s) { sl.expert_slot.erase(it); }
                sl.evict_step[e] = sl.step;
                n_ev++;
            }
            sl.slot_expert[s]     = -1;
            sl.slot_state[s]      = LLAMA_MOE_STREAM_SLOT_EMPTY;
            sl.slot_gen[s]++;     // queued reads for it are stale now
            sl.slot_claimed[s]    = 0;
            sl.slot_parts_left[s] = 0;
            sl.slot_prefetched[s] = 0;
            sl.keep[s]            = 0;
        }
        sl.n_slots = sl.n_base;
    }
    // reads already writing into those slots finish (and commit nothing)
    cv_done.wait(lk, [&] {
        for (auto & up : layers) {
            if (!up || up->n_total <= up->n_base) { continue; }
            for (uint32_t s = up->n_base; s < up->n_total; s++) {
                if (up->slot_writing[s]) { return false; }
            }
        }
        return true;
    });
    const int64_t dt = ggml_time_us() - t0;
    dyn_n_suspend++;
    dyn_n_evicted += n_ev;
    dyn_t_wait_us += dt;
    if (dyn_log) {
        LLAMA_LOG_INFO("%s: dynamic cache: extra slots lent to the compute buffer (%lld experts dropped, %.2f ms)\n",
                __func__, (long long) n_ev, dt/1000.0);
    }
}

void llama_moe_stream::dyn_disable() {
    dyn_suspend();
    size_t total = 0;
    for (const auto & t : dyn_tails) { total += t.size; }
    std::unique_lock<std::mutex> lk(mtx);
    LLAMA_LOG_WARN("%s: dynamic cache off: %.2f MiB of extra slots stay unused\n", __func__, total/1024.0/1024.0);
    dyn_tails.clear(); // dyn_enabled() = false: no context hooks its compute buffer, nothing resumes them
}

void llama_moe_stream::dyn_resume() {
    std::unique_lock<std::mutex> lk(mtx);
    if (!dyn_suspended || dyn_tails.empty()) {
        return;
    }
    dyn_suspended = false;
    for (auto & up : layers) {
        if (up && up->n_total > up->n_base) {
            up->n_slots = up->n_total;
        }
    }
    if (dyn_log) {
        LLAMA_LOG_INFO("%s: dynamic cache: extra slots back to the cache\n", __func__);
    }
    (work_epoch.fetch_add(1), cv_work.notify_all());
}

ggml_tensor * llama_moe_stream::create_cache_tensor(
        int32_t il, ggml_backend_buffer_type_t buft, const ggml_tensor * meta,
        uint16_t file_idx, size_t offs) {
    GGML_ASSERT(il >= 0 && (size_t) il < layers.size());
    GGML_ASSERT(ggml_is_contiguous(meta));
    GGML_ASSERT(meta->ne[2] > 0 && meta->ne[3] == 1);

    const uint32_t n_expert  = meta->ne[2];
    const size_t   nb_expert = ggml_nbytes(meta) / n_expert;
    GGML_ASSERT(nb_expert * n_expert == ggml_nbytes(meta));
    const uint32_t n_base  = slots_for(il); // per-layer size (shadows the uniform one)
    GGML_ASSERT(n_base > 0 && n_base <= n_expert);
    // dynamic cache: extra slots on top (never on a full layer, which works without stops)
    //   (and below n_expert: a layer with every slot would be taken for a full one)
    const uint32_t n_slots = n_base < n_expert ? std::min(n_expert - 1, n_base + dyn_extra_for(il)) : n_base;

    ggml_context * ctx = nullptr;
    for (auto & [cur_buft, cur_ctx] : ctxs) {
        if (cur_buft == buft) {
            ctx = cur_ctx.get();
            break;
        }
    }
    if (ctx == nullptr) {
        ggml_init_params params = {
            /*.mem_size   =*/ ggml_tensor_overhead()*(layers.size()*5 + 1),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ctx = ggml_init(params);
        if (ctx == nullptr) {
            throw std::runtime_error("failed to create ggml context for MoE expert streaming");
        }
        ctxs.emplace_back(buft, ctx);
    }

    ggml_tensor * cache = ggml_new_tensor_3d(ctx, meta->type, meta->ne[0], meta->ne[1], n_slots);
    ggml_format_name(cache, "%s.stream_cache", meta->name);
    GGML_ASSERT(ggml_nbytes(cache) == nb_expert * n_slots);

    auto & sl = layers[il];
    if (!sl) {
        sl = std::make_unique<llama_moe_stream_layer>();
        sl->mgr      = this;
        sl->il       = il;
        sl->n_expert = n_expert;
        sl->n_slots  = n_slots;
        sl->n_base   = n_base;
        sl->n_total  = n_slots;
        sl->slot_writing .resize(n_slots, 0);
        sl->slot_expert  .resize(n_slots, -1);
        sl->slot_state   .resize(n_slots, LLAMA_MOE_STREAM_SLOT_EMPTY);
        sl->slot_claimed .resize(n_slots, 0);
        sl->slot_parts_left.resize(n_slots, 0);
        sl->slot_gen     .resize(n_slots, 0);
        sl->slot_last_use.resize(n_slots, 0);
        sl->route_hotness.resize(n_expert, 0);
        sl->last_use_step.assign(n_expert, INT64_MIN / 2);
        sl->seen         .resize(n_expert, 0);
        sl->keep         .resize(n_slots, 0);
        sl->slot_prefetched.resize(n_slots, 0);
        sl->slot_issue_us  .resize(n_slots, 0);
        sl->slot_origin    .resize(n_slots, 0);
        sl->slot_issue_p   .resize(n_slots, 0.0f);
        sl->pass_p         .assign(sl->n_expert, 0.0f);
        sl->pass_step      .assign(sl->n_expert, -1000000);
        sl->purge_step     .assign(sl->n_expert, -1000000);
        sl->purge_o        .assign(sl->n_expert, 0);
        sl->purge_c        .assign(sl->n_expert, 0);
        sl->slot_start_us  .resize(n_slots, 0);
        sl->slot_done_us   .resize(n_slots, 0);
        sl->evict_step     .assign(n_expert, INT64_MIN / 2);
        sl->evict_seq      .assign(n_expert, INT64_MIN / 2);
        sl->evict_was_pref .resize(n_expert, 0);
    }
    GGML_ASSERT(sl->n_expert == n_expert);

    sl->weights.push_back({ cache, nullptr, file_idx, offs, nb_expert });

    max_nb_expert = std::max(max_nb_expert, nb_expert);

    return cache;
}

void llama_moe_stream::alloc_bufs(bool no_alloc) {
    for (auto & [buft, ctx_ptr] : ctxs) {
        ggml_context * ctx = ctx_ptr.get();
        if (ggml_get_first_tensor(ctx) == nullptr) {
            continue;
        }

        ggml_backend_buffer_t buf;
        if (no_alloc) {
            buf = ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0); // dummy buffer
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                t->buffer = buf;
            }
        } else {
            buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        }
        if (buf == nullptr) {
            throw std::runtime_error(format("unable to allocate %s buffer for MoE expert streaming", ggml_backend_buft_name(buft)));
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        bufs.emplace_back(buf);

        LLAMA_LOG_INFO("%s: %12s expert cache size = %8.2f MiB (%u slots per layer%s)\n",
                __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf) / 1024.0 / 1024.0, n_slots,
                layer_slots.empty() ? "" : " on average, sized per layer");
    }
    if (!no_alloc) {
        dyn_build_tails();
        pf_alloc();
    }
}

bool llama_moe_stream::pf_full_for(const llama_moe_stream_layer & sl, int64_t n_tokens) const {
    if (!pf_full || n_tokens < (int64_t) pf_full_min || pf_bufs.empty() || (uint32_t) sl.il >= n_layer_trunk) {
        return false;
    }
    for (const auto & w : sl.weights) {
        if (w.full == nullptr) { return false; }
    }
    return !sl.weights.empty();
}

void llama_moe_stream::pf_alloc() {
    const char * v = std::getenv("VX_PF_FULL");
    if (v == nullptr || std::atoi(v) == 0 || ctxs.empty()) {
        return;
    }
    if (const char * m = std::getenv("VX_PF_FULL_MIN")) { pf_full_min = (uint32_t) std::max(1, std::atoi(m)); }
    if (const char * m = std::getenv("VX_PF_WARM"))     { pf_warm = std::max(0, std::atoi(m)); }
    ggml_backend_buffer_type_t buft = ctxs.front().first;
    const size_t align = ggml_backend_buft_get_alignment(buft);
    auto pad = [&](size_t x) { return (x + align - 1) / align * align; };
    const uint32_t n_pf_layers = std::min<uint32_t>(n_layer_trunk, (uint32_t) layers.size());
    size_t need[2] = { 0, 0 };
    size_t n_t = 0;
    for (uint32_t il = 0; il < n_pf_layers; il++) {
        const auto & sl = layers[il];
        if (!sl) { continue; }
        size_t b = 0;
        for (const auto & w : sl->weights) { b += pad(w.nb_expert * sl->n_expert); n_t++; }
        need[sl->il & 1] = std::max(need[sl->il & 1], b);
    }
    // VX_PF_KEEP=n: up to n layers applied more than once keep their experts during the whole batch, if the borrowed cache has room
    pf_region.assign(n_pf_layers, 0);
    for (uint32_t il = 0; il < n_pf_layers; il++) { pf_region[il] = (int32_t) (il & 1); }
    std::vector<std::pair<int32_t, size_t>> keep;   // layer, bytes
    size_t keep_bytes = 0;
    {
        const char * kv = std::getenv("VX_PF_KEEP");
        const int n_keep = kv ? std::atoi(kv) : 0;
        for (uint32_t il = 0; il < n_pf_layers && (int) keep.size() < n_keep; il++) {
            if (!layers[il] || std::count(app_order.begin(), app_order.end(), (int32_t) il) < 2) { continue; }
            size_t b = 0;
            for (const auto & w : layers[il]->weights) { b += pad(w.nb_expert * layers[il]->n_expert); }
            keep.push_back({ (int32_t) il, b });
            keep_bytes += b;
        }
    }
    std::vector<size_t> region_off = { 0, pad(need[0]) };
    ggml_init_params params = { ggml_tensor_overhead() * (n_t + 1), nullptr, true };
    pf_ctx.reset(ggml_init(params));
    // the staging memory is the decode cache of the last layers, lent while a prefill runs (as Anemll Forge does): no memory of
    //   its own. Those layers' caches are emptied when a prefill starts and refill on demand in the decode. VX_PF_BORROW=0: own
    //   buffers. The region is the last contiguous run of layers of the cache buffer, whole layers only
    ggml_backend_buffer_t borrow_buf = nullptr;
    uint8_t * borrow_lo = nullptr;
    {
        const char * bv = std::getenv("VX_PF_BORROW");
        const size_t want = pad(need[0]) + pad(need[1]);
        if ((bv == nullptr || std::atoi(bv) != 0) && !dyn_enabled()) {
            uint8_t * lo = nullptr; uint8_t * hi = nullptr;
            std::vector<int32_t> took;
            for (int32_t il = (int32_t) n_pf_layers - 1; il >= 0 && (size_t) (hi - lo) < want + keep_bytes; il--) {
                const auto & sl = layers[il];
                if (!sl) { continue; }
                // a layer that holds all its experts may run without a stop (static_ids: slot e = expert e) and nothing would
                //   load them again after the loan: never lent, the region starts over below it (or ends here, if it is enough)
                if (sl->n_slots >= sl->n_expert) { if (lo && (size_t) (hi - lo) >= want + align) { break; } lo = hi = nullptr; borrow_buf = nullptr; took.clear(); continue; }
                uint8_t * a = nullptr; uint8_t * b = nullptr; ggml_backend_buffer_t buf = nullptr; bool ok = true;
                for (const auto & w : sl->weights) {
                    uint8_t * d = (uint8_t *) w.cache->data;
                    a = a ? std::min(a, d) : d; b = std::max(b, d + ggml_nbytes(w.cache));
                    if (buf && buf != w.cache->buffer) { ok = false; }
                    buf = w.cache->buffer;
                }
                if (!ok || (borrow_buf && buf != borrow_buf) || (lo && (b > lo || (size_t) (lo - b) > align))) { break; }
                if (!lo) { hi = b; }
                lo = a; borrow_buf = buf; took.push_back(il);
            }
            if (lo && (size_t) (hi - lo) >= want) {
                borrow_lo = (uint8_t *) (((uintptr_t) lo + align - 1) / align * align);
                if ((size_t) (hi - borrow_lo) < want) { borrow_lo = nullptr; }
            }
            if (borrow_lo) {
                for (int32_t il : took) { layers[il]->pf_borrowed = true; }
                pf_borrow = true;
                pf_bufs = { borrow_buf, borrow_buf };
                LLAMA_LOG_INFO("%s: whole-layer prefill: staging lent by the decode cache of %zu layers (%d-%d)\n",
                        __func__, took.size(), took.back(), took.front());
                size_t off = want;
                for (const auto & k : keep) {
                    if (off + k.second > (size_t) (hi - borrow_lo)) { break; }
                    pf_region[k.first] = (int32_t) region_off.size();
                    region_off.push_back(off);
                    off += k.second;
                    pf_kept++;
                }
                if (pf_kept > 0) {
                    LLAMA_LOG_INFO("%s: whole-layer prefill: %d repeated layers read once per batch (%d-%d), %.1f MiB borrowed\n",
                            __func__, pf_kept, keep.front().first, keep[pf_kept - 1].first, (hi - borrow_lo) / 1048576.0);
                }
            }
        }
    }
    for (int p = 0; p < 2 && !pf_borrow; p++) {
        if (need[p] == 0) { pf_bufs.push_back(nullptr); continue; }
        ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(buft, need[p]);
        ggml_tensor probe = {}; probe.buffer = b;
        if (b == nullptr || !moe_cache_cpu_writable(&probe)) {
            LLAMA_LOG_WARN("%s: whole-layer prefill off (staging buffer %s)\n", __func__, b == nullptr ? "not allocated" : "not CPU-writable");
            if (b) { ggml_backend_buffer_free(b); }
            for (auto * x : pf_bufs) { if (x) { ggml_backend_buffer_free(x); } }
            pf_bufs.clear();
            return;
        }
        pf_bufs.push_back(b);
    }
    for (uint32_t il = 0; il < n_pf_layers; il++) {
        auto & sl = layers[il];
        if (!sl) { continue; }
        ggml_backend_buffer_t b = pf_bufs[sl->il & 1];
        uint8_t * base = pf_borrow ? borrow_lo + region_off[pf_region[sl->il]] : (uint8_t *) ggml_backend_buffer_get_base(b);
        size_t off = 0;
        for (auto & w : sl->weights) {
            ggml_tensor * t = ggml_new_tensor_3d(pf_ctx.get(), w.cache->type, w.cache->ne[0], w.cache->ne[1], sl->n_expert);
            ggml_format_name(t, "%s.full", w.cache->name);
            GGML_ASSERT(ggml_nbytes(t) == w.nb_expert * sl->n_expert);
            ggml_backend_tensor_alloc(b, t, base + off);
            w.full = t;
            off += pad(ggml_nbytes(t));
        }
    }
    // own descriptors without the page cache (F_NOCACHE, no read-ahead): 9 GB per prompt through the page cache pushed the
    //   iPhone into memory warnings and halved the read speed (Anemll Forge does the same: 8 threads, F_NOCACHE)
    pf_loaded.assign(region_off.size(), -1);
    pf_loading.assign(region_off.size(), -1);
    pf_pending.assign(region_off.size(), 0);
    pf_full = true;
    int nt = 8;
    if (const char * t = std::getenv("VX_PF_FULL_THREADS")) { nt = std::max(1, std::atoi(t)); }
    for (int i = 0; i < nt; i++) { pf_threads.emplace_back([this] { pf_worker(); }); }
    LLAMA_LOG_INFO("%s: whole-layer prefill: 2 staging buffers, %.1f + %.1f MiB, batches of %u+ tokens, %d read threads\n",
            __func__, need[0] / 1048576.0, need[1] / 1048576.0, pf_full_min, nt);
}

void llama_moe_stream::pf_request_locked(int32_t il) {
    const int p = pf_region[il];
    if (pf_loaded[p] == il || pf_loading[p] == il) { return; }
    GGML_ASSERT(pf_pending[p] == 0 && "whole-layer prefill: the staging buffer is still being read");
    auto & sl = *layers[il];
    pf_loaded[p] = -1; pf_loading[p] = il;
    static const size_t k_chunk = [] { const char * v = std::getenv("VX_PF_FULL_CHUNK_MB"); return (size_t) (v ? std::max(1, std::atoi(v)) : 16) << 20; }();
    for (auto & w : sl.weights) {
        const size_t tot = w.nb_expert * sl.n_expert;
        uint8_t * dst = (uint8_t *) w.full->data;
        for (size_t o = 0; o < tot; o += k_chunk) {
            pf_q.push_back({ p, pf_fds[w.file_idx], dst + o, std::min(k_chunk, tot - o), w.offs + o });
            pf_pending[p]++;
        }
        pf_bytes += (int64_t) tot;
    }
    pf_reads++;
    pf_cv.notify_all();
}

void llama_moe_stream::pf_borrow_begin() {
    // a prefill starts: empty the borrowed layers' caches (a new generation makes their queued reads stale) and wait for the
    //   reads already writing into them; from here no slot of theirs can be reserved until the decode takes them back
    std::unique_lock<std::mutex> lk(mtx);
    pf_borrow_active = true;
    for (auto & slp : layers) {
        if (!slp || !slp->pf_borrowed) { continue; }
        auto & sl = *slp;
        for (uint32_t s = 0; s < sl.n_slots; s++) {
            sl.slot_gen[s]++;
            sl.slot_state[s] = LLAMA_MOE_STREAM_SLOT_EMPTY;
            sl.slot_expert[s] = -1;
            sl.slot_claimed[s] = 0;
            sl.slot_parts_left[s] = 0;
        }
        sl.expert_slot.clear();
    }
    cv_done.wait(lk, [&] {
        for (auto & slp : layers) {
            if (!slp || !slp->pf_borrowed) { continue; }
            for (uint32_t s = 0; s < slp->n_slots; s++) { if (slp->slot_writing[s] > 0) { return false; } }
        }
        return true;
    });
    lk.unlock();
    // what the decode wrote over the staging since the last prefill is not there any more
    std::unique_lock<std::mutex> lkp(pf_mtx);
    pf_cv.wait(lkp, [&] { for (int32_t n : pf_pending) { if (n != 0) { return false; } } return true; });
    std::fill(pf_loaded.begin(), pf_loaded.end(), -1);
}

void llama_moe_stream::pf_prefetch_next(int32_t il) {
    std::lock_guard<std::mutex> lk(pf_mtx);
    const int32_t n_pf_layers = (int32_t) pf_region.size();
    const bool looped = !app_order.empty();
    const int32_t n_app = looped ? (int32_t) app_order.size() : n_pf_layers;
    if (looped) {
        // the host op only knows its layer: follow the execution order, from the start with the first layer
        int32_t p = pf_pos + 1;
        if (p >= n_app || app_order[p] != il) {
            p = (int32_t) (std::find(app_order.begin(), app_order.end(), il) - app_order.begin());
        }
        pf_pos = p;
    } else {
        pf_pos = il;
    }
    // the first application ahead whose layer is not in memory; its region must be free: not used by this layer (its GPU work
    //   starts now) nor by the ones in between
    std::vector<int32_t> used = { pf_region[il] };
    for (int32_t k = pf_pos + 1; k < n_app; k++) {
        const int32_t j = looped ? app_order[k] : k;
        if (j < 0 || j >= n_pf_layers || !layers[j]) { continue; }
        const int32_t r = pf_region[j];
        if (pf_loaded[r] == j || pf_loading[r] == j) { used.push_back(r); continue; }
        if (std::find(used.begin(), used.end(), r) == used.end() && pf_pending[r] == 0) { pf_request_locked(j); }
        break;
    }
}

void llama_moe_stream::pf_wait(int32_t il) {
    if (pf_borrow && !pf_borrow_active.load()) { pf_borrow_begin(); }
    std::unique_lock<std::mutex> lk(pf_mtx);
    const int p = pf_region[il];
    if (pf_loaded[p] != il && pf_loading[p] != il) {
        pf_cv.wait(lk, [&] { return pf_pending[p] == 0; });   // a read of another layer still in flight in this buffer
        pf_request_locked(il);
    }
    if (pf_loaded[p] != il) {
        const int64_t t0 = ggml_time_us();
        pf_cv.wait(lk, [&] { return pf_loaded[p] == il; });
        pf_stall_us += ggml_time_us() - t0;
    }
}

void llama_moe_stream::pf_worker() {
    for (;;) {
        pf_chunk c;
        {
            std::unique_lock<std::mutex> lk(pf_mtx);
            pf_cv.wait(lk, [&] { return pf_quit || !pf_q.empty(); });
            if (pf_quit) { return; }
            c = pf_q.front(); pf_q.pop_front();
        }
        for (size_t done = 0; done < c.len; ) {
            const ssize_t r = ::pread(c.fd, c.dst + done, c.len - done, (off_t) (c.offs + done));
            if (r < 0 && errno == EINTR) { continue; }
            if (r <= 0) { GGML_ABORT("whole-layer prefill: read failed (%s)", r < 0 ? strerror(errno) : "end of file"); }
            done += (size_t) r;
        }
        std::lock_guard<std::mutex> lk(pf_mtx);
        if (--pf_pending[c.region] == 0) {
            pf_loaded[c.region] = pf_loading[c.region]; pf_loading[c.region] = -1;
            pf_cv.notify_all();
        }
    }
}

// the experts of the last pf_warm tokens of the batch, copied from the staging buffer into the decode cache (memory to memory):
//   after the last batch of a prompt the decode starts with the experts its first tokens are likely to want. The decode cache
//   of this layer is not used by this graph (the layer runs from the staging buffer) nor by any graph still in flight
void llama_moe_stream::pf_warm_layer(llama_moe_stream_layer & sl, const int32_t * ids, int64_t n_used, int64_t n_tok) {
    if (pf_warm <= 0 || n_tok <= 0 || sl.pf_borrowed) { return; }
    for (const auto & w : sl.weights) { if (!moe_cache_cpu_writable(w.cache)) { return; } }
    const int64_t t0 = ggml_time_us();
    std::lock_guard<std::mutex> lk(mtx);
    std::vector<uint8_t> keep(sl.n_slots, 0);
    for (int64_t t = std::max<int64_t>(0, n_tok - pf_warm); t < n_tok; t++) {
        for (int64_t k = 0; k < n_used; k++) {
            const int32_t e = ids[t*n_used + k];
            if (e < 0 || (uint32_t) e >= sl.n_expert) { continue; }
            sl.last_use_step[e] = sl.step - 1;   // touched now, like a decode step
            sat_inc(sl.route_hotness[e]);
            const auto it = sl.expert_slot.find(e);
            if (it != sl.expert_slot.end()) { keep[it->second] = 1; sl.slot_last_use[it->second] = ++sl.use_counter; continue; }
            const int32_t v = pick_victim_locked(sl, keep.data());
            if (v < 0) { continue; }
            reserve_slot_locked(sl, e, v);
            for (const auto & w : sl.weights) {
                memcpy((uint8_t *) w.cache->data + (size_t) v*w.nb_expert, (const uint8_t *) w.full->data + (size_t) e*w.nb_expert, w.nb_expert);
            }
            sl.slot_claimed[v] = 0;
            sl.slot_parts_left[v] = 0;
            sl.slot_state[v] = LLAMA_MOE_STREAM_SLOT_RESIDENT;
            sl.slot_done_us[v] = ggml_time_us();
            keep[v] = 1;
            pf_warm_copied++;
        }
    }
    pf_warm_us += ggml_time_us() - t0;
}

void llama_moe_stream_pf_full(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * sl  = (llama_moe_stream_layer *) userdata;
    auto * mgr = sl->mgr;
    mgr->pf_wait(sl->il);
    // the next layer to read goes into a region that nobody uses any more (the layers before this one are done: this host op
    //   runs after them)
    mgr->pf_prefetch_next(sl->il);
    const ggml_tensor * a = dst->src[0];
    GGML_ASSERT(ggml_is_contiguous(a) && ggml_nbytes(a) == ggml_nbytes(dst));
    memcpy(dst->data, a->data, ggml_nbytes(dst));
    mgr->pf_warm_layer(*sl, (const int32_t *) a->data, a->ne[0], a->ne[1]);
}

void llama_moe_stream::open_files(const std::vector<std::string> & paths) {
    pf_paths = paths;
    if (pf_full) {
        // own descriptors without the page cache (F_NOCACHE, no read-ahead): 9 GB per prompt through the page cache pushed the
        //   iPhone into memory warnings and halved the read speed (Anemll Forge does the same: 8 threads, F_NOCACHE)
        for (const auto & path : paths) {
            const int fd = ::open(path.c_str(), O_RDONLY);
            if (fd < 0) { throw std::runtime_error("whole-layer prefill: cannot open " + path); }
#if defined(__APPLE__)
            fcntl(fd, F_NOCACHE, 1);
            fcntl(fd, F_RDAHEAD, 0);
#endif
            pf_fds.push_back(fd);
        }
    }
    for (const auto & path : paths) {
        if (path.empty()) {
            throw std::runtime_error("MoE expert streaming requires a file-based model (not a stream/file descriptor)");
        }
    }

    auto open_all = [&](bool direct) {
        files.clear();
        for (const auto & path : paths) {
            files.emplace_back(new llama_file(path.c_str(), "rb", direct));
        }
    };

    open_all(use_direct_io);

    // fall back to buffered when O_DIRECT is unusable: either the open did not honor it (macOS,
    // Windows, unsupported filesystems), or it opened but a probe read fails (some network/overlay
    // filesystems accept the flag then reject aligned reads). reopening is needed because O_DIRECT
    // is a property of the fd. done here, single-threaded, before any worker starts.
    if (use_direct_io) {
        bool ok = !files.empty() && files.front()->has_direct_io();
        if (ok) {
            uint8_t * probe = (uint8_t *) moe_aligned_alloc(MOE_STREAM_DIRECT_ALIGN);
            GGML_ASSERT(probe != nullptr);
            ok = llama_moe_stream_pread(*files.front(), probe, MOE_STREAM_DIRECT_ALIGN, 0, /*direct =*/ true) != nullptr;
            moe_aligned_free(probe);
        }
        if (!ok) {
            LLAMA_LOG_WARN("%s: O_DIRECT not usable, falling back to buffered streaming reads\n", __func__);
            use_direct_io = false;
            open_all(false);
        }
    }

    if (use_direct_io) {
        LLAMA_LOG_INFO("%s: MoE expert streaming uses O_DIRECT (page cache bypassed)\n", __func__);
    }

#if defined(__APPLE__)
    // emulating a slower device: keep the desktop's large page cache from serving the reads.
    // LLAMA_MOE_STREAM_FD_NOCACHE=1: the same per descriptor, for the expert reads only (instead of the app's
    //   F_GLOBAL_NOCACHE on the whole file, which also reaches the mapped resident prefix)
    static const bool fd_nocache = getenv("LLAMA_MOE_STREAM_FD_NOCACHE") != nullptr && atoi(getenv("LLAMA_MOE_STREAM_FD_NOCACHE")) != 0;
    if (emulate_bytes_per_us > 0 || fd_nocache) {
        for (auto & f : files) {
            fcntl(f->file_id(), F_NOCACHE, 1);
        }
        if (fd_nocache) {
            LLAMA_LOG_INFO("%s: MoE expert reads bypass the page cache (F_NOCACHE on the streaming descriptors)\n", __func__);
        }
    }
#endif

    // one token drives ~one remap per streamed layer (or app_order.size() for looped models), so decaying every 64 tokens
    //   is 64 * calls_per_token remap calls (computed once here, off the hot path)
    refresh_hot_decay();
}

void llama_moe_stream::refresh_hot_decay() {
    // looped models: distance (in applications) from each app_order position to the next application of each layer, so that
    //   deadline_of_layer is a lookup and not a scan of app_order for every queued item under the lock
    app_dist.clear();
    app_dist_nl = (int32_t) layers.size();
    if (loop_edf && !app_order.empty() && app_dist_nl > 0) {
        const int32_t n = (int32_t) app_order.size();
        app_dist.assign((size_t) n * app_dist_nl, n);
        for (int32_t c = 0; c < n; c++) {
            for (int32_t d = n - 1; d >= 0; d--) {   // nearest last: it wins
                const int32_t il = app_order[(c + d) % n];
                if (il >= 0 && il < app_dist_nl) { app_dist[(size_t) c * app_dist_nl + il] = d; }
            }
        }
    }
    int64_t calls_per_tok = 0;
    if (loop_edf && !app_order.empty()) {
        for (const int32_t il : app_order) {
            calls_per_tok += layer(il) != nullptr;
        }
    } else {
        for (const auto & sl : layers) {
            calls_per_tok += sl != nullptr;
        }
    }
    hot_decay_interval = MOE_STREAM_HOT_DECAY_TOKENS * calls_per_tok;
}

// spawn the I/O thread pool on first use (from the remap callback, under mtx)
void llama_moe_stream::start_workers_locked() {
    if (workers_started) {
        return;
    }
    workers_started = true;
    workers.reserve(n_io_threads);
    for (int32_t i = 0; i < n_io_threads; i++) {
        workers.emplace_back([this]() { worker_loop(); });
    }
}

// I/O worker: pops a reserved load, reads its expert slab(s) from the GGUF file into the cache
// slot, and marks the slot RESIDENT (and io_error if the read failed twice); stale/duplicate items are skipped
void llama_moe_stream::worker_loop() {
#if defined(__APPLE__)
    // named threads, so the app can split the process CPU by part (I/O, deferred passes, host-op worker)
    pthread_setname_np("moe-io");
    // LLAMA_MOE_STREAM_IO_QOS = utility | background lowers the I/O threads' QoS so iOS keeps them off the
    //   performance cores the host-op worker and the CPU side of each GPU<->CPU round trip run on
    if (const char * qos = std::getenv("LLAMA_MOE_STREAM_IO_QOS")) {
        if (std::strcmp(qos, "utility") == 0) {
            pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
        } else if (std::strcmp(qos, "background") == 0) {
            pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0);
        } else if (std::strcmp(qos, "user-interactive") == 0) {
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        } else if (std::strcmp(qos, "user-initiated") == 0) {
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
        }
    }
#endif
    // page-aligned staging (Metal private buffers require page-aligned source + page-multiple
    // length; O_DIRECT needs the extra head/tail slack for its aligned reads)
    uint8_t * staging = (uint8_t *) moe_aligned_alloc(max_nb_expert + 2*MOE_STREAM_DIRECT_ALIGN);
    GGML_ASSERT(staging != nullptr);

    std::unique_lock<std::mutex> lk(mtx);
    while (true) {
        auto demand_ok = [&]{ return !q_demand.empty(); };
        auto has_work = [&]{
            return shutting_down || demand_ok() || prefetch_pick_locked() != q_prefetch.end() || idle_ready_locked();
        };
        cv_work.wait(lk, has_work);
        if (shutting_down) {
            break;
        }
        // one pick per wake-up (it scans the whole queue; nothing changes under the lock between the two uses)
        const bool from_demand = demand_ok();
        const auto pf = from_demand ? q_prefetch.end() : prefetch_pick_locked();
        if (!from_demand && pf == q_prefetch.end()) {
            idle_promote_locked();   // the disk is free: one item of the idle queue takes a slot (or is discarded)
            continue;
        }

        // demand loads stall the GPU right now; prefetches only when none is waiting
        auto & q = from_demand ? q_demand : q_prefetch;
        auto qit = from_demand ? q.begin() : pf;
        llama_moe_stream_work w = *qit;
        q.erase(qit);

        auto & sl = *w.sl;
        const bool live = w.gen == sl.slot_gen[w.slot] &&
            sl.slot_state[w.slot] == LLAMA_MOE_STREAM_SLOT_LOADING &&
            sl.slot_expert[w.slot] == w.expert;
        if (w.part < 0) {
            if (!live || sl.slot_claimed[w.slot]) {
                // a demand duplicate of a load already split from the prefetch queue: its pending
                //   parts must not wait behind other prefetches
                if (live && from_demand) {
                    for (auto it = q_prefetch.begin(); it != q_prefetch.end();) {
                        if (it->part >= 0 && it->sl == w.sl && it->slot == w.slot && it->gen == w.gen) {
                            q_demand.push_front(*it);
                            it = q_prefetch.erase(it);
                        } else {
                            ++it;
                        }
                    }
                }
                continue; // stale or duplicate item
            }
            sl.slot_claimed[w.slot] = 1;
            const int32_t n_parts = split_parts ? (int32_t) sl.weights.size() : 1;
            sl.slot_parts_left[w.slot] = (uint8_t) n_parts;
            if (n_parts > 1) {
                // gate/up/down live at different file offsets: read them on idle workers in parallel
                //   (one NAND request each) instead of back to back on this one
                for (int32_t p = n_parts - 1; p >= 1; p--) {
                    q.push_front({ w.sl, w.expert, w.slot, w.gen, p, w.low && !from_demand });
                }
                (work_epoch.fetch_add(1), cv_work.notify_all());
                w.part = 0;
            }
        } else if (!live) {
            continue; // stale part
        }

        n_busy++;
        sl.slot_writing[w.slot]++;
        const int64_t t_start_wait = ggml_time_us() - sl.slot_issue_us[w.slot];
        const bool is_low = w.low && !from_demand;
        if (from_demand) { n_busy_demand++; }
        if (is_low) { n_busy_low++; }
        lk.unlock();

        const int64_t t_io0 = ggml_time_us();
        size_t nread = 0;

        bool ok = true;
        const size_t p0 = w.part < 0 ? 0 : (size_t) w.part;
        const size_t p1 = w.part < 0 ? sl.weights.size() : (size_t) w.part + 1;
        // a failed read is tried once more; if it fails again the slot is still marked resident (its bytes are garbage)
        //   and io_error is set: llama_decode then fails and the app reloads the model (llama_moe_stream_io_failed),
        //   instead of aborting the process
        for (int attempt = 0; attempt < 2; attempt++) {
        if (attempt > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            ok = true;
            nread = 0;
        }
        for (size_t p = p0; p < p1; p++) {
            const auto & wt = sl.weights[p];
            const size_t offs = wt.offs + (size_t) w.expert*wt.nb_expert;
            // host-visible cache (Metal shared buffers on Apple silicon, CPU): read straight into the
            //   slot, skipping the staging copy; the slot is reserved, so nothing else touches it
            if (!use_direct_io && moe_cache_cpu_writable(wt.cache)) {
                uint8_t * dst = (uint8_t *) wt.cache->data + (size_t) w.slot*wt.nb_expert;
                if (llama_moe_stream_pread(*files[wt.file_idx], dst, wt.nb_expert, offs, false) == nullptr) {
                    ok = false;
                    break;
                }
            } else {
                const uint8_t * data = llama_moe_stream_pread(*files[wt.file_idx], staging, wt.nb_expert, offs, use_direct_io);
                if (data == nullptr) {
                    ok = false;
                    break;
                }
                ggml_backend_tensor_set(wt.cache, data, (size_t) w.slot*wt.nb_expert, wt.nb_expert);
            }
            nread += wt.nb_expert;
        }
        if (ok) {
            break;
        }
        }

        if (emulate_bytes_per_us > 0) {
            // pace the aggregate bandwidth across all I/O threads: each read books the next free window
            const int64_t dur = (int64_t) (nread/emulate_bytes_per_us);
            int64_t start = emulate_next_free_us.load();
            int64_t end;
            do {
                end = std::max(start, t_io0) + dur;
            } while (!emulate_next_free_us.compare_exchange_weak(start, end));
            const int64_t now = ggml_time_us();
            if (end > now) {
                std::this_thread::sleep_for(std::chrono::microseconds(end - now));
            }
        }
        const int64_t t_io = ggml_time_us() - t_io0;

        lk.lock();
        sl.slot_writing[w.slot]--;
        // the reservation can have died while reading only by dyn_suspend (a LOADING slot is never a victim)
        const bool still = w.gen == sl.slot_gen[w.slot];
        if (live && sl.slot_start_us[w.slot] == 0) { sl.slot_start_us[w.slot] = t_io0; }
        n_busy--;
        if (from_demand) { n_busy_demand--; }
        if (is_low) { n_busy_low--; (work_epoch.fetch_add(1), cv_work.notify_all()); }
        else if (slot_limits) { (work_epoch.fetch_add(1), cv_work.notify_all()); } // a slot freed: a held read may start

        stats.bytes_read += (int64_t) nread;
        stats.t_io_us    += t_io;
        if (nread > 0) {
            sl.lst.io_n++;
            sl.lst.io_start_us += t_start_wait;
            sl.lst.io_read_us  += t_io;
            if (from_demand) { sl.lst.io_demand_n++; sl.lst.io_demand_start_us += t_start_wait; }
        }

        if (!ok && !io_error.exchange(true)) {
            LLAMA_LOG_ERROR("%s: MoE expert streaming: expert %d read failed twice (errno %d); the next decode fails\n",
                    __func__, w.expert, errno);
        }
        if (still && --sl.slot_parts_left[w.slot] == 0) {
            // the last of its weights: the expert is usable
            sl.slot_claimed[w.slot] = 0;
            sl.slot_state[w.slot] = LLAMA_MOE_STREAM_SLOT_RESIDENT;
            sl.slot_done_us[w.slot] = ggml_time_us();
        }
        cv_done.notify_all();
    }
    lk.unlock();

    moe_aligned_free(staging);
}

// least valuable evictable slot: empty first, then coldest resident (min route hotness, oldest use
// as tiebreak); LOADING and keep slots are never candidates. returns -1 when no candidate exists
int32_t llama_moe_stream::pick_victim_locked(llama_moe_stream_layer & sl, const uint8_t * keep) const {
    if (sl.pf_borrowed && pf_borrow_active.load(std::memory_order_relaxed)) { return -1; }   // lent to the prefill staging
    int32_t v = -1;
    if (evict_reuse) {
        // least likely to be used again. The touched experts of this step were already stamped (last_use_step = step - 1)
        //   and are kept; "previous token" = last_use_step == step - 2
        float best = INFINITY;
        for (uint32_t s = 0; s < sl.n_slots; s++) {
            if ((keep && keep[s]) || sl.slot_state[s] == LLAMA_MOE_STREAM_SLOT_LOADING || sl.slot_writing[s] > 0) { continue; }
            if (sl.slot_state[s] == LLAMA_MOE_STREAM_SLOT_EMPTY) { return s; }
            const int32_t e = sl.slot_expert[s];
            // evict_rec_off: the previous token at recency 0, as the training of the weights counts it (see evict_rec_off)
            const int64_t step = sl.step + (evict_before_stop ? 1 : 0);   // see evict_before_stop
            const float rec  = (float) std::min<int64_t>(512, std::max<int64_t>(0, (step - 1) - sl.last_use_step[e] - evict_rec_off));
            const float prev = sl.last_use_step[e] == step - 2 ? 1.0f : 0.0f;
            float z = evict_w[0]*log1pf((float) sl.route_hotness[e]) - evict_w[1]*log1pf(rec) + evict_w[2]*prev;
            if (sl.reuse_tok >= decode_tok && (size_t) e < sl.reuse_lp.size()) { z += evict_w[3]*sl.reuse_lp[e]; }
            if (z < best) { best = z; v = (int32_t) s; }
        }
        return v;
    }

    for (uint32_t s = 0; s < sl.n_slots; s++) {
        if ((keep && keep[s]) || sl.slot_state[s] == LLAMA_MOE_STREAM_SLOT_LOADING || sl.slot_writing[s] > 0) {
            continue;
        }
        if (sl.slot_state[s] == LLAMA_MOE_STREAM_SLOT_EMPTY) {
            return s;
        }
        if (v < 0) {
            v = s;
            continue;
        }
        const uint32_t hs = sl.route_hotness[sl.slot_expert[s]];
        const uint32_t hv = sl.route_hotness[sl.slot_expert[v]];
        if (hs < hv || (hs == hv && sl.slot_last_use[s] < sl.slot_last_use[v])) {
            v = s;
        }
    }

    return v;
}

// bind expert -> slot and mark it LOADING: evict the slot's prior occupant, bump slot_gen (so any
// in-flight load for the old occupant is recognized as stale), and update the expert_slot index
void llama_moe_stream::reserve_slot_locked(llama_moe_stream_layer & sl, int32_t expert, int32_t slot) {
    if (sl.slot_expert[slot] >= 0) {
        sl.evict_step[sl.slot_expert[slot]]     = sl.step;
        sl.evict_seq[sl.slot_expert[slot]]      = ++sl.n_evict;
        sl.evict_was_pref[sl.slot_expert[slot]] = sl.slot_prefetched[slot];
        if (debug) {
            LLAMA_LOG_DEBUG("%s: layer %d: evict expert %d from slot %d\n", __func__, sl.il, sl.slot_expert[slot], slot);
        }
        sl.expert_slot.erase(sl.slot_expert[slot]);
    }

    sl.slot_expert[slot] = expert;
    sl.slot_state[slot]  = LLAMA_MOE_STREAM_SLOT_LOADING;
    sl.slot_prefetched[slot] = 0;
    sl.slot_gen[slot]++;
    sl.slot_last_use[slot] = ++sl.use_counter;
    sl.slot_issue_us[slot] = ggml_time_us();
    sl.slot_origin[slot]   = 0;
    sl.slot_start_us[slot] = 0;
    sl.slot_done_us[slot]  = 0;
    sl.expert_slot[expert] = slot;
    sl.seen[expert] = 1;
}

#if defined(__APPLE__)
// declared weak so the file also links without the Metal backend
extern "C" bool ggml_backend_buffer_is_metal_shared(ggml_backend_buffer_t buffer) __attribute__((weak_import));
#endif

// the expert cache memory can be written by the CPU directly (CPU buffers, or Metal shared storage on
//   unified memory, whose buffer type reports is_host = false): reads go straight into the slot.
//   Without this the Metal path read into a staging buffer and copied every expert.
static bool moe_cache_cpu_writable(const ggml_tensor * cache) {
    if (cache->buffer == nullptr) {
        return false;
    }
    if (ggml_backend_buffer_is_host(cache->buffer)) {
        return true;
    }
#if defined(__APPLE__)
    return ggml_backend_buffer_is_metal_shared != nullptr && ggml_backend_buffer_is_metal_shared(cache->buffer);
#else
    return false;
#endif
}

void llama_moe_stream::prefetch_locked(llama_moe_stream_layer & sl, const int32_t * pred, int64_t n_pred, const uint8_t * keep, bool to_demand) {
    for (int64_t i = 0; i < n_pred; i++) {
        const int32_t e = pred[i];
        if (e < 0 || (uint32_t) e >= sl.n_expert || sl.expert_slot.count(e)) {
            continue; // already resident or loading
        }
        // the victim must not be one this same prediction just reserved (those are loading) nor one in keep
        const int32_t v = pick_victim_locked(sl, keep);
        if (v < 0) {
            return;
        }
        reserve_slot_locked(sl, e, v);
        sl.slot_origin[v] = 1;
        sl.slot_prefetched[v] = 1;
        if (to_demand) {
            q_demand.push_back({ &sl, e, v, sl.slot_gen[v] });
        } else {
            q_prefetch.push_back({ &sl, e, v, sl.slot_gen[v] });
        }
        stats.n_prefetch++;
        sl.lst.prefetch++;
    }
    (work_epoch.fetch_add(1), cv_work.notify_all());
}

// coefficients of the reuse model (same traces as k_prob_w, which is declared before the constructor)
static const float k_reuse_w[3] = { 0.8572021f, -0.3774560f, -1.4517383f };

static inline float sigmoidf_(float z) {
    z = std::max(-50.0f, std::min(50.0f, z));
    return 1.0f / (1.0f + expf(-z));
}

// queue a prefetch; with prio_hi on, sure ones go ahead of every doubtful one still waiting
// the first prefetch a worker may start (end() = none): in deadline mode a doubtful item is skipped while
//   prio_low_max doubtful ones are reading; otherwise only the front is considered, as before
std::deque<llama_moe_stream_work>::iterator llama_moe_stream::prefetch_pick_locked() {
    // a read slot kept for demand loads (pf_active_max) holds the prefetches back
    if (n_busy - n_busy_demand >= pf_active_max) {
        return q_prefetch.end();
    }
    const int32_t low_max = prio_low_max;
    if (!edf) {
        return !q_prefetch.empty() && (!q_prefetch.front().low || n_busy_low < low_max) ? q_prefetch.begin() : q_prefetch.end();
    }
    // the key is computed NOW, with the current layer: an item queued two layers ahead (deadline 1 then) becomes the most
    //   urgent once its layer is next, and must pass the newer two-ahead items. Parts of a load already started go first
    //   (they used to be pushed to the front). Ties keep the arrival order.
    auto best = q_prefetch.end();
    std::tuple<int, int, int, int, int> kbest {};
    for (auto it = q_prefetch.begin(); it != q_prefetch.end(); ) {
        // a stale item (its slot was purged, passed or reused) would only be dropped by the worker that picks it
        if (edf_pick_prune) {
            const auto & sl = *it->sl;
            if (it->gen != sl.slot_gen[it->slot] || sl.slot_state[it->slot] != LLAMA_MOE_STREAM_SLOT_LOADING ||
                    sl.slot_expert[it->slot] != it->expert) {
                const bool was_best = best != q_prefetch.end();
                const auto ib = was_best ? best - q_prefetch.begin() : 0;
                it = q_prefetch.erase(it);
                if (was_best) { best = q_prefetch.begin() + ib; }
                continue;
            }
        }
        const int32_t d = deadline_of(*it);
        if (it->low && n_busy_low >= low_max) {
            ++it;
            continue;
        }
        // the next layer to decide first (sure before doubtful), then the rest (sure before doubtful, nearer first)
        const int band = d == 0 ? 0 : 1;
        const int part_tier = (it->part >= 0 && (!exact_drop_parts || !it->low)) ? 0 : 1;
        const auto k = std::make_tuple(part_tier, band, d == 0 ? (it->low ? 1 : 0) : 0, it->low ? 1 : 0, d);
        if (best == q_prefetch.end() || k < kbest) {
            best = it;
            kbest = k;
        }
        ++it;
    }
    return best;
}

void llama_moe_stream::push_prefetch_locked(const llama_moe_stream_work & w) {
    if (edf) {
        // A refinement of the old order (every sure prefetch before every doubtful one): the only prefetches that jump
        //   it are those for the NEXT layer to decide (deadline 0, due within ~1 ms), sure before doubtful; behind them
        //   sure before doubtful as before and, inside each class, the nearer layer first. The order is applied when a
        //   worker picks (prefetch_pick_locked, with the deadline of that moment); the queue itself is in arrival order
        q_prefetch.push_back(w);
    } else if (prio_hi > 0.0f && !w.low) {
        auto it = q_prefetch.begin();
        while (it != q_prefetch.end() && !it->low) { ++it; }
        q_prefetch.insert(it, w);
    } else {
        q_prefetch.push_back(w);
    }
}

void llama_moe_stream::ev_add(const char * fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    ev_lines.emplace_back(buf);
}

void llama_moe_stream::note_pred_locked(llama_moe_stream_layer & tgt, int kind, const int32_t * ids, int32_t n) {
    if (!pred_recall || kind < 0 || kind >= PK_COUNT) { return; }
    n = std::min<int32_t>(n, 32);
    std::copy(ids, ids + n, tgt.rc_ids[kind]);
    tgt.rc_n[kind] = n;
}

// at a decode remap (step already advanced, sl.uniq = the selected experts): score the pending predictions of this layer
void llama_moe_stream::recall_remap_locked(llama_moe_stream_layer & sl) {
    if (!pred_recall) { return; }
    const int32_t nu = (int32_t) sl.uniq.size();
    if (nu == 0) { return; }
    for (int k = 0; k < PK_COUNT; k++) {
        const int32_t n = sl.rc_n[k];
        if (n == 0) { continue; }
        int64_t h1 = 0, h2 = 0;
        for (const int32_t e : sl.uniq) {
            for (int32_t i = 0; i < std::min(n, 2*nu); i++) {
                if (sl.rc_ids[k][i] == e) { h2++; if (i < nu) { h1++; } break; }
            }
        }
        sl.rc_top1[k] += h1; sl.rc_top2[k] += h2; sl.rc_sel[k] += nu; sl.rc_count[k]++;
        sl.rc_n[k] = 0;
    }
}

void llama_moe_stream::recall_report() const {
    static const char * names[PK_COUNT] = { "n-1", "n-2", "n-3", "next-token", "sampled-token" };
    int64_t t1[PK_COUNT] = {0}, t2[PK_COUNT] = {0}, ts[PK_COUNT] = {0}, tc[PK_COUNT] = {0};
    for (const auto & sl : layers) {
        if (!sl) { continue; }
        std::string line;
        for (int k = 0; k < PK_COUNT; k++) {
            if (sl->rc_count[k] == 0) { continue; }
            t1[k] += sl->rc_top1[k]; t2[k] += sl->rc_top2[k]; ts[k] += sl->rc_sel[k]; tc[k] += sl->rc_count[k];
            char b[96];
            std::snprintf(b, sizeof(b), " %s %.1f/%.1f", names[k], 100.0*sl->rc_top1[k]/sl->rc_sel[k], 100.0*sl->rc_top2[k]/sl->rc_sel[k]);
            line += b;
        }
        if (!line.empty()) { LLAMA_LOG_INFO("pred_recall layer %d:%s\n", sl->il, line.c_str()); }
    }
    for (int k = 0; k < PK_COUNT; k++) {
        if (tc[k] == 0) { continue; }
        LLAMA_LOG_INFO("pred_recall total %s: top-n %.2f %% top-2n %.2f %% (%lld predictions)\n", names[k],
                100.0*t1[k]/ts[k], 100.0*t2[k]/ts[k], (long long) tc[k]);
    }
}

std::map<std::string, llama_moe_pred_blob_ref> & llama_moe_pred_blob_registry() {
    static std::map<std::string, llama_moe_pred_blob_ref> reg;
    return reg;
}

void llama_moe_stream::pred_cpu_load() {
    auto load = [&](const char * env, const char * kind, pred_cpu_file & f, int32_t & n_in, int32_t & n_out) {
        const char * path = std::getenv(env);
        // "model": the predictor is a vx.pred.<kind> tensor of the GGUF; map from the page that holds its first byte
        off_t start = 0, sz = -1;
        if (path != nullptr && std::strcmp(path, "model") == 0) {
            const auto & reg = llama_moe_pred_blob_registry();
            const auto it = reg.find(kind);
            if (it == reg.end()) { LLAMA_LOG_WARN("%s: %s=model but the GGUF has no vx.pred.%s\n", __func__, env, kind); return; }
            path = it->second.path.c_str(); start = (off_t) it->second.offset; sz = (off_t) it->second.size;
        }
        const int fd = path ? open(path, O_RDONLY) : -1;
        if (fd < 0) { return; }
        if (sz < 0) { sz = lseek(fd, 0, SEEK_END); }
        const off_t page  = (off_t) sysconf(_SC_PAGESIZE);
        const off_t base  = start / page * page;
        const size_t span = (size_t) (start - base + sz);
        void * m = mmap(nullptr, span, PROT_READ, MAP_SHARED, fd, base);
        close(fd);
        if (m == MAP_FAILED) { return; }
        const char * p = (const char *) m + (start - base);
        if (sz < 16 || memcmp(p, "VPR1", 4) != 0) { munmap(m, span); return; }
        int32_t h[3]; memcpy(h, p + 4, 12);
        f.map = m; f.size = span; f.rows.assign(layers.size(), nullptr);
        n_in = h[1]; n_out = h[2];
        size_t off = 16;
        for (int32_t l = 0; l < h[0]; l++) {
            int32_t has = 0; memcpy(&has, p + off, 4); off += 4;
            if (has) {
                if ((size_t) l < f.rows.size()) { f.rows[l] = (const uint16_t *) (p + off); }
                off += (size_t) h[1] * h[2] * 2;
            }
        }
    };
    load("LLAMA_MOE_PRED_ROUTER2_FILE", "n2", pc_f2, pc_n_in, pc_n_out);
    load("LLAMA_MOE_PRED_ROUTER3_FILE", "n3", pc_f3, pc_n_in, pc_n_out);
    LLAMA_LOG_INFO("%s: MoE n-2/n-3 predictions on the CPU (%d x %d, mapped files)\n", __func__, pc_n_out, pc_n_in);
    {
        int32_t r_out = 0;
        load("LLAMA_MOE_PRED_REUSE_CPU_FILE", "reuse", pc_fr, pc_r_in, r_out);
        if (pc_fr.map != nullptr && (pc_n_in == 0 || pc_n_out == 0)) { pc_n_in = pc_r_in - 1; pc_n_out = r_out; }
        if (pc_fr.map != nullptr && (pc_r_in != pc_n_in + 1 || r_out != pc_n_out)) {
            LLAMA_LOG_WARN("%s: LLAMA_MOE_PRED_REUSE_CPU_FILE is %d x %d, expected %d x %d (inputs + bias): ignored\n", __func__,
                           r_out, pc_r_in, pc_n_out, pc_n_in + 1);
            munmap(pc_fr.map, pc_fr.size); pc_fr = {};
        }
        if (pc_fr.map != nullptr) {
            LLAMA_LOG_INFO("%s: MoE reuse prediction for the eviction on the CPU (LLAMA_MOE_PRED_REUSE_CPU_FILE)\n", __func__);
        }
    }
}

void llama_moe_stream::pred_cpu_main() {
#if defined(__APPLE__)
    pthread_setname_np("moe-predcpu");
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    const int32_t ne = pc_n_out, nd = pc_n_in;
    std::vector<float> lg(ne);
    std::vector<float> lgb;   // logits of the columns of a small verification batch
    std::vector<int32_t> idx(ne);
    int32_t ids[prob_candidates];
    float   pr [prob_candidates];
    // out[r] = row r of m (stride floats per row, f16) . x[0..nd)
    auto matvec = [&](const uint16_t * m, size_t stride, const float * x, float * out) {
        for (int32_t r = 0; r < ne; r++) {
            const uint16_t * p = m + (size_t) r * stride;
#if defined(__ARM_NEON) && defined(__aarch64__)
            float32x4_t a = vdupq_n_f32(0), b = a;
            int32_t c = 0;
            for (; c + 8 <= nd; c += 8) {
                const float16x8_t v = vreinterpretq_f16_u16(vld1q_u16(p + c));
                a = vfmaq_f32(a, vcvt_f32_f16(vget_low_f16(v)),  vld1q_f32(x + c));
                b = vfmaq_f32(b, vcvt_f32_f16(vget_high_f16(v)), vld1q_f32(x + c + 4));
            }
            float acc = vaddvq_f32(vaddq_f32(a, b));
            for (; c < nd; c++) { acc += ggml_fp16_to_fp32(p[c]) * x[c]; }
            out[r] = acc;
#else
            float acc = 0.0f;
            for (int32_t c = 0; c < nd; c++) { acc += ggml_fp16_to_fp32(p[c]) * x[c]; }
            out[r] = acc;
#endif
        }
    };
    std::unique_lock<std::mutex> lk(mtx);
    for (;;) {
        pc_cv.wait(lk, [&]{ return pc_stop || !pc_q.empty() || !pc_rq.empty(); });
        if (pc_stop && pc_q.empty()) { break; }
        if (pc_q.empty()) {
            // nothing urgent: the reuse prediction of the oldest waiting layer (for its evictions until the next token ends)
            pred_cpu_job j = std::move(pc_rq.front());
            pc_rq.pop_front();
            if (j.tok + 1 < decode_tok || (size_t) j.il >= pc_fr.rows.size() || pc_fr.rows[j.il] == nullptr || !layer(j.il)) {
                pc_reuse_stale++;
                continue;
            }
            lk.unlock();
            const int64_t t0 = ggml_time_us();
            const uint16_t * m = pc_fr.rows[j.il];
            matvec(m, (size_t) pc_r_in, j.x.data(), lg.data());
            for (int32_t r = 0; r < ne; r++) {
                lg[r] = logf(std::max(lg[r] + ggml_fp16_to_fp32(m[(size_t) r * pc_r_in + nd]), 1e-3f));
            }
            const int64_t dt = ggml_time_us() - t0;
            lk.lock();
            auto * rl = layer(j.il);
            rl->reuse_lp.assign(lg.begin(), lg.end());
            rl->reuse_tok = j.tok + 1;
            pc_reuse_done++;
            pc_reuse_us += dt;
            continue;
        }
        pred_cpu_job j = std::move(pc_q.front());
        pc_q.pop_front();
        pc_wait_us += ggml_time_us() - j.t_enq;
        pc_jobs++;
        for (int d = 2; d <= 3; d++) {
            const int32_t t = j.il + d;
            const pred_cpu_file & f = d == 2 ? pc_f2 : pc_f3;
            if ((size_t) t >= layers.size() || (size_t) t >= f.rows.size() || f.rows[t] == nullptr || !layer(t)) { continue; }
            // targets 0-2 come from the previous token, but in a small verification batch (MTP) only for its first column: the
            //   draft columns also get the n-2 of layer 2 (LLAMA_MOE_PRED_CPU_T2=0 turns it off); the n-3 of layer 3 only runs
            //   in those batches (one token: layer 3 already has its n-2 and n-1)
            if (d == 2 ? !(ahead2_on(t) && (t >= 3 || (t == 2 && j.n_cols > 1 && pc_t2_batch))) : !(ahead3_graph(t) && (t >= 4 || j.n_cols > 1))) { continue; }
            if (pc_precheck && layer(t)->step != (d == 2 ? j.step2 : j.step3)) { pc_late++; pc_late_d[d]++; pc_skipped++; continue; }
            if (d == 3 && pc_n3_maxq >= 0 && (int32_t) pc_q.size() > pc_n3_maxq) { pc_n3_shed++; continue; }
            if (j.n_cols > 1) {
                // small verification batch: logits of every column, then one union pass (prefetch_prob_union_locked)
                lk.unlock();
                const int64_t t0 = ggml_time_us();
                lgb.resize((size_t) ne * j.n_cols);
                for (int32_t c = 0; c < j.n_cols; c++) { matvec(f.rows[t], (size_t) nd, j.x.data() + (size_t) c * nd, lgb.data() + (size_t) c * ne); }
                const int64_t dt = ggml_time_us() - t0;
                lk.lock();
                pc_us += dt;
                auto * nl = layer(t);
                if (nl->step != (d == 2 ? j.step2 : j.step3)) { pc_late++; pc_late_d[d]++; continue; }
                pc_done_d[d]++;
                pass3 = d == 3;
                prefetch_prob_union_locked(*nl, lgb.data(), (size_t) ne * sizeof(float), j.n_cols, 0, true);
                pass3 = false;
                pc_done++;
                continue;
            }
            lk.unlock();
            const int64_t t0 = ggml_time_us();
            const uint16_t * m = f.rows[t];
            matvec(m, (size_t) nd, j.x.data(), lg.data());
            float mx = lg[0];
            for (int32_t i = 1; i < ne; i++) { mx = std::max(mx, lg[i]); }
            float sum = 0.0f;
            for (int32_t i = 0; i < ne; i++) { sum += expf(lg[i] - mx); idx[i] = i; }
            const int32_t k = std::min<int32_t>(prob_candidates, ne);
            std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int32_t x, int32_t y) { return lg[x] > lg[y]; });
            for (int32_t q = 0; q < k; q++) { ids[q] = idx[q]; pr[q] = expf(lg[idx[q]] - mx) / sum; }
            const int64_t dt = ggml_time_us() - t0;
            lk.lock();
            pc_us += dt;
            auto * nl = layer(t);
            if (nl->step != (d == 2 ? j.step2 : j.step3)) { pc_late++; pc_late_d[d]++; continue; }   // its layer was already decided
            pc_done_d[d]++;
            { const int32_t n = (int32_t) layers.size(); const int32_t m = ((t - cur_il) % n + n) % n; pc_margin[std::min(m, 4)]++; }
            note_pred_locked(*nl, d == 2 ? PK_N2 : PK_N3, ids, k);
            pass3 = d == 3;
            prefetch_prob_locked(*nl, ids, pr, k, true);
            pass3 = false;
            pc_done++;
        }
        if (pc_reuse_on()) {
            if (j.n_cols > 1) {   // reuse prediction from the last column of a verification batch
                j.x.erase(j.x.begin(), j.x.begin() + (size_t) (j.n_cols - 1) * nd);
                j.n_cols = 1;
            }
            if (pc_rq.size() >= 2 * layers.size()) { pc_rq.pop_front(); pc_reuse_stale++; }
            pc_rq.push_back(std::move(j));
        }
    }
}

void llama_moe_stream::auto_tau_step_locked() {
    static const float grid[] = { 0.03f, 0.05f, 0.07f, 0.10f, 0.15f, 0.20f, 0.30f, 0.40f, 0.50f };
    const int32_t n_grid = (int32_t) (sizeof(grid)/sizeof(grid[0]));
    const int64_t now = ggml_time_us();
    if (at_t0 != 0 && now > at_t0) {
        const double util  = (double) (stats.t_io_us - at_io0) / ((double) n_io_threads * (double) (now - at_t0));
        const double npf   = (double) (stats.n_prefetch - at_pf0);
        const double used  = npf > 0 ? std::min(1.0, (double) (stats.n_prefetch_used - at_pfu0) / npf) : 1.0;   // uses can be of older prefetches
        const double stall = (double) (stats.t_stall_us - at_stall0) / 1000.0 / 32.0;   // ms per token
        const double miss  = (double) (stats.n_miss - at_miss0) / 32.0;
        const int32_t old  = auto_tau_idx;
        if (at_down_pending) {
            // a step down is kept only if it cut the wait (2026-11-20, 18 Pro Max: from 0.05 to 0.03 the misses stay, the
            //   reads double and the wait grows); otherwise undo it and do not go below again in this run
            at_down_pending = false;
            if (stall > 0.85 * at_down_stall && auto_tau_idx < n_grid - 1) {
                auto_tau_idx++;
                at_floor = auto_tau_idx;
            }
        } else if ((util > 0.70 || (npf > 32 && used < 0.30)) && auto_tau_idx < n_grid - 1) {
            auto_tau_idx++;
        } else if (stall > 0.30 && util < 0.45 && used >= 0.50 && auto_tau_idx > at_floor) {   // only while most prefetches pay off
            auto_tau_idx--;
            at_down_pending = true;
            at_down_stall   = stall;
        }
        if (auto_tau_idx != old) {
            prob_tau = grid[auto_tau_idx];
            auto_state_save_locked();
            LLAMA_LOG_INFO("%s: tok %lld: disk %.0f%% busy, prefetch %.0f%% used, wait %.2f ms/token, %.1f misses/token: tau %.2f -> %.2f\n",
                    __func__, (long long) decode_tok, util*100, used*100, stall, miss, grid[old], grid[auto_tau_idx]);
        }
    }
    at_t0 = now; at_io0 = stats.t_io_us; at_miss0 = stats.n_miss; at_pf0 = stats.n_prefetch;
    at_pfu0 = stats.n_prefetch_used; at_stall0 = stats.t_stall_us;
}

void llama_moe_stream::learn_step_locked() {
    // one bounded step per run from the slots at load (2026-11-20): each layer counts the misses whose expert was among its
    //   last 16 evictions (what 16 more slots would have saved, with this run's policy and predictors); the 6 layers that
    //   would save least give up to 16 slots each to the 6 that would save most. The next load starts from the result.
    //   Whole layers neither give nor take. Rewritten every 256 tokens so the step reflects the whole run so far
    //   (simulator, 35B, 4-5 runs from the standard curve: 2.57/2.16 -> 2.28/2.00 misses/token code/text; 18 by hand 2.47/2.11)
    const int32_t nl = (int32_t) layers.size();
    if (learn_w.size() != (size_t) nl) { return; }
    if (learn_w0.size() != (size_t) nl) { learn_w0 = learn_w; }
    std::vector<int32_t> mov;
    double tot = 0.0;
    for (int32_t il = 0; il < nl; il++) {
        if (!layers[il] || learn_w0[il] <= 0.0 || layers[il]->n_slots >= layers[il]->n_expert) { continue; }
        mov.push_back(il);
        tot += (double) layers[il]->lst.ghost;
    }
    if (mov.size() < 12 || tot < 64.0) { return; }   // too few misses so far to tell the layers apart
    std::stable_sort(mov.begin(), mov.end(), [&](int32_t a, int32_t b) { return layers[a]->lst.ghost < layers[b]->lst.ghost; });
    learn_w = learn_w0;
    const double step = 16.0, lo = 48.0;
    double give = 0.0;
    for (size_t i = 0; i < 6; i++) {
        const int32_t il = mov[i];
        const double d = std::max(0.0, std::min(step, learn_w[il] - lo));
        learn_w[il] -= d; give += d;
    }
    for (bool any = true; give > 0.0 && any; ) {
        any = false;
        for (size_t i = 0; i < 6 && give > 0.0; i++) {
            const int32_t il = mov[mov.size() - 1 - i];
            const double d = std::min({ step, (double) layers[il]->n_expert - learn_w[il], give });
            if (d > 0.0) { learn_w[il] += d; give -= d; any = true; }
        }
    }
    std::string out;
    for (int32_t il = 0; il < nl; il++) {
        char buf[32];
        snprintf(buf, sizeof(buf), "%s%.0f", il ? "," : "", learn_w[il]);
        out += buf;
    }
    if (FILE * f = fopen(learn_path.c_str(), "w")) {
        fprintf(f, "%s\n", out.c_str());
        fclose(f);
    }
    int64_t miss = 0, late = 0;
    for (int32_t il = 0; il < nl; il++) { if (layers[il]) { miss += layers[il]->lst.miss; late += layers[il]->lst.late; } }
    LLAMA_LOG_INFO("%s: tok %lld: %.2f misses + %.2f late per token so far; next run's slots %s\n", __func__, (long long) decode_tok,
            (double) miss / std::max<int64_t>(decode_tok, 1), (double) late / std::max<int64_t>(decode_tok, 1), out.c_str());
}

void llama_moe_stream::auto_state_save_locked() {
    if (auto_state_path.empty()) { return; }
    if (FILE * f = fopen(auto_state_path.c_str(), "w")) {
        static const float grid[] = { 0.03f, 0.05f, 0.07f, 0.10f, 0.15f, 0.20f, 0.30f, 0.40f, 0.50f };
        fprintf(f, "tau %.2f floor %.2f\n", prob_tau, grid[at_floor]);
        fclose(f);
    }
}

void llama_moe_stream::auto_tau_speed_locked() {
    static const float grid[] = { 0.03f, 0.05f, 0.07f, 0.10f, 0.15f, 0.20f, 0.30f, 0.40f, 0.50f };
    const int32_t n_grid = (int32_t) (sizeof(grid)/sizeof(grid[0]));
    const int64_t now = ggml_time_us();
    if (sp_t0 == 0 || decode_tok <= sp_tok0) { sp_t0 = now; sp_tok0 = decode_tok; return; }
    const double ms = (double) (now - sp_t0) / 1000.0 / (double) (decode_tok - sp_tok0);
    sp_t0 = now; sp_tok0 = decode_tok;
    if (sp_last_ms > 0.0 && ms > 2.5 * sp_last_ms) {   // a prefill inside the window: start the comparison again
        sp_phase = 0; prob_tau = grid[auto_tau_idx];
        return;
    }
    sp_last_ms = ms;
    if (sp_phase == 0) {
        sp_base_ms = ms;
        int32_t probe = auto_tau_idx + sp_dir;
        if (probe < 0 || probe >= n_grid) { sp_dir = -sp_dir; probe = auto_tau_idx + sp_dir; }
        prob_tau = grid[probe];
        sp_phase = 1;
        return;
    }
    const int32_t probe = auto_tau_idx + sp_dir;
    if (ms < 0.98 * sp_base_ms) {
        LLAMA_LOG_INFO("%s: tok %lld: tau %.2f %.2f ms/token, tau %.2f %.2f ms/token: tau %.2f\n", __func__, (long long) decode_tok,
                grid[auto_tau_idx], sp_base_ms, grid[probe], ms, grid[probe]);
        auto_tau_idx = probe;   // keep going the same way next time
        prob_tau = grid[auto_tau_idx];
        auto_state_save_locked();
    } else {
        sp_dir = -sp_dir;       // back, and the other way next time
    }
    prob_tau = grid[auto_tau_idx];
    sp_phase = 0;
}

bool llama_moe_stream::idle_ready_locked() const {
    return !q_idle.empty() && q_demand.empty() && q_prefetch.empty() && n_busy < idle_busy_max;
}

void llama_moe_stream::idle_promote_locked() {
    if (!idle_ready_locked()) { return; }
    // the nearest layer first (deadline as in the prefetch queue), the most probable inside it
    size_t bi = 0;
    for (size_t i = 1; i < q_idle.size(); i++) {
        const int32_t da = deadline_of_layer((int32_t) q_idle[i].sl->il), db = deadline_of_layer((int32_t) q_idle[bi].sl->il);
        if (da < db || (da == db && q_idle[i].p > q_idle[bi].p)) { bi = i; }
    }
    const idle_item w = q_idle[bi];
    q_idle.erase(q_idle.begin() + bi);
    auto & sl = *w.sl;
    if (sl.expert_slot.count(w.expert)) { return; }   // already resident or loading
    // the slot worth least: empty, else the resident with the lowest value of reuse; loading ones are never taken
    int32_t v = -1; float vv = INFINITY;
    for (uint32_t s = 0; s < sl.n_slots; s++) {
        float val;
        if (sl.slot_state[s] == LLAMA_MOE_STREAM_SLOT_LOADING || sl.slot_writing[s] > 0) { continue; }
        else if (sl.slot_state[s] == LLAMA_MOE_STREAM_SLOT_EMPTY) { val = -1.0f; }
        else {
            const int32_t e = sl.slot_expert[s];
            const float rec = (float) std::min<int64_t>(512, sl.step - sl.last_use_step[e]);
            // as in the passes: what a pass of this token predicted is worth its P
            const float pnow = sl.pass_step[e] == sl.step ? sl.pass_p[e] : 0.0f;
            val = std::max(pnow, 0.5f * sigmoidf_(k_reuse_w[0]*log1pf((float) sl.route_hotness[e]) + k_reuse_w[1]*log1pf(rec) + k_reuse_w[2]));
        }
        if (val < vv) { vv = val; v = (int32_t) s; }
    }
    if (v < 0 || vv >= w.p) { n_idle_rejected++; return; }   // nothing here is worth less than this candidate
    reserve_slot_locked(sl, w.expert, v);
    sl.slot_origin[v] = w.horizon;
    sl.slot_issue_p[v] = w.p;
    sl.slot_prefetched[v] = 1;
    sl.lst.cls_issued[std::min<int>(w.horizon, 3)][w.p >= 0.5f ? 0 : (w.p >= 0.15f ? 1 : 2)]++;
    push_prefetch_locked({ &sl, w.expert, v, sl.slot_gen[v], -1, true });
    stats.n_prefetch++;
    sl.lst.prefetch++;
    n_idle_issued++;
}

static inline int moe_p_class(float p) { return p >= 0.5f ? 0 : (p >= 0.15f ? 1 : 2); }

void llama_moe_stream::configure_qwen_prefetch() {
    const char * on = std::getenv("VX_QWEN_PREFETCH");
    if (!on || std::strcmp(on, "1") != 0) { return; }
    const char * names[] = { "VX_QWEN_PF_N1", "VX_QWEN_PF_N2", "VX_QWEN_PF_N3", "VX_QWEN_PF_XTOK" };
    auto params = std::make_unique<qwen_prefetch>();
    for (int h = 0; h < 4; ++h) {
        const char * s = std::getenv(names[h]);
        float * row = params->rows[h];
        for (int i = 0; i < 19; ++i) {
            char * end = nullptr;
            const float v = s ? std::strtof(s, &end) : 0.0f;
            if (!s || end == s || *end != (i < 18 ? ',' : '\0') || !(v >= -100.0f && v <= 100.0f) ||
                    (i == 0 && !(v > 0.0f && v < 1.0f))) {
                LLAMA_LOG_WARN("%s: invalid %s, keeping default prefetch policy\n", __func__, names[h]);
                return;
            }
            row[i] = v;
            s = end + 1;
        }
        row[0] = logf(row[0]) - logf(1.0f - row[0]);
    }
    qwen_pf = std::move(params);
    LLAMA_LOG_INFO("%s: Qwen4 batch admission enabled\n", __func__);
}

void llama_moe_stream::prefetch_prob_issue_locked(llama_moe_stream_layer & sl, const int32_t * cand_e, const float * cand_p,
        int32_t nc, bool ahead2, int32_t max_issue, int32_t issue_max, float tau_override, const bool * admit) {
    const int32_t horizon = pass3 ? 3 : (ahead2 ? 2 : 1);
    const float tau = tau_override > -1.5f ? tau_override : (ahead2 ? ahead2_tau_for(sl.il) : prob_tau_for(sl.il));
    nc = std::min<int32_t>(nc, prob_union_max);

    if (!ahead2) { // the miss diagnostics follow the one-layer-ahead candidates
        // one pass per row of a small batch: the candidates of the step are those of all its rows
        if (sl.last_cand_step != sl.step) { sl.last_cand_e.clear(); sl.last_cand_p.clear(); }
        sl.last_cand_e.insert(sl.last_cand_e.end(), cand_e, cand_e + nc);
        sl.last_cand_p.insert(sl.last_cand_p.end(), cand_p, cand_p + nc);
        sl.last_cand_step = sl.step;
    }

    // purge (LLAMA_MOE_STREAM_PURGE = p, 0 = off): a prefetch issued by a farther pass (n-3, n-2, next-token) that is still
    //   queued (no worker has claimed it) and that this nearer pass finds below p is dropped - the disk was going to read an
    //   expert this layer will likely not use. Its slot becomes empty (the generation bump makes the queued work stale)
    if (purge_p > 0.0f) {
        for (uint32_t s = 0; s < sl.n_slots; s++) {
            if (sl.slot_state[s] != LLAMA_MOE_STREAM_SLOT_LOADING || sl.slot_claimed[s] || sl.slot_origin[s] <= horizon ||
                    !sl.slot_prefetched[s]) {
                continue;
            }
            const int32_t e = sl.slot_expert[s];
            float pnow = 0.0f;
            for (int32_t i = 0; i < nc; i++) {
                if (cand_e[i] == e) { pnow = cand_p[i]; break; }
            }
            if (pnow >= purge_p) { continue; }
            const int o = std::min<int>(sl.slot_origin[s], 3), c = moe_p_class(sl.slot_issue_p[s]);
            sl.lst.cls_purged[o][c]++;
            sl.purge_step[e] = sl.step; sl.purge_o[e] = (uint8_t) o; sl.purge_c[e] = (uint8_t) c;
            sl.expert_slot.erase(e);
            sl.slot_expert[s] = -1;
            sl.slot_state[s]  = LLAMA_MOE_STREAM_SLOT_EMPTY;
            sl.slot_prefetched[s] = 0;
            sl.slot_gen[s]++;
            sl.lst.purged++;
        }
    }

    // value of keeping each slot: empty = -1, loading = +inf, resident = max(P now, 0.5*P reuse soon)
    std::vector<float> & val = sl.prob_val;
    val.resize(sl.n_slots);
    for (uint32_t s = 0; s < sl.n_slots; s++) {
        if (sl.slot_state[s] == LLAMA_MOE_STREAM_SLOT_LOADING || sl.slot_writing[s] > 0) { val[s] = INFINITY; continue; }
        if (sl.slot_state[s] == LLAMA_MOE_STREAM_SLOT_EMPTY) { val[s] = -1.0f; continue; }
        const int32_t e = sl.slot_expert[s];
        float pnow = 0.0f;
        for (int32_t i = 0; i < nc; i++) {
            if (cand_e[i] == e) { pnow = cand_p[i]; break; }
        }
        const float rec   = (float) std::min<int64_t>(512, sl.step - sl.last_use_step[e]);
        float reuse;
        if (evict_w_prob && sl.reuse_tok >= decode_tok && (size_t) e < sl.reuse_lp.size()) {
            // the eviction model with this token's reuse prediction (P of use in the next tokens)
            const float prev = sl.last_use_step[e] == sl.step - 1 ? 1.0f : 0.0f;
            const float rec_e = std::max(0.0f, rec - (float) evict_rec_off);
            reuse = sigmoidf_(evict_w[0]*log1pf((float) sl.route_hotness[e]) - evict_w[1]*log1pf(rec_e) + evict_w[2]*prev
                              + evict_w[3]*sl.reuse_lp[e] + evict_w[4]);
        } else {
            reuse = sigmoidf_(k_reuse_w[0]*log1pf((float) sl.route_hotness[e]) + k_reuse_w[1]*log1pf(rec) + k_reuse_w[2]);
        }
        val[s] = std::max(pnow, 0.5f*reuse);
    }

    if (idle_p > 0.0f) {   // this pass (nearer, or the same distance with fresher data) replaces what was waiting for the layer
        q_idle.erase(std::remove_if(q_idle.begin(), q_idle.end(), [&](const idle_item & w) { return w.sl == &sl; }), q_idle.end());
    }
    int32_t issued = 0;
    // event log: what became of each candidate (I issued, R already resident/loading, T below the threshold,
    //   X over the per-pass cap, V no slot to take)
    char disp[prob_union_max + 1];
    for (int32_t i = 0; i < nc; i++) { disp[i] = 'X'; }
    disp[nc] = 0;
    const bool ev = ev_active();
    const size_t ev_q = q_prefetch.size();
    const int32_t ev_busy = n_busy;
    for (int32_t i = 0; i < nc && i < issue_max && issued < max_issue; i++) {
        // Admission decisions need not be monotone in the original union score.
        if (!admit && cand_p[i] < tau) {
            for (int32_t j = i; j < nc; j++) { disp[j] = 'T'; }
            if (idle_p > 0.0f && tau >= 0.0f) {
                bool any = false;
                for (int32_t j = i; j < nc && cand_p[j] >= idle_p; j++) {
                    if (sl.expert_slot.count(cand_e[j])) { continue; }
                    q_idle.push_back({ &sl, cand_e[j], cand_p[j], (uint8_t) horizon });
                    n_idle_queued++;
                    any = true;
                }
                if (any) { (work_epoch.fetch_add(1), cv_work.notify_one()); }
            }
            break;
        }
        const int32_t e = cand_e[i];
        if (auto es = sl.expert_slot.find(e); es != sl.expert_slot.end()) {
            if (admit && cand_p[i] < tau) { disp[i] = 'T'; continue; }
            disp[i] = 'R';
            // deadline queue - a doubtful load still queued (e.g. from the two-ahead pass) that this pass finds
            //   sure becomes sure: it is no longer held back by prio_low_max and goes with the sure ones (never the reverse)
            const int32_t s = es->second;
            if (edf && prio_hi > 0.0f && cand_p[i] >= prio_hi &&
                    sl.slot_state[s] == LLAMA_MOE_STREAM_SLOT_LOADING && (edf_promote_parts || !sl.slot_claimed[s])) {
                bool promoted = false;
                for (auto & q : q_prefetch) {
                    if (q.sl == &sl && q.slot == s && q.gen == sl.slot_gen[s] && (edf_promote_parts || q.part < 0) && q.low) {
                        q.low = false;
                        sl.lst.promoted++;
                        promoted = true;
                    }
                }
                // a promoted item may have been held back by prio_low_max: a waiting worker can take it now
                if (promoted && edf_promote_parts) { (work_epoch.fetch_add(1), cv_work.notify_one()); }
            }
            continue; // already resident or loading
        }
        if (admit && !admit[i]) { disp[i] = 'T'; continue; }
        disp[i] = 'I';
        int32_t v = -1;
        for (uint32_t s = 0; s < sl.n_slots; s++) {
            // cold guard: a resident used in the last cold_guard tokens is not a victim for this pass
            if (cold_guard > 0 && val[s] >= 0.0f && val[s] != INFINITY && sl.slot_expert[s] >= 0 &&
                    sl.step - sl.last_use_step[sl.slot_expert[s]] <= cold_guard) { continue; }
            if (v < 0 || val[s] < val[v]) { v = (int32_t) s; }
        }
        if (v < 0 || val[v] == INFINITY) {
            disp[i] = 'V';
            break; // every slot is loading
        }
        if (val[v] >= 0.0f && cand_p[i] < val[v]) {
            disp[i] = 'V';
            continue; // the resident one is worth as much: keep it
        }
        reserve_slot_locked(sl, e, v);
        sl.slot_origin[v] = (uint8_t) horizon;
        sl.slot_issue_p[v] = cand_p[i];
        sl.lst.cls_issued[std::min(horizon, 3)][moe_p_class(cand_p[i])]++;
        if (ahead2) { sl.lst.a2_issued++; }
        sl.slot_prefetched[v] = 1;
        push_prefetch_locked({ &sl, e, v, sl.slot_gen[v], -1, prio_hi > 0.0f && cand_p[i] < prio_hi });
        stats.n_prefetch++;
        sl.lst.prefetch++;
        val[v] = INFINITY;
        issued++;
    }
    if (ev) {
        std::string cs;
        for (int32_t i = 0; i < nc; i++) {
            char b[40];
            std::snprintf(b, sizeof(b), " %d:%.2f%c", cand_e[i], cand_p[i], disp[i]);
            cs += b;
        }
        ev_add("P%d t=%.2f tok=%lld src=%d tgt=%d q=%zu busy=%d issued=%d |%s", horizon,
               ev_ms(ggml_time_us()), (long long) ev_tok, (int) sl.il - horizon, (int) sl.il, ev_q, ev_busy,
               issued, cs.c_str());
    }
    if (issued > 0) {
        (work_epoch.fetch_add(1), cv_work.notify_all());
    }
}

void llama_moe_stream::prefetch_prob_locked(llama_moe_stream_layer & sl, const int32_t * ids, const float * probs, int64_t n, bool ahead2) {
    if (sl.exact_known && drop_late_pass) { n_late_pass++; return; }
    n = std::min<int64_t>(n, (int64_t) prob_candidates);
    // the two-ahead pass issues at most its ahead2_k most probable candidates (all n value the residents)
    const int32_t issue_max = ahead2 ? ahead2_k_for(sl.il) : prob_candidates;
    const float * pw = hint_pass && prob_w_hint_set ? prob_w_hint : k_prob_w;

    // P(selected) of each candidate (ids come sorted by router logit, descending)
    int32_t cand_e[prob_candidates];
    float   cand_p[prob_candidates];
    int32_t nc = 0;
    for (int64_t i = 0; i < n; i++) {
        const int32_t e = ids[i];
        if (e < 0 || (uint32_t) e >= sl.n_expert) {
            continue;
        }
        const float rec  = (float) std::min<int64_t>(512, sl.step - sl.last_use_step[e]);
        const float prev = sl.last_use_step[e] == sl.step - 1 ? 1.0f : 0.0f;
        const float z = pw[0]*logf(std::max(probs[i], 1e-6f)) + pw[1]*(float) i
                      + pw[2]*log1pf((float) sl.route_hotness[e]) + pw[3]*log1pf(rec)
                      + pw[4]*prev + pw[5];
        cand_e[nc] = e;
        cand_p[nc] = sigmoidf_(z);
        sl.pass_p[e] = cand_p[nc];
        sl.pass_step[e] = sl.step;
        nc++;
    }
    // sort candidates by probability, descending (n <= 32: insertion sort)
    for (int32_t i = 1; i < nc; i++) {
        const int32_t e = cand_e[i]; const float p = cand_p[i];
        int32_t j = i - 1;
        while (j >= 0 && cand_p[j] < p) { cand_e[j + 1] = cand_e[j]; cand_p[j + 1] = cand_p[j]; j--; }
        cand_e[j + 1] = e; cand_p[j + 1] = p;
    }

    prefetch_prob_issue_locked(sl, cand_e, cand_p, nc, ahead2, 16, issue_max);
}

void llama_moe_stream::prefetch_prob_union_locked(llama_moe_stream_layer & sl, const float * base, size_t nb1, int64_t n_cols,
        int32_t row_off, bool ahead2) {
    if (sl.exact_known && drop_late_pass) { n_late_pass++; return; }
    const int32_t ne = (int32_t) sl.n_expert;
    GGML_ASSERT(ne <= 1024);
    const int32_t k = std::min<int32_t>(prob_candidates, ne);
    const float * pw = hint_pass && prob_w_hint_set ? prob_w_hint : k_prob_w;

    // The fitted rows cover only the Qwen4 trunk, k=2..5 and the reference thresholds.
    qwen_prefetch * qp = qwen_pf.get();
    if (qp && (ne != 256 || (uint32_t) sl.il >= n_layer_trunk || n_cols < 2 || n_cols > 5 || n_cols > mtp_batch_max ||
            step_tokens || idle_p > 0.0f || (hint_pass && (!ahead2 || prob_w_hint_set)) ||
            (ahead2 ? ahead2_tau_for(sl.il) != 0.5f : prob_tau_for(sl.il) != 0.5f || mtp_union_tau > 0.5f))) {
        qp = nullptr;
    }
    if (qp) {
        std::fill_n(qp->by_id, 256, qwen_prefetch::evidence{});
    }

    float p_union[1024];
    int32_t idx[1024];
    for (int32_t e = 0; e < ne; e++) { p_union[e] = 0.0f; }

    for (int64_t col = 0; col < n_cols; col++) {
        const float * l = (const float *) ((const char *) base + col * nb1) + row_off;
        float mx = l[0];
        for (int32_t i = 1; i < ne; i++) { mx = std::max(mx, l[i]); }
        float sum = 0.0f;
        for (int32_t i = 0; i < ne; i++) { sum += expf(l[i] - mx); }
        for (int32_t i = 0; i < ne; i++) { idx[i] = i; }
        std::partial_sort(idx, idx + k, idx + ne, [&](int32_t x, int32_t y) { return l[x] > l[y]; });
        for (int32_t i = 0; i < k; i++) {
            const int32_t e = idx[i];
            const float pr   = expf(l[e] - mx) / sum;
            const float rec  = (float) std::min<int64_t>(512, sl.step - sl.last_use_step[e]);
            const float prev = sl.last_use_step[e] == sl.step - 1 ? 1.0f : 0.0f;
            const float lp = logf(std::max(pr, 1e-6f));
            const float lh = log1pf((float) sl.route_hotness[e]);
            const float lr = log1pf(rec);
            const float z = pw[0]*lp + pw[1]*(float) i + pw[2]*lh + pw[3]*lr + pw[4]*prev + pw[5];
            const float pc = sigmoidf_(z);
            p_union[e] = 1.0f - (1.0f - p_union[e]) * (1.0f - pc);
            if (qp) {
                auto & a = qp->by_id[e];
                const float gap = l[e] - l[idx[7]];
                a.lp   = a.count ? std::max(a.lp, lp) : lp;
                a.gap  = a.count ? std::max(a.gap, gap) : gap;
                a.peak = std::max(a.peak, pc);
                a.rank = a.count ? std::min(a.rank, (uint8_t) i) : (uint8_t) i;
                a.loghot = lh;
                a.logrec = lr;
                a.count++;
                a.votes += i < 8;
            }
        }
    }

    int32_t nz = 0;
    for (int32_t e = 0; e < ne; e++) {
        if (p_union[e] > 0.0f) { idx[nz++] = e; }
    }
    const int32_t nc = std::min<int32_t>(nz, prob_union_max);
    std::partial_sort(idx, idx + nc, idx + nz, [&](int32_t x, int32_t y) { return p_union[x] > p_union[y]; });

    int32_t cand_e[prob_union_max];
    float   cand_p[prob_union_max];
    bool    admit[prob_union_max];
    const int h = hint_pass ? 3 : (pass3 ? 2 : (ahead2 ? 1 : 0));
    for (int32_t i = 0; i < nc; i++) {
        const int32_t e = idx[i];
        cand_e[i] = e;
        cand_p[i] = p_union[e];
        if (qp) {
            // Only admit experts absent at the start of this pass. Keep the union
            // for resident protection, purge, priority and the next pass's prior.
            admit[i] = false;
            if (!sl.expert_slot.count(e)) {
                const auto & a = qp->by_id[e];
                const float * w = &qp->rows[h][1];
                const float u = (float) sl.il / 39.0f;
                const float prior = sl.pass_step[e] == sl.step ? sl.pass_p[e] : 0.0f;
                const float z = w[n_cols-2] + w[4]*(a.lp + 5.0f) + w[5]*a.gap + w[6]*a.rank
                    + w[7]*a.count + w[8]*a.votes + w[9]*a.loghot + w[10]*a.logrec
                    + w[11]*(sl.last_use_step[e] == sl.step - 1) + w[12]*(sl.step - sl.evict_step[e] <= 4)
                    + w[13]*u + w[14]*u*u + w[15]*p_union[e] + w[16]*a.peak + w[17]*prior;
                admit[i] = z >= qp->rows[h][0];
            }
        }
        sl.pass_p[e] = cand_p[i];
        sl.pass_step[e] = sl.step;
    }

    const int32_t max_issue = std::min<int32_t>(32, 16 * (int32_t) n_cols);
    const int32_t issue_max = ahead2 ? std::min<int32_t>(prob_union_max, ahead2_k_for(sl.il) * (int32_t) n_cols) : prob_union_max;
    float tau_ov = -2.0f;
    if (!ahead2 && mtp_union_tau > 0.0f && n_cols >= 2) {
        const float base_tau = prob_tau_for(sl.il);
        if (base_tau >= 0.0f) {
            tau_ov = std::max(base_tau, mtp_union_tau);
        }
    }
    prefetch_prob_issue_locked(sl, cand_e, cand_p, nc, ahead2, max_issue, issue_max, tau_ov, qp ? admit : nullptr);
}

void llama_moe_stream::get_stats(llama_moe_stream_stats & out) const {
    std::lock_guard<std::mutex> lock(mtx);
    out.n_slots         = n_slots;
    out.cache_bytes     = size_bufs();
    out.n_calls         = stats.n_calls;
    out.n_hit           = stats.n_hit;
    out.n_miss          = stats.n_miss;
    out.n_miss_cold     = stats.n_miss_cold;
    out.t_stall_us      = stats.t_stall_us + stats.t_stall_wave_us;
    out.n_prefetch      = stats.n_prefetch;
    out.n_prefetch_used = stats.n_prefetch_used;
    out.bytes_read      = stats.bytes_read;
    out.t_io_us         = stats.t_io_us;
    out.t_in_us         = prof.t_in_us;
    out.t_gap_us        = prof.t_gap_us;
    out.n_gap           = prof.n_gap;
    out.n_select        = stats.n_select;
}

int32_t llama_moe_stream::get_layer_stats(llama_moe_stream_layer_stats * out, int32_t n_max) const {
    std::lock_guard<std::mutex> lock(mtx);
    int32_t n = 0;
    for (const auto & sl : layers) {
        if (!sl) { continue; }
        if (out && n < n_max) {
            out[n] = { sl->il, sl->n_slots, sl->lst.calls, sl->lst.hit, sl->lst.miss, sl->lst.late, sl->lst.stall_us,
                       sl->lst.prefetch, sl->lst.prefetch_used, sl->lst.ahead_sum, sl->lst.ahead_n,
                       /*cancelled (no cancellation since the v0.8 port) =*/ 0, sl->lst.late_queued, sl->lst.late_age_us, sl->lst.late_other_ahead, sl->lst.miss_not_cand,
                       sl->lst.miss_low_p, sl->lst.miss_pref_evicted, sl->lst.miss_evicted_recent, sl->lst.stall_late_us,
                       sl->lst.stale_ahead_sum, sl->lst.stale_ahead_n, sl->lst.late_busy_demand, sl->lst.late_busy_sure,
                       sl->lst.late_busy_low, sl->lst.io_n, sl->lst.io_start_us, sl->lst.io_read_us,
                       sl->lst.io_demand_n, sl->lst.io_demand_start_us,
                       sl->lst.a2_issued, sl->lst.a2_used, sl->lst.a2_late, sl->lst.promoted };
        }
        n++;
    }
    return n;
}

void llama_moe_stream::wave_gap_locked(int64_t t_now) {
    if (stats.t_wlast_end_us > 0 && t_now - stats.t_wlast_end_us < 100000) {
        stats.t_wgap_us += t_now - stats.t_wlast_end_us;
        stats.n_wgap++;
    }
}

void llama_moe_stream::reset_stats() {
    {
        std::lock_guard<std::mutex> lock(mtx);
        for (auto & sl : layers) { if (sl) { sl->lst = {}; sl->pf_calls = sl->pf_uniq = sl->pf_waves = sl->pf_hit = sl->pf_miss = sl->pf_stall_us = sl->pf_pred = 0; } }
    }
    std::lock_guard<std::mutex> lock(mtx);
    stats = {};
    prof  = {};
}

size_t llama_moe_stream::size_bufs() const {
    size_t size = 0;
    for (const auto & buf : bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }
    return size;
}

void llama_moe_stream::register_disk_rows(const ggml_tensor * meta, uint16_t file_idx, size_t offs) {
    GGML_ASSERT(ggml_n_dims(meta) <= 2);
    disk_rows.on       = true;
    disk_rows.type     = meta->type;
    disk_rows.ne0      = meta->ne[0];
    disk_rows.ne1      = meta->ne[1];
    disk_rows.row_size = ggml_row_size(meta->type, meta->ne[0]);
    disk_rows.file_idx = file_idx;
    disk_rows.offs     = offs;
    LLAMA_LOG_INFO("%s: %s kept on disk (%.2f MiB, %" PRId64 " rows of %zu bytes), rows read with pread per ubatch\n",
            __func__, ggml_get_name(meta), ggml_nbytes(meta)/1024.0/1024.0, meta->ne[1], disk_rows.row_size);
}

bool llama_moe_stream::read_disk_rows(const int32_t * rows, size_t n, uint8_t * dst) {
    GGML_ASSERT(disk_rows.on && disk_rows.file_idx < files.size());
    const int64_t t0 = ggml_time_us();
    llama_file & file = *files[disk_rows.file_idx];
    const bool   direct = file.has_direct_io();
    const size_t rs     = disk_rows.row_size;

    // a ubatch of the prefill asks for thousands of rows: split them over a few threads (positional reads, no shared
    //   state); a decode step asks for a handful and reads them here
    auto read_range = [&](size_t i0, size_t i1) -> bool {
        std::vector<uint8_t> staging_buf;
        uint8_t * staging = nullptr;
        if (direct) {
            staging_buf.resize(rs + 3*MOE_STREAM_DIRECT_ALIGN);
            staging = (uint8_t *) (((uintptr_t) staging_buf.data() + MOE_STREAM_DIRECT_ALIGN - 1) & ~(uintptr_t) (MOE_STREAM_DIRECT_ALIGN - 1));
        }
        for (size_t i = i0; i < i1; ++i) {
            GGML_ASSERT(rows[i] >= 0 && rows[i] < disk_rows.ne1);
            const size_t offs = disk_rows.offs + (size_t) rows[i]*rs;
            uint8_t * out = dst + i*rs;
            const uint8_t * p = llama_moe_stream_pread(file, direct ? staging : out, rs, offs, direct);
            if (p == nullptr) {
                return false;
            }
            if (p != out) {
                memcpy(out, p, rs);
            }
        }
        return true;
    };

    bool ok = true;
#ifdef __APPLE__
    // all rows at once on GCD's pool: a decode step reads 16 rows scattered over tens of GB, and one after another each
    //   waits a full disk round trip (~0.2 ms on the M1 Pro); the prefill reads its thousands of rows in chunks of 64
    const size_t chunk    = n <= 64 ? 1 : 64;
    const size_t n_chunks = (n + chunk - 1)/chunk;
    if (n_chunks <= 1) {
        ok = read_range(0, n);
    } else {
        std::atomic<bool> all_ok{true};
        std::atomic<bool> * all_ok_p = &all_ok;   // blocks copy what they capture
        dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
            if (!read_range(c*chunk, std::min(n, (c + 1)*chunk))) {
                all_ok_p->store(false);
            }
        });
        ok = all_ok.load();
    }
#else
    const size_t per_thread = 64;
    const size_t n_threads  = std::min<size_t>(8, (n + per_thread - 1)/per_thread);
    if (n_threads <= 1) {
        ok = read_range(0, n);
    } else {
        std::vector<std::thread> ths;
        std::vector<char> res(n_threads, 1);
        const size_t chunk = (n + n_threads - 1)/n_threads;
        for (size_t t = 0; t < n_threads; ++t) {
            const size_t i0 = t*chunk, i1 = std::min(n, i0 + chunk);
            ths.emplace_back([&, t, i0, i1] { res[t] = read_range(i0, i1); });
        }
        for (auto & th : ths) {
            th.join();
        }
        for (char r : res) {
            ok = ok && r;
        }
    }
#endif

    disk_rows_stats.n_calls++;
    disk_rows_stats.n_rows += (int64_t) n;
    disk_rows_stats.t_us   += ggml_time_us() - t0;
    return ok;
}

void llama_moe_stream::print_stats() const {
    std::lock_guard<std::mutex> lock(mtx);

    const int64_t n_touched = stats.n_hit + stats.n_miss;
    LLAMA_LOG_INFO("%s: moe stream: remap calls = %" PRId64 ", expert hits = %" PRId64 ", misses = %" PRId64 " (%" PRId64 " cold), hit rate = %.2f%%\n",
            __func__, stats.n_calls, stats.n_hit, stats.n_miss, stats.n_miss_cold,
            n_touched > 0 ? 100.0*stats.n_hit/n_touched : 0.0);
    if (disk_rows.on && disk_rows_stats.n_calls > 0) {
        LLAMA_LOG_INFO("%s: moe stream: disk rows = %" PRId64 " in %" PRId64 " ubatches, %.3f ms per ubatch\n", __func__,
                disk_rows_stats.n_rows.load(), disk_rows_stats.n_calls.load(), disk_rows_stats.t_us.load()/1000.0/disk_rows_stats.n_calls.load());
    }
    LLAMA_LOG_INFO("%s: moe stream: load stall = %.2f ms total (%.3f ms per remap call)\n",
            __func__, stats.t_stall_us/1000.0, stats.n_calls > 0 ? stats.t_stall_us/1000.0/stats.n_calls : 0.0);
    LLAMA_LOG_INFO("%s: moe stream: in remap = %.3f ms/call, between remaps = %.3f ms/gap (%" PRId64 " gaps)\n",
            __func__, stats.n_calls > 0 ? prof.t_in_us/1000.0/stats.n_calls : 0.0,
            prof.n_gap > 0 ? prof.t_gap_us/1000.0/prof.n_gap : 0.0, prof.n_gap);
    LLAMA_LOG_INFO("%s: moe stream: prefetch = %" PRId64 " issued, %" PRId64 " used (%.1f%%), read %.1f MiB in %.1f ms of I/O-thread time\n",
            __func__, stats.n_prefetch, stats.n_prefetch_used, stats.n_prefetch > 0 ? 100.0*stats.n_prefetch_used/stats.n_prefetch : 0.0,
            stats.bytes_read/1048576.0, stats.t_io_us/1000.0);
    {
        int64_t iss[4][3] = {}, usd[4][3] = {}, pur[4][3] = {}, reg[4][3] = {}, dp = 0;
        for (const auto & l : layers) {
            if (!l) { continue; }
            dp += l->lst.dropped_passed;
            for (int o = 0; o < 4; o++) { for (int c = 0; c < 3; c++) {
                iss[o][c] += l->lst.cls_issued[o][c]; usd[o][c] += l->lst.cls_used[o][c];
                pur[o][c] += l->lst.cls_purged[o][c]; reg[o][c] += l->lst.cls_regret[o][c];
            } }
        }
        static const char * cn[3] = { "P>=0.5", "0.15-0.5", "P<0.15" };
        for (int o = 1; o < 4; o++) { for (int c = 0; c < 3; c++) {
            if (iss[o][c] > 0) {
                LLAMA_LOG_INFO("%s: moe stream: pass n-%d %-8s issued %" PRId64 " used %" PRId64 " (%.1f%%) purged %" PRId64 " (needed after all %" PRId64 ")\n", __func__, o, cn[c],
                        iss[o][c], usd[o][c], 100.0*usd[o][c]/iss[o][c], pur[o][c], reg[o][c]);
            }
        } }
        if (pred_cpu) { LLAMA_LOG_INFO("%s: moe stream: n-2/n-3 on the CPU: %" PRId64 " passes, %" PRId64 " too late, %.0f us per pass\n", __func__, pc_done, pc_late, (pc_done + pc_late) > 0 ? (double) pc_us / (pc_done + pc_late) : 0.0); }
        if (pc_reuse_on()) { LLAMA_LOG_INFO("%s: moe stream: reuse prediction on the CPU: %" PRId64 " passes, %" PRId64 " dropped, %.0f us per pass\n", __func__, pc_reuse_done, pc_reuse_stale, pc_reuse_done > 0 ? (double) pc_reuse_us / pc_reuse_done : 0.0); }
        if (idle_p > 0.0f) { LLAMA_LOG_INFO("%s: moe stream: idle queue: queued %" PRId64 ", read %" PRId64 ", rejected %" PRId64 "\n", __func__, n_idle_queued, n_idle_issued, n_idle_rejected); }
        if (n_late_pass + n_late_hold > 0) { LLAMA_LOG_INFO("%s: moe stream: guesses that came after the exact list = %" PRId64 ", next-token rows = %" PRId64 "\n", __func__, n_late_pass, n_late_hold); }
        if (drop_passed) { LLAMA_LOG_INFO("%s: moe stream: dropped once their layer was decided = %" PRId64 "\n", __func__, dp); }
    }
    if (purge_p > 0.0f) {
        int64_t np = 0;
        for (const auto & l : layers) { if (l) { np += l->lst.purged; } }
        LLAMA_LOG_INFO("%s: moe stream: purged = %" PRId64 " queued prefetches dropped by a nearer pass (P < %.3f)\n", __func__, np, purge_p);
    }
    if (pf_reads > 0) {
        LLAMA_LOG_INFO("%s: moe stream: whole-layer prefill: %lld layer reads, %.1f MiB, wait %.1f ms; decode cache warmed with %lld experts in %.1f ms\n", __func__,
                (long long) pf_reads, pf_bytes / 1048576.0, pf_stall_us / 1000.0, (long long) pf_warm_copied, pf_warm_us / 1000.0);
    }
    if (stats.n_wave_calls > 0) {
        LLAMA_LOG_INFO("%s: moe stream: waves = %" PRId64 " (%" PRId64 " non-empty), preloads issued = %" PRId64 " (ready on arrival = %" PRId64 "), wave stall = %.2f ms\n",
                __func__, stats.n_wave_calls, stats.n_waves_run, stats.n_preload_issued, stats.n_preload_ready, stats.t_stall_wave_us/1000.0);
        LLAMA_LOG_INFO("%s: moe stream: wave stops: ids op %" PRId64 " x, %.1f ms (lock %.1f, plan %.1f, stage %.1f incl. disk wait, emit %.1f); mask op %" PRId64 " x, %.1f ms; between stops %" PRId64 " gaps, %.1f ms\n",
                __func__, stats.n_wave_calls, stats.t_wids_us/1000.0, stats.t_wids_lock_us/1000.0, stats.t_wids_plan_us/1000.0,
                stats.t_wids_stage_us/1000.0, stats.t_wids_emit_us/1000.0, stats.n_wmask, stats.t_wmask_us/1000.0, stats.n_wgap, stats.t_wgap_us/1000.0);
    for (const auto & l : layers) {
        if (!l || l->lst.calls == 0) { continue; }
        LLAMA_LOG_INFO("%s: moe stream: decode layer %2u: slots %3u, %" PRId64 " steps, hits %" PRId64 " misses %" PRId64 " (%.1f%%), late %" PRId64 ", wait %.1f ms, prefetch %" PRId64 " used %" PRId64 "\n",
                __func__, l->il, l->n_slots, l->lst.calls, l->lst.hit, l->lst.miss, 100.0 * l->lst.hit / std::max<int64_t>(1, l->lst.hit + l->lst.miss),
                l->lst.late, l->lst.stall_us / 1000.0, l->lst.prefetch, l->lst.prefetch_used);
    }
    for (const auto & l : layers) {
        if (!l || l->pf_calls == 0) { continue; }
        LLAMA_LOG_INFO("%s: moe stream: prefill layer %2u: slots %3u, %" PRId64 " calls, %.1f distinct/call, %.2f waves/call, hits %" PRId64 " misses %" PRId64 " (%.1f%%), wait %.1f ms, predicted %" PRId64 "\n",
                __func__, l->il, l->n_slots, l->pf_calls, (double) l->pf_uniq / l->pf_calls, (double) l->pf_waves / l->pf_calls,
                l->pf_hit, l->pf_miss, 100.0 * l->pf_hit / std::max<int64_t>(1, l->pf_hit + l->pf_miss), l->pf_stall_us / 1000.0, l->pf_pred);
    }
    }
}

// custom-op callback (single-threaded on ith 0): given the router's expert ids, ensure every touched
// expert is resident - reserving cache slots and demand-loading misses, stalling until they commit -
// then rewrite each id to its cache slot. this only relabels ids, so the same experts are computed
// in the same order; the result matches a non-streamed run (bit-exact when both paths use the same
// kernels, as on CUDA; a CPU build that repacks the non-streamed weights can differ in the last bits).
// the plain staircase pass (no probabilities): rows of selection scores for layers il+1..il+3
static void llama_moe_stream_staircase_locked(llama_moe_stream * mgr, int32_t il, const ggml_tensor * pred, int32_t app_pos = -1) {
    // the first streamed target among the rows (from lfm2moe layer 0 the row for the dense layer 1 is a placeholder)
    const llama_moe_stream_layer * first = nullptr;
    for (int32_t r = 1; r <= 4 && first == nullptr; r++) { first = mgr->ahead(il, app_pos, r); }
    if (first == nullptr) { return; }
    const int32_t tgt0_ne = (int32_t) first->n_expert;
    // staircase without probabilities (lfm2moe): rows of selection scores for layers il+1 .. il+4
    //   (sigmoid + expert bias, the model's own ranking); the n_prefetch best of il+1 and the ahead2_k best of the farther
    //   rows are loaded if not resident, nearest layer first
    GGML_ASSERT(ggml_is_contiguous(pred));
    const int32_t ne = tgt0_ne;
    GGML_ASSERT(ne <= 1024 && pred->ne[0] % ne == 0);
    const int64_t rows = pred->ne[0] / ne;
    int32_t idx[1024];   // up to 1024 experts (Qwen3.8: 512)
    for (int64_t r = 0; r < rows && r < 4; r++) {
        auto * tgt = mgr->ahead(il, app_pos, 1 + (int32_t) r);
        const int32_t k = (int32_t) std::min<int64_t>(r == 0 ? mgr->n_prefetch : mgr->ahead2_k, ne);
        if (tgt == nullptr || k <= 0) { continue; }
        const float * sc = (const float *) pred->data + r * ne;
        for (int32_t i = 0; i < ne; i++) { idx[i] = i; }
        const int32_t kn = mgr->pred_recall ? std::min<int32_t>(32, ne) : k;
        std::partial_sort(idx, idx + std::max(k, kn), idx + ne, [&](int32_t x, int32_t y) { return sc[x] > sc[y]; });
        if (mgr->pred_recall) { mgr->note_pred_locked(*tgt, r == 0 ? llama_moe_stream::PK_N1 : r == 1 ? llama_moe_stream::PK_N2 : llama_moe_stream::PK_N3, idx, kn); }
        mgr->prefetch_locked(*tgt, idx, k);
    }
}

// reads for the early layers of the next token from the rows of l0_from: one two-ahead-style pass per target layer that its policy
//   enables ("layer:K:tau" in AHEAD2_LAYERS; K = 0 turns it off); a small verification batch (n_cols > 1) takes the union of its columns
static void llama_moe_stream_xtok_issue_locked(llama_moe_stream * mgr, int32_t ne, const float * data, size_t nb1, int64_t a_ne1) {
    // Vortiax (2026-12-26): VX_XTOK_LAST_ONLY=1 uses only the last column (a_ne1 - 1) of a small verification batch for
    //   next-token early-layer prediction; earlier columns predict tokens that already ran in this same batch.
    const char * xlo_env = std::getenv("VX_XTOK_LAST_ONLY");
    const bool xtok_last_only = xlo_env != nullptr && atoi(xlo_env) != 0;
    if (a_ne1 > 1 && !xtok_last_only) {
        for (size_t j = 0; j < mgr->xtok_targets.size(); j++) {
            const int32_t tgt = mgr->xtok_targets[j];
            auto * nl = mgr->layer(tgt);
            const auto & kv = mgr->ahead2_k_layer;
            if (nl == nullptr || !mgr->ahead2_on(tgt) || (size_t) tgt >= kv.size() || kv[tgt] <= 0) { continue; }
            mgr->cold_guard = tgt >= 1 ? mgr->xtok_cold_steps : 0;
            mgr->hint_pass = true;
            mgr->prefetch_prob_union_locked(*nl, data, nb1, a_ne1, (int32_t) j * ne, true);
            mgr->hint_pass = false;
            mgr->cold_guard = 0;
        }
        return;
    }
    if (a_ne1 > 1) {
        data = (const float *) ((const char *) data + (a_ne1 - 1) * nb1);
    }
    {
        int32_t idx[1024];   // up to 1024 experts (Qwen3.8: 512)
        int32_t ids[llama_moe_stream::prob_candidates];
        float   pr [llama_moe_stream::prob_candidates];
        for (size_t j = 0; j < mgr->xtok_targets.size(); j++) {
            const int32_t tgt = mgr->xtok_targets[j];
            auto * nl = mgr->layer(tgt);
            // only targets with an explicit K ("layer:K:tau"): the plain "layer:tau" entries belong to the two-ahead pass
            const auto & kv = mgr->ahead2_k_layer;
            if (nl == nullptr || !mgr->ahead2_on(tgt) || (size_t) tgt >= kv.size() || kv[tgt] <= 0) { continue; }
            const float * l = data + j*ne;
            float mx = l[0];
            for (int32_t i = 1; i < ne; i++) { mx = std::max(mx, l[i]); }
            float sum = 0.0f;
            for (int32_t i = 0; i < ne; i++) { sum += expf(l[i] - mx); }
            for (int32_t i = 0; i < ne; i++) { idx[i] = i; }
            const int32_t k = std::min<int32_t>(llama_moe_stream::prob_candidates, ne);
            std::partial_sort(idx, idx + k, idx + ne, [&](int32_t x, int32_t y) { return l[x] > l[y]; });
            for (int32_t q = 0; q < k; q++) { ids[q] = idx[q]; pr[q] = expf(l[idx[q]] - mx) / sum; }
            mgr->note_pred_locked(*nl, llama_moe_stream::PK_X, ids, k);
            mgr->cold_guard = tgt >= 1 ? mgr->xtok_cold_steps : 0;
            mgr->hint_pass = true;
            mgr->prefetch_prob_locked(*nl, ids, pr, k, true);
            mgr->hint_pass = false;
            mgr->cold_guard = 0;
        }
    }
}

// the prediction passes of one stop (n-1, n-2, n-3, next-token early layers), with the manager lock held.
//   Called inline, or later from the pass thread with copies of the inputs when the stop had nothing to wait for (see
//   llama_moe_stream::defer_passes): same decisions in the same order, but the GPU does not wait for them
static void llama_moe_stream_passes_locked(llama_moe_stream * mgr, llama_moe_stream_layer * sl, bool decode1, int64_t a_ne1,
        const ggml_tensor * pred, const ggml_tensor * pred_p, const ggml_tensor * pred2, const ggml_tensor * pred2_p,
        const ggml_tensor * xtok, int32_t app_pos = -1) {
    if (pred != nullptr && pred->type == GGML_TYPE_F32 && !mgr->prob_policy) {
        llama_moe_stream_staircase_locked(mgr, (int32_t) sl->il, pred, app_pos);
    } else if (pred != nullptr && pred->type == GGML_TYPE_F32) {
        // fused prediction (LLAMA_MOE_STREAM_FUSED_PRED): raw router logits of layer il+1 (and of il+2 in the second
        //   half); softmax and top-k here instead of on the GPU, then the same probabilistic passes as before
        GGML_ASSERT(pred->nb[0] == sizeof(float));   // rows contiguous; columns nb[1] apart (stacked reuse rows after them)
        const int32_t ne = (int32_t) sl->n_expert;
        const int64_t n_cols = ggml_nrows(pred);
        GGML_ASSERT(ne <= 1024);
        if (n_cols > 1 && mgr->mtp_prefetch_union) {
            // small verification batch (MTP): combine columns with P_union = 1 - prod(1 - P_t) in one pass per horizon so
            //   earlier tokens cannot evict residents needed by later tokens in the same batch
            const float * base = (const float *) pred->data;
            if (auto * next = mgr->ahead((int32_t) sl->il, app_pos, 1); next && mgr->n_prefetch > 0 && pred->ne[0] >= ne) {
                mgr->prefetch_prob_union_locked(*next, base, pred->nb[1], n_cols, 0, false);
            }
            if (pred->ne[0] >= 2*ne && mgr->ahead2_k > 0) {
                if (auto * next2 = mgr->ahead((int32_t) sl->il, app_pos, 2)) {
                    mgr->prefetch_prob_union_locked(*next2, base, pred->nb[1], n_cols, ne, true);
                }
            }
            if (pred->ne[0] >= 3*ne && mgr->ahead2_k > 0 && sl->il + 3 < (int32_t) mgr->layers.size()) {
                if (auto * next3 = mgr->ahead((int32_t) sl->il, app_pos, 3)) {
                    mgr->pass3 = true;
                    mgr->prefetch_prob_union_locked(*next3, base, pred->nb[1], n_cols, 2*ne, true);
                    mgr->pass3 = false;
                }
            }
        } else {
        // one column per token of a small batch: the same passes for each, in order
        for (int64_t col = 0; col < n_cols; col++) {
        const float * lg = (const float *) ((const char *) pred->data + col * pred->nb[1]);
        int32_t idx[1024];   // up to 1024 experts (Qwen3.8: 512)
        int32_t ids[llama_moe_stream::prob_candidates];
        float   pr [llama_moe_stream::prob_candidates];
        auto topk = [&](const float * l, int32_t k) {
            float mx = l[0];
            for (int32_t i = 1; i < ne; i++) { mx = std::max(mx, l[i]); }
            float sum = 0.0f;
            for (int32_t i = 0; i < ne; i++) { sum += expf(l[i] - mx); }
            for (int32_t i = 0; i < ne; i++) { idx[i] = i; }
            std::partial_sort(idx, idx + k, idx + ne, [&](int32_t x, int32_t y) { return l[x] > l[y]; });
            for (int32_t j = 0; j < k; j++) { ids[j] = idx[j]; pr[j] = expf(l[idx[j]] - mx) / sum; }
        };
        if (auto * next = mgr->ahead((int32_t) sl->il, app_pos, 1); next && mgr->n_prefetch > 0 && pred->ne[0] >= ne) {
            if (decode1) {
                const bool looped = mgr->loop_edf && !mgr->app_order.empty() && app_pos >= 0;
                const int32_t stale_d = looped ? (int32_t) mgr->app_order.size() - 1 - app_pos : 0;
                for (const auto & w : mgr->q_prefetch) {
                    if (looped ? (mgr->deadline_of(w) >= stale_d) : (w.sl->il <= sl->il)) { next->lst.stale_ahead_sum++; }
                }
                next->lst.stale_ahead_n++;
            }
            const int32_t k = std::min<int32_t>(llama_moe_stream::prob_candidates, ne);
            topk(lg, k);
            if (decode1) { mgr->note_pred_locked(*next, llama_moe_stream::PK_N1, ids, k); }
            mgr->prefetch_prob_locked(*next, ids, pr, k);
        }
        if (pred->ne[0] >= 2*ne && mgr->ahead2_k > 0) {
            if (auto * next2 = mgr->ahead((int32_t) sl->il, app_pos, 2)) {
                const int32_t k2 = std::min<int32_t>(llama_moe_stream::prob_candidates, ne);
                topk(lg + ne, k2);
                if (decode1) { mgr->note_pred_locked(*next2, llama_moe_stream::PK_N2, ids, k2); }
                mgr->prefetch_prob_locked(*next2, ids, pr, k2, true);
            }
        }
        if (pred->ne[0] >= 3*ne && mgr->ahead2_k > 0 && sl->il + 3 < (int32_t) mgr->layers.size()) {
            // the three-ahead row (staircase) of the fused prediction
            if (auto * next3 = mgr->ahead((int32_t) sl->il, app_pos, 3)) {
                const int32_t k3 = std::min<int32_t>(llama_moe_stream::prob_candidates, ne);
                topk(lg + 2*ne, k3);
                if (decode1) { mgr->note_pred_locked(*next3, llama_moe_stream::PK_N3, ids, k3); }
                mgr->pass3 = true;
                mgr->prefetch_prob_locked(*next3, ids, pr, k3, true);
                mgr->pass3 = false;
            }
        }
        }
        }
    } else if (pred != nullptr && mgr->n_prefetch > 0) {
        GGML_ASSERT(pred->type == GGML_TYPE_I32 && ggml_is_contiguous(pred));
        if (auto * next = mgr->ahead((int32_t) sl->il, app_pos, 1)) {
            if (decode1) {
                const bool looped = mgr->loop_edf && !mgr->app_order.empty() && app_pos >= 0;
                const int32_t stale_d = looped ? (int32_t) mgr->app_order.size() - 1 - app_pos : 0;
                for (const auto & w : mgr->q_prefetch) {
                    if (looped ? (mgr->deadline_of(w) >= stale_d) : (w.sl->il <= sl->il)) { next->lst.stale_ahead_sum++; }
                }
                next->lst.stale_ahead_n++;
            }
            const int64_t n_pred_tok = pred->ne[0];
            const int64_t n_tok      = ggml_nrows(pred);
            if (pred_p != nullptr && n_tok == 1 && mgr->prob_policy) {
                GGML_ASSERT(pred_p->type == GGML_TYPE_F32 && ggml_is_contiguous(pred_p) && ggml_nelements(pred_p) == n_pred_tok);
                if (decode1) { mgr->note_pred_locked(*next, llama_moe_stream::PK_N1, (const int32_t *) pred->data, (int32_t) n_pred_tok); }
                mgr->prefetch_prob_locked(*next, (const int32_t *) pred->data, (const float *) pred_p->data, n_pred_tok);
            } else {
                const int64_t k = std::min<int64_t>(n_pred_tok, mgr->n_prefetch);
                for (int64_t t = 0; t < n_tok; t++) {
                    mgr->prefetch_locked(*next, (const int32_t *) pred->data + t*n_pred_tok, k);
                }
            }
        }
    }

    // two layers ahead from raw logits (cpu_topk): rows = n-2 target, and the n-3 one when stacked; softmax and top-k here
    if (pred2 != nullptr && mgr->pred_cpu && pred2->type == GGML_TYPE_F32 && a_ne1 >= 1 && a_ne1 <= 8 &&
            ggml_nelements(pred2) == mgr->pc_n_in * a_ne1 && (a_ne1 == 1 || mgr->mtp_prefetch_union)) {
        // the router input for the n-2/n-3 thread: it computes without the lock, the disk keeps reading. A small verification
        //   batch (MTP) hands every column; the thread combines them with P_union as the n-1 pass does
        GGML_ASSERT(ggml_is_contiguous(pred2));
        const float * x = (const float *) pred2->data;
        auto * l2 = mgr->ahead((int32_t) sl->il, app_pos, 2); auto * l3 = mgr->ahead((int32_t) sl->il, app_pos, 3);
        mgr->pc_q.push_back({ (int32_t) sl->il, std::vector<float>(x, x + mgr->pc_n_in * a_ne1), l2 ? l2->step : -1, l3 ? l3->step : -1, mgr->decode_tok, ggml_time_us(), (int32_t) a_ne1 });
        mgr->pc_qmax = std::max(mgr->pc_qmax, mgr->pc_q.size());
        if (!mgr->pc_thread.joinable()) { mgr->pc_thread = std::thread([mgr]{ mgr->pred_cpu_main(); }); }
        mgr->pc_cv.notify_one();
    } else if (pred2 != nullptr && pred2->type == GGML_TYPE_F32 && mgr->ahead2_k > 0 && mgr->prob_policy && a_ne1 == 1) {
        GGML_ASSERT(ggml_is_contiguous(pred2));
        const int32_t ne = (int32_t) sl->n_expert;
        GGML_ASSERT(ne <= 1024 && pred2->ne[0] == ne);
        const int64_t rows2 = ggml_nrows(pred2);
        const int32_t k2 = std::min<int32_t>(llama_moe_stream::prob_candidates, ne);
        int32_t idx[1024];   // up to 1024 experts (Qwen3.8: 512)
        int32_t ids2[llama_moe_stream::prob_candidates];
        float   pr2 [llama_moe_stream::prob_candidates];
        auto topk2 = [&](const float * l) {
            float mx = l[0];
            for (int32_t i = 1; i < ne; i++) { mx = std::max(mx, l[i]); }
            float sum = 0.0f;
            for (int32_t i = 0; i < ne; i++) { sum += expf(l[i] - mx); idx[i] = i; }
            std::partial_sort(idx, idx + k2, idx + ne, [&](int32_t x, int32_t y) { return l[x] > l[y]; });
            for (int32_t j = 0; j < k2; j++) { ids2[j] = idx[j]; pr2[j] = expf(l[idx[j]] - mx) / sum; }
        };
        const float * lg2 = (const float *) pred2->data;
        const int32_t tgt2 = sl->il + 2 < (int32_t) mgr->layers.size() ? (int32_t) sl->il + 2 : 0;
        // skip_gaps (NemoChonk): the second streamed layer, not il + 2 (blocks without experts in between)
        if (auto * next2 = mgr->skip_gaps ? mgr->ahead((int32_t) sl->il, app_pos, 2) : mgr->layer(tgt2)) {
            topk2(lg2);
            mgr->note_pred_locked(*next2, llama_moe_stream::PK_N2, ids2, k2);
            mgr->prefetch_prob_locked(*next2, ids2, pr2, k2, true);
        }
        if (rows2 == 2 && sl->il + 3 < (int32_t) mgr->layers.size()) {
            if (auto * next3 = mgr->ahead((int32_t) sl->il, app_pos, 3)) {
                topk2(lg2 + ne);
                mgr->note_pred_locked(*next3, llama_moe_stream::PK_N3, ids2, k2);
                mgr->pass3 = true;
                mgr->prefetch_prob_locked(*next3, ids2, pr2, k2, true);
                mgr->pass3 = false;
            }
        }
    } else if (pred2 != nullptr && pred2->type == GGML_TYPE_F32 && mgr->ahead2_k > 0 && mgr->prob_policy &&
            a_ne1 > 1 && a_ne1 <= 8 && mgr->mtp_prefetch_union && pred2->ne[1] == a_ne1) {
        GGML_ASSERT(ggml_is_contiguous(pred2));
        const int32_t ne = (int32_t) sl->n_expert;
        GGML_ASSERT(ne <= 1024 && pred2->ne[0] == ne);
        const int32_t tgt2 = sl->il + 2 < (int32_t) mgr->layers.size() ? (int32_t) sl->il + 2 : 0;
        if (auto * next2 = mgr->skip_gaps ? mgr->ahead((int32_t) sl->il, app_pos, 2) : mgr->layer(tgt2)) {
            mgr->prefetch_prob_union_locked(*next2, (const float *) pred2->data, pred2->nb[1], a_ne1, 0, true);
        }
    }

    // two layers ahead (full-attention target layers, decode): the most probable experts of layer il+2
    if (pred2 != nullptr && pred2_p != nullptr && pred2->type == GGML_TYPE_I32 && mgr->ahead2_k > 0 && mgr->prob_policy && a_ne1 == 1) {
        GGML_ASSERT(pred2->type == GGML_TYPE_I32 && ggml_is_contiguous(pred2));
        // staircase: a second row = the three-ahead prediction of layer il+3 (stacked with the n-2 one in the graph)
        const int64_t rows2 = ggml_nrows(pred2);
        GGML_ASSERT(pred2_p->type == GGML_TYPE_F32 && ggml_is_contiguous(pred2_p) && ggml_nelements(pred2_p) == pred2->ne[0]*rows2);
        // past the last layer the target is layer 0 of the next token (layer-0 prediction from l0_from)
        const int32_t tgt2 = sl->il + 2 < (int32_t) mgr->layers.size() ? (int32_t) sl->il + 2 : 0;
        if (auto * next2 = mgr->layer(tgt2)) {
            mgr->note_pred_locked(*next2, llama_moe_stream::PK_N2, (const int32_t *) pred2->data, (int32_t) pred2->ne[0]);
            mgr->prefetch_prob_locked(*next2, (const int32_t *) pred2->data, (const float *) pred2_p->data, pred2->ne[0], true);
        }
        if (rows2 == 2 && sl->il + 3 < (int32_t) mgr->layers.size()) {
            if (auto * next3 = mgr->ahead((int32_t) sl->il, app_pos, 3)) {
                mgr->note_pred_locked(*next3, llama_moe_stream::PK_N3, (const int32_t *) pred2->data + pred2->ne[0], (int32_t) pred2->ne[0]);
                mgr->pass3 = true;
                mgr->prefetch_prob_locked(*next3, (const int32_t *) pred2->data + pred2->ne[0],
                                          (const float *) pred2_p->data + pred2->ne[0], pred2->ne[0], true);
                mgr->pass3 = false;
            }
        }
    }

    // early layers of the NEXT token (stacked routers at l0_from): one two-ahead-style pass per target layer that its
    //   policy enables ("layer:K:tau" in AHEAD2_LAYERS; K = 0 turns it off)
    // Vortiax (2026-12-24, skip_gaps models): these reads wait until the next block has asked for its exact experts
    //   (llama_moe_stream_prefetch_exact): issued here they kept the workers busy and that block, the last one of the token, waited
    //   more than twice as long per expert as the others. VX_XTOK_HOLD=0 issues them here
    static const bool hold_on = [] { const char * v = std::getenv("VX_XTOK_HOLD"); return v == nullptr || atoi(v) != 0; }();
    const auto * hold_nl = hold_on && mgr->skip_gaps ? mgr->ahead((int32_t) sl->il, app_pos, 1) : nullptr;
    const bool hold = hold_nl != nullptr && !hold_nl->exact_known;   // already asked (this pass came late): nothing to wait for
    if (xtok != nullptr && hold_nl != nullptr && hold_nl->exact_known) { mgr->n_late_hold++; }
    if (xtok != nullptr && a_ne1 > 1 && a_ne1 <= 8 && mgr->prob_policy && mgr->mtp_prefetch_union) {
        // small verification batch (MTP): the next pass starts after any of its columns, so each target layer gets the union
        //   of the columns; the token hint keeps the last column (the one that follows when every draft is accepted)
        GGML_ASSERT(xtok->type == GGML_TYPE_F32 && ggml_is_contiguous(xtok));
        const int32_t ne = (int32_t) sl->n_expert;
        GGML_ASSERT(ne <= 1024 && xtok->ne[0] == ne * (int64_t) (mgr->xtok_targets.size() + mgr->tok_targets.size()));
        if (!mgr->tok_targets.empty()) {
            const float * xt = (const float *) ((const char *) xtok->data + (a_ne1 - 1) * xtok->nb[1]) + ne * (int64_t) mgr->xtok_targets.size();
            mgr->tok_x38.assign(xt, xt + ne * (int64_t) mgr->tok_targets.size());
            mgr->tok_x38_valid = true;
            const int64_t nt = ne * (int64_t) mgr->tok_targets.size();
            mgr->tok_x38_cols.resize((size_t) (nt * a_ne1));
            for (int64_t c = 0; c < a_ne1; c++) {
                const float * xc = (const float *) ((const char *) xtok->data + c * xtok->nb[1]) + ne * (int64_t) mgr->xtok_targets.size();
                std::copy(xc, xc + nt, mgr->tok_x38_cols.begin() + c * nt);
            }
            mgr->tok_x38_ncols = (int32_t) a_ne1;
        }
        if (hold) { mgr->hold_xtok(xtok, a_ne1); } else { llama_moe_stream_xtok_issue_locked(mgr, ne, (const float *) xtok->data, xtok->nb[1], a_ne1); }
    }
    if (xtok != nullptr && a_ne1 == 1 && mgr->prob_policy) {
        GGML_ASSERT(xtok->type == GGML_TYPE_F32 && ggml_is_contiguous(xtok));
        const int32_t ne = (int32_t) sl->n_expert;
        GGML_ASSERT(ne <= 1024 && xtok->ne[0] == ne * (int64_t) (mgr->xtok_targets.size() + mgr->tok_targets.size()));
        if (!mgr->tok_targets.empty()) {
            const float * xt = (const float *) xtok->data + ne * (int64_t) mgr->xtok_targets.size();
            mgr->tok_x38.assign(xt, xt + ne * (int64_t) mgr->tok_targets.size());
            mgr->tok_x38_valid = true;
            mgr->tok_x38_cols = mgr->tok_x38;
            mgr->tok_x38_ncols = 1;
        }
        if (hold) { mgr->hold_xtok(xtok, 1); } else { llama_moe_stream_xtok_issue_locked(mgr, ne, (const float *) xtok->data, xtok->nb[1], 1); }
    }

}

void llama_moe_stream::pass_thread_main() {
#if defined(__APPLE__)
    pthread_setname_np("moe-pass");
    // the deferred passes issue the prefetches: as soon as possible after the stop (otherwise they land late)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    std::unique_lock<std::mutex> lk(mtx);
    for (;;) {
        cv_pass.wait(lk, [&]{ return pass_stop || !pass_q.empty(); });
        if (pass_q.empty()) {
            break;
        }
        deferred_passes d = std::move(pass_q.front());
        pass_q.pop_front();
        const ggml_tensor * t[5];
        for (int k = 0; k < 5; k++) {
            if (d.has[k]) { d.t[k].data = d.buf[k].data(); t[k] = &d.t[k]; } else { t[k] = nullptr; }
        }
        llama_moe_stream_passes_locked(this, d.sl, d.decode1, d.a_ne1, t[0], t[1], t[2], t[3], t[4], d.app_pos);
        pass_running = false;
        cv_pass.notify_all();
    }
}

static void llama_moe_stream_remap_impl(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * pred,
        const ggml_tensor * pred_p, void * userdata,
        const ggml_tensor * pred2 = nullptr, const ggml_tensor * pred2_p = nullptr, const ggml_tensor * xtok = nullptr,
        const ggml_tensor * reuse = nullptr);

void llama_moe_stream_remap(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    ((llama_moe_stream_layer *) userdata)->mgr->pf_borrow_active.store(false);   // a graph without whole-layer prefill: the borrowed caches are the decode's again
    llama_moe_stream_remap_impl(dst, a, nullptr, nullptr, userdata);
}

void llama_moe_stream_prefetch_only(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata) {
    GGML_UNUSED(dst); GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    ((llama_moe_stream_dense_stop *) userdata)->mgr->pf_borrow_active.store(false);   // a graph without whole-layer prefill: the borrowed caches are the decode's again
    auto * ds = (llama_moe_stream_dense_stop *) userdata;
    auto * mgr = ds->mgr;
    std::unique_lock<std::mutex> lk(mgr->mtx);
    mgr->start_workers_locked();
    // VX_DENSE_STOP_PROB=0: as before (deadlines from the dense layer, the plain staircase that asks for the best k of each row
    //   without weighing what it evicts). Otherwise as at a streamed stop: the deadlines count from the next layer and, with
    //   the probabilistic policy, the rows go through the same top-k with probabilities and prefetch_prob_locked (tau, value
    //   of the residents), the farther rows as ahead2
    static const bool dense_prob = [] { const char * v = getenv("VX_DENSE_STOP_PROB"); return v == nullptr || atoi(v) != 0; }();
    if (!dense_prob) {
        mgr->cur_il = ds->il;
        llama_moe_stream_staircase_locked(mgr, ds->il, a);
        return;
    }
    mgr->cur_il = (ds->il + 1) % std::max<int32_t>(1, (int32_t) mgr->layers.size());
    const llama_moe_stream_layer * first = mgr->ahead(ds->il, -1, 1);
    if (!mgr->prob_policy || a->type != GGML_TYPE_F32 || first == nullptr) {
        llama_moe_stream_staircase_locked(mgr, ds->il, a);
        return;
    }
    GGML_ASSERT(ggml_is_contiguous(a));
    const int32_t ne = (int32_t) first->n_expert;
    GGML_ASSERT(ne <= 1024 && a->ne[0] % ne == 0);
    int32_t idx[1024];
    int32_t ids[llama_moe_stream::prob_candidates];
    float   pr [llama_moe_stream::prob_candidates];
    for (int64_t r = 0; r < a->ne[0] / ne && r < 3; r++) {
        auto * tgt = mgr->ahead(ds->il, -1, 1 + (int32_t) r);
        if (ds->next_streamed) {
            tgt = nullptr;
            for (int32_t j = ds->il + 1, n = 0; j < (int32_t) mgr->layers.size(); j++) {
                if (mgr->layer(j) != nullptr && n++ == r) { tgt = mgr->layer(j); break; }
            }
        }
        if (tgt == nullptr || (r == 0 ? mgr->n_prefetch : mgr->ahead2_k) <= 0) { continue; }
        const float * l = (const float *) a->data + r * ne;
        // softmax and top-k as in llama_moe_stream_passes_locked
        float mx = l[0];
        for (int32_t i = 1; i < ne; i++) { mx = std::max(mx, l[i]); }
        float sum = 0.0f;
        for (int32_t i = 0; i < ne; i++) { sum += expf(l[i] - mx); }
        for (int32_t i = 0; i < ne; i++) { idx[i] = i; }
        const int32_t k = std::min<int32_t>(llama_moe_stream::prob_candidates, ne);
        std::partial_sort(idx, idx + k, idx + ne, [&](int32_t x, int32_t y) { return l[x] > l[y]; });
        for (int32_t j = 0; j < k; j++) { ids[j] = idx[j]; pr[j] = expf(l[idx[j]] - mx) / sum; }
        if (r == 2) { mgr->pass3 = true; }
        mgr->prefetch_prob_locked(*tgt, ids, pr, k, r > 0);
        mgr->pass3 = false;
    }
}

void llama_moe_stream_prefetch_exact(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata) {
    GGML_UNUSED(dst); GGML_UNUSED(nth);
    if (ith != 0 || a == nullptr || a->type != GGML_TYPE_I32 || a->ne[1] > 8) {
        return;
    }
    auto * sl  = (llama_moe_stream_layer *) userdata;
    auto * mgr = sl->mgr;
    mgr->pf_borrow_active.store(false);
    std::unique_lock<std::mutex> lk(mgr->mtx);
    mgr->start_workers_locked();
    mgr->cur_il = sl->il;
    const int64_t k = a->ne[0];
    // Vortiax (2026-12-23): the experts of the exact list already in the cache are kept while the missing ones pick their
    //   victims. Without it, a missing expert could evict one this same token needs: an expert the n-1 has just prefetched
    //   was never used, so the reuse rule (no heat, the largest recency) took it first, and it came back as a synchronous
    //   miss at the stop (the n-1 doubled them, 0.75 -> 1.5 per token on the iPhone 18). Only what is read changes.
    //   VX_NEMOCHONK_EXACT_KEEP=0 restores the old choice
    static const bool keep_on = [] { const char * v = std::getenv("VX_NEMOCHONK_EXACT_KEEP"); return v == nullptr || atoi(v) != 0; }();
    thread_local std::vector<uint8_t> keep;
    if (keep_on) {
        keep.assign(sl->n_slots, 0);
        for (int64_t t = 0; t < a->ne[1]; ++t) {
            const int32_t * ids = (const int32_t *) ((const char *) a->data + t * a->nb[1]);
            for (int64_t i = 0; i < k; i++) {
                const auto it = sl->expert_slot.find(ids[i]);
                if (it != sl->expert_slot.end()) {
                    keep[it->second] = 1;
                }
            }
        }
    }
    // Vortiax (2026-12-23): the exact list settles what the n-1 left in the queue for this layer. Only what is read, and when,
    //   changes; the output does not.
    //   - VX_EXACT_PROMOTE (default on): an expert of the list still queued as doubtful becomes sure. Before, being already
    //     queued it was skipped here, and it waited behind the sure ones and the doubtful cap until the stop asked for it
    //   - VX_EXACT_DROP (default on): what is queued for this layer, not started and not in the list is dropped: it only took
    //     disk from the experts this block and the next ones wait for. Its slot is free again for the missing ones
    static const bool promote_on = [] { const char * v = std::getenv("VX_EXACT_PROMOTE"); return v == nullptr || atoi(v) != 0; }();
    static const bool drop_on    = [] { const char * v = std::getenv("VX_EXACT_DROP");    return v == nullptr || atoi(v) != 0; }();
    // Vortiax (2026-12-26): VX_EXACT_DEMAND=1 gives exact pre-attention router misses immediate q_demand priority
    //   (jumping ahead of speculative q_prefetch parts and bypassing pf_active_max). Only read order changes.
    const char * xd_env = std::getenv("VX_EXACT_DEMAND");
    const bool exact_demand = xd_env != nullptr && atoi(xd_env) != 0;
    if (promote_on || drop_on || exact_demand) {
        thread_local std::vector<uint8_t> wanted;
        wanted.assign(sl->n_expert, 0);
        for (int64_t t = 0; t < a->ne[1]; ++t) {
            const int32_t * ids = (const int32_t *) ((const char *) a->data + t * a->nb[1]);
            for (int64_t i = 0; i < k; i++) {
                if (ids[i] >= 0 && (uint32_t) ids[i] < sl->n_expert) { wanted[ids[i]] = 1; }
            }
        }
        if (exact_demand) {
            bool any_moved = false;
            for (auto it = mgr->q_prefetch.begin(); it != mgr->q_prefetch.end();) {
                if (it->sl == sl && it->gen == sl->slot_gen[it->slot] && wanted[it->expert]) {
                    auto item = *it;
                    item.low = false;
                    if (item.part >= 0) {
                        mgr->q_demand.push_front(item);
                    } else {
                        mgr->q_demand.push_back(item);
                    }
                    it = mgr->q_prefetch.erase(it);
                    sl->lst.promoted++;
                    any_moved = true;
                } else {
                    ++it;
                }
            }
            if (any_moved) {
                mgr->work_epoch.fetch_add(1);
                mgr->cv_work.notify_all();
            }
        } else if (promote_on) {
            bool any_promoted = false;
            for (auto & q : mgr->q_prefetch) {
                if (q.sl == sl && q.low && q.gen == sl->slot_gen[q.slot] && wanted[q.expert]) {
                    q.low = false;
                    sl->lst.promoted++;
                    any_promoted = true;
                }
            }
            if (any_promoted) {
                mgr->work_epoch.fetch_add(1);
                mgr->cv_work.notify_all();
            }
        }
        if (drop_on) {
            for (uint32_t s = 0; s < sl->n_slots; s++) {
                if (sl->slot_state[s] != LLAMA_MOE_STREAM_SLOT_LOADING || !sl->slot_prefetched[s]) { continue; }
                if (sl->slot_claimed[s] && !(mgr->exact_drop_parts && sl->slot_parts_left[s] > (uint8_t) sl->slot_writing[s])) { continue; }
                const int32_t e = sl->slot_expert[s];
                if (e < 0 || wanted[e]) { continue; }
                sl->expert_slot.erase(e);
                sl->slot_expert[s]     = -1;
                sl->slot_state[s]      = LLAMA_MOE_STREAM_SLOT_EMPTY;
                sl->slot_claimed[s]    = 0;
                sl->slot_parts_left[s] = 0;
                sl->slot_prefetched[s] = 0;
                sl->slot_gen[s]++;
                sl->lst.dropped_passed++;
            }
        }
    }
    static const bool step_fix = [] { const char * v = std::getenv("VX_EXACT_EVICT_STEP"); return v == nullptr || atoi(v) != 0; }();
    mgr->evict_before_stop = step_fix;
    for (int64_t t = 0; t < a->ne[1]; ++t) {
        // the list comes best first: a draft layer with draft_read_k only asks for its first ones
        const int64_t kr = sl->draft_read_k > 0 ? std::min<int64_t>(k, sl->draft_read_k) : k;
        mgr->prefetch_locked(*sl, (const int32_t *) ((const char *) a->data + t * a->nb[1]), kr, keep_on ? keep.data() : nullptr, exact_demand);
    }
    mgr->evict_before_stop = false;
    sl->exact_known = true;
    if (mgr->xt_hold_cols > 0) {   // the next-token reads held at the l0_from stop
        const int64_t nc = mgr->xt_hold_cols;
        mgr->xt_hold_cols = 0;
        llama_moe_stream_xtok_issue_locked(mgr, (int32_t) sl->n_expert, mgr->xt_hold.data(), mgr->xt_hold.size() / nc * sizeof(float), nc);
    }
}

void llama_moe_stream_remap_late(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    ((llama_moe_stream_layer *) userdata)->mgr->pf_borrow_active.store(false);   // a graph without whole-layer prefill: the borrowed caches are the decode's again
    auto * sl  = (llama_moe_stream_layer *) userdata;
    auto * mgr = sl->mgr;
    const ggml_tensor * a  = dst->src[0];
    const ggml_tensor * fb = dst->src[1];
    const int64_t n = ggml_nelements(a);
    const int32_t * ids = (const int32_t *) a->data;
    const int32_t * first = (const int32_t *) fb->data;
    int32_t * out = (int32_t *) dst->data;
    std::unique_lock<std::mutex> lk(mgr->mtx);
    bool any = false;
    for (int64_t i = 0; i < n; i++) { any = any || first[i] == -1; }
    if (any) {
        const int64_t t0 = ggml_time_us();
        mgr->cv_done.wait(lk, [&]{
            for (int64_t i = 0; i < n; i++) {
                if (first[i] != -1) { continue; }
                const auto it = sl->expert_slot.find(ids[i]);
                if (it != sl->expert_slot.end() && sl->slot_state[it->second] != LLAMA_MOE_STREAM_SLOT_RESIDENT) {
                    return false;
                }
            }
            return true;
        });
        mgr->stats.t_stall_us += ggml_time_us() - t0;
        sl->lst.stall_us += ggml_time_us() - t0;
    }
    for (int64_t i = 0; i < n; i++) {
        if (first[i] != -1) {
            out[i] = -1;
            continue;
        }
        const auto it = sl->expert_slot.find(ids[i]);
        out[i] = it != sl->expert_slot.end() ? it->second : 0;   // see the stale-callback note in llama_moe_stream_remap_impl
    }
}

void llama_moe_stream_remap_prefetch(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    ((llama_moe_stream_layer *) userdata)->mgr->pf_borrow_active.store(false);   // a graph without whole-layer prefill: the borrowed caches are the decode's again
    // src[3] is not used
    llama_moe_stream_remap_impl(dst, dst->src[0], dst->src[1], dst->src[2], userdata, dst->src[4], dst->src[5],
                                dst->src[6], dst->src[7]);
}

static void llama_moe_stream_remap_impl(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * pred,
        const ggml_tensor * pred_p, void * userdata,
        const ggml_tensor * pred2, const ggml_tensor * pred2_p, const ggml_tensor * xtok, const ggml_tensor * reuse) {
    auto * sl  = (llama_moe_stream_layer *) userdata;
    auto * mgr = sl->mgr;
    const int64_t t_enter = ggml_time_us();
    // reuse rows stacked at the end of each column of the fused prediction (llama_moe_stream::pred_reuse_stacked): two
    //   views over the same output, the prediction rows (the passes read columns with nb[1]) and the reuse rows
    ggml_tensor pred_v, reuse_v;
    if (const int32_t nr = mgr->pred_reuse_stacked_for(sl->il); nr > 0 && reuse == nullptr && pred != nullptr &&
            pred->type == GGML_TYPE_F32 && ggml_is_contiguous(pred) && pred->ne[0] > nr) {
        pred_v = *pred;
        pred_v.ne[0] = pred->ne[0] - nr;   // nb[1] stays: a column is still pred->ne[0] floats apart
        reuse_v = *pred;
        reuse_v.ne[0] = nr;
        reuse_v.data = (char *) pred->data + (size_t) pred_v.ne[0]*sizeof(float);
        pred  = &pred_v;
        reuse = &reuse_v;
    }
    struct prof_guard {
        llama_moe_stream * mgr; int64_t t_enter;
        ~prof_guard() {
            const int64_t t_exit = ggml_time_us();
            if (mgr->prof.t_last_exit > 0 && t_enter - mgr->prof.t_last_exit < 1000000) {
                mgr->prof.t_gap_us += t_enter - mgr->prof.t_last_exit;
                mgr->prof.n_gap++;
            }
            mgr->prof.t_in_us += t_exit - t_enter;
            mgr->prof.t_last_exit = t_exit;
        }
    } guard { mgr, t_enter };

    GGML_ASSERT(a->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(ggml_are_same_shape(a, dst));

    const int64_t n = ggml_nelements(a);

    const int32_t * ids = (const int32_t *) a->data;
          int32_t * out = (int32_t *) dst->data;

    std::unique_lock<std::mutex> lk(mgr->mtx);
    // the passes deferred by the previous stop run before this one, as they did when they were inline
    if (mgr->pass_running || !mgr->pass_q.empty()) {
        mgr->cv_pass.wait(lk, [&]{ return !mgr->pass_running && mgr->pass_q.empty(); });
    }

    // the execution position of this application (looped models: app_order), used for deadlines, token counting and passes
    const int32_t app_pos = mgr->advance_app((int32_t) sl->il);
    const bool decode1 = a->ne[1] == 1;
    if (decode1 || (mgr->mtp_defer_passes && a->ne[1] <= mgr->mtp_batch_max)) {
        const bool new_tok = (mgr->loop_edf && !mgr->app_order.empty() && app_pos >= 0)
            ? (app_pos <= mgr->last_app_pos)
            : ((int32_t) sl->il <= mgr->last_il);
        if (new_tok) { // a new decode token starts at the first streamed layer (or start of app_order)
            mgr->decode_tok++;
            if (!mgr->learn_path.empty() && mgr->decode_tok % 256 == 0) {
                mgr->learn_step_locked();
            }
            if (mgr->auto_tau && mgr->auto_speed && mgr->decode_tok > 160) {
                if (mgr->decode_tok % 64 == 0) {
                    mgr->auto_tau_speed_locked();   // then: follow the measured speed
                }
            } else if (mgr->auto_tau && mgr->decode_tok % 32 == 0) {
                mgr->auto_tau_step_locked();        // start: follow the disk
            }
            if (mgr->pc_stats && mgr->pred_cpu && mgr->decode_tok % 32 == 0) {
                const double jobs = (double) std::max<int64_t>(mgr->pc_jobs, 1), pas = (double) std::max<int64_t>(mgr->pc_done + mgr->pc_late, 1);
                LLAMA_LOG_INFO("[cpustats] tok %lld: jobs %lld, wait %.0f us/job, %.0f us/pass, n-2 %lld ok %lld late, n-3 %lld ok %lld late, "
                               "margin(layers) 0:%lld 1:%lld 2:%lld 3:%lld 4+:%lld, qmax %zu, reuse %lld done %lld stale %.0f us/pass, skipped %lld, n3 shed %lld\n",
                    (long long) mgr->decode_tok, (long long) mgr->pc_jobs, mgr->pc_wait_us / jobs, mgr->pc_us / pas,
                    (long long) mgr->pc_done_d[2], (long long) mgr->pc_late_d[2], (long long) mgr->pc_done_d[3], (long long) mgr->pc_late_d[3],
                    (long long) mgr->pc_margin[0], (long long) mgr->pc_margin[1], (long long) mgr->pc_margin[2], (long long) mgr->pc_margin[3],
                    (long long) mgr->pc_margin[4], mgr->pc_qmax, (long long) mgr->pc_reuse_done, (long long) mgr->pc_reuse_stale,
                    mgr->pc_reuse_us / (double) std::max<int64_t>(mgr->pc_reuse_done, 1), (long long) mgr->pc_skipped, (long long) mgr->pc_n3_shed);
            }
            // LLAMA_MOE_STREAM_IDLE_P_NOW (2026-11-12): the idle-queue threshold changed while running (the app closes the
            //   queue when the device is hot: there the GPU is the limit and the extra reads only add heat); read once per token
            if (const char * ipn = std::getenv("LLAMA_MOE_STREAM_IDLE_P_NOW")) {
                const float p = (float) std::atof(ipn);
                if (p != mgr->idle_p) {
                    mgr->idle_p = p;
                    mgr->q_idle.clear();
                }
            }
        }
        mgr->last_il = (int32_t) sl->il;
        if (app_pos >= 0) { mgr->last_app_pos = app_pos; }
    }
    // reuse prediction of the NEXT layer (src[7], decode): its log-softmax for that layer's evictions in this
    //   token (graph order puts this stop before that layer's); it expires with the token (decode_tok)
    if (reuse != nullptr && reuse->type == GGML_TYPE_F32) {
        if (auto * nl = mgr->ahead((int32_t) sl->il, app_pos, 1)) {
            const int64_t ne = reuse->ne[0];
            // a small batch has one row per token: the last one (the most recent state)
            const float * z = (const float *) ((const char *) reuse->data + (ggml_nrows(reuse) - 1) * reuse->nb[1]);
            const std::vector<float> * bias = (size_t) nl->il < mgr->pred_reuse_bias.size() &&
                    (int64_t) mgr->pred_reuse_bias[nl->il].size() == ne ? &mgr->pred_reuse_bias[nl->il] : nullptr;
            nl->reuse_lp.resize(ne);
            if (bias != nullptr) {
                // fraction of the next tokens in which each expert is used (file with a bias column): its log
                // skip_gaps (NemoChonk): a small batch averages its rows, the last one can be a draft that gets rejected
                const int64_t n_rows = mgr->skip_gaps ? ggml_nrows(reuse) : 1;
                if (n_rows > 1) {
                    for (int64_t e = 0; e < ne; e++) {
                        float sum = 0.0f;
                        for (int64_t t = 0; t < n_rows; t++) { sum += *(const float *) ((const char *) reuse->data + t * reuse->nb[1] + e * sizeof(float)); }
                        nl->reuse_lp[e] = logf(std::max(sum / (float) n_rows + (*bias)[e], 1e-3f));
                    }
                } else {
                    for (int64_t e = 0; e < ne; e++) { nl->reuse_lp[e] = logf(std::max(z[e] + (*bias)[e], 1e-3f)); }
                }
                nl->reuse_tok = INT64_MAX;   // refreshed at every stop of the previous layer, batches included
            } else {
                float mx = -INFINITY;
                for (int64_t e = 0; e < ne; e++) { mx = std::max(mx, z[e]); }
                double sum = 0.0;
                for (int64_t e = 0; e < ne; e++) { sum += std::exp((double) (z[e] - mx)); }
                const float lse = mx + (float) std::log(sum);
                for (int64_t e = 0; e < ne; e++) { nl->reuse_lp[e] = z[e] - lse; }
                nl->reuse_tok = mgr->decode_tok;
            }
        }
    }

    mgr->stats.n_calls++;
    // LLAMA_MOE_ROUTE_DUMP=<file> (analysis, 2026-11-10): every stop appends (layer, n_tokens, n_used, ids[n_used*n_tokens])
    //   as int32, for offline studies of expert use (e.g. speculative verification batches and the MTP layer)
    {
        static FILE * dump = [] {
            const char * path = std::getenv("LLAMA_MOE_ROUTE_DUMP");
            return path != nullptr && path[0] ? std::fopen(path, "ab") : (FILE *) nullptr;
        }();
        if (dump != nullptr) {
            const int32_t hdr[3] = { (int32_t) sl->il, (int32_t) a->ne[1], (int32_t) a->ne[0] };
            std::fwrite(hdr, sizeof(int32_t), 3, dump);
            std::fwrite(a->data, sizeof(int32_t), (size_t) ggml_nelements(a), dump);
            std::fflush(dump);
        }
    }
    mgr->start_workers_locked();
    // per-layer counters: single-token decode, and small batches up to LLAMA_MOE_STREAM_STATS_BATCH_MAX (speculative
    //   verification: the caller takes the difference around its decode)
    const bool cnt = decode1 || a->ne[1] <= mgr->stats_batch_max;
    if (cnt) { sl->lst.calls++; }
    // deadlines count from the NEXT layer to decide: this layer's router is resolving now, so a prefetch for it that has not
    //   started is either duplicated as a demand load or useless, and must go last, not first
    mgr->cur_il = ((int32_t) sl->il + 1) % std::max<int32_t>(1, (int32_t) mgr->layers.size());
    if (app_pos >= 0 && !mgr->app_order.empty()) {
        mgr->cur_app = (app_pos + 1) % (int32_t) mgr->app_order.size();
    }
    // event log: decode tokens are counted at the first streamed layer
    if (mgr->ev_on && decode1) {
        if (mgr->ev_first_il < 0) {
            for (int32_t l = 0; l < (int32_t) mgr->layers.size(); l++) {
                if (mgr->layers[l]) { if (mgr->ev_first_il < 0) { mgr->ev_first_il = l; } mgr->ev_last_il = l; }
            }
        }
        if (sl->il == mgr->ev_first_il) { mgr->ev_tok++; }
    }
    const bool ev = mgr->ev_active() && decode1;
    const int64_t ev_enter = ev ? ggml_time_us() : 0;
    if (ev && mgr->ev_t0 == 0) { mgr->ev_t0 = ev_enter; }
    struct ev_ex { int32_t e; char st; int32_t s; bool pref; };
    std::vector<ev_ex> ev_exs;
    const size_t ev_q0 = mgr->q_prefetch.size();
    const int32_t ev_busy0 = mgr->n_busy;

    // invalid expert ids (seen on iPhone after the GPU sat for minutes behind throttled reads: Metal gave up on
    //   the command buffer and this callback ran on stale data). Log and map everything to slot 0 instead of aborting
    for (int64_t i = 0; i < n; i++) {
        if (ids[i] < 0 || (uint32_t) ids[i] >= sl->n_expert) {
            LLAMA_LOG_ERROR("%s: layer %d: expert id %d at %lld invalid (stale host callback after a GPU failure?)\n",
                    __func__, sl->il, ids[i], (long long) i);
            mgr->stats.n_stale_wave++;
            for (int64_t j = 0; j < ggml_nelements(dst); j++) {
                out[j] = 0;
            }
            return;
        }
    }

    // distinct experts touched by this ubatch, in first-use order
    sl->touched.assign(sl->n_expert, 0);
    sl->uniq.clear();
    for (int64_t i = 0; i < n; i++) {
        const int32_t e = ids[i];
        GGML_ASSERT(e >= 0 && (uint32_t) e < sl->n_expert);
        if (!sl->touched[e]) {
            sl->touched[e] = 1;
            sl->uniq.push_back(e);
        }
    }

    if (sl->uniq.size() > sl->n_slots) {
        GGML_ABORT("MoE expert streaming: layer %d needs %zu distinct experts but the cache has only %u slots; "
                   "increase --moe-stream-cache or reduce the ubatch size (-ub)",
                sl->il, sl->uniq.size(), sl->n_slots);
    }

    // route hotness for eviction; halved periodically so a formerly-hot expert ages out
    for (const int32_t e : sl->uniq) {
        sat_inc(sl->route_hotness[e]);
        sl->last_use_step[e] = sl->step;
    }
    const int64_t step_inc = mgr->step_tokens && a->ne[1] > 1 && a->ne[1] <= mgr->mtp_batch_max ? a->ne[1] : 1;
    sl->step += step_inc;
    sl->exact_known = false;
    if (decode1) { mgr->recall_remap_locked(*sl); }
    if (mgr->hot_decay_interval > 0 && mgr->stats.n_calls % mgr->hot_decay_interval == 0) {
        for (auto & sl2 : mgr->layers) {
            if (sl2) {
                for (auto & h : sl2->route_hotness) {
                    h >>= 1;
                }
            }
        }
    }

    // classify the touched experts; reserve and enqueue demand loads in deterministic order
    std::fill(sl->keep.begin(), sl->keep.end(), 0);
    sl->demand_slots.clear();

    // two-batch stop (decode of one token, see llama_moe_stream::two_batch): no wait here, the experts that are not
    //   resident yet go to the second batch (llama_moe_stream_remap_late)
    const bool tb = sl->nowait || (a->ne[1] == 1 && mgr->two_batch_at(app_pos >= 0 ? app_pos : (int32_t) sl->il));
    bool waited = false;
    bool had_miss = false;
    const bool draft_skip = sl->draft_read_k > 0 && a->ne[1] == 1;   // one row: uniq keeps the order of the list, best first
    size_t rank = 0;
    for (const int32_t e : sl->uniq) {
        const auto it = sl->expert_slot.find(e);
        if (draft_skip && rank++ >= sl->draft_read_k &&
                (it == sl->expert_slot.end() || sl->slot_state[it->second] != LLAMA_MOE_STREAM_SLOT_RESIDENT)) { continue; }
        if (it != sl->expert_slot.end()) {
            const int32_t s = it->second;
            if (ev) { ev_exs.push_back({ e, sl->slot_state[s] == LLAMA_MOE_STREAM_SLOT_LOADING ? 'L' : 'H', s, sl->slot_prefetched[s] != 0 }); }
            if (sl->slot_state[s] == LLAMA_MOE_STREAM_SLOT_LOADING) {
                if (cnt) {
                    sl->lst.late_busy_demand += mgr->n_busy_demand;
                    sl->lst.late_busy_low    += mgr->n_busy_low;
                    sl->lst.late_busy_sure   += mgr->n_busy - mgr->n_busy_demand - mgr->n_busy_low;
                    sl->lst.late_age_us += ggml_time_us() - sl->slot_issue_us[s];
                    if (!sl->slot_claimed[s]) {
                        sl->lst.late_queued++;
                        for (const auto & w : mgr->q_prefetch) {
                            if (w.sl == sl && w.slot == s && w.gen == sl->slot_gen[s]) { break; }
                            if (w.sl != sl) { sl->lst.late_other_ahead++; }
                        }
                    }
                }
                mgr->q_demand.push_back({ sl, e, s, sl->slot_gen[s] });
                (mgr->work_epoch.fetch_add(1), mgr->cv_work.notify_one());
                waited = true;
                if (cnt) { sl->lst.late++; if (sl->n_evict - sl->evict_seq[e] < mgr->learn_ghost_n) { sl->lst.ghost++; } }
            } else if (cnt) {
                sl->lst.hit++;
            }
            if (sl->slot_prefetched[s]) {
                if (cnt && sl->slot_origin[s] == 2) {
                    sl->lst.a2_used++;
                    if (sl->slot_state[s] == LLAMA_MOE_STREAM_SLOT_LOADING) { sl->lst.a2_late++; }
                }
                if (cnt) { sl->lst.cls_used[std::min<int>(sl->slot_origin[s], 3)][moe_p_class(sl->slot_issue_p[s])]++; }
                sl->slot_prefetched[s] = 0;
                mgr->stats.n_prefetch_used++;
                if (cnt) { sl->lst.prefetch_used++; }
            }
            mgr->stats.n_hit++;
            sl->keep[s] = 1;
            sl->demand_slots.push_back(s);
        } else {
            int32_t v;
            while ((v = mgr->pick_victim_locked(*sl, sl->keep.data())) < 0) {
                // every allowed slot is loading; wait for a commit and retry
                mgr->cv_done.wait(lk);
            }
            if (!sl->seen[e]) {
                mgr->stats.n_miss_cold++;
            }
            if (cnt) {
                had_miss = true;
                // the prediction for this layer was made at the previous layer's stop of this token (step - 1:
                //   this layer's step was already advanced above)
                const int64_t this_token = sl->step - step_inc;
                if (sl->n_evict - sl->evict_seq[e] < mgr->learn_ghost_n) { sl->lst.ghost++; }
                if (sl->purge_step[e] == this_token) { sl->lst.cls_regret[sl->purge_o[e]][sl->purge_c[e]]++; }
                if (sl->evict_step[e] >= this_token && sl->evict_was_pref[e]) {
                    sl->lst.miss_pref_evicted++;
                } else if (sl->evict_step[e] >= this_token - 8) {
                    sl->lst.miss_evicted_recent++;
                } else if (sl->last_cand_step == this_token &&
                           std::find(sl->last_cand_e.begin(), sl->last_cand_e.end(), e) != sl->last_cand_e.end()) {
                    sl->lst.miss_low_p++;
                } else {
                    sl->lst.miss_not_cand++;
                }
            }
            mgr->reserve_slot_locked(*sl, e, v);
            if (ev) { ev_exs.push_back({ e, 'M', v, false }); }
            mgr->q_demand.push_back({ sl, e, v, sl->slot_gen[v] });
            (mgr->work_epoch.fetch_add(1), mgr->cv_work.notify_one());
            mgr->stats.n_miss++;
            if (cnt) { sl->lst.miss++; }
            waited = true;
            sl->keep[v] = 1;
            sl->demand_slots.push_back(v);
        }
    }

    if (mgr->idle_p > 0.0f) {   // this layer is decided: nothing waits for it any more
        auto & qi = mgr->q_idle;
        qi.erase(std::remove_if(qi.begin(), qi.end(), [&](const llama_moe_stream::idle_item & w) { return w.sl == sl; }), qi.end());
    }
    // LLAMA_MOE_STREAM_DROP_PASSED: this layer is decided; what is still queued for it and was not selected only takes disk
    //   from the next layers (otherwise it stays at the back of the queue, for the next token)
    // also the small verification batches of MTP (touched = the experts of every column)
    if (mgr->drop_passed && (decode1 || a->ne[1] <= mgr->mtp_batch_max)) {
        for (uint32_t s = 0; s < sl->n_slots; s++) {
            if (sl->slot_state[s] != LLAMA_MOE_STREAM_SLOT_LOADING || !sl->slot_prefetched[s]) { continue; }
            if (sl->slot_claimed[s] && !(mgr->exact_drop_parts && sl->slot_parts_left[s] > (uint8_t) sl->slot_writing[s])) { continue; }
            const int32_t e = sl->slot_expert[s];
            if (e < 0 || sl->touched[e]) { continue; }
            sl->expert_slot.erase(e);
            sl->slot_expert[s]     = -1;
            sl->slot_state[s]      = LLAMA_MOE_STREAM_SLOT_EMPTY;
            sl->slot_claimed[s]    = 0;
            sl->slot_parts_left[s] = 0;
            sl->slot_prefetched[s] = 0;
            sl->slot_gen[s]++;
            sl->lst.dropped_passed++;
        }
    }

    // the next layer's predicted experts load behind this layer's demand loads, while the GPU finishes
    //   this layer and runs the next layer's attention. A stop that waits does them now (hidden by the wait); one that does
    //   not hands copies of the inputs to the pass thread and lets the GPU go on (defer_passes)
    if (mgr->defer_passes && (!waited || tb) && (decode1 || (mgr->mtp_defer_passes && a->ne[1] <= mgr->mtp_batch_max))) {
        llama_moe_stream::deferred_passes d;
        d.sl = sl; d.decode1 = decode1; d.a_ne1 = a->ne[1]; d.app_pos = app_pos;
        const ggml_tensor * src[5] = { pred, pred_p, pred2, pred2_p, xtok };
        for (int k = 0; k < 5; k++) {
            d.has[k] = src[k] != nullptr;
            if (d.has[k]) {
                d.t[k] = *src[k];
                d.buf[k].resize(ggml_nbytes(src[k]));
                memcpy(d.buf[k].data(), src[k]->data, d.buf[k].size());
            }
        }
        mgr->pass_q.push_back(std::move(d));
        mgr->pass_running = true;
        if (!mgr->pass_thread.joinable()) {
            mgr->pass_thread = std::thread([mgr]{ mgr->pass_thread_main(); });
        }
        mgr->cv_pass.notify_all();
    } else {
        llama_moe_stream_passes_locked(mgr, sl, decode1, a->ne[1], pred, pred_p, pred2, pred2_p, xtok, app_pos);
    }

    if (waited && !tb) {
        const int64_t t0 = ggml_time_us();
        if (cnt) {
            sl->lst.ahead_sum += mgr->n_busy + (int64_t) mgr->q_prefetch.size();
            sl->lst.ahead_n++;
        }
        mgr->cv_done.wait(lk, [&]{
            for (const int32_t s : sl->demand_slots) {
                if (sl->slot_state[s] != LLAMA_MOE_STREAM_SLOT_RESIDENT) {
                    return false;
                }
            }
            return true;
        });
        mgr->stats.t_stall_us += ggml_time_us() - t0;
        if (cnt) {
            sl->lst.stall_us += ggml_time_us() - t0;
            if (!had_miss) { sl->lst.stall_late_us += ggml_time_us() - t0; }
        }
    }

    for (int64_t i = 0; i < n; i++) {
        const auto it = sl->expert_slot.find(ids[i]);
        if (draft_skip && (it == sl->expert_slot.end() || !sl->keep[it->second])) {   // not read (its slot may be another's by now)
            out[i] = -1;
            continue;
        }
        if (it == sl->expert_slot.end()) {
            // cannot happen while the graph runs normally (every selected expert was reserved above and
            //   kept); it does when a failed GPU command buffer still fires its host callbacks and two of
            //   them race on this layer. That decode is already lost: emit a valid slot instead of
            //   throwing out of a Metal listener thread (std::out_of_range → abort of the whole app)
            if (!mgr->warned_stale_remap) {
                mgr->warned_stale_remap = true;
                LLAMA_LOG_ERROR("%s: layer %d: expert %d not in cache (stale host callback after a GPU failure?)\n",
                        __func__, sl->il, ids[i]);
            }
            out[i] = 0;
            continue;
        }
        const int32_t s = it->second;
        sl->slot_last_use[s] = ++sl->use_counter;
        out[i] = tb && sl->slot_state[s] != LLAMA_MOE_STREAM_SLOT_RESIDENT ? -1 : s;
    }
    if (ev) {
        const int64_t t_exit = ggml_time_us();
        std::string xs;
        for (const auto & x : ev_exs) {
            char b[160];
            std::snprintf(b, sizeof(b), " %d:%c%c o%d iss=%.2f st=%.2f dn=%.2f", x.e, x.st, x.pref ? 'p' : '-',
                          (int) sl->slot_origin[x.s], mgr->ev_ms(sl->slot_issue_us[x.s]), mgr->ev_ms(sl->slot_start_us[x.s]),
                          mgr->ev_ms(sl->slot_done_us[x.s]));
            xs += b;
        }
        // rd/os: MiB read so far by the expert I/O threads / by the whole process (kernel counter) at the layer exit
        mgr->ev_add("R t=%.2f tok=%lld L=%d wait=%.2f exit=%.2f q=%zu busy=%d rd=%.3f os=%.3f |%s", mgr->ev_ms(ev_enter), (long long) mgr->ev_tok,
                    (int) sl->il, (double) (t_exit - ev_enter) / 1000.0, mgr->ev_ms(t_exit), ev_q0, ev_busy0,
                    mgr->stats.bytes_read / 1048576.0, llama_moe_stream_os_bytes_read() / 1048576.0, xs.c_str());
        if (mgr->ev_tok == mgr->ev_tok_to && sl->il == mgr->ev_last_il) {
            for (const auto & l : mgr->ev_lines) { std::fprintf(stderr, "[evlog] %s\n", l.c_str()); }
            std::fflush(stderr);
            mgr->ev_lines.clear();
            mgr->ev_on = false;
        }
    }
}

// stable per-wave userdata; grows lazily and records the per-wave expert capacity (set at build)
llama_moe_stream_wave * llama_moe_stream_layer::wave_userdata(int32_t wave, uint32_t capacity) {
    GGML_ASSERT(capacity >= 1 && capacity <= n_slots);
    plan_capacity = capacity;
    while ((size_t) wave >= wave_ud.size()) {
        auto ud = std::make_unique<llama_moe_stream_wave>();
        ud->sl   = this;
        ud->wave = (int32_t) wave_ud.size();
        wave_ud.push_back(std::move(ud));
    }
    return wave_ud[wave].get();
}

// wave 0 of a ubatch: record the distinct touched experts (sl.uniq, first-use order) and split them
// into consecutive groups of plan_capacity, one group per wave (sl.expert_wave[e] = e's wave)
void llama_moe_stream::plan_waves_locked(llama_moe_stream_layer & sl, const int32_t * ids, int64_t n) {
    stats.n_calls++;
    start_workers_locked();

    sl.touched.assign(sl.n_expert, 0);
    sl.uniq.clear();
    for (int64_t i = 0; i < n; i++) {
        const int32_t e = ids[i];
        GGML_ASSERT(e >= 0 && (uint32_t) e < sl.n_expert);
        if (!sl.touched[e]) {
            sl.touched[e] = 1;
            sl.uniq.push_back(e);
        }
    }

    // prefill (2026-11-26): the experts already resident first (stable order), so the first waves run without waiting and
    //   the misses land in the last waves, read while the earlier ones compute. LLAMA_MOE_STREAM_WAVE_RESIDENT_FIRST=0 keeps
    //   the order of appearance
    static const bool resident_first = [] { const char * v = getenv("LLAMA_MOE_STREAM_WAVE_RESIDENT_FIRST"); return v == nullptr || atoi(v) != 0; }();
    if (resident_first) {
        auto rank = [&](int32_t e) {
            const auto it = sl.expert_slot.find(e);
            return it == sl.expert_slot.end() ? 2 : sl.slot_state[it->second] == LLAMA_MOE_STREAM_SLOT_RESIDENT ? 0 : 1;
        };
        std::stable_sort(sl.uniq.begin(), sl.uniq.end(), [&](int32_t a2, int32_t b2) { return rank(a2) < rank(b2); });
    }
    GGML_ASSERT(sl.plan_capacity > 0);
    sl.expert_wave.assign(sl.n_expert, 0xff);
    for (size_t i = 0; i < sl.uniq.size(); i++) {
        GGML_ASSERT(i/sl.plan_capacity < 0xff);
        sl.expert_wave[sl.uniq[i]] = (uint8_t) (i/sl.plan_capacity);
    }
    sl.plan_n_waves   = (uint32_t) ((sl.uniq.size() + sl.plan_capacity - 1)/sl.plan_capacity);
    sl.plan_next_wave = 0;
    sl.pf_calls++; sl.pf_uniq += (int64_t) sl.uniq.size(); sl.pf_waves += sl.plan_n_waves;
}

// make wave w's expert slice (uniq[w*cap .. +count)) resident, waiting for its loads, and best-effort
// preload the next wave so its loads overlap this wave's compute. leaves sl.demand_slots = this wave's
// slots and sl.plan_pool = the resident parking pool (>= n_ids slots) the emit draws masked pairs from
void llama_moe_stream::stage_wave_locked(std::unique_lock<std::mutex> & lk, llama_moe_stream_layer & sl, int32_t w, uint32_t n_ids) {
    const size_t first = (size_t) w*sl.plan_capacity;
    const size_t count = first < sl.uniq.size() ? std::min<size_t>(sl.plan_capacity, sl.uniq.size() - first) : 0;

    std::fill(sl.keep.begin(), sl.keep.end(), 0);
    sl.demand_slots.clear();

    // a small final wave has fewer than n_ids own slots; borrow the rest from the previous wave's
    //   pool so every token row has n_ids distinct resident parking slots for its masked pairs
    std::vector<int32_t> borrowed;
    if (count < n_ids) {
        GGML_ASSERT(sl.plan_pool.size() >= n_ids - count);
        for (size_t i = 0; i < n_ids - count; i++) {
            borrowed.push_back(sl.plan_pool[i]);
            sl.keep[sl.plan_pool[i]] = 1; // parking slots must survive this wave's loads
        }
    }

    // protect the next wave's already-resident experts so this wave's victims do not evict them (only with room for two
    //   waves: with VX_WAVE_CAP_FULL a wave takes the whole cache and protecting the next one could leave no victim)
    const size_t nfirst = first + sl.plan_capacity;
    const size_t ncount = nfirst < sl.uniq.size() ? std::min<size_t>(sl.plan_capacity, sl.uniq.size() - nfirst) : 0;
    const bool   room2  = 2*(size_t) sl.plan_capacity + n_ids <= (size_t) sl.n_slots;
    for (size_t i = nfirst; room2 && i < nfirst + ncount; i++) {
        const auto it = sl.expert_slot.find(sl.uniq[i]);
        if (it != sl.expert_slot.end()) {
            sl.keep[it->second] = 1;
        }
    }

    // reserve and demand-load this wave's experts (per-expert, same path as the decode remap)
    bool waited = false;
    if (count > 0) {
        stats.n_waves_run++;
        for (size_t i = first; i < first + count; i++) {
            const int32_t e  = sl.uniq[i];
            const auto    it = sl.expert_slot.find(e);
            if (it != sl.expert_slot.end()) {
                // already in the cache (resident, or still loading from the previous wave's preload)
                const int32_t s = it->second;
                if (sl.slot_state[s] == LLAMA_MOE_STREAM_SLOT_LOADING) {
                    q_demand.push_back({ &sl, e, s, sl.slot_gen[s] }); // promote to demand, wait for it
                    (work_epoch.fetch_add(1), cv_work.notify_one());
                    waited = true;
                } else {
                    stats.n_preload_ready++; // resident from the previous wave's preload
                }
                stats.n_hit++; sl.pf_hit++;
                sl.keep[s] = 1;
                sl.demand_slots.push_back(s);
            } else {
                // miss: evict a non-kept slot and queue the load
                int32_t v;
                while ((v = pick_victim_locked(sl, sl.keep.data())) < 0) {
                    cv_done.wait(lk);
                }
                if (!sl.seen[e]) {
                    stats.n_miss_cold++;
                }
                sl.pf_miss++;
                reserve_slot_locked(sl, e, v);
                q_demand.push_back({ &sl, e, v, sl.slot_gen[v] });
                (work_epoch.fetch_add(1), cv_work.notify_one());
                stats.n_miss++;
                waited = true;
                sl.keep[v] = 1;
                sl.demand_slots.push_back(v);
            }
        }
    }

    // best-effort preload of the next wave so its loads overlap this wave's compute; never waits,
    //   whatever cannot be reserved now simply becomes the next wave's demand load
    static const bool preload = std::getenv("LLAMA_MOE_STREAM_NO_PRELOAD") == nullptr;   // read once (it was read per wave)
    if (preload) {
        for (size_t i = nfirst; i < nfirst + ncount; i++) {
            const int32_t e = sl.uniq[i];
            if (sl.expert_slot.find(e) != sl.expert_slot.end()) {
                continue;
            }
            const int32_t v = pick_victim_locked(sl, sl.keep.data());
            if (v < 0) {
                continue;
            }
            if (!sl.seen[e]) {
                stats.n_miss_cold++;
            }
            reserve_slot_locked(sl, e, v);
            sl.keep[v] = 1;
            q_demand.push_back({ &sl, e, v, sl.slot_gen[v] });
            (work_epoch.fetch_add(1), cv_work.notify_one());
            stats.n_preload_issued++;
        }
    }

    if (waited) {
        const int64_t t0 = ggml_time_us();
        cv_done.wait(lk, [&]{
            for (const int32_t s : sl.demand_slots) {
                if (sl.slot_state[s] != LLAMA_MOE_STREAM_SLOT_RESIDENT) {
                    return false;
                }
            }
            return true;
        });
        { const int64_t dt = ggml_time_us() - t0; stats.t_stall_wave_us += dt; sl.pf_stall_us += dt; }
    }

    // parking pool: this wave's own resident slots plus the borrowed ones (all keep-protected;
    //   the next same-layer reservation is ordered after this wave's GEMMs by the graph)
    sl.plan_pool = sl.demand_slots;
    sl.plan_pool.insert(sl.plan_pool.end(), borrowed.begin(), borrowed.end());
    GGML_ASSERT(sl.plan_pool.size() >= n_ids);
}

// write out[i] = the cache slot the GEMM should index for each (token, expert) pair of wave w, one
// token row at a time: pairs whose expert is in this wave get its real slot; the rest park on distinct
// resident pool slots (pool_used prevents a repeat within the row, required by the Metal kernel)
void llama_moe_stream::emit_wave_slots(llama_moe_stream_layer & sl, const int32_t * ids, int32_t * out,
        int32_t w, uint32_t n_ids, int64_t n_tok) {
    for (int64_t t = 0; t < n_tok; t++) {
        sl.pool_used.clear();

        // pass 1: pairs whose expert belongs to this wave -> that expert's real (resident) slot
        for (uint32_t kk = 0; kk < n_ids; kk++) {
            const int64_t i = t*n_ids + kk;
            const int32_t e = ids[i];
            GGML_ASSERT(sl.expert_wave[e] != 0xff);
            if (sl.expert_wave[e] == (uint8_t) w) {
                const int32_t s = sl.expert_slot.at(e);
                GGML_ASSERT(sl.slot_state[s] == LLAMA_MOE_STREAM_SLOT_RESIDENT);
                sl.slot_last_use[s] = ++sl.use_counter;
                out[i] = s;
                sl.pool_used.push_back(s);
            }
        }

        // pass 2: the remaining (masked) pairs -> the next pool slot not yet used in this row; with wave_neg -1, which the
        //   expert GEMMs (mul_mm_id map0, mul_mv_id) skip and write as zeros, and no mask op
        size_t pi = 0;
        for (uint32_t kk = 0; kk < n_ids; kk++) {
            const int64_t i = t*n_ids + kk;
            if (sl.expert_wave[ids[i]] == (uint8_t) w) {
                continue;
            }
            if (wave_neg) {
                out[i] = -1;
                continue;
            }
            while (std::find(sl.pool_used.begin(), sl.pool_used.end(), sl.plan_pool[pi]) != sl.pool_used.end()) {
                pi++;
                GGML_ASSERT(pi < sl.plan_pool.size());
            }
            GGML_ASSERT(sl.slot_state[sl.plan_pool[pi]] == LLAMA_MOE_STREAM_SLOT_RESIDENT);
            out[i] = sl.plan_pool[pi];
            sl.pool_used.push_back(sl.plan_pool[pi]);
            pi++;
        }
    }
}

// Custom-op callback for one pass of multi-pass prefill. When a ubatch touches more experts than the
// cache holds, build_moe_ffn runs the expert GEMMs in several waves; this runs once per wave (single-
// threaded on ith 0), in wave order. For wave w it makes that wave's expert slice resident (preloading
// the next wave), then writes the slot ids the GEMM indexes - see plan_waves_locked / stage_wave_locked
// / emit_wave_slots. The router's expert choice is untouched, so the output matches a non-streamed run.
void llama_moe_stream_wave_ids(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    ((llama_moe_stream_wave *) userdata)->sl->mgr->pf_borrow_active.store(false);   // a graph without whole-layer prefill: the borrowed caches are the decode's again

    auto * ud  = (llama_moe_stream_wave *) userdata;
    auto * sl  = ud->sl;
    auto * mgr = sl->mgr;

    const int32_t w = ud->wave;

    const ggml_tensor * a = dst->src[0]; // contiguous selected ids
    GGML_ASSERT(a->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(a));
    GGML_ASSERT(dst->data != a->data); // the emit must not clobber the ids other waves read

    const int64_t   n   = ggml_nelements(a);
    const int32_t * ids = (const int32_t *) a->data;
          int32_t * out = (int32_t *) dst->data;

    const int64_t t_in = ggml_time_us();
    std::unique_lock<std::mutex> lk(mgr->mtx);
    const int64_t t_locked = ggml_time_us();
    mgr->stats.t_wids_lock_us += t_locked - t_in;
    mgr->wave_gap_locked(t_in);


    mgr->stats.n_wave_calls++;

    // the ids must be valid and, after wave 0, belong to this ubatch's plan; if something rewrote them
    //   between waves (a crash seen on iPhone: garbage expert ids at a later wave), log it and emit slot 0
    //   instead of indexing out of bounds. The result of this ubatch is then wrong, but the app survives
    for (int64_t i = 0; i < n; i++) {
        const bool bad = ids[i] < 0 || (uint32_t) ids[i] >= sl->n_expert ||
            (w > 0 && sl->expert_wave[ids[i]] == 0xff);
        if (bad) {
            LLAMA_LOG_ERROR("%s: layer %d wave %d: expert id %d at %lld invalid (ids rewritten between waves?)\n",
                    __func__, sl->il, w, ids[i], (long long) i);
            mgr->stats.n_stale_wave++;
            for (int64_t j = 0; j < ggml_nelements(dst); j++) {
                out[j] = 0;
            }
            sl->plan_next_wave = w + 1;
            return;
        }
    }

    if (w == 0) {
        const int32_t app_pos = mgr->advance_app((int32_t) sl->il);
        // looped models (VX_LOOP_EDF): the deadlines of the prefill waves follow the execution order. The other models keep
        //   the deadlines of the latest stop, as before (moving cur_il here is unmeasured for them)
        if (mgr->loop_edf && app_pos >= 0 && !mgr->app_order.empty()) {
            mgr->cur_il  = ((int32_t) sl->il + 1) % std::max<int32_t>(1, (int32_t) mgr->layers.size());
            mgr->cur_app = (app_pos + 1) % (int32_t) mgr->app_order.size();
        }
        mgr->plan_waves_locked(*sl, ids, n);
        // prefill prediction for the next layer (see build_moe_ffn): count its predicted experts over the batch and queue the
        //   missing ones, most wanted first, up to one wave of its capacity; its predicted residents are kept from eviction
        const ggml_tensor * pr = dst->src[1];
        llama_moe_stream_layer * nx = (mgr->loop_edf && !mgr->app_order.empty())
            ? mgr->ahead((int32_t) sl->il, app_pos, 1)
            : mgr->layer((int32_t) sl->il + 1);
        // slots left out of the prediction for the layer's own demand: 8 (as measured so far), LLAMA_MOE_STREAM_PF_RESERVE=n,
        //   or =k for the experts per token of the model (6 in Kolibri, 8 in Qwen 35B; 2026-11-29, to measure)
        static const int pf_reserve_env = [] {
            const char * v = getenv("LLAMA_MOE_STREAM_PF_RESERVE");
            return v == nullptr ? 8 : (v[0] == 'k' ? -1 : atoi(v));
        }();
        const uint32_t pf_reserve = pf_reserve_env < 0 ? (uint32_t) dst->src[0]->ne[0] : (uint32_t) pf_reserve_env;
        if (pr != nullptr && pr->type == GGML_TYPE_I32 && nx != nullptr && nx->n_slots > pf_reserve && nx->n_slots < nx->n_expert) {
            // pr is usually the view of ggml_argsort_top_k: ne[0] = k but rows nb[1] apart (the full argsort row), so walk it
            //   with its stride (reading it as compact [k, nt] counted the worst-ranked experts of token 0 as token 1's)
            const int64_t k = pr->ne[0], nt = ggml_nrows(pr), stride = (int64_t) (pr->nb[1] / sizeof(int32_t));
            std::vector<int32_t> cnt(nx->n_expert, 0);
            const int32_t * pd = (const int32_t *) pr->data;
            for (int64_t t = 0; t < nt; t++) {
                for (int64_t i = 0; i < k; i++) {
                    const int32_t e = pd[t*stride + i];
                    if (e >= 0 && (uint32_t) e < nx->n_expert) { cnt[e]++; }
                }
            }
            std::vector<uint8_t> keep(nx->n_slots, 0);
            std::vector<int32_t> want;
            for (uint32_t e = 0; e < nx->n_expert; e++) {
                if (cnt[e] == 0) { continue; }
                const auto it = nx->expert_slot.find((int32_t) e);
                if (it != nx->expert_slot.end()) { keep[it->second] = 1; } else { want.push_back((int32_t) e); }
            }
            std::stable_sort(want.begin(), want.end(), [&](int32_t a2, int32_t b2) { return cnt[a2] > cnt[b2]; });
            const size_t lim = std::min<size_t>(want.size(), (nx->n_slots - pf_reserve)/2);
            for (size_t i = 0; i < lim; i++) {
                const int32_t v = mgr->pick_victim_locked(*nx, keep.data());
                if (v < 0) { break; }
                mgr->reserve_slot_locked(*nx, want[i], v);
                nx->slot_origin[v] = 1;
                nx->slot_prefetched[v] = 1;
                keep[v] = 1;
                mgr->push_prefetch_locked({ nx, want[i], v, nx->slot_gen[v] });   // sure: ahead of the doubtful ones
                mgr->stats.n_prefetch++;
                nx->lst.prefetch++;
                nx->pf_pred++;
            }
            if (lim > 0) { (mgr->work_epoch.fetch_add(1), mgr->cv_work.notify_all()); }
        }
    }
    GGML_ASSERT(sl->plan_next_wave == w); // waves must run in order (enforced by the graph ordering token)

    const uint32_t n_ids = (uint32_t) a->ne[0]; // experts per token (n_expert_used)

    const int64_t t_planned = ggml_time_us();
    mgr->stats.t_wids_plan_us += t_planned - t_locked;
    mgr->stage_wave_locked(lk, *sl, w, n_ids); // make this wave resident, preload the next, build the pool
    sl->plan_next_wave = w + 1;
    const int64_t t_staged = ggml_time_us();
    mgr->stats.t_wids_stage_us += t_staged - t_planned;

    mgr->emit_wave_slots(*sl, ids, out, w, n_ids, a->ne[1]);
    const int64_t t_out = ggml_time_us();
    mgr->stats.t_wids_emit_us += t_out - t_staged;
    mgr->stats.t_wids_us      += t_out - t_in;
    mgr->stats.t_wlast_end_us  = t_out;
}

// multi-pass prefill: 1.0 for pairs whose expert belongs to wave w, 0.0 otherwise; multiplied into
// this wave's expert GEMM output so the masked-out (parked) pairs contribute nothing to the sum
void llama_moe_stream_wave_mask(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }

    auto * ud  = (llama_moe_stream_wave *) userdata;
    auto * sl  = ud->sl;
    auto * mgr = sl->mgr;

    const int32_t w = ud->wave;

    const ggml_tensor * a = dst->src[0]; // contiguous selected ids
    GGML_ASSERT(a->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(a));

    const int64_t   n   = ggml_nelements(a);
    const int32_t * ids = (const int32_t *) a->data;
          float   * out = (float *) dst->data;

    const int64_t t_in = ggml_time_us();
    std::lock_guard<std::mutex> lock(mgr->mtx);
    mgr->wave_gap_locked(t_in);

    GGML_ASSERT(sl->plan_next_wave > w); // this wave's ids op has already run

    for (int64_t i = 0; i < n; i++) {
        out[i] = sl->expert_wave[ids[i]] == (uint8_t) w ? 1.0f : 0.0f;
    }
    const int64_t t_out = ggml_time_us();
    mgr->stats.n_wmask++;
    mgr->stats.t_wmask_us    += t_out - t_in;
    mgr->stats.t_wlast_end_us = t_out;
}

