#include <cstdlib>
#include <cstring>
#include "models.h"
#include "../llama-moe-stream.h"

#include "llama-kv-cache-iswa.h"

// Kolibri-1.1 replaces the full attention of Kolibri-1 by sparse attention. A query routes over the
// first KV head with the 12 queries of its group. The score of a key is the mean over these 12 heads:
// ReLU(q*k)/sqrt(n_embd_head), with q and k rounded to NVFP4. It then attends to the top_k best keys,
// its first N_SINK and its last N_RECENT keys. Indexers choose the pool of keys to select from:
// the whole context, or for contexts longer than the pool, the best blocks of consecutive keys,
// scored by the mean of their keys. Reindexers select from the pool of the preceding indexer.
// The sparse layers attend over K/V rounded to NVFP4.

// the leading and the most recent keys every sparse query attends to
static constexpr int32_t KOLIBRI_N_SINK   = 8;
static constexpr int32_t KOLIBRI_N_RECENT = 128;

void llama_model_kolibri1::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,               hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,               hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,                hparams.expert_gating_func);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,          hparams.n_swa);
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,         hparams.n_layer_dense_lead, false);

    if (hparams.n_swa == 0 || hparams.n_expert_shared != 1 || hparams.n_ff_shexp == 0 ||
            hparams.n_layer_dense_lead >= hparams.n_layer() || (hparams.n_layer_dense_lead > 0 && hparams.n_ff(0) == 0)) {
        throw std::runtime_error("Kolibri-1: invalid sliding window, shared expert or dense prefix configuration");
    }

    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);
    hparams.rope_pattern = hparams.is_swa_impl;

    hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
    hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;

    // Kolibri-1.1: sparse attention in the full-attention layers
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K, hparams.indexer_top_k, false);
    if (hparams.indexer_top_k > 0) {
        ml.get_key(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE,   n_pool_block);
        ml.get_key(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS, n_pool_blocks);
        ml.get_key_or_arr(LLM_KV_ATTENTION_INDEXER_TYPES,  hparams.is_indexer_full_impl, hparams.n_layer());
        ml.get_key_or_arr(LLM_KV_ATTENTION_KV_SOURCE_MAP,  hparams.kv_source_impl,       hparams.n_layer());

        if (n_pool_block == 0 || n_pool_blocks == 0 || hparams.n_embd_head_k() % 16 != 0 ||
                hparams.n_embd_head_k() != hparams.n_embd_head_v()) {
            throw std::runtime_error("Kolibri-1.1: invalid sparse attention configuration");
        }

        bool has_indexer = false;
        for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
            const uint32_t il_src = hparams.kv_source(il);
            const bool     swa    = hparams.is_swa(il);
            // reindexers need a preceding indexer, K/V come from an earlier full-attention layer
            if ((swa && (hparams.is_indexer_full(il) || il_src != il)) ||
                (!swa && !hparams.is_indexer_full(il) && !has_indexer) ||
                (!swa && (il_src > il || hparams.is_swa(il_src) || !hparams.has_kv(il_src)))) {
                throw std::runtime_error(format("Kolibri-1.1: invalid indexer or KV source for layer %u", il));
            }
            has_indexer |= !swa && hparams.is_indexer_full(il);
        }
    }

    switch (hparams.n_layer()) {
        case 50: type = LLM_TYPE_78B_A3_5B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_kolibri1::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_ff_exp   = hparams.n_ff_exp();
    const int64_t n_ff_shexp = hparams.n_ff_shexp;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    // pruned head stored in the GGUF by the repacker (output.kept + vortiax.out_kept_ids), as in flint: with expert
    //   streaming only those rows are resident and the full head is never loaded
    const auto * w_kept = ml->get_weight("output.kept");
    if (w_kept != nullptr && moe_stream() != nullptr && !llama_vocab_full_head()) {
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "kept"), {n_embd, w_kept->tensor->ne[1]}, 0);
        create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab}, TENSOR_SKIP);
    } else {
        if (w_kept != nullptr) {
            create_tensor(tn(LLM_TENSOR_OUTPUT, "kept"), {n_embd, w_kept->tensor->ne[1]}, TENSOR_SKIP);
        }
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab}, 0);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, 0);

        // layers reading the K/V of another layer have no K/V projections
        if (hparams.has_kv(i)) {
            create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);
        } else {
            layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", i), {n_embd, n_embd_head_k * n_head}, 0);
        }
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);

        layer.ffn_norm      = create_tensor(tn(LLM_TENSOR_FFN_NORM,      "weight", i), {n_embd}, 0);
        layer.ffn_post_norm = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM, "weight", i), {n_embd}, 0);

        // the leading layers of a dense prefix have a dense FFN instead of the MoE
        if ((uint32_t) i < hparams.n_layer_dense_lead) {
            const int64_t n_ff = hparams.n_ff(i);
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
            continue;
        }

        // Routing is sigmoid, the selection bias is added to the logits before top-k.
        layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, 0);

        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd, n_expert}, 0);

        layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_ff_shexp}, 0);
        layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff_shexp}, 0);
        layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_shexp, n_embd}, 0);
    }
}

// per-ubatch selection inputs of the sparse layers, from the positions of the cells of the base cache
class llama_model_kolibri1::llm_graph_input_sparse : public llm_graph_input_i {
public:
    llm_graph_input_sparse(const llama_kv_cache_context * mctx) : mctx(mctx) {}
    virtual ~llm_graph_input_sparse() = default;

    void set_input(const llama_ubatch * ubatch) override;
    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * cand      = nullptr; // F16 [n_kv, n_tokens]   0 for the keys a query selects from, else -inf
    ggml_tensor * always    = nullptr; // I32 [N_SINK + N_RECENT, n_tokens] cells every query attends to, -1 if none
    ggml_tensor * blk_cells = nullptr; // I32 [n_pool_block, n_blk] cells of each block of positions, nullptr without pool
    ggml_tensor * blk_mask  = nullptr; // F16 [n_blk, n_tokens]  0 for the complete blocks of a query, else -inf

    const llama_kv_cache_context * mctx;
};

void llama_model_kolibri1::llm_graph_input_sparse::set_input(const llama_ubatch * ubatch) {
    const int64_t n_kv     = cand->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;

    const ggml_fp16_t keep = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t drop = ggml_fp32_to_fp16(-INFINITY);

    // indexer rules are stated in sequence positions, so we need a mapping to 
    // translate between cells and positions within the sequences of the ubatch
    std::map<llama_seq_id, std::vector<int32_t>> cell_to_pos;
    std::map<llama_seq_id, std::vector<int32_t>> pos_to_cell;
    for (int64_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        auto & pc = pos_to_cell[s];
        pc.resize(std::max<size_t>(pc.size(), ubatch->pos[i] + 1), -1);
    }
    for (auto & [s, pc] : pos_to_cell) {
        const auto & cells = mctx->get_cells(s);
        auto & cp = cell_to_pos[s];
        cp.assign(n_kv, -1);
        for (int64_t c = 0; c < n_kv; ++c) {
            if (!cells.is_empty(c) && cells.seq_has(c, s)) {
                const llama_pos p = cells.pos_get(c);
                cp[c] = p;
                if ((size_t) p < pc.size()) {
                    pc[p] = c;
                }
            }
        }
    }

    GGML_ASSERT(ggml_backend_buffer_is_host(cand->buffer) && ggml_backend_buffer_is_host(always->buffer));
    for (int64_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & cp = cell_to_pos[s];
        const auto & pc = pos_to_cell[s];
        ggml_fp16_t * row = (ggml_fp16_t *) cand->data + i*n_kv;
        // the candidates of a query at position p are the positions [N_SINK, p - N_RECENT] of its sequence;
        // the sink and recent tokens are always attended to (see `always`), so the indexer never selects them
        if (i > 0 && ubatch->seq_id[i - 1][0] == s && ubatch->pos[i - 1] == p - 1) {
            // fast path: copy the row of the previous position and add the one position that left its recent window
            std::copy(row - n_kv, row, row);
            const llama_pos pk = p - KOLIBRI_N_RECENT;
            if (pk >= KOLIBRI_N_SINK && pc[pk] >= 0) {
                row[pc[pk]] = keep;
            }
        } else {
            // slow path: initialize the row based on the cell-to-position mapping
            for (int64_t c = 0; c < n_kv; ++c) {
                row[c] = cp[c] >= KOLIBRI_N_SINK && cp[c] <= p - KOLIBRI_N_RECENT ? keep : drop;
            }
        }
        int32_t * dst = (int32_t *) always->data + i*always->ne[0];
        for (int32_t j = 0; j < KOLIBRI_N_SINK; ++j) {
            dst[j] = j <= p ? pc[j] : -1;
        }
        for (int32_t j = 0; j < KOLIBRI_N_RECENT; ++j) {
            const llama_pos pj = p - KOLIBRI_N_RECENT + 1 + j;
            dst[KOLIBRI_N_SINK + j] = pj >= 0 ? pc[pj] : -1;
        }
    }

    if (blk_cells && blk_cells->buffer) {
        const int64_t bs    = blk_cells->ne[0];
        const int64_t n_blk = blk_cells->ne[1];

        // the complete blocks of each sequence, the padding blocks and the blocks with a missing position are never live
        GGML_ASSERT(ggml_backend_buffer_is_host(blk_cells->buffer) && ggml_backend_buffer_is_host(blk_mask->buffer));
        int32_t * cells = (int32_t *) blk_cells->data;
        std::fill(cells, cells + bs*n_blk, 0);
        std::vector<llama_seq_id> blk_seq(n_blk, -1);
        std::vector<llama_pos>    blk_end(n_blk, 0);
        int64_t b = 0;
        for (const auto & [s, pc] : pos_to_cell) {
            // block j of a sequence covers positions [j*bs, (j+1)*bs - 1] of the sequence
            // n_blk bounds the blocks of the sequences that do not share cells
            for (int64_t j = 0; j < (int64_t) pc.size()/bs && b < n_blk; ++j, ++b) {
                bool complete = true;
                for (int64_t k = 0; k < bs; ++k) {
                    const int32_t c = pc[j*bs + k];
                    complete &= c >= 0;
                    cells[b*bs + k] = std::max(c, 0);
                }
                blk_seq[b] = complete ? s : -1;
                blk_end[b] = (j + 1)*bs - 1;
            }
        }

        // update the block mask based on the sequence and block end positions
        ggml_fp16_t * data = (ggml_fp16_t *) blk_mask->data;
        for (int64_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            const llama_pos    p = ubatch->pos[i];
            for (int64_t j = 0; j < n_blk; ++j) {
                data[i*n_blk + j] = blk_seq[j] == s && blk_end[j] <= p ? keep : drop;
            }
        }
    }
}

bool llama_model_kolibri1::llm_graph_input_sparse::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_iswa_context *>(params.mctx)->get_base();

    // the pool inputs exist for a fixed n_kv only
    return cand->ne[0] == mctx->get_n_kv() && cand->ne[1] == params.ubatch.n_tokens;
}

ggml_tensor * llama_model_kolibri1::graph::build_attn_sparse(
        llm_graph_input_attn_kv_iswa * inp_attn,
        llm_graph_input_sparse * inp_sparse,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * & pool,
                float   kq_scale,
                  int   il) const {
    const auto & mk = static_cast<const llama_model_kolibri1 &>(model);
    const auto * mctx_cur = inp_attn->mctx->get_base();

    const int64_t n_embd_head = q_cur->ne[0];
    const int64_t n_route     = n_head/n_head_kv; // the query heads of the first KV head

    if (k_cur) {
        k_cur = ggml_round_nvfp4(ctx0, k_cur);
        v_cur = ggml_round_nvfp4(ctx0, v_cur);
        cb(k_cur, "Kcur_nvfp4", il);
        cb(v_cur, "Vcur_nvfp4", il);

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, inp_attn->get_k_idxs(), il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, inp_attn->get_v_idxs(), il));
    }

    ggml_tensor * k = mctx_cur->get_k(ctx0, il); // [n_embd_head, n_head_kv, n_kv, 1]
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);
    GGML_ASSERT(k->ne[3] == 1 && "Kolibri-1.1 sparse attention requires a single KV stream");

    const int64_t n_kv = k->ne[2];

    // the cache holds the K/V rounded to NVFP4, so the first KV head is the routing key
    ggml_tensor * k_route = ggml_view_4d(ctx0, k, n_embd_head, 1, n_kv, 1, k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * q_route = ggml_view_3d(ctx0, q_cur, n_embd_head, n_route, n_tokens, q_cur->nb[1], q_cur->nb[2], 0);
    q_route = ggml_round_nvfp4(ctx0, q_route);
    cb(q_route, "q_route", il);

    // the mean of the scores of the routing heads
    ggml_tensor * w_route = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_route, n_tokens);
    w_route = ggml_fill(ctx0, w_route, 1.0f/(n_route*sqrtf((float) n_embd_head)));

    if (hparams.is_indexer_full(il)) {
        pool = inp_sparse->cand;

        // the pool of a long context: the keys of the best blocks
        if (ggml_tensor * blk_cells = inp_sparse->blk_cells) {
            const int64_t bs    = blk_cells->ne[0];
            const int64_t n_blk = blk_cells->ne[1];

            // XXX: training averages the routing keys before their NVFP4 rounding, the cache holds the rounded keys only
            //      evals of inference with round(mean(round(keys))) show negligible differences though

            // the keys of the blocks are gathered from the cache and averaged to form the block representation
            // gather the keys member by member, so that the members of the blocks form contiguous slabs
            ggml_tensor * k_route_2d = ggml_view_2d(ctx0, k, n_embd_head, n_kv, k->nb[2], 0);
            ggml_tensor * members = ggml_cont(ctx0, ggml_transpose(ctx0, blk_cells)); // [n_blk, bs]
            ggml_tensor * k_mem = ggml_get_rows(ctx0, k_route_2d, ggml_reshape_1d(ctx0, members, bs*n_blk));
            ggml_tensor * k_blk = nullptr;
            for (int64_t m = 0; m < bs; ++m) {
                ggml_tensor * slab = ggml_view_2d(ctx0, k_mem, n_embd_head, n_blk, k_mem->nb[1], m*n_blk*k_mem->nb[1]);
                k_blk = k_blk ? ggml_add(ctx0, k_blk, slab) : slab;
            }
            k_blk = ggml_round_nvfp4(ctx0, ggml_scale(ctx0, k_blk, 1.0f/bs));
            k_blk = ggml_reshape_4d(ctx0, k_blk, n_embd_head, 1, n_blk, 1);
            cb(k_blk, "k_pool_blocks", il);

            ggml_tensor * blk_score = ggml_lightning_indexer(ctx0, q_route, k_blk, w_route, inp_sparse->blk_mask);
            cb(blk_score, "pool_block_score", il);

            ggml_tensor * blk_top = ggml_top_k(ctx0, blk_score, std::min<int64_t>(mk.n_pool_blocks, n_blk));
            pool = ggml_top_k_mask(ctx0, inp_sparse->cand, blk_top, blk_score, blk_cells, nullptr);
            cb(pool, "pool", il);
        }
    }
    GGML_ASSERT(pool != nullptr);

    ggml_tensor * score = ggml_lightning_indexer(ctx0, q_route, k_route, w_route, pool); // [n_kv, n_tokens]
    cb(score, "route_score", il);

    ggml_tensor * top_k = ggml_top_k(ctx0, score, std::min<int64_t>(hparams.indexer_top_k, n_kv));
    cb(top_k, "route_top_k", il);

    // the selected keys and the keys every query attends to, the selection and the inputs are causal
    ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_kv, 1), 0.0f);
    ggml_tensor * kq_mask = ggml_top_k_mask(ctx0, keep, top_k, score, nullptr, inp_sparse->always);
    kq_mask = ggml_reshape_4d(ctx0, kq_mask, n_kv, n_tokens, 1, 1);
    cb(kq_mask, "kq_mask_sparse", il);

    const int64_t n_attended = hparams.indexer_top_k + KOLIBRI_N_SINK + KOLIBRI_N_RECENT;

    ggml_tensor * cur = build_attn_mha(q_cur, k, v, kq_mask, nullptr, nullptr, nullptr, nullptr, nullptr, n_attended, kq_scale, il);
    cb(cur, "kqv_out", il);

    return build_lora_mm(model.layers[il].wo, cur);
}

// LLAMA_MOE_SMALL_MERGE_MAX=N: up to N tokens per ubatch use the matrices merged by the loader (Q+K+V), as in flint
static int64_t kolibri_small_merge_max() {
    static const int64_t n = [] {
        const char * v = getenv("LLAMA_MOE_SMALL_MERGE_MAX");
        const int x = v != nullptr ? atoi(v) : 0;
        return (int64_t) (x >= 1 && x <= 8 ? x : 1);
    }();
    return n;
}

llama_model_kolibri1::graph::graph(const llm_graph_params & params)
    : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * cur;
    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv_iswa();

    // Kolibri 1.1 with sparse attention
    llm_graph_input_sparse * inp_sparse = nullptr;
    if (hparams.indexer_top_k > 0) {
        const auto & mk = static_cast<const llama_model_kolibri1 &>(model);
        const auto * mctx_base = inp_attn->mctx->get_base();
        const int64_t n_kv = mctx_base->get_n_kv();

        auto inp = std::make_unique<llm_graph_input_sparse>(mctx_base);

        inp->cand = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_kv, n_tokens);
        ggml_set_input(inp->cand);

        inp->always = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, KOLIBRI_N_SINK + KOLIBRI_N_RECENT, n_tokens);
        ggml_set_input(inp->always);

        // the pool is the whole context unless a query can see more keys than the pool holds
        if (n_kv > (int64_t) mk.n_pool_block*mk.n_pool_blocks) {
            const int64_t n_blk = n_kv/mk.n_pool_block;

            inp->blk_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, mk.n_pool_block, n_blk);
            ggml_set_input(inp->blk_cells);

            inp->blk_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_blk, n_tokens);
            ggml_set_input(inp->blk_mask);
        }

        inp_sparse = (llm_graph_input_sparse *) res->add_input(std::move(inp));
    }

    // key pool of the closest preceding indexer
    ggml_tensor * pool = nullptr;

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * residual = inpL;

        cur = build_norm(inpL, layer.attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // QK-norm, then RoPE on the sliding layers only: the global layers are NoPE.
        // Layers reading the K/V of another layer project only their queries.
        ggml_tensor * Qcur;
        ggml_tensor * Kcur = nullptr;
        ggml_tensor * Vcur = nullptr;
        if (hparams.has_kv(il)) {
            // Q+K+V as one matrix over the same bytes (attn_qkv_merged, made by the loader with expert streaming): only
            //   in single-token decode, as in flint; in a batch the separate matrices, whose kernels give other sums
            const llama_layer * ly = &layer;
            llama_layer ly_sep;
            if (ly->wqkv != nullptr && n_tokens > kolibri_small_merge_max() &&
                    strncmp(ggml_get_name(ly->wqkv), "attn_qkv_merged", 15) == 0) {
                ly_sep = *ly;
                ly_sep.wqkv = nullptr;
                ly = &ly_sep;
            }
            auto qkv = build_qkv(*ly, cur, n_embd_head, n_head, n_head_kv, il);
            Qcur = qkv.q;
            Vcur = qkv.v;

            Kcur = build_norm(qkv.k, layer.attn_k_norm, NULL, LLM_NORM_RMS, il);
            cb(Kcur, "Kcur_normed", il);

            Kcur = build_rope(Kcur, inp_pos, il);
            cb(Kcur, "Kcur_rope", il);
        } else {
            Qcur = ggml_reshape_3d(ctx0, build_lora_mm(layer.wq, cur), n_embd_head, n_head, n_tokens);
        }

        Qcur = build_norm(Qcur, layer.attn_q_norm, NULL, LLM_NORM_RMS, il);
        cb(Qcur, "Qcur_normed", il);

        Qcur = build_rope(Qcur, inp_pos, il);
        cb(Qcur, "Qcur_rope", il);

        if (inp_sparse && !hparams.is_swa(il)) {
            cur = build_attn_sparse(inp_attn, inp_sparse, Qcur, Kcur, Vcur, pool, kq_scale, il);
        } else {
            cur = build_attn(inp_attn,
                    layer.wo, NULL,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
        }
        cb(cur, "attn_out", il);

        cur = build_norm(cur, layer.attn_post_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_post_norm", il);

        if (il == n_layer - 1 && inp_out_ids) {
            cur      = ggml_get_rows(ctx0, cur,      inp_out_ids);
            residual = ggml_get_rows(ctx0, residual, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, residual);
        cb(ffn_inp, "ffn_inp", il);

        const bool is_moe_layer = (uint32_t) il >= hparams.n_layer_dense_lead;
        if (mstream) {
            build_stream_pred(ffn_inp, il, is_moe_layer);
        }

        cur = build_norm(ffn_inp, layer.ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        if (!is_moe_layer) {
            cur = build_ffn(cur,
                    layer.ffn_up,   nullptr,
                    layer.ffn_gate, nullptr,
                    layer.ffn_down, nullptr, nullptr,
                    LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(cur, "ffn_out", il);
        } else if (mstream) {
            cur = build_stream_moe(cur, il);
        } else {
            // The selection adds the bias to the logits, the weights are the sigmoid of the unbiased logits, so the same logits feed both.
            ggml_tensor * logits = build_lora_mm(layer.ffn_gate_inp, cur);
            cb(logits, "ffn_moe_logits", il);

            ggml_tensor * selection = ggml_add(ctx0, logits, layer.ffn_exp_probs_b);
            cb(selection, "ffn_moe_logits_biased", il);

            ggml_tensor * selected = ggml_argsort_top_k(ctx0, selection, n_expert_used);
            cb(selected, "ffn_moe_topk", il);

            ggml_tensor * moe_out = build_moe_ffn(cur,
                    layer.ffn_gate_inp,
                    layer.ffn_up_exps,
                    layer.ffn_gate_exps,
                    layer.ffn_down_exps,
                    nullptr,
                    n_expert, n_expert_used,
                    LLM_FFN_SILU, hparams.expert_weights_norm, 1.0f,
                    (llama_expert_gating_func_type) hparams.expert_gating_func,
                    il,
                    logits,
                    nullptr, selected);
            cb(moe_out, "ffn_moe_out", il);

            ggml_tensor * shared = build_ffn(cur,
                    layer.ffn_up_shexp,   nullptr,
                    layer.ffn_gate_shexp, nullptr,
                    layer.ffn_down_shexp, nullptr, nullptr,
                    LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(shared, "ffn_shexp_out", il);

            cur = ggml_add(ctx0, moe_out, shared);
        }

        mstream_pred = nullptr;
        mstream_pred_p = nullptr;
        mstream_pred2 = nullptr;
        mstream_pred2_p = nullptr;
        mstream_pred_logits = nullptr;
        mstream_xtok_logits = nullptr;
        mstream_reuse_logits = nullptr;

        cur = build_norm(cur, layer.ffn_post_norm, NULL, LLM_NORM_RMS, il);
        cur = ggml_add(ctx0, cur, ffn_inp);

        inpL = build_cvec(cur, il);
        cb(inpL, "l_out", il);
    }

    cur = build_norm(inpL, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // pruned head (output.kept, see qwen35moe): kept logits over -inf for the rest of the vocabulary, or compact logits
    const bool kept_only = mstream && mstream->vocab_head != nullptr && mstream->vocab_head == model.output;
    if (mstream && mstream->vocab_head != nullptr && (cur->ne[1] == 1 || params.vocab_compact || kept_only)) {
        ggml_tensor * lk = build_lora_mm(mstream->vocab_head, cur);                       // [n_keep, n_out]
        cur = params.vocab_compact ? lk : build_pruned_head_full(lk);
    } else {
        cur = build_lora_mm(model.output, cur);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::unique_ptr<llm_graph_context> llama_model_kolibri1::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// MoE streaming prefetch: this layer's residual (ffn_inp) through the NEXT layers' FFN norm and router (or the learned
//   prediction routers, LLAMA_MOE_PRED_ROUTER*_FILE) to guess their experts, as in flint. Kolibri selects by the raw
//   logits plus the expert bias, so logits + bias rank the experts as the model does (softmax and top-k in the host op)
// LLAMA_MOE_PRED_BATCH_MAX=N (speculative verification): the fused prediction also for batches of up to N tokens, as in qwen35moe
static int64_t kolibri_pred_batch_max() {
    static const int64_t n = [] {
        const char * v = getenv("LLAMA_MOE_PRED_BATCH_MAX");
        const int x = v != nullptr ? atoi(v) : 0;
        return (int64_t) (x >= 1 && x <= 8 ? x : 1);
    }();
    return n;
}

void llama_model_kolibri1::graph::build_stream_pred(ggml_tensor * ffn_inp, int il, bool is_moe_layer) {
    mstream_pred = nullptr;
    mstream_pred_p = nullptr;
    mstream_pred2 = nullptr;
    mstream_pred2_p = nullptr;
    mstream_pred_logits = nullptr;
    mstream_xtok_logits = nullptr;
    mstream_reuse_logits = nullptr;
    if (mstream->n_prefetch <= 0) {
        return;
    }

    // router input of target layer t from this state: rms(h) * ffn_norm[t]
    auto router_in = [&](int t) {
        return build_norm(ffn_inp, model.layers[t].ffn_norm, NULL, LLM_NORM_RMS, il);
    };
    // selection scores: the logits, or sigmoid + expert bias when the model has one
    auto scores = [&](int t, ggml_tensor * logits) {
        if (model.layers[t].ffn_exp_probs_b == nullptr) {
            return logits;
        }
        return ggml_add(ctx0, logits, model.layers[t].ffn_exp_probs_b);
    };
    auto target_ok = [&](int t) {
        return t < n_layer && mstream->layer(t) != nullptr && model.layers[t].ffn_gate_inp != nullptr;
    };

    if (!is_moe_layer) {
        // a dense layer has no MoE stop to consume its prediction: a prefetch-only host op does (decode only), so the
        //   first MoE layer (and the next ones through the staircase rows) gets its experts asked before the GPU reaches it
        static const bool dense_stop = !getenv("LLAMA_MOE_STREAM_DENSE_STOP") || atoi(getenv("LLAMA_MOE_STREAM_DENSE_STOP")) != 0;
        if (!dense_stop || n_tokens != 1 || !target_ok(il + 1)) {
            return;
        }
        ggml_tensor * pl = nullptr;
        ggml_tensor * fused = mstream->fused_pred ? mstream->pred_fused_for(il) : nullptr;
        if (fused != nullptr) {
            // the prediction rows of the fused matrix (n-1, n-2, n-3), not the stacked reuse rows
            ggml_tensor * x0 = ggml_rms_norm(ctx0, ffn_inp, hparams.f_norm_rms_eps);
            ggml_tensor * fl = build_lora_mm(fused, x0);
            const int64_t n_rows = fl->ne[0] - mstream->pred_reuse_stacked_for(il);
            pl = ggml_view_1d(ctx0, fl, n_rows, 0);
            if (ggml_tensor * fbias = mstream->pred_fused_bias_for(il)) {
                pl = ggml_add(ctx0, pl, fbias);
            }
            cb(pl, "ffn_moe_pred_dense_fused", il);
        } else {
            ggml_tensor * w1 = mstream->pred_router_for(il + 1);
            pl = scores(il + 1, build_lora_mm(w1 ? w1 : model.layers[il + 1].ffn_gate_inp, router_in(il + 1)));
            if (mstream->ahead2_k > 0 && target_ok(il + 2) && mstream->pred_router2_for(il + 2)) {
                pl = ggml_concat(ctx0, pl, scores(il + 2, build_lora_mm(mstream->pred_router2_for(il + 2), router_in(il + 2))), 0);
                if (target_ok(il + 3) && mstream->pred_router3_for(il + 3)) {
                    pl = ggml_concat(ctx0, pl, scores(il + 3, build_lora_mm(mstream->pred_router3_for(il + 3), router_in(il + 3))), 0);
                }
            }
            cb(pl, "ffn_moe_pred_dense", il);
        }
        // its input and output stay allocated (output flag): the dense FFN would else reuse that memory, which the CPU still
        //   reads or writes, and Metal would wait for the stop there (nothing needs its result)
        ggml_set_output(pl->view_src != nullptr ? pl->view_src : pl);
        ggml_tensor * pf = ggml_map_custom1(ctx0, pl, llama_moe_stream_prefetch_only, 1, mstream->dense_stop_for(il));
        ggml_set_output(pf);
        cb(pf, "ffn_moe_prefetch_dense", il);
        ggml_build_forward_expand(gf, pf);
        return;
    }

    if (!target_ok(il + 1)) {
        return;
    }

    // next layer full and static (llama_moe_stream_fix_full_layers): nothing to predict for it, as in qwen35moe
    static const bool keep_static_pred = [] { const char * v = getenv("LLAMA_MOE_STREAM_STATIC_PRED"); return v && atoi(v) != 0; }();
    if (!keep_static_pred && mstream->layer(il + 1)->static_ids && !(il + 2 < n_layer && mstream->ahead2_on(il + 2)) &&
            il != mstream->l0_from) {
        const ggml_tensor * f = mstream->pred_fused_for(il);
        if (f == nullptr || f->ne[1] - mstream->pred_reuse_stacked_for(il) == (int64_t) hparams.n_expert) {
            return;
        }
    }

    ggml_tensor * x0 = nullptr;   // rms(residual) without weight, shared by the fused, reuse and next-token rows
    auto get_x0 = [&]() {
        if (x0 == nullptr) {
            x0 = ggml_rms_norm(ctx0, ffn_inp, hparams.f_norm_rms_eps);
        }
        return x0;
    };

    // reuse prediction of layer il+1 for its evictions (LLAMA_MOE_PRED_REUSE_FILE), unless stacked in the fused matrix
    if (mstream->pred_reuse_stacked_for(il) == 0 && n_tokens <= kolibri_pred_batch_max() && mstream->pred_reuse_for(il + 1)) {
        mstream_reuse_logits = build_lora_mm(mstream->pred_reuse_for(il + 1), get_x0());
        cb(mstream_reuse_logits, "ffn_moe_reuse_logits", il);
    }

    ggml_tensor * fused = mstream->fused_pred && n_tokens <= kolibri_pred_batch_max() &&
                          (mstream->prob_policy || n_tokens == 1) ? mstream->pred_fused_for(il) : nullptr;
    if (fused != nullptr) {
        // fused prediction (LLAMA_MOE_STREAM_FUSED_PRED): the n-1, n-2 and n-3 rows (and the reuse rows) with the norm
        //   weight of each target folded in, one norm without weight and one matmul; softmax and top-k in the host op
        mstream_pred_logits = build_lora_mm(fused, get_x0());
        if (!mstream->prob_policy && mstream->pred_reuse_stacked_for(il) > 0) {
            // the staircase reads every row as a target layer: only the prediction rows
            mstream_pred_logits = ggml_view_1d(ctx0, mstream_pred_logits, mstream_pred_logits->ne[0] - mstream->pred_reuse_stacked_for(il), 0);
        }
        if (ggml_tensor * fbias = mstream->pred_fused_bias_for(il)) {
            // the bias covers the prediction rows only: with reuse rows stacked after them (probability policy, the host op
            //   splits them off) it goes on the prediction rows and the reuse rows are passed on as they are
            const int64_t nr = mstream_pred_logits->ne[0] - fbias->ne[0];
            if (nr > 0) {
                const int64_t np = fbias->ne[0];
                ggml_tensor * pv = ggml_cont(ctx0, ggml_view_2d(ctx0, mstream_pred_logits, np, mstream_pred_logits->ne[1],
                        mstream_pred_logits->nb[1], 0));
                ggml_tensor * rv = ggml_cont(ctx0, ggml_view_2d(ctx0, mstream_pred_logits, nr, mstream_pred_logits->ne[1],
                        mstream_pred_logits->nb[1], np*ggml_element_size(mstream_pred_logits)));
                mstream_pred_logits = ggml_concat(ctx0, ggml_add(ctx0, pv, fbias), rv, 0);
            } else {
                mstream_pred_logits = ggml_add(ctx0, mstream_pred_logits, fbias);
            }
        }
        cb(mstream_pred_logits, "ffn_moe_pred_fused", il);
        if (il == mstream->l0_from && mstream->pred_xtok != nullptr && n_tokens == 1) {
            mstream_xtok_logits = build_lora_mm(mstream->pred_xtok, get_x0());
            cb(mstream_xtok_logits, "ffn_moe_pred_xtok_logits", il);
        }
        return;
    }

    ggml_tensor * logits = nullptr;
    if (ggml_tensor * f1 = mstream->pred_n1_from_fused ? mstream->pred_fused_for(il) : nullptr) {
        // prefill (and batches): the n-1 rows of the fused matrix (the one-ahead copy was freed, see pred_n1_from_fused)
        logits = build_lora_mm(f1, get_x0());                                                  // [rows, n_tokens]
        if (logits->ne[0] != (int64_t) hparams.n_expert) {
            logits = ggml_cont(ctx0, ggml_view_2d(ctx0, logits, hparams.n_expert, logits->ne[1], logits->nb[1], 0));
        }
        if (ggml_tensor * fbias = mstream->pred_fused_bias_for(il)) {
            // only the n-1 part of the bias (it also has the n-2/n-3 targets when the fused matrix stacks them)
            if (fbias->ne[0] > logits->ne[0]) { fbias = ggml_view_1d(ctx0, fbias, logits->ne[0], 0); }
            logits = ggml_add(ctx0, logits, fbias);
        }
        cb(logits, "ffn_moe_pred_logits_fused", il);
    } else {
        ggml_tensor * w1 = mstream->pred_router_for(il + 1);
        logits = build_lora_mm(w1 ? w1 : model.layers[il + 1].ffn_gate_inp, router_in(il + 1)); // [n_expert, n_tokens]
        cb(logits, "ffn_moe_pred_logits", il);
        logits = scores(il + 1, logits);
    }

    if (!mstream->prob_policy && n_tokens == 1) {
        // staircase (decode, as in lfm2moe): rows for il+2 and il+3, the host op picks the best of each row
        if (mstream->ahead2_k > 0 && target_ok(il + 2) && mstream->pred_router2_for(il + 2)) {
            logits = ggml_concat(ctx0, logits, scores(il + 2, build_lora_mm(mstream->pred_router2_for(il + 2), router_in(il + 2))), 0);
            if (target_ok(il + 3) && mstream->pred_router3_for(il + 3)) {
                logits = ggml_concat(ctx0, logits, scores(il + 3, build_lora_mm(mstream->pred_router3_for(il + 3), router_in(il + 3))), 0);
            }
        }
        mstream_pred_logits = logits;
        return;
    }

    if (mstream->prob_policy && n_tokens == 1 && mstream->cpu_topk) {
        mstream_pred = logits;   // softmax and top-k in the host op
    } else if (mstream->prob_policy && n_tokens == 1) {
        // probabilistic prefetch: top candidates and their probabilities
        const int64_t n_cand = std::min<int64_t>(llama_moe_stream::prob_candidates, logits->ne[0]);
        mstream_pred = ggml_argsort_top_k(ctx0, logits, n_cand);
        ggml_tensor * probs = ggml_soft_max(ctx0, logits);
        mstream_pred_p = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, probs, 1, probs->ne[0], probs->ne[1]), mstream_pred);
        mstream_pred_p = ggml_reshape_2d(ctx0, mstream_pred_p, n_cand, n_tokens);
    } else {
        mstream_pred = ggml_argsort_top_k(ctx0, logits, mstream->n_prefetch);
    }
    cb(mstream_pred, "ffn_moe_pred_next", il);

    const bool prob_decode = mstream->prob_policy && n_tokens == 1 && (mstream_pred_p != nullptr || mstream->cpu_topk);
    if (!prob_decode) {
        return;
    }
    // layer il+2 (two-ahead router) and, stacked as a second row, il+3 (three-ahead), as in qwen35moe
    if (target_ok(il + 2) && mstream->ahead2_on(il + 2)) {
        ggml_tensor * w2 = mstream->pred_router2_for(il + 2);
        ggml_tensor * logits2 = scores(il + 2, build_lora_mm(w2 ? w2 : model.layers[il + 2].ffn_gate_inp, router_in(il + 2)));
        cb(logits2, "ffn_moe_pred2_logits", il);
        if (target_ok(il + 3) && mstream->ahead3_graph(il + 3) && mstream->pred_router3_for(il + 3) != nullptr) {
            ggml_tensor * logits3 = scores(il + 3, build_lora_mm(mstream->pred_router3_for(il + 3), router_in(il + 3)));
            cb(logits3, "ffn_moe_pred3_logits", il);
            logits2 = ggml_concat(ctx0, logits2, logits3, 1);
        }
        const int64_t k2 = std::min<int64_t>((int64_t) llama_moe_stream::prob_candidates, logits2->ne[0]);
        if (mstream->cpu_topk) {
            mstream_pred2 = logits2;
        } else {
            mstream_pred2 = ggml_argsort_top_k(ctx0, logits2, k2);
            ggml_tensor * probs2 = ggml_soft_max(ctx0, logits2);
            mstream_pred2_p = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, probs2, 1, probs2->ne[0], probs2->ne[1]), mstream_pred2);
            mstream_pred2_p = ggml_reshape_2d(ctx0, mstream_pred2_p, k2, logits2->ne[1]);
        }
        cb(mstream_pred2, "ffn_moe_pred2_next", il);
    }
    // early layers of the next token from layer l0_from (stacked routers, top-k in the host op)
    if (il == mstream->l0_from && mstream->pred_xtok != nullptr) {
        mstream_xtok_logits = build_lora_mm(mstream->pred_xtok, get_x0());
        cb(mstream_xtok_logits, "ffn_moe_pred_xtok_logits", il);
    }
}

// MoE layer with expert streaming: same results as the plain graph, with
//   - the router in its 16-bit copy in decode when it is f32 (the released GGUF stores it in f32; the repacker can keep it
//     in bf16, then it is used as it is)
//   - the shared expert placed right after the host op (LLAMA_MOE_STREAM_OVERLAP), so the GPU runs it while the CPU places
//     the routed experts
ggml_tensor * llama_model_kolibri1::graph::build_stream_moe(ggml_tensor * cur, int il) {
    const auto & layer = model.layers[il];

    ggml_tensor * ffn_shexp = build_ffn(cur,
            layer.ffn_up_shexp,   nullptr,
            layer.ffn_gate_shexp, nullptr,
            layer.ffn_down_shexp, nullptr, nullptr,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(ffn_shexp, "ffn_shexp_out", il);

    ggml_tensor * r16 = n_tokens == 1 ? mstream->router_f16_for(il) : nullptr;
    ggml_tensor * gi  = r16 != nullptr && r16->ne[1] == n_expert ? r16 : layer.ffn_gate_inp;
    ggml_tensor * logits = build_lora_mm(gi, cur);
    cb(logits, "ffn_moe_logits", il);

    // the selection adds the bias to the logits, the weights are the sigmoid of the unbiased logits
    ggml_tensor * selection = ggml_add(ctx0, logits, layer.ffn_exp_probs_b);
    cb(selection, "ffn_moe_logits_biased", il);

    ggml_tensor * selected = ggml_argsort_top_k(ctx0, selection, n_expert_used);
    cb(selected, "ffn_moe_topk", il);

    // read on every graph build (cheap) so it can be switched between tokens for A/B
    const char * overlap_env = std::getenv("LLAMA_MOE_STREAM_OVERLAP");
    mstream_overlap = overlap_env == nullptr || atoi(overlap_env) != 0 ? ffn_shexp : nullptr;

    ggml_tensor * moe_out = build_moe_ffn(cur,
            layer.ffn_gate_inp,
            layer.ffn_up_exps,
            layer.ffn_gate_exps,
            layer.ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, hparams.expert_weights_norm, 1.0f,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits, nullptr, selected);
    cb(moe_out, "ffn_moe_out", il);
    mstream_overlap = nullptr;

    cur = ggml_add(ctx0, moe_out, ffn_shexp);
    cb(cur, "ffn_out", il);
    return cur;
}
