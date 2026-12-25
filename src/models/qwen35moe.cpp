#include <cstdlib>
#include "models.h"
#include "llama-memory-recurrent.h"
#include "llama-moe-stream.h"

// LLAMA_MOE_SMALL_MERGE_MAX=N (speculative verification batches): up to N tokens per ubatch use the merged matrices of
//   single-token decode (qkv+z, alpha+beta, router+shared gate), with contiguous copies of the views when N > 1. Default 1
static int64_t qwen35moe_small_merge_max() {
    static const int64_t n = [] {
        const char * v = getenv("LLAMA_MOE_SMALL_MERGE_MAX");
        const int x = v != nullptr ? atoi(v) : 0;
        return (int64_t) (x >= 1 && x <= 8 ? x : 1);
    }();
    return n;
}

void llama_model_qwen35moe::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    // Load linear attention (gated delta net) parameters
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // Mark recurrent layers (linear attention layers). MTP layers are dense
    // attention-only and must be flagged non-recurrent.
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_122B_A10B; break;
        case 60: type = LLM_TYPE_397B_A17B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen35moe::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const auto nf = nextn_flags(ml);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    int64_t n_vocab_out = n_vocab;
    const ggml_tensor * d2t_meta = ml.get_tensor_meta("d2t");
    if (ml.load_mtp && nf.trunk != 0 && d2t_meta) {
        n_vocab_out = d2t_meta->ne[0];
        d2t = create_tensor(tn(LLM_TENSOR_D2T), { n_vocab_out }, 0);
        LLAMA_LOG_INFO("%s: QWEN MTP using d2t draft-vocab trim (draft_vocab_size = %lld)\n",
                __func__, (long long) n_vocab_out);
    }

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);
    // pruned head stored in the GGUF by the repacker (output.kept + vortiax.out_kept_ids): with
    //   expert streaming only those rows are resident and the full head (after the experts, outside the mapped prefix)
    //   is never loaded; without streaming the full head is used as usual
    const auto * w_kept = ml.get_weight("output.kept");
    if (w_kept != nullptr && moe_stream() != nullptr && !llama_vocab_full_head()) {
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "kept"), { n_embd, w_kept->tensor->ne[1] }, 0);
        create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab_out }, TENSOR_SKIP);
    } else {
        if (w_kept != nullptr) {
            create_tensor(tn(LLM_TENSOR_OUTPUT, "kept"), { n_embd, w_kept->tensor->ne[1] }, TENSOR_SKIP);
        }
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab_out }, TENSOR_NOT_REQUIRED);
    }

    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    auto load_block_trunk = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / n_expert_used;
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        // Calculate dimensions from hyperparameters
        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, flags);

        if (!hparams.is_recr(il)) {
            // Attention layers
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            // Q/K normalization for attention layers
            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);
        } else {
            // Linear attention (gated delta net) specific tensors
            // Create tensors with calculated dimensions
            layer.wqkv           = create_tensor(tn(LLM_TENSOR_ATTN_QKV,       "weight", il), { n_embd, key_dim * 2 + value_dim }, TENSOR_NOT_REQUIRED);
            layer.wqkv_gate      = create_tensor(tn(LLM_TENSOR_ATTN_GATE,      "weight", il), { n_embd, value_dim }, TENSOR_NOT_REQUIRED);
            layer.ssm_conv1d     = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,     "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt         = create_tensor(tn(LLM_TENSOR_SSM_DT,         "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a          = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,             il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_beta       = create_tensor(tn(LLM_TENSOR_SSM_BETA,       "weight", il), { n_embd, n_v_heads }, flags);
            layer.ssm_alpha      = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,      "weight", il), { n_embd, n_v_heads }, flags);
            layer.ssm_norm       = create_tensor(tn(LLM_TENSOR_SSM_NORM,       "weight", il), { head_v_dim }, flags);
            layer.ssm_out        = create_tensor(tn(LLM_TENSOR_SSM_OUT,        "weight", il), { value_dim, n_embd }, flags);
        }

        // Routed experts
        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

        // Shared experts
        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    auto load_block_mtp = [&](int il) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / n_expert_used;
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        // MTP block looks like a full-attention Qwen3.5 decoder block with MoE FFN.
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, mtp_flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, mtp_flags);

        create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, mtp_flags);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", il), { n_embd_head_k * n_head, n_embd }, mtp_flags);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, mtp_flags);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, mtp_flags);

        // Routed experts
        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, mtp_flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, mtp_flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, mtp_flags);

        // Shared experts
        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, mtp_flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, mtp_flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, mtp_flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, mtp_flags);

        // NextN-specific tensors that define the MTP block.
        layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", il), { 2 * n_embd, n_embd }, mtp_flags);
        layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", il), { n_embd, n_vocab },     mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab_out }, mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", il), { n_embd },              mtp_flags|TENSOR_NOT_REQUIRED);
    };

    for (int i = 0; i < n_layer; ++i) {
        load_block_trunk(i, trunk_flags);
    }
    for (int i = n_layer; i < n_layer_all; ++i) {
        load_block_mtp(i);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen35moe::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

llama_model_qwen35moe::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid();

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // MTP/NextN layers are loaded as extra decoder blocks but not executed in the main pass.
    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        ggml_build_forward_expand(gf, cur);

        const bool crop_last = il == n_layer - 1 && crop_before_nextn(inp_out_ids);

        // Determine layer type and build appropriate attention mechanism
        if (hparams.is_recr(il)) {
            // Linear attention layer (gated delta net)
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
            if (crop_last) {
                cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            }
        } else {
            // Full attention layer
            cur = build_layer_attn(inp->get_attn(), cur, inp_pos, crop_last ? inp_out_ids : nullptr, il);
        }

        if (crop_last) {
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        // Residual connection
        cur = ggml_add(ctx0, cur, inpSA);
        cb(cur, "attn_residual", il);

        // Save the tensor before post-attention norm for residual connection
        ggml_tensor * ffn_residual = cur;

        // Post-attention norm
        ggml_tensor * attn_post_norm = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(attn_post_norm, "attn_post_norm", il);

        // MoE streaming prefetch: route this layer's residual through the NEXT layer's norm and router
        //   to guess its experts one layer ahead (the residual stream changes slowly between layers)
        mstream_pred = nullptr;
        mstream_pred_p = nullptr;
        mstream_pred2 = nullptr;
        mstream_pred2_p = nullptr;
        mstream_pred_logits = nullptr;
        mstream_xtok_logits = nullptr;
        // LLAMA_MOE_PRED_BATCH_MAX=N (speculative verification): the fused prediction also for batches of up to N tokens; the
        //   host op runs the same probabilistic passes for each token of the batch. Default 1: single-token decode only
        static const int64_t pred_batch_max = [] {
            const char * v = getenv("LLAMA_MOE_PRED_BATCH_MAX");
            const int x = v != nullptr ? atoi(v) : 0;
            return (int64_t) (x >= 1 && x <= 8 ? x : 1);
        }();
        // reuse prediction of layer il+1 for its evictions (LLAMA_MOE_PRED_REUSE_FILE): one more matmul on the same
        //   rms(residual) as the fused prediction; also in small batches (the host op takes the last row)
        mstream_reuse_logits = nullptr;
        // next layer full and static (llama_moe_stream_fix_full_layers, 2026-11-12): predicting its experts, and its reuse for
        //   evictions, is wasted work (all of them are resident and never evicted). Skipped when this layer predicts nothing
        //   else (no two-ahead rows towards il+2, not the next-token source layer)
        bool skip_pred = false;
        // LLAMA_MOE_STREAM_STATIC_PRED=1: keep predicting full static layers (to measure what skipping it saves)
        static const bool keep_static_pred = [] { const char * v = getenv("LLAMA_MOE_STREAM_STATIC_PRED"); return v && atoi(v) != 0; }();
        if (mstream && !keep_static_pred && il + 1 < n_layer && mstream->layer(il + 1) && mstream->layer(il + 1)->static_ids &&
                !(il + 2 < n_layer && mstream->ahead2_on(il + 2)) && il != mstream->l0_from) {
            const ggml_tensor * f = mstream->pred_fused_for(il);
            skip_pred = f == nullptr || f->ne[1] - mstream->pred_reuse_stacked_for(il) == (int64_t) hparams.n_expert;
        }
        ggml_tensor * x0_shared = nullptr;   // rms(residual), shared with the fused prediction (one norm kernel for both)
        // stacked at the end of the fused matrix (pred_reuse_stacked): no separate matmul, the host op splits the rows
        const bool reuse_stacked = mstream && mstream->pred_reuse_stacked_for(il) > 0;
        if (mstream && !skip_pred && !reuse_stacked && n_tokens <= pred_batch_max && il + 1 < n_layer && mstream->layer(il + 1) && mstream->pred_reuse_for(il + 1)) {
            x0_shared = ggml_rms_norm(ctx0, ffn_residual, hparams.f_norm_rms_eps);
            mstream_reuse_logits = build_lora_mm(mstream->pred_reuse_for(il + 1), x0_shared);
            cb(mstream_reuse_logits, "ffn_moe_reuse_logits", il);
        }
        ggml_tensor * fused = mstream && !skip_pred && mstream->n_prefetch > 0 && mstream->prob_policy &&
                              n_tokens <= pred_batch_max &&
                              il + 1 < n_layer && mstream->layer(il + 1) ? mstream->pred_fused_for(il) : nullptr;
        if (fused != nullptr) {
            // fused prediction (one-ahead and, in the second half, two-ahead): norm without weight (it is folded
            //   into the matrix) and one matmul; softmax and top-k run in the host op
            ggml_tensor * x0 = x0_shared != nullptr ? x0_shared : ggml_rms_norm(ctx0, ffn_residual, hparams.f_norm_rms_eps);
            mstream_pred_logits = build_lora_mm(fused, x0);
            cb(mstream_pred_logits, "ffn_moe_pred_fused", il);
            // early layers of the next token from layer l0_from (stacked routers, top-k in the host op): same x0
            if (il == mstream->l0_from && mstream->pred_xtok != nullptr && n_tokens == 1) {
                mstream_xtok_logits = build_lora_mm(mstream->pred_xtok, x0);
                cb(mstream_xtok_logits, "ffn_moe_pred_xtok_logits", il);
            }
        } else if (skip_pred) {
            // nothing to predict (see skip_pred)
        } else if (mstream && mstream->pred_mtp && mstream->n_prefetch > 0 && mstream->prob_policy && il == n_layer - 1 &&
                n_tokens <= pred_batch_max && mstream->layer(il + 1)) {
            // MTP layer from the last trunk layer (LLAMA_MOE_PRED_MTP_FILE): every row of a verification batch is a
            //   possible start of the next draft; the layer host op prefetches into the nextn layer
            ggml_tensor * x0 = ggml_rms_norm(ctx0, ffn_residual, hparams.f_norm_rms_eps);
            mstream_pred_logits = build_lora_mm(mstream->pred_mtp, x0);
            cb(mstream_pred_logits, "ffn_moe_pred_mtp", il);
        } else if (mstream && mstream->n_prefetch > 0 && il + 1 < n_layer && mstream->layer(il + 1) &&
                model.layers[il + 1].ffn_gate_inp && model.layers[il + 1].attn_post_norm) {
            ggml_tensor * logits = nullptr;
            if (ggml_tensor * f1 = mstream->pred_n1_rows(ctx0, il, hparams.n_expert)) {
                // the one-ahead copy was freed (pred_n1_from_fused): the n-1 rows of the fused matrix, whose norm weight is
                //   folded in, on the norm without weight
                logits = build_lora_mm(f1, ggml_rms_norm(ctx0, ffn_residual, hparams.f_norm_rms_eps)); // [n_expert, n_tokens]
            } else {
                ggml_tensor * x = build_norm(ffn_residual, model.layers[il + 1].attn_post_norm, nullptr, LLM_NORM_RMS, il);
                // the prediction may read a smaller copy of the router (f16 by default, lossless for these
                //   weights); the real routing below keeps the f32 one
                ggml_tensor * pred_w = mstream->pred_router_for(il + 1);
                logits = build_lora_mm(pred_w ? pred_w : model.layers[il + 1].ffn_gate_inp, x); // [n_expert, n_tokens]
            }
            cb(logits, "ffn_moe_pred_logits", il); // diagnostic name: router logits of layer il+1, traceable
            if (mstream->prob_policy && n_tokens == 1 && mstream->cpu_topk) {
                // raw logits to the host op, which takes softmax and top-k on the CPU (llama_moe_stream::cpu_topk)
                mstream_pred = logits;
            } else if (mstream->prob_policy && n_tokens == 1) {
                // probabilistic prefetch: top-32 candidates and their router probabilities
                const int64_t n_cand = std::min<int64_t>(llama_moe_stream::prob_candidates, logits->ne[0]);
                mstream_pred = ggml_argsort_top_k(ctx0, logits, n_cand);
                ggml_tensor * probs = ggml_soft_max(ctx0, logits);
                mstream_pred_p = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, probs, 1, probs->ne[0], probs->ne[1]), mstream_pred);
                mstream_pred_p = ggml_reshape_2d(ctx0, mstream_pred_p, n_cand, n_tokens);
            } else {
                mstream_pred = ggml_argsort_top_k(ctx0, logits, mstream->n_prefetch);
            }
            cb(mstream_pred, "ffn_moe_pred_next", il);

            // layer il+2 when it is a full-attention layer (decode): its top-K guessed from this same state with a
            //   router fitted for two layers of distance; the layer il+1 prediction above stays as it is
            // (targets 0-2 are only predicted from layer 38 of the previous token: the state of layers 0-1 predicts them badly)
            if (il + 2 >= 3 && mstream->ahead2_on(il + 2) && mstream->prob_policy && n_tokens == 1 && (mstream_pred_p != nullptr || mstream->cpu_topk) &&
                    il + 2 < n_layer && mstream->layer(il + 2) && (!hparams.is_recr(il + 2) || mstream->ahead2_listed[il + 2]) &&
                    model.layers[il + 2].ffn_gate_inp && model.layers[il + 2].attn_post_norm) {
                ggml_tensor * x2 = build_norm(ffn_residual, model.layers[il + 2].attn_post_norm, nullptr, LLM_NORM_RMS, il);
                ggml_tensor * w2 = mstream->pred_router2_for(il + 2);
                ggml_tensor * logits2 = build_lora_mm(w2 ? w2 : model.layers[il + 2].ffn_gate_inp, x2);
                cb(logits2, "ffn_moe_pred2_logits", il);
                // staircase: layer il+3 from this same state (three-ahead router), stacked as a second row so the
                //   host op runs both passes; in the graph whenever AHEAD3_LAYERS lists that target
                if (il + 3 < n_layer && mstream->ahead3_graph(il + 3) && mstream->pred_router3_for(il + 3) != nullptr &&
                        mstream->layer(il + 3) && model.layers[il + 3].attn_post_norm) {
                    ggml_tensor * x3 = build_norm(ffn_residual, model.layers[il + 3].attn_post_norm, nullptr, LLM_NORM_RMS, il);
                    ggml_tensor * logits3 = build_lora_mm(mstream->pred_router3_for(il + 3), x3);
                    cb(logits3, "ffn_moe_pred3_logits", il);
                    logits2 = ggml_concat(ctx0, logits2, logits3, 1);
                }
                // all 32 candidates: the pass values the residents with them and issues only the best ahead2_k
                const int64_t k2 = std::min<int64_t>((int64_t) llama_moe_stream::prob_candidates, logits2->ne[0]);
                if (mstream->cpu_topk) {
                    mstream_pred2 = logits2;   // top-k in the host op
                } else {
                mstream_pred2 = ggml_argsort_top_k(ctx0, logits2, k2);
                ggml_tensor * probs2 = ggml_soft_max(ctx0, logits2);
                mstream_pred2_p = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, probs2, 1, probs2->ne[0], probs2->ne[1]), mstream_pred2);
                mstream_pred2_p = ggml_reshape_2d(ctx0, mstream_pred2_p, k2, logits2->ne[1]);
                }
                cb(mstream_pred2, "ffn_moe_pred2_next", il);
            }

            // early layers of the next token (stacked routers, one matmul; top-k in the host op)
            if (il == mstream->l0_from && mstream->pred_xtok != nullptr &&
                    mstream->prob_policy && n_tokens == 1 && (mstream_pred_p != nullptr || mstream->cpu_topk)) {
                ggml_tensor * x0 = ggml_rms_norm(ctx0, ffn_residual, hparams.f_norm_rms_eps);
                mstream_xtok_logits = build_lora_mm(mstream->pred_xtok, x0);
                cb(mstream_xtok_logits, "ffn_moe_pred_xtok_logits", il);
            }
            // layer 0 of the next token, from this layer's state (il == l0_from): rms_norm without weight + ridge router
            if (mstream_pred2 == nullptr && il == mstream->l0_from && mstream->pred_router0 != nullptr && mstream->ahead2_on(0) &&
                    mstream->prob_policy && n_tokens == 1 && (mstream_pred_p != nullptr || mstream->cpu_topk) &&
                    mstream->layer(0)) {
                ggml_tensor * x0 = ggml_rms_norm(ctx0, ffn_residual, hparams.f_norm_rms_eps);
                ggml_tensor * logits0 = build_lora_mm(mstream->pred_router0, x0);
                cb(logits0, "ffn_moe_pred0_logits", il);
                const int64_t k0 = std::min<int64_t>(llama_moe_stream::prob_candidates, logits0->ne[0]);
                if (mstream->cpu_topk) {
                    mstream_pred2 = logits0;   // top-k in the host op
                } else {
                mstream_pred2 = ggml_argsort_top_k(ctx0, logits0, k0);
                ggml_tensor * probs0 = ggml_soft_max(ctx0, logits0);
                mstream_pred2_p = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, probs0, 1, probs0->ne[0], probs0->ne[1]), mstream_pred2);
                mstream_pred2_p = ggml_reshape_2d(ctx0, mstream_pred2_p, k0, n_tokens);
                }
                cb(mstream_pred2, "ffn_moe_pred0_next", il);
            }
        }

        // MOE FFN layer
        cur = build_layer_ffn(attn_post_norm, il);
        cb(cur, "ffn_out", il);
        mstream_pred = nullptr;
        mstream_pred_p = nullptr;
        mstream_pred2 = nullptr;
        mstream_pred2_p = nullptr;
        mstream_pred_logits = nullptr;
        mstream_xtok_logits = nullptr;
        mstream_reuse_logits = nullptr;

        // Residual connection for FFN - add to the tensor from before post_attention_layernorm
        cur = ggml_add(ctx0, cur, ffn_residual);
        cb(cur, "post_moe", il);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // Input for next layer
        inpL = cur;
    }
    cur = inpL;

    // post-norm hidden state feeds both the LM head and the MTP seed below
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (crop_after_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // LM head
    // with the pruned head from the GGUF (output.kept) the model has no full head (unless LLAMA_VOCAB_FULL_HEAD): every
    //   output gets the kept logits over -inf for the rest of the vocabulary, or compact logits
    const bool kept_only = mstream && mstream->vocab_head != nullptr && mstream->vocab_head == model.output;
    if (mstream && mstream->vocab_head != nullptr && (cur->ne[1] == 1 || params.vocab_compact || kept_only)) {
        // pruned head - logits of the kept tokens, scattered over a -inf vector of the full vocabulary
        ggml_tensor * lk = build_lora_mm(mstream->vocab_head, cur);                       // [n_keep, n_out]
        if (params.vocab_compact) {
            cur = lk;   // compact logits, mapped to token ids by the sampler
        } else {
            cur = build_pruned_head_full(lk);
        }
    } else {
        cur = build_lora_mm(model.output, cur);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen35moe::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // single-token decode with qkv and z back to back in the GGUF: one matmul, two contiguous views
    if (ggml_tensor * qz = mstream && input->ne[1] <= qwen35moe_small_merge_max() ? mstream->qkvz_for(il) : nullptr) {
        const int64_t n_qkv = model.layers[il].wqkv->ne[1];
        const int64_t n_tok = input->ne[1];
        ggml_tensor * m = build_lora_mm(qz, input);
        cb(m, "linear_attn_qkvz", il);
        ggml_tensor * qkv_mixed = ggml_view_2d(ctx0, m, n_qkv, n_tok, m->nb[1], 0);
        if (n_tok > 1) { qkv_mixed = ggml_cont(ctx0, qkv_mixed); }
        qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, n_qkv, n_seq_tokens, n_seqs);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);
        ggml_tensor * z = ggml_view_2d(ctx0, m, m->ne[0] - n_qkv, n_tok, m->nb[1], ggml_row_size(m->type, n_qkv));
        if (n_tok > 1) { z = ggml_cont(ctx0, z); }
        cb(z, "z", il);
        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen35moe::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated_silu = ggml_silu(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated_silu);
}

ggml_tensor * llama_model_qwen35moe::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        ggml_tensor *             inp_out_ids,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Order: joint QG projection, QG split, Q norm, KV projection, K norm, RoPE, attention

    // Qwen3Next uses a single Q projection that outputs query + gate
    auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[il], cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    // Apply Q normalization
    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    // Apply K normalization
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    // Attention computation
    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp,
                nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "attn_pregate", il);

    if (inp_out_ids) {
        cur  = ggml_get_rows(ctx0, cur,  inp_out_ids);
        gate = ggml_get_rows(ctx0, gate, inp_out_ids);
    }

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen35moe::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = d_inner / num_v_heads;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    // Input projections
    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    // single-token decode with alpha and beta back to back: one matmul, two contiguous views (alpha first)
    const int64_t n_tok_ab = cur->ne[1];
    ggml_tensor * ab = mstream && n_tok_ab <= qwen35moe_small_merge_max() ? mstream->ssm_ab_for(il) : nullptr;
    ggml_tensor * ab_out = ab ? build_lora_mm(ab, cur) : nullptr;
    ggml_tensor * beta = ab_out ? ggml_view_2d(ctx0, ab_out, num_v_heads, n_tok_ab, ab_out->nb[1], ggml_row_size(ab_out->type, num_v_heads))
                                : build_lora_mm(model.layers[il].ssm_beta, cur);
    if (ab_out && n_tok_ab > 1) { beta = ggml_cont(ctx0, beta); }
    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
    cb(beta, "beta", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha = ab_out ? ggml_view_2d(ctx0, ab_out, num_v_heads, n_tok_ab, ab_out->nb[1], 0)
                                 : build_lora_mm(model.layers[il].ssm_alpha, cur);
    if (ab_out && n_tok_ab > 1) { alpha = ggml_cont(ctx0, alpha); }
    alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    cb(alpha, "alpha", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];
    const int64_t conv_channels    = d_inner + 2 * hparams.ssm_n_group * hparams.ssm_d_state;

    ggml_tensor * conv_input = build_conv_state(inp, conv_states_all, qkv_mixed, conv_kernel_size, conv_channels, il);

    // single-token decode with the sequence state already in its own cell: hand the gated delta net
    //   op a view of the cache instead of a gathered copy (~2 MB per layer and token). The decode kernel
    //   (fused with the cache copy) loads each thread's state row into registers before writing that same
    //   row back, so reading and writing in place gives the same result. Prefill keeps the copy.
    // LLAMA_RS_INPLACE_SNAPSHOTS=1: also with rollback snapshots (speculative verification, n_rs_seq > 0). A single-token
    //   ubatch writes no snapshot, and main_in_place already requires the state to be in its own cell (no pending rollback)
    static const bool inplace_with_snapshots = [] {
        const char * v = getenv("LLAMA_RS_INPLACE_SNAPSHOTS");
        return v != nullptr && atoi(v) != 0;
    }();
    // rs_replay (MTP verification): the state of the cell in place for any ubatch length (rs_replay_cells); the replay
    //   kernel writes no snapshots and loads each thread's state elements before writing them back
    llm_graph_get_rows_fn state_in_place = rs_replay_cells(inp);
    if (state_in_place == nullptr && inp->main_in_place && n_seq_tokens == 1 && (!cparams.n_rs_seq || inplace_with_snapshots)) {
        const uint32_t head = inp->mctx->get_head();
        state_in_place = [head, n_seqs](ggml_context * ctx, ggml_tensor * states, ggml_tensor * ids) {
            GGML_UNUSED(ids);
            return ggml_view_2d(ctx, states, states->ne[0], n_seqs, states->nb[1], head*states->nb[1]);
        };
    }
    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs, state_in_place);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    // Calculate the total conv dimension
    int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, qkv_dim);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    //q_conv = ggml_cont_4d(ctx0, q_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //k_conv = ggml_cont_4d(ctx0, k_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //v_conv = ggml_cont_4d(ctx0, v_conv, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    // z: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * n_tokens * n_seqs, head_dim]
    ggml_tensor * z_2d = ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // Apply gated normalization: self.norm(core_attn_out, z)
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    // Final reshape: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * head_dim , n_tokens * n_seqs ]
    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);

    // Output projection
    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen35moe::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    // Check if this is an MoE layer
    GGML_ASSERT(model.layers[il].ffn_gate_inp != nullptr);

    // Shared expert, built first (tensors only: the graph order comes from the expansion). With the overlap
    //   it is expanded right after the streaming remap and runs while the CPU places the routed experts.
    ggml_tensor * ffn_shexp = nullptr;
    // router + shared gate in one matmul (single-token decode): routing logits = first n_expert rows
    // in decode, the 16-bit copy of the router (bf16: the same weights and, in the matrix-vector kernel, the same
    //   arithmetic as f32; the prefill keeps f32, whose matrix-matrix bf16 kernel would round the activations)
    ggml_tensor * rsg = nullptr;
    const int64_t n_tok_r = cur->ne[1];
    ggml_tensor * r16 = mstream && n_tok_r <= qwen35moe_small_merge_max() ? mstream->router_f16_for(il) : nullptr;
    if (r16 != nullptr && r16->ne[1] > n_expert) {
        rsg = build_lora_mm(r16, cur);
        cb(rsg, "ffn_moe_logits_shgate", il);
    } else if (ggml_tensor * rs = mstream && n_tok_r <= qwen35moe_small_merge_max() && r16 == nullptr ? mstream->router_shgate_for(il) : nullptr) {
        rsg = build_lora_mm(rs, cur);
        cb(rsg, "ffn_moe_logits_shgate", il);
    }
    ggml_tensor * gate_up = mstream ? mstream->shexp_gate_up_for(il) : nullptr;
    if (gate_up != nullptr) {
        // gate and up in one matmul over the same bytes, swiglu on the halves (silu(gate) * up), then down
        ggml_tensor * gu = build_lora_mm(gate_up, cur);
        cb(gu, "ffn_gate_up_shexp", il);
        gu = ggml_swiglu(ctx0, gu);
        cb(gu, "ffn_swiglu", il);
        ffn_shexp = build_lora_mm(model.layers[il].ffn_down_shexp, gu);
        cb(ffn_shexp, "ffn_shexp", il);
    }
    if (gate_up == nullptr && model.layers[il].ffn_up_shexp != nullptr) {
        ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL,
                model.layers[il].ffn_gate_shexp, NULL,
                model.layers[il].ffn_down_shexp, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);
    }
    if (ffn_shexp != nullptr) {
        // Apply shared expert gating as in the reference implementation
        // The shared expert has its own gate that is sigmoided
        // Note: ffn_gate_inp_shexp is the shared expert gate (outputs 1 value per token)
        ggml_tensor * shared_gate = nullptr;
        if (rsg != nullptr) {
            shared_gate = ggml_view_2d(ctx0, rsg, 1, n_tok_r, rsg->nb[1], ggml_row_size(rsg->type, n_expert));   // last row
            if (n_tok_r > 1) { shared_gate = ggml_cont(ctx0, shared_gate); }
        } else {
            // in bf16 (repacker, vortiax.router_bf16) the prefill casts it to f32 first, as the router (see build_moe_ffn)
            ggml_tensor * sg = model.layers[il].ffn_gate_inp_shexp;
            if (sg->type == GGML_TYPE_BF16 && cur->ne[1] > 1) {
                sg = ggml_cast(ctx0, sg, GGML_TYPE_F32);
            }
            shared_gate = build_lora_mm(sg, cur);
        }
        cb(shared_gate, "shared_expert_gate", il);

        // Apply sigmoid to the gate
        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        // Apply the gate to the shared expert output
        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);
    }

    // read on every graph build (cheap) so it can be switched between tokens for A/B
    const char * overlap_env = std::getenv("LLAMA_MOE_STREAM_OVERLAP");
    const bool overlap = overlap_env == nullptr || atoi(overlap_env) != 0;
    mstream_overlap = overlap ? ffn_shexp : nullptr;
    // f16 copy of the router when there is one (llama_moe_stream::router_f16)
    ggml_tensor * gate_inp = r16 != nullptr && r16->ne[1] == n_expert ? r16 : model.layers[il].ffn_gate_inp;
    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            rsg ? (n_tok_r != 1 ? ggml_cont(ctx0, ggml_view_2d(ctx0, rsg, n_expert, n_tok_r, rsg->nb[1], 0))
                               : ggml_view_2d(ctx0, rsg, n_expert, n_tok_r, rsg->nb[1], 0)) : nullptr, model.layers[il].ffn_gate_up_exps);   // n_tok_r 0: a prefill ubatch without outputs (last layer)
    cb(moe_out, "ffn_moe_out", il);
    mstream_overlap = nullptr;

    if (ffn_shexp != nullptr) {
        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// LLM_GRAPH_TYPE_DECODER_MTP draft head for Qwen3.5/3.6 MoE
llama_model_qwen35moe::graph_mtp::graph_mtp(const llm_graph_params & params)
    : llm_graph_context(params) {
    GGML_ASSERT(hparams.n_layer_nextn > 0 && "QWEN35MOE MTP requires n_layer_nextn > 0");
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "QWEN35MOE MTP currently only supports a single MTP block");

    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj    && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm      && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm      && "MTP block missing nextn.hnorm");
    GGML_ASSERT(layer.ffn_gate_inp     && "MTP block missing ffn_gate_inp");

    // TODO: extract in a common llm_graph_context::build_inp_embd_h()
    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    // TODO: make static using `ggml_build_forward_select()`
    //       see llm_graph_context::build_inp_embd() for reference
    ggml_tensor * tok_embd;
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;

        tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd);

    ggml_tensor * h_embd = inp->h;

    res->add_input(std::move(inp));

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * h_norm = build_norm(h_embd, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * concat = ggml_concat(ctx0, e_norm, h_norm, /*dim=*/ 0);
    cb(concat, "mtp_concat", il);

    ggml_tensor * cur = build_lora_mm(layer.nextn.eh_proj, concat);
    cb(cur, "mtp_eh_proj", il);

    ggml_tensor * inpSA = cur;

    cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_norm", il);

    auto [Qcur_full, Kcur, Vcur] = build_qkv(layer, cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "mtp_Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            0);
    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "mtp_Qcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "mtp_gate", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "mtp_Kcur_normed", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    cb(Vcur, "mtp_Vcur", il);

    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    const float kq_scale = hparams.f_attention_scale == 0.0f
            ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp_attn,
            nullptr, nullptr,
            Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "mtp_attn_pregate", il);

    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
    cur = build_lora_mm(layer.wo, cur);
    cb(cur, "mtp_attn_out", il);

    cur = ggml_add(ctx0, cur, inpSA);
    cb(cur, "mtp_attn_residual", il);

    // Vortiax (2026-12-24, as in nemochonk.cpp and qwen4exp.cpp): with the nextn state masked to the output rows, the MoE part runs only
    //   for those. The rest (the accepted tokens of the last pass, merged into the draft step, and the prompt) only feeds the KV cells
    //   of this layer, written before this point: same draft, without the reads and products of experts nobody uses
    const bool crop = cparams.embeddings_nextn_masked && inp_out_ids != nullptr;
    if (crop) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }
    if (cur->ne[1] > 0) {
    // VX_MTP_DRAFT_READ_K=m: the draft step waits only for its m best experts (llama_moe_stream_layer::draft_read_k)
    static const int read_k = [] { const char * v = std::getenv("VX_MTP_DRAFT_READ_K"); return v == nullptr ? 0 : atoi(v); }();
    if (mstream && mstream->layer(il) != nullptr) {
        mstream->layer(il)->draft_read_k = read_k > 0 && read_k < n_expert_used && cur->ne[1] == 1 ? (uint32_t) read_k : 0;
    }

    ggml_tensor * ffn_residual = cur;
    cur = build_norm(cur, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_post_norm", il);

    // MoE FFN — routed experts plus gated shared expert (mirrors qwen35moe).
    // VX_MTP_OVERLAP (default on): mirror trunk's merged shared-expert/router matrices and overlap the shared expert
    //   with the streaming host-op stop of the MTP layer; VX_MTP_OVERLAP=0 keeps the original unmerged sequential path.
    static const bool mtp_overlap = [] { const char * v = std::getenv("VX_MTP_OVERLAP"); return v == nullptr || atoi(v) != 0; }();
    ggml_tensor * moe_out = nullptr;
    ggml_tensor * ffn_shexp = nullptr;
    if (mtp_overlap) {
        ggml_tensor * rsg = nullptr;
        const int64_t n_tok_r = cur->ne[1];
        ggml_tensor * r16 = mstream && n_tok_r <= qwen35moe_small_merge_max() ? mstream->router_f16_for(il) : nullptr;
        if (r16 != nullptr && r16->ne[1] > n_expert) {
            rsg = build_lora_mm(r16, cur);
            cb(rsg, "mtp_ffn_moe_logits_shgate", il);
        } else if (ggml_tensor * rs = mstream && n_tok_r <= qwen35moe_small_merge_max() && r16 == nullptr ? mstream->router_shgate_for(il) : nullptr) {
            rsg = build_lora_mm(rs, cur);
            cb(rsg, "mtp_ffn_moe_logits_shgate", il);
        }
        ggml_tensor * gate_up = mstream ? mstream->shexp_gate_up_for(il) : nullptr;
        if (gate_up != nullptr) {
            ggml_tensor * gu = build_lora_mm(gate_up, cur);
            cb(gu, "mtp_ffn_gate_up_shexp", il);
            gu = ggml_swiglu(ctx0, gu);
            cb(gu, "mtp_ffn_swiglu", il);
            ffn_shexp = build_lora_mm(layer.ffn_down_shexp, gu);
            cb(ffn_shexp, "mtp_ffn_shexp", il);
        }
        if (gate_up == nullptr && layer.ffn_up_shexp != nullptr) {
            ffn_shexp =
                build_ffn(cur,
                    layer.ffn_up_shexp,   nullptr,
                    layer.ffn_gate_shexp, nullptr,
                    layer.ffn_down_shexp, nullptr,
                    nullptr,
                    LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(ffn_shexp, "mtp_ffn_shexp", il);
        }
        if (ffn_shexp != nullptr) {
            ggml_tensor * shared_gate = nullptr;
            if (rsg != nullptr) {
                shared_gate = ggml_view_2d(ctx0, rsg, 1, n_tok_r, rsg->nb[1], ggml_row_size(rsg->type, n_expert));
                if (n_tok_r > 1) { shared_gate = ggml_cont(ctx0, shared_gate); }
            } else {
                ggml_tensor * sg = layer.ffn_gate_inp_shexp;
                if (sg->type == GGML_TYPE_BF16 && cur->ne[1] > 1) {
                    sg = ggml_cast(ctx0, sg, GGML_TYPE_F32);
                }
                shared_gate = build_lora_mm(sg, cur);
            }
            shared_gate = ggml_sigmoid(ctx0, shared_gate);
            cb(shared_gate, "mtp_shared_expert_gate_sigmoid", il);

            ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
            cb(ffn_shexp, "mtp_ffn_shexp_gated", il);
        }
        const char * overlap_env = std::getenv("LLAMA_MOE_STREAM_OVERLAP");
        const bool overlap = overlap_env == nullptr || atoi(overlap_env) != 0;
        mstream_overlap = overlap ? ffn_shexp : nullptr;
        ggml_tensor * gate_inp = r16 != nullptr && r16->ne[1] == n_expert ? r16 : layer.ffn_gate_inp;
        moe_out =
            build_moe_ffn(cur,
                gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                nullptr,
                n_expert, n_expert_used,
                LLM_FFN_SILU, true,
                hparams.expert_weights_scale,
                LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
                rsg ? (n_tok_r != 1 ? ggml_cont(ctx0, ggml_view_2d(ctx0, rsg, n_expert, n_tok_r, rsg->nb[1], 0))
                                    : ggml_view_2d(ctx0, rsg, n_expert, n_tok_r, rsg->nb[1], 0)) : nullptr,
                layer.ffn_gate_up_exps);
        cb(moe_out, "mtp_ffn_moe_out", il);
        mstream_overlap = nullptr;
        cur = ffn_shexp != nullptr ? ggml_add(ctx0, moe_out, ffn_shexp) : moe_out;
    } else {
        moe_out =
            build_moe_ffn(cur,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                nullptr,
                n_expert, n_expert_used,
                LLM_FFN_SILU, true,
                hparams.expert_weights_scale,
                LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
                nullptr, layer.ffn_gate_up_exps);
        cb(moe_out, "mtp_ffn_moe_out", il);

        if (layer.ffn_up_shexp != nullptr) {
            ffn_shexp =
                build_ffn(cur,
                    layer.ffn_up_shexp,   nullptr,
                    layer.ffn_gate_shexp, nullptr,
                    layer.ffn_down_shexp, nullptr,
                    nullptr,
                    LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(ffn_shexp, "mtp_ffn_shexp", il);

            ggml_tensor * shared_gate = build_lora_mm(layer.ffn_gate_inp_shexp, cur);
            shared_gate = ggml_sigmoid(ctx0, shared_gate);
            cb(shared_gate, "mtp_shared_expert_gate_sigmoid", il);

            ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
            cb(ffn_shexp, "mtp_ffn_shexp_gated", il);

            cur = ggml_add(ctx0, moe_out, ffn_shexp);
        } else {
            cur = moe_out;
        }
    }
    cb(cur, "mtp_ffn_out", il);

    cur = ggml_add(ctx0, cur, ffn_residual);
    cb(cur, "mtp_post_ffn", il);
    }

    ggml_tensor * head_norm_w = layer.nextn.shared_head_norm
            ? layer.nextn.shared_head_norm
            : model.output_norm;
    GGML_ASSERT(head_norm_w && "QWEN35MOE MTP: missing both nextn.shared_head_norm and output_norm");
    cur = build_norm(cur, head_norm_w, nullptr, LLM_NORM_RMS, -1);

    // masked nextn rows are read as the first n_outputs rows of t_h_nextn: hand over the output rows, not the first
    //   tokens of the batch (a catch-up batch whose last token is the first draft step read the state of token 0)
    if (cparams.embeddings_nextn_masked) {
        if (!crop) { cur = ggml_get_rows(ctx0, cur, inp_out_ids); }
        cb(cur, "h_nextn", -1);
        res->t_h_nextn = cur;
    } else {
        cb(cur, "h_nextn", -1);
        res->t_h_nextn = cur;

        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }
    cb(cur, "mtp_shared_head_norm", -1);

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    // draft head in fewer bits (LLAMA_MTP_DRAFT_HEAD): same rows as the pruned head, only for the draft step
    if (!layer.nextn.shared_head_head && mstream && mstream->mtp_draft_head &&
            model.output == mstream->vocab_head) {
        head_w = mstream->mtp_draft_head;
    }
    GGML_ASSERT(head_w && "QWEN35MOE MTP: missing LM head (nextn.shared_head_head or model.output)");
    if (model.d2t) {
        GGML_ASSERT(head_w->ne[1] == model.d2t->ne[0] && "QWEN MTP: selected LM head output dimension must match d2t draft vocabulary size");
    }
    cur = build_lora_mm(head_w, cur);
    // the pruned head gives one logit per kept row: back to token ids, unless the caller maps the rows itself
    if (!params.vocab_compact && !layer.nextn.shared_head_head && mstream && mstream->vocab_head != nullptr &&
            model.output == mstream->vocab_head) {
        cur = build_pruned_head_full(cur);
    }
    cb(cur, "result_output", -1);

    if (model.d2t) {
        const int64_t n_draft_vocab = cur->ne[0];
        const int64_t n_outputs     = cur->ne[1];
        const int64_t n_vocab_full  = (int64_t) model.vocab.n_tokens();

        ggml_tensor * logits = ggml_fill(ctx0,
                ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab_full, n_outputs), -INFINITY);
        cur = ggml_set_rows(ctx0, logits,
                ggml_reshape_3d(ctx0, cur,       1,             n_draft_vocab, n_outputs),
                ggml_reshape_3d(ctx0, model.d2t, n_draft_vocab, 1,             1));
        cur = ggml_reshape_2d(ctx0, cur, n_vocab_full, n_outputs);
        cb(cur, "result_output_d2t", -1);
    }

    res->t_logits = cur;
}
