#include <cstdlib>
#include <cstring>
#include "models.h"
#include "../llama-moe-stream.h"

void llama_model_flint::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hparams.n_layer_dense_lead);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,          hparams.expert_gating_func);

    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp);
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);
    ml.get_arr(LLM_KV_ATTENTION_ROPE_PATTERN, hparams.rope_pattern);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa);
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    type = LLM_TYPE_UNKNOWN;
}

void llama_model_flint::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_ff_exp        = hparams.n_ff_exp();

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    // pruned head stored in the GGUF by the repacker (output.kept + vortiax.out_kept_ids), as in qwen35moe: with
    //   expert streaming only those rows are resident and the full head is never loaded
    const auto * w_kept = ml->get_weight("output.kept");
    if (w_kept != nullptr && moe_stream() != nullptr) {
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

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);

        layer.attn_sinks = create_tensor(tn(LLM_TENSOR_ATTN_SINKS, "weight", i), {n_head}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);

        if (i < (int) hparams.n_layer_dense_lead) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, 0);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, 0);
        } else {
            layer.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {n_embd, n_expert}, 0);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", i), {n_expert}, TENSOR_NOT_REQUIRED);

            if (n_expert == 0) {
                throw std::runtime_error("n_expert must be > 0");
            }
            if (n_expert_used == 0) {
                throw std::runtime_error("n_expert_used must be > 0");
            }

            // MoE branch
            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {  n_embd, n_ff_exp, n_expert}, 0);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp,   n_embd, n_expert}, 0);
            layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {  n_embd, n_ff_exp, n_expert}, 0);

            // Shared expert branch
            layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, hparams.n_ff_shexp}, 0);
            layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {        hparams.n_ff_shexp, n_embd}, 0);
            layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, hparams.n_ff_shexp}, 0);
        }
    }
}

llama_rope_params llama_model_flint::get_rope_params(const llama_cparams & cparams, int il) const {
    auto res = llama_model::get_rope_params(cparams, il);

    // the SWA layers use the global base and scale
    res.freq_base  = cparams.rope_freq_base;
    res.freq_scale = cparams.rope_freq_scale;

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_flint::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// LLAMA_MOE_SMALL_MERGE_MAX=N: up to N tokens per ubatch use the matrices merged by the loader (Q+K+V, shared expert
//   gate+up), as in qwen35moe. Default 1: single-token decode only (in a batch Metal picks other kernels for the merged
//   matrix, with other sums)
static int64_t flint_small_merge_max() {
    static const int64_t n = [] {
        const char * v = getenv("LLAMA_MOE_SMALL_MERGE_MAX");
        const int x = v != nullptr ? atoi(v) : 0;
        return (int64_t) (x >= 1 && x <= 8 ? x : 1);
    }();
    return n;
}

llama_model_flint::graph::graph(const llm_graph_params & params) :
    llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv_iswa();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;
        ggml_tensor * inpSA = inpL;

        // norm
        cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self_attention
        {
            // Q+K+V as one matrix over the same bytes (attn_qkv_merged, made by the loader with expert streaming): only in
            //   single-token decode, as in qwen35moe; in a batch the separate matrices, whose kernels give other sums
            const llama_layer * ly = &model.layers[il];
            llama_layer ly_sep;
            if (ly->wqkv != nullptr && n_tokens > flint_small_merge_max() &&
                    strncmp(ggml_get_name(ly->wqkv), "attn_qkv_merged", 15) == 0) {
                ly_sep = *ly;
                ly_sep.wqkv = nullptr;
                ly = &ly_sep;
            }

            // compute Q and K and RoPE them
            auto [Qcur, Kcur, Vcur] = build_qkv(*ly, cur,
                    n_embd_head, n_head, n_head_kv, il);

            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
            Qcur = build_rope(Qcur, inp_pos, il);
            Kcur = build_rope(Kcur, inp_pos, il);
            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp_attn,
                    model.layers[il].wo, model.layers[il].wo_b, model.layers[il].wo_s,
                    Qcur, Kcur, Vcur, nullptr, model.layers[il].attn_sinks, nullptr, 1.0f / sqrtf(float(n_embd_head)), il);
        }
        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0, cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }
        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        const bool is_moe_layer = (uint32_t) il >= hparams.n_layer_dense_lead;

        if (mstream) {
            build_stream_pred(ffn_inp, il, is_moe_layer);
        }

        // MoE branch
        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        if (!is_moe_layer) {
            cur = build_ffn(cur,
                    model.layers[il].ffn_up, NULL, model.layers[il].ffn_up_s,
                    model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,
                    model.layers[il].ffn_down, NULL, model.layers[il].ffn_down_s,
                    NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(cur, "ffn_out", il);
        } else if (mstream == nullptr) {
            ggml_tensor * moe_out = build_moe_ffn(cur,
                model.layers[il].ffn_gate_inp,
                model.layers[il].ffn_up_exps,
                model.layers[il].ffn_gate_exps,
                model.layers[il].ffn_down_exps,
                model.layers[il].ffn_exp_probs_b,
                n_expert, n_expert_used,
                LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il, nullptr, nullptr,
                model.layers[il].ffn_up_exps_s,
                model.layers[il].ffn_gate_exps_s,
                model.layers[il].ffn_down_exps_s);
            cb(moe_out, "ffn_moe_out", il);

            {
                ggml_tensor * ffn_shexp =
                    build_ffn(cur,
                        model.layers[il].ffn_up_shexp, NULL, model.layers[il].ffn_up_shexp_s,
                        model.layers[il].ffn_gate_shexp, NULL, model.layers[il].ffn_gate_shexp_s,
                        model.layers[il].ffn_down_shexp, NULL, model.layers[il].ffn_down_shexp_s,
                        NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
                cb(ffn_shexp, "ffn_shexp", il);

                cur = ggml_add(ctx0, moe_out, ffn_shexp);
                cb(cur, "ffn_out", il);
            }
        } else {
            cur = build_stream_moe(cur, il);
        }
        mstream_pred = nullptr;
        mstream_pred_p = nullptr;
        mstream_pred2 = nullptr;
        mstream_pred2_p = nullptr;
        mstream_pred_logits = nullptr;
        mstream_xtok_logits = nullptr;
        mstream_reuse_logits = nullptr;

        cur = ggml_add(ctx0, cur, ffn_inp);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }
    cur = inpL;

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    // pruned head (output.kept, see qwen35moe): at most one output per ubatch unless the logits are compact
    const bool kept_only = mstream && mstream->vocab_head != nullptr && mstream->vocab_head == model.output;
    if (mstream && mstream->vocab_head != nullptr && (cur->ne[1] == 1 || params.vocab_compact)) {
        const int64_t n_keep = mstream->vocab_head->ne[1];
        ggml_tensor * lk = build_lora_mm(mstream->vocab_head, cur);                       // [n_keep, n_out]
        if (params.vocab_compact) {
            cur = lk;
        } else {
            ggml_tensor * full = ggml_set_rows(ctx0, mstream->vocab_full, ggml_reshape_2d(ctx0, lk, 1, n_keep), mstream->vocab_ids);
            cur = ggml_reshape_2d(ctx0, full, mstream->vocab_full->ne[1], 1);
        }
    } else {
        if (kept_only && cur->ne[1] > 1) {
            GGML_ABORT("pruned LM head (output.kept): at most one output per ubatch");
        }
        cur = build_lora_mm(model.output, cur, model.output_s);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

// MoE streaming prefetch: this layer's residual (ffn_inp) through the NEXT layers' FFN norm and router (or the learned
//   prediction routers, LLAMA_MOE_PRED_ROUTER*_FILE) to guess their experts. The router is a sigmoid without expert bias,
//   so the raw logits rank the experts as the model does (the host op takes softmax and top-k as in qwen35moe)
// LLAMA_MOE_PRED_BATCH_MAX=N (speculative verification): the fused prediction also for batches of up to N tokens, as in qwen35moe
static int64_t flint_pred_batch_max() {
    static const int64_t n = [] {
        const char * v = getenv("LLAMA_MOE_PRED_BATCH_MAX");
        const int x = v != nullptr ? atoi(v) : 0;
        return (int64_t) (x >= 1 && x <= 8 ? x : 1);
    }();
    return n;
}

void llama_model_flint::graph::build_stream_pred(ggml_tensor * ffn_inp, int il, bool is_moe_layer) {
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
        return ggml_add(ctx0, ggml_sigmoid(ctx0, logits), model.layers[t].ffn_exp_probs_b);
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
                pl = ggml_add(ctx0, ggml_sigmoid(ctx0, pl), fbias);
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
    if (mstream->pred_reuse_stacked_for(il) == 0 && n_tokens <= flint_pred_batch_max() && mstream->pred_reuse_for(il + 1)) {
        mstream_reuse_logits = build_lora_mm(mstream->pred_reuse_for(il + 1), get_x0());
        cb(mstream_reuse_logits, "ffn_moe_reuse_logits", il);
    }

    ggml_tensor * fused = mstream->fused_pred && n_tokens <= flint_pred_batch_max() &&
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
            mstream_pred_logits = ggml_add(ctx0, ggml_sigmoid(ctx0, mstream_pred_logits), fbias);
        }
        cb(mstream_pred_logits, "ffn_moe_pred_fused", il);
        if (il == mstream->l0_from && mstream->pred_xtok != nullptr && n_tokens == 1) {
            mstream_xtok_logits = build_lora_mm(mstream->pred_xtok, get_x0());
            cb(mstream_xtok_logits, "ffn_moe_pred_xtok_logits", il);
        }
        return;
    }

    ggml_tensor * w1 = mstream->pred_router_for(il + 1);
    ggml_tensor * logits = build_lora_mm(w1 ? w1 : model.layers[il + 1].ffn_gate_inp, router_in(il + 1)); // [n_expert, n_tokens]
    cb(logits, "ffn_moe_pred_logits", il);
    logits = scores(il + 1, logits);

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
//   - the router in its 16-bit copy in decode (bf16: same weights, the mat-vec kernel sums as the f32 one), f32 in the prefill
//   - the shared expert gate+up as one matrix over the same bytes (llama_moe_stream::shexp_gate_up)
//   - the shared expert placed right after the host op (LLAMA_MOE_STREAM_OVERLAP), so the GPU runs it while the CPU places
//     the routed experts
ggml_tensor * llama_model_flint::graph::build_stream_moe(ggml_tensor * cur, int il) {
    const auto & layer = model.layers[il];

    // LLAMA_MOE_FLINT_SHEXP_MERGE=1: gate+up of the shared expert as one matrix in decode (same text). Off by default: on the
    //   Mac (M1 Pro) the two matrices overlapped with the stop are ~1.2 ms/token faster
    static const bool shexp_merge = [] { const char * v = getenv("LLAMA_MOE_FLINT_SHEXP_MERGE"); return v != nullptr && atoi(v) != 0; }();
    ggml_tensor * ffn_shexp = nullptr;
    if (ggml_tensor * gate_up = shexp_merge && n_tokens <= flint_small_merge_max() ? mstream->shexp_gate_up_for(il) : nullptr) {
        ggml_tensor * gu = build_lora_mm(gate_up, cur);
        cb(gu, "ffn_gate_up_shexp", il);
        gu = ggml_swiglu(ctx0, gu);
        cb(gu, "ffn_swiglu", il);
        ffn_shexp = build_lora_mm(layer.ffn_down_shexp, gu, layer.ffn_down_shexp_s);
    } else {
        ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp, NULL, layer.ffn_up_shexp_s,
                layer.ffn_gate_shexp, NULL, layer.ffn_gate_shexp_s,
                layer.ffn_down_shexp, NULL, layer.ffn_down_shexp_s,
                NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
    }
    cb(ffn_shexp, "ffn_shexp", il);

    // router logits (passed to build_moe_ffn as probs_in): with an f32 router, its bf16 copy in decode (the same
    //   weights when they are exact in bf16; the mat-vec kernel sums as the f32 one). A bf16 router (the released GGUF)
    //   is used as it is, as without streaming
    ggml_tensor * r16 = n_tokens == 1 ? mstream->router_f16_for(il) : nullptr;
    ggml_tensor * gi  = r16 != nullptr && r16->ne[1] == n_expert ? r16 : layer.ffn_gate_inp;
    ggml_tensor * logits = build_lora_mm(gi, cur);
    cb(logits, "ffn_moe_logits", il);

    // read on every graph build (cheap) so it can be switched between tokens for A/B
    const char * overlap_env = std::getenv("LLAMA_MOE_STREAM_OVERLAP");
    mstream_overlap = overlap_env == nullptr || atoi(overlap_env) != 0 ? ffn_shexp : nullptr;

    ggml_tensor * moe_out = build_moe_ffn(cur,
            nullptr,
            layer.ffn_up_exps,
            layer.ffn_gate_exps,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            n_expert, n_expert_used,
            LLM_FFN_SILU, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits, nullptr,
            layer.ffn_up_exps_s,
            layer.ffn_gate_exps_s,
            layer.ffn_down_exps_s);
    cb(moe_out, "ffn_moe_out", il);
    mstream_overlap = nullptr;

    cur = ggml_add(ctx0, moe_out, ffn_shexp);
    cb(cur, "ffn_out", il);
    return cur;
}
