#include "models.h"
#include "../llama-moe-stream.h"

#include <cstdlib>

void llama_model_minicpm5_moe::load_arch_hparams(llama_model_loader & ml) {
    if (hparams.n_embd_head_k_full != hparams.n_embd_head_v_full) {
        throw std::runtime_error("MiniCPM5 MoE requires equal key and value head sizes");
    }

    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hparams.n_layer_dense_lead);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,         hparams.expert_gating_func, false);

    if (hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_NONE) {
        hparams.expert_gating_func = LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID;
    }
    type = LLM_TYPE_UNKNOWN;
}

void llama_model_minicpm5_moe::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;
    const int64_t n_expert_shared = hparams.n_expert_shared;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);

    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    const int64_t n_ff_exp = hparams.n_ff_exp();

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        // attention pre-normalization
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, 0);

        // attention projections
        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        // attention gating
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head_k * n_head}, 0);

        // FFN pre-normalization
        layer.ffn_norm      = create_tensor(tn(LLM_TENSOR_FFN_NORM,      "weight", i), {n_embd}, 0);

        if (static_cast<uint32_t>(i) >= hparams.n_layer_dense_lead) {
            // MoE layers
            layer.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {n_embd, n_expert}, 0);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", i), {n_expert}, 0);

            // grouped expert weights (supports fused ffn_gate_up_exps from gguf-merge-gate-up.py)
            layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", i), {n_embd, n_ff_exp * 2, n_expert}, TENSOR_NOT_REQUIRED);
            if (layer.ffn_gate_up_exps == nullptr) {
                layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
                layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
            }
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd, n_expert}, 0);

            // shared expert
            if (n_expert_shared > 0) {
                const int64_t n_ff_shexp = n_ff_exp * n_expert_shared;
                layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_ff_shexp}, 0);
                layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_shexp, n_embd}, 0);
                layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff_shexp}, 0);
            }
        } else {
            // Dense layers
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_minicpm5_moe::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_minicpm5_moe::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();
    auto * inp_attn = build_attn_inp_kv();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const float kq_scale = 1.0f/sqrtf(float(n_embd_head));

    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        // attention pre-normalization (pre)
        cur = build_norm(inpL,
                model.layers[il].attn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention
        {
            ggml_tensor * attn_inp = cur;  // save input for gate computation

            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            // compute gate from input
            ggml_tensor * gate = build_lora_mm(model.layers[il].wqkv_gate, attn_inp);
            cb(gate, "attn_gate_proj", il);

            Qcur = build_rope(Qcur, inp_pos, il);
            cb(Qcur, "Qcur_rope", il);

            Kcur = build_rope(Kcur, inp_pos, il);
            cb(Kcur, "Kcur_rope", il);

            cur = build_attn(inp_attn,
                    NULL, NULL,  // wo will be applied after gating
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);

            // attention gating: attn_out * sigmoid(gate) BEFORE o_proj
            gate = ggml_sigmoid(ctx0, gate);
            cb(gate, "attn_gate_sig", il);
            cur = ggml_mul(ctx0, cur, gate);
            cb(cur, "attn_gated", il);

            // now apply output projection
            cur = build_lora_mm(model.layers[il].wo, cur);
            cb(cur, "attn_o_proj", il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // FFN pre-normalization (pre)
        cur = build_norm(ffn_inp,
                model.layers[il].ffn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        const bool is_moe_layer = (uint32_t) il >= hparams.n_layer_dense_lead;
        if (mstream != nullptr) {
            build_stream_pred(ffn_inp, il, is_moe_layer);
        }

        // MoE or dense FFN
        if (is_moe_layer) {
            if (mstream != nullptr && mstream->layer(il) != nullptr) {
                cur = build_stream_moe(cur, il);
            } else {
                ggml_tensor * moe_out = build_moe_ffn(cur,
                        model.layers[il].ffn_gate_inp,
                        model.layers[il].ffn_up_exps,
                        model.layers[il].ffn_gate_exps,
                        model.layers[il].ffn_down_exps,
                        model.layers[il].ffn_exp_probs_b,
                        n_expert, n_expert_used,
                        LLM_FFN_SILU,
                        hparams.expert_weights_norm,
                        hparams.expert_weights_scale,
                        (llama_expert_gating_func_type) hparams.expert_gating_func,
                        il, nullptr, model.layers[il].ffn_gate_up_exps);
                cb(moe_out, "ffn_moe_out", il);

                // shared expert
                if (hparams.n_expert_shared > 0) {
                    ggml_tensor * ffn_shexp = build_ffn(cur,
                            model.layers[il].ffn_up_shexp,   NULL,
                            model.layers[il].ffn_gate_shexp, NULL,
                            model.layers[il].ffn_down_shexp, NULL,
                            NULL,
                            LLM_FFN_SILU, LLM_FFN_PAR, il);
                    cb(ffn_shexp, "ffn_shexp", il);

                    cur = ggml_add(ctx0, moe_out, ffn_shexp);
                    cb(cur, "ffn_out", il);
                } else {
                    cur = moe_out;
                }
            }
        } else {
            // dense layer
            cur = build_ffn(cur,
                    model.layers[il].ffn_up,   NULL,
                    model.layers[il].ffn_gate, NULL,
                    model.layers[il].ffn_down, NULL,
                    NULL,
                    LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(cur, "ffn_out", il);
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

    cur = build_norm(cur,
            model.output_norm, NULL,
            LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    res->t_embd = cur;

    // lm_head (with optional pruned head output.kept, as in flint/qwen35moe)
    const bool kept_only = mstream && mstream->vocab_head != nullptr && mstream->vocab_head == model.output;
    if (mstream && mstream->vocab_head != nullptr && (cur->ne[1] == 1 || params.vocab_compact || kept_only)) {
        ggml_tensor * lk = build_lora_mm(mstream->vocab_head, cur);
        if (params.vocab_compact) {
            cur = lk;
        } else {
            cur = build_pruned_head_full(lk);
        }
    } else {
        cur = build_lora_mm(model.output, cur);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

static int64_t minicpm5_pred_batch_max() {
    static const int64_t n = [] {
        const char * v = getenv("LLAMA_MOE_PRED_BATCH_MAX");
        const int x = v != nullptr ? atoi(v) : 0;
        return (int64_t) (x >= 1 && x <= 8 ? x : 1);
    }();
    return n;
}

void llama_model_minicpm5_moe::graph::build_stream_pred(ggml_tensor * ffn_inp, int il, bool is_moe_layer) {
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

    auto router_in = [&](int t) {
        return build_norm(ffn_inp, model.layers[t].ffn_norm, NULL, LLM_NORM_RMS, il);
    };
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
        static const bool dense_stop = !getenv("LLAMA_MOE_STREAM_DENSE_STOP") || atoi(getenv("LLAMA_MOE_STREAM_DENSE_STOP")) != 0;
        if (!dense_stop || n_tokens != 1 || !target_ok(il + 1)) {
            return;
        }
        ggml_tensor * pl = nullptr;
        ggml_tensor * fused = mstream->fused_pred ? mstream->pred_fused_for(il) : nullptr;
        if (fused != nullptr) {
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

    static const bool keep_static_pred = [] { const char * v = getenv("LLAMA_MOE_STREAM_STATIC_PRED"); return v && atoi(v) != 0; }();
    if (!keep_static_pred && mstream->layer(il + 1)->static_ids && !(il + 2 < n_layer && mstream->ahead2_on(il + 2)) &&
            il != mstream->l0_from) {
        const ggml_tensor * f = mstream->pred_fused_for(il);
        if (f == nullptr || f->ne[1] - mstream->pred_reuse_stacked_for(il) == (int64_t) hparams.n_expert) {
            return;
        }
    }

    ggml_tensor * x0 = nullptr;
    auto get_x0 = [&]() {
        if (x0 == nullptr) {
            x0 = ggml_rms_norm(ctx0, ffn_inp, hparams.f_norm_rms_eps);
        }
        return x0;
    };

    if (mstream->pred_reuse_stacked_for(il) == 0 && n_tokens <= minicpm5_pred_batch_max() && mstream->pred_reuse_for(il + 1)) {
        mstream_reuse_logits = build_lora_mm(mstream->pred_reuse_for(il + 1), get_x0());
        cb(mstream_reuse_logits, "ffn_moe_reuse_logits", il);
    }

    ggml_tensor * fused = mstream->fused_pred && n_tokens <= minicpm5_pred_batch_max() &&
                          (mstream->prob_policy || n_tokens == 1) ? mstream->pred_fused_for(il) : nullptr;
    if (fused != nullptr) {
        mstream_pred_logits = build_lora_mm(fused, get_x0());
        if (!mstream->prob_policy && mstream->pred_reuse_stacked_for(il) > 0) {
            mstream_pred_logits = ggml_view_1d(ctx0, mstream_pred_logits, mstream_pred_logits->ne[0] - mstream->pred_reuse_stacked_for(il), 0);
        }
        if (ggml_tensor * fbias = mstream->pred_fused_bias_for(il)) {
            const int64_t nr = mstream_pred_logits->ne[0] - fbias->ne[0];
            if (nr > 0) {
                const int64_t np = fbias->ne[0];
                ggml_tensor * pv = ggml_cont(ctx0, ggml_view_2d(ctx0, mstream_pred_logits, np, mstream_pred_logits->ne[1],
                        mstream_pred_logits->nb[1], 0));
                ggml_tensor * rv = ggml_cont(ctx0, ggml_view_2d(ctx0, mstream_pred_logits, nr, mstream_pred_logits->ne[1],
                        mstream_pred_logits->nb[1], np*ggml_element_size(mstream_pred_logits)));
                mstream_pred_logits = ggml_concat(ctx0, ggml_add(ctx0, ggml_sigmoid(ctx0, pv), fbias), rv, 0);
            } else {
                mstream_pred_logits = ggml_add(ctx0, ggml_sigmoid(ctx0, mstream_pred_logits), fbias);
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
    if (ggml_tensor * f1 = mstream->pred_n1_rows(ctx0, il, hparams.n_expert)) {
        logits = build_lora_mm(f1, get_x0());
    } else {
        ggml_tensor * w1 = mstream->pred_router_for(il + 1);
        logits = build_lora_mm(w1 ? w1 : model.layers[il + 1].ffn_gate_inp, router_in(il + 1));
    }
    cb(logits, "ffn_moe_pred_logits", il);
    logits = scores(il + 1, logits);

    if (!mstream->prob_policy && n_tokens == 1) {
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
        mstream_pred = logits;
    } else if (mstream->prob_policy && n_tokens == 1) {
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
    if (il == mstream->l0_from && mstream->pred_xtok != nullptr) {
        mstream_xtok_logits = build_lora_mm(mstream->pred_xtok, get_x0());
        cb(mstream_xtok_logits, "ffn_moe_pred_xtok_logits", il);
    }
}

ggml_tensor * llama_model_minicpm5_moe::graph::build_stream_moe(ggml_tensor * cur, int il) {
    const auto & layer = model.layers[il];

    ggml_tensor * ffn_shexp = nullptr;
    if (hparams.n_expert_shared > 0) {
        ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp, NULL,
                layer.ffn_gate_shexp, NULL,
                layer.ffn_down_shexp, NULL,
                NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);
    }

    ggml_tensor * r16 = n_tokens == 1 ? mstream->router_f16_for(il) : nullptr;
    ggml_tensor * gi  = r16 != nullptr && r16->ne[1] == n_expert ? r16 : layer.ffn_gate_inp;
    ggml_tensor * logits = build_lora_mm(gi, cur);
    cb(logits, "ffn_moe_logits", il);

    const char * overlap_env = std::getenv("LLAMA_MOE_STREAM_OVERLAP");
    mstream_overlap = (ffn_shexp != nullptr && (overlap_env == nullptr || atoi(overlap_env) != 0)) ? ffn_shexp : nullptr;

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
            il, logits, layer.ffn_gate_up_exps);
    cb(moe_out, "ffn_moe_out", il);
    mstream_overlap = nullptr;

    if (ffn_shexp != nullptr) {
        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
        return cur;
    }
    return moe_out;
}
