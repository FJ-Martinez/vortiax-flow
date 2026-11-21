#include "models.h"
#include "llama-impl.h"
#include "llama-moe-stream.h"

void llama_model_gemma4::load_arch_hparams(llama_model_loader & ml) {
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);

    uint32_t n_kv_shared_layers = 0;
    ml.get_key(LLM_KV_ATTENTION_SHARED_KV_LAYERS, n_kv_shared_layers, false);

    hparams.n_layer_kv_from_start = hparams.n_layer_all - (int32_t)n_kv_shared_layers;
    hparams.f_attention_scale     = 1.0f; // Gemma4 uses self.scaling = 1.0 (no pre-attn scaling)

    // shared layers read the KV of the last layer with own KV and the same SWA type
    GGML_ASSERT(hparams.n_layer_kv_from_start >= 2);
    for (uint32_t il = hparams.n_layer_kv_from_start; il < hparams.n_layer_all; il++) {
        hparams.kv_source_impl[il] = hparams.n_layer_kv_from_start - (hparams.is_swa(il) ? 2 : 1);
    }

    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA,          hparams.rope_freq_base_train_swa, false);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_SWA,    hparams.n_embd_head_k_swa);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,  hparams.n_embd_head_v_swa);
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);

    // when non_causal is set, the model will use bidirectional attention on SWA layers only, while dense layers will remain causal
    // ref: use_bidirectional_attention == "vision" in HF config
    // note: E2B/E4B are always causal, bypassing this logic
    hparams.non_causal_type = LLAMA_NON_CAUSAL_TYPE_SWA_ONLY;

    switch (hparams.n_layer()) {
        case 30: type = LLM_TYPE_26B_A4B; break;
        case 35: type = LLM_TYPE_E2B; break;
        case 42: type = LLM_TYPE_E4B; break;
        case 60: type = LLM_TYPE_31B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_gemma4::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const uint32_t n_embd_per_layer = hparams.n_embd_per_layer;
    const int64_t  n_ff_exp         = hparams.n_ff_exp();

    if (n_embd_head_k != n_embd_head_v) {
        throw std::runtime_error("Gemma 4 requires n_embd_head_k == n_embd_head_v");
    }
    if (hparams.n_embd_head_k_swa != hparams.n_embd_head_v_swa) {
        throw std::runtime_error("Gemma 4 requires n_embd_head_k_swa == n_embd_head_v_swa");
    }

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    // pruned head stored in the GGUF by the repacker (output.kept + vortiax.out_kept_ids, rows of token_embd: the
    //   head is tied), as in qwen35moe: with expert streaming only those rows go to the GPU and token_embd stays on the CPU
    //   for the input; without streaming the tied head is used as usual
    const auto * w_kept = ml->get_weight("output.kept");
    if (w_kept != nullptr && moe_stream() != nullptr && !llama_vocab_full_head()) {
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "kept"), {n_embd, w_kept->tensor->ne[1]}, 0);
    } else {
        if (w_kept != nullptr) {
            create_tensor(tn(LLM_TENSOR_OUTPUT, "kept"), {n_embd, w_kept->tensor->ne[1]}, TENSOR_SKIP);
        }
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    }
    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    if (n_embd_per_layer > 0) {
        per_layer_tok_embd   = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),    {n_embd_per_layer * n_layer, n_vocab}, TENSOR_READ_LAZY);
        per_layer_model_proj = create_tensor(tn(LLM_TENSOR_PER_LAYER_MODEL_PROJ, "weight", 0), {n_embd, n_embd_per_layer * n_layer}, 0);
        per_layer_proj_norm  = create_tensor(tn(LLM_TENSOR_PER_LAYER_PROJ_NORM,  "weight", 0), {n_embd_per_layer}, 0);
    }

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);

    int rope_freqs_flag = 0;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];
        const int64_t n_head      = hparams.n_head(i);
        const int64_t n_embd_head = hparams.n_embd_head_k(i);
        const int64_t n_embd_k    = hparams.n_embd_k_gqa(i);
        const int64_t n_embd_v    = hparams.n_embd_v_gqa(i);
        const int     kv_flags    = hparams.has_kv(i) ? 0 : TENSOR_NOT_REQUIRED;

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        // note: use_alternative_attention (v_proj is optional, if it's not present, use k_proj)
        layer.wqkv = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", i),
            {n_embd, n_embd_head * n_head + n_embd_k + n_embd_v}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
        if (!layer.wqkv) {
            layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", i), {n_embd, n_embd_head * n_head}, 0);
            layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K, "weight", i), {n_embd, n_embd_k}, kv_flags);
            layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", i), {n_embd, n_embd_v}, TENSOR_NOT_REQUIRED);
        }
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head * n_head, n_embd}, 0);

        layer.attn_q_norm    = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM,    "weight", i), {n_embd_head}, 0);
        layer.attn_k_norm    = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM,    "weight", i), {n_embd_head}, kv_flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, 0);

        layer.out_scale = create_tensor(tn(LLM_TENSOR_LAYER_OUT_SCALE, "weight", i), {1u}, TENSOR_NOT_REQUIRED);

        if (!hparams.is_swa(i)) {
            // full_attention layers use rope_freqs for proportional rope
            layer.rope_freqs = create_tensor(tn(LLM_TENSOR_ROPE_FREQS, "weight", i), {n_embd_head/2}, rope_freqs_flag);
            rope_freqs_flag = TENSOR_DUPLICATED;
        }

        // handle use_double_wide_mlp
        int64_t n_ff_cur = hparams.n_ff(i);

        // for expert layers, we use normal FFN as shared expert (same as python code)
        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff_cur}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff_cur}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff_cur, n_embd}, 0);
        layer.ffn_post_norm = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM, "weight", i), {n_embd}, 0);

        // MoE router
        layer.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {n_embd, n_expert}, TENSOR_NOT_REQUIRED);
        bool has_expert = layer.ffn_gate_inp != nullptr;

        // norm
        if (has_expert) {
            layer.ffn_gate_inp_s = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "scale", i), {n_embd}, 0);

            layer.ffn_pre_norm_2  = create_tensor(tn(LLM_TENSOR_FFN_PRE_NORM_2,  "weight", i), {n_embd}, 0);
            layer.ffn_post_norm_1 = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM_1, "weight", i), {n_embd}, 0);
            layer.ffn_post_norm_2 = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM_2, "weight", i), {n_embd}, 0);

            // MoE FFN
            layer.ffn_gate_up_exps  = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS,  "weight", i), {n_embd, n_ff_exp * 2, n_expert}, TENSOR_NOT_REQUIRED);

            if (layer.ffn_gate_up_exps == nullptr) {
                layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
                layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
            }

            layer.ffn_down_exps     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,     "weight", i), {n_ff_exp, n_embd, n_expert}, 0);

            // per-expert scale will be loaded as down_exps_s at the end of the current switch case
        }

        // per-layer embeddings
        if (n_embd_per_layer > 0) {
            layer.per_layer_inp_gate   = create_tensor(tn(LLM_TENSOR_PER_LAYER_INP_GATE,  "weight", i), {n_embd, n_embd_per_layer}, 0);
            layer.per_layer_proj       = create_tensor(tn(LLM_TENSOR_PER_LAYER_PROJ,      "weight", i), {n_embd_per_layer, n_embd}, 0);
            layer.per_layer_post_norm  = create_tensor(tn(LLM_TENSOR_PER_LAYER_POST_NORM, "weight", i), {n_embd}, 0);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_gemma4::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// get 2D slice view from a 3D tensor, the idx corresponds to the 3rd dim
static ggml_tensor * gemma4_view_2d_slice(ggml_context * ctx0, ggml_tensor * x, int idx) {
    GGML_ASSERT(idx < (int) x->ne[2]);
    return ggml_view_2d(ctx0, x, x->ne[0], x->ne[1], x->nb[1], idx * x->nb[2]);
}

class llm_graph_input_gemma4_prune : public llm_graph_input_i {
    int64_t n_slices;
    int64_t n_slice_tokens;
    int64_t n_slice_outputs;
public:
    ggml_tensor * full_mask      = nullptr;
    ggml_tensor * full_mask_swa  = nullptr;
    ggml_tensor * out_mask       = nullptr;
    ggml_tensor * out_mask_swa   = nullptr;
    ggml_tensor * inp_prune_ids  = nullptr;
    ggml_tensor * inp_prune_keep = nullptr;
    llm_graph_input_gemma4_prune(int64_t n_slices, int64_t n_slice_tokens, int64_t n_slice_outputs)
            : n_slices(n_slices), n_slice_tokens(n_slice_tokens), n_slice_outputs(n_slice_outputs) {}

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    static int64_t max_outputs_per_slice(
        const llama_ubatch & ubatch, int64_t n_slices, int64_t n_slice_tokens
    );
};

llama_model_gemma4::graph::graph(const llm_graph_params & params) :
        llm_graph_context(params),
        n_embd_per_layer(model.hparams.n_embd_per_layer) {
    ggml_tensor * cur;
    ggml_tensor * inpL;

    // do the PLE first to guarantee it is done in the host buffer
    // ref: https://github.com/ggml-org/llama.cpp/pull/30160
    ggml_tensor * inp_per_layer = nullptr;
    if (model.per_layer_tok_embd) {
        inp_per_layer = build_inp_per_layer();
        ggml_build_forward_expand(gf, inp_per_layer);
    }

    // important: do not normalize weights for raw embeddings input (i.e. encoded image emdeddings)
    inpL = build_inp_embd(model.tok_embd, sqrtf(n_embd));
    cb(inpL, "inp_scaled", -1);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    // TODO: is causal == true correct? might need some changes
    auto * inp_attn = build_attn_inp_kv_iswa();

    auto inp_attn_prune = *inp_attn;

    if (model.per_layer_tok_embd) {
        // fold per_layer_input_scale (1/sqrt(2)) from project_per_layer_inputs() into tok_embd_scale
        const float tok_embd_scale = sqrtf((float) n_embd_per_layer) / sqrtf(2.0f);

        inp_per_layer = ggml_scale     (ctx0, inp_per_layer, tok_embd_scale);
        inp_per_layer = ggml_reshape_3d(ctx0, inp_per_layer, n_embd_per_layer, n_layer, inp_per_layer->ne[1]);

        // inp_per_layer shape: [n_embd_per_layer, n_tokens, n_layer]
        inp_per_layer = project_per_layer_inputs(inpL, inp_per_layer);
    }

    const bool needs_unmasked_nextn =
        cparams.embeddings_nextn && !cparams.embeddings_nextn_masked;

    // KV-shared layers do not write to the KV cache, so prune non-output token rows before the first KV-shared layer
    bool prune_shared = !needs_unmasked_nextn &&
                        hparams.n_layer_kv_from_start > 0 && hparams.n_layer_kv_from_start < n_layer &&
                        !cparams.embeddings;
    for (int il = (int) hparams.n_layer_kv_from_start; prune_shared && il <= n_layer; ++il) {
        prune_shared = !cparams.embeddings_layer_inp[il];
    }

    int64_t n_rows = n_tokens;

    ggml_tensor * inp_prune_ids = nullptr;
    ggml_tensor * inp_prune_keep = nullptr;
    ggml_tensor * inp_out_ids = prune_shared ? nullptr : build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        if (prune_shared && il == (int) hparams.n_layer_kv_from_start) {
            ggml_tensor * full     = inp_attn->self_attn_mask.raw;
            ggml_tensor * full_swa = inp_attn->self_attn_mask_swa.raw;

            const int64_t n_slices = full->ne[3], n_slice_tokens = full->ne[1];
            const int64_t n_slice_outputs = llm_graph_input_gemma4_prune::max_outputs_per_slice(ubatch, n_slices, n_slice_tokens);

            n_rows = n_slices * n_slice_outputs;

            auto prune_input = std::make_unique<llm_graph_input_gemma4_prune>(n_slices, n_slice_tokens, n_slice_outputs);
            prune_input->full_mask = full;
            prune_input->full_mask_swa = full_swa;
            prune_input->out_mask = ggml_new_tensor_4d(ctx0, full->type, full->ne[0], n_slice_outputs, 1, n_slices);
            prune_input->out_mask_swa = ggml_new_tensor_4d(ctx0, full_swa->type, full_swa->ne[0], n_slice_outputs, 1, n_slices);
            prune_input->inp_prune_ids  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_rows);
            prune_input->inp_prune_keep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_outputs);

            ggml_set_input(prune_input->out_mask);
            ggml_set_input(prune_input->out_mask_swa);
            ggml_set_input(prune_input->inp_prune_ids);
            ggml_set_input(prune_input->inp_prune_keep);

            inp_prune_ids  = prune_input->inp_prune_ids;
            inp_prune_keep = prune_input->inp_prune_keep;

            inpL = ggml_get_rows(ctx0, inpL, inp_prune_ids);
            inp_pos = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, inp_pos, 1, n_tokens), inp_prune_ids), n_rows);

            inp_attn_prune.self_attn_mask.raw = prune_input->out_mask;
            inp_attn_prune.self_attn_mask_swa.raw = prune_input->out_mask_swa;
            inp_attn = &inp_attn_prune;

            res->add_input(std::move(prune_input));
        }

        const int64_t n_embd_head = hparams.n_embd_head_k(il);
        GGML_ASSERT(n_embd_head == hparams.n_embd_head_v(il));

        const int64_t n_head    = hparams.n_head(il);
        const int64_t n_head_kv = hparams.n_head_kv(il);

        res->t_layer_inp[il] = inpL;

        // norm
        cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // Q projection (shared for both non-KV and KV layers)
        // this is to mirror Gemma4Attention in pytorch code
        ggml_tensor * qkv_fused = nullptr;
        ggml_tensor * Qcur;
        if (model.layers[il].wqkv) {
            qkv_fused = build_lora_mm(model.layers[il].wqkv, cur, model.layers[il].wqkv_s);
            cb(qkv_fused, "wqkv", il);
            // the heads straight from the fused result as a 3-D view (rows contiguous): the RMS norm that follows
            //   reads strided rows, so the copy (cont) is not needed; same values and order of sums
            Qcur = ggml_view_3d(ctx0, qkv_fused, n_embd_head, n_head, n_rows,
                    n_embd_head * ggml_element_size(qkv_fused), qkv_fused->nb[1], 0);
        } else {
            Qcur = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s);
        }
        {
            cb(Qcur, "Qcur", il);

            if (!qkv_fused) {
                Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head, n_rows);
            }

            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);

            Qcur = build_rope(Qcur, inp_pos, il);
            cb(Qcur, "Qcur_pos", il);
        }

        // self-attention
        if (hparams.has_kv(il)) {
            ggml_tensor * Kcur;
            ggml_tensor * Vcur;
            if (qkv_fused) {
                const int64_t q_dim = n_embd_head * n_head;
                const int64_t k_dim = n_embd_head * n_head_kv;
                const int64_t v_dim = n_embd_head * n_head_kv;
                const size_t  esize = ggml_element_size(qkv_fused);
                GGML_UNUSED(v_dim);
                Kcur = ggml_view_3d(ctx0, qkv_fused, n_embd_head, n_head_kv, n_tokens, n_embd_head * esize, qkv_fused->nb[1], q_dim * esize);
                Vcur = ggml_view_3d(ctx0, qkv_fused, n_embd_head, n_head_kv, n_tokens, n_embd_head * esize, qkv_fused->nb[1], (q_dim + k_dim) * esize);
            } else {
                Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);
                Vcur = model.layers[il].wv
                       ? build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s)
                       : Kcur; // if v_proj is not present, use Kcur as Vcur
            }
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            if (!qkv_fused) {
                Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
                Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
            }

            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
            Vcur = ggml_rms_norm(ctx0, Vcur, hparams.f_norm_rms_eps);

            cb(Kcur, "Kcur_normed", il);
            cb(Vcur, "Vcur_normed", il);

            Kcur = build_rope(Kcur, inp_pos, il);

            cb(Kcur, "Kcur_pos", il);

            cur = build_attn(inp_attn, model.layers[il].wo,
                    nullptr, model.layers[il].wo_s, Qcur, Kcur, Vcur, nullptr, nullptr, nullptr,
                    hparams.f_attention_scale, il);
        } else {
            // reuse KV cache of earlier layers
            cur = build_attn(inp_attn,
                    model.layers[il].wo, nullptr, model.layers[il].wo_s,
                    Qcur, nullptr, nullptr, nullptr, nullptr, nullptr, hparams.f_attention_scale, il);
        }

        // keep all rows when extracting unmasked nextn embeddings (MTP target needs the hidden state for every token)
        if (!prune_shared && il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            cur  = ggml_get_rows(ctx0,  cur, inp_out_ids);
            inpL = ggml_get_rows(ctx0, inpL, inp_out_ids);
        }
        cur = build_norm(cur,
                model.layers[il].attn_post_norm, nullptr,
                LLM_NORM_RMS, il);
        cb(cur, "attn_post_norm", il);

        ggml_tensor * attn_out = ggml_add(ctx0, cur, inpL);
        cb(attn_out, "attn_out", il);

        // MoE streaming prefetch: this layer's residual through the NEXT layer's router input (rms norm without weight,
        //   1/sqrt(n_embd) and its per-channel scale) and its prediction router (a copy of the router, or the learned one from
        //   LLAMA_MOE_PRED_ROUTER_FILE, fitted on this same input) to guess its experts one layer ahead
        mstream_pred = nullptr;
        mstream_pred_p = nullptr;
        mstream_pred2 = nullptr;
        mstream_pred2_p = nullptr;
        mstream_pred_logits = nullptr;
        mstream_xtok_logits = nullptr;
        mstream_reuse_logits = nullptr;
        // reuse prediction of layer il+1 for its eviction (LLAMA_MOE_PRED_REUSE_FILE): the experts that layer
        //   will use in the NEXT token, from this layer's residual (rms norm without weight); the host op keeps its log-softmax
        if (mstream && n_tokens == 1 && il + 1 < n_layer && mstream->layer(il + 1) && mstream->pred_reuse_for(il + 1)) {
            mstream_reuse_logits = build_lora_mm(mstream->pred_reuse_for(il + 1), ggml_rms_norm(ctx0, attn_out, hparams.f_norm_rms_eps));
            cb(mstream_reuse_logits, "ffn_moe_reuse_logits", il);
        }
        // fused prediction (LLAMA_MOE_STREAM_FUSED_PRED, as in qwen35moe): the n-1, n-2 and n-3 rows stacked in one matrix
        //   with each target's channel scale and 1/sqrt(n_embd) folded in, so one norm without weight and one matmul; softmax
        //   and top-k of every row in the host op. The next-token rows at l0_from read the same norm
        ggml_tensor * fused = mstream && mstream->n_prefetch > 0 && mstream->prob_policy && n_tokens == 1 &&
                              il + 1 < n_layer && mstream->layer(il + 1) ? mstream->pred_fused_for(il) : nullptr;
        if (fused != nullptr) {
            ggml_tensor * x0 = ggml_rms_norm(ctx0, attn_out, hparams.f_norm_rms_eps);
            mstream_pred_logits = build_lora_mm(fused, x0);
            cb(mstream_pred_logits, "ffn_moe_pred_fused", il);
            if (il == mstream->l0_from && mstream->pred_xtok != nullptr) {
                mstream_xtok_logits = build_lora_mm(mstream->pred_xtok, x0);
                cb(mstream_xtok_logits, "ffn_moe_pred_xtok_logits", il);
            }
        } else if (mstream && mstream->n_prefetch > 0 && il + 1 < n_layer && mstream->layer(il + 1) &&
                model.layers[il + 1].ffn_gate_inp && model.layers[il + 1].ffn_gate_inp_s) {
            ggml_tensor * x = ggml_rms_norm(ctx0, attn_out, hparams.f_norm_rms_eps);
            x = ggml_scale(ctx0, x, 1.0f / sqrtf((float) n_embd));
            x = ggml_mul(ctx0, x, model.layers[il + 1].ffn_gate_inp_s);
            ggml_tensor * pred_w = mstream->pred_router_for(il + 1);
            ggml_tensor * logits = build_lora_mm(pred_w ? pred_w : model.layers[il + 1].ffn_gate_inp, x); // [n_expert, n_tokens]
            cb(logits, "ffn_moe_pred_logits", il);
            if (mstream->prob_policy && n_tokens == 1 && mstream->cpu_topk) {
                mstream_pred = logits;   // softmax and top-k in the host op
            } else if (mstream->prob_policy && n_tokens == 1) {
                // probabilistic prefetch: top candidates and their router probabilities (the router is a softmax, as in qwen35moe)
                const int64_t n_cand = std::min<int64_t>(llama_moe_stream::prob_candidates, logits->ne[0]);
                mstream_pred = ggml_argsort_top_k(ctx0, logits, n_cand);
                ggml_tensor * probs = ggml_soft_max(ctx0, logits);
                mstream_pred_p = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, probs, 1, probs->ne[0], probs->ne[1]), mstream_pred);
                mstream_pred_p = ggml_reshape_2d(ctx0, mstream_pred_p, n_cand, n_tokens);
            } else {
                mstream_pred = ggml_argsort_top_k(ctx0, logits, mstream->n_prefetch);
            }
            cb(mstream_pred, "ffn_moe_pred_next", il);

            const bool prob_decode = mstream->prob_policy && n_tokens == 1 && (mstream_pred_p != nullptr || mstream->cpu_topk) &&
                                     true;
            // the target layer's router input from this same state: rms norm, 1/sqrt(n_embd) and that layer's channel scale
            auto router_input = [&](int t) {
                ggml_tensor * xt = ggml_rms_norm(ctx0, attn_out, hparams.f_norm_rms_eps);
                xt = ggml_scale(ctx0, xt, 1.0f / sqrtf((float) n_embd));
                return ggml_mul(ctx0, xt, model.layers[t].ffn_gate_inp_s);
            };
            // layer il+2 (two-ahead router, LLAMA_MOE_PRED_ROUTER2_FILE) and, stacked as a second row, il+3 (three-ahead,
            //   LLAMA_MOE_PRED_ROUTER3_FILE), as in qwen35moe; targets 0-2 come from layer l0_from of the previous token instead
            // (only targets named in LLAMA_MOE_STREAM_AHEAD2_LAYERS: an unlisted layer would inherit the global threshold and
            //   every layer would get the two-ahead row, e.g. when only the next-token targets 0-2 are listed)
            if (prob_decode && il + 2 >= 3 && il + 2 < n_layer && mstream->ahead2_on(il + 2) && mstream->ahead2_listed[il + 2] &&
                    mstream->layer(il + 2) &&
                    model.layers[il + 2].ffn_gate_inp && model.layers[il + 2].ffn_gate_inp_s) {
                ggml_tensor * w2 = mstream->pred_router2_for(il + 2);
                ggml_tensor * logits2 = build_lora_mm(w2 ? w2 : model.layers[il + 2].ffn_gate_inp, router_input(il + 2));
                cb(logits2, "ffn_moe_pred2_logits", il);
                if (il + 3 < n_layer && mstream->ahead3_graph(il + 3) && mstream->pred_router3_for(il + 3) != nullptr &&
                        mstream->layer(il + 3) && model.layers[il + 3].ffn_gate_inp_s) {
                    ggml_tensor * logits3 = build_lora_mm(mstream->pred_router3_for(il + 3), router_input(il + 3));
                    cb(logits3, "ffn_moe_pred3_logits", il);
                    logits2 = ggml_concat(ctx0, logits2, logits3, 1);
                }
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
            // early layers of the next token from layer l0_from: the sampled-token refinement rows (pred_xtok, top-k in the
            //   host op) and the layer-0 router (LLAMA_MOE_PRED_ROUTER0_FILE), both on rms_norm without weight, as in qwen35moe
            if (prob_decode && il == mstream->l0_from && mstream->pred_xtok != nullptr) {
                ggml_tensor * x0 = ggml_rms_norm(ctx0, attn_out, hparams.f_norm_rms_eps);
                mstream_xtok_logits = build_lora_mm(mstream->pred_xtok, x0);
                cb(mstream_xtok_logits, "ffn_moe_pred_xtok_logits", il);
            }
            if (prob_decode && mstream_pred2 == nullptr && il == mstream->l0_from && mstream->pred_router0 != nullptr &&
                    mstream->ahead2_on(0) && mstream->layer(0)) {
                ggml_tensor * x0 = ggml_rms_norm(ctx0, attn_out, hparams.f_norm_rms_eps);
                ggml_tensor * logits0 = build_lora_mm(mstream->pred_router0, x0);
                cb(logits0, "ffn_moe_pred0_logits", il);
                const int64_t k0 = std::min<int64_t>(llama_moe_stream::prob_candidates, logits0->ne[0]);
                if (mstream->cpu_topk) {
                    mstream_pred2 = logits0;
                } else {
                    mstream_pred2 = ggml_argsort_top_k(ctx0, logits0, k0);
                    ggml_tensor * probs0 = ggml_soft_max(ctx0, logits0);
                    mstream_pred2_p = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, probs0, 1, probs0->ne[0], probs0->ne[1]), mstream_pred2);
                    mstream_pred2_p = ggml_reshape_2d(ctx0, mstream_pred2_p, k0, n_tokens);
                }
                cb(mstream_pred2, "ffn_moe_pred0_next", il);
            }
        }

        // feed-forward network
        const bool is_moe_layer = model.layers[il].ffn_gate_inp != nullptr;
        if (is_moe_layer) {
            // MLP (shared exp)
            ggml_tensor * cur_mlp = build_norm(attn_out,
                    model.layers[il].ffn_norm, nullptr,
                    LLM_NORM_RMS, il);
            cb(cur_mlp, "ffn_norm_1", il);

            cur_mlp = build_ffn(cur_mlp,
                    model.layers[il].ffn_up,   nullptr, model.layers[il].ffn_up_s,
                    model.layers[il].ffn_gate, nullptr, model.layers[il].ffn_gate_s,
                    model.layers[il].ffn_down, nullptr, model.layers[il].ffn_down_s,
                    nullptr,
                    LLM_FFN_GELU, LLM_FFN_PAR, il);
            cur_mlp = build_norm(cur_mlp,
                    model.layers[il].ffn_post_norm_1, nullptr,
                    LLM_NORM_RMS, il);
            cb(cur_mlp, "ffn_mlp", il);

            // Expert FFN
            ggml_tensor * cur_moe = build_norm(attn_out,
                    model.layers[il].ffn_pre_norm_2, nullptr,
                    LLM_NORM_RMS, il);
            cb(cur_moe, "ffn_norm_2", il);

            // custom MoE logits calculation (router operates on attn_out, not cur)
            ggml_tensor * tmp = ggml_rms_norm(ctx0, attn_out, hparams.f_norm_rms_eps);
            tmp = ggml_scale(ctx0, tmp, 1.0f / sqrtf((float) n_embd));
            tmp = ggml_mul(ctx0, tmp, model.layers[il].ffn_gate_inp_s);
            // in decode, the bf16 copy of the router (LLAMA_MOE_ROUTER_F16=bf16): these weights are exact in bf16 and the
            //   bf16 mat-vec kernel sums as the f32 one, so the logits are the same reading half the bytes (prefill keeps f32)
            ggml_tensor * r16 = mstream && n_tokens == 1 ? mstream->router_f16_for(il) : nullptr;
            ggml_tensor * gate_inp = r16 != nullptr && r16->ne[1] == n_expert ? r16 : model.layers[il].ffn_gate_inp;
            ggml_tensor * logits = build_lora_mm(gate_inp, tmp); // [n_expert, n_rows]
            cb(logits, "ffn_moe_logits", il);

            // the dense MLP does not depend on the router; with expert streaming it goes right after the host op,
            //   so the GPU computes it while the CPU places the selected experts (same ops, same order of sums)
            const char * overlap_env = std::getenv("LLAMA_MOE_STREAM_OVERLAP");
            mstream_overlap = mstream && (overlap_env == nullptr || atoi(overlap_env) != 0) ? cur_mlp : nullptr;

            cur_moe = build_moe_ffn(cur_moe,
                    nullptr, // gate_inp
                    model.layers[il].ffn_up_exps,
                    model.layers[il].ffn_gate_exps,
                    model.layers[il].ffn_down_exps,
                    nullptr, // exp_probs_b (not used for gemma4)
                    n_expert, n_expert_used,
                    LLM_FFN_GELU, true,
                    1.0f,
                    LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX,
                    il, logits,
                    model.layers[il].ffn_gate_up_exps);
            mstream_overlap = nullptr;
            mstream_pred = nullptr;
            mstream_pred_p = nullptr;
            mstream_pred2 = nullptr;
            mstream_pred2_p = nullptr;
            mstream_pred_logits = nullptr;
            mstream_xtok_logits = nullptr;
            mstream_reuse_logits = nullptr;
            cur_moe = build_norm(cur_moe,
                    model.layers[il].ffn_post_norm_2, nullptr,
                    LLM_NORM_RMS, il);
            cb(cur_moe, "ffn_moe", il);

            cur = ggml_add(ctx0, cur_mlp, cur_moe);
            cb(cur, "ffn_moe_combined", il);
        } else {
            cur = build_norm(attn_out,
                    model.layers[il].ffn_norm, nullptr,
                    LLM_NORM_RMS, il);
            cb(cur, "ffn_norm", il);

            cur = build_ffn(cur,
                    model.layers[il].ffn_up,   nullptr, model.layers[il].ffn_up_s,
                    model.layers[il].ffn_gate, nullptr, model.layers[il].ffn_gate_s,
                    model.layers[il].ffn_down, nullptr, model.layers[il].ffn_down_s,
                    nullptr,
                    LLM_FFN_GELU, LLM_FFN_PAR, il);
            cb(cur, "ffn_out", il);
        }
        cur = build_norm(cur,
                model.layers[il].ffn_post_norm, nullptr,
                LLM_NORM_RMS, -1);
        cb(cur, "ffn_post_norm", il);

        // residual connection
        cur = ggml_add(ctx0, cur, attn_out);

        // per-layer embedding
        if (inp_per_layer) {
            ggml_tensor * pe_in = cur;
            cb(cur, "pe_in", il);

            cur = build_lora_mm(model.layers[il].per_layer_inp_gate, cur); // [n_embd_per_layer, n_rows]
            cur = ggml_gelu(ctx0, cur);

            ggml_tensor * inp_this_layer = gemma4_view_2d_slice(ctx0, inp_per_layer, il); // [n_embd_per_layer, n_tokens]

            if (prune_shared && !hparams.has_kv(il)) {
                inp_this_layer = ggml_get_rows(ctx0, inp_this_layer, inp_prune_ids);
            } else if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
                inp_this_layer = ggml_get_rows(ctx0, inp_this_layer, inp_out_ids);
            }

            cur = ggml_mul(ctx0, cur, inp_this_layer);
            cur = build_lora_mm(model.layers[il].per_layer_proj, cur); // [n_embd, n_rows]
            cur = build_norm(cur, model.layers[il].per_layer_post_norm, nullptr, LLM_NORM_RMS, il);
            cb(cur, "per_layer_embd_out", il);

            // residual connection
            cur = ggml_add(ctx0, pe_in, cur);
        }

        // layer_scalar
        if (model.layers[il].out_scale) {
            cur = ggml_mul(ctx0, cur, model.layers[il].out_scale);
            cb(cur, "out_scaled", il);
        }

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }
    cur = inpL;
    if (prune_shared) {
        cur = ggml_get_rows(ctx0, cur, inp_prune_keep);
    }

    cur = build_norm(cur,
            model.output_norm, nullptr,
            LLM_NORM_RMS, -1);

    // Expose the post-output-norm hidden state (the LM-head input feature) so that
    // MTP draft contexts can read it via llama_get_embeddings_nextn_ith() as the
    // recurrent h input. This matches the reference (transformers/vLLM/SGLang),
    // which feeds the drafter the target's post-final-norm hidden state.
    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (crop_after_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    // with the pruned head from the GGUF (output.kept) the logits of the kept tokens (softcapped, element-wise as
    //   before) are scattered over a -inf vector of the full vocabulary; for any number of outputs
    const bool kept_only = mstream && mstream->vocab_head != nullptr && mstream->vocab_head == model.output;
    cur = build_lora_mm(model.output, cur, model.output_s);

    if (hparams.f_final_logit_softcapping) {
        cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
        cur = ggml_tanh(ctx0, cur);
        cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
    }
    if (kept_only) {
        cur = build_pruned_head_full(cur);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

class llm_graph_input_gemma4_ple : public llm_graph_input_i {
public:
    llm_graph_input_gemma4_ple(const llama_model & model) : model(model) {}

    void set_input(const llama_ubatch * ubatch) override {
        ggml_tensor * ple = model.per_layer_tok_embd;

        const bool prefetch = model.can_prefetch.count(ple);

        if (ubatch->token) {
            if (prefetch) {
                llama_prefetch_rows(ple, ubatch->token, ubatch->n_tokens);
            }
            ggml_backend_tensor_set(tokens, ubatch->token, 0, ubatch->n_tokens * ggml_element_size(tokens));
        } else {
            const int32_t padding = 0;
            if (prefetch) {
                // [TAG_GEMMA4_IMG_PADDING]
                llama_prefetch_rows(ple, &padding, 1);
            }
            ggml_backend_tensor_set(token0, &padding, 0, ggml_element_size(token0));
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        return params.ubatch.token ? tokens && tokens->ne[0] == params.ubatch.n_tokens : tokens == nullptr;
    }

    ggml_tensor * tokens = nullptr;
    ggml_tensor * token0 = nullptr;

    const llama_model & model;
};

// equivalent to get_per_layer_inputs() in python code
// output shape: [n_embd_per_layer, n_layer, n_tokens]
ggml_tensor * llama_model_gemma4::graph::build_inp_per_layer() {
    auto inp = std::make_unique<llm_graph_input_gemma4_ple>(model);

    ggml_tensor * inp_per_layer;
    // mixed ubatch: embd rows have token id 0, same padding row as below
    // TODO: use ggml_build_forward_select
    if (ubatch.token) {
        inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
        ggml_set_input(inp->tokens);
        res->t_inp_tokens = inp->tokens;

        inp_per_layer = ggml_get_rows(ctx0, model.per_layer_tok_embd, inp->tokens);
        cb(inp_per_layer, "inp_per_layer_selected", -1);
    } else {
        // Multimodal embedding path: use padding token (ID=0) embedding
        // TODO: verify if this is the correct behavior in transformers implementation

        // [TAG_GEMMA4_IMG_PADDING]
        inp->token0 = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
        ggml_set_input(inp->token0);
        res->t_inp_tokens = inp->token0;

        inp_per_layer = ggml_get_rows(ctx0, model.per_layer_tok_embd, inp->token0);
        cb(inp_per_layer, "inp_per_layer_multimodal", -1);
    }
    res->add_input(std::move(inp));
    return inp_per_layer;
}

// equivalent to project_per_layer_inputs() in python code
// this calculates the per-layer inputs, so the final tensor shape will have n_layer as the last dim
// inp_batch     shape: [n_embd, n_tokens]
// inp_per_layer shape: [n_embd_per_layer, n_layer, n_tokens] (from build_inp_per_layer)
// output shape: [n_embd_per_layer, n_tokens, n_layer]
ggml_tensor * llama_model_gemma4::graph::project_per_layer_inputs(ggml_tensor * inp_batch, ggml_tensor * inp_per_layer) {
    const float per_layer_projection_scale = 1.0f / sqrtf((float) n_embd);
    const float per_layer_input_scale      = 1.0f / sqrtf(2.0f);

    // note: this matrix multiplication will be performed in the input layer (i.e. on the CPU)
    // fold per_layer_input_scale into proj_norm_w and per_layer_projection_scale into proj_eps
    ggml_tensor * proj_norm_w = ggml_scale(ctx0, model.per_layer_proj_norm, per_layer_input_scale);
    ggml_build_forward_expand(gf, proj_norm_w);

    ggml_tensor * per_layer_proj;
    per_layer_proj = ggml_mul_mat   (ctx0, model.per_layer_model_proj, inp_batch);
    per_layer_proj = ggml_reshape_3d(ctx0, per_layer_proj, n_embd_per_layer, n_layer, n_tokens);

    const float proj_eps = hparams.f_norm_rms_eps / (per_layer_projection_scale * per_layer_projection_scale);
    per_layer_proj = ggml_rms_norm(ctx0, per_layer_proj, proj_eps);
    per_layer_proj = ggml_mul(ctx0, per_layer_proj, proj_norm_w);
    cb(per_layer_proj, "per_layer_proj", -1);

    inp_per_layer = ggml_add(ctx0, per_layer_proj, inp_per_layer);
    cb(inp_per_layer, "inp_per_layer", -1);

    // permute to shape: [n_embd_per_layer, n_tokens, n_layer]
    return ggml_permute(ctx0, inp_per_layer, 0, 2, 1, 3);
}

void llm_graph_input_gemma4_prune::set_input(const llama_ubatch * ubatch) {
    std::vector<std::vector<int32_t>> selected(n_slices);

    for (int32_t s = 0; s < n_slices; ++s) {
        for (int32_t t = 0; t < n_slice_tokens; ++t) {
            const int32_t i = s * n_slice_tokens + t;
            if (ubatch->output[i]) {
                selected[s].push_back(i);
            }
        }
    }

    std::vector<int32_t> take, keep;
    for (int32_t s = 0; s < n_slices; ++s) {
        const auto & ids = selected[s];

        for (int32_t j = 0; j < int32_t(ids.size()); ++j) {
            keep.push_back(s * n_slice_outputs + j);
        }

        take.insert(take.end(), ids.begin(), ids.end());
        const int32_t dummy = ids.empty() ? s * n_slice_tokens : ids.back();
        take.insert(take.end(), n_slice_outputs - ids.size(), dummy);
    }

    GGML_ASSERT(take.size() == size_t(inp_prune_ids->ne[0]));
    if (!take.empty()) {
        ggml_backend_tensor_set(inp_prune_ids, take.data(), 0,
                                take.size() * sizeof(int32_t));
    }

    auto copy_mask = [&](const ggml_tensor * full, ggml_tensor * out) {
        if (take.empty() || !out->buffer) {
            return;
        }

        GGML_ASSERT(full->buffer && ggml_backend_buffer_is_host(full->buffer));
        const size_t row_bytes = full->ne[0] * ggml_element_size(full);
        const auto * src = static_cast<const uint8_t *>(full->data);
        std::vector<uint8_t> packed(take.size() * row_bytes);

        for (size_t j = 0; j < take.size(); ++j) {
            memcpy(packed.data() + j * row_bytes,
                        src + take[j] * row_bytes,
                        row_bytes);
        }

        ggml_backend_tensor_set(out, packed.data(), 0, packed.size());
    };

    copy_mask(full_mask, out_mask);
    copy_mask(full_mask_swa, out_mask_swa);

    if (!keep.empty()) {
        ggml_backend_tensor_set(
            inp_prune_keep, keep.data(), 0,
            keep.size() * sizeof(int32_t));
    }
}

bool llm_graph_input_gemma4_prune::can_reuse(const llm_graph_params & params) {
    const auto & ubatch = params.ubatch;

    if (ubatch.n_tokens != n_slices * n_slice_tokens || !ubatch.output) {
        return false;
    }

    return max_outputs_per_slice(ubatch, n_slices, n_slice_tokens) == n_slice_outputs;
}

int64_t llm_graph_input_gemma4_prune::max_outputs_per_slice(const llama_ubatch & ubatch, int64_t n_slices, int64_t n_slice_tokens) {
    int64_t res = 0;

    for (int32_t s = 0; s < n_slices; ++s) {
        int64_t m = 0;
        for (int32_t t = 0; t < n_slice_tokens; ++t) {
            const int32_t i = s * n_slice_tokens + t;
            if (ubatch.output[i]) {
                m++;
            }
        }
        res = std::max(res, m);
    }
    return res;
}
