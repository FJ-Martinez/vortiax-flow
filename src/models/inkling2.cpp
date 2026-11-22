#include "llama-moe-stream.h"
#include "models.h"
#include "../llama-memory-hybrid-iswa.h"

void llama_model_inkling2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_QK_CLIP,           hparams.f_qk_clip);
    ml.get_key(LLM_KV_ATTN_RES_BLOCK_SIZE,         hparams.attn_res_block_size);
    ml.get_key(LLM_KV_SHORTCONV_L_CACHE,           hparams.n_shortconv_l_cache);

    // relative-position bias, and the log-scaled positions of the full-attention layers
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_LENGTH, hparams.n_relative);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_EXTENT, hparams.n_relative_extent);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_CLIP,   hparams.f_relative_clip);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_FLOOR, hparams.n_log_scale_floor);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_ALPHA, hparams.f_log_scale_alpha);

    // the embedding and output tensors are padded past the vocabulary
    ml.get_key(LLM_KV_VOCAB_SIZE,          hparams.n_vocab_padded);
    ml.get_key(LLM_KV_VOCAB_SIZE_UNPADDED, hparams.n_vocab_unpadded);

    // MoE
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    ml.get_key(LLM_KV_ACTIVATION_SITU_BETA,        hparams.situ_beta);
    ml.get_key(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, hparams.situ_linear_beta);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);

    hparams.f_final_logit_softcapping = 0.0f;
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING, hparams.f_final_logit_softcapping, false);

    // sliding window
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,         hparams.n_swa);
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);

    uint32_t n_pattern = 0;
    ml.get_arr_n(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern);

    if (n_pattern != hparams.n_layer() || !hparams.n_relative || !hparams.n_relative_extent || !hparams.n_swa ||
        !hparams.attn_res_block_size || !hparams.n_log_scale_floor || hparams.n_shortconv_l_cache < 2 ||
        hparams.n_shortconv_l_cache > 64 || hparams.n_relative_extent > INT32_MAX || hparams.n_swa > INT32_MAX ||
        !hparams.n_vocab_unpadded || hparams.n_vocab_unpadded > hparams.n_vocab_padded) {
        throw std::runtime_error("inkling2: invalid dimensions, vocabulary, or layer pattern");
    }

    for (float value : {hparams.f_norm_rms_eps, hparams.f_qk_clip, hparams.f_relative_clip, hparams.situ_beta, hparams.situ_linear_beta}) {
        if (!std::isfinite(value) || value <= 0.0f) {
            throw std::runtime_error("inkling2: normalization, clipping and scaling parameters must be finite and positive");
        }
    }

    if (!std::isfinite(hparams.f_log_scale_alpha) || hparams.f_log_scale_alpha < 0.0f) {
        throw std::runtime_error("inkling2: invalid logarithmic scale");
    }

    hparams.swa_type                = LLAMA_SWA_TYPE_STANDARD;
    hparams.expert_router_f32       = true;
    hparams.expert_weights_norm_eps = 1e-20f;

    // no RoPE, the relative-position bias carries the positions
    hparams.rope_pattern.fill(false);

    // the convolution state keeps K, V, the attention output and the FFN output of the widest layer
    uint64_t n_channels_max = 0;

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.n_head_kv(il) || hparams.n_head(il) % hparams.n_head_kv(il) ||
            hparams.n_embd_head_k(il) != hparams.n_embd_head_v(il) || !hparams.n_expert_used(il) ||
            hparams.n_expert_used(il) > hparams.n_expert || !hparams.n_ff_exp(il)) {
            throw std::runtime_error("inkling2: invalid attention or expert dimensions");
        }

        n_channels_max = std::max<uint64_t>(n_channels_max, 2ull * hparams.n_embd_k_gqa(il) + 2ull * hparams.n_embd);
    }

    if (n_channels_max * (hparams.n_shortconv_l_cache - 1) > UINT32_MAX) {
        throw std::runtime_error("inkling2: convolution state is too large");
    }

    hparams.n_sconv_channels = n_channels_max;

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_inkling2::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    if (hparams.n_vocab_unpadded != vocab.n_tokens()) {
        throw std::runtime_error("inkling2: tokenizer size must equal the unpadded vocabulary size");
    }

    const int64_t n_vocab_padded = hparams.n_vocab_padded;
    const int64_t n_rel          = hparams.n_relative;
    const int64_t n_conv         = hparams.n_shortconv_l_cache;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,      "weight"),    {n_embd, n_vocab_padded}, 0);
    tok_norm = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM, "weight", 0), {n_embd}, 0);

    // output
    // pruned head stored in the GGUF by the repacker (output.kept + vortiax.out_kept_ids), as in qwen35moe: with expert
    //   streaming only those rows are resident and the full head is never loaded
    const auto * w_kept = ml->get_weight("output.kept");
    if (w_kept != nullptr && moe_stream() != nullptr && !llama_vocab_full_head()) {
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "kept"), {n_embd, w_kept->tensor->ne[1]}, 0);
        create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab_padded}, TENSOR_SKIP);
    } else {
        if (w_kept != nullptr) {
            create_tensor(tn(LLM_TENSOR_OUTPUT, "kept"), {n_embd, w_kept->tensor->ne[1]}, TENSOR_SKIP);
        }
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab_padded}, 0);
    }
    prec_policy.set_acc(output, GGML_PREC_F32);
    output_norm      = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,      "weight"), {n_embd}, 0);
    output_res_query = create_tensor(tn(LLM_TENSOR_OUTPUT_RES_QUERY, "weight"), {n_embd}, 0);

    for (int i = 0; i < n_layer_phys(); ++i) {
        auto & layer = layers[i];

        const int64_t n_head      = hparams.n_head(i);
        const int64_t n_head_kv   = hparams.n_head_kv(i);
        const int64_t n_embd_head = hparams.n_embd_head_k(i);
        const int64_t n_ff_exp    = hparams.n_ff_exp(i);
        const int64_t n_extent    = hparams.is_swa(i) ? hparams.n_swa : hparams.n_relative_extent;

        // attention
        layer.wq        = create_tensor(tn(LLM_TENSOR_ATTN_Q,    "weight", i), {n_embd, n_embd_head*n_head}, 0);
        layer.wk        = create_tensor(tn(LLM_TENSOR_ATTN_K,    "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
        layer.wv        = create_tensor(tn(LLM_TENSOR_ATTN_V,    "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
        layer.wo        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "weight", i), {n_embd_head*n_head, n_embd}, 0);
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head*n_head}, 0);

        layer.attn_q_clip    = create_tensor(tn(LLM_TENSOR_ATTN_Q_CLIP,    "weight", i), {n_embd_head, n_head}, 0);
        layer.attn_sink_proj = create_tensor(tn(LLM_TENSOR_ATTN_SINK_PROJ, "weight", i), {n_embd, n_head}, 0);

        // relative-position bias
        layer.attn_rel      = create_tensor(tn(LLM_TENSOR_ATTN_REL,      "weight", i), {n_embd, n_rel*n_head}, 0);
        layer.attn_rel_bias = create_tensor(tn(LLM_TENSOR_ATTN_REL_BIAS, "weight", i), {n_rel, n_extent}, 0);
        layer.attn_rel_clip = create_tensor(tn(LLM_TENSOR_ATTN_REL_CLIP, "weight", i), {n_rel, n_head}, 0);

        // short convolutions
        layer.attn_k_conv    = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_v_conv    = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_post_conv = create_tensor(tn(LLM_TENSOR_ATTN_POST_CONV, "weight", i), {n_conv, n_embd}, 0);
        layer.ffn_post_conv  = create_tensor(tn(LLM_TENSOR_FFN_POST_CONV,  "weight", i), {n_conv, n_embd}, 0);

        if (hparams.is_swa(i)) {
            layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        } else {
            // full-attention layers: separate Q, K and V input norms, and input-dependent taps for the K and V convolutions
            layer.attn_q_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_K_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_v_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_V_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
            layer.attn_v_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
        }

        // block attention residuals
        if (i > 0) {
            layer.attn_res_query = create_tensor(tn(LLM_TENSOR_ATTN_RES_QUERY, "weight", i), {n_embd, hparams.is_swa(i) ? 1 : 3}, 0);
        }
        layer.ffn_res_query = create_tensor(tn(LLM_TENSOR_FFN_RES_QUERY, "weight", i), {n_embd}, 0);

        // MoE
        layer.ffn_norm         = create_tensor(tn(LLM_TENSOR_FFN_NORM,         "weight", i), {n_embd}, 0);
        layer.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, TENSOR_NOT_REQUIRED);
        layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", i), {n_embd, 2*n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_inkling2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// scale each row down to an L2 norm of at most threshold, after the optional per-channel scale
ggml_tensor * llama_model_inkling2::graph::clip(ggml_tensor * cur, ggml_tensor * scale, float threshold) {
    // one op (ggml_clip_rows) with the same operations; VX_INKLING_CLIP_FUSED=0: the separate ops
    static const bool fused = [] { const char * v = getenv("VX_INKLING_CLIP_FUSED"); return v == nullptr || atoi(v) != 0; }();
    if (fused && ggml_is_contiguous(cur)) {
        return ggml_clip_rows(ctx0, cur, scale, threshold);
    }

    if (scale) {
        cur = ggml_mul(ctx0, cur, scale);
    }

    ggml_tensor * norm = ggml_sqrt(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, cur)));
    norm = ggml_scale_bias(ctx0, norm, 1.0f, 1e-6f);

    ggml_tensor * factor = ggml_div(ctx0, ggml_fill(ctx0, norm, threshold), norm);

    return ggml_mul(ctx0, cur, ggml_clamp(ctx0, factor, 0.0f, 1.0f));
}

ggml_tensor * llama_model_inkling2::graph::mix_bank(const std::vector<ggml_tensor *> & blocks, size_t n) {
    if (n == 0) {
        return nullptr;
    }
    const auto key = std::make_pair((const ggml_tensor *) blocks[n - 1], n);
    if (auto it = mix_banks.find(key); it != mix_banks.end()) {
        return it->second;
    }
    ggml_tensor * b = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, blocks[n - 1], n_embd, 1, n_tokens), 1e-6f);
    ggml_tensor * prev = mix_bank(blocks, n - 1);
    ggml_tensor * bank = prev ? ggml_concat(ctx0, b, prev, 1) : b;
    mix_banks[key] = bank;
    return bank;
}

// attention over the depth: mix the earlier block outputs and cur with learned queries
ggml_tensor * llama_model_inkling2::graph::mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query) {
    // VX_INKLING_MIX_BANK=0: concatenate and normalize every block at each mix, as llama.cpp (same values)
    static const bool banked = [] { const char * v = getenv("VX_INKLING_MIX_BANK"); return v == nullptr || atoi(v) != 0; }();
    if (banked) {
        ggml_tensor * states = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens), 1e-6f);
        if (ggml_tensor * bank = mix_bank(blocks, blocks.size())) {
            states = ggml_concat(ctx0, bank, states, 1);
        }
        // one token: the query matrix as is (the repeat would only copy it)
        ggml_tensor * queries = n_tokens == 1 ? query :
            ggml_repeat(ctx0, query, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, query->ne[1], n_tokens));

        ggml_tensor * scores = ggml_mul_mat(ctx0, states, queries);

        // one token: softmax + transposed copy + mix in one op (ggml_depth_mix, same expressions); VX_INKLING_DEPTH_MIX=0: the ops
        static const bool depth_fused = [] { const char * v = getenv("VX_INKLING_DEPTH_MIX"); return v == nullptr || atoi(v) != 0; }();
        if (depth_fused && n_tokens == 1 && states->ne[1] <= 32 && ggml_is_contiguous(states)) {
            return ggml_reshape_3d(ctx0, ggml_depth_mix(ctx0, ggml_reshape_2d(ctx0, scores, scores->ne[0], scores->ne[1]),
                    ggml_reshape_2d(ctx0, states, n_embd, states->ne[1]), 1.0f/sqrtf(n_embd)), n_embd, scores->ne[1], 1);
        }

        scores = ggml_soft_max_ext(ctx0, scores, nullptr, 1.0f/sqrtf(n_embd), 0.0f);

        return ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, states)), scores);
    }

    ggml_tensor * states = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);
    for (ggml_tensor * block : blocks) {
        states = ggml_concat(ctx0, ggml_reshape_3d(ctx0, block, n_embd, 1, n_tokens), states, 1);
    }
    states = ggml_rms_norm(ctx0, states, 1e-6f);

    ggml_tensor * queries = ggml_repeat(ctx0, query, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, query->ne[1], n_tokens));

    ggml_tensor * scores = ggml_mul_mat(ctx0, states, queries);
    scores = ggml_soft_max_ext(ctx0, scores, nullptr, 1.0f/sqrtf(n_embd), 0.0f);

    return ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, states)), scores);
}

// causal short convolution with a residual; dynamic adds input-dependent taps per head
// the last n_conv - 1 inputs of each sequence live in the recurrent state at channel offset `offset`
ggml_tensor * llama_model_inkling2::graph::convolve(
        ggml_tensor * cur,
        ggml_tensor * weight,
        ggml_tensor * dynamic,
        ggml_tensor * state,
        ggml_tensor * history,
        llm_graph_input_rs * inp,
        int64_t offset) {
    const int64_t n_conv       = hparams.n_shortconv_l_cache;
    const int64_t n_channels   = cur->ne[0];
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_seqs       = ubatch.n_seqs;

    ggml_tensor * past = ggml_view_3d(ctx0, history, n_conv - 1, n_channels, n_seqs, history->nb[1], history->nb[2], offset*history->nb[1]);

    // one token, one sequence, static taps: concat + state store + ssm_conv + add + scale in one op (ggml_short_conv_step,
    //   same expressions), which also writes the new state where build_conv_state_store would; VX_INKLING_CONV_FUSED=0: the ops
    static const bool conv_fused = [] { const char * v = getenv("VX_INKLING_CONV_FUSED"); return v == nullptr || atoi(v) != 0; }();
    if (conv_fused && !dynamic && n_seq_tokens == 1 && n_seqs == 1 && n_conv == 4 && cparams.n_rs_seq == 0 &&
            ggml_is_contiguous(cur) && cur->type == GGML_TYPE_F32 && weight->type == GGML_TYPE_F32) {
        const size_t cell_offs = inp->mctx->get_head()*state->nb[1] + offset*(n_conv - 1)*ggml_element_size(state);
        ggml_tensor * cell = ggml_view_1d(ctx0, state, (n_conv - 1)*n_channels, cell_offs);
        ggml_tensor * p2   = ggml_view_2d(ctx0, history, n_conv - 1, n_channels, history->nb[1], offset*history->nb[1]);
        return ggml_short_conv_step(ctx0, ggml_reshape_2d(ctx0, cur, n_channels, 1), p2, weight, cell, 1.0f/sqrtf(n_conv + 1));
    }

    ggml_tensor * x = ggml_transpose(ctx0, ggml_reshape_3d(ctx0, cur, n_channels, n_seq_tokens, n_seqs));
    x = ggml_concat(ctx0, past, x, 0);

    build_conv_state_store(inp, state, x, n_conv - 1, offset*(n_conv - 1)*ggml_element_size(state));

    ggml_tensor * out = ggml_ssm_conv(ctx0, x, weight);
    out = ggml_reshape_2d(ctx0, out, n_channels, n_tokens);

    if (dynamic) {
        const int64_t n_heads = dynamic->ne[0]/n_conv;

        dynamic = ggml_reshape_3d(ctx0, dynamic, n_conv, n_heads, n_tokens);

        for (int64_t lag = 0; lag < n_conv; ++lag) {
            ggml_tensor * tap    = ggml_view_3d(ctx0, dynamic, 1, n_heads, n_tokens, dynamic->nb[1], dynamic->nb[2], lag*dynamic->nb[0]);
            ggml_tensor * window = ggml_view_3d(ctx0, x, n_seq_tokens, n_channels, n_seqs, x->nb[1], x->nb[2], (n_conv - 1 - lag)*x->nb[0]);

            window = ggml_cont(ctx0, ggml_transpose(ctx0, window));
            window = ggml_reshape_3d(ctx0, window, n_channels/n_heads, n_heads, n_tokens);

            ggml_tensor * term = ggml_reshape_2d(ctx0, ggml_mul(ctx0, window, tap), n_channels, n_tokens);

            out = ggml_add(ctx0, out, term);
        }
    }

    return ggml_scale(ctx0, ggml_add(ctx0, cur, out), 1.0f/sqrtf((dynamic ? 2 : 1)*n_conv + 1));
}

// the loop controllers stored in bf16 by the repacker from weights that are exact in bf16 (the checkpoint has them in bf16):
//   bf16 in decode (the mat-vec kernel sums as the f32 one), cast to f32 for several tokens (the matrix-matrix bf16 kernel
//   would round the activations), so the result is that of the f32 weights
ggml_tensor * llama_model_inkling2::graph::mm_exact16(ggml_tensor * w, ggml_tensor * cur) {
    if (w->type == GGML_TYPE_BF16 && cur->ne[1] > 1) {
        w = ggml_cast(ctx0, w, GGML_TYPE_F32);
    }
    return build_lora_mm(w, cur);
}

// VX_INKLING_LOOP_MIX=0: the loop controllers with the separate ops (norms, concat, tanh, products, sums, message copy)
static bool inkling_loop_fused() {
    static const bool v = [] { const char * e = getenv("VX_INKLING_LOOP_MIX"); return e == nullptr || atoi(e) != 0; }();
    return v;
}

// mix a cross-pass message into a looped layer input: (1 - forget)*cur + gain*message, both gated on cur and message
ggml_tensor * llama_model_inkling2::graph::control(ggml_tensor * cur, ggml_tensor * message, const loop_layer & loop, int ctrl) {
    // the two norms and the concat in one op (ggml_rms_norm_cat, same reductions)
    const bool fused = inkling_loop_fused();
    ggml_tensor * gate = fused && cur->ne[0] % 4 == 0 ? ggml_rms_norm_cat(ctx0, cur, message, 1e-6f)
        : ggml_concat(ctx0, ggml_rms_norm(ctx0, cur, 1e-6f), ggml_rms_norm(ctx0, message, 1e-6f), 0);
    gate = mm_exact16(loop.ctrl_down[ctrl], gate);

    ggml_tensor * gain   = mm_exact16(loop.ctrl_gain[ctrl],   gate);
    ggml_tensor * forget = mm_exact16(loop.ctrl_forget[ctrl], gate);

    // the tanh, products and sums in one op (ggml_loop_mix, same expressions)
    if (fused) {
        return ggml_loop_mix(ctx0, cur, message, gain, forget);
    }
    gain   = ggml_tanh(ctx0, gain);
    forget = ggml_tanh(ctx0, forget);
    return ggml_add(ctx0, ggml_sub(ctx0, cur, ggml_mul(ctx0, forget, cur)), ggml_mul(ctx0, gain, message));
}

ggml_tensor * llama_model_inkling2::graph::build_inputs() {
    inp  = build_inp_mem_hybrid_iswa_rel(hparams.n_relative_extent, hparams.n_swa);
    attn = inp->get_attn();
    recr = inp->get_recr();

    ggml_tensor * inp_pos = build_inp_pos();
    inp_out_ids = build_inp_out_ids();

    // log-scaled positions: 1 + alpha*log(max(1, (pos + 1)/floor)), multiplies q and r of the full-attention layers
    tau = ggml_scale_bias(ctx0, ggml_cast(ctx0, inp_pos, GGML_TYPE_F32), 1.0f, 1.0f);
    tau = ggml_log(ctx0, ggml_clamp(ctx0, ggml_scale(ctx0, tau, 1.0f/hparams.n_log_scale_floor), 1.0f, INFINITY));
    tau = ggml_reshape_3d(ctx0, ggml_scale_bias(ctx0, tau, hparams.f_log_scale_alpha, 1.0f), 1, 1, n_tokens);

    ggml_tensor * cur = build_inp_embd(model.tok_embd);

    // important: do not normalize raw embeddings input (i.e. encoded image embeddings)
    if (ubatch.token) {
        cur = build_norm(cur, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    }

    return cur;
}

ggml_tensor * llama_model_inkling2::graph::build_layer(int il, int ip, ggml_tensor * cur, std::vector<ggml_tensor *> & blocks,
        ggml_tensor * messages, const loop_layer * loop) {
    GGML_ASSERT(!messages == !loop);

    const auto & layer = model.layers[il];

    const bool    is_swa       = hparams.is_swa(il);
    const int64_t n_head       = hparams.n_head(il);
    const int64_t n_head_kv    = hparams.n_head_kv(il);
    const int64_t n_embd_head  = hparams.n_embd_head_k(il);
    const int64_t n_embd_k_gqa = n_embd_head*n_head_kv;

    // the message of controller ctrl, [n_embd, n_tokens]
    // the fused controller ops read the strided view directly (no copy)
    auto message = [&](int ctrl) {
        ggml_tensor * v = ggml_view_2d(ctx0, messages, n_embd, n_tokens, messages->nb[2], ctrl*messages->nb[1]);
        return inkling_loop_fused() ? v : ggml_cont(ctx0, v);
    };

    ggml_tensor * state   = recr->mctx->get_r_l(il);
    // one token with the state in its own cell: the convolutions read their past straight from the cell (each thread reads
    //   its channel before writing it back, the separate kernels touch other channels), no gathered copy per layer.
    //   Off by default (VX_INKLING_RS_INPLACE=1 turns it on): same text, but no faster on the iPhone 18 (54.25 against 53.75
    //   ms/token, same GPU time)
    static const bool rs_inplace = [] { const char * v = getenv("VX_INKLING_RS_INPLACE"); return v != nullptr && atoi(v) != 0; }();
    llm_graph_get_rows_fn in_place = nullptr;
    if (rs_inplace && recr->main_in_place && ubatch.n_seq_tokens == 1 && cparams.n_rs_seq == 0) {
        const uint32_t head = recr->mctx->get_head();
        const int64_t  ns   = ubatch.n_seqs;
        in_place = [head, ns](ggml_context * ctx, ggml_tensor * states, ggml_tensor * ids) {
            GGML_UNUSED(ids);
            return ggml_view_2d(ctx, states, states->ne[0], ns, states->nb[1], head*states->nb[1]);
        };
    }
    ggml_tensor * history = build_rs(recr, state, hparams.n_embd_r(), ubatch.n_seqs, in_place);
    history = ggml_reshape_3d(ctx0, history, hparams.n_shortconv_l_cache - 1, hparams.n_sconv_channels, ubatch.n_seqs);

    ggml_tensor * inpSA = cur;

    // attention inputs: SWA layers mix one, full-attention layers one each for Q, K and V
    ggml_tensor * inputs[3] = {cur, cur, cur};
    if (layer.attn_res_query) {
        ggml_tensor * mixed = mix(blocks, cur, layer.attn_res_query);
        for (int j = 0; j < 3; ++j) {
            // a SWA layer mixes one input: one copy for the three
            inputs[j] = is_swa && j > 0 ? inputs[0] :
                ggml_cont(ctx0, ggml_view_2d(ctx0, mixed, n_embd, n_tokens, mixed->nb[2], (is_swa ? 0 : j)*mixed->nb[1]));
        }
    }

    if (messages) {
        // the messages make the Q, K and V inputs of a SWA layer differ
        for (int j = 0; j < 3; ++j) {
            inputs[j] = control(inputs[j], message(LOOP_CTRL_Q + j), *loop, LOOP_CTRL_Q + j);
        }
    }

    if (is_swa && messages) {
        for (int j = 0; j < 3; ++j) {
            inputs[j] = build_norm(inputs[j], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        }
    } else if (is_swa) {
        inputs[0] = build_norm(inputs[0], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = inputs[2] = inputs[0];
    } else {
        inputs[0] = build_norm(inputs[0], layer.attn_q_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = build_norm(inputs[1], layer.attn_k_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[2] = build_norm(inputs[2], layer.attn_v_inp_norm, nullptr, LLM_NORM_RMS, il);
    }

    // self-attention
    {
        // one token: the output gate and Q in one matmul over the same bytes (the streaming loader's alias of the two
        //   matrices, back to back in the GGUF), K and V too when they share the input; each row as before, same result.
        //   LLAMA_MOE_PROJ_MERGE=0: separate
        ggml_tensor * gate_logits = nullptr;
        ggml_tensor * Qcur = nullptr;
        ggml_tensor * Kraw = nullptr;
        ggml_tensor * Vraw = nullptr;
        if (ggml_tensor * gq = n_tokens == 1 && mstream ? mstream->gate_q_for(il) : nullptr) {
            ggml_tensor * both = build_lora_mm(gq, inputs[0]);
            const int64_t n_g = layer.wqkv_gate->ne[1];
            gate_logits = ggml_view_2d(ctx0, both, n_g, 1, both->nb[1], 0);
            Qcur        = ggml_view_2d(ctx0, both, layer.wq->ne[1], 1, both->nb[1], n_g*ggml_element_size(both));
        } else {
            Qcur = build_lora_mm(layer.wq, inputs[0]);
        }
        if (ggml_tensor * kv = n_tokens == 1 && mstream && inputs[1] == inputs[2] ? mstream->kv_for(il) : nullptr) {
            ggml_tensor * both = build_lora_mm(kv, inputs[1]);
            const int64_t n_k = layer.wk->ne[1];
            Kraw = ggml_view_2d(ctx0, both, n_k, 1, both->nb[1], 0);
            Vraw = ggml_view_2d(ctx0, both, layer.wv->ne[1], 1, both->nb[1], n_k*ggml_element_size(both));
        } else {
            Kraw = build_lora_mm(layer.wk, inputs[1]);
            Vraw = build_lora_mm(layer.wv, inputs[2]);
        }
        ggml_tensor * Kcur = convolve(Kraw, layer.attn_k_conv,
                is_swa ? nullptr : build_lora_mm(layer.attn_k_conv_proj, inputs[1]), state, history, recr, 0);
        ggml_tensor * Vcur = convolve(Vraw, layer.attn_v_conv,
                is_swa ? nullptr : build_lora_mm(layer.attn_v_conv_proj, inputs[2]), state, history, recr, n_embd_k_gqa);
        ggml_tensor * Rcur = build_lora_mm(layer.attn_rel, inputs[0]);

        Qcur = clip(ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens), layer.attn_q_clip, hparams.f_qk_clip);
        Kcur = clip(ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens), nullptr,           hparams.f_qk_clip);
        Vcur = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens), hparams.f_norm_rms_eps);
        Rcur = clip(ggml_reshape_3d(ctx0, Rcur, hparams.n_relative, n_head, n_tokens), layer.attn_rel_clip, hparams.f_relative_clip);

        if (!is_swa) {
            Qcur = ggml_mul(ctx0, Qcur, tau);
            Rcur = ggml_mul(ctx0, Rcur, tau);
        }

        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
        cb(Rcur, "Rcur", il);

        ggml_tensor * rel_pos = is_swa ? inp->self_rel_pos_swa : inp->self_rel_pos;

        const int64_t n_stream = (is_swa ? attn->self_attn_mask_swa.raw : attn->self_attn_mask.raw)->ne[3];
        const int64_t n_kv     = rel_pos->ne[0];

        ggml_tensor * sinks = build_lora_mm(layer.attn_sink_proj, inputs[0]);

        // project r on the bias table first, then gather by distance: only the gathered bias is n_kv x n_tokens x n_head
        ggml_tensor * table = ggml_mul_mat(ctx0, ggml_pad(ctx0, layer.attn_rel_bias, 0, 1, 0, 0), Rcur);

        // the sink logit t is per query: exp(s - t)/(1 + sum(exp(s - t))) = exp(s)/(exp(t) + sum(exp(s))), with a zero sink
        table = ggml_sub(ctx0, table, ggml_reshape_3d(ctx0, sinks, 1, n_head, n_tokens));

        ggml_tensor * kq_b = nullptr;
        if (rel_bias_fused()) {
            kq_b = table;   // [n_ext, n_head, n_tokens]: build_attn gathers it by distance into the mask in one op
        } else {
            table = ggml_cont(ctx0, ggml_permute(ctx0, table, 1, 0, 2, 3));
            kq_b = ggml_get_rows(ctx0, table, rel_pos);
            kq_b = ggml_reshape_4d(ctx0, kq_b, n_head, n_kv, n_tokens/n_stream, n_stream);
            kq_b = ggml_cont(ctx0, ggml_permute(ctx0, kq_b, 2, 0, 1, 3));
        }
        cb(kq_b, "kq_b", il);

        // VX_INKLING_ZERO_SINKS=0: one fill per layer
        static const bool shared_sinks = [] { const char * v = getenv("VX_INKLING_ZERO_SINKS"); return v == nullptr || atoi(v) != 0; }();
        if (!shared_sinks) {
            sinks = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head), 0.0f);
        } else if (auto it = zero_sinks.find(n_head); it != zero_sinks.end()) {
            sinks = it->second;
        } else {
            sinks = zero_sinks[n_head] = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head), 0.0f);
        }

        cur = build_attn(inp,
                nullptr, nullptr, nullptr,
                Qcur, Kcur, Vcur, kq_b, sinks, 1.0f/sqrtf(n_embd_head), il);

        cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate_logits ? gate_logits : build_lora_mm(layer.wqkv_gate, inputs[0])));
        cur = convolve(build_lora_mm(layer.wo, cur), layer.attn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa);
        cb(cur, "attn_out", il);
    }

    // the first layer of each block starts a new residual stream, the earlier one joins the mixed blocks
    if (ip % hparams.attn_res_block_size == 0) {
        blocks.push_back(inpSA);
    } else {
        cur = ggml_add(ctx0, inpSA, cur);
    }

    ggml_tensor * ffn_inp = cur;
    cb(ffn_inp, "ffn_inp", il);

    // MoE
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, layer.ffn_res_query), n_embd, n_tokens);
    if (messages) {
        cur = control(cur, message(LOOP_CTRL_FFN), *loop, LOOP_CTRL_FFN);
    }
    cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);

    // MoE expert streaming (decode): the router of the next layer application, on this one's FFN input normalized with
    //   that layer's norm, predicts its experts; the stop of this layer prefetches them (looped: the next application
    //   in execution order, llama_moe_stream::app_order)
    if (mstream && mstream->n_prefetch > 0 && n_tokens == 1 && !mstream->app_order.empty() &&
            (size_t) il < mstream->app_index.size() && mstream->app_index[il] >= 0 &&
            mstream->app_index[il] + 1 < (int32_t) mstream->app_order.size()) {
        const int32_t t  = mstream->app_order[mstream->app_index[il] + 1];
        const int32_t ts = mstream->app_slot[mstream->app_index[il] + 1];   // slot of the target application
        const auto & lt = model.layers[t];
        if (mstream->layer(t) != nullptr && lt.ffn_gate_inp != nullptr) {
            // learned n-1 of that application (LLAMA_MOE_PRED_ROUTER_FILE, indexed by slot), else the router copy
            ggml_tensor * w = mstream->pred_router_for(ts) ? mstream->pred_router_for(ts) : mstream->pred_router_for(t);
            ggml_tensor * logits = build_lora_mm(w ? w : lt.ffn_gate_inp, build_norm(ffn_inp, lt.ffn_norm, nullptr, LLM_NORM_RMS, il));
            if (lt.ffn_exp_probs_b != nullptr) {
                logits = ggml_add(ctx0, ggml_sigmoid(ctx0, logits), lt.ffn_exp_probs_b);
            }
            cb(logits, "ffn_moe_pred_logits", il);
            if (mstream->prob_policy && mstream->cpu_topk) {
                mstream_pred = logits;   // softmax and top-k in the host op
            } else if (mstream->prob_policy) {
                const int64_t n_cand = std::min<int64_t>(llama_moe_stream::prob_candidates, logits->ne[0]);
                mstream_pred = ggml_argsort_top_k(ctx0, logits, n_cand);
                ggml_tensor * probs = ggml_soft_max(ctx0, logits);
                mstream_pred_p = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, probs, 1, probs->ne[0], probs->ne[1]), mstream_pred), n_cand, n_tokens);
            } else {
                mstream_pred = ggml_argsort_top_k(ctx0, logits, mstream->n_prefetch);
            }
        }
    }

    cur = build_moe_ffn(cur,
            layer.ffn_gate_inp,
            nullptr,
            nullptr,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            hparams.n_expert,
            hparams.n_expert_used(il),
            LLM_FFN_SITU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,
            il,
            nullptr,
            layer.ffn_gate_up_exps);
    mstream_pred = nullptr;
    mstream_pred_p = nullptr;

    cur = convolve(cur, layer.ffn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa + n_embd);
    cb(cur, "ffn_out", il);

    cur = ggml_add(ctx0, ffn_inp, cur);
    cb(cur, "l_out", il);

    return cur;
}

void llama_model_inkling2::graph::build_output(ggml_tensor * cur, const std::vector<ggml_tensor *> & blocks) {
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, model.output_res_query), n_embd, n_tokens);
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    // pruned head (output.kept, see qwen35moe): kept logits over -inf for the rest of the vocabulary, or compact logits
    //   (also while sizing the memory without allocating: the head has the kept rows but vocab_head is not set yet)
    const bool pruned = model.output->ne[1] < hparams.n_vocab_unpadded;
    cur = build_lora_mm(model.output, cur);

    if (hparams.f_final_logit_softcapping != 0.0f) {
        const float cap = hparams.f_final_logit_softcapping;

        cur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/cap)), cap);
    }

    if (pruned) {
        if (!vocab_compact && mstream && mstream->vocab_head == model.output) {
            cur = build_pruned_head_full(cur);
        }
    } else {
        // drop the padded vocabulary
        cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, hparams.n_vocab_unpadded, cur->ne[1], cur->nb[1], 0));
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_inkling2::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    vocab_compact = params.vocab_compact;
    ggml_tensor * cur = build_inputs();

    std::vector<ggml_tensor *> blocks;
    for (int il = 0; il < n_layer; ++il) {
        cur = build_layer(il, il, cur, blocks);
    }

    build_output(cur, blocks);
}
