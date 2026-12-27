#include "models.h"
#include "../llama-moe-stream.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include <cstdlib>

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    std::string bias;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("unsupported NemoChonk router bias space");
    }
    hparams.router_bias_on_logits = bias == "logit";
    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_n_group > 256 ||
        hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.indexer_top_k == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }
    if (hparams.n_embd == 0 || hparams.n_embd > INT32_MAX) {
        throw std::runtime_error("invalid NemoChonk embedding length");
    }
    const uint64_t max_elements = INT64_MAX / sizeof(float);
    const uint64_t max_width    = std::min<uint64_t>(INT32_MAX, max_elements / hparams.n_embd);
    if (hparams.indexer_head_size == 0 || hparams.indexer_n_head == 0 ||
            hparams.indexer_n_head > max_width / hparams.indexer_head_size) {
        throw std::runtime_error("invalid NemoChonk indexer dimensions");
    }
    if (hparams.n_head() == 0 || hparams.n_embd_head_k() == 0 ||
            hparams.n_embd_head_k() != hparams.n_embd_head_v() ||
            hparams.n_head() > max_width / hparams.n_embd_head_k()) {
        throw std::runtime_error("invalid NemoChonk attention dimensions");
    }
    if (hparams.n_layer_nextn > 1 || hparams.n_layer() == 0) {
        throw std::runtime_error("invalid NemoChonk layer count");
    }
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
        if (i >= hparams.n_layer() && (hparams.is_recr(i) || !hparams.n_ff_exp(i) || hparams.n_ff(i))) {
            throw std::runtime_error("expected a NemoChonk MTP attention and MoE layer");
        }
        if (!hparams.is_recr(i) && (hparams.n_head_kv(i) != 1 || hparams.n_head(i) != hparams.n_head())) {
            throw std::runtime_error(format("invalid NemoChonk attention head counts in layer %u", i));
        }
        if (hparams.n_ff(i) > max_width) {
            throw std::runtime_error(format("invalid NemoChonk FFN size in layer %u", i));
        }
        if (hparams.n_ff_exp(i) == 0) {
            continue;
        }
        if (hparams.n_expert_used(i) == 0 || hparams.n_expert_used(i) > hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk active expert count in layer %u", i));
        }
        if (hparams.moe_latent_size == 0 || hparams.moe_latent_size > max_width ||
                hparams.n_ff_exp(i) > max_width ||
                hparams.n_ff_exp(i) > max_elements / hparams.moe_latent_size / hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk expert dimensions in layer %u", i));
        }
    }
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_stream = hparams.dsv4_hc_mult;

    tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, 0);
    // pruned head stored in the GGUF by the repacker (output.kept + vortiax.out_kept_ids, 2026-12-23), as in inkling2: with
    //   expert streaming only those rows are resident (es+en: 147,996 of 262,144, 528 -> 298 MiB) and the full head is
    //   never loaded; LLAMA_VOCAB_FULL_HEAD keeps the full one
    const auto * w_kept = ml.get_weight("output.kept");
    if (w_kept != nullptr && moe_stream() != nullptr && !llama_vocab_full_head()) {
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "kept"), {n_embd, w_kept->tensor->ne[1]}, 0);
        create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab}, TENSOR_SKIP);
    } else {
        if (w_kept != nullptr) {
            create_tensor(tn(LLM_TENSOR_OUTPUT, "kept"), {n_embd, w_kept->tensor->ne[1]}, TENSOR_SKIP);
        }
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab}, 0);
    }
    // the MTP layer (blk.n_layer) comes in its own draft GGUF (MTP only) or inside the model GGUF (trunk + MTP, loaded
    //   only with load_mtp; 2026-12-22, so that its routed experts are streamed with the others)
    const auto nf = nextn_flags(ml, LLM_TENSOR_ATTN_NORM);
    if (nf.trunk != 0 && !ml.load_mtp) {
        throw std::runtime_error("load the NemoChonk MTP head as a draft model");
    }
    output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, nf.trunk);
    hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, nf.trunk);

    for (int i = 0; i < n_layer_all; ++i) {
        auto & l = layers[i];
        const bool draft = i >= n_layer;
        const int  F     = draft ? nf.mtp : nf.trunk; // without load_mtp the MTP tensors are skipped (counted, not loaded)

        l.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, F);
        if (draft) {
            l.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2*n_embd, n_embd}, F);
            l.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, F);
            l.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, F);
            l.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, F);
        } else {
            l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", i), {n_stream}, F);
            l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", i), {n_stream}, F);
            l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", i), {n_stream, n_stream}, F);
        }

        if (hparams.is_recr(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, F);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, F);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, F);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, F);
            l.wg         = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, F);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {k, d + r*(d + v)}, F);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, h}, F);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, h*r}, F);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, F);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, F);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, F);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k*n_head}, F);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, F);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, F);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v*n_head, n_embd}, F);

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, F);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, F);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {d}, F);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {d}, F);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, d*h}, F);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, d}, F);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, h}, F);
        }

        if (!hparams.n_ff(i) && !hparams.n_ff_exp(i)) {
            continue;
        }

        l.ffn_norm     = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", i), {n_embd}, F);
        if (!draft) {
            l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", i), {n_stream}, F);
            l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", i), {n_stream}, F);
            l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", i), {n_stream, n_stream}, F);
        }

        if (!hparams.n_ff_exp(i)) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, hparams.n_ff(i)}, F);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {hparams.n_ff(i), n_embd}, F);
        } else {
            const int64_t d = hparams.moe_latent_size;
            const int64_t f = hparams.n_ff_exp(i);

            if (!draft) {
                l.hc_moe_read = create_tensor(tn(LLM_TENSOR_HC_MOE_READ, "weight", i), {n_stream}, F);
            }
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, draft ? (F | TENSOR_NOT_REQUIRED) : F);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, F);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, F);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, F);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, F);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, F);
            l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, f, n_expert}, F);
            l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {f, d, n_expert}, F);
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, f}, F);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {f, n_embd}, F);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_nemochonk::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const bool draft = params.gtype == LLM_GRAPH_TYPE_DECODER_MTP;
    if (draft ? (hparams.n_layer_nextn == 0 || model.layers[hparams.n_layer()].nextn.eh_proj == nullptr) : model.output_norm == nullptr) {
        throw std::runtime_error(draft ? "NemoChonk MTP layer not loaded (load_mtp)" : "NemoChonk trunk not loaded");
    }
    auto * inp = build_inp_mem_hybrid();
    auto * ids = build_inp_out_ids();
    // the MTP layer narrows its rows itself, before its MoE part (see build_mtp)
    const bool mtp_crop = draft && crop_before_nextn(ids);
    auto * x = draft ? build_mtp(inp, mtp_crop ? ids : nullptr) : build_trunk(inp);
    if (crop_before_nextn(ids) && !mtp_crop) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    res->t_h_nextn = x;
    if (crop_after_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    cb(x, "result_norm", -1);
    res->t_embd = x;
    const bool kept_only = mstream && mstream->vocab_head != nullptr && mstream->vocab_head == model.output;
    if (mstream && mstream->vocab_head != nullptr && (x->ne[1] == 1 || params.vocab_compact || kept_only)) {
        ggml_tensor * lk = build_lora_mm(mstream->vocab_head, x);
        // Vortiax (2026-12-23): two-stage shortlist (LLAMA_HEAD_SHORTLIST=q1_0:1024, built at load from the pruned q5_K
        //   head, as in qwen4exp): a q1_0 copy picks 1,024 candidate rows and the q5_K head is evaluated on those only, in the
        //   trunk (decode and verification batches) and in the MTP draft step. Mac: same 200 tokens as the full head with the
        //   chat template (1,024 and 2,048 candidates); a raw prompt whose first token is almost a tie flips it (1,024 and,
        //   on a digit, 2,048). VX_NEMOCHONK_SHORTLIST_TRUNK=0 keeps it in the draft step only, which never changes the text
        static const bool sl_trunk = [] { const char * v = std::getenv("VX_NEMOCHONK_SHORTLIST_TRUNK"); return v == nullptr || atoi(v) != 0; }();
        if ((draft || sl_trunk) && lk->op == GGML_OP_MUL_MAT && lk->src[0] == mstream->vocab_head && lk->src[2] == nullptr && lk->src[3] == nullptr &&
                mstream->head_shortlist != nullptr && mstream->head_shortlist_k > 0 && x->ne[1] >= 1 && x->ne[1] <= 8) {
            lk->src[4] = mstream->head_shortlist;
            lk->op_params[4] = mstream->head_shortlist_k;
        }
        res->t_logits = params.vocab_compact ? lk : build_pruned_head_full(lk);
    } else {
        res->t_logits = build_lora_mm(model.output, x);
    }
    cb(res->t_logits, "result_output", -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_trunk(llm_graph_input_mem_hybrid * inp) {
    auto * x = build_inp_embd(model.tok_embd);

    const int64_t n_stream = hparams.dsv4_hc_mult;
    auto * streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);
    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        auto * sum = build_lora_mm(weights, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        auto * u = ggml_reshape_2d(ctx0, update, 1, n_embd*n_tokens);
        ggml_build_forward_expand(gf, u); // the two products and the sum in a row: one kernel in Metal
        streams = ggml_add(ctx0, build_lora_mm(mix, streams), build_lora_mm(w, u));
    };

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        auto * cur      = read(l.hc_attn_read, l.attn_norm, il);
        auto * shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        cb(cur, "attn_norm", il);
        ggml_build_forward_expand(gf, cur);

        // NemoChonk shortcut: router input is ready BEFORE attention, so we can compute exact router logits and
        //   trigger 100%-accurate expert prefetch to overlap with the entire Gated DeltaProduct / MQA attention block.
        ggml_tensor * early_logits = nullptr;
        ggml_tensor * early_probs  = nullptr;
        ggml_tensor * early_ids    = nullptr;
        static const bool early_pf = [] { const char * v = std::getenv("VX_NEMOCHONK_EARLY_PF"); return v == nullptr || atoi(v) != 0; }();
        if (early_pf && shortcut != nullptr && mstream != nullptr && mstream->layer(il) != nullptr && n_tokens <= 8) {
            ggml_tensor * r16 = n_tokens == 1 ? mstream->router_f16_for(il) : nullptr;
            ggml_tensor * gi  = (r16 != nullptr && r16->ne[1] == hparams.n_expert) ? r16 : l.ffn_gate_inp;
            early_logits = build_lora_mm(gi, shortcut);
            cb(early_logits, "ffn_moe_logits", il);
            early_probs = ggml_sigmoid(ctx0, early_logits);
            cb(early_probs, "ffn_moe_probs", il);
            ggml_tensor * scores = hparams.router_bias_on_logits
                ? ggml_add(ctx0, early_logits, l.ffn_exp_probs_b)
                : ggml_add(ctx0, early_probs, l.ffn_exp_probs_b);
            cb(scores, "ffn_moe_probs_biased", il);
            early_ids = ggml_argsort_top_k(ctx0, scores, hparams.n_expert_used(il));
            cb(early_ids->src[0], "ffn_moe_argsort", il);
            ggml_set_output(early_ids);
            ggml_tensor * pf = ggml_map_custom1(ctx0, early_ids, llama_moe_stream_prefetch_exact, 1, mstream->layer(il));
            ggml_set_output(pf);
            cb(pf, "ffn_moe_prefetch_exact", il);
            ggml_build_forward_expand(gf, pf);
        }

        if (hparams.is_recr(il)) {
            cur = build_gdp(inp->get_recr(), cur, il);
        } else {
            cur = build_mqa(inp, cur, il);
        }
        write(l.hc_attn_mix, l.hc_attn_write, cur);
        if (l.ffn_norm) {
            cur = read(l.hc_ffn_read, l.ffn_norm, il);
            if (shortcut) {
                // Vortiax: n-1 prediction for the next streamed MoE block t (VX_NEMOCHONK_PRED=0 turns it off). Its router input
                //   is read from the hyper-connection streams with t's own read weights and norm, here, after this block's
                //   attention: the stop of this block issues the reads one block (or more, across the attention-only blocks)
                //   before the exact pre-attention prefetch of t. The weights are the learned n-1 predictor of t
                //   (LLAMA_MOE_PRED_ROUTER_FILE) or, without it, a copy of t's router. Only what is read changes, not the output.
                //   VX_NEMOCHONK_PRED_CAPTURE=1 also builds the predictor input in batches (named ffn_moe_pred_inp-<il>), for the
                //   capture of its training data; it does not predict there
                static const bool pred_on = [] { const char * v = std::getenv("VX_NEMOCHONK_PRED"); return v == nullptr || atoi(v) != 0; }();
                static const bool pred_capture = [] { const char * v = std::getenv("VX_NEMOCHONK_PRED_CAPTURE"); return v != nullptr && atoi(v) != 0; }();
                mstream_pred = nullptr;
                // Vortiax (2026-12-23): also in the small verification batches of the MTP (LLAMA_MOE_PRED_BATCH_MAX=N, as in
                //   qwen35moe; default 1): the stop combines the columns (P_union, VX_MTP_PREFETCH_UNION)
                static const int64_t pred_batch_max = [] {
                    const char * v = std::getenv("LLAMA_MOE_PRED_BATCH_MAX");
                    const int x = v != nullptr ? atoi(v) : 0;
                    return (int64_t) (x >= 1 && x <= 8 ? x : 1);
                }();
                const bool want_pred = pred_on && mstream != nullptr && mstream->n_prefetch > 0 && mstream->layer(il) != nullptr && n_tokens <= pred_batch_max;
                if (want_pred || pred_capture) {
                    int t = il + 1;
                    while (t < n_layer && (mstream == nullptr || mstream->layer(t) == nullptr || model.layers[t].hc_moe_read == nullptr)) {
                        t++;
                    }
                    if (t < n_layer) {
                        const auto & lt = model.layers[t];
                        ggml_tensor * xt = read(lt.hc_moe_read, lt.ffn_pre_exp_norm, il);
                        cb(xt, "ffn_moe_pred_inp", il);
                        if (want_pred) {
                            ggml_tensor * w = mstream->pred_router_for(t);
                            if (w == nullptr) {
                                ggml_tensor * r16 = mstream->router_f16_for(t);
                                w = (r16 != nullptr && r16->ne[1] == hparams.n_expert) ? r16 : lt.ffn_gate_inp;
                            }
                            ggml_tensor * pl = build_lora_mm(w, xt);
                            pl = hparams.router_bias_on_logits
                                ? ggml_add(ctx0, pl, lt.ffn_exp_probs_b)
                                : ggml_add(ctx0, ggml_sigmoid(ctx0, pl), lt.ffn_exp_probs_b);
                            cb(pl, "ffn_moe_pred", il);
                            mstream_pred = pl;
                            // Vortiax (2026-12-24): future use of the experts of t, for its evictions (LLAMA_MOE_PRED_REUSE_FILE,
                            //   index = target block, same input as the n-1; tools/predictor/train_nemochonk.py reuse). Simulated on
                            //   held-out conversations: 60.6 -> 53.6 expert reads per token. Only what is read changes
                            if (ggml_tensor * wr = mstream->pred_reuse_for(t)) {
                                mstream_reuse_logits = build_lora_mm(wr, xt);
                                cb(mstream_reuse_logits, "ffn_moe_reuse_logits", il);
                            }
                            // Vortiax (2026-12-23): n-2, the MoE block after t from the same input (LLAMA_MOE_PRED_ROUTER2_FILE,
                            //   index = target block; the target must be listed in LLAMA_MOE_STREAM_AHEAD2_LAYERS, the loader skips
                            //   recurrent layers otherwise). Same score as the n-1; the stop sends it to the second streamed layer
                            //   (skip_gaps). Off by default (Mac: -27 % late reads but only +1 % tok/s); VX_NEMOCHONK_N2=1 turns it on
                            //   for decode (n_tokens == 1), =2 also for small MTP verification batches (n_tokens <= pred_batch_max)
                            const char * n2_env = std::getenv("VX_NEMOCHONK_N2");
                            const int n2_mode = n2_env != nullptr ? atoi(n2_env) : 0;
                            if (n2_mode > 0 && (n_tokens == 1 || (n2_mode >= 2 && n_tokens <= pred_batch_max)) &&
                                    mstream->ahead2_k > 0 && mstream->skip_gaps) {
                                int t2 = t + 1;
                                while (t2 < n_layer && (mstream->layer(t2) == nullptr || model.layers[t2].hc_moe_read == nullptr)) {
                                    t2++;
                                }
                                ggml_tensor * w2 = t2 < n_layer && mstream->ahead2_on(t2) ? mstream->pred_router2_for(t2) : nullptr;
                                if (w2 != nullptr) {
                                    ggml_tensor * p2 = build_lora_mm(w2, xt);
                                    p2 = hparams.router_bias_on_logits
                                        ? ggml_add(ctx0, p2, model.layers[t2].ffn_exp_probs_b)
                                        : ggml_add(ctx0, ggml_sigmoid(ctx0, p2), model.layers[t2].ffn_exp_probs_b);
                                    cb(p2, "ffn_moe_pred2_logits", il);
                                    mstream_pred2 = p2;
                                }
                            }
                            // Vortiax (2026-12-23): the first MoE blocks of the NEXT token from this block (LLAMA_MOE_STREAM_L0_FROM,
                            //   rows of LLAMA_MOE_PRED_ROUTER0_FILE and LLAMA_MOE_PRED_TOKEN_FILE on the same input as the n-1): the
                            //   stop issues the first guess and keeps the token file's part for the hint of the sampled token
                            //   (llama_moe_stream_hint_token). The block 3 has no MoE block before it, so nothing else reads ahead for it
                            //   In a small verification batch of the MTP too (2026-12-23): one row per column; the stop prefetches the
                            //   union of the columns for those blocks and keeps each column's token part for the batch hint
                            //   (llama_moe_stream_hint_tokens), as qwen4exp does
                            if (il == mstream->l0_from && mstream->pred_xtok != nullptr && n_tokens <= pred_batch_max) {
                                mstream_xtok_logits = build_lora_mm(mstream->pred_xtok, xt);
                                cb(mstream_xtok_logits, "ffn_moe_pred_xtok_logits", il);
                            }
                        } else {
                            ggml_build_forward_expand(gf, xt);
                        }
                    } else if (mstream != nullptr && mstream->layer(n_layer) != nullptr &&
                            (pred_capture || (want_pred && mstream->pred_mtp != nullptr))) {
                        // Vortiax (2026-12-23): the last MoE block of the trunk predicts the routed experts of the MTP layer
                        //   (blk.n_layer, LLAMA_MOE_PRED_MTP_FILE, VPR1 entry = that layer): input = the trunk's output read
                        //   (head read + output norm) from the streams after this block's attention, the h that the MTP layer
                        //   takes, up to the blocks left. In every row of a verification batch (each one may start the next
                        //   draft); the stop of this block reads them into the MTP layer (skip_gaps: the next streamed layer),
                        //   so the draft's pre-attention prefetch finds them. Without the file nothing is predicted
                        ggml_tensor * xt = read(model.hc_head_read, model.output_norm, il);
                        cb(xt, "ffn_moe_pred_inp", il);
                        if (want_pred && mstream->pred_mtp != nullptr) {
                            const auto & lm = model.layers[n_layer];
                            ggml_tensor * pl = build_lora_mm(mstream->pred_mtp, xt);
                            pl = hparams.router_bias_on_logits
                                ? ggml_add(ctx0, pl, lm.ffn_exp_probs_b)
                                : ggml_add(ctx0, ggml_sigmoid(ctx0, pl), lm.ffn_exp_probs_b);
                            cb(pl, "ffn_moe_pred_mtp", il);
                            mstream_pred = pl;
                        } else {
                            ggml_build_forward_expand(gf, xt);
                        }
                    }
                }
                cur = build_moe(cur, shortcut, il, early_logits, 0, early_probs, early_ids);
                mstream_pred = nullptr;
                mstream_pred2 = nullptr;
                mstream_xtok_logits = nullptr;
                mstream_reuse_logits = nullptr;
            } else {
                cur = build_ffn(cur,
                        l.ffn_up,   nullptr,
                        nullptr,    nullptr,
                        l.ffn_down, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            }
            write(l.hc_ffn_mix, l.hc_ffn_write, cur);
        }
        cb(streams, "l_out", il);
    }
    return read(model.hc_head_read, model.output_norm, -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_mtp(llm_graph_input_mem_hybrid * inp, ggml_tensor * out_ids) {
    const int il = hparams.n_layer();
    const auto & l = model.layers[il];
    ggml_build_forward_expand(gf, inp->get_recr()->s_copy);

    ASSERT_EMBD_OR_TOKEN(ubatch);
    auto input = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    input->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(input->tokens);
    ggml_set_input(input->embd);
    input->h = build_inp_embd_state(input.get(), n_embd);
    auto * e = ubatch.token ? ggml_get_rows(ctx0, model.tok_embd, input->tokens) : input->embd;
    auto * h = input->h;
    res->add_input(std::move(input));

    e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    auto * x = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    // Vortiax (2026-12-23): the routed input of the MTP layer comes from x, before the attention: with the pre-expert norm
    //   the router runs first and the stop reads the experts while the attention computes (as VX_NEMOCHONK_EARLY_PF in the
    //   trunk; same logits, same text). VX_NEMOCHONK_MTP_EARLY_PF=0 keeps the router after the attention
    static const bool mtp_early_pf = [] { const char * v = std::getenv("VX_NEMOCHONK_MTP_EARLY_PF"); return v == nullptr || atoi(v) != 0; }();
    ggml_tensor * routed = nullptr;
    ggml_tensor * early_logits = nullptr;
    ggml_tensor * early_probs  = nullptr;
    ggml_tensor * early_ids    = nullptr;
    // Vortiax (2026-12-23): with the nextn state masked to the output rows (out_ids), the MoE part runs only for those. The rest
    //   (the accepted tokens of the last pass, merged into the draft step, and the whole prompt) only feeds the KV cells and the
    //   indexer keys of this layer, which come from x: same draft, without the reads and products of experts nobody uses
    ggml_tensor * xr = x;
    if (out_ids != nullptr) {
        if (out_ids->ne[0] == 0) {
            build_mqa(inp, build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il), il);
            return ggml_get_rows(ctx0, x, out_ids);
        }
        xr = ggml_get_rows(ctx0, x, out_ids);
    }
    const int64_t n_rows = xr->ne[1];
    // Vortiax (2026-12-24): VX_MTP_DRAFT_K=m: the draft step routes to its m best experts instead of n_expert_used (10): half of them
    //   are not in the cache and each one is a read that the draft waits for and that takes disk from the next verification.
    //   Only what is proposed can change (the trunk verifies every token)
    static const int draft_k_env = [] { const char * v = std::getenv("VX_MTP_DRAFT_K"); return v == nullptr ? 0 : atoi(v); }();
    const int64_t draft_k = draft_k_env > 0 ? std::min<int64_t>(draft_k_env, hparams.n_expert_used(il)) : hparams.n_expert_used(il);
    // VX_MTP_DRAFT_NOWAIT=1: the draft step does not wait for the disk, the experts still loading at the stop count as zero
    //   (they stay queued for the next steps). Only what is proposed changes: the trunk verifies every token
    static const bool draft_nowait = [] { const char * v = std::getenv("VX_MTP_DRAFT_NOWAIT"); return v != nullptr && atoi(v) != 0; }();
    if (mstream != nullptr && mstream->layer(il) != nullptr) {
        mstream->layer(il)->nowait = draft_nowait && n_rows <= 8;
        // VX_MTP_DRAFT_READ_K=m: wait only for the m best experts of the draft step (llama_moe_stream_layer::draft_read_k)
        static const int read_k = [] { const char * v = std::getenv("VX_MTP_DRAFT_READ_K"); return v == nullptr ? 0 : atoi(v); }();
        mstream->layer(il)->draft_read_k = read_k > 0 && read_k < draft_k && n_rows == 1 ? (uint32_t) read_k : 0;
    }
    if (mtp_early_pf && l.ffn_pre_exp_norm && mstream != nullptr && mstream->layer(il) != nullptr && n_rows <= 8) {
        routed = build_norm(xr, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il);
        ggml_tensor * r16 = n_rows == 1 ? mstream->router_f16_for(il) : nullptr;
        ggml_tensor * gi  = (r16 != nullptr && r16->ne[1] == hparams.n_expert) ? r16 : l.ffn_gate_inp;
        early_logits = build_lora_mm(gi, routed);
        cb(early_logits, "ffn_moe_logits", il);
        early_probs = ggml_sigmoid(ctx0, early_logits);
        cb(early_probs, "ffn_moe_probs", il);
        ggml_tensor * scores = hparams.router_bias_on_logits
            ? ggml_add(ctx0, early_logits, l.ffn_exp_probs_b)
            : ggml_add(ctx0, early_probs, l.ffn_exp_probs_b);
        cb(scores, "ffn_moe_probs_biased", il);
        early_ids = ggml_argsort_top_k(ctx0, scores, draft_k);
        cb(early_ids->src[0], "ffn_moe_argsort", il);
        ggml_set_output(early_ids);
        ggml_tensor * pf = ggml_map_custom1(ctx0, early_ids, llama_moe_stream_prefetch_exact, 1, mstream->layer(il));
        ggml_set_output(pf);
        cb(pf, "ffn_moe_prefetch_exact", il);
        ggml_build_forward_expand(gf, pf);
    }
    auto * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);
    auto * att = build_mqa(inp, cur, il);
    if (out_ids != nullptr) {
        att = ggml_get_rows(ctx0, att, out_ids);
    }
    auto * residual = ggml_add(ctx0, xr, att);
    cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
    if (routed == nullptr) {
        routed = l.ffn_pre_exp_norm ? build_norm(xr, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il) : cur;
    }
    cur = ggml_add(ctx0, residual, build_moe(cur, routed, il, early_logits, draft_k, early_probs, early_ids));
    return build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, n_tokens);
    auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
    auto * mask = build_indexer_mask(inp, x, il);
    return build_attn(inp->get_attn(), l.wo, nullptr, q, k, v, nullptr, nullptr, nullptr, 1.0f/sqrtf(n_embd_head_k), il, mask);
}

ggml_tensor * llama_model_nemochonk::graph::build_moe(ggml_tensor * x, ggml_tensor * routed, int il, ggml_tensor * logits_in, int64_t n_used, ggml_tensor * probs_in, ggml_tensor * top_ids_in) {
    const auto & l = model.layers[il];
    auto * shared = build_ffn(x,
            l.ffn_up_shexp,   nullptr,
            nullptr,          nullptr,
            l.ffn_down_shexp, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    cb(shared, "ffn_shexp", il);

    ggml_tensor * logits = logits_in;
    if (logits == nullptr && probs_in == nullptr) {
        ggml_tensor * r16 = (mstream != nullptr && n_tokens == 1) ? mstream->router_f16_for(il) : nullptr;
        ggml_tensor * gi  = (r16 != nullptr && r16->ne[1] == hparams.n_expert) ? r16 : l.ffn_gate_inp;
        logits = build_lora_mm(gi, routed);
        cb(logits, "ffn_moe_logits", il);
    }

    auto * latent = build_lora_mm(l.ffn_latent_down, routed);
    const char * overlap_env = std::getenv("LLAMA_MOE_STREAM_OVERLAP");
    if (mstream != nullptr && mstream->layer(il) != nullptr && (overlap_env == nullptr || atoi(overlap_env) != 0)) {
        mstream_overlap = shared;
    }
    const bool reuse_early = (probs_in != nullptr && top_ids_in != nullptr);
    latent = build_moe_ffn(latent,
            nullptr,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, n_used > 0 ? n_used : hparams.n_expert_used(il),
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            reuse_early ? LLAMA_EXPERT_GATING_FUNC_TYPE_NONE : (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, reuse_early ? probs_in : logits, nullptr, top_ids_in);
    mstream_overlap = nullptr;
    cb(latent, "ffn_moe_out", il);

    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
}

ggml_tensor * llama_model_nemochonk::graph::build_indexer_mask(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const auto * attn = inp->get_attn();
    const int64_t dim = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    auto * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, n_tokens);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, attn->get_k_idxs(), il));

    if (cache->get_n_kv() <= hparams.indexer_top_k) {
        return nullptr;
    }

    auto * keys = cache->get_k(ctx0, il);
    const int64_t streams = keys->ne[3];
    const int64_t tokens = n_tokens / streams;
    auto * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, tokens, streams);
    auto * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf(float(dim*heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, tokens, 1, streams);

    auto * mask = attn->self_attn_mask.raw;
    auto * scores = ggml_lightning_indexer(ctx0, q, keys, weights,
            mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16));
    cb(scores, "indexer_score", il);
    auto * indices = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
    cb(indices, "indexer_top_k", il);
    return build_top_k_mask(mask, indices, il);
}

ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t t = ubatch.n_seq_tokens;
    const int64_t s = ubatch.n_seqs;
    const int64_t channels = h*(d + r*(d + v));
    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    // Vortiax (2026-12-24), VX_NEMOCHONK_CONV_STEP, bits (default 7): 1 = in decode, the concats, the conv, its state and the
    //   zero padding of q and v in one op, and q and k normalized together (10 kernels -> 2, same values); 2 = the six
    //   products of x one after the other, so that they run at the same time; 4 = the output without its copy
    const char * cse = std::getenv("VX_NEMOCHONK_CONV_STEP");
    const int    csm = cse == nullptr ? 7 : atoi(cse);
    auto * pq = build_lora_mm(l.wq, x);
    auto * pk = build_lora_mm(l.wk, x);
    auto * pv = build_lora_mm(l.wv, x);
    auto * pb = build_lora_mm(l.ssm_beta, x);
    auto * pa = build_lora_mm(l.ssm_alpha, x);
    auto * pg = build_lora_mm(l.wg, x);
    if (n_tokens <= 4) {
        for (auto * p : { pq, pk, pv }) { if (csm & 3) { ggml_build_forward_expand(gf, p); } }
        for (auto * p : { pb, pa, pg }) { if (csm & 2) { ggml_build_forward_expand(gf, p); } }
    }
    ggml_tensor * step = (csm & 1) && n_tokens <= 4 ? build_delta_conv_step(inp, inp->mctx->get_r_l(il), pq, pk, pv, l.ssm_conv1d, d, h, r) : nullptr;
    ggml_tensor * q = nullptr, * k = nullptr, * value = nullptr;
    if (step != nullptr) {
        const size_t nb1 = d*sizeof(float), nb2 = h*nb1, sec = r*n_tokens*nb2;
        auto * qk = build_gdn_l2_norm(ctx0, ggml_view_3d(ctx0, step, d, h, 2*r*n_tokens, nb1, nb2, 0), 1e-6f);
        q     = ggml_view_3d(ctx0, qk,   d, h, r*n_tokens, nb1, nb2, 0);
        k     = ggml_view_3d(ctx0, qk,   d, h, r*n_tokens, nb1, nb2, sec);
        value = ggml_view_3d(ctx0, step, d, h, r*n_tokens, nb1, nb2, 2*sec);
    } else {
        auto * qkv = ggml_concat(ctx0, pq, pk, 0);
        qkv = ggml_concat(ctx0, qkv, pv, 0);
        qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);
        auto * conv  = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, channels, il);
        auto * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));

        auto part = [&](int64_t offset, int64_t width, int64_t steps) {
            return ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens,
                    width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
        };
        q     = build_gdn_l2_norm(ctx0, part(0,   d, 1), 1e-6f);
        k     = build_gdn_l2_norm(ctx0, part(h*d, d, r), 1e-6f);
        value = part(h*d*(1 + r), v, r);
        // decay on the first update, read on the last one; the delta-net kernel expects a square state
        q     = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
        value = ggml_pad(ctx0, value, d - v, 0, 0, 0);
    }
    auto * beta = ggml_sigmoid(ctx0, pb);
    auto * g = ggml_softplus(ctx0, ggml_add(ctx0, pa, l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }

    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);

    auto * states = inp->mctx->get_s_l(il);
    auto * state = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, v, h, s);
    auto * out = build_recurrent_attn(inp, states,
            ggml_reshape_4d(ctx0, q,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, value, d, h, t*r, s),
            ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
            ggml_reshape_4d(ctx0, beta,  1, h, t*r, s), state, il);
    // Vortiax (2026-12-26): VX_NEMOCHONK_GDN_FAST=1 passes active value dim v (64 of 128) and Householder rank r (3)
    //   to Metal GATED_DELTA_NET: skips the 50% identically-zero state rows and the 2/3 zero-g / zero-q Householder steps
    //   (bit-identical output, half the TGs and state traffic).
    const char * gdn_fast_env = std::getenv("VX_NEMOCHONK_GDN_FAST");
    if (gdn_fast_env != nullptr && atoi(gdn_fast_env) != 0 &&
            out->view_src != nullptr && out->view_src->op == GGML_OP_GATED_DELTA_NET) {
        out->view_src->op_params[3] = (int32_t) v;
        out->view_src->op_params[4] = (int32_t) r;
    }
    out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
    if ((csm & 4) && n_tokens <= 4) {
        // the same products by heads: no copy of the output, and the norm with its weights in one kernel
        out = ggml_mul(ctx0, out, ggml_silu(ctx0, ggml_reshape_3d(ctx0, pg, v, h, n_tokens)));
        out = ggml_rms_norm(ctx0, out, hparams.f_norm_rms_eps);
        out = ggml_mul(ctx0, out, ggml_reshape_2d(ctx0, l.ssm_norm, v, h));
        return build_lora_mm(l.wo, ggml_reshape_2d(ctx0, out, v*h, n_tokens));
    }
    out = ggml_cont_2d(ctx0, out, v*h, n_tokens);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, pg));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
    return build_lora_mm(l.wo, out);
}
