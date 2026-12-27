#include "ggml-metal-fusion.h"

#include "ggml-metal-common.h"
#include "ggml-metal-device.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

// derive the non-empty op sequence from the raw `ops_all` sequence
static std::vector<ggml_op> ggml_metal_fusion_filter_ops(const std::vector<ggml_op> & ops_all) {
    std::vector<ggml_op> ops;

    for (ggml_op op : ops_all) {
        if (!ggml_op_is_empty(op)) {
            ops.push_back(op);
        }
    }

    return ops;
}

struct ggml_metal_fusion {
    ggml_metal_fusion_id id;

    std::vector<ggml_op> ops;     // non-empty op sequence, derived from ops_all
    std::vector<ggml_op> ops_all; // full raw op sequence (may include empty RESHAPE/VIEW nodes)
    std::vector<int>     outs;    // additional fused output nodes, relative to ops

    // if unsafe: the generic chain/shape + ggml_can_fuse_subgraph checks are skipped and the
    // check callback below is the sole validator (used for patterns that are not elision chains,
    // e.g. the gdn + cache-cpy write-through fusion)
    bool unsafe;

    // extra backend constraints on top of ggml_can_fuse_subgraph
    // nodes[j] is the j-th node of the pattern; node_idxs[idx + j] is its raw graph index
    bool (*check)(const struct ggml_metal_fusion   * fusion,
                  const struct ggml_tensor * const * nodes,
                  const struct ggml_cgraph         * gf,
                  const int                        * node_idxs,
                        int                          idx,
                        ggml_metal_fusion_mode       mode);

    ggml_metal_fusion(
            ggml_metal_fusion_id id,
            const std::vector<ggml_op> & ops_all,
            const std::vector<int> & outs,
            bool unsafe,
            bool (*check)(const struct ggml_metal_fusion   * fusion,
                          const struct ggml_tensor * const * nodes,
                          const struct ggml_cgraph         * gf,
                          const int                        * node_idxs,
                                int                          idx,
                                ggml_metal_fusion_mode       mode))
        : id(id),
          ops(ggml_metal_fusion_filter_ops(ops_all)),
          ops_all(ops_all),
          outs(outs),
          unsafe(unsafe),
          check(check) {
    }
};

ggml_metal_fusion_id ggml_metal_fusion_get_id(const ggml_metal_fusion * fusion) {
    return fusion->id;
}

// ---- helpers -------------------------------------------------------------

// true if two tensors live in the same Metal buffer (in STRUCTURAL mode, only checks the backend buffer)
static bool ggml_metal_fusion_same_buffer(const ggml_tensor * a, const ggml_tensor * b, ggml_metal_fusion_mode mode) {
    if (!a || !b) {
        return false;
    }

    ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    // GGML_METAL_ADD_CHAIN_OLD=1 (diagnostic, 2026-11-30): the rule before upstream 115deee8e (STRUCTURAL did not check the
    //   buffer, FULL compared the Metal buffers only)
    static const bool add_chain_old = [] { const char * v = getenv("GGML_METAL_ADD_CHAIN_OLD"); return v && atoi(v) != 0; }();
    if (add_chain_old) {
        if (mode == GGML_METAL_FUSION_STRUCTURAL) {
            return true;
        }
    } else {
        if (ba != bb) {
            return false;
        }

        if (mode == GGML_METAL_FUSION_STRUCTURAL) {
            return true;
        }
    }

    ggml_metal_buffer_t ca = (ggml_metal_buffer_t) ba->context;
    ggml_metal_buffer_t cb = (ggml_metal_buffer_t) bb->context;

    return ggml_metal_buffer_get_id(ca, a).metal == ggml_metal_buffer_get_id(cb, b).metal;
}

// true if the memory of two tensors overlaps in the same Metal buffer
static bool ggml_metal_fusion_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    const ggml_metal_buffer_id bid_a = ggml_metal_buffer_get_id((ggml_metal_buffer_t) ba->context, a);
    const ggml_metal_buffer_id bid_b = ggml_metal_buffer_get_id((ggml_metal_buffer_t) bb->context, b);

    if (bid_a.metal == nullptr || bid_a.metal != bid_b.metal) {
        return false;
    }

    return bid_a.offs <= bid_b.offs
        ? bid_b.offs - bid_a.offs < ggml_nbytes(a)
        : bid_a.offs - bid_b.offs < ggml_nbytes(b);
}

// ---- pattern checks ------------------------------------------------------

// NORM/RMS_NORM + MUL + ADD: the weight/bias of each fused step must match the norm input
// width, be contiguous rows, and the fused outputs must stay F32
static bool ggml_metal_fusion_check_norm(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);

    GGML_ASSERT(fusion->ops.size() >= 2);

    // the fused kernel stores only the last node; each elided intermediate must be consumed
    // exactly once, else a second use (e.g. mul(a, a)) reads a buffer that is never written
    const int n_ops = (int) fusion->ops.size();
    for (int j = 0; j < n_ops - 1; j++) {
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }

    if (fusion->id == GGML_METAL_FUSION_NORM_SCALE) {
        GGML_ASSERT(fusion->ops.size() == 2);

        const ggml_tensor * scale = nodes[1];
        if (scale->op != GGML_OP_SCALE || scale->src[0] != nodes[0] || scale->src[1] ||
            scale->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    for (int j = 1; j < n_ops; j++) {
        // MUL/ADD are commutative, the previous node can be either operand
        const ggml_tensor * src = nodes[j]->src[0] == nodes[j - 1] ? nodes[j]->src[1] : nodes[j]->src[0];

        // the weight/bias must have the same row width as the norm input
        if (src->ne[0] != nodes[0]->ne[0]) {
            return false;
        }

        if (!ggml_is_contiguous_rows(src)) {
            return false;
        }

        if (nodes[j]->type != GGML_TYPE_F32) {
            return false;
        }
    }

    return true;
}

// SSM_CONV + UNARY (silu)
static bool ggml_metal_fusion_check_ssm_conv_silu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(mode);

    const ggml_tensor * conv = nodes[0];
    const ggml_tensor * un   = nodes[1];

    if (conv->op != GGML_OP_SSM_CONV || un->op != GGML_OP_UNARY || un->src[0] != conv || un->src[1]) {
        return false;
    }

    if (ggml_get_unary_op(un) != GGML_UNARY_OP_SILU) {
        return false;
    }

    if (conv->type != GGML_TYPE_F32 || un->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(un)) {
        return false;
    }

    return true;
}

// ADD x N: each ADD reads the previous ADD as src0, and all addends must share layout and buffer
static bool ggml_metal_fusion_check_add_chain(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_ASSERT(fusion->ops.size() >= 2);

    for (int j = 1; j < (int) fusion->ops.size(); j++) {
        if (nodes[j]->src[0] != nodes[j - 1]) {
            return false;
        }

        if (!ggml_are_same_layout(nodes[j]->src[1], nodes[j - 1]->src[1])) {
            return false;
        }

        if (!ggml_metal_fusion_same_buffer(nodes[j]->src[1], nodes[0]->src[1], mode)) {
            return false;
        }
    }

    return true;
}

// GATED_DELTA_NET + CPY: the trailing cpy scatters the gdn state snapshots into the recurrent
// cache, so the gdn kernel writes them straight to the cache and the cpy is elided.
// mirrors ggml_metal_op_can_fuse_gdn_cache (PR #25788). the gdn output has other consumers (the
// attn scores view), so unlike the other patterns this is not an elision chain: the structural
// checks live entirely in this callback (unsafe = true).
static bool ggml_metal_fusion_check_gdn_cache(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * gdn = nodes[0];
    const ggml_tensor * cpy = nodes[1];

    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->type != GGML_TYPE_F32 || (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    if (cpy->op != GGML_OP_CPY || (cpy->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    const int64_t S_v      = gdn->src[2]->ne[0];
    const int64_t S_v_st   = gdn->src[5]->ne[1];
    const int64_t H        = gdn->src[2]->ne[1];
    const int64_t n_tokens = gdn->src[2]->ne[2];
    const int64_t n_seqs   = gdn->src[2]->ne[3];
    const int64_t K        = ggml_get_op_params_i32(gdn, 0);
    const size_t  tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    const int64_t D         = S_v * S_v_st * H;
    const int64_t n_written = std::min<int64_t>(n_tokens, K);

    const ggml_tensor * src = cpy->src[0]; // gdn snapshot tail view
    const ggml_tensor * dst = cpy->src[1]; // cache view

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn ||
        src->view_offs != tail_off || !ggml_is_contiguous(src)) {
        return false;
    }

    const int64_t expected_ne[GGML_MAX_DIMS] = { D, n_seqs, n_written, 1 };
    if (dst->type != GGML_TYPE_F32 ||
        !std::equal(expected_ne, expected_ne + GGML_MAX_DIMS, dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) ||
        dst->nb[1] != ggml_row_size(GGML_TYPE_F32, D)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        // the cache must be allocated so the kernel can write straight to its buffer
        if (dst->data == nullptr) {
            return false;
        }
    }

    return true;
}

// MUL + SIN + SQR + MUL + ADD (snake activation)
static bool ggml_metal_fusion_check_snake(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * mul0     = nodes[0];
    const ggml_tensor * sin_node = nodes[1];
    const ggml_tensor * sqr      = nodes[2];
    const ggml_tensor * mul1     = nodes[3];
    const ggml_tensor * add      = nodes[4];

    // x carries the full activation shape, a is the broadcast operand
    const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
    const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

    // mul1 reads sqr and inv_b in either operand order
    const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

    // closure check: the trailing add reads the same x as the leading mul
    const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

    // x is in the supported whitelist and every chain intermediate shares x's type.
    // a and inv_b bind as device const float * in the kernel, so they stay F32.
    const bool types_ok =
        (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
        (a->type    == GGML_TYPE_F32) && (inv_b->type    == GGML_TYPE_F32) &&
        (mul0->type == x->type)       && (sin_node->type == x->type) &&
        (sqr->type  == x->type)       && (mul1->type     == x->type) &&
        (add->type  == x->type);

    // a / inv_b collapse to [1, C, 1, 1], x and add stay 2D
    const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];
    const bool dim_ok =
        (x->ne[2]     == 1) && (x->ne[3]     == 1) &&
        (add->ne[2]   == 1) && (add->ne[3]   == 1) &&
        (a->ne[2]     == 1) && (a->ne[3]     == 1) &&
        (inv_b->ne[2] == 1) && (inv_b->ne[3] == 1);

    // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
    const bool contig_ok =
        ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
        ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

    return types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x;
}

#define GGML_METAL_TOPK_MOE_MAX_EXPERTS 1024

static const std::vector<ggml_op> ops_topk_moe = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_norm = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_norm_bias = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale_bias = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sp = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sp_scale = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_scale = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_bias = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_scale_bias = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sig = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sig_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_scale_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static bool ggml_metal_fusion_check_topk_moe(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_ASSERT(fusion->ops.size() >= 3);
    GGML_UNUSED(nodes);

    const int n_ops = (int) fusion->ops.size();

    bool with_norm = false;
    for (int j = 0; j < n_ops; ++j) {
        with_norm |= fusion->ops[j] == GGML_OP_SUM_ROWS;
    }
    const bool with_scale = fusion->ops[n_ops - 1] == GGML_OP_SCALE;

    // the fusion table operates on the non-empty node sequence; the raw graph also
    // contains the RESHAPE/VIEW nodes that the fused kernel elides.
    const std::vector<ggml_op> & ops_all = fusion->ops_all;

    const int raw_start = node_idxs[idx];
    int       raw_end   = node_idxs[idx + n_ops - 1];

    // the norm variant ends with a RESHAPE that the non-empty sequence filters out;
    // include it so the output use-count check sees the real final routing tensor
    if (with_norm && !with_scale) {
        if (raw_end + 1 >= gf->n_nodes) {
            return false;
        }
        const ggml_tensor * trailing_reshape = gf->nodes[raw_end + 1];
        if (trailing_reshape->op != GGML_OP_RESHAPE || trailing_reshape->src[0] != gf->nodes[raw_end]) {
            return false;
        }
        raw_end++;
    }

    const int raw_count = raw_end - raw_start + 1;
    if (raw_count != (int) ops_all.size()) {
        return false;
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * first = gf->nodes[raw_start];
    const ggml_tensor * out   = gf->nodes[raw_end];

    // the unary chains start at the sigmoid or the softplus node and rank biased scores
    const bool with_unary = first->op == GGML_OP_UNARY;
    const bool with_sp    = with_unary && ggml_get_unary_op(first) == GGML_UNARY_OP_SOFTPLUS;
    const bool with_sig   = with_unary && ggml_get_unary_op(first) == GGML_UNARY_OP_SIGMOID;

    if (with_unary && !with_sp && !with_sig) {
        return false;
    }

    const ggml_tensor * probs;          // the scoring output
    const ggml_tensor * scores;         // the node the argsort ranks (adds the bias for the unary chains)
    const ggml_tensor * probs_reshaped;
    const ggml_tensor * argsort;
    const ggml_tensor * ids;
    const ggml_tensor * get_rows;
    const ggml_tensor * logits = first->src[0];
    int ids_off;

    if (with_unary) {
        // the softplus chains add a SQRT node, the sigmoid chains start at the sigmoid node
        const int base = with_sp ? 1 : 0;

        probs          = gf->nodes[raw_start + base + 0];
        probs_reshaped = gf->nodes[raw_start + base + 1];
        scores         = gf->nodes[raw_start + base + 2];
        argsort        = gf->nodes[raw_start + base + 3];
        ids            = gf->nodes[raw_start + base + 4];
        get_rows       = gf->nodes[raw_start + base + 5];
        ids_off        = base + 4;

        // kolibri1: the bias goes on the raw logits (selection = logits + bias, weights = sigmoid(logits)); the kernel runs it
        //   as gating 3 (ggml_metal_op_topk_moe). GGML_METAL_TOPK_MOE_RAW_BIAS=0 leaves that graph unfused
        static const bool raw_bias_ok = [] { const char * v = getenv("GGML_METAL_TOPK_MOE_RAW_BIAS"); return v == nullptr || atoi(v) != 0; }();
        const bool raw_bias = with_sig && raw_bias_ok && scores->op == GGML_OP_ADD && scores->src[0] == logits;
        if (scores->op != GGML_OP_ADD || (scores->src[0] != probs && !raw_bias) ||
            (with_sp && (probs->op != GGML_OP_SQRT || probs->src[0] != first))) {
            return false;
        }

        // the selection bias is a per-expert vector shared by all rows
        const ggml_tensor * bias = scores->src[1];
        if (bias->type != GGML_TYPE_F32 || scores->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) ||
            bias->ne[0] != probs->ne[0] || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1) {
            return false;
        }
    } else {
        probs          = first;
        scores         = first;
        probs_reshaped = gf->nodes[raw_start + 1];
        argsort        = gf->nodes[raw_start + 2];
        ids            = gf->nodes[raw_start + 3];
        get_rows       = gf->nodes[raw_start + 4];
        ids_off        = 3;

        // the fused kernel implements plain softmax only
        float scale    = 1.0f;
        float max_bias = 0.0f;
        memcpy(&scale,    ((const int32_t *) first->op_params) + 0, sizeof(scale));
        memcpy(&max_bias, ((const int32_t *) first->op_params) + 1, sizeof(max_bias));
        if (scale != 1.0f || max_bias != 0.0f || first->src[1] || first->src[2]) {
            return false;
        }
    }

    if (logits->type != GGML_TYPE_F32 || probs->type != GGML_TYPE_F32 ||
        out->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }

    const int64_t n_expert      = logits->ne[0];
    const int64_t n_tokens      = logits->ne[1];
    const int64_t n_expert_used = ids->ne[0];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_expert <= 0 || n_expert_used <= 0 || n_expert_used > n_expert ||
        n_expert > GGML_METAL_TOPK_MOE_MAX_EXPERTS || n_expert_used > GGML_METAL_TOPK_MOE_MAX_EXPERTS) {
        return false;
    }

    if (logits->ne[2] != 1 || logits->ne[3] != 1 ||
        ids->ne[1] != n_tokens || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        out->ne[0] != 1 || out->ne[1] != n_expert_used || out->ne[2] != n_tokens || out->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(logits) || !ggml_is_contiguous(out) ||
        ids->nb[0] != ggml_type_size(GGML_TYPE_I32) ||
        ids->nb[1] != ggml_type_size(GGML_TYPE_I32) * n_expert) {
        return false;
    }

    // the top-k gathers the unbiased scores, the argsort ranks the biased ones
    if (probs_reshaped->src[0] != probs || argsort->src[0] != scores ||
        ids->src[0] != argsort || get_rows->src[0] != probs_reshaped || get_rows->src[1] != ids) {
        return false;
    }

    if (with_norm) {
        const int norm_off = with_unary ? 6 + (with_sp ? 1 : 0) : 5;

        const ggml_tensor * weights_reshaped = gf->nodes[raw_start + norm_off + 0];
        const ggml_tensor * sum_rows         = gf->nodes[raw_start + norm_off + 1];
        const ggml_tensor * denom            = gf->nodes[raw_start + norm_off + 2];
        const ggml_tensor * div              = gf->nodes[raw_start + norm_off + 3];
        const ggml_tensor * out_reshaped     = gf->nodes[raw_start + norm_off + 4];

        if (weights_reshaped->src[0] != get_rows || sum_rows->src[0] != weights_reshaped ||
            denom->src[0] != sum_rows || div->src[0] != weights_reshaped || div->src[1] != denom ||
            out_reshaped->src[0] != div) {
            return false;
        }

        // the kernel applies the sum adjustment as a lower clamp or an additive bias, never a scale
        if (denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) != 1.0f) {
            return false;
        }

        if (with_scale && out->src[0] != out_reshaped) {
            return false;
        }
    } else if (with_scale && out->src[0] != get_rows) {
        return false;
    }

    const int outputs[2] = { raw_start + ids_off, raw_end };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!logits->data || !out->data || !ids->data) {
            return false;
        }
    }

    return true;
}

// MoE routing with sigmoid scores and a per-expert selection bias (lfm2moe; DeepSeek V3 without
//   groups): probs = sigmoid(logits), top-k of probs + bias, weights = probs of the chosen experts normalized by their sum.
//   The unfused graph runs 8 kernels per layer for this. Only 4 experts per token: the sum of the weights then reproduces
//   SUM_ROWS exactly (one float4, sum()); the kernel repeats every other step with the same operations (same text).
static const std::vector<ggml_op> ops_fused_topk_sigmoid = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};

static bool ggml_metal_fusion_check_fused_topk_sigmoid(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(nodes);
    // GGML_METAL_FUSED_TOPK_SIGMOID=0 turns off only this fusion (read on every check, for A/B between graphs)
    const char * ts = getenv("GGML_METAL_FUSED_TOPK_SIGMOID");
    if (!ggml_metal_extra_fusion_enabled() || (ts != nullptr && atoi(ts) == 0)) {
        return false;
    }
    const std::vector<ggml_op> & ops_all = fusion->ops_all;
    const int n_ops     = (int) fusion->ops.size();
    const int raw_start = node_idxs[idx];
    // the pattern ends with a RESHAPE that the non-empty sequence filters out: include it (the real routing output)
    int raw_end = node_idxs[idx + n_ops - 1];
    if (raw_end + 1 >= gf->n_nodes) {
        return false;
    }
    raw_end++;
    const int raw_count = raw_end - raw_start + 1;
    if (raw_count != (int) ops_all.size()) {
        return false;
    }
    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i]->op != ops_all[i]) {
            return false;
        }
    }
    const ggml_tensor * sig      = gf->nodes[raw_start + 0];
    const ggml_tensor * probs_r  = gf->nodes[raw_start + 1];
    const ggml_tensor * biased   = gf->nodes[raw_start + 2];
    const ggml_tensor * argsort  = gf->nodes[raw_start + 3];
    const ggml_tensor * ids      = gf->nodes[raw_start + 4];
    const ggml_tensor * get_rows = gf->nodes[raw_start + 5];
    const ggml_tensor * w_r      = gf->nodes[raw_start + 6];
    const ggml_tensor * sum_rows = gf->nodes[raw_start + 7];
    const ggml_tensor * clamp    = gf->nodes[raw_start + 8];
    const ggml_tensor * div      = gf->nodes[raw_start + 9];
    const ggml_tensor * out      = gf->nodes[raw_start + 10];
    const ggml_tensor * logits   = sig->src[0];
    if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID) {
        return false;
    }
    // biased = sigmoid + bias (either operand order), the bias a single contiguous row of n_expert
    const ggml_tensor * bias = biased->src[0] == sig ? biased->src[1] : (biased->src[1] == sig ? biased->src[0] : nullptr);
    if (bias == nullptr || bias == sig) {
        return false;
    }
    const int64_t n_expert      = logits->ne[0];
    const int64_t n_tokens      = logits->ne[1];
    const int64_t n_expert_used = ids->ne[0];
    if (n_expert_used != 4 || n_expert % 4 != 0 || n_expert > GGML_METAL_TOPK_MOE_MAX_EXPERTS) {
        return false;
    }
    if (logits->type != GGML_TYPE_F32 || sig->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
        biased->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (!ggml_is_contiguous(logits) || !ggml_is_contiguous(sig) || !ggml_is_contiguous(bias) || ggml_nelements(bias) != n_expert ||
        logits->ne[2] != 1 || logits->ne[3] != 1 || !ggml_are_same_shape(sig, logits) || !ggml_are_same_shape(biased, logits)) {
        return false;
    }
    if (ids->ne[1] != n_tokens || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        ids->nb[0] != sizeof(int32_t) || ids->nb[1] != sizeof(int32_t) * n_expert ||
        out->ne[0] != 1 || out->ne[1] != n_expert_used || out->ne[2] != n_tokens || out->ne[3] != 1 || !ggml_is_contiguous(out)) {
        return false;
    }
    if (probs_r->src[0] != sig || argsort->src[0] != biased || ids->src[0] != argsort ||
        get_rows->src[0] != probs_r || get_rows->src[1] != ids || w_r->src[0] != get_rows || sum_rows->src[0] != w_r ||
        clamp->src[0] != sum_rows || div->src[0] != w_r || div->src[1] != clamp || out->src[0] != div) {
        return false;
    }
    // descending sort (the experts with the highest scores)
    if (ggml_get_op_params_i32(argsort, 0) != GGML_SORT_ORDER_DESC) {
        return false;
    }
    const int outputs[2] = { raw_start + 4, raw_end };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 2)) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        if (!logits->data || !bias->data || !out->data || !ids->data) {
            return false;
        }
        // rows are handled by different threadgroups: the outputs must not overlap what any row reads (see #30795)
        if (ggml_metal_fusion_overlap(out, logits) || ggml_metal_fusion_overlap(logits, out) ||
            ggml_metal_fusion_overlap(ids, logits)  || ggml_metal_fusion_overlap(logits, ids) ||
            ggml_metal_fusion_overlap(out, bias)    || ggml_metal_fusion_overlap(ids, bias)) {
            return false;
        }
    }
    return true;
}

#define GGML_METAL_MOE_REDUCE_MAX_EXPERTS 10

struct ggml_metal_moe_reduce_match {
    const ggml_tensor * experts;
    const ggml_tensor * weights;
    const ggml_tensor * dst;
    int node_count;
};

static bool ggml_metal_fusion_match_moe_reduce(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops_all,
        ggml_metal_moe_reduce_match * match) {
    if (match == nullptr || node_idx < 0 || node_idx + (int) ops_all.size() > gf->n_nodes) {
        return false;
    }

    const ggml_tensor * mul = gf->nodes[node_idx];
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32) {
        return false;
    }

    // MUL, then one VIEW per expert, then one ADD per additional expert
    const int raw_count     = (int) ops_all.size();
    const int n_expert_used = raw_count / 2;

    if (n_expert_used < 2 || n_expert_used > GGML_METAL_MOE_REDUCE_MAX_EXPERTS ||
        raw_count != 2 * n_expert_used) {
        return false;
    }

    int n_views = 0;
    while (node_idx + 1 + n_views < gf->n_nodes &&
           gf->nodes[node_idx + 1 + n_views]->op == GGML_OP_VIEW) {
        n_views++;
    }

    if (n_views != n_expert_used) {
        return false;
    }

    for (int i = n_expert_used + 1; i < raw_count; ++i) {
        if (gf->nodes[node_idx + i]->op != GGML_OP_ADD) {
            return false;
        }
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = node_idx + i;
        if (gf->nodes[node_idx + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * experts = mul->src[0];
    const ggml_tensor * weights = mul->src[1];
    const ggml_tensor * dst     = gf->nodes[node_idx + raw_count - 1];

    if (experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t n_embd   = experts->ne[0];
    const int64_t n_tokens = experts->ne[2];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_embd <= 0 || experts->ne[1] != n_expert_used || experts->ne[3] != 1 ||
        weights->ne[0] != 1 || weights->ne[1] != n_expert_used || weights->ne[2] != n_tokens || weights->ne[3] != 1 ||
        dst->ne[0] != n_embd || dst->ne[1] != n_tokens || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(experts) || !ggml_is_contiguous(weights) || !ggml_is_contiguous(dst)) {
        return false;
    }

    for (int i = 1; i <= n_expert_used; ++i) {
        const ggml_tensor * view = gf->nodes[node_idx + i];
        if (view->view_src != mul || view->src[0] != mul ||
            view->view_offs != (size_t) (i - 1) * mul->nb[1] ||
            view->ne[0] != n_embd || view->ne[1] != n_tokens ||
            view->nb[1] != mul->nb[2]) {
            return false;
        }
    }

    const ggml_tensor * prev_add = nullptr;
    for (int j = 1; j < n_expert_used; ++j) {
        const ggml_tensor * add = gf->nodes[node_idx + n_expert_used + j];
        const ggml_tensor * rhs = gf->nodes[node_idx + j + 1];
        const ggml_tensor * lhs = j == 1 ? gf->nodes[node_idx + 1] : prev_add;
        if (add->src[0] != lhs || add->src[1] != rhs) {
            return false;
        }
        prev_add = add;
    }

    const int outputs[1] = { node_idx + raw_count - 1 };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 1)) {
        return false;
    }

    match->experts    = experts;
    match->weights    = weights;
    match->dst        = dst;
    match->node_count = raw_count;
    return true;
}

static bool ggml_metal_fusion_check_moe_reduce(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(nodes);

    ggml_metal_moe_reduce_match match;
    if (!ggml_metal_fusion_match_moe_reduce(gf, node_idxs[idx], fusion->ops_all, &match)) {
        return false;
    }

    if ((int) fusion->ops.size() != match.experts->ne[1]) {
        return false;
    }

    const int raw_end = node_idxs[idx] + match.node_count - 1;
    if (node_idxs[idx + (int) fusion->ops.size() - 1] != raw_end) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!match.experts->data || !match.weights->data || !match.dst->data) {
            return false;
        }

        // the fused kernel reads experts and weights while writing dst, so dst must not overlap either input
        if (ggml_metal_fusion_overlap(match.dst, match.experts) || ggml_metal_fusion_overlap(match.dst, match.weights)) {
            return false;
        }
    }

    return true;
}

// true if t is or views a tensor in a buffer marked as weights, such as a bias; the model loader marks its buffers before
// any graph is optimized, and tensors in unmarked or not yet allocated buffers count as non-weights in both phases
static bool ggml_metal_tensor_is_weight(const struct ggml_tensor * t) {
    const ggml_tensor * base = t->view_src != NULL ? t->view_src : t;

    return base->buffer != NULL && ggml_backend_buffer_get_usage(base->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_operand(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    if (add->op != GGML_OP_ADD || (add->src[0] == mm) == (add->src[1] == mm)) {
        return NULL;
    }

    const ggml_tensor * other = add->src[0] == mm ? add->src[1] : add->src[0];

    const bool ok = other->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && !ggml_metal_tensor_is_weight(other);

    return ok ? other : NULL;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_residual(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    const ggml_tensor * res = ggml_metal_mul_mat_add_operand(mm, add);

    const bool ok = res != NULL && ggml_are_same_shape(res, mm) &&
        ggml_is_contiguous(res) && ggml_is_contiguous(mm) && ggml_is_contiguous(add);

    return ok ? res : NULL;
}

// MUL_MAT + ADD of an f32 non-weight: the reorder packs it without reading row counts, so ubatch sizes share one order;
// the encoder fuses only a same-shape residual in the few-row MMA store, which the sum may overlap only in place
static bool ggml_metal_fusion_check_mul_mat_add(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(fusion);

    const ggml_tensor * mm  = nodes[0];
    const ggml_tensor * add = nodes[1];

    if (ggml_get_src_scale(mm, 0) != nullptr) {
        return false;
    }

    if (ggml_metal_mul_mat_add_operand(mm, add) == nullptr ||
        !ggml_metal_op_mul_mat_may_use_mma(mm)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    const ggml_tensor * res = ggml_metal_mul_mat_add_residual(mm, add);

    if (res == nullptr || !ggml_metal_op_mul_mat_use_mma(mm)) {
        return false;
    }

    return !ggml_metal_fusion_overlap(add, mm->src[0]) && !ggml_metal_fusion_overlap(add, mm->src[1]) &&
        (add->data == res->data || !ggml_metal_fusion_overlap(add, res));
}

// UNARY (sigmoid/silu/softplus) + MUL that reads it as either operand, optionally after an ADD that feeds the
//   unary (ADD + UNARY + MUL). Any broadcast: the kernel indexes each source like ggml_mul. GGML_METAL_EXTRA_FUSION=0 turns
//   it off (read on every check, so it can be switched between graphs for A/B).
bool ggml_metal_extra_fusion_enabled(void) {
    const char * v = getenv("GGML_METAL_EXTRA_FUSION");
    return v == nullptr || atoi(v) != 0;
}

static bool ggml_metal_fusion_check_fused_unary_mul(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);
    if (!ggml_metal_extra_fusion_enabled()) {
        return false;
    }
    const int n = (int) fusion->ops.size();
    const ggml_tensor * add = n == 3 ? nodes[0] : nullptr;
    const ggml_tensor * un  = nodes[n - 2];
    const ggml_tensor * mul = nodes[n - 1];

    if (un->op != GGML_OP_UNARY || mul->op != GGML_OP_MUL) {
        return false;
    }
    const ggml_unary_op uop = ggml_get_unary_op(un);
    if (uop != GGML_UNARY_OP_SIGMOID && uop != GGML_UNARY_OP_SILU && uop != GGML_UNARY_OP_SOFTPLUS) {
        return false;
    }
    if ((mul->src[0] == un) == (mul->src[1] == un)) {
        return false;
    }
    const ggml_tensor * x = mul->src[0] == un ? mul->src[1] : mul->src[0];
    if (un->type != GGML_TYPE_F32 || un->src[0]->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(un->src[0]) || !ggml_is_contiguous_rows(x) ||
        !ggml_is_contiguous(mul) || !ggml_are_same_shape(un, un->src[0])) {
        return false;
    }
    if (add) {
        if (add->op != GGML_OP_ADD || un->src[0] != add || add->type != GGML_TYPE_F32 ||
            add->src[0]->type != GGML_TYPE_F32 || add->src[1]->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous_rows(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]) ||
            !ggml_are_same_shape(add, add->src[0])) {
            return false;
        }
    }
    // the intermediates have no other consumers and are not graph outputs
    const int outputs[1] = { node_idxs[idx + n - 1] };
    return ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n, fusion->ops.data(), outputs, 1);
}

// ADD (one or two, chained) + RMS_NORM + MUL by a weight row. The last sum is also a fused output (the residual,
//   read by later nodes); the first of two is elided. Same shape and layout for every addend and the sum, rows of 4k floats.
static bool ggml_metal_fusion_check_fused_add_norm(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);
    if (!ggml_metal_extra_fusion_enabled()) {
        return false;
    }
    const int n  = (int) fusion->ops.size();
    const int na = n - 2;
    const ggml_tensor * last = nodes[na - 1];
    const ggml_tensor * norm = nodes[n - 2];
    const ggml_tensor * mul  = nodes[n - 1];

    for (int j = 0; j < na; j++) {
        const ggml_tensor * add = nodes[j];
        if (add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) ||
            !ggml_are_same_layout(add, add->src[0]) || !ggml_are_same_layout(add, add->src[1]) ||
            add->src[0]->type != GGML_TYPE_F32 || add->src[1]->type != GGML_TYPE_F32) {
            return false;
        }
        if (j > 0 && add->src[0] != nodes[j - 1] && add->src[1] != nodes[j - 1]) {
            return false;
        }
    }
    if (norm->op != GGML_OP_RMS_NORM || norm->src[0] != last || norm->type != GGML_TYPE_F32 || last->ne[0] % 4 != 0 ||
        !ggml_are_same_layout(norm, last)) {
        return false;
    }
    if (mul->op != GGML_OP_MUL || mul->src[0] != norm || mul->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->src[1]->ne[0] != norm->ne[0] || !ggml_is_contiguous_rows(mul->src[1]) || !ggml_are_same_layout(mul, norm)) {
        return false;
    }
    const int outputs[2] = { node_idxs[idx + n - 1], node_idxs[idx + na - 1] };
    return ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n, fusion->ops.data(), outputs, 2);
}

// ---- patterns ------------------------------------------------------------

static const std::vector<ggml_op> ops_norm_mul         = { GGML_OP_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_norm_mul_add     = { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_norm_scale       = { GGML_OP_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_rms_norm_mul     = { GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_rms_norm_mul_add = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_rms_norm_scale   = { GGML_OP_RMS_NORM, GGML_OP_SCALE };

static const std::vector<ggml_op> ops_add_2 = { GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_3 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_4 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_5 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_6 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_7 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_snake = { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD };

static const std::vector<ggml_op> ops_gdn_cache = { GGML_OP_GATED_DELTA_NET, GGML_OP_CPY };

static const std::vector<ggml_op> ops_ssm_conv_silu = { GGML_OP_SSM_CONV, GGML_OP_UNARY };

static const std::vector<ggml_op> ops_moe_reduce_2 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_3 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_4 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_5 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_6 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_7 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_8 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};

// more than 8 experts: kernel_moe_reduce_exact_f32_4 (same bits as the separate kernels)
static const std::vector<ggml_op> ops_moe_reduce_10 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};

static const std::vector<ggml_op> ops_moe_reduce_10_norm = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD,
    GGML_OP_RMS_NORM, GGML_OP_MUL
};

// GGML_METAL_FUSED_SMALL: bit mask of the fusions of small ops below, off by default: 1 = squared relu with clamp, 2 = hyper-connection
//   write, 4 = hyper-connection read, 8 = reduction of 10 experts, 16 = sigmoid + bias. Made and measured for NemoChonk, which sets 31;
//   4 also matches in Inkling. Same bits with any mask in both. Read on every check for A/B
static bool ggml_metal_fusion_small_enabled(int bit) {
    const char * v = getenv("GGML_METAL_FUSED_SMALL");
    return v != nullptr && ggml_metal_extra_fusion_enabled() && (atoi(v) & bit) != 0;
}

static bool ggml_metal_fusion_check_sigmoid_add(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const ggml_tensor * un  = nodes[0];
    const ggml_tensor * add = nodes[1];
    if (!ggml_metal_fusion_small_enabled(16) || un->op != GGML_OP_UNARY || ggml_get_unary_op(un) != GGML_UNARY_OP_SIGMOID ||
        add->op != GGML_OP_ADD || add->src[0] != un || add->src[1] == un) {
        return false;
    }
    const ggml_tensor * x = un->src[0];
    const ggml_tensor * b = add->src[1];
    if (x->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(add) || !ggml_is_contiguous(b) || b->ne[0] != x->ne[0] || ggml_nelements(b) != b->ne[0] ||
        ggml_nelements(add) % 128 != 0) { // whole threadgroups
        return false;
    }
    const int outputs[1] = { node_idxs[idx + 1] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 2, fusion->ops.data(), outputs, 1)) {
        return false;
    }
    // element by element: writing over the input is fine only in place
    return mode != GGML_METAL_FUSION_FULL || add->data == x->data || !ggml_metal_fusion_overlap(add, x);
}

static bool ggml_metal_fusion_check_moe_reduce_exact(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    return ggml_metal_fusion_small_enabled(8) && nodes[0]->ne[0] % 4 == 0 &&
        ggml_metal_fusion_check_moe_reduce(fusion, nodes, gf, node_idxs, idx, mode);
}

static bool ggml_metal_fusion_check_moe_reduce_exact_norm(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(nodes);
    if (!ggml_metal_fusion_small_enabled(8)) {
        return false;
    }
    const int raw_start = node_idxs[idx];
    const int raw_count = (int) fusion->ops_all.size();
    if (raw_start + raw_count > gf->n_nodes) {
        return false;
    }
    ggml_metal_moe_reduce_match match;
    if (!ggml_metal_fusion_match_moe_reduce(gf, raw_start, ops_moe_reduce_10, &match)) {
        return false;
    }
    if (match.experts->ne[0] % 4 != 0 || match.experts->ne[0] / 4 > 256) {
        return false;
    }
    const ggml_tensor * norm  = gf->nodes[raw_start + match.node_count];
    const ggml_tensor * mul_w = gf->nodes[raw_start + match.node_count + 1];
    if (norm->op != GGML_OP_RMS_NORM || norm->src[0] != match.dst || norm->type != GGML_TYPE_F32 ||
        !ggml_are_same_layout(norm, match.dst)) {
        return false;
    }
    if (mul_w->op != GGML_OP_MUL || mul_w->src[0] != norm || mul_w->type != GGML_TYPE_F32 ||
        mul_w->src[1]->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul_w->src[1]) ||
        mul_w->src[1]->ne[0] != norm->ne[0] || ggml_nelements(mul_w->src[1]) != norm->ne[0] ||
        !ggml_are_same_layout(mul_w, norm)) {
        return false;
    }
    if (node_idxs[idx + (int) fusion->ops.size() - 1] != raw_start + raw_count - 1) {
        return false;
    }
    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i]->op != fusion->ops_all[i]) {
            return false;
        }
    }
    const int outputs[1] = { raw_start + raw_count - 1 };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, fusion->ops_all.data(), outputs, 1)) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        if (!match.experts->data || !match.weights->data || !mul_w->src[1]->data || !mul_w->data) {
            return false;
        }
        if (ggml_metal_fusion_overlap(mul_w, match.experts) ||
            ggml_metal_fusion_overlap(mul_w, match.weights) ||
            ggml_metal_fusion_overlap(mul_w, mul_w->src[1])) {
            return false;
        }
    }
    return true;
}

static const std::vector<ggml_op> ops_relu_clamp_sqr = {
    GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SQR
};

static const std::vector<ggml_op> ops_mmid_relu_clamp_sqr = {
    GGML_OP_MUL_MAT_ID, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SQR
};

static bool ggml_metal_fusion_check_mmid_relu_clamp_sqr(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    if (!ggml_metal_fusion_small_enabled(1)) {
        return false;
    }
    const ggml_tensor * mmid = nodes[0];
    if (mmid->op != GGML_OP_MUL_MAT_ID || ggml_get_src_scale(mmid, 0) != nullptr || mmid->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_type t0 = mmid->src[0]->type;
    if (t0 != GGML_TYPE_IQ2_XXS && t0 != GGML_TYPE_IQ2_XS && t0 != GGML_TYPE_IQ2_S && t0 != GGML_TYPE_IQ1_S) {
        return false;
    }
    if (mmid->src[1]->type != GGML_TYPE_F32 || mmid->src[2]->type != GGML_TYPE_I32 ||
        ggml_is_transposed(mmid->src[0]) || ggml_is_transposed(mmid->src[1]) ||
        !ggml_is_contiguous_rows(mmid->src[0]) || !ggml_is_contiguous(mmid)) {
        return false;
    }
    const int64_t ne00 = mmid->src[0]->ne[0];
    const int64_t ne20 = mmid->src[2]->ne[0];
    const int64_t ne21 = mmid->src[2]->ne[1];
    const int nb32 = (int) (ne00 / 32);
    if ((ne00 % 256) != 0 || !(nb32 < 32 && (nb32 % 8) == 0) ||
        mmid->src[1]->nb[0] != sizeof(float) || (mmid->src[1]->nb[1] % 16) != 0 || (mmid->src[1]->nb[2] % 16) != 0 ||
        ne21 < 1 || ne21 > 8 || ne20 * ne21 > 128) {
        return false;
    }
    if (ggml_metal_op_mul_mat_id_use_mm(mmid, true)) {
        return false;
    }
    const bool path_ok = (ne21 >= 2 && ggml_metal_mmid_group() >= 1) || (ggml_metal_iq2_fast() >= 1);
    if (!path_ok) {
        return false;
    }
    if (ggml_get_unary_op(nodes[2]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nodes[4]) != GGML_UNARY_OP_RELU) {
        return false;
    }
    for (int i = 1; i < 6; ++i) {
        if (nodes[i]->type != GGML_TYPE_F32 || !ggml_is_contiguous(nodes[i]) || !ggml_are_same_shape(nodes[i], mmid) ||
            nodes[i]->src[0] != nodes[i - 1]) {
            return false;
        }
    }
    const float s0 = ggml_get_op_params_f32(nodes[1], 0);
    const float b0 = ggml_get_op_params_f32(nodes[1], 1);
    const float s1 = ggml_get_op_params_f32(nodes[3], 0);
    const float b1 = ggml_get_op_params_f32(nodes[3], 1);
    if (b0 != 0.0f || b1 != 0.0f || !(s0 > 0.0f) || !(s1 > 0.0f)) {
        return false;
    }
    const int outputs[1] = { node_idxs[idx + 5] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 6, fusion->ops.data(), outputs, 1)) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        const ggml_tensor * dst = nodes[5];
        if (!mmid->data || !dst->data || !mmid->buffer || !dst->buffer || !mmid->src[1]->data) {
            return false;
        }
        if (ggml_metal_fusion_overlap(dst, mmid->src[1]) || ggml_metal_fusion_overlap(dst, mmid->src[2])) {
            return false;
        }
        // dst may alias mmid in-place, but must not overlap mmid's extra grouping scratch tail
        if (mmid->buffer == dst->buffer) {
            const int64_t tail_start = (int64_t) mmid->data + (int64_t) GGML_PAD(ggml_nbytes(mmid), 16);
            const int64_t m_end      = (int64_t) mmid->data + (int64_t) ggml_backend_buft_get_alloc_size(mmid->buffer->buft, mmid);
            const int64_t d_start    = (int64_t) dst->data;
            const int64_t d_end      = d_start + (int64_t) ggml_nbytes(dst);
            if (tail_start < m_end && d_start < m_end && tail_start < d_end) {
                return false;
            }
        }
    }
    return true;
}

static bool ggml_metal_fusion_check_relu_clamp_sqr(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    if (!ggml_metal_fusion_small_enabled(1) ||
        ggml_get_unary_op(nodes[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nodes[3]) != GGML_UNARY_OP_RELU) {
        return false;
    }
    const ggml_tensor * x = nodes[0]->src[0];
    if (x->type != GGML_TYPE_F32 || x->ne[0] % 4 != 0 || !ggml_is_contiguous(x)) {
        return false;
    }
    for (int i = 0; i < 5; ++i) {
        if (nodes[i]->type != GGML_TYPE_F32 || !ggml_is_contiguous(nodes[i]) || !ggml_are_same_shape(nodes[i], x) ||
            nodes[i]->src[0] != (i == 0 ? x : nodes[i - 1])) {
            return false;
        }
    }
    const int outputs[1] = { node_idxs[idx + 4] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 5, fusion->ops.data(), outputs, 1)) {
        return false;
    }
    // element by element: writing over the input is fine only in place
    return mode != GGML_METAL_FUSION_FULL || nodes[4]->data == x->data || !ggml_metal_fusion_overlap(nodes[4], x);
}

// small f32 product as kernel_mul_mv_t_t_short: a [n, r] weights by x [n, N], both contiguous
static bool ggml_metal_fusion_hc_product(const ggml_tensor * mm, int64_t n, int64_t rows) {
    const ggml_tensor * a = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    return mm->op == GGML_OP_MUL_MAT && ggml_get_src_scale(mm, 0) == nullptr &&
        a->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32 &&
        a->ne[0] == n && a->ne[1] == rows && a->ne[2] == 1 && a->ne[3] == 1 &&
        x->ne[0] == n && x->ne[2] == 1 && x->ne[3] == 1 &&
        ggml_is_contiguous(a) && ggml_is_contiguous(x) && ggml_is_contiguous(mm);
}

static const std::vector<ggml_op> ops_hc_mix = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_ADD };

static bool ggml_metal_fusion_check_hc_mix(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    if (!ggml_metal_fusion_small_enabled(2)) {
        return false;
    }
    const ggml_tensor * mm  = nodes[0];
    const ggml_tensor * upd = nodes[1];
    const ggml_tensor * add = nodes[2];
    const int64_t n = mm->src[0]->ne[0];

    if (n < 2 || n > 4 || !ggml_metal_fusion_hc_product(mm, n, n) || !ggml_metal_fusion_hc_product(upd, 1, n) ||
        add->src[0] != mm || add->src[1] != upd || add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) ||
        !ggml_are_same_shape(mm, upd) || !ggml_are_same_shape(add, mm)) {
        return false;
    }
    const int outputs[1] = { node_idxs[idx + 2] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 3, fusion->ops.data(), outputs, 1)) {
        return false;
    }
    if (mode != GGML_METAL_FUSION_FULL) {
        return true;
    }
    // a thread reads one column of the streams and writes the same column
    const ggml_tensor * x = mm->src[1];
    return !ggml_metal_fusion_overlap(add, upd->src[1]) && (add->data == x->data || !ggml_metal_fusion_overlap(add, x));
}

static const std::vector<ggml_op> ops_hc_read = { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_RMS_NORM, GGML_OP_MUL };

static bool ggml_metal_fusion_check_hc_read(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    if (!ggml_metal_fusion_small_enabled(4)) {
        return false;
    }
    const ggml_tensor * mm   = nodes[0];
    const ggml_tensor * norm = nodes[1];
    const ggml_tensor * mul  = nodes[2];
    const ggml_tensor * res  = norm->src[0];
    const int64_t n = mm->src[0]->ne[0];

    if (n < 2 || n > 4 || !ggml_metal_fusion_hc_product(mm, n, 1) ||
        res->op != GGML_OP_RESHAPE || res->src[0] != mm || res->ne[2] != 1 || res->ne[3] != 1 || res->ne[0] % 4 != 0 ||
        !ggml_are_same_shape(norm, res) || norm->type != GGML_TYPE_F32) {
        return false;
    }
    if (mul->src[0] != norm || mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) || !ggml_are_same_shape(mul, norm) ||
        mul->src[1]->type != GGML_TYPE_F32 || ggml_nelements(mul->src[1]) != norm->ne[0] || mul->src[1]->ne[0] != norm->ne[0]) {
        return false;
    }
    // the reshape sits between the product and the norm; none of them has other readers
    int raw[4];
    raw[0] = node_idxs[idx];
    raw[1] = -1;
    for (int i = raw[0] + 1; i < node_idxs[idx + 1]; ++i) {
        if (gf->nodes[i] == res) {
            raw[1] = i;
        }
    }
    raw[2] = node_idxs[idx + 1];
    raw[3] = node_idxs[idx + 2];
    const int outputs[1] = { raw[3] };
    if (raw[1] < 0 || !ggml_can_fuse_subgraph_ext(gf, raw, 4, fusion->ops_all.data(), outputs, 1)) {
        return false;
    }
    return mode != GGML_METAL_FUSION_FULL || !ggml_metal_fusion_overlap(mul, mm->src[1]);
}

static const std::vector<ggml_op> ops_mul_mat_add = { GGML_OP_MUL_MAT, GGML_OP_ADD };

// max-abs rescale of the expert down input (build_amax_src1_f16): x / 2^clamp(ceil(log2(max|x| / 1024)), 0, 127) per row,
//   and the factor itself (read again after the down projection). 10 kernels per MoE layer in one.
//   GGML_METAL_FUSED_AMAX=0 turns off only this fusion (read on every check, for A/B)
static const std::vector<ggml_op> ops_fused_amax_div = {
    GGML_OP_UNARY, GGML_OP_POOL_1D, GGML_OP_SCALE, GGML_OP_LOG, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_CLAMP,
    GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_DIV
};

static bool ggml_metal_fusion_check_fused_amax_div(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const char * fa = getenv("GGML_METAL_FUSED_AMAX");
    if (!ggml_metal_extra_fusion_enabled() || (fa != nullptr && atoi(fa) == 0)) {
        return false;
    }
    const ggml_tensor * ab   = nodes[0];
    const ggml_tensor * pool = nodes[1];
    const ggml_tensor * div  = nodes[9];
    const ggml_tensor * ex   = nodes[8];
    const ggml_tensor * x    = ab->src[0];
    if (ggml_get_unary_op(ab) != GGML_UNARY_OP_ABS || ggml_get_unary_op(nodes[5]) != GGML_UNARY_OP_CEIL ||
            ggml_get_unary_op(ex) != GGML_UNARY_OP_EXP) {
        return false;
    }
    for (int j = 1; j < 9; j++) {
        if (nodes[j]->src[0] != nodes[j - 1] || nodes[j]->type != GGML_TYPE_F32) {
            return false;
        }
    }
    if (div->src[0] != x || div->src[1] != ex) {
        return false;
    }
    const int64_t n = x->ne[0];
    const int32_t * pp = (const int32_t *) pool->op_params;
    if (pp[0] != GGML_OP_POOL_MAX || pp[1] != n || pp[2] != n || pp[3] != 0) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || ab->type != GGML_TYPE_F32 || div->type != GGML_TYPE_F32 || x->ne[3] != 1 ||
            !ggml_is_contiguous_rows(x) || !ggml_is_contiguous_rows(div) || !ggml_are_same_shape(x, div) ||
            !ggml_is_contiguous(ex) || ex->ne[0] != 1 || ex->ne[1] != x->ne[1] || ex->ne[2] != x->ne[2] ||
            x->nb[2] != x->nb[1]*x->ne[1] || div->nb[2] != div->nb[1]*div->ne[1]) {
        return false;
    }
    // the factor (EXP) is read later; the other intermediates have no other consumers
    const int outputs[2] = { node_idxs[idx + 8], node_idxs[idx + 9] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 10, fusion->ops.data(), outputs, 2)) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        if (!x->data || !div->data || !ex->data) {
            return false;
        }
        // rows are handled by different SIMDgroups: the outputs must not overlap the input
        if (ggml_metal_fusion_overlap(div, x) || ggml_metal_fusion_overlap(x, div) ||
            ggml_metal_fusion_overlap(ex, x)  || ggml_metal_fusion_overlap(x, ex)) {
            return false;
        }
    }
    return true;
}

static const std::vector<ggml_op> ops_sigmoid_add         = { GGML_OP_UNARY, GGML_OP_ADD };
static const std::vector<ggml_op> ops_fused_unary_mul     = { GGML_OP_UNARY, GGML_OP_MUL };
static const std::vector<ggml_op> ops_fused_add_unary_mul = { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL };
static const std::vector<ggml_op> ops_fused_add_norm_1    = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_fused_add_norm_2    = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };

// MUL_MAT_ID (merged gate+up) + VIEW (gate) + VIEW (up) + GLU (SWIGLU).
// Runs in a single Metal 4 tensor kernel reading input X once and skipping the full gate+up DRAM round-trip.
// GGML_METAL_FUSED_MMID_GLU=1 enables it (read on every check for A/B).
static const std::vector<ggml_op> ops_mmid_swiglu = {
    GGML_OP_MUL_MAT_ID, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_GLU
};

static bool ggml_metal_fusion_check_mmid_swiglu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(nodes);
    const char * env = getenv("GGML_METAL_FUSED_MMID_GLU");
    if (!ggml_metal_extra_fusion_enabled() || env == nullptr || atoi(env) == 0) {
        return false;
    }

    const int raw_start = node_idxs[idx];
    const int raw_end   = node_idxs[idx + 1];
    if (raw_end - raw_start + 1 != 4) {
        return false;
    }

    int raw_idxs[4];
    for (int i = 0; i < 4; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i]->op != fusion->ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * mmid = gf->nodes[raw_start + 0];
    const ggml_tensor * vg   = gf->nodes[raw_start + 1];
    const ggml_tensor * vu   = gf->nodes[raw_start + 2];
    const ggml_tensor * glu  = gf->nodes[raw_start + 3];

    if (ggml_get_src_scale(mmid, 0) != nullptr) {
        return false;
    }

    const ggml_type t0 = mmid->src[0]->type;
    if (t0 != GGML_TYPE_IQ2_XXS && t0 != GGML_TYPE_IQ2_XS && t0 != GGML_TYPE_IQ2_S &&
        t0 != GGML_TYPE_IQ3_XXS && t0 != GGML_TYPE_Q4_K) {
        return false;
    }

    if (mmid->src[1]->type != GGML_TYPE_F32 || mmid->src[2]->type != GGML_TYPE_I32 ||
        mmid->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) {
        return false;
    }

    if (ggml_prec_get_src(mmid, 1) == GGML_PREC_F32 || ggml_prec_get_src(mmid, 1) == GGML_PREC_BF16) {
        return false;
    }

    if (ggml_is_transposed(mmid->src[0]) || ggml_is_transposed(mmid->src[1]) ||
        !ggml_is_contiguous(mmid) || !ggml_is_contiguous(glu)) {
        return false;
    }

    if (mmid->src[0]->ne[0] % 32 != 0 || mmid->ne[0] % 128 != 0 || mmid->ne[3] != 1) {
        return false;
    }

    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->src[0] != vg || glu->src[1] != vu) {
        return false;
    }

    const int64_t n_ff = mmid->ne[0] / 2;
    if (vg->view_src != mmid || vu->view_src != mmid ||
        vg->view_offs != 0 || vu->view_offs != (size_t) n_ff * mmid->nb[0] ||
        vg->ne[0] != n_ff || vg->ne[1] != mmid->ne[1] || vg->ne[2] != mmid->ne[2] || vg->ne[3] != 1 ||
        vu->ne[0] != n_ff || vu->ne[1] != mmid->ne[1] || vu->ne[2] != mmid->ne[2] || vu->ne[3] != 1 ||
        glu->ne[0] != n_ff || glu->ne[1] != mmid->ne[1] || glu->ne[2] != mmid->ne[2] || glu->ne[3] != 1) {
        return false;
    }

    const int outputs[1] = { raw_end };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, 4, fusion->ops_all.data(), outputs, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!ggml_metal_op_mul_mat_id_use_mm(mmid, true)) {
            return false;
        }
        if (!mmid->data || !glu->data || !mmid->buffer || !glu->buffer) {
            return false;
        }
        // ensure glu does not overlap mmid's full allocation (including extra_tpe + extra_ids tail)
        if (mmid->buffer == glu->buffer) {
            const int64_t m_start = (int64_t) mmid->data;
            const int64_t m_end   = m_start + ggml_backend_buft_get_alloc_size(mmid->buffer->buft, mmid);
            const int64_t g_start = (int64_t) glu->data;
            const int64_t g_end   = g_start + ggml_backend_buft_get_alloc_size(glu->buffer->buft, glu);
            if ((g_start <= m_start && m_start < g_end) || (m_start <= g_start && g_start < m_end)) {
                return false;
            }
        }
    }

    return true;
}

// MUL_MAT_ID (down) + MUL(probs) + VIEWx8 + ADDx7 (GGML_METAL_FUSION_MMID_REDUCE):
//   Weights and atomically accumulates each expert row directly from threadgroup memory into [ne0, T] dst,
//   eliminating the 184 MB intermediate expert output and the separate MOE_REDUCE pass.
//   GGML_METAL_FUSED_MMID_REDUCE=1 enables it for ne[2] >= 64 (=2 for any batch size in tests).
static const std::vector<ggml_op> ops_mmid_reduce_8 = {
    GGML_OP_MUL_MAT_ID,
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};

static bool ggml_metal_fusion_check_mmid_reduce(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(nodes);
    const char * env = getenv("GGML_METAL_FUSED_MMID_REDUCE");
    const int env_val = env ? atoi(env) : 0;
    if (!ggml_metal_extra_fusion_enabled() || env_val == 0) {
        return false;
    }

    const int n_ops     = (int) fusion->ops.size(); // 9 (MUL_MAT_ID + MUL + 7 ADD)
    const int raw_start = node_idxs[idx];
    const int raw_end   = node_idxs[idx + n_ops - 1];
    const int raw_count = raw_end - raw_start + 1;
    if (raw_count != (int) fusion->ops_all.size()) {
        return false;
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i]->op != fusion->ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * mmid = gf->nodes[raw_start];
    if (ggml_get_src_scale(mmid, 0) != nullptr) {
        return false;
    }

    const ggml_type t0 = mmid->src[0]->type;
    if (t0 != GGML_TYPE_IQ2_XXS && t0 != GGML_TYPE_IQ2_XS && t0 != GGML_TYPE_IQ2_S &&
        t0 != GGML_TYPE_IQ3_XXS && t0 != GGML_TYPE_Q4_K && t0 != GGML_TYPE_Q8_0) {
        return false;
    }

    if (mmid->src[1]->type != GGML_TYPE_F32 || mmid->src[2]->type != GGML_TYPE_I32 || mmid->type != GGML_TYPE_F32) {
        return false;
    }
    if (ggml_prec_get_src(mmid, 1) == GGML_PREC_F32 || ggml_prec_get_src(mmid, 1) == GGML_PREC_BF16) {
        return false;
    }
    if (ggml_is_transposed(mmid->src[0]) || ggml_is_transposed(mmid->src[1]) || !ggml_is_contiguous(mmid)) {
        return false;
    }
    if (mmid->ne[0] % 4 != 0 || mmid->ne[1] != 8 || mmid->ne[3] != 1) {
        return false;
    }

    ggml_metal_moe_reduce_match match;
    if (!ggml_metal_fusion_match_moe_reduce(gf, raw_start + 1, ops_moe_reduce_8, &match)) {
        return false;
    }
    if (match.experts != mmid) {
        return false;
    }

    const int outputs[1] = { raw_end };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, fusion->ops_all.data(), outputs, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!ggml_metal_op_mul_mat_id_use_mm(mmid, true) || (env_val != 2 && mmid->ne[2] < 64)) {
            return false;
        }
        if (!mmid->data || !mmid->buffer || !mmid->src[0]->data || !mmid->src[1]->data ||
            !mmid->src[2]->data || !match.weights->data || !match.dst->data || !match.dst->buffer) {
            return false;
        }
        const ggml_backend_buffer_t bd = match.dst->view_src ? match.dst->view_src->buffer : match.dst->buffer;
        if (!bd || ggml_metal_buffer_get_id((ggml_metal_buffer_t) bd->context, match.dst).offs % 16 != 0) {
            return false;
        }
        // dst may alias mmid's elided body, but must NOT overlap mmid's extra_tpe + extra_ids tail
        if (mmid->buffer == match.dst->buffer) {
            const int64_t t_start = (int64_t) mmid->data + (int64_t) ggml_nbytes(mmid);
            const int64_t t_end   = (int64_t) mmid->data + (int64_t) ggml_backend_buft_get_alloc_size(mmid->buffer->buft, mmid);
            const int64_t d_start = (int64_t) match.dst->data;
            const int64_t d_end   = d_start + (int64_t) ggml_nbytes(match.dst);
            if (d_start < t_end && t_start < d_end) {
                return false;
            }
        }
    }

    return true;
}

// DSV4_HC_POST (nocomb) + RMS_NORM + MUL [+ CPY(F16)]: updates residual streams (also an output) and writes normed
// streams straight from registers without re-reading the 4*n_embd residual tensor. GGML_METAL_FUSED_HC_POST_NORM=1 enables it.
static const std::vector<ggml_op> ops_hc_post_norm = {
    GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL
};
static const std::vector<ggml_op> ops_hc_post_norm_f16 = {
    GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_CPY
};

static bool ggml_metal_fusion_check_hc_post_norm(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const char * env = getenv("GGML_METAL_FUSED_HC_POST_NORM");
    if (!ggml_metal_extra_fusion_enabled() || env == nullptr || atoi(env) == 0) {
        return false;
    }

    const bool is_f16 = (fusion->id == GGML_METAL_FUSION_HC_POST_NORM_F16);
    const ggml_tensor * post = nodes[0];
    const ggml_tensor * norm = nodes[1];
    const ggml_tensor * mul  = nodes[2];
    const ggml_tensor * cpy  = is_f16 ? nodes[3] : nullptr;

    if (post->src[3] != nullptr || post->type != GGML_TYPE_F32 ||
        post->src[0]->type != GGML_TYPE_F32 || post->src[1]->type != GGML_TYPE_F32 || post->src[2]->type != GGML_TYPE_F32) {
        return false;
    }

    const ggml_tensor * x = post->src[0];
    const ggml_tensor * r = post->src[1];
    const ggml_tensor * p = post->src[2];

    if (post->ne[0] % 4 != 0 || post->ne[1] != 4 || post->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous_rows(x) || !ggml_is_contiguous_rows(r) ||
        !ggml_is_contiguous_rows(post) || !ggml_is_contiguous_rows(mul)) {
        return false;
    }

    if (x->nb[1] % 16 != 0 || r->nb[1] % 16 != 0 || r->nb[2] % 16 != 0 ||
        post->nb[1] % 16 != 0 || post->nb[2] % 16 != 0 ||
        mul->nb[1] % 16 != 0 || mul->nb[2] % 16 != 0) {
        return false;
    }

    if (norm->op != GGML_OP_RMS_NORM || norm->src[0] != post || norm->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(norm, post)) {
        return false;
    }

    if (mul->op != GGML_OP_MUL || (mul->src[0] == norm) == (mul->src[1] == norm) ||
        mul->type != GGML_TYPE_F32 || !ggml_are_same_shape(mul, norm)) {
        return false;
    }

    const ggml_tensor * w = (mul->src[0] == norm) ? mul->src[1] : mul->src[0];
    if (w->type != GGML_TYPE_F32 || w->ne[0] != post->ne[0] ||
        (w->ne[1] != 1 && w->ne[1] != 4) || w->ne[2] != 1 || w->ne[3] != 1 ||
        !ggml_is_contiguous_rows(w) || w->nb[1] % 16 != 0) {
        return false;
    }

    if (is_f16) {
        if (cpy->op != GGML_OP_CPY || cpy->src[0] != mul || cpy->src[1] != cpy ||
            cpy->type != GGML_TYPE_F16 || !ggml_are_same_shape(cpy, mul) ||
            !ggml_is_contiguous_rows(cpy) || cpy->nb[1] % 8 != 0 || cpy->nb[2] % 8 != 0) {
            return false;
        }
    }

    const int n_ops = is_f16 ? 4 : 3;
    const int outputs[2] = { node_idxs[idx + n_ops - 1], node_idxs[idx + 0] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion->ops.data(), outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const ggml_tensor * out_y = is_f16 ? cpy : mul;
        if (!x->data || !r->data || !p->data || !w->data || !post->data || !out_y->data) {
            return false;
        }
        auto aligned = [](const ggml_tensor * t, size_t al) {
            const ggml_backend_buffer_t b = t->view_src ? t->view_src->buffer : t->buffer;
            return b && (ggml_metal_buffer_get_id((ggml_metal_buffer_t) b->context, t).offs % al == 0);
        };
        if (!aligned(x, 16) || !aligned(r, 16) || !aligned(w, 16) || !aligned(post, 16) || !aligned(out_y, is_f16 ? 8 : 16)) {
            return false;
        }
    }

    return true;
}

// MUL_MAT (q4_K hc_up) + RESHAPE(s) + DSV4_HC_PRE (gated): computes sigmoid(W_up @ lo) * xn and stream mean
// in 64x64 Metal 4 tensor tiles without writing or reading the 4*n_embd gate tensor. GGML_METAL_FUSED_HC_UP_PRE=1 enables.
static const std::vector<ggml_op> ops_hc_up_pre_1 = {
    GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE
};
static const std::vector<ggml_op> ops_hc_up_pre_2 = {
    GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE
};

static bool ggml_metal_fusion_check_hc_up_pre(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(nodes);
    const char * env = getenv("GGML_METAL_FUSED_HC_UP_PRE");
    const int env_val = env ? atoi(env) : 0;
    if (!ggml_metal_extra_fusion_enabled() || env_val == 0) {
        return false;
    }

    const int raw_start = node_idxs[idx];
    const int raw_end   = node_idxs[idx + 1];
    const int raw_count = raw_end - raw_start + 1;
    if (raw_count != (int) fusion->ops_all.size()) {
        return false;
    }

    int raw_idxs[4];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i]->op != fusion->ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * mm  = gf->nodes[raw_start];
    const ggml_tensor * pre = gf->nodes[raw_end];

    if (ggml_get_src_scale(mm, 0) != nullptr) {
        return false;
    }
    if (mm->src[0]->type != GGML_TYPE_Q4_K || mm->src[1]->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32) {
        return false;
    }
    if (ggml_prec_get_src(mm, 1) == GGML_PREC_F32 || ggml_prec_get_src(mm, 1) == GGML_PREC_BF16) {
        return false;
    }
    if (ggml_is_transposed(mm->src[0]) || ggml_is_transposed(mm->src[1])) {
        return false;
    }
    if (mm->src[0]->ne[0] % 32 != 0 || mm->ne[2] != 1 || mm->ne[3] != 1 ||
        mm->src[0]->ne[2] != 1 || mm->src[0]->ne[3] != 1) {
        return false;
    }
    if (ggml_get_op_params_i32(pre, 1) == 0) {
        return false; // gated HC_PRE only
    }
    if (pre->src[1]->view_src != mm || pre->src[1]->view_offs != 0) {
        return false;
    }

    const ggml_tensor * x = pre->src[0];
    if ((x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_F16) || pre->type != GGML_TYPE_F32 ||
        x->ne[0] % 64 != 0 || x->ne[1] != 4 || x->ne[2] != mm->ne[1] || x->ne[3] != 1 ||
        mm->ne[0] != x->ne[0] * x->ne[1]) {
        return false;
    }
    const size_t x_align = (x->type == GGML_TYPE_F16) ? 8 : 16;
    if (!ggml_is_contiguous_rows(x) || x->nb[1] % x_align != 0 || x->nb[2] % x_align != 0 ||
        !ggml_is_contiguous_rows(pre) || pre->nb[1] % 16 != 0) {
        return false;
    }

    if ((mm->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(gf, raw_start) != 1) {
        return false;
    }
    int gate_r_idx = -1;
    for (int i = 1; i < raw_count - 1; ++i) {
        if (gf->nodes[raw_start + i] == pre->src[1]) {
            gate_r_idx = raw_start + i;
            break;
        }
    }
    if (gate_r_idx < 0 || (pre->src[1]->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(gf, gate_r_idx) != 1) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!ggml_metal_op_mul_mat_use_mm(mm, true) || (env_val != 2 && mm->ne[1] < 64)) {
            return false;
        }
        if (!mm->src[0]->data || !mm->src[1]->data || !x->data || !pre->data) {
            return false;
        }
        auto aligned = [](const ggml_tensor * t, size_t al) {
            const ggml_backend_buffer_t b = t->view_src ? t->view_src->buffer : t->buffer;
            return b && (ggml_metal_buffer_get_id((ggml_metal_buffer_t) b->context, t).offs % al == 0);
        };
        if (!aligned(x, x_align) || !aligned(pre, 16)) {
            return false;
        }
    }

    return true;
}

// CONCAT(state, transpose(x), dim=0) + SSM_CONV(nc=4) + UNARY(SILU): reads x directly in coalesced float4
// without transposing or copying the prompt. GGML_METAL_FUSED_CONV_DIRECT=1 enables it.
static const std::vector<ggml_op> ops_concat_ssm_conv_silu = {
    GGML_OP_CONCAT, GGML_OP_SSM_CONV, GGML_OP_UNARY
};

static bool ggml_metal_fusion_check_concat_ssm_conv_silu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const char * env = getenv("GGML_METAL_FUSED_CONV_DIRECT");
    const int env_val = env ? atoi(env) : 0;
    if (!ggml_metal_extra_fusion_enabled() || env_val == 0) {
        return false;
    }

    const ggml_tensor * cat  = nodes[0];
    const ggml_tensor * conv = nodes[1];
    const ggml_tensor * un   = nodes[2];

    if (ggml_get_op_params_i32(cat, 0) != 0) {
        return false;
    }
    if (conv->src[0] != cat || un->src[0] != conv || un->src[1] != nullptr ||
        ggml_get_unary_op(un) != GGML_UNARY_OP_SILU) {
        return false;
    }
    if (cat->type != GGML_TYPE_F32 || conv->type != GGML_TYPE_F32 || un->type != GGML_TYPE_F32) {
        return false;
    }

    const ggml_tensor * st = cat->src[0];
    const ggml_tensor * xt = cat->src[1];
    const ggml_tensor * w  = conv->src[1];
    if (!st || !xt || !w || st->type != GGML_TYPE_F32 || xt->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32) {
        return false;
    }
    const int32_t dil = ggml_get_op_params_i32(conv, 0) > 0 ? ggml_get_op_params_i32(conv, 0) : 1;
    if (w->ne[0] != 4 || st->ne[0] != 3 * dil || st->ne[3] != 1 || xt->ne[3] != 1 || un->ne[3] != 1) {
        return false;
    }
    if (xt->op != GGML_OP_TRANSPOSE || xt->src[0] == nullptr || xt->view_offs != (xt->src[0]->view_src ? xt->src[0]->view_offs : 0)) {
        return false;
    }

    const ggml_tensor * x = xt->src[0];
    if (x->type != GGML_TYPE_F32 || x->ne[0] != xt->ne[1] || x->ne[1] != xt->ne[0] || x->ne[2] != xt->ne[2] ||
        xt->nb[0] != x->nb[1] || xt->nb[1] != x->nb[0] || xt->nb[2] != x->nb[2]) {
        return false;
    }
    if (x->ne[0] % 4 != 0 || x->nb[0] != sizeof(float) || x->nb[1] % 16 != 0 || x->nb[2] % 16 != 0 ||
        st->nb[0] != sizeof(float) || w->nb[0] != sizeof(float) || w->nb[1] % 16 != 0 ||
        un->ne[0] != x->ne[0] || un->ne[1] != x->ne[1] || un->ne[2] != x->ne[2] ||
        un->nb[0] != sizeof(float) || un->nb[1] % 16 != 0 || un->nb[2] % 16 != 0) {
        return false;
    }

    const int outputs[1] = { node_idxs[idx + 2] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 3, fusion->ops.data(), outputs, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (env_val != 2 && x->ne[1] < 8) {
            return false;
        }
        if (!st->data || !x->data || !w->data || !un->data) {
            return false;
        }
        auto aligned16 = [](const ggml_tensor * t) {
            const ggml_backend_buffer_t b = t->view_src ? t->view_src->buffer : t->buffer;
            return b && (ggml_metal_buffer_get_id((ggml_metal_buffer_t) b->context, t).offs % 16 == 0);
        };
        if (!aligned16(x) || !aligned16(w) || !aligned16(un)) {
            return false;
        }
        // direct conv+silu reads neighboring tokens x[t - k*dil], so output must not overlap x or st (even in-place)
        auto overlaps_any = [](const ggml_tensor * a, const ggml_tensor * b) {
            while (a && a->view_src) { a = a->view_src; }
            while (b && b->view_src) { b = b->view_src; }
            if (!a || !b || !a->buffer || !b->buffer || a->buffer != b->buffer || !a->data || !b->data) {
                return false;
            }
            const int64_t a0 = (int64_t) a->data;
            const int64_t a1 = a0 + (int64_t) ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
            const int64_t b0 = (int64_t) b->data;
            const int64_t b1 = b0 + (int64_t) ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
            return a0 < b1 && b0 < a1;
        };
        if (overlaps_any(un, x) || overlaps_any(un, st)) {
            return false;
        }
    }

    return true;
}

// RMS_NORM + MUL(w) + [VIEW] + UNARY(SIGMOID) + MUL: fuses GDN build_norm_gated into a single kernel
// (zero-barrier single-simdgroup path for head_dim=128). GGML_METAL_FUSED_NORM_GATED=1 enables it.
static const std::vector<ggml_op> ops_norm_gated_0 = {
    GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL
};
static const std::vector<ggml_op> ops_norm_gated_1 = {
    GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL
};
static const std::vector<ggml_op> ops_norm_gated_2 = {
    GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL
};

static bool ggml_metal_fusion_check_norm_gated(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const char * env = getenv("GGML_METAL_FUSED_NORM_GATED");
    if (!ggml_metal_extra_fusion_enabled() || env == nullptr || atoi(env) == 0) {
        return false;
    }

    const int raw_start = node_idxs[idx];
    const int raw_end   = node_idxs[idx + 3];
    const int raw_count = raw_end - raw_start + 1;
    if (raw_count != (int) fusion->ops_all.size()) {
        return false;
    }

    int raw_idxs[6];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i]->op != fusion->ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * norm = nodes[0];
    const ggml_tensor * mulw = nodes[1];
    const ggml_tensor * un   = nodes[2];
    const ggml_tensor * mulg = nodes[3];

    if (norm->src[0]->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 ||
        mulw->type != GGML_TYPE_F32 || un->type != GGML_TYPE_F32 || mulg->type != GGML_TYPE_F32) {
        return false;
    }
    if (norm->ne[0] % 4 != 0) {
        return false;
    }
    if ((mulw->src[0] == norm) == (mulw->src[1] == norm)) {
        return false;
    }
    if (ggml_get_unary_op(un) != GGML_UNARY_OP_SIGMOID || un->src[1] != nullptr) {
        return false;
    }
    if (!((mulg->src[0] == mulw && mulg->src[1] == un) || (mulg->src[1] == mulw && mulg->src[0] == un))) {
        return false;
    }

    const ggml_tensor * x = norm->src[0];
    const ggml_tensor * w = (mulw->src[0] == norm) ? mulw->src[1] : mulw->src[0];
    const ggml_tensor * g = un->src[0];

    if (!ggml_are_same_shape(norm, x) || !ggml_are_same_shape(mulw, x) || !ggml_are_same_shape(mulg, x) ||
        w->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 ||
        w->ne[0] != x->ne[0] || g->ne[0] != x->ne[0]) {
        return false;
    }
    if (!ggml_is_contiguous_rows(x) || !ggml_is_contiguous_rows(w) ||
        !ggml_is_contiguous_rows(g) || !ggml_is_contiguous_rows(mulg)) {
        return false;
    }
    if (x->nb[1] % 16 != 0 || x->nb[2] % 16 != 0 || x->nb[3] % 16 != 0 ||
        w->nb[1] % 16 != 0 || w->nb[2] % 16 != 0 || w->nb[3] % 16 != 0 ||
        g->nb[1] % 16 != 0 || g->nb[2] % 16 != 0 || g->nb[3] % 16 != 0 ||
        mulg->nb[1] % 16 != 0 || mulg->nb[2] % 16 != 0 || mulg->nb[3] % 16 != 0) {
        return false;
    }

    const int outputs[1] = { node_idxs[idx + 3] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 4, fusion->ops.data(), outputs, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!x->data || !w->data || !g->data || !mulg->data) {
            return false;
        }
        auto aligned16 = [](const ggml_tensor * t) {
            const ggml_backend_buffer_t b = t->view_src ? t->view_src->buffer : t->buffer;
            return b && (ggml_metal_buffer_get_id((ggml_metal_buffer_t) b->context, t).offs % 16 == 0);
        };
        if (!aligned16(x) || !aligned16(w) || !aligned16(g) || !aligned16(mulg)) {
            return false;
        }
    }

    return true;
}

static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {
    { GGML_METAL_FUSION_NORM_MUL,     ops_norm_mul,         {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD, ops_norm_mul_add,     {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,   ops_norm_scale,       {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL,     ops_rms_norm_mul,     {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD, ops_rms_norm_mul_add, {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,   ops_rms_norm_scale,   {}, false, ggml_metal_fusion_check_norm },

    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_2, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_3, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_4, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_5, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_6, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_7, {}, false, ggml_metal_fusion_check_add_chain },

    { GGML_METAL_FUSION_SNAKE, ops_snake, {}, false, ggml_metal_fusion_check_snake },

    { GGML_METAL_FUSION_GDN_CACHE, ops_gdn_cache, {}, true, ggml_metal_fusion_check_gdn_cache },

    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe,                     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_scale,               {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm,                {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale,          {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_bias,           {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale_bias,     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp,                  {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_scale,            {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm,             {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale,       {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_bias,        {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale_bias,  {3}, true, ggml_metal_fusion_check_topk_moe },
    // Vortiax: same op sequence as ops_topk_moe_sig_norm below; listed first so that, when enabled (GGML_METAL_EXTRA_FUSION,
    //   GGML_METAL_FUSED_TOPK_SIGMOID), its kernel keeps the text of the unfused graph (equal lengths: the first match wins)
    { GGML_METAL_FUSION_TOPK_SIGMOID,  ops_fused_topk_sigmoid,  {2},    true,  ggml_metal_fusion_check_fused_topk_sigmoid },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig,                 {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_scale,           {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm,            {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale,      {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_bias,       {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale_bias, {2}, true, ggml_metal_fusion_check_topk_moe },

    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_2, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_3, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_4, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_5, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_6, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_7, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_8, {}, true, ggml_metal_fusion_check_moe_reduce },

    { GGML_METAL_FUSION_MOE_REDUCE_NORM, ops_moe_reduce_10_norm, {}, true, ggml_metal_fusion_check_moe_reduce_exact_norm },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_10, {}, true, ggml_metal_fusion_check_moe_reduce_exact },
    { GGML_METAL_FUSION_RELU_CLAMP_SQR, ops_relu_clamp_sqr, {}, true, ggml_metal_fusion_check_relu_clamp_sqr },
    { GGML_METAL_FUSION_HC_MIX,         ops_hc_mix,         {}, true, ggml_metal_fusion_check_hc_mix },
    { GGML_METAL_FUSION_HC_READ,        ops_hc_read,        {}, true, ggml_metal_fusion_check_hc_read },

    { GGML_METAL_FUSION_SSM_CONV_SILU, ops_ssm_conv_silu, {}, false, ggml_metal_fusion_check_ssm_conv_silu },

    { GGML_METAL_FUSION_MUL_MAT_ADD, ops_mul_mat_add, {}, false, ggml_metal_fusion_check_mul_mat_add },

    // Vortiax (GGML_METAL_EXTRA_FUSION, GGML_METAL_FUSED_TOPK_SIGMOID)
    { GGML_METAL_FUSION_AMAX_DIV,      ops_fused_amax_div,      {8},    true,  ggml_metal_fusion_check_fused_amax_div },
    { GGML_METAL_FUSION_SIGMOID_ADD,   ops_sigmoid_add,         {},     true,  ggml_metal_fusion_check_sigmoid_add },
    { GGML_METAL_FUSION_UNARY_MUL,     ops_fused_unary_mul,     {},     true,  ggml_metal_fusion_check_fused_unary_mul },
    { GGML_METAL_FUSION_ADD_UNARY_MUL, ops_fused_add_unary_mul, {},     true,  ggml_metal_fusion_check_fused_unary_mul },
    { GGML_METAL_FUSION_ADD_NORM,      ops_fused_add_norm_1,    {0},    true,  ggml_metal_fusion_check_fused_add_norm },
    { GGML_METAL_FUSION_ADD_NORM,      ops_fused_add_norm_2,    {1},    true,  ggml_metal_fusion_check_fused_add_norm },
    { GGML_METAL_FUSION_MMID_SWIGLU,      ops_mmid_swiglu,          {},     true,  ggml_metal_fusion_check_mmid_swiglu },
    { GGML_METAL_FUSION_MMID_REDUCE,      ops_mmid_reduce_8,        {},     true,  ggml_metal_fusion_check_mmid_reduce },
    { GGML_METAL_FUSION_MMID_RELU_CLAMP_SQR, ops_mmid_relu_clamp_sqr, {},   true,  ggml_metal_fusion_check_mmid_relu_clamp_sqr },
    { GGML_METAL_FUSION_HC_POST_NORM,     ops_hc_post_norm,         {0},    true,  ggml_metal_fusion_check_hc_post_norm },
    { GGML_METAL_FUSION_HC_POST_NORM_F16, ops_hc_post_norm_f16,     {0},    true,  ggml_metal_fusion_check_hc_post_norm },
    { GGML_METAL_FUSION_HC_UP_PRE,        ops_hc_up_pre_1,          {},     true,  ggml_metal_fusion_check_hc_up_pre },
    { GGML_METAL_FUSION_HC_UP_PRE,     ops_hc_up_pre_2,         {},     true,  ggml_metal_fusion_check_hc_up_pre },
    { GGML_METAL_FUSION_CONCAT_SSM_CONV_SILU, ops_concat_ssm_conv_silu, {}, true, ggml_metal_fusion_check_concat_ssm_conv_silu },
    { GGML_METAL_FUSION_NORM_GATED,    ops_norm_gated_0,        {},     true,  ggml_metal_fusion_check_norm_gated },
    { GGML_METAL_FUSION_NORM_GATED,    ops_norm_gated_1,        {},     true,  ggml_metal_fusion_check_norm_gated },
    { GGML_METAL_FUSION_NORM_GATED,    ops_norm_gated_2,        {},     true,  ggml_metal_fusion_check_norm_gated },
};

// ---- alloc deps -----------------------------------------------------------

static bool ggml_metal_fusion_match_raw_pattern(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops) {
    if (node_idx < 0 || node_idx + (int) ops.size() > gf->n_nodes) {
        return false;
    }

    for (int i = 0; i < (int) ops.size(); ++i) {
        if (gf->nodes[node_idx + i]->op != ops[i]) {
            return false;
        }
    }

    return true;
}

// a raw match claims its nodes, so a pattern of common ops (MUL_MAT + MUL_MAT + ADD) that is not going to be fused can hide another one
//   that is, whose inputs are then not kept alive and may be overwritten, so it runs as separate kernels. The small patterns
//   of GGML_METAL_FUSED_SMALL must pass their own structural check here; the others keep the raw match
static bool ggml_metal_fusion_claims_nodes(const ggml_metal_fusion * fusion, const ggml_cgraph * gf, int node_idx) {
    if (fusion->check != ggml_metal_fusion_check_moe_reduce_exact && fusion->id != GGML_METAL_FUSION_MOE_REDUCE_NORM &&
        fusion->id != GGML_METAL_FUSION_RELU_CLAMP_SQR &&
        fusion->id != GGML_METAL_FUSION_MMID_RELU_CLAMP_SQR &&
        fusion->id != GGML_METAL_FUSION_HC_MIX && fusion->id != GGML_METAL_FUSION_HC_READ && fusion->id != GGML_METAL_FUSION_SIGMOID_ADD) {
        return true;
    }
    const ggml_tensor * nodes[GGML_METAL_FUSION_MAX];
    int idxs[GGML_METAL_FUSION_MAX];
    int n = 0;
    for (int i = 0; i < (int) fusion->ops_all.size(); ++i) {
        if (!ggml_op_is_empty(fusion->ops_all[i])) {
            GGML_ASSERT(n < GGML_METAL_FUSION_MAX);
            nodes[n]  = gf->nodes[node_idx + i];
            idxs[n++] = node_idx + i;
        }
    }
    return fusion->check(fusion, nodes, gf, idxs, 0, GGML_METAL_FUSION_STRUCTURAL);
}

static void ggml_metal_fusion_add_pattern_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf,
        const ggml_metal_fusion * fusion,
        int node_idx) {
    const int last_node = node_idx + (int) fusion->ops_all.size() - 1;

    // keep all external inputs alive until the fused output
    std::set<ggml_tensor *> seen;
    for (int j = 0; j < (int) fusion->ops_all.size(); ++j) {
        ggml_tensor * node = gf->nodes[node_idx + j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            ggml_tensor * src = node->src[s];
            if (src && src != gf->nodes[last_node] && seen.insert(src).second) {
                add_alloc_dep(user_data, src, gf->nodes[last_node]);
            }
        }
        seen.insert(node);
    }
}

void ggml_metal_fusion_add_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        const ggml_metal_fusion * best = nullptr;
        int best_raw = 0;

        for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
            if ((int) fusion.ops_all.size() <= best_raw) {
                continue;
            }
            if (ggml_metal_fusion_match_raw_pattern(gf, i, fusion.ops_all) && ggml_metal_fusion_claims_nodes(&fusion, gf, i)) {
                best = &fusion;
                best_raw = (int) fusion.ops_all.size();
            }
        }

        if (best) {
            ggml_metal_fusion_add_pattern_alloc_deps(user_data, add_alloc_dep, gf, best, i);
            i += best_raw - 1;
        }
    }
}

// ---- shared fusion info ---------------------------------------------------

static std::string ggml_metal_fusion_label(const ggml_metal_fusion * fusion) {
    GGML_ASSERT(fusion != nullptr);

    std::string label;
    for (int j = 0; j < (int) fusion->ops.size(); j++) {
        if (j > 0) {
            label += '+';
        }
        label += ggml_op_name(fusion->ops[j]);
    }
    return label;
}

struct ggml_metal_fusion_info {
    std::vector<std::string> labels;
    std::vector<uint64_t>    counts;
    bool enabled;
    bool stats;
    bool labels_set;
    int  debug;
};

struct ggml_metal_fusion_info * ggml_metal_fusion_info_init(bool enabled, int debug) {
    ggml_metal_fusion_info * finfo = new ggml_metal_fusion_info;
    finfo->enabled    = enabled;
    finfo->stats      = debug > 0;
    finfo->labels_set = false;
    finfo->debug      = debug;

    if (finfo->stats) {
        ggml_metal_fusion_info_labels_init(finfo);
    }

    return finfo;
}

void ggml_metal_fusion_info_free(ggml_metal_fusion_info * finfo) {
    delete finfo;
}

bool ggml_metal_fusion_info_enabled(const ggml_metal_fusion_info * finfo) {
    return finfo->enabled;
}

bool ggml_metal_fusion_info_stats(const ggml_metal_fusion_info * finfo) {
    return finfo->stats;
}

int ggml_metal_fusion_info_debug(const ggml_metal_fusion_info * finfo) {
    return finfo->debug;
}

int ggml_metal_fusion_info_n_fusions(const ggml_metal_fusion_info * finfo) {
    return (int) finfo->labels.size();
}

const char * ggml_metal_fusion_info_label(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->labels.size());
    return finfo->labels[idx].c_str();
}

uint64_t ggml_metal_fusion_info_count(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->counts.size());
    return finfo->counts[idx];
}

void ggml_metal_fusion_info_count_fusion(ggml_metal_fusion_info * finfo, const ggml_metal_fusion * fusion) {
    if (!finfo->stats || fusion == nullptr) {
        return;
    }

    const ptrdiff_t idx = fusion - ggml_metal_fusions.data();
    if (idx >= 0 && idx < (ptrdiff_t) finfo->counts.size()) {
        finfo->counts[idx]++;
    }
}

void ggml_metal_fusion_info_set_enabled(ggml_metal_fusion_info * finfo, bool enabled) {
    finfo->enabled = enabled;
}

void ggml_metal_fusion_info_labels_init(ggml_metal_fusion_info * finfo) {
    if (finfo->labels_set) {
        return;
    }

    finfo->labels.clear();
    finfo->counts.assign(ggml_metal_fusions.size(), 0);
    finfo->labels.reserve(ggml_metal_fusions.size());

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        finfo->labels.emplace_back(ggml_metal_fusion_label(&fusion));
    }

    finfo->labels_set = true;
}

void ggml_metal_fusion_info_stats_init(ggml_metal_fusion_info * finfo) {
    finfo->stats = true;
    ggml_metal_fusion_info_labels_init(finfo);
}

void ggml_metal_fusion_info_stats_reset(ggml_metal_fusion_info * finfo) {
    std::fill(finfo->counts.begin(), finfo->counts.end(), 0);
}

int ggml_metal_fusion_info_stats_get(const ggml_metal_fusion_info * finfo, const char ** labels, uint64_t * counts, int n) {
    const int n_fusions = (int) finfo->labels.size();

    if (labels == nullptr) {
        return n_fusions;
    }

    const int n_fill = std::min(n, n_fusions);
    for (int i = 0; i < n_fill; i++) {
        labels[i] = finfo->labels[i].c_str();
        if (counts != nullptr) {
            counts[i] = finfo->counts[i];
        }
    }

    return n_fill;
}

// ---- memory-range checks -------------------------------------------------

// reject fusions where an external source overlaps any fused output. the fused
// kernels elide intermediate nodes, so only sources that are not part of the
// fused subgraph can cause read/write races with the output.
static bool ggml_metal_fusion_check_memory_ranges(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        int                            node_count) {
    // some fused kernels write through a tensor that also appears as a source (e.g. the gdn
    // cache cpy), so a source that is the same memory as the output is not an external read
    // source
    auto same_memory = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (a->data && b->data && a->data == b->data) {
            return true;
        }
        for (const ggml_tensor * v = a; v; v = v->view_src) {
            if (v == b) {
                return true;
            }
        }
        for (const ggml_tensor * v = b; v; v = v->view_src) {
            if (v == a) {
                return true;
            }
        }
        return false;
    };

    // a: output of the fused kernel, b: source
    auto nodes_overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        while (a && a->view_src) {
            a = a->view_src;
        }
        while (b && b->view_src) {
            b = b->view_src;
        }
        if (!a || !b || !a->data || !b->data || !a->buffer || !b->buffer) {
            return false;
        }

        if (a->buffer != b->buffer) {
            return false;
        }

        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
        const int64_t b_start = (int64_t) b->data;
        // b is a source: only its data is read. The scratch space that some ops reserve after it (MUL_MAT_ID) is dead by now; counting it
        //   left one layer or another without its fusion depending on where the allocator had put the output, and its bits changed
        const int64_t b_end   = b_start + ggml_nbytes(b);

        return (b_start <= a_start && a_start < b_end) ||
               (a_start <= b_start && b_start < a_end);
    };

    auto is_intermediate = [](const ggml_tensor * src, const ggml_tensor * const * nodes, int j) {
        for (int k = 0; k < j; ++k) {
            if (src == nodes[k]) {
                return true;
            }
            for (const ggml_tensor * view_src = src->view_src; view_src; view_src = view_src->view_src) {
                if (view_src == nodes[k]) {
                    return true;
                }
            }
        }
        return false;
    };

    auto check_dst = [&](const ggml_tensor * dst) {
        for (int j = 0; j < node_count; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = nodes[j]->src[s];
                if (!src || src->op == GGML_OP_NONE || same_memory(src, dst)) {
                    continue;
                }

                if (nodes_overlap(dst, src) && !is_intermediate(src, nodes, j)) {
                    return false;
                }
            }
        }
        return true;
    };

    if (!check_dst(nodes[node_count - 1])) {
        return false;
    }

    for (int offset : fusion->outs) {
        GGML_ASSERT(offset >= 0 && offset < node_count);
        if (!check_dst(nodes[offset])) {
            return false;
        }
    }

    return true;
}

// ---- queries -------------------------------------------------------------

// find the longest pattern matching the node sequence starting at idx
// (idx is a position in node_idxs, which maps to graph node indices)
const ggml_metal_fusion * ggml_metal_fusion_next(
        const ggml_cgraph * gf,
        const int * node_idxs,
        int n_idxs,
        int idx,
        ggml_metal_fusion_mode mode,
        int * n_out) {
    const ggml_metal_fusion * res = nullptr;
    int best = 1;

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        const int n_ops = (int) fusion.ops.size();

        // only look for a longer match than the current best
        if (n_ops <= best) {
            continue;
        }
        if (idx + n_ops > n_idxs) {
            continue;
        }

        const ggml_tensor * nodes[GGML_METAL_FUSION_MAX];

        // the op sequence must match exactly
        bool ok = true;
        for (int j = 0; j < n_ops; j++) {
            nodes[j] = gf->nodes[node_idxs[idx + j]];
            if (nodes[j]->op != fusion.ops[j]) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            continue;
        }

        if (!fusion.unsafe) {
            // common element-wise chain constraints: each node reads the previous one,
            // and all nodes have the same shape
            for (int j = 1; j < n_ops && ok; j++) {
                if (nodes[j]->src[0] != nodes[j - 1] && nodes[j]->src[1] != nodes[j - 1]) {
                    ok = false;
                    break;
                }
                if (!ggml_are_same_shape(nodes[j], nodes[j - 1])) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                continue;
            }

            // primary output is the last node; additional outputs come from fusion.outs
            int outputs_buf[GGML_METAL_FUSION_MAX];
            outputs_buf[0] = node_idxs[idx + n_ops - 1];
            for (size_t i = 0; i < fusion.outs.size(); ++i) {
                const int out_offset = fusion.outs[i];
                GGML_ASSERT(out_offset >= 0 && out_offset < n_ops);
                outputs_buf[i + 1] = node_idxs[idx + out_offset];
            }

            const int n_outputs = 1 + (int) fusion.outs.size();

            // structural subgraph checks (op sequence, elidable uses, view containment)
            if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion.ops.data(), outputs_buf, n_outputs)) {
                continue;
            }
        }

        // pattern-specific checks (the sole validator for unsafe patterns)
        if (fusion.check && !fusion.check(&fusion, nodes, gf, node_idxs, idx, mode)) {
            continue;
        }

        // the compute phase has allocated tensors and can detect aliasing between
        // external sources and fused outputs; the optimizer phase cannot do this yet
        if (mode == GGML_METAL_FUSION_FULL &&
                !ggml_metal_fusion_check_memory_ranges(&fusion, nodes, n_ops)) {
            continue;
        }

        best = n_ops;
        res = &fusion;
    }

    *n_out = best;

    return res;
}

// optimize phase: maximum number of nodes starting at idx (a raw sequential graph index) that
// could be fused, chaining patterns back-to-back. matching runs on the same filtered (view
// transparent) node sequence that the compute phase uses, so the returned count is the raw index
// span from idx to the last matched node (intermediate views are packed along).
int ggml_metal_fusion_max(const ggml_cgraph * gf, int idx) {
    // a view node cannot start a pattern - pack it alone
    if (ggml_op_is_empty(gf->nodes[idx]->op)) {
        return 1;
    }

    // collect the non-view node indices starting at idx; 0-element tensors are included so
    // that empty graphs pack like their non-empty counterparts (see ggml_metal_fusion_filter_ops)
    int idxs[GGML_METAL_FUSION_MAX];
    int n_idxs = 0;
    for (int i = idx; i < gf->n_nodes && n_idxs < GGML_METAL_FUSION_MAX; i++) {
        if (!ggml_op_is_empty(gf->nodes[i]->op)) {
            idxs[n_idxs++] = i;
        }
    }
    if (n_idxs == 0) {
        return 1;
    }

    int total = 0;
    int i_f = 0;

    while (i_f < n_idxs && total < GGML_METAL_FUSION_MAX) {
        int len = 1;
        const ggml_metal_fusion * fusion = ggml_metal_fusion_next(gf, idxs, n_idxs, i_f, GGML_METAL_FUSION_STRUCTURAL, &len);
        if (!fusion || total + len > GGML_METAL_FUSION_MAX) {
            break;
        }

        total += len;
        i_f += len;
    }

    if (i_f == 0) {
        return 1;
    }

    // map the matched non-empty nodes back to the raw index span (views are included)
    return std::min(GGML_METAL_FUSION_MAX, idxs[i_f - 1] - idx + 1);
}
