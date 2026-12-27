#include "common.h"

constant short FC_gated_delta_net_ne20 [[function_constant(FC_GATED_DELTA_NET + 0)]];
constant short FC_gated_delta_net_ne30 [[function_constant(FC_GATED_DELTA_NET + 1)]];
constant short FC_gated_delta_net_K    [[function_constant(FC_GATED_DELTA_NET + 2)]];
constant bool  FC_gated_delta_net_rep  [[function_constant(FC_GATED_DELTA_NET + 3)]];
constant short FC_gated_delta_net_r    [[function_constant(FC_GATED_DELTA_NET + 4)]];
constant short FC_gated_delta_net_svst [[function_constant(FC_GATED_DELTA_NET + 5)]];

#if 1
template<short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v   FC_gated_delta_net_ne20
#define S_vst FC_gated_delta_net_svst
#define G     FC_gated_delta_net_ne30
#define K     FC_gated_delta_net_K
#define R     FC_gated_delta_net_r

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B (n_seqs)
    const uint i21 = tgpig.y; // H (head)
    const uint i20 = tgpig.x*NSG + ty; // row within S_vst

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    // input state layout [S_v, S_vst, H, n_seqs] (s0 only): per-seq stride is H*S_v*S_vst.
    // state is stored transposed: M[i20][is] = S[is][i20], so row i20 is contiguous
    const uint state_in_base = (i23*args.ne21 + i21)*S_v*S_vst + i20*S_v;
    device const float * s_ptr = (device const float *) (s) + state_in_base;

    float ls[NSG];

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        ls[j] = s_ptr[is];
    }

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K, only slots 0..n_tokens-1 are written; older slots are caller-owned.

    // output state base offset: after attention scores
    const uint attn_size = args.ne22 * args.ne21 * S_v * args.ne23;
    // output state per-slot size: S_v * S_vst * H * n_seqs
    const uint state_size_per_snap = S_v * S_vst * args.ne21 * args.ne23;
    // per-(seq,head) offset within a slot
    const uint state_out_base = (i23*args.ne21 + i21)*S_v*S_vst + i20*S_v;

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + attn_size;
    const uint slot_stride = fused ? (uint)args.nb_out : state_size_per_snap;

    // replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
    if (FC_gated_delta_net_rep) {
        const int n_r = ((device const int32_t *) n_rep)[i23];

        device const char * pk_ptr  = pk  + i23*args.nb63 + i11*args.nb61;
        device const char * pv_ptr  = pv  + i23*args.nb73 + i21*args.nb71;
        device const char * pgb_ptr = pgb + i23*args.nb83 + i21*args.nb81;

        short r_rep = 0;
        for (int t = 0; t < n_r; t++) {
            device const float * k_t = (device const float *) (pk_ptr  + t*args.nb62);
            device const float * g_t = (device const float *) (pgb_ptr + t*args.nb82);

            const float v_t    = ((device const float *) (pv_ptr + t*args.nb72))[i20];
            const float beta_t = *(device const float *) (pgb_ptr + (args.n_pend + t)*args.nb82);

            // same update as below, without the attention output
            float s_k = 0.0f;

            if (G == 1) {
                if (R == 1 || r_rep == 0) {
                    const float g_exp = exp(g_t[0]);

                    FOR_UNROLL (short j = 0; j < NSG; j++) {
                        const short is = tx*NSG + j;
                        ls[j] *= g_exp;

                        s_k += ls[j]*k_t[is];
                    }
                } else {
                    FOR_UNROLL (short j = 0; j < NSG; j++) {
                        const short is = tx*NSG + j;
                        s_k += ls[j]*k_t[is];
                    }
                }
            } else {
                // KDA
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    ls[j] *= exp(g_t[is]);

                    s_k += ls[j]*k_t[is];
                }
            }

            s_k = simd_sum(s_k);

            const float d = (v_t - s_k)*beta_t;

            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] += k_t[is]*d;
            }
            if (R > 1) {
                if (++r_rep == R) { r_rep = 0; }
            }
        }

        if (args.keep) {
            device float * dst_state = (device float *)state_out + state_out_base;
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                dst_state[is] = ls[j];
            }
        }
    }

    short r_cur = 0;
    for (short t = 0; t < args.ne22; t++) {
        float s_k = 0.0f;

        if (G == 1) {
            if (R == 1 || r_cur == 0) {
                const float g_exp = exp(g_ptr[0]);

                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    ls[j] *= g_exp;

                    s_k = fma(ls[j], k_ptr[is], s_k);   // explicit fma, the same in every iteration (exact batches)
                }
            } else {
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    s_k = fma(ls[j], k_ptr[is], s_k);
                }
            }
        } else {
            // KDA
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] *= exp(g_ptr[is]);

                s_k = fma(ls[j], k_ptr[is], s_k);
            }
        }

        s_k = simd_sum(s_k);

        const float d = (v_ptr[i20] - s_k)*b_ptr[0];

        if (R == 1 || r_cur == R - 1) {
            float y = 0.0f;

            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] = fma(k_ptr[is], d, ls[j]);

                y = fma(ls[j], q_ptr[is], y);
            }

            y = simd_sum(y);

            if (tx == 0) {
                dst_attn[t*args.ne21*S_v] = y*scale;
            }
        } else {
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] = fma(k_ptr[is], d, ls[j]);
            }
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        if (R > 1) {
            if (++r_cur == R) { r_cur = 0; }
        }

        if (K > 1) {
            const int target_slot = (int)args.ne22 - 1 - (int)t;
            if (target_slot >= 0 && target_slot < (int)K) {
                device float * dst_state = (device float *)state_out + (uint)target_slot * slot_stride + state_out_base;
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    dst_state[is] = ls[j];
                }
            }
        }
    }

    // replay with keep: the state output is the state after the replay
    if (K == 1 && !(FC_gated_delta_net_rep && args.keep)) {
        device float * dst_state = (device float *)state_out + state_out_base;
        FOR_UNROLL (short j = 0; j < NSG; j++) {
            const short is = tx*NSG + j;
            dst_state[is] = ls[j];
        }
    }

#undef S_v
#undef S_vst
#undef G
#undef K
#undef R
}

typedef decltype(kernel_gated_delta_net_impl<4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4>;

#else
// a simplified version of the above
// no performance improvement, so keep the above version for now

template<typename T, short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B
    const uint i21 = tgpig.y; // H
    const uint i20 = tgpig.x*NSG + ty;

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    device const float * s_ptr = (device const float *) (s) + (i23*args.ne21 + i21)*S_v*S_v + i20;

    float lsf[NSG];

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        lsf[j] = s_ptr[is*S_v];
    }

    thread T * ls = (thread T *) (lsf);

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr  = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr  = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    for (short t = 0; t < args.ne22; t++) {
        device const T * qt_ptr = (device const T *) (q_ptr);
        device const T * kt_ptr = (device const T *) (k_ptr);
        device const T * gt_ptr = (device const T *) (g_ptr);

        if (G == 1) {
            *ls *= exp(g_ptr[0]);
        } else {
            // KDA
            *ls *= exp(gt_ptr[tx]);
        }

        const float s_k = simd_sum(dot(*ls, kt_ptr[tx]));

        const float d = (v_ptr[i20] - s_k)*b_ptr[0];

        *ls += kt_ptr[tx]*d;

        const float y = simd_sum(dot(*ls, qt_ptr[tx]));

        if (tx == 0) {
            *dst_attn = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        dst_attn += args.ne21*S_v;
    }

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + args.ne23*args.ne22*args.ne21*S_v;
    const uint slot_stride = fused ? (uint)args.nb_out : S_v*S_v;

    device float * dst_state  = (device float *)state_out + (i23*args.ne21 + i21)*slot_stride + i20;
    device T     * dstt_state = (device T     *) (dst_state);

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        dst_state[is*S_v] = lsf[j];
    }

#undef S_v
#undef S_vst
#undef G
}

typedef decltype(kernel_gated_delta_net_impl<float4, 4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float,  1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float2, 2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float4, 4>;
#endif

// Chunked (WY form) gated delta rule for long batches: C tokens per step (16 or 32) with simdgroup 8x8 matrices in f32;
//   the state [128 k, 32 v] of the threadgroup's slice lives in registers for the whole batch. The chunk algebra follows
//   gdn_recur_chunk16_kernel of Anemll Forge (MIT, research/qwen4/m6_ane/q4_dense_kernels.metal), reorganised for
//   occupancy: q and k are read from device memory by the matrix loads (no staging), W = T diag(b e^G) K is never formed
//   (v_new = T (b v - b e^G (K S))), the e^G factors scale rows of Cx32 tiles instead of Cx128 ones, and the buffers are
//   reused (K S becomes b v - b e^G K S in place, Q K^T takes the place of A once T is known): threadgroup memory
//   ~5 KB (C = 16) or ~14 KB (C = 32) instead of ~23 KB.
//   Only S_v = 128 and a scalar gate (G = 1). The replay, the tail (< C tokens) and the snapshots of the last K tokens
//   run the sequential update with the same arithmetic as kernel_gated_delta_net_impl, through the state output slice
//   of the threadgroup (each threadgroup only reads and writes its own 32 rows).
// grid (H_v, S_v/32, n_seqs), threadgroup (32, 4): simdgroup sg holds the columns v0 + sg*8 .. +8
template<short C>
kernel void kernel_gated_delta_net_chunk_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int SV = 128;
    constexpr short NT = C/8;   // 8x8 tiles per side of a CxC matrix
#define K FC_gated_delta_net_K

    const uint i23 = tgpig.z;      // seq
    const uint h   = tgpig.x;      // v head
    const uint v0  = tgpig.y*32;   // first state row (v) of this threadgroup
    const uint tid = (uint)sgitg*32 + tiisg;

    const uint i01 = h % args.ne01;
    const uint i11 = h % args.ne11;
    const int  H   = args.ne21;
    const int  T   = args.ne22;

    const float scale = 1.0f / sqrt((float)SV);

    threadgroup float * tu    = shmem;          // [C][32]  K S -> b v - b e^G K S -> v_new -> v_new e^(G_last - G)
    threadgroup float * tA    = tu    + C*32;   // [C][C]   A, then masked Q K^T
    threadgroup float * tT    = tA    + C*C;    // [C][C]   (I + A)^-1
    threadgroup float * tdg   = tT    + C*C;    // [NT+1][8][8] diag(scale e^G) per row tile; diag(e^G_last)
    threadgroup float * tg    = tdg   + (NT + 1)*64;  // [C]  cumulative log decay
    threadgroup float * tb    = tg    + C;            // [C]  beta

    device const float * q_base = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_base = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_base = (device const float *) (v + i23*args.nb23 + h*args.nb21);
    device const float * b_base = (device const float *) (b) + (i23*T*H + h);
    device const float * g_base = (device const float *) (g) + (i23*T*H + h);

    device float * dst_attn = (device float *) (dst) + (i23*T*H + h)*SV;

    const uint attn_size           = T*H*SV*args.ne23;
    const uint state_size_per_snap = SV*FC_gated_delta_net_svst*H*args.ne23;
    const bool fused               = args.nb_out > 0;
    device float * state_out       = fused ? (device float *) dst_fuse : (device float *) dst + attn_size;
    const uint slot_stride         = fused ? (uint) args.nb_out : state_size_per_snap;
    const uint state_base          = (i23*H + h)*SV*FC_gated_delta_net_svst;   // + v*SV + k
    device float * scratch         = state_out + state_base;   // slot 0 slice of this threadgroup: rows v0 .. v0+32

    const uint k_off = (uint) tiisg*4;

    // chunks: leave the snapshot tokens (K > 1) and the remainder to the sequential tail
    const int t_chunks = (max(K > 1 ? T - K : T, 0) / C) * C;

    device const float * s_src = (device const float *) (s) + state_base;

    // replay of the pending tokens (see ggml_gated_delta_net_ext), sequential, into the scratch slice
    if (FC_gated_delta_net_rep) {
        const int n_r = ((device const int32_t *) n_rep)[i23];
        device const char * pk_ptr  = pk  + i23*args.nb63 + i11*args.nb61;
        device const char * pv_ptr  = pv  + i23*args.nb73 + h*args.nb71;
        device const char * pgb_ptr = pgb + i23*args.nb83 + h*args.nb81;
        for (short rl = 0; rl < 8; ++rl) {
            const uint dv = v0 + (uint) sgitg*8 + rl;
            device const float * src = s_src + dv*SV + k_off;
            float ls[4] = { src[0], src[1], src[2], src[3] };
            for (int t = 0; t < n_r; t++) {
                device const float * k_t = (device const float *) (pk_ptr + t*args.nb62) + k_off;
                const float g_exp  = exp(((device const float *) (pgb_ptr + t*args.nb82))[0]);
                const float v_t    = ((device const float *) (pv_ptr + t*args.nb72))[dv];
                const float beta_t = *(device const float *) (pgb_ptr + (args.n_pend + t)*args.nb82);
                float s_k = 0.0f;
                for (short j = 0; j < 4; j++) { ls[j] *= g_exp; s_k += ls[j]*k_t[j]; }
                s_k = simd_sum(s_k);
                const float d = (v_t - s_k)*beta_t;
                for (short j = 0; j < 4; j++) { ls[j] += k_t[j]*d; }
            }
            device float * ds = scratch + dv*SV + k_off;
            ds[0] = ls[0]; ds[1] = ls[1]; ds[2] = ls[2]; ds[3] = ls[3];
        }
        threadgroup_barrier(mem_flags::mem_device);
        s_src = scratch;
    }

    simdgroup_float8x8 S[16];   // S[dt]: rows k = dt*8 .. +8, columns v = sgitg*8 .. +8 (memory is [v][k]: transposed load)
    for (short dt = 0; dt < 16; ++dt) {
        simdgroup_load(S[dt], s_src + (v0 + sgitg*8)*SV + dt*8, SV, 0, true);
    }
    for (uint i = tid; i < (NT + 1)*64; i += 128) { tdg[i] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t0 = 0; t0 < t_chunks; t0 += C) {
        device const float * kc = k_base + t0*args.ns12;
        device const float * qc = q_base + t0*args.ns02;

        // 1. cumulative log decay and beta (one simdgroup)
        if (sgitg == 0) {
            const float gv = tiisg < C ? g_base[(t0 + tiisg)*H] : 0.0f;
            const float gc = simd_prefix_inclusive_sum(gv);
            if (tiisg < C) {
                tg[tiisg] = gc;
                tb[tiisg] = b_base[(t0 + tiisg)*H];
            }
        }

        // 2. K K^T, lower tiles only (the upper ones are masked out)
        for (short tt = sgitg; tt < NT*NT; tt += 4) {
            const short ti = tt / NT;
            const short tj = tt % NT;
            if (tj > ti) { continue; }
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
            for (short dt = 0; dt < 16; ++dt) {
                simdgroup_float8x8 mk, mkT;
                simdgroup_load(mk,  kc + (ti*8)*args.ns12 + dt*8, args.ns12, 0, false);
                simdgroup_load(mkT, kc + (tj*8)*args.ns12 + dt*8, args.ns12, 0, true);
                simdgroup_multiply_accumulate(acc, mk, mkT, acc);
            }
            simdgroup_store(acc, tA + (ti*8)*C + tj*8, C, 0, false);
        }

        // 3. X = K S (C x 8 per simdgroup) -> tu
        for (short ct = 0; ct < NT; ++ct) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
            for (short dt = 0; dt < 16; ++dt) {
                simdgroup_float8x8 mk;
                simdgroup_load(mk, kc + (ct*8)*args.ns12 + dt*8, args.ns12, 0, false);
                simdgroup_multiply_accumulate(acc, mk, S[dt], acc);
            }
            simdgroup_store(acc, tu + (ct*8)*32 + sgitg*8, 32, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. A = strict_tril(K K^T) b_i e^(G_i - G_j); Y = b v - b e^G X (in place); diagonals
        for (short m = 0; m < C*C/128; ++m) {
            const int idx = m*128 + tid;
            const int i = idx / C;
            const int j = idx % C;
            tA[idx] = (i > j) ? tA[idx] * tb[i] * exp(tg[i] - tg[j]) : 0.0f;
        }
        for (short m = 0; m < C/4; ++m) {
            const int idx = m*128 + tid;
            const int row = idx >> 5;
            const int col = idx & 31;
            tu[idx] = tb[row] * (v_base[(t0 + row)*args.ns22 + v0 + col] - exp(tg[row]) * tu[idx]);
        }
        if (tid < (uint) C) { tdg[(tid >> 3)*64 + (tid & 7)*9] = exp(tg[tid]) * scale; }
        if (tid < 8)        { tdg[NT*64 + tid*9] = exp(tg[C - 1]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. T = (I + A)^-1, forward substitution, one column per thread (no cross-thread dependency)
        if (tid < (uint) C) {
            const int j = tid;
            for (int i = 0; i < j; ++i) { tT[i*C + j] = 0.0f; }
            tT[j*C + j] = 1.0f;
            for (int i = j + 1; i < C; ++i) {
                float acc = 0.0f;
                for (int m = j; m < i; ++m) { acc = fma(tA[i*C + m], tT[m*C + j], acc); }
                tT[i*C + j] = -acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6. Q K^T (lower tiles) -> tA; v_new = T Y (C x 8 per simdgroup) in registers
        for (short tt = sgitg; tt < NT*NT; tt += 4) {
            const short ti = tt / NT;
            const short tj = tt % NT;
            if (tj > ti) { continue; }
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
            for (short dt = 0; dt < 16; ++dt) {
                simdgroup_float8x8 mq, mkT;
                simdgroup_load(mq,  qc + (ti*8)*args.ns02 + dt*8, args.ns02, 0, false);
                simdgroup_load(mkT, kc + (tj*8)*args.ns12 + dt*8, args.ns12, 0, true);
                simdgroup_multiply_accumulate(acc, mq, mkT, acc);
            }
            simdgroup_store(acc, tA + (ti*8)*C + tj*8, C, 0, false);
        }
        simdgroup_float8x8 vn[NT];
        for (short ct = 0; ct < NT; ++ct) {
            vn[ct] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            for (short kt = 0; kt <= ct; ++kt) {   // T is lower triangular
                simdgroup_float8x8 ma, mb;
                simdgroup_load(ma, tT + (ct*8)*C + kt*8, C, 0, false);
                simdgroup_load(mb, tu + (kt*8)*32 + sgitg*8, 32, 0, false);
                simdgroup_multiply_accumulate(vn[ct], ma, mb, vn[ct]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short ct = 0; ct < NT; ++ct) {
            simdgroup_store(vn[ct], tu + (ct*8)*32 + sgitg*8, 32, 0, false);
        }
        // QK mask: tril(Q K^T) e^(G_i - G_j) scale
        for (short m = 0; m < C*C/128; ++m) {
            const int idx = m*128 + tid;
            const int i = idx / C;
            const int j = idx % C;
            tA[idx] = (i >= j) ? tA[idx] * exp(tg[i] - tg[j]) * scale : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 7. O = diag(scale e^G) (Q S) + QK v_new, straight to dst
        for (short ct = 0; ct < NT; ++ct) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
            for (short dt = 0; dt < 16; ++dt) {
                simdgroup_float8x8 mq;
                simdgroup_load(mq, qc + (ct*8)*args.ns02 + dt*8, args.ns02, 0, false);
                simdgroup_multiply_accumulate(acc, mq, S[dt], acc);
            }
            simdgroup_float8x8 md;
            simdgroup_load(md, tdg + ct*64, 8, 0, false);
            simdgroup_multiply(acc, md, acc);
            for (short kt = 0; kt <= ct; ++kt) {
                simdgroup_float8x8 mqk;
                simdgroup_load(mqk, tA + (ct*8)*C + kt*8, C, 0, false);
                simdgroup_multiply_accumulate(acc, mqk, vn[kt], acc);
            }
            simdgroup_store(acc, dst_attn + (t0 + ct*8)*H*SV + v0 + sgitg*8, H*SV, 0, false);
        }

        // 8. S = e^G_last S + K^T diag(e^(G_last - G)) v_new (each simdgroup scales its own columns of v_new)
        for (short m = 0; m < C*8/32; ++m) {
            const int e   = m*32 + tiisg;      // element of this simdgroup's C x 8 slice
            const int row = e >> 3;
            const int col = sgitg*8 + (e & 7);
            tu[row*32 + col] *= exp(tg[C - 1] - tg[row]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (short ct = 0; ct < NT; ++ct) {
            simdgroup_load(vn[ct], tu + (ct*8)*32 + sgitg*8, 32, 0, false);
        }
        simdgroup_float8x8 mdl;
        simdgroup_load(mdl, tdg + NT*64, 8, 0, false);
        for (short dt = 0; dt < 16; ++dt) {
            simdgroup_multiply(S[dt], mdl, S[dt]);
            for (short ct = 0; ct < NT; ++ct) {
                simdgroup_float8x8 mkT;
                simdgroup_load(mkT, kc + (ct*8)*args.ns12 + dt*8, args.ns12, 0, true);
                simdgroup_multiply_accumulate(S[dt], mkT, vn[ct], S[dt]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // state to the scratch slice [v][k], then the sequential tail (remainder and snapshots) and the final state
    for (short dt = 0; dt < 16; ++dt) {
        simdgroup_store(S[dt], scratch + (v0 + sgitg*8)*SV + dt*8, SV, 0, true);
    }
    threadgroup_barrier(mem_flags::mem_device);

    for (short rl = 0; rl < 8; ++rl) {
        const uint dv = v0 + (uint) sgitg*8 + rl;
        device float * row = scratch + dv*SV + k_off;
        float ls[4] = { row[0], row[1], row[2], row[3] };
        for (int t = t_chunks; t < T; t++) {
            device const float * k_t = k_base + t*args.ns12 + k_off;
            device const float * q_t = q_base + t*args.ns02 + k_off;
            const float g_exp = exp(g_base[t*H]);
            float s_k = 0.0f;
            for (short j = 0; j < 4; j++) { ls[j] *= g_exp; s_k = fma(ls[j], k_t[j], s_k); }
            s_k = simd_sum(s_k);
            const float d = (v_base[t*args.ns22 + dv] - s_k)*b_base[t*H];
            float y = 0.0f;
            for (short j = 0; j < 4; j++) { ls[j] = fma(k_t[j], d, ls[j]); y = fma(ls[j], q_t[j], y); }
            y = simd_sum(y);
            if (tiisg == 0) { dst_attn[t*H*SV + dv] = y*scale; }
            if (K > 1) {
                const int slot = T - 1 - t;
                if (slot >= 0 && slot < K) {
                    device float * ds = state_out + (uint) slot*slot_stride + state_base + dv*SV + k_off;
                    ds[0] = ls[0]; ds[1] = ls[1]; ds[2] = ls[2]; ds[3] = ls[3];
                }
            }
        }
        if (K == 1) {
            row[0] = ls[0]; row[1] = ls[1]; row[2] = ls[2]; row[3] = ls[3];
        }
    }
#undef K
}

typedef decltype(kernel_gated_delta_net_chunk_impl<16>) kernel_gated_delta_net_chunk_t;

template [[host_name("kernel_gated_delta_net_chunk16_f32")]] kernel kernel_gated_delta_net_chunk_t kernel_gated_delta_net_chunk_impl<16>;
template [[host_name("kernel_gated_delta_net_chunk32_f32")]] kernel kernel_gated_delta_net_chunk_t kernel_gated_delta_net_chunk_impl<32>;

// Previous layout of the 16-token chunked kernel (8d239ea61), kept to compare on the A20: GGML_METAL_GDN_CHUNK_C=1.
// Chunked (WY form) gated delta rule for long batches: 16 tokens per step with simdgroup 8x8 matrices in f32; the state
//   [128 k, 32 v] of the threadgroup's slice lives in registers for the whole batch. The chunk algebra follows
//   gdn_recur_chunk16_kernel of Anemll Forge (MIT, research/qwen4/m6_ane/q4_dense_kernels.metal), reorganised for
//   occupancy: q and k are read from device memory by the matrix loads (no staging), W = T diag(b e^G) K is never formed
//   (v_new = T (b v - b e^G (K S))) and the e^G factors scale rows of 16x32 tiles instead of 16x128 ones, so the
//   threadgroup memory is ~6 KB instead of ~23 KB.
//   Only S_v = 128 and a scalar gate (G = 1). The replay, the tail (< 16 tokens) and the snapshots of the last K tokens
//   run the sequential update with the same arithmetic as kernel_gated_delta_net_impl, through the state output slice
//   of the threadgroup (each threadgroup only reads and writes its own 32 rows).
// grid (H_v, S_v/32, n_seqs), threadgroup (32, 4): simdgroup sg holds the columns v0 + sg*8 .. +8
kernel void kernel_gated_delta_net_chunk16v1_f32(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int C  = 16;
    constexpr int SV = 128;
#define K FC_gated_delta_net_K

    const uint i23 = tgpig.z;      // seq
    const uint h   = tgpig.x;      // v head
    const uint v0  = tgpig.y*32;   // first state row (v) of this threadgroup
    const uint tid = (uint)sgitg*32 + tiisg;

    const uint i01 = h % args.ne01;
    const uint i11 = h % args.ne11;
    const int  H   = args.ne21;
    const int  T   = args.ne22;

    const float scale = 1.0f / sqrt((float)SV);

    threadgroup float * tu    = shmem;          // [16][32]  b v - b e^G (K S), then v_new
    threadgroup float * tx    = tu    + 512;    // [16][32]  K S
    threadgroup float * tA    = tx    + 512;    // [16][16]  A
    threadgroup float * tT    = tA    + 256;    // [16][16]  (I + A)^-1
    threadgroup float * tQK   = tT    + 256;    // [16][16]  masked Q K^T
    threadgroup float * tdg   = tQK   + 256;    // [3][8][8] diag(scale e^G) rows 0-7, 8-15; diag(e^G_last)
    threadgroup float * tg    = tdg   + 192;    // [16]  cumulative log decay
    threadgroup float * tb    = tg    + 16;     // [16]  beta

    device const float * q_base = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_base = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_base = (device const float *) (v + i23*args.nb23 + h*args.nb21);
    device const float * b_base = (device const float *) (b) + (i23*T*H + h);
    device const float * g_base = (device const float *) (g) + (i23*T*H + h);

    device float * dst_attn = (device float *) (dst) + (i23*T*H + h)*SV;

    const uint attn_size           = T*H*SV*args.ne23;
    const uint state_size_per_snap = SV*FC_gated_delta_net_svst*H*args.ne23;
    const bool fused               = args.nb_out > 0;
    device float * state_out       = fused ? (device float *) dst_fuse : (device float *) dst + attn_size;
    const uint slot_stride         = fused ? (uint) args.nb_out : state_size_per_snap;
    const uint state_base          = (i23*H + h)*SV*FC_gated_delta_net_svst;   // + v*SV + k
    device float * scratch         = state_out + state_base;   // slot 0 slice of this threadgroup: rows v0 .. v0+32

    const uint k_off = (uint) tiisg*4;

    // chunks: leave the snapshot tokens (K > 1) and the remainder to the sequential tail
    const int t_chunks = (max(K > 1 ? T - K : T, 0) / C) * C;

    device const float * s_src = (device const float *) (s) + state_base;

    // replay of the pending tokens (see ggml_gated_delta_net_ext), sequential, into the scratch slice
    if (FC_gated_delta_net_rep) {
        const int n_r = ((device const int32_t *) n_rep)[i23];
        device const char * pk_ptr  = pk  + i23*args.nb63 + i11*args.nb61;
        device const char * pv_ptr  = pv  + i23*args.nb73 + h*args.nb71;
        device const char * pgb_ptr = pgb + i23*args.nb83 + h*args.nb81;
        for (short rl = 0; rl < 8; ++rl) {
            const uint dv = v0 + (uint) sgitg*8 + rl;
            device const float * src = s_src + dv*SV + k_off;
            float ls[4] = { src[0], src[1], src[2], src[3] };
            for (int t = 0; t < n_r; t++) {
                device const float * k_t = (device const float *) (pk_ptr + t*args.nb62) + k_off;
                const float g_exp  = exp(((device const float *) (pgb_ptr + t*args.nb82))[0]);
                const float v_t    = ((device const float *) (pv_ptr + t*args.nb72))[dv];
                const float beta_t = *(device const float *) (pgb_ptr + (args.n_pend + t)*args.nb82);
                float s_k = 0.0f;
                for (short j = 0; j < 4; j++) { ls[j] *= g_exp; s_k += ls[j]*k_t[j]; }
                s_k = simd_sum(s_k);
                const float d = (v_t - s_k)*beta_t;
                for (short j = 0; j < 4; j++) { ls[j] += k_t[j]*d; }
            }
            device float * ds = scratch + dv*SV + k_off;
            ds[0] = ls[0]; ds[1] = ls[1]; ds[2] = ls[2]; ds[3] = ls[3];
        }
        threadgroup_barrier(mem_flags::mem_device);
        s_src = scratch;
    }

    simdgroup_float8x8 S[16];   // S[dt]: rows k = dt*8 .. +8, columns v = sgitg*8 .. +8 (memory is [v][k]: transposed load)
    for (short dt = 0; dt < 16; ++dt) {
        simdgroup_load(S[dt], s_src + (v0 + sgitg*8)*SV + dt*8, SV, 0, true);
    }
    for (uint i = tid; i < 192; i += 128) { tdg[i] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short ti = sgitg >> 1;
    const short tj = sgitg & 1;

    for (int t0 = 0; t0 < t_chunks; t0 += C) {
        device const float * kc = k_base + t0*args.ns12;
        device const float * qc = q_base + t0*args.ns02;

        // 1. cumulative log decay and beta (one simdgroup)
        if (sgitg == 0) {
            const float gv = tiisg < C ? g_base[(t0 + tiisg)*H] : 0.0f;
            const float gc = simd_prefix_inclusive_sum(gv);
            if (tiisg < C) {
                tg[tiisg] = gc;
                tb[tiisg] = b_base[(t0 + tiisg)*H];
            }
        }

        // 2. K K^T and Q K^T tiles (rows ti, columns tj) straight from device memory
        {
            simdgroup_float8x8 accA  = make_filled_simdgroup_matrix<float, 8>(0.0f);
            simdgroup_float8x8 accQK = make_filled_simdgroup_matrix<float, 8>(0.0f);
            for (short dt = 0; dt < 16; ++dt) {
                simdgroup_float8x8 mk, mq, mkT;
                simdgroup_load(mk,  kc + (ti*8)*args.ns12 + dt*8, args.ns12, 0, false);
                simdgroup_load(mq,  qc + (ti*8)*args.ns02 + dt*8, args.ns02, 0, false);
                simdgroup_load(mkT, kc + (tj*8)*args.ns12 + dt*8, args.ns12, 0, true);
                simdgroup_multiply_accumulate(accA,  mk, mkT, accA);
                simdgroup_multiply_accumulate(accQK, mq, mkT, accQK);
            }
            simdgroup_store(accA,  tA  + (ti*8)*C + tj*8, C, 0, false);
            simdgroup_store(accQK, tQK + (ti*8)*C + tj*8, C, 0, false);
        }

        // 3. X = K S (16 x 8 per simdgroup)
        for (short ct = 0; ct < 2; ++ct) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
            for (short dt = 0; dt < 16; ++dt) {
                simdgroup_float8x8 mk;
                simdgroup_load(mk, kc + (ct*8)*args.ns12 + dt*8, args.ns12, 0, false);
                simdgroup_multiply_accumulate(acc, mk, S[dt], acc);
            }
            simdgroup_store(acc, tx + (ct*8)*32 + sgitg*8, 32, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. masks and decays: A = strict_tril(K K^T) b_i e^(G_i - G_j); QK = tril(Q K^T) e^(G_i - G_j) scale;
        //    Y = b v - b e^G X; diagonals
        for (short m = 0; m < 2; ++m) {
            const int idx = m*128 + tid;
            const int i = idx >> 4;
            const int j = idx & 15;
            const float e = exp(tg[i] - tg[j]);
            tA [idx] = (i >  j) ? tA [idx] * tb[i] * e   : 0.0f;
            tQK[idx] = (i >= j) ? tQK[idx] * e * scale : 0.0f;
        }
        for (short m = 0; m < 4; ++m) {
            const int idx = m*128 + tid;
            const int row = idx >> 5;
            const int col = idx & 31;
            tu[idx] = tb[row] * (v_base[(t0 + row)*args.ns22 + v0 + col] - exp(tg[row]) * tx[idx]);
        }
        if (tid < 16) { tdg[(tid >> 3)*64 + (tid & 7)*9] = exp(tg[tid]) * scale; }
        if (tid < 8)   { tdg[128 + tid*9] = exp(tg[C - 1]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. T = (I + A)^-1, forward substitution, one column per thread
        if (tid < (uint) C) {
            const int j = tid;
            for (int i = 0; i < j; ++i) { tT[i*C + j] = 0.0f; }
            tT[j*C + j] = 1.0f;
            for (int i = j + 1; i < C; ++i) {
                float acc = 0.0f;
                for (int m = j; m < i; ++m) { acc = fma(tA[i*C + m], tT[m*C + j], acc); }
                tT[i*C + j] = -acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6. v_new = T Y (16 x 8 per simdgroup), kept in registers and written back to tu
        simdgroup_float8x8 vn[2];
        for (short ct = 0; ct < 2; ++ct) {
            vn[ct] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            for (short kt = 0; kt < 2; ++kt) {
                simdgroup_float8x8 ma, mb;
                simdgroup_load(ma, tT + (ct*8)*C + kt*8, C, 0, false);
                simdgroup_load(mb, tu + (kt*8)*32 + sgitg*8, 32, 0, false);
                simdgroup_multiply_accumulate(vn[ct], ma, mb, vn[ct]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short ct = 0; ct < 2; ++ct) {
            simdgroup_store(vn[ct], tu + (ct*8)*32 + sgitg*8, 32, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 7. O = diag(scale e^G) (Q S) + QK v_new, straight to dst
        for (short ct = 0; ct < 2; ++ct) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
            for (short dt = 0; dt < 16; ++dt) {
                simdgroup_float8x8 mq;
                simdgroup_load(mq, qc + (ct*8)*args.ns02 + dt*8, args.ns02, 0, false);
                simdgroup_multiply_accumulate(acc, mq, S[dt], acc);
            }
            simdgroup_float8x8 md;
            simdgroup_load(md, tdg + ct*64, 8, 0, false);
            simdgroup_multiply(acc, md, acc);
            for (short kt = 0; kt < 2; ++kt) {
                simdgroup_float8x8 mqk, mv;
                simdgroup_load(mqk, tQK + (ct*8)*C + kt*8, C, 0, false);
                simdgroup_load(mv,  tu  + (kt*8)*32 + sgitg*8, 32, 0, false);
                simdgroup_multiply_accumulate(acc, mqk, mv, acc);
            }
            simdgroup_store(acc, dst_attn + (t0 + ct*8)*H*SV + v0 + sgitg*8, H*SV, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 8. S = e^G_last S + K^T diag(e^(G_last - G)) v_new
        for (short m = 0; m < 4; ++m) {
            const int idx = m*128 + tid;
            tu[idx] *= exp(tg[C - 1] - tg[idx >> 5]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 mdl;
        simdgroup_load(mdl, tdg + 128, 8, 0, false);
        simdgroup_float8x8 mv0, mv1;
        simdgroup_load(mv0, tu + 0*32 + sgitg*8, 32, 0, false);
        simdgroup_load(mv1, tu + 8*32 + sgitg*8, 32, 0, false);
        for (short dt = 0; dt < 16; ++dt) {
            simdgroup_multiply(S[dt], mdl, S[dt]);
            simdgroup_float8x8 mkT;
            simdgroup_load(mkT, kc + 0*args.ns12 + dt*8, args.ns12, 0, true);
            simdgroup_multiply_accumulate(S[dt], mkT, mv0, S[dt]);
            simdgroup_load(mkT, kc + 8*args.ns12 + dt*8, args.ns12, 0, true);
            simdgroup_multiply_accumulate(S[dt], mkT, mv1, S[dt]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // state to the scratch slice [v][k], then the sequential tail (remainder and snapshots) and the final state
    for (short dt = 0; dt < 16; ++dt) {
        simdgroup_store(S[dt], scratch + (v0 + sgitg*8)*SV + dt*8, SV, 0, true);
    }
    threadgroup_barrier(mem_flags::mem_device);

    for (short rl = 0; rl < 8; ++rl) {
        const uint dv = v0 + (uint) sgitg*8 + rl;
        device float * row = scratch + dv*SV + k_off;
        float ls[4] = { row[0], row[1], row[2], row[3] };
        for (int t = t_chunks; t < T; t++) {
            device const float * k_t = k_base + t*args.ns12 + k_off;
            device const float * q_t = q_base + t*args.ns02 + k_off;
            const float g_exp = exp(g_base[t*H]);
            float s_k = 0.0f;
            for (short j = 0; j < 4; j++) { ls[j] *= g_exp; s_k = fma(ls[j], k_t[j], s_k); }
            s_k = simd_sum(s_k);
            const float d = (v_base[t*args.ns22 + dv] - s_k)*b_base[t*H];
            float y = 0.0f;
            for (short j = 0; j < 4; j++) { ls[j] = fma(k_t[j], d, ls[j]); y = fma(ls[j], q_t[j], y); }
            y = simd_sum(y);
            if (tiisg == 0) { dst_attn[t*H*SV + dv] = y*scale; }
            if (K > 1) {
                const int slot = T - 1 - t;
                if (slot >= 0 && slot < K) {
                    device float * ds = state_out + (uint) slot*slot_stride + state_base + dv*SV + k_off;
                    ds[0] = ls[0]; ds[1] = ls[1]; ds[2] = ls[2]; ds[3] = ls[3];
                }
            }
        }
        if (K == 1) {
            row[0] = ls[0]; row[1] = ls[1]; row[2] = ls[2]; row[3] = ls[3];
        }
    }
#undef K
}

// 2-Pass Parallel Chunk-16 Gated DeltaNet (GGML_METAL_GDN_CHUNK_C=2):
//   Pass 1 (grid: n_chunks x H_v x n_seqs): computes gc, K*K^T, Q*K^T, A, T=(I+A)^-1, QK ONCE per head
//   across all chunks in parallel with coalesced float4 staging of K/Q (11.4 KB shmem -> high occupancy).
//   Pass 2 (grid: H_v x 4 x n_seqs): runs only the recurrent S update and O projection with K/Q staged once
//   per chunk in shmem (only 4 threadgroup barriers/chunk, zero 32 KB-strided device loads, zero 4x redundant work).
kernel void kernel_gated_delta_net_chunk16_prep_f32(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * g,
        device const char * b,
        device       char * ws_buf,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int C = 16;
    constexpr int SV = 128;
#define K FC_gated_delta_net_K

    const uint ic  = tgpig.x; // chunk index
    const uint h   = tgpig.y; // v head
    const uint i23 = tgpig.z; // seq
    const uint tid = (uint) sgitg * 32 + tiisg;

    const int H = args.ne21;
    const int T = args.ne22;
    const int t_chunks = (max(K > 1 ? T - K : T, 0) / C) * C;
    const int n_chunks = t_chunks / C;
    const int t0 = (int) ic * C;
    if ((int) ic >= n_chunks) {
        return;
    }

    const uint i01 = h % args.ne01;
    const uint i11 = h % args.ne11;
    const float scale = 1.0f / sqrt((float) SV);

    threadgroup float * sk  = shmem;        // [16][64] = 1024 floats (4 KB)
    threadgroup float * sq  = sk  + 1024;   // [16][64] = 1024 floats (4 KB)
    threadgroup float * tA  = sq  + 1024;   // [16][16] = 256 floats  (1 KB)
    threadgroup float * tQK = tA  + 256;    // [16][16] = 256 floats  (1 KB)
    threadgroup float * tT  = tQK + 256;    // [16][16] = 256 floats  (1 KB)
    threadgroup float * tg  = tT  + 256;    // [16]
    threadgroup float * tb  = tg  + 16;     // [16]

    device const float * qc     = (device const float *) (q + i23 * args.nb03 + i01 * args.nb01) + (uint64_t) t0 * args.ns02;
    device const float * kc     = (device const float *) (k + i23 * args.nb13 + i11 * args.nb11) + (uint64_t) t0 * args.ns12;
    device const float * g_base = (device const float *) (g) + (i23 * T * H + h);
    device const float * b_base = (device const float *) (b) + (i23 * T * H + h);

    if (sgitg == 0) {
        const float gv = tiisg < C ? g_base[(t0 + tiisg) * H] : 0.0f;
        const float gc = simd_prefix_inclusive_sum(gv);
        if (tiisg < C) {
            tg[tiisg] = gc;
            tb[tiisg] = b_base[(t0 + tiisg) * H];
        }
    }

    const short ti = sgitg >> 1;
    const short tj = sgitg & 1;

    simdgroup_float8x8 accA  = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 accQK = make_filled_simdgroup_matrix<float, 8>(0.0f);

    // Stage K and Q in two 64-col halves (11.4 KB shmem total) with coalesced float4 loads
    for (int half_k = 0; half_k < 2; ++half_k) {
        const int k_col = half_k * 64;
        for (int m = 0; m < 2; ++m) {
            const int idx4 = m * 128 + tid;
            const int r    = idx4 >> 4; // 0..15
            const int c4   = idx4 & 15; // 0..15
            ((threadgroup float4 *) sk)[idx4] = ((device const float4 *) (kc + (uint64_t) r * args.ns12 + k_col))[c4];
            ((threadgroup float4 *) sq)[idx4] = ((device const float4 *) (qc + (uint64_t) r * args.ns02 + k_col))[c4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tj <= ti) {
            for (short dt = 0; dt < 8; ++dt) {
                simdgroup_float8x8 mk, mq, mkT;
                simdgroup_load(mk,  sk + (ti * 8) * 64 + dt * 8, 64, 0, false);
                simdgroup_load(mq,  sq + (ti * 8) * 64 + dt * 8, 64, 0, false);
                simdgroup_load(mkT, sk + (tj * 8) * 64 + dt * 8, 64, 0, true);
                simdgroup_multiply_accumulate(accA,  mk, mkT, accA);
                simdgroup_multiply_accumulate(accQK, mq, mkT, accQK);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(accA,  tA  + (ti * 8) * C + tj * 8, C, 0, false);
    simdgroup_store(accQK, tQK + (ti * 8) * C + tj * 8, C, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short m = 0; m < 2; ++m) {
        const int idx = m * 128 + tid;
        const int i = idx >> 4;
        const int j = idx & 15;
        const float e = (i >= j) ? exp(tg[i] - tg[j]) : 0.0f;
        tA [idx] = (i >  j) ? tA [idx] * tb[i] * e : 0.0f;
        tQK[idx] = (i >= j) ? tQK[idx] * e * scale : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < (uint) C) {
        const int j = tid;
        for (int i = 0; i < j; ++i) { tT[i * C + j] = 0.0f; }
        tT[j * C + j] = 1.0f;
        for (int i = j + 1; i < C; ++i) {
            float acc = 0.0f;
            for (int m = j; m < i; ++m) { acc = fma(tA[i * C + m], tT[m * C + j], acc); }
            tT[i * C + j] = -acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float4 * ws4 = (device float4 *) ((device float *) ws_buf + (uint64_t)((i23 * H + h) * n_chunks + ic) * 544);
    if (tid < 64) {
        ws4[tid] = ((threadgroup float4 *) tT)[tid];
    } else {
        ws4[tid] = ((threadgroup float4 *) tQK)[tid - 64];
    }
    if (tid < 4) {
        ws4[128 + tid] = ((threadgroup float4 *) tg)[tid];
    } else if (tid < 8) {
        ws4[128 + tid] = ((threadgroup float4 *) tb)[tid - 4];
    }
#undef K
}

kernel void kernel_gated_delta_net_chunk16_recur_f32(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        device const char * ws_buf,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int C  = 16;
    constexpr int SV = 128;
#define K FC_gated_delta_net_K

    const uint i23 = tgpig.z;
    const uint h   = tgpig.x;
    const uint v0  = tgpig.y * 32;
    const uint tid = (uint) sgitg * 32 + tiisg;

    const uint i01 = h % args.ne01;
    const uint i11 = h % args.ne11;
    const int  H   = args.ne21;
    const int  T   = args.ne22;

    const float scale = 1.0f / sqrt((float) SV);

    threadgroup float * sk  = shmem;        // [16][128] = 2048 floats (8 KB)
    threadgroup float * sq  = sk  + 2048;   // [16][128] = 2048 floats (8 KB)
    threadgroup float * tu  = sq  + 2048;   // [16][32]  = 512 floats  (2 KB)
    threadgroup float * tT  = tu  + 512;    // [16][16]  = 256 floats  (1 KB)
    threadgroup float * tQK = tT  + 256;    // [16][16]  = 256 floats  (1 KB)
    threadgroup float * tdg = tQK + 256;    // [3][8][8] = 192 floats
    threadgroup float * tg  = tdg + 192;    // [16]
    threadgroup float * tb  = tg  + 16;     // [16]

    device const float * q_base = (device const float *) (q + i23 * args.nb03 + i01 * args.nb01);
    device const float * k_base = (device const float *) (k + i23 * args.nb13 + i11 * args.nb11);
    device const float * v_base = (device const float *) (v + i23 * args.nb23 + h   * args.nb21);
    device const float * b_base = (device const float *) (b) + (i23 * T * H + h);
    device const float * g_base = (device const float *) (g) + (i23 * T * H + h);

    device float * dst_attn = (device float *) (dst) + (i23 * T * H + h) * SV;

    const uint attn_size           = T * H * SV * args.ne23;
    const uint state_size_per_snap = SV * FC_gated_delta_net_svst * H * args.ne23;
    const bool fused               = args.nb_out > 0;
    device float * state_out       = fused ? (device float *) dst_fuse : (device float *) dst + attn_size;
    const uint slot_stride         = fused ? (uint) args.nb_out : state_size_per_snap;
    const uint state_base          = (i23 * H + h) * SV * FC_gated_delta_net_svst;
    device float * scratch         = state_out + state_base;

    const uint k_off    = (uint) tiisg * 4;
    const int  t_chunks = (max(K > 1 ? T - K : T, 0) / C) * C;
    const int  n_chunks = t_chunks / C;

    device const float * ws_head = (device const float *) ws_buf + (uint64_t)(i23 * H + h) * n_chunks * 544;
    device const float * s_src   = (device const float *) (s) + state_base;

    if (FC_gated_delta_net_rep) {
        const int n_r = ((device const int32_t *) n_rep)[i23];
        device const char * pk_ptr  = pk  + i23 * args.nb63 + i11 * args.nb61;
        device const char * pv_ptr  = pv  + i23 * args.nb73 + h   * args.nb71;
        device const char * pgb_ptr = pgb + i23 * args.nb83 + h   * args.nb81;
        for (short rl = 0; rl < 8; ++rl) {
            const uint dv = v0 + (uint) sgitg * 8 + rl;
            device const float * src = s_src + dv * SV + k_off;
            float ls[4] = { src[0], src[1], src[2], src[3] };
            for (int t = 0; t < n_r; t++) {
                device const float * k_t = (device const float *) (pk_ptr + t * args.nb62) + k_off;
                const float g_exp  = exp(((device const float *) (pgb_ptr + t * args.nb82))[0]);
                const float v_t    = ((device const float *) (pv_ptr + t * args.nb72))[dv];
                const float beta_t = *(device const float *) (pgb_ptr + (args.n_pend + t) * args.nb82);
                float s_k = 0.0f;
                for (short j = 0; j < 4; j++) { ls[j] *= g_exp; s_k += ls[j] * k_t[j]; }
                s_k = simd_sum(s_k);
                const float d = (v_t - s_k) * beta_t;
                for (short j = 0; j < 4; j++) { ls[j] += k_t[j] * d; }
            }
            device float * ds = scratch + dv * SV + k_off;
            ds[0] = ls[0]; ds[1] = ls[1]; ds[2] = ls[2]; ds[3] = ls[3];
        }
        threadgroup_barrier(mem_flags::mem_device);
        s_src = scratch;
    }

    simdgroup_float8x8 S[16];
    for (short dt = 0; dt < 16; ++dt) {
        simdgroup_load(S[dt], s_src + (v0 + sgitg * 8) * SV + dt * 8, SV, 0, true);
    }
    for (uint i = tid; i < 192; i += 128) { tdg[i] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ic = 0; ic < n_chunks; ++ic) {
        const int t0 = ic * C;
        device const float * kc  = k_base + (uint64_t) t0 * args.ns12;
        device const float * qc  = q_base + (uint64_t) t0 * args.ns02;
        device const float * cws = ws_head + (uint64_t) ic * 544;
        device const float4 * cws4 = (device const float4 *) cws;

        // 1. Load precomputed T_inv, QK, gc, tb, tdg + stage K[16][128] and Q[16][128] coalesced
        if (tid < 64) {
            ((threadgroup float4 *) tT)[tid] = cws4[tid];
        } else {
            ((threadgroup float4 *) tQK)[tid - 64] = cws4[tid];
        }
        if (tid < 16) {
            const float g_i = cws[512 + tid];
            tg[tid] = g_i;
            tb[tid] = cws[528 + tid];
            tdg[(tid >> 3) * 64 + (tid & 7) * 9] = exp(g_i) * scale;
        }
        if (tid < 8) {
            tdg[128 + tid * 9] = exp(cws[512 + 15]);
        }
        for (int m = 0; m < 4; ++m) {
            const int idx4 = m * 128 + tid;
            const int r    = idx4 >> 5;
            const int c4   = idx4 & 31;
            ((threadgroup float4 *) sk)[idx4] = ((device const float4 *) (kc + (uint64_t) r * args.ns12))[c4];
            ((threadgroup float4 *) sq)[idx4] = ((device const float4 *) (qc + (uint64_t) r * args.ns02))[c4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. X = K S (reading K from contiguous shmem) -> tu
        for (short ct = 0; ct < 2; ++ct) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
            for (short dt = 0; dt < 16; ++dt) {
                simdgroup_float8x8 mk;
                simdgroup_load(mk, sk + (ct * 8) * SV + dt * 8, SV, 0, false);
                simdgroup_multiply_accumulate(acc, mk, S[dt], acc);
            }
            simdgroup_store(acc, tu + (ct * 8) * 32 + sgitg * 8, 32, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Y = b v - b e^G X in place in tu
        for (short m = 0; m < 4; ++m) {
            const int idx = m * 128 + tid;
            const int row = idx >> 5;
            const int col = idx & 31;
            tu[idx] = tb[row] * (v_base[(t0 + row) * args.ns22 + v0 + col] - exp(tg[row]) * tu[idx]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. v_new = T_inv Y in registers (lower triangular)
        simdgroup_float8x8 vn[2];
        for (short ct = 0; ct < 2; ++ct) {
            vn[ct] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            for (short kt = 0; kt <= ct; ++kt) {
                simdgroup_float8x8 ma, mb;
                simdgroup_load(ma, tT + (ct * 8) * C + kt * 8, C, 0, false);
                simdgroup_load(mb, tu + (kt * 8) * 32 + sgitg * 8, 32, 0, false);
                simdgroup_multiply_accumulate(vn[ct], ma, mb, vn[ct]);
            }
        }

        // 5. O = diag(scale e^G) (Q S) + QK v_new (reading Q from shmem, vn from registers)
        for (short ct = 0; ct < 2; ++ct) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
            for (short dt = 0; dt < 16; ++dt) {
                simdgroup_float8x8 mq;
                simdgroup_load(mq, sq + (ct * 8) * SV + dt * 8, SV, 0, false);
                simdgroup_multiply_accumulate(acc, mq, S[dt], acc);
            }
            simdgroup_float8x8 md;
            simdgroup_load(md, tdg + ct * 64, 8, 0, false);
            simdgroup_multiply(acc, md, acc);
            for (short kt = 0; kt <= ct; ++kt) {
                simdgroup_float8x8 mqk;
                simdgroup_load(mqk, tQK + (ct * 8) * C + kt * 8, C, 0, false);
                simdgroup_multiply_accumulate(acc, mqk, vn[kt], acc);
            }
            simdgroup_store(acc, dst_attn + (t0 + ct * 8) * H * SV + v0 + sgitg * 8, H * SV, 0, false);
        }

        // 6. Scale v_new by e^(G_last - G) using each SG's own disjoint columns of tu (simdgroup barrier only!)
        for (short ct = 0; ct < 2; ++ct) {
            simdgroup_store(vn[ct], tu + (ct * 8) * 32 + sgitg * 8, 32, 0, false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (short m = 0; m < 4; ++m) {
            const int e   = m * 32 + tiisg;
            const int row = e >> 3;
            const int col = sgitg * 8 + (e & 7);
            tu[row * 32 + col] *= exp(tg[C - 1] - tg[row]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 mv0, mv1;
        simdgroup_load(mv0, tu + 0 * 32 + sgitg * 8, 32, 0, false);
        simdgroup_load(mv1, tu + 8 * 32 + sgitg * 8, 32, 0, false);

        // 7. S = e^G_last S + K^T (e^(G_last - G) v_new), reading K from shmem
        simdgroup_float8x8 mdl;
        simdgroup_load(mdl, tdg + 128, 8, 0, false);
        for (short dt = 0; dt < 16; ++dt) {
            simdgroup_multiply(S[dt], mdl, S[dt]);
            simdgroup_float8x8 mkT;
            simdgroup_load(mkT, sk + 0 * SV + dt * 8, SV, 0, true);
            simdgroup_multiply_accumulate(S[dt], mkT, mv0, S[dt]);
            simdgroup_load(mkT, sk + 8 * SV + dt * 8, SV, 0, true);
            simdgroup_multiply_accumulate(S[dt], mkT, mv1, S[dt]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (short dt = 0; dt < 16; ++dt) {
        simdgroup_store(S[dt], scratch + (v0 + sgitg * 8) * SV + dt * 8, SV, 0, true);
    }
    threadgroup_barrier(mem_flags::mem_device);

    for (short rl = 0; rl < 8; ++rl) {
        const uint dv = v0 + (uint) sgitg * 8 + rl;
        device float * row = scratch + dv * SV + k_off;
        float ls[4] = { row[0], row[1], row[2], row[3] };
        for (int t = t_chunks; t < T; t++) {
            device const float * k_t = k_base + t * args.ns12 + k_off;
            device const float * q_t = q_base + t * args.ns02 + k_off;
            const float g_exp = exp(g_base[t * H]);
            float s_k = 0.0f;
            for (short j = 0; j < 4; j++) { ls[j] *= g_exp; s_k = fma(ls[j], k_t[j], s_k); }
            s_k = simd_sum(s_k);
            const float d = (v_base[t * args.ns22 + dv] - s_k) * b_base[t * H];
            float y = 0.0f;
            for (short j = 0; j < 4; j++) { ls[j] = fma(k_t[j], d, ls[j]); y = fma(ls[j], q_t[j], y); }
            y = simd_sum(y);
            if (tiisg == 0) { dst_attn[t * H * SV + dv] = y * scale; }
            if (K > 1) {
                const int slot = T - 1 - t;
                if (slot >= 0 && slot < K) {
                    device float * ds = state_out + (uint) slot * slot_stride + state_base + dv * SV + k_off;
                    ds[0] = ls[0]; ds[1] = ls[1]; ds[2] = ls[2]; ds[3] = ls[3];
                }
            }
        }
        if (K == 1) {
            row[0] = ls[0]; row[1] = ls[1]; row[2] = ls[2]; row[3] = ls[3];
        }
    }
#undef K
}
