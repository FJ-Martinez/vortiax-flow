#include "common.h"

constant short FC_gated_delta_net_ne20 [[function_constant(FC_GATED_DELTA_NET + 0)]];
constant short FC_gated_delta_net_ne30 [[function_constant(FC_GATED_DELTA_NET + 1)]];
constant short FC_gated_delta_net_K    [[function_constant(FC_GATED_DELTA_NET + 2)]];
constant bool  FC_gated_delta_net_rep  [[function_constant(FC_GATED_DELTA_NET + 3)]];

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
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30
#define K   FC_gated_delta_net_K

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B (n_seqs)
    const uint i21 = tgpig.y; // H (head)
    const uint i20 = tgpig.x*NSG + ty; // row within S_v

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    // input state layout [S_v, S_v, H, n_seqs] (s0 only): per-seq stride is H*D.
    // state is stored transposed: M[i20][is] = S[is][i20], so row i20 is contiguous
    const uint state_in_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;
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
    // output state per-slot size: S_v * S_v * H * n_seqs
    const uint state_size_per_snap = S_v * S_v * args.ne21 * args.ne23;
    // per-(seq,head) offset within a slot
    const uint state_out_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;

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

        for (int t = 0; t < n_r; t++) {
            device const float * k_t = (device const float *) (pk_ptr  + t*args.nb62);
            device const float * g_t = (device const float *) (pgb_ptr + t*args.nb82);

            const float v_t    = ((device const float *) (pv_ptr + t*args.nb72))[i20];
            const float beta_t = *(device const float *) (pgb_ptr + (args.n_pend + t)*args.nb82);

            // same update as below, without the attention output
            float s_k = 0.0f;

            if (G == 1) {
                const float g_exp = exp(g_t[0]);

                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    ls[j] *= g_exp;

                    s_k += ls[j]*k_t[is];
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
        }

        if (args.keep) {
            device float * dst_state = (device float *)state_out + state_out_base;
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                dst_state[is] = ls[j];
            }
        }
    }

    for (short t = 0; t < args.ne22; t++) {
        float s_k = 0.0f;

        if (G == 1) {
            const float g_exp = exp(g_ptr[0]);

            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] *= g_exp;

                s_k = fma(ls[j], k_ptr[is], s_k);   // explicit fma, the same in every iteration (exact batches)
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

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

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
#undef G
#undef K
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
#undef G
}

typedef decltype(kernel_gated_delta_net_impl<float4, 4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float,  1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float2, 2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float4, 4>;
#endif

// Chunked (WY form) gated delta rule for long batches: 16 tokens per step with simdgroup 8x8 matrices in f32,
//   the state [128 k, 32 v] of the threadgroup's slice lives in registers for the whole batch. Adapted from
//   gdn_recur_chunk16_kernel of Anemll Forge (MIT, research/qwen4/m6_ane/q4_dense_kernels.metal) to the ggml op:
//   transposed state [v][k], token strides, snapshots (K), replay of pending tokens and the fused cache output.
//   Only S_v = 128 and a scalar gate (G = 1). The replay, the tail (< 16 tokens) and the K-1 last tokens (snapshots)
//   run the sequential update with the same arithmetic as kernel_gated_delta_net_impl.
// grid (H_v, S_v/32, n_seqs), threadgroup (32, 4): simdgroup sg holds the columns v0 + sg*8 .. +8
kernel void kernel_gated_delta_net_chunk16_f32(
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
    const uint v0  = tgpig.y*32;   // first state column (v) of this threadgroup
    const uint tid = (uint)sgitg*32 + tiisg;

    const uint i01 = h % args.ne01;
    const uint i11 = h % args.ne11;
    const int  H   = args.ne21;
    const int  T   = args.ne22;

    const float scale = 1.0f / sqrt((float)SV);

    threadgroup float * tk    = shmem;          // [16][128]  k (scaled in place later)
    threadgroup float * tw    = tk    + 2048;   // [16][128]  W, then q
    threadgroup float * tu    = tw    + 2048;   // [16][32]   beta*v, then v_new
    threadgroup float * to    = tu    + 512;    // [16][32]   output
    threadgroup float * tA    = to    + 512;    // [16][16]
    threadgroup float * tQK   = tA    + 256;    // [16][16]
    threadgroup float * tdiag = tQK   + 256;    // [8][8]
    threadgroup float * tg    = tdiag + 64;     // [16]  log decay
    threadgroup float * tgc   = tg    + 16;     // [16]  cumulative log decay
    threadgroup float * tb    = tgc   + 16;     // [16]  beta
    threadgroup float * tmem  = shmem;          // [32][128] state slice [v][k] for the sequential parts

    device const float * q_base = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_base = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_base = (device const float *) (v + i23*args.nb23 + h*args.nb21);
    device const float * b_base = (device const float *) (b) + (i23*T*H + h);
    device const float * g_base = (device const float *) (g) + (i23*T*H + h);

    device float * dst_attn = (device float *) (dst) + (i23*T*H + h)*SV;

    const uint attn_size           = T*H*SV*args.ne23;
    const uint state_size_per_snap = SV*SV*H*args.ne23;
    const bool fused               = args.nb_out > 0;
    device float * state_out       = fused ? (device float *) dst_fuse : (device float *) dst + attn_size;
    const uint slot_stride         = fused ? (uint) args.nb_out : state_size_per_snap;
    const uint state_base          = (i23*H + h)*SV*SV;   // + v*SV + k

    // state slice [v0 .. v0+32][128] -> tmem
    {
        device const float4 * s4 = (device const float4 *) ((device const float *) (s) + state_base + v0*SV);
        threadgroup float4 * m4 = (threadgroup float4 *) tmem;
        for (int m = 0; m < 8; ++m) { m4[m*128 + tid] = s4[m*128 + tid]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint k_off = (uint) tiisg*4;

    // sequential update of rows sgitg*8 .. +8 of tmem for tokens of (kp, vp, gp, bp); same arithmetic as the scalar kernel
    // (the fma order per thread over its 4 k, then simd_sum)

    // replay of the pending tokens (see ggml_gated_delta_net_ext)
    if (FC_gated_delta_net_rep) {
        const int n_r = ((device const int32_t *) n_rep)[i23];
        device const char * pk_ptr  = pk  + i23*args.nb63 + i11*args.nb61;
        device const char * pv_ptr  = pv  + i23*args.nb73 + h*args.nb71;
        device const char * pgb_ptr = pgb + i23*args.nb83 + h*args.nb81;
        for (short rl = 0; rl < 8; ++rl) {
            const uint r = (uint) sgitg*8 + rl;
            threadgroup float * row = tmem + r*SV + k_off;
            float ls[4] = { row[0], row[1], row[2], row[3] };
            for (int t = 0; t < n_r; t++) {
                device const float * k_t = (device const float *) (pk_ptr + t*args.nb62) + k_off;
                const float g_exp  = exp(((device const float *) (pgb_ptr + t*args.nb82))[0]);
                const float v_t    = ((device const float *) (pv_ptr + t*args.nb72))[v0 + r];
                const float beta_t = *(device const float *) (pgb_ptr + (args.n_pend + t)*args.nb82);
                float s_k = 0.0f;
                for (short j = 0; j < 4; j++) { ls[j] *= g_exp; s_k += ls[j]*k_t[j]; }
                s_k = simd_sum(s_k);
                const float d = (v_t - s_k)*beta_t;
                for (short j = 0; j < 4; j++) { ls[j] += k_t[j]*d; }
            }
            row[0] = ls[0]; row[1] = ls[1]; row[2] = ls[2]; row[3] = ls[3];
            if (args.keep) {
                device float * ds = state_out + state_base + (v0 + r)*SV + k_off;
                ds[0] = ls[0]; ds[1] = ls[1]; ds[2] = ls[2]; ds[3] = ls[3];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // chunks: leave at least K-1 tokens (and the remainder) to the sequential tail, which writes the snapshots
    const int t_chunks = (max(K > 1 ? T - K : T, 0) / C) * C;

    simdgroup_float8x8 S[16];   // S[dt]: rows k = dt*8 .. +8, columns v = sgitg*8 .. +8
    for (short dt = 0; dt < 16; ++dt) {
        simdgroup_load(S[dt], tmem + (sgitg*8)*SV + dt*8, SV, 0, true);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64) { tdiag[tid] = 0.0f; }

    for (int t0 = 0; t0 < t_chunks; t0 += C) {
        // 1. beta, log decay, k [16][128], beta*v [16][32]
        if (tid < (uint) C) {
            tg[tid] = g_base[(t0 + tid)*H];
            tb[tid] = b_base[(t0 + tid)*H];
        }
        for (short m = 0; m < 4; ++m) {
            const int row = m*4 + sgitg;
            *(threadgroup float4 *) (tk + row*SV + k_off) = *(device const float4 *) (k_base + (t0 + row)*args.ns12 + k_off);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float acc = 0.0f;
            for (short i = 0; i < C; ++i) { acc += tg[i]; tgc[i] = acc; }
        }
        for (short m = 0; m < 4; ++m) {
            const int idx = m*128 + tid;
            const int row = idx >> 5;
            const int col = idx & 31;
            tu[idx] = v_base[(t0 + row)*args.ns22 + v0 + col] * tb[row];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. A = strict_tril(K K^T) * beta_i * exp(G_i - G_j)
        {
            const short ti = sgitg >> 1;
            const short tj = sgitg & 1;
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
            for (short dt = 0; dt < 16; ++dt) {
                simdgroup_float8x8 ma, mb;
                simdgroup_load(ma, tk + (ti*8)*SV + dt*8, SV, 0, false);
                simdgroup_load(mb, tk + (tj*8)*SV + dt*8, SV, 0, true);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
            simdgroup_store(acc, tA + (ti*8)*C + tj*8, C, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short m = 0; m < 2; ++m) {
            const int idx = m*128 + tid;
            const int i = idx >> 4;
            const int j = idx & 15;
            tA[idx] = (i > j) ? (tA[idx] * tb[i] * exp(tgc[i] - tgc[j])) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Tm = (I + A)^-1 (forward substitution, one column per thread) -> tQK
        if (tid < (uint) C) {
            const int j = tid;
            for (int i = 0; i < j; ++i) { tQK[i*C + j] = 0.0f; }
            tQK[j*C + j] = 1.0f;
            for (int i = j + 1; i < C; ++i) {
                float acc = 0.0f;
                for (int m = j; m < i; ++m) { acc = fma(tA[i*C + m], tQK[m*C + j], acc); }
                tQK[i*C + j] = -acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. -W = -Tm diag(beta exp(G)) K -> tw ; U = Tm (beta v)
        for (short m = 0; m < 2; ++m) {
            const int idx = m*128 + tid;
            const int col = idx & 15;
            tA[idx] = -tQK[idx] * (tb[col] * exp(tgc[col]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short dl = 0; dl < 4; ++dl) {
            const short dt = sgitg*4 + dl;
            for (short ct = 0; ct < 2; ++ct) {
                simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
                for (short kt = 0; kt < 2; ++kt) {
                    simdgroup_float8x8 ma, mb;
                    simdgroup_load(ma, tA + (ct*8)*C + kt*8, C, 0, false);
                    simdgroup_load(mb, tk + (kt*8)*SV + dt*8, SV, 0, false);
                    simdgroup_multiply_accumulate(acc, ma, mb, acc);
                }
                simdgroup_store(acc, tw + (ct*8)*SV + dt*8, SV, 0, false);
            }
        }
        simdgroup_float8x8 accU[2];
        for (short ct = 0; ct < 2; ++ct) {
            accU[ct] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            for (short kt = 0; kt < 2; ++kt) {
                simdgroup_float8x8 ma, mb;
                simdgroup_load(ma, tQK + (ct*8)*C + kt*8, C, 0, false);
                simdgroup_load(mb, tu + (kt*8)*32 + sgitg*8, 32, 0, false);
                simdgroup_multiply_accumulate(accU[ct], ma, mb, accU[ct]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. v_new = U - W S -> tu
        for (short ct = 0; ct < 2; ++ct) {
            for (short dt = 0; dt < 16; ++dt) {
                simdgroup_float8x8 mw;
                simdgroup_load(mw, tw + (ct*8)*SV + dt*8, SV, 0, false);
                simdgroup_multiply_accumulate(accU[ct], mw, S[dt], accU[ct]);
            }
            simdgroup_store(accU[ct], tu + (ct*8)*32 + sgitg*8, 32, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6. q -> tw ; QK = tril_incl(Q K^T) * exp(G_i - G_j)
        for (short m = 0; m < 4; ++m) {
            const int row = m*4 + sgitg;
            *(threadgroup float4 *) (tw + row*SV + k_off) = *(device const float4 *) (q_base + (t0 + row)*args.ns02 + k_off);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const short ti = sgitg >> 1;
            const short tj = sgitg & 1;
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
            for (short dt = 0; dt < 16; ++dt) {
                simdgroup_float8x8 mq, mk;
                simdgroup_load(mq, tw + (ti*8)*SV + dt*8, SV, 0, false);
                simdgroup_load(mk, tk + (tj*8)*SV + dt*8, SV, 0, true);
                simdgroup_multiply_accumulate(acc, mq, mk, acc);
            }
            simdgroup_store(acc, tQK + (ti*8)*C + tj*8, C, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short m = 0; m < 2; ++m) {
            const int idx = m*128 + tid;
            const int i = idx >> 4;
            const int j = idx & 15;
            tQK[idx] = (i >= j) ? (tQK[idx] * exp(tgc[i] - tgc[j])) : 0.0f;
        }
        const float g_last = tgc[C - 1];
        for (short m = 0; m < 4; ++m) {
            const int row = m*4 + sgitg;
            *(threadgroup float4 *) (tw + row*SV + k_off) *= exp(tgc[row]);
            *(threadgroup float4 *) (tk + row*SV + k_off) *= exp(g_last - tgc[row]);
        }
        if (tid < 8) { tdiag[tid*8 + tid] = exp(g_last); }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = (Q exp(G)) S + QK v_new -> to
        for (short ct = 0; ct < 2; ++ct) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
            for (short dt = 0; dt < 16; ++dt) {
                simdgroup_float8x8 mq;
                simdgroup_load(mq, tw + (ct*8)*SV + dt*8, SV, 0, false);
                simdgroup_multiply_accumulate(acc, mq, S[dt], acc);
            }
            for (short kt = 0; kt < 2; ++kt) {
                simdgroup_float8x8 mqk, mv;
                simdgroup_load(mqk, tQK + (ct*8)*C + kt*8, C, 0, false);
                simdgroup_load(mv,  tu  + (kt*8)*32 + sgitg*8, 32, 0, false);
                simdgroup_multiply_accumulate(acc, mqk, mv, acc);
            }
            simdgroup_store(acc, to + (ct*8)*32 + sgitg*8, 32, 0, false);
        }

        // 7. S = exp(G_last) S + (K exp(G_last - G))^T v_new
        simdgroup_float8x8 mdiag;
        simdgroup_load(mdiag, tdiag, 8, 0, false);
        for (short dt = 0; dt < 16; ++dt) {
            simdgroup_multiply(S[dt], mdiag, S[dt]);
            for (short ct = 0; ct < 2; ++ct) {
                simdgroup_float8x8 mkT, mv;
                simdgroup_load(mkT, tk + (ct*8)*SV + dt*8, SV, 0, true);
                simdgroup_load(mv,  tu + (ct*8)*32 + sgitg*8, 32, 0, false);
                simdgroup_multiply_accumulate(S[dt], mkT, mv, S[dt]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short m = 0; m < 4; ++m) {
            const int idx = m*128 + tid;
            const int row = idx >> 5;
            const int col = idx & 31;
            dst_attn[(t0 + row)*H*SV + v0 + col] = to[idx]*scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // state back to tmem [v][k]
    for (short dt = 0; dt < 16; ++dt) {
        simdgroup_store(S[dt], tmem + (sgitg*8)*SV + dt*8, SV, 0, true);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // sequential tail (remainder and the snapshots of the last K tokens), then the final state
    for (short rl = 0; rl < 8; ++rl) {
        const uint r  = (uint) sgitg*8 + rl;
        const uint dv = v0 + r;
        threadgroup float * row = tmem + r*SV + k_off;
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
        if (K == 1 && !(FC_gated_delta_net_rep && args.keep)) {
            device float * ds = state_out + state_base + dv*SV + k_off;
            ds[0] = ls[0]; ds[1] = ls[1]; ds[2] = ls[2]; ds[3] = ls[3];
        }
    }
#undef K
}
