#include "common.h"
#include "dequantize.h"

#ifdef GGML_METAL_HAS_TENSOR

constant bool    FC_mul_mm_bc_inp       [[function_constant(FC_MUL_MM + 0)]];
constant bool    FC_mul_mm_bc_out       [[function_constant(FC_MUL_MM + 1)]];
constant short   FC_mul_mm_ne12         [[function_constant(FC_MUL_MM + 2)]];
constant short   FC_mul_mm_ne13         [[function_constant(FC_MUL_MM + 3)]];
constant short   FC_mul_mm_r2           [[function_constant(FC_MUL_MM + 4)]];
constant short   FC_mul_mm_r3           [[function_constant(FC_MUL_MM + 5)]];
constant int32_t FC_mul_mm_id_map0_ne02 [[function_constant(FC_MUL_MM + 7)]];
constant short   FC_mul_mm_id_ntile     [[function_constant(FC_MUL_MM + 8)]]; // tokens per tile of kernel_mul_mm_id_tensor: 32 or 64
constant short   FC_mul_mm_swizzle      [[function_constant(FC_MUL_MM + 9)]]; // L2/SLC swizzle group width along N (0 = off, 1/2/4/8)
constant bool    FC_mul_mm_id_swizzle   [[function_constant(FC_MUL_MM + 10)]]; // true: grid is (y, tile) so same expert tile stays hot in L2
constant bool    FC_mul_mm_id_dbuf      [[function_constant(FC_MUL_MM + 11)]]; // true: double-buffered sa/sb in mul_mm_id_tensor (1 barrier/K-step)
constant bool    FC_mul_mm_dequant_f16  [[function_constant(FC_MUL_MM + 12)]]; // true: fast half4 dequantize in mul_mm_tensor (GGML_METAL_DEQUANT_F16=1)

#define VX_DEF_DEQUANT_T(NAME, BLK) \
    template <typename type4x4> \
    inline void dequantize_##NAME##_t(device const BLK * xb, short il, thread type4x4 & reg) { \
        dequantize_##NAME(xb, il, reg); \
    } \
    template <> \
    inline void dequantize_##NAME##_t<half4x4>(device const BLK * xb, short il, thread half4x4 & reg) { \
        if (FC_mul_mm_dequant_f16) { dequantize_##NAME##_h4(xb, il, reg); } \
        else { dequantize_##NAME(xb, il, reg); } \
    }

VX_DEF_DEQUANT_T(q4_K,    block_q4_K)
VX_DEF_DEQUANT_T(q6_K,    block_q6_K)
VX_DEF_DEQUANT_T(iq2_xxs, block_iq2_xxs)
VX_DEF_DEQUANT_T(iq2_xs,  block_iq2_xs)
VX_DEF_DEQUANT_T(iq3_xxs, block_iq3_xxs)
VX_DEF_DEQUANT_T(iq2_s,   block_iq2_s)
#undef VX_DEF_DEQUANT_T

// Fast coalesced F32 -> F16 2D row converter for GGML_METAL_MM_B_F16=1 (ne00 % 4 == 0, nb11 % 16 == 0)
kernel void kernel_cvt_f32_f16_2d(
        constant ggml_metal_kargs_cvt_b_f16 & args,
        device const char * src,
        device       char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint3 tpitg [[thread_position_in_threadgroup]],
        uint3 ntptg [[threads_per_threadgroup]]) {
    const int i4 = (int) (tgpig.x * ntptg.x + tpitg.x);
    const int n4 = args.ne00 >> 2;
    const int r  = (int) tgpig.y;
    if (i4 >= n4 || r >= args.ne11) {
        return;
    }
    device const float4 * s4 = (device const float4 *) (src + (uint64_t) r * args.nb11);
    device       half4  * d4 = (device       half4  *) (dst + (uint64_t) r * (uint64_t) args.ne00 * sizeof(half));
    d4[i4] = half4(s4[i4]);
}

// Fast coalesced float4 zeroing for GGML_METAL_FUSED_MMID_REDUCE=1 (zeroes [ne0, ne1] moe_out before atomic adds)
kernel void kernel_zero_f32_4(
        constant uint64_t & n4,
        device float4 * dst,
        uint tid [[thread_position_in_grid]]) {
    if ((uint64_t) tid < n4) {
        dst[tid] = float4(0.0f);
    }
}

// each block_q contains 16*nl weights
template<
    typename SA, typename block_q, short nl,
    void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<SA>::type &),
    typename T0, typename T1>
struct mul_mm_tensor_dequant {
    static inline void apply(device const block_q * x, short il, thread typename value_type_4x4<SA>::type & reg, threadgroup const SA * lut) {
        dequantize_func(x, il, reg);
    }
};

template<typename SA, short nl, void (*dequantize_func)(device const block_f8_e4m3 *, short, thread typename value_type_4x4<SA>::type &), typename T0, typename T1>
struct mul_mm_tensor_dequant<SA, block_f8_e4m3, nl, dequantize_func, T0, T1> {
    static inline void apply(device const block_f8_e4m3 * x, short il, thread typename value_type_4x4<SA>::type & reg, threadgroup const SA * lut) {
        device const uint8_t * q = x->qs + 16*il;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                reg[i][j] = lut[q[4*i + j]];
            }
        }
    }
};

// WR = 2 (GGML_METAL_MM_WIDE, 2026-12-12): tiles of 128 weight rows with 8 simdgroups instead of 64 rows with 4
// WRN = 2 (GGML_METAL_MM_B_F16=2|3|4): tiles of 128 token columns along N (halves dequantization work & A weight traffic)
// NK_MUL = 2 (GGML_METAL_MM_NK64): 64-col K tiles (halves threadgroup barriers)
// STATIC_K = true: static K extent in matmul2d_descriptor when K % NK_TOTAL == 0 (no dynamic_extent or per-element K bounds)
// DBUF = true: double-buffered threadgroup A tile (1 barrier per K step, overlaps NAX matmul with next-K dequant)
template<
    typename SA, typename SB,
    typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<SA>::type &),
    typename T0, typename T1, short WR = 1, short NK_MUL = 1, bool STATIC_K = false, short WRN = 1, short NSG_MUL = 0, bool DBUF = false>
kernel void kernel_mul_mm_tensor(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * srcA,
        device const char * srcB,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  tgpg  [[threadgroups_per_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    using SA_4x4 = typename value_type_4x4<SA>::type;
    using SA_8x8 = typename value_type_8x8<SA>::type;
    using SB_2x4 = typename value_type_2x4<SB>::type;
    using SB_8x8 = typename value_type_8x8<SB>::type;
    using T0_4x4 = typename value_type_4x4<T0>::type;
    using T1_2x4 = typename value_type_2x4<T1>::type;

    (void) sgitg;

    // Matrix dimensions: A(M,K) x B(K,N) -> C(M,N)
    const int K = args.ne00;
    const int M = args.ne0;
    const int N = args.ne1;

    // Batch dimension handling
    const int im = tgpig.z;
    const int i12 = im % FC_mul_mm_ne12;
    const int i13 = im / FC_mul_mm_ne12;

    // Batch offsets for srcA and srcB
    const uint64_t offset0 = (i12/FC_mul_mm_r2)*args.nb02 + (i13/FC_mul_mm_r3)*args.nb03;

    // Tile dimensions
    constexpr int NRB = SZ_SIMDGROUP * N_MM_BLOCK_X * N_MM_SIMD_GROUP_X * WRN;
    constexpr int NRA = SZ_SIMDGROUP * N_MM_BLOCK_Y * N_MM_SIMD_GROUP_Y * WR;
    constexpr int NK_CHUNK = N_MM_NK * NK_MUL;
    constexpr int NK_TOTAL = SZ_SIMDGROUP * NK_CHUNK;
    constexpr int NSG = N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y * (NSG_MUL > 0 ? NSG_MUL : WR);

    // Tile offsets in output matrix (optional 2D L2/SLC swizzle: sweep Y inner within SW column-tiles)
    uint gx = tgpig.x;
    uint gy = tgpig.y;
    if (FC_mul_mm_swizzle > 0) {
        const uint sw = (uint) FC_mul_mm_swizzle;
        const uint tid = tgpig.y * tgpg.x + tgpig.x;
        const uint group_size = tgpg.y * sw;
        const uint group_id = tid / group_size;
        const uint rem = tid - group_id * group_size;
        const uint x0 = group_id * sw;
        const uint w_eff = min(sw, tgpg.x - x0);
        gy = rem / w_eff;
        gx = x0 + (rem - gy * w_eff);
    }
    const int ra = (int) gy * NRA;
    const int rb = (int) gx * NRB;

    // Threadgroup memory for dequantized A tile only (double-buffered when DBUF == true)
    threadgroup SA * sa = (threadgroup SA *)(shmem);

    // Work-item count for A loading
    constexpr int A_WORK_ITEMS = NRA * NK_CHUNK;
    constexpr int NUM_THREADS = N_SIMDWIDTH * NSG;

#if defined(GGML_METAL_HAS_BF16)
    constexpr bool use_lut = is_same<block_q, block_f8_e4m3>::value && (is_same<SA, half>::value || is_same<SA, bfloat>::value);
#else
    constexpr bool use_lut = is_same<SA, half>::value && is_same<block_q, block_f8_e4m3>::value;
#endif

    threadgroup SA * lut = (threadgroup SA *)(shmem + (DBUF ? 2 : 1)*NRA*NK_TOTAL*sizeof(SA));
    if (use_lut) {
        for (int i = tiitg; i < 256; i += NUM_THREADS) {
            lut[i] = (SA) f8_e4m3_to_fp32(i);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // tA wraps threadgroup memory
    auto tA = tensor(sa, dextents<int32_t, 2>(NK_TOTAL, NRA));

    // tB wraps device memory directly
    device T1 * ptrB = (device T1 *)(srcB + args.nb12*i12 + args.nb13*i13);
    const int strideB = args.nb11 / sizeof(T1);
    auto tB = tensor(ptrB, dextents<int32_t, 2>(K, N), array<int, 2>({1, strideB}));

    // Configure matmul operation
    // STATIC_K=true compiles a fixed K tile (NK_TOTAL) when K % NK_TOTAL == 0 (all Qwen4 dense matrices).
    // STATIC_K=false uses dynamic_extent (clamped in PHASE 2) for unaligned K.
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, STATIC_K ? NK_TOTAL : static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();

    auto dequant_a_tile = [&](int loop_k, threadgroup SA * sa_buf) {
        for (int work = tiitg; work < A_WORK_ITEMS; work += NUM_THREADS) {
            const int row = work / NK_CHUNK;
            const int k_chunk = work % NK_CHUNK;
            const int k_pos = loop_k + k_chunk * 16;
            const short k_base = k_chunk * 16;

            if (ra + row < M) {
                if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
                    device const T0 * row_ptr = (device const T0 *)(srcA + args.nb01 * (ra + row) + offset0);

                    FOR_UNROLL (short i = 0; i < 16; i++) {
                        sa_buf[row * NK_TOTAL + (k_base + i)] = (k_pos + i < K) ? (SA) row_ptr[k_pos + i] : (SA)0;
                    }
                } else {
                    const int block_idx = k_pos / (16 * nl);
                    const short il = (k_pos / 16) % nl;

                    device const block_q * row_ptr = (device const block_q *)(srcA + args.nb01 * (ra + row) + offset0);

                    SA_4x4 temp_a;
                    mul_mm_tensor_dequant<SA, block_q, nl, dequantize_func, T0, T1>::apply(row_ptr + block_idx, il, temp_a, lut);

                    if (STATIC_K || !FC_mul_mm_bc_inp) {
                        threadgroup vec<SA, 4> * sa4 = (threadgroup vec<SA, 4> *) (sa_buf + row * NK_TOTAL + k_base);
                        sa4[0] = temp_a[0];
                        sa4[1] = temp_a[1];
                        sa4[2] = temp_a[2];
                        sa4[3] = temp_a[3];
                    } else {
                        FOR_UNROLL (short i = 0; i < 16; i++) {
                            sa_buf[row * NK_TOTAL + (k_base + i)] = (k_pos + i < K) ? temp_a[i/4][i%4] : (SA)0;
                        }
                    }
                }
            } else {
                threadgroup vec<SA, 4> * sa4 = (threadgroup vec<SA, 4> *) (sa_buf + row * NK_TOTAL + k_base);
                const vec<SA, 4> z = vec<SA, 4>(0);
                sa4[0] = z; sa4[1] = z; sa4[2] = z; sa4[3] = z;
            }
        }
    };

    if (DBUF) {
        threadgroup SA * sa0 = sa;
        threadgroup SA * sa1 = sa + NRA * NK_TOTAL;
        dequant_a_tile(0, sa0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int buf = 0;
        for (int loop_k = 0; loop_k < K; loop_k += NK_TOTAL) {
            threadgroup SA * cur_sa  = (buf == 0) ? sa0 : sa1;
            threadgroup SA * next_sa = (buf == 0) ? sa1 : sa0;
            const int kExt = STATIC_K ? NK_TOTAL : min(NK_TOTAL, K - loop_k);

            auto tAv = tensor(cur_sa, dextents<int32_t, 2>(kExt, NRA), array<int, 2>({1, NK_TOTAL}));
            auto tBv = tensor(ptrB + loop_k + rb * strideB, dextents<int32_t, 2>(kExt, N - rb), array<int, 2>({1, strideB}));

            mm.run(tBv, tAv, cT);

            if (loop_k + NK_TOTAL < K) {
                dequant_a_tile(loop_k + NK_TOTAL, next_sa);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            buf ^= 1;
        }
    } else {
        // Accumulate partial results over K dimension
        for (int loop_k = 0; loop_k < K; loop_k += NK_TOTAL) {
            dequant_a_tile(loop_k, sa);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            // === PHASE 2: Tensor matmul ===
            const int kExt = STATIC_K ? NK_TOTAL : min(NK_TOTAL, K - loop_k);

            auto tAv = tensor(sa, dextents<int32_t, 2>(kExt, NRA), array<int, 2>({1, NK_TOTAL}));
            auto tBv = tensor(ptrB + loop_k + rb * strideB, dextents<int32_t, 2>(kExt, N - rb), array<int, 2>({1, strideB}));

            mm.run(tBv, tAv, cT);

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Store result tile to output matrix (with batch offset)
    // a slice is not used because its byte offset is int32 and wraps at 2 GiB
    // ref: https://github.com/ggml-org/llama.cpp/pull/28748
    const int tileM = min(NRA, M - ra);
    const int tileN = min(NRB, N - rb);

    device float * dstTile = (device float *)dst + (uint64_t) im * N * M + (uint64_t) rb * M + ra;

    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, M}));
    cT.store(tD);
}

// Single-Y-tile dense kernel for Qwen4 hc_*_down_inject (q8_0, M = 260 = 256 + 4, K % 32 == 0):
//   Computes all 260 rows per threadgroup (256 main + 4 padded to 16) with NRB = 64 and 8 simdgroups,
//   reading src1 (xn, 92 MB at T=2814) ONCE from DRAM instead of 5 times (-80% DRAM traffic).
kernel void kernel_mul_mm_tensor_hc260_q8_0_f32(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * srcA,
        device const char * srcB,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    (void) sgitg;

    const int K = args.ne00;
    const int M = args.ne0; // 260 (or 257..272)
    const int N = args.ne1;

    const int im  = tgpig.z;
    const int i12 = im % FC_mul_mm_ne12;
    const int i13 = im / FC_mul_mm_ne12;
    const uint64_t offset0 = (i12/FC_mul_mm_r2)*args.nb02 + (i13/FC_mul_mm_r3)*args.nb03;

    constexpr int NRB = 64;
    constexpr int NRA = 256;
    constexpr int NRI = 16;
    constexpr int NK  = 32;
    constexpr int NUM_THREADS = 256;

    const int rb = tgpig.x * NRB;
    const int m_extra = M - NRA; // 4 for Qwen4

    threadgroup half * sa     = (threadgroup half *) shmem;                  // [256][32] = 16 KB
    threadgroup half * sa_inj = (threadgroup half *) (sa + NRA * NK);        // [16][32]  = 1 KB

    // Zero unused rows of sa_inj once
    for (int idx = tiitg; idx < NRI * NK / 4; idx += NUM_THREADS) {
        const int r = (idx * 4) / NK;
        if (r >= m_extra) {
            ((threadgroup half4 *) sa_inj)[idx] = half4(0);
        }
    }

    device float * ptrB = (device float *) (srcB + args.nb12*i12 + args.nb13*i13);
    const int strideB = args.nb11 / sizeof(float);

    auto tA_decl = tensor(sa,     dextents<int32_t, 2>(NK, NRA), array<int, 2>({1, NK}));
    auto tI_decl = tensor(sa_inj, dextents<int32_t, 2>(NK, NRI), array<int, 2>({1, NK}));
    auto tB_decl = tensor(ptrB,   dextents<int32_t, 2>(K,  N),   array<int, 2>({1, strideB}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NRB, NRA, NK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<8>> mm_main;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NRB, NRI, NK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<8>> mm_inj;

    auto cT_main = mm_main.get_destination_cooperative_tensor<decltype(tB_decl), decltype(tA_decl), float>();
    auto cT_inj  = mm_inj .get_destination_cooperative_tensor<decltype(tB_decl), decltype(tI_decl), float>();

    const int tileN = min(NRB, N - rb);

    for (int loop_k = 0; loop_k < K; loop_k += NK) {
        const int block_idx = loop_k / 32; // QK8_0 = 32, nl = 2

        // 256 threads load 512 chunks of 16 weights = 2 chunks/thread for rows 0..255
        for (int work = tiitg; work < NRA * 2; work += NUM_THREADS) {
            const int row = work >> 1;
            const short il = work & 1;
            device const block_q8_0 * row_ptr = (device const block_q8_0 *) (srcA + args.nb01 * row + offset0);
            half4x4 temp_a;
            dequantize_q8_0(row_ptr + block_idx, il, temp_a);
            threadgroup half4 * sa4 = (threadgroup half4 *) (sa + row * NK + il * 16);
            sa4[0] = temp_a[0]; sa4[1] = temp_a[1]; sa4[2] = temp_a[2]; sa4[3] = temp_a[3];
        }

        // First 2*m_extra threads load the extra inject rows (256..M-1)
        if (tiitg < m_extra * 2) {
            const int erow = tiitg >> 1;
            const short il = tiitg & 1;
            device const block_q8_0 * row_ptr = (device const block_q8_0 *) (srcA + args.nb01 * (NRA + erow) + offset0);
            half4x4 temp_a;
            dequantize_q8_0(row_ptr + block_idx, il, temp_a);
            threadgroup half4 * si4 = (threadgroup half4 *) (sa_inj + erow * NK + il * 16);
            si4[0] = temp_a[0]; si4[1] = temp_a[1]; si4[2] = temp_a[2]; si4[3] = temp_a[3];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tBv = tensor(ptrB + loop_k + rb * strideB, dextents<int32_t, 2>(NK, tileN), array<int, 2>({1, strideB}));
        mm_main.run(tBv, tA_decl, cT_main);
        mm_inj .run(tBv, tI_decl, cT_inj);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float * dstTile = (device float *) dst + (uint64_t) im * N * M + (uint64_t) rb * M;
    auto tD_main = tensor(dstTile,       dextents<int32_t, 2>(NRA,     tileN), array<int, 2>({1, M}));
    auto tD_inj  = tensor(dstTile + NRA, dextents<int32_t, 2>(m_extra, tileN), array<int, 2>({1, M}));
    cT_main.store(tD_main);
    cT_inj .store(tD_inj);
}

// Fused hc_*_up (q4_K MUL_MAT [K->hc*n_embd]) + DSV4_HC_PRE (sigmoid gate & stream mean):
//   Computes W_up[h] @ lo one stream h at a time in 64x64 tiles (16 KB shmem), applies sigmoid(gate) * xn[h]
//   directly in registers, and writes mixed [n_embd, N]. Eliminates the entire 92 MB gate DRAM round-trip.
template <typename TX>
kernel void kernel_mul_mm_tensor_hc_up_pre_q4_K_impl(
        constant ggml_metal_kargs_mul_mm_hc_up_pre & args,
        device const char * srcA,
        device const char * srcB,
        device const char * srcX,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const int K = args.ne00;
    const int N = args.ne1;

    constexpr int NRA = 64;
    constexpr int NRB = 64;
    constexpr int NK  = 32;

    const int ra = tgpig.y * NRA;
    const int rb = tgpig.x * NRB;
    const int tileN = min(NRB, N - rb);

    threadgroup half  * sa = (threadgroup half  *) shmem; // 64*32*2 = 4 KB
    threadgroup float * sc = (threadgroup float *) shmem; // 64*64*4 = 16 KB

    device float * ptrB = (device float *) srcB;
    const int strideB = args.nb11 / sizeof(float);

    auto tA_decl = tensor(sa,   dextents<int32_t, 2>(NK, NRA), array<int, 2>({1, NK}));
    auto tB_decl = tensor(ptrB, dextents<int32_t, 2>(K,  N),   array<int, 2>({1, strideB}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NRB, NRA, NK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    float4 acc[8];
    FOR_UNROLL (int r = 0; r < 8; ++r) {
        acc[r] = float4(0.0f);
    }

    // 128 threads = 8 rows x 16 float4s (64 floats = NRA)
    const int col4 = tiitg & 15;
    const int row0 = tiitg >> 4;
    const int a_row   = tiitg >> 1; // 0..63
    const int k_chunk = tiitg & 1;  // 0..1

    for (int h = 0; h < args.n_hc; ++h) {
        auto cT = mm.get_destination_cooperative_tensor<decltype(tB_decl), decltype(tA_decl), float>();
        device const block_q4_K * row_ptr = (device const block_q4_K *) (srcA + (uint64_t)(h * args.n_embd + ra + a_row) * args.nb01);

        for (int loop_k = 0; loop_k < K; loop_k += NK) {
            const int k_pos     = loop_k + k_chunk * 16;
            const int block_idx = k_pos / (16 * QK_NL);
            const short il      = (k_pos / 16) % QK_NL;

            half4x4 temp_a;
            dequantize_q4_K_t(row_ptr + block_idx, il, temp_a);

            threadgroup half4 * sa4 = (threadgroup half4 *) (sa + a_row * NK + k_chunk * 16);
            sa4[0] = temp_a[0]; sa4[1] = temp_a[1]; sa4[2] = temp_a[2]; sa4[3] = temp_a[3];

            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto tBv = tensor(ptrB + loop_k + rb * strideB, dextents<int32_t, 2>(NK, tileN), array<int, 2>({1, strideB}));
            mm.run(tBv, tA_decl, cT);

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        auto tC = tensor(sc, dextents<int32_t, 2>(NRA, tileN), array<int, 2>({1, NRA}));
        cT.store(tC);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (int r = 0; r < 8; ++r) {
            const int jj = row0 + 8 * r;
            if (jj < tileN) {
                const float4 g  = ((threadgroup float4 *) (sc + jj * NRA))[col4];
                const float4 sg = 1.0f / (1.0f + exp(-g));
                const float4 xv = float4(((device const vec<TX, 4> *) (srcX + (uint64_t)(rb + jj) * args.nb_x2 + (uint64_t) h * args.nb_x1 + (uint64_t) ra * sizeof(TX)))[col4]);
                acc[r] = fma(xv, sg, acc[r]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    FOR_UNROLL (int r = 0; r < 8; ++r) {
        const int jj = row0 + 8 * r;
        if (jj < tileN) {
            ((device float4 *) (dst + (uint64_t)(rb + jj) * args.nb_d1 + (uint64_t) ra * sizeof(float)))[col4] = args.scale * acc[r];
        }
    }
}

typedef decltype(kernel_mul_mm_tensor_hc_up_pre_q4_K_impl<float>) kernel_mul_mm_tensor_hc_up_pre_q4_K_t;
template [[host_name("kernel_mul_mm_tensor_hc_up_pre_q4_K_f32")]] kernel kernel_mul_mm_tensor_hc_up_pre_q4_K_t kernel_mul_mm_tensor_hc_up_pre_q4_K_impl<float>;
template [[host_name("kernel_mul_mm_tensor_hc_up_pre_q4_K_f16")]] kernel kernel_mul_mm_tensor_hc_up_pre_q4_K_t kernel_mul_mm_tensor_hc_up_pre_q4_K_impl<half>;

// 8-simdgroup NRB=128, NK=64 double-buffered variant of hc_up_pre (GGML_METAL_HC_UP_PRE_N2=1, default on):
//   - 256 threads load 64x64 half A tile (1 dequantize_q4_K/thread, 0 idle threads), double-buffered in 16 KB shmem
//   - 4x fewer K-loop barriers (K=256 -> 4 steps x 1 barrier), 2x less q4_K dequant work, 2D L2/SLC swizzle (sw=2)
//   - Two 64x64 matmul2d accumulators sharing tA, flushed sequentially through 16 KB sc (same 16 KB shmem budget)
template <typename TX>
kernel void kernel_mul_mm_tensor_hc_up_pre_n2_q4_K_impl(
        constant ggml_metal_kargs_mul_mm_hc_up_pre & args,
        device const char * srcA,
        device const char * srcB,
        device const char * srcX,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  tgpg  [[threadgroups_per_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const int K = args.ne00;
    const int N = args.ne1;

    constexpr int NRA      = 64;
    constexpr int NRB_HALF = 64;
    constexpr int NRB      = 128;
    constexpr int NK       = 64;

    // 2D L2/SLC swizzle (sw=2 along N, same as wn2)
    constexpr uint sw = 2;
    const uint tid = tgpig.y * tgpg.x + tgpig.x;
    const uint group_size = tgpg.y * sw;
    const uint group_id = tid / group_size;
    const uint rem = tid - group_id * group_size;
    const uint x0 = group_id * sw;
    const uint w_eff = min(sw, tgpg.x - x0);
    const uint gy = rem / w_eff;
    const uint gx = x0 + (rem - gy * w_eff);

    const int ra = (int) gy * NRA;
    const int rb = (int) gx * NRB;
    const int tileN  = min(NRB, N - rb);
    const int tileN0 = min(NRB_HALF, tileN);
    const int tileN1 = max(0, tileN - NRB_HALF);

    threadgroup half  * sa0 = (threadgroup half  *) shmem;             // 64*64*2 = 8 KB
    threadgroup half  * sa1 = sa0 + NRA * NK;                          // 64*64*2 = 8 KB (16 KB total)
    threadgroup float * sc  = (threadgroup float *) shmem;             // 64*64*4 = 16 KB (aliased)

    device float * ptrB = (device float *) srcB;
    const int strideB = args.nb11 / sizeof(float);

    auto tA_decl = tensor(sa0,  dextents<int32_t, 2>(NK, NRA), array<int, 2>({1, NK}));
    auto tB_decl = tensor(ptrB, dextents<int32_t, 2>(K,  N),   array<int, 2>({1, strideB}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NRB_HALF, NRA, NK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<8>> mm;

    float4 acc0[4];
    float4 acc1[4];
    FOR_UNROLL (int r = 0; r < 4; ++r) {
        acc0[r] = float4(0.0f);
        acc1[r] = float4(0.0f);
    }

    // 256 threads: 16 rows x 16 float4s in epilogue, 64 rows x 4 16-elem chunks in dequant
    const int col4    = tiitg & 15;
    const int row0    = tiitg >> 4; // 0..15
    const int a_row   = tiitg >> 2; // 0..63
    const int k_chunk = tiitg & 3;  // 0..3

    for (int h = 0; h < args.n_hc; ++h) {
        auto cT0 = mm.get_destination_cooperative_tensor<decltype(tB_decl), decltype(tA_decl), float>();
        auto cT1 = mm.get_destination_cooperative_tensor<decltype(tB_decl), decltype(tA_decl), float>();
        device const block_q4_K * row_ptr = (device const block_q4_K *) (srcA + (uint64_t)(h * args.n_embd + ra + a_row) * args.nb01);

        auto dequant_a = [&](int loop_k, threadgroup half * dst_sa) {
            const int k_pos     = loop_k + k_chunk * 16;
            const int block_idx = k_pos / (16 * QK_NL);
            const short il      = (k_pos / 16) % QK_NL;
            half4x4 temp_a;
            dequantize_q4_K_t(row_ptr + block_idx, il, temp_a);
            threadgroup half4 * sa4 = (threadgroup half4 *) (dst_sa + a_row * NK + k_chunk * 16);
            sa4[0] = temp_a[0]; sa4[1] = temp_a[1]; sa4[2] = temp_a[2]; sa4[3] = temp_a[3];
        };

        dequant_a(0, sa0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int buf = 0;
        for (int loop_k = 0; loop_k < K; loop_k += NK) {
            threadgroup half * cur_sa  = (buf == 0) ? sa0 : sa1;
            threadgroup half * next_sa = (buf == 0) ? sa1 : sa0;

            auto tAv  = tensor(cur_sa, dextents<int32_t, 2>(NK, NRA), array<int, 2>({1, NK}));
            auto tBv0 = tensor(ptrB + loop_k + rb * strideB, dextents<int32_t, 2>(NK, tileN0), array<int, 2>({1, strideB}));
            mm.run(tBv0, tAv, cT0);
            if (tileN1 > 0) {
                auto tBv1 = tensor(ptrB + loop_k + (rb + NRB_HALF) * strideB, dextents<int32_t, 2>(NK, tileN1), array<int, 2>({1, strideB}));
                mm.run(tBv1, tAv, cT1);
            }

            if (loop_k + NK < K) {
                dequant_a(loop_k + NK, next_sa);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            buf ^= 1;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tC0 = tensor(sc, dextents<int32_t, 2>(NRA, tileN0), array<int, 2>({1, NRA}));
        cT0.store(tC0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (int r = 0; r < 4; ++r) {
            const int jj = row0 + 16 * r;
            if (jj < tileN0) {
                const float4 g  = ((threadgroup float4 *) (sc + jj * NRA))[col4];
                const float4 sg = 1.0f / (1.0f + exp(-g));
                const float4 xv = float4(((device const vec<TX, 4> *) (srcX + (uint64_t)(rb + jj) * args.nb_x2 + (uint64_t) h * args.nb_x1 + (uint64_t) ra * sizeof(TX)))[col4]);
                acc0[r] = fma(xv, sg, acc0[r]);
            }
        }

        if (tileN1 > 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tC1 = tensor(sc, dextents<int32_t, 2>(NRA, tileN1), array<int, 2>({1, NRA}));
            cT1.store(tC1);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (int r = 0; r < 4; ++r) {
                const int jj = row0 + 16 * r;
                if (jj < tileN1) {
                    const float4 g  = ((threadgroup float4 *) (sc + jj * NRA))[col4];
                    const float4 sg = 1.0f / (1.0f + exp(-g));
                    const float4 xv = float4(((device const vec<TX, 4> *) (srcX + (uint64_t)(rb + NRB_HALF + jj) * args.nb_x2 + (uint64_t) h * args.nb_x1 + (uint64_t) ra * sizeof(TX)))[col4]);
                    acc1[r] = fma(xv, sg, acc1[r]);
                }
            }
        }

        if (h + 1 < args.n_hc) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    FOR_UNROLL (int r = 0; r < 4; ++r) {
        const int jj = row0 + 16 * r;
        if (jj < tileN0) {
            ((device float4 *) (dst + (uint64_t)(rb + jj) * args.nb_d1 + (uint64_t) ra * sizeof(float)))[col4] = args.scale * acc0[r];
        }
        if (jj < tileN1) {
            ((device float4 *) (dst + (uint64_t)(rb + NRB_HALF + jj) * args.nb_d1 + (uint64_t) ra * sizeof(float)))[col4] = args.scale * acc1[r];
        }
    }
}

typedef decltype(kernel_mul_mm_tensor_hc_up_pre_n2_q4_K_impl<float>) kernel_mul_mm_tensor_hc_up_pre_n2_q4_K_t;
template [[host_name("kernel_mul_mm_tensor_hc_up_pre_n2_q4_K_f32")]] kernel kernel_mul_mm_tensor_hc_up_pre_n2_q4_K_t kernel_mul_mm_tensor_hc_up_pre_n2_q4_K_impl<float>;
template [[host_name("kernel_mul_mm_tensor_hc_up_pre_n2_q4_K_f16")]] kernel kernel_mul_mm_tensor_hc_up_pre_n2_q4_K_t kernel_mul_mm_tensor_hc_up_pre_n2_q4_K_impl<half>;

// src0 is already stored in the operand type, so the A operand can wrap device memory directly
template<typename SA, typename T1>
kernel void kernel_mul_mm_tensor_direct(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * srcA,
        device const char * srcB,
        device       char * dst,
        uint3  tgpig [[threadgroup_position_in_grid]]) {
    const int K = args.ne00;
    const int M = args.ne0;
    const int N = args.ne1;

    const int im  = tgpig.z;
    const int i12 = im % FC_mul_mm_ne12;
    const int i13 = im / FC_mul_mm_ne12;

    const uint64_t offset0 = (i12/FC_mul_mm_r2)*args.nb02 + (i13/FC_mul_mm_r3)*args.nb03;

    constexpr int NRB = SZ_SIMDGROUP * N_MM_BLOCK_X * N_MM_SIMD_GROUP_X;
    constexpr int NRA = SZ_SIMDGROUP * N_MM_BLOCK_Y * N_MM_SIMD_GROUP_Y;

    const int ra = tgpig.y * NRA;
    const int rb = tgpig.x * NRB;

    // clamp the tiles so that the device reads stay in bounds
    const int tileM = min(NRA, M - ra);
    const int tileN = min(NRB, N - rb);

    const int strideA = args.nb01 / sizeof(SA);
    const int strideB = args.nb11 / sizeof(T1);

    auto tA = tensor((device SA *)(srcA + offset0 + (uint64_t) ra * args.nb01),
                     dextents<int32_t, 2>(K, tileM), array<int, 2>({1, strideA}));

    auto tB = tensor((device T1 *)(srcB + args.nb12*i12 + args.nb13*i13 + (uint64_t) rb * args.nb11),
                     dextents<int32_t, 2>(K, tileN), array<int, 2>({1, strideB}));

    // note: K is dynamic_extent, the op reads it from the operand extents
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y>> mm;

    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();

    mm.run(tB, tA, cT);

    // a slice is not used because its byte offset is int32 and wraps at 2 GiB
    // ref: https://github.com/ggml-org/llama.cpp/pull/28748
    device float * dstTile = (device float *)dst + (uint64_t) im * N * M + (uint64_t) rb * M + ra;

    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, M}));
    cT.store(tD);
}

template<typename S0, typename S1, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<S0>::type &), typename T0, typename T1, bool REDUCE>
inline void mul_mm_id_tensor_body(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src0,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device       char * dst,
        device const float * weights,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    using S0_4x4 = typename value_type_4x4<S0>::type;
    using S0_8x8 = typename value_type_8x8<S0>::type;
    using S1_2x4 = typename value_type_2x4<S1>::type;
    using S1_8x8 = typename value_type_8x8<S1>::type;
    using T0_4x4 = typename value_type_4x4<T0>::type;
    using T1_2x4 = typename value_type_2x4<T1>::type;

    constexpr int NR0 = 64;
    // 64 tokens per tile (FC_mul_mm_id_ntile, 2026-12-12) halves the dequantization of the weights for experts with many
    //   tokens (long prefill batches); 32 otherwise. The matmul runs on quarters of 16 tokens, skipped when empty
    const int NR1 = FC_mul_mm_id_ntile;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + NR0*NK*sizeof(S0));

    threadgroup float * sc = (threadgroup float *)(shmem);

#if defined(GGML_METAL_HAS_BF16)
    constexpr bool use_lut = is_same<block_q, block_f8_e4m3>::value && (is_same<S0, half>::value || is_same<S0, bfloat>::value);
#else
    constexpr bool use_lut = is_same<S0, half>::value && is_same<block_q, block_f8_e4m3>::value;
#endif

    threadgroup S0 * lut = (threadgroup S0 *)(shmem + NR0*NK*sizeof(S0) + NR1*NK*sizeof(S1));
    if (use_lut) {
        for (int i = tiitg; i < 256; i += N_SIMDWIDTH*4) {
            lut[i] = (S0) f8_e4m3_to_fp32(i);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int tile = FC_mul_mm_id_swizzle ? (int) tgpig.y : (int) tgpig.x; // entry tile, described by the prepass
    const int r0   = (FC_mul_mm_id_swizzle ? (int) tgpig.x : (int) tgpig.y) * NR0;

    device const uint32_t * tpe_u32 = (device const uint32_t *) (htpe);
    device const int32_t  * ids_i32 = (device const int32_t  *) (hids);

    // the prepass emits one (expert, first entry, valid rows) descriptor per tile that has
    // work - the grid is sized by a static upper bound, so the tail early exits
    if (tile >= (int) tpe_u32[0]) {
        return;
    }

    const int im  = tpe_u32[1 + 3*tile];     // expert
    const int idb = tpe_u32[1 + 3*tile + 1]; // first entry of this tile in hids

    // number of entries in this tile, always <= NR1
    const short nr1 = (short) ((tpe_u32[1 + 3*tile + 2] < NR1) ? tpe_u32[1 + 3*tile + 2] : NR1);

    // if this block is of 64x32 shape or smaller
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;

    // a thread shouldn't load data outside of the matrix
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1; // 0 .. 63

    const short il0 = (tiitg % NL0);

    const short i13 = 0;

    const uint64_t offset0 = im*args.nb02 + i13*args.nb03;
    const short    offset1 = il0/nl;

    const short iy = 8*(tiitg % NL1);

    // the token tile is split in quarters of 16 tokens (2 with NR1 = 32, 4 with NR1 = 64), skipped when the expert did not
    //   fill them: each token row goes through the same 16x64x32 matmul in the same order whatever the tile
    constexpr short NR1H = 16;

    auto tA  = tensor<threadgroup S0, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(NK, NR0));

    // sb is [NR1][NK] row-major
    auto tB0 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb,             dextents<int32_t, 2>(NK, NR1H));
    auto tB1 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb + NR1H*NK,   dextents<int32_t, 2>(NK, NR1H));
    auto tB2 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb + 2*NR1H*NK, dextents<int32_t, 2>(NK, NR1H));
    auto tB3 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb + 3*NR1H*NK, dextents<int32_t, 2>(NK, NR1H));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NR1H, NR0, NK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;


    const short lr1  = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1; // 0 .. 31
    const short lr1b = ((short)tiitg/NL1 + 32) < nr1 ? ((short)tiitg/NL1 + 32) : nr1 - 1; // 32 .. 63 (NR1 = 64)

    short il = il0;

    const int id = ids_i32[idb + lr1];

    const short i11 = (id % args.ne20) % args.ne11;
    const int   i12 = (id / args.ne20);

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*i11
        + args.nb10*iy);

    // second row of tokens (NR1 = 64)
    const int id_b = ids_i32[idb + lr1b];
    device const T1 * y_b = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*(id_b / args.ne20)
        + args.nb11*((id_b % args.ne20) % args.ne11)
        + args.nb10*iy);

    const bool has_hi = nr1 > NR1H;
    const bool has_q2 = NR1 > 32 && nr1 > 2*NR1H;
    const bool has_q3 = NR1 > 32 && nr1 > 3*NR1H;

    auto cT0 = mm.get_destination_cooperative_tensor<decltype(tB0), decltype(tA), float>();
    auto cT1 = mm.get_destination_cooperative_tensor<decltype(tB1), decltype(tA), float>();
    auto cT2 = mm.get_destination_cooperative_tensor<decltype(tB2), decltype(tA), float>();
    auto cT3 = mm.get_destination_cooperative_tensor<decltype(tB3), decltype(tA), float>();

    if (FC_mul_mm_id_dbuf && !use_lut && !FC_mul_mm_bc_inp && NR1 == 64) {
        // Double-buffered sa+sb in 16 KB (exact same budget as sc): 1 barrier/K-step, overlaps NAX with dequant + src1 gather
        constexpr size_t SA_BYTES = NR0 * NK * sizeof(S0);
        constexpr size_t SB_BYTES = 64  * NK * sizeof(S1);
        threadgroup S0 * sa1 = (threadgroup S0 *)(shmem + SA_BYTES + SB_BYTES);
        threadgroup S1 * sb1 = (threadgroup S1 *)(shmem + 2*SA_BYTES + SB_BYTES);

        auto tA1   = tensor<threadgroup S0, dextents<int32_t, 2>, tensor_inline>(sa1,               dextents<int32_t, 2>(NK, NR0));
        auto tB0_1 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb1,               dextents<int32_t, 2>(NK, NR1H));
        auto tB1_1 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb1 +   NR1H*NK,   dextents<int32_t, 2>(NK, NR1H));
        auto tB2_1 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb1 + 2*NR1H*NK,   dextents<int32_t, 2>(NK, NR1H));
        auto tB3_1 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb1 + 3*NR1H*NK,   dextents<int32_t, 2>(NK, NR1H));

        const short sx = (tiitg % NL1);
        const short sy = (tiitg / NL1) / 8;
        const short ly = (tiitg / NL1) % 8;
        const int sa_off  = (tiitg / NL0) * NK + 16 * il0;
        const int sb_off0 = NK * (8 * sy + ly) + 8 * sx;
        const int sb_off1 = NK * (32 + 8 * sy + ly) + 8 * sx;

        auto load_tile = [&](threadgroup S0 * dst_sa, threadgroup S1 * dst_sb) {
            S0_4x4 temp_a;
            mul_mm_tensor_dequant<S0, block_q, nl, dequantize_func, T0, T1>::apply(x, il, temp_a, lut);
            const S1_2x4 temp_b0 = (S1_2x4)(*((device const T1_2x4 *) y));
            const S1_2x4 temp_b1 = has_q2 ? (S1_2x4)(*((device const T1_2x4 *) y_b)) : S1_2x4(0);

            threadgroup vec<S0, 4> * sa4 = (threadgroup vec<S0, 4> *) (dst_sa + sa_off);
            sa4[0] = temp_a[0];
            sa4[1] = temp_a[1];
            sa4[2] = temp_a[2];
            sa4[3] = temp_a[3];

            *(threadgroup S1_2x4 *)(dst_sb + sb_off0) = temp_b0;
            if (has_q2) {
                *(threadgroup S1_2x4 *)(dst_sb + sb_off1) = temp_b1;
            }

            il = (il + 2 < nl) ? il + 2 : il % 2;
            x  = (il < 2) ? x + (2 + nl - 1)/nl : x;
            y   += NK;
            y_b += NK;
        };

        load_tile(sa, sb);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int buf = 0;
        for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
            if (buf == 0) {
                auto sA  = tA.slice(0, 0);
                auto sB0 = tB0.slice(0, 0);
                mm.run(sB0, sA, cT0);
                if (has_hi) { auto sB1 = tB1.slice(0, 0); mm.run(sB1, sA, cT1); }
                if (has_q2) { auto sB2 = tB2.slice(0, 0); mm.run(sB2, sA, cT2); }
                if (has_q3) { auto sB3 = tB3.slice(0, 0); mm.run(sB3, sA, cT3); }
            } else {
                auto sA  = tA1.slice(0, 0);
                auto sB0 = tB0_1.slice(0, 0);
                mm.run(sB0, sA, cT0);
                if (has_hi) { auto sB1 = tB1_1.slice(0, 0); mm.run(sB1, sA, cT1); }
                if (has_q2) { auto sB2 = tB2_1.slice(0, 0); mm.run(sB2, sA, cT2); }
                if (has_q3) { auto sB3 = tB3_1.slice(0, 0); mm.run(sB3, sA, cT3); }
            }
            if (loop_k + NK < args.ne00) {
                load_tile(buf == 0 ? sa1 : sa, buf == 0 ? sb1 : sb);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            buf ^= 1;
        }
    } else for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        // load data and store to threadgroup memory
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // no need for dequantization
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = i%8;
                const short ly = (tiitg/NL0)%8;
                //const short lx = (tiitg/NL0)%8;
                //const short ly = i%8;

                *(sa + NK*(8*sy + ly) + 8*sx + lx) = loop_k + 16*il + i < args.ne00 ? (S0) *((device T0 *) x + i) : 0;
            }
        } else {
            S0_4x4 temp_a;
            mul_mm_tensor_dequant<S0, block_q, nl, dequantize_func, T0, T1>::apply(x, il, temp_a, lut);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup vec<S0, 4> * sa4 = (threadgroup vec<S0, 4> *) (sa + (tiitg / NL0) * NK + 16 * il0);
            sa4[0] = temp_a[0];
            sa4[1] = temp_a[1];
            sa4[2] = temp_a[2];
            sa4[3] = temp_a[3];
        }

        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;

                const short lx = i;
                const short ly = (tiitg/NL1)%8;
                //const short lx = (tiitg/NL1)%8;
                //const short ly = i;

                *(sb + NK*(8*sy + ly) + 8*sx + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
                if (has_q2) {
                    *(sb + NK*(32 + 8*sy + ly) + 8*sx + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y_b + i) : 0;
                }
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

            //const short lx = i;
            const short ly = (tiitg/NL1)%8;
            //const short lx = (tiitg/NL1)%8;
            //const short ly = i;

            *(threadgroup S1_2x4 *)(sb + NK*(8*sy + ly) + 8*sx) = (S1_2x4)(*((device T1_2x4 *) y));
            if (has_q2) {
                *(threadgroup S1_2x4 *)(sb + NK*(32 + 8*sy + ly) + 8*sx) = (S1_2x4)(*((device T1_2x4 *) y_b));
            }
        }

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y   += NK;
        y_b += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA  = tA.slice(0, 0);
        auto sB0 = tB0.slice(0, 0);

        mm.run(sB0, sA, cT0);

        if (has_hi) {
            auto sB1 = tB1.slice(0, 0);

            mm.run(sB1, sA, cT1);
        }

        if (has_q2) {
            auto sB2 = tB2.slice(0, 0);

            mm.run(sB2, sA, cT2);
        }

        if (has_q3) {
            auto sB3 = tB3.slice(0, 0);

            mm.run(sB3, sA, cT3);
        }
    }

    // block is smaller than 64x32, we should avoid writing data outside of the matrix
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tC0 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc,             dextents<int32_t, 2>(NR0, NR1H));
    cT0.store(tC0);

    if (has_hi) {
        auto tC1 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc + NR1H*NR0, dextents<int32_t, 2>(NR0, NR1H));
        cT1.store(tC1);
    }

    if (has_q2) {
        auto tC2 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc + 2*NR1H*NR0, dextents<int32_t, 2>(NR0, NR1H));
        cT2.store(tC2);
    }

    if (has_q3) {
        auto tC3 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc + 3*NR1H*NR0, dextents<int32_t, 2>(NR0, NR1H));
        cT3.store(tC3);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short j = sgitg; j < nr1; j += 4) {
        const int id = ids_i32[idb + j];

        const short ide = id % args.ne20;
        const int   idt = id / args.ne20;

        threadgroup float  * C  = (threadgroup float  *) shmem + j*NR0;

        if (REDUCE) {
            const float w = weights[(uint64_t) idt * args.ne20 + ide];
            device atomic<float> * DA = (device atomic<float> *) dst + r0 + (uint64_t) idt * args.ne0;
            for (int i = tiisg; i < nr0; i += 32) {
                atomic_fetch_add_explicit(DA + i, C[i] * w, memory_order_relaxed);
            }
        } else {
            device float  * D  = (device float  *) dst + r0 + (uint64_t) ide*args.ne0 + (uint64_t) idt*args.ne1*args.ne0;
            device float4 * D4 = (device float4 *) D;
            threadgroup float4 * C4 = (threadgroup float4 *) C;

            int i = tiisg;
            for (; i < nr0/4; i += 32) {
                *(D4 + i) = *(C4 + i);
            }

            i = (4*(nr0/4)) + tiisg;
            for (; i < nr0; i += 32) {
                *(D + i) = *(C + i);
            }
        }
    }
}

template<typename S0, typename S1, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<S0>::type &), typename T0, typename T1>
kernel void kernel_mul_mm_id_tensor(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src0,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_mm_id_tensor_body<S0, S1, block_q, nl, dequantize_func, T0, T1, false>(
            args, src0, src1, htpe, hids, dst, nullptr, shmem, tgpig, tiitg, tiisg, sgitg);
}

// Fused ffn_moe_down (MUL_MAT_ID) + weighted MOE_REDUCE (GGML_METAL_FUSION_MMID_REDUCE):
//   Scales each expert row by weights[tok, ide] directly from shmem and atomically accumulates into
//   zeroed [ne0, T] dst (23 MB, fits in A20 SLC). Eliminates 184 MB down write + 207 MB MOE_REDUCE per layer.
template<typename S0, typename S1, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<S0>::type &), typename T0, typename T1>
kernel void kernel_mul_mm_id_tensor_reduce(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src0,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device       char * dst,
        device const float * weights,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_mm_id_tensor_body<S0, S1, block_q, nl, dequantize_func, T0, T1, true>(
            args, src0, src1, htpe, hids, dst, weights, shmem, tgpig, tiitg, tiisg, sgitg);
}

// Fused MoE gate_up + SwiGLU tensor kernel (GGML_METAL_FUSION_MMID_SWIGLU):
//   8-simdgroup stacked 128-row tile: rows 0..63 = gate (r0..r0+63), rows 64..127 = up (n_ff+r0..n_ff+r0+63).
//   Uses the exact same single-pass K-loop and 4 cooperative tensors as w2 (th_max=832, 12 KB shmem),
//   halves src1 gathers vs NR0=64, and fuses silu(gate)*up directly in the epilogue with zero extra DRAM traffic.
//   args.ne0 = n_ff (half of src0->ne[1]), dst has shape [n_ff, ne20, ne21] contiguous F32.
template<typename S0, typename S1, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<S0>::type &), typename T0, typename T1>
kernel void kernel_mul_mm_id_tensor_swiglu(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src0,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    using S0_4x4 = typename value_type_4x4<S0>::type;
    using S1_2x4 = typename value_type_2x4<S1>::type;
    using T1_2x4 = typename value_type_2x4<T1>::type;

    constexpr int NR0_HALF = 64;
    constexpr int NR0      = 128; // 64 gate + 64 up stacked in one 128-row matmul2d tile
    const int NR1          = FC_mul_mm_id_ntile;
    constexpr int NK       = 32;
    constexpr int NL0      = NK / 16; // 2
    constexpr int NL1      = NK / 8;  // 4
    constexpr short NR1H   = 16;

    const int tile = FC_mul_mm_id_swizzle ? (int) tgpig.y : (int) tgpig.x;
    const int n_ff = args.ne0;
    const int r0   = (FC_mul_mm_id_swizzle ? (int) tgpig.x : (int) tgpig.y) * NR0_HALF;

    device const uint32_t * tpe_u32 = (device const uint32_t *) htpe;
    device const int32_t  * ids_i32 = (device const int32_t  *) hids;

    if (tile >= (int) tpe_u32[0]) {
        return;
    }

    const int im  = tpe_u32[1 + 3*tile];
    const int idb = tpe_u32[1 + 3*tile + 1];
    const short nr1 = (short) ((tpe_u32[1 + 3*tile + 2] < NR1) ? tpe_u32[1 + 3*tile + 2] : NR1);
    const short nr0 = (n_ff - r0 < NR0_HALF) ? (n_ff - r0) : NR0_HALF;

    const short lr0_raw   = (short) (tiitg / NL0); // 0..127 (0..63 = gate, 64..127 = up)
    const short local_r   = lr0_raw & 63;
    const short clamped_r = local_r < nr0 ? local_r : (nr0 - 1);
    const int   src_row   = (lr0_raw >= NR0_HALF ? n_ff : 0) + r0 + clamped_r;
    const short il0       = (short) (tiitg % NL0);
    const uint64_t offset0 = (uint64_t) im * args.nb02;
    const short    offset1 = il0 / nl;

    const short row1   = (short) (tiitg / NL1); // 0..63
    const short col1   = (short) (8 * (tiitg % NL1));
    const bool  valid1 = row1 < nr1;
    const short lr1    = valid1 ? row1 : (nr1 - 1);
    const int   id     = ids_i32[idb + lr1];

    device const block_q * x = (device const block_q *)(src0 + args.nb01 * src_row + offset0) + offset1;
    device const T1 * y = (device const T1 *)(src1
        + args.nb12 * (id / args.ne20)
        + args.nb11 * ((id % args.ne20) % args.ne11)
        + args.nb10 * col1);

    threadgroup S0 * sa = (threadgroup S0 *)(shmem);                     // 8 KB
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + NR0*NK*sizeof(S0)); // 4 KB

    auto tA  = tensor<threadgroup S0, dextents<int32_t, 2>, tensor_inline>(sa,             dextents<int32_t, 2>(NK, NR0));
    auto tB0 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb,             dextents<int32_t, 2>(NK, NR1H));
    auto tB1 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb +   NR1H*NK, dextents<int32_t, 2>(NK, NR1H));
    auto tB2 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb + 2*NR1H*NK, dextents<int32_t, 2>(NK, NR1H));
    auto tB3 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb + 3*NR1H*NK, dextents<int32_t, 2>(NK, NR1H));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NR1H, NR0, NK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<8>> mm;

    const bool has_hi = nr1 > NR1H;
    const bool has_q2 = NR1 > 32 && nr1 > 2*NR1H;
    const bool has_q3 = NR1 > 32 && nr1 > 3*NR1H;

    auto cT0 = mm.get_destination_cooperative_tensor<decltype(tB0), decltype(tA), float>();
    auto cT1 = mm.get_destination_cooperative_tensor<decltype(tB1), decltype(tA), float>();
    auto cT2 = mm.get_destination_cooperative_tensor<decltype(tB2), decltype(tA), float>();
    auto cT3 = mm.get_destination_cooperative_tensor<decltype(tB3), decltype(tA), float>();

    short il = il0;
    const int sa_off = lr0_raw * NK + 16 * il0;
    const int sb_off = row1 * NK + col1;

    if (FC_mul_mm_id_dbuf && NR1 == 64) {
        // Double-buffered sa+sb in 24 KB: 1 barrier/K-step, overlaps NAX with iq2 dequant + src1 gather
        constexpr size_t SA_BYTES = NR0 * NK * sizeof(S0);
        constexpr size_t SB_BYTES = 64  * NK * sizeof(S1);
        threadgroup S0 * sa1 = (threadgroup S0 *)(shmem + SA_BYTES + SB_BYTES);
        threadgroup S1 * sb1 = (threadgroup S1 *)(shmem + 2*SA_BYTES + SB_BYTES);

        auto tA1   = tensor<threadgroup S0, dextents<int32_t, 2>, tensor_inline>(sa1,               dextents<int32_t, 2>(NK, NR0));
        auto tB0_1 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb1,               dextents<int32_t, 2>(NK, NR1H));
        auto tB1_1 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb1 +   NR1H*NK,   dextents<int32_t, 2>(NK, NR1H));
        auto tB2_1 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb1 + 2*NR1H*NK,   dextents<int32_t, 2>(NK, NR1H));
        auto tB3_1 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb1 + 3*NR1H*NK,   dextents<int32_t, 2>(NK, NR1H));

        auto load_tile = [&](threadgroup S0 * dst_sa, threadgroup S1 * dst_sb) {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a);
            const S1_2x4 temp_b = valid1 ? (S1_2x4)(*((device const T1_2x4 *) y)) : S1_2x4(0);

            threadgroup vec<S0, 4> * sa4 = (threadgroup vec<S0, 4> *) (dst_sa + sa_off);
            sa4[0] = temp_a[0];
            sa4[1] = temp_a[1];
            sa4[2] = temp_a[2];
            sa4[3] = temp_a[3];
            *(threadgroup S1_2x4 *) (dst_sb + sb_off) = temp_b;

            il = (il + 2 < nl) ? il + 2 : il % 2;
            x  = (il < 2) ? x + (2 + nl - 1)/nl : x;
            y += NK;
        };

        load_tile(sa, sb);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int buf = 0;
        for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
            if (buf == 0) {
                auto sA  = tA.slice(0, 0);
                auto sB0 = tB0.slice(0, 0);
                mm.run(sB0, sA, cT0);
                if (has_hi) { auto sB1 = tB1.slice(0, 0); mm.run(sB1, sA, cT1); }
                if (has_q2) { auto sB2 = tB2.slice(0, 0); mm.run(sB2, sA, cT2); }
                if (has_q3) { auto sB3 = tB3.slice(0, 0); mm.run(sB3, sA, cT3); }
            } else {
                auto sA  = tA1.slice(0, 0);
                auto sB0 = tB0_1.slice(0, 0);
                mm.run(sB0, sA, cT0);
                if (has_hi) { auto sB1 = tB1_1.slice(0, 0); mm.run(sB1, sA, cT1); }
                if (has_q2) { auto sB2 = tB2_1.slice(0, 0); mm.run(sB2, sA, cT2); }
                if (has_q3) { auto sB3 = tB3_1.slice(0, 0); mm.run(sB3, sA, cT3); }
            }
            if (loop_k + NK < args.ne00) {
                load_tile(buf == 0 ? sa1 : sa, buf == 0 ? sb1 : sb);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            buf ^= 1;
        }
    } else {
        threadgroup vec<S0, 4> * sa4 = (threadgroup vec<S0, 4> *) (sa + sa_off);
        threadgroup S1_2x4     * sb8 = (threadgroup S1_2x4     *) (sb + sb_off);

        for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a);
            // Hoist scattered src1 gather before barrier 1 to overlap DRAM latency with dequant & previous NAX
            const S1_2x4 temp_b = valid1 ? (S1_2x4)(*((device const T1_2x4 *) y)) : S1_2x4(0);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            sa4[0] = temp_a[0];
            sa4[1] = temp_a[1];
            sa4[2] = temp_a[2];
            sa4[3] = temp_a[3];
            *sb8 = temp_b;

            il = (il + 2 < nl) ? il + 2 : il % 2;
            x  = (il < 2) ? x + (2 + nl - 1)/nl : x;
            y += NK;

            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto sA  = tA.slice(0, 0);
            auto sB0 = tB0.slice(0, 0);
            mm.run(sB0, sA, cT0);
            if (has_hi) {
                auto sB1 = tB1.slice(0, 0);
                mm.run(sB1, sA, cT1);
            }
            if (has_q2) {
                auto sB2 = tB2.slice(0, 0);
                mm.run(sB2, sA, cT2);
            }
            if (has_q3) {
                auto sB3 = tB3.slice(0, 0);
                mm.run(sB3, sA, cT3);
            }
        }
    }

    // Epilogue: 16 tokens x 128 cols (0..63 = gate, 64..127 = up) in 8 KB shmem -> direct SwiGLU write
    threadgroup float * sc = (threadgroup float *) shmem;
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NR0, NR1H));

    auto flush_quarter = [&](short j0, short q_len) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short jj = sgitg; jj < q_len; jj += 8) {
            const int id_out = ids_i32[idb + j0 + jj];
            const short ide = id_out % args.ne20;
            const int   idt = id_out / args.ne20;
            device float4 * D4 = (device float4 *) ((device float *) dst + r0 + (uint64_t) ide * n_ff + (uint64_t) idt * args.ne1 * n_ff);
            threadgroup float4 * C4 = (threadgroup float4 *) (sc + jj * NR0);
            if ((int) tiisg < nr0 / 4) {
                const float4 g = C4[tiisg];
                const float4 u = C4[16 + tiisg];
                D4[tiisg] = (g / (1.0f + exp(-g))) * u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    };

    threadgroup_barrier(mem_flags::mem_threadgroup);
    cT0.store(tC);
    flush_quarter(0, min(NR1H, nr1));
    if (has_hi) {
        cT1.store(tC);
        flush_quarter(NR1H, min(NR1H, (short)(nr1 - NR1H)));
    }
    if (has_q2) {
        cT2.store(tC);
        flush_quarter(2*NR1H, min(NR1H, (short)(nr1 - 2*NR1H)));
    }
    if (has_q3) {
        cT3.store(tC);
        flush_quarter(3*NR1H, min(NR1H, (short)(nr1 - 3*NR1H)));
    }
}

// Wide MoE expert matmul (GGML_METAL_MMID_WIDE=1): NR0=128, NR1=64, NK=32, 8 simdgroups (256 threads), 12 KB shmem.
//   Halves src1 gather traffic and threadgroup count vs NR0=64; each thread loads 1 weight block and <= 1 src1 row chunk.
//   Bit-exact with NR0=64 (same 16-token quarter K-reduction order).
template<typename S0, typename S1, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<S0>::type &), typename T0, typename T1>
kernel void kernel_mul_mm_id_tensor_w2(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src0,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    using S0_4x4 = typename value_type_4x4<S0>::type;
    using S1_2x4 = typename value_type_2x4<S1>::type;
    using T1_2x4 = typename value_type_2x4<T1>::type;

    constexpr int NR0  = 128;
    constexpr int NR1  = 64;
    constexpr int NK   = 32;
    constexpr int NL0  = NK / 16; // 2
    constexpr int NL1  = NK / 8;  // 4
    constexpr short NR1H = 16;

    const int tile = FC_mul_mm_id_swizzle ? (int) tgpig.y : (int) tgpig.x;
    const int r0   = (FC_mul_mm_id_swizzle ? (int) tgpig.x : (int) tgpig.y) * NR0;

    device const uint32_t * tpe_u32 = (device const uint32_t *) htpe;
    device const int32_t  * ids_i32 = (device const int32_t  *) hids;

    if (tile >= (int) tpe_u32[0]) {
        return;
    }

    const int im  = tpe_u32[1 + 3*tile];
    const int idb = tpe_u32[1 + 3*tile + 1];
    const short nr1 = (short) ((tpe_u32[1 + 3*tile + 2] < NR1) ? tpe_u32[1 + 3*tile + 2] : NR1);
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;

    const short lr0_raw = (short) (tiitg / NL0); // 0..127
    const short lr0     = lr0_raw < nr0 ? lr0_raw : (nr0 - 1);
    const short il0     = (short) (tiitg % NL0); // 0..1
    const uint64_t offset0 = (uint64_t) im * args.nb02;
    const short    offset1 = il0 / nl;

    const short row1   = (short) (tiitg / NL1); // 0..63
    const short col1   = (short) (8 * (tiitg % NL1)); // 0, 8, 16, 24
    const bool  valid1 = row1 < nr1;
    const short lr1    = valid1 ? row1 : (nr1 - 1);
    const int   id     = ids_i32[idb + lr1];

    device const block_q * x = (device const block_q *)(src0 + args.nb01 * (r0 + lr0) + offset0) + offset1;
    device const T1 * y = (device const T1 *)(src1
        + args.nb12 * (id / args.ne20)
        + args.nb11 * ((id % args.ne20) % args.ne11)
        + args.nb10 * col1);

    threadgroup S0 * sa = (threadgroup S0 *)(shmem);                    // 8 KB
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + NR0*NK*sizeof(S0)); // 4 KB

    auto tA  = tensor<threadgroup S0, dextents<int32_t, 2>, tensor_inline>(sa,             dextents<int32_t, 2>(NK, NR0));
    auto tB0 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb,             dextents<int32_t, 2>(NK, NR1H));
    auto tB1 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb +   NR1H*NK, dextents<int32_t, 2>(NK, NR1H));
    auto tB2 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb + 2*NR1H*NK, dextents<int32_t, 2>(NK, NR1H));
    auto tB3 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb + 3*NR1H*NK, dextents<int32_t, 2>(NK, NR1H));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NR1H, NR0, NK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<8>> mm;

    const bool has_hi = nr1 > NR1H;
    const bool has_q2 = nr1 > 2*NR1H;
    const bool has_q3 = nr1 > 3*NR1H;

    auto cT0 = mm.get_destination_cooperative_tensor<decltype(tB0), decltype(tA), float>();
    auto cT1 = mm.get_destination_cooperative_tensor<decltype(tB1), decltype(tA), float>();
    auto cT2 = mm.get_destination_cooperative_tensor<decltype(tB2), decltype(tA), float>();
    auto cT3 = mm.get_destination_cooperative_tensor<decltype(tB3), decltype(tA), float>();

    short il = il0;
    threadgroup vec<S0, 4> * sa4 = (threadgroup vec<S0, 4> *) (sa + lr0_raw * NK + 16 * il0);
    threadgroup S1_2x4     * sb8 = (threadgroup S1_2x4     *) (sb + row1 * NK + col1);

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        S0_4x4 temp_a;
        dequantize_func(x, il, temp_a);
        const S1_2x4 temp_b = valid1 ? (S1_2x4)(*((device const T1_2x4 *) y)) : S1_2x4(0);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        sa4[0] = temp_a[0];
        sa4[1] = temp_a[1];
        sa4[2] = temp_a[2];
        sa4[3] = temp_a[3];
        *sb8 = temp_b;

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;
        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA  = tA.slice(0, 0);
        auto sB0 = tB0.slice(0, 0);
        mm.run(sB0, sA, cT0);
        if (has_hi) {
            auto sB1 = tB1.slice(0, 0);
            mm.run(sB1, sA, cT1);
        }
        if (has_q2) {
            auto sB2 = tB2.slice(0, 0);
            mm.run(sB2, sA, cT2);
        }
        if (has_q3) {
            auto sB3 = tB3.slice(0, 0);
            mm.run(sB3, sA, cT3);
        }
    }

    // Epilogue: 16 tokens at a time -> 8 KB shmem (fits inside 12 KB)
    threadgroup float * sc = (threadgroup float *) shmem;
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NR0, NR1H));

    auto flush_quarter = [&](short j0, short q_len) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short jj = sgitg; jj < q_len; jj += 8) {
            const int id_out = ids_i32[idb + j0 + jj];
            const short ide = id_out % args.ne20;
            const int   idt = id_out / args.ne20;
            device float  * D  = (device float  *) dst + r0 + (uint64_t) ide * args.ne0 + (uint64_t) idt * args.ne1 * args.ne0;
            device float4 * D4 = (device float4 *) D;
            threadgroup float  * C  = sc + jj * NR0;
            threadgroup float4 * C4 = (threadgroup float4 *) C;
            for (int i = tiisg; i < nr0 / 4; i += 32) {
                D4[i] = C4[i];
            }
            for (int i = 4 * (nr0 / 4) + tiisg; i < nr0; i += 32) {
                D[i] = C[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    };

    threadgroup_barrier(mem_flags::mem_threadgroup);
    cT0.store(tC);
    flush_quarter(0, min(NR1H, nr1));
    if (has_hi) {
        cT1.store(tC);
        flush_quarter(NR1H, min(NR1H, (short)(nr1 - NR1H)));
    }
    if (has_q2) {
        cT2.store(tC);
        flush_quarter(2*NR1H, min(NR1H, (short)(nr1 - 2*NR1H)));
    }
    if (has_q3) {
        cT3.store(tC);
        flush_quarter(3*NR1H, min(NR1H, (short)(nr1 - 3*NR1H)));
    }
}

// matrix-matrix multiplication
//

typedef decltype(kernel_mul_mm_tensor<half, half, float4x4, 1, dequantize_f32, float, float>) mul_mm_tensor_t;

template [[host_name("kernel_mul_mm_tensor_f32_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, float4x4, 1, dequantize_f32, float, float>;
template [[host_name("kernel_mul_mm_tensor_f16_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, half4x4,  1, dequantize_f16, half,  float>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_tensor_f32_f32_prec_bf16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<bfloat, bfloat, float4x4, 1, dequantize_f32, float, float>;
#endif


#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_tensor_bf16_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<bfloat, bfloat, bfloat4x4, 1, dequantize_bf16, bfloat, float>;
template [[host_name("kernel_mul_mm_tensor_bf16_bf16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<bfloat, bfloat, bfloat4x4, 1, dequantize_bf16, bfloat, bfloat>;
template [[host_name("kernel_mul_mm_tensor_f8_e4m3_bf16")]]kernel mul_mm_tensor_t kernel_mul_mm_tensor<bfloat, bfloat, block_f8_e4m3, 2, dequantize_f8_e4m3, float, bfloat>;
#endif
template [[host_name("kernel_mul_mm_tensor_q1_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q1_0,    8,     dequantize_q1_0,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q2_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q2_0,    4,     dequantize_q2_0,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q4_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_0,    2,     dequantize_q4_0,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q4_1_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_1,    2,     dequantize_q4_1,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q5_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_0,    2,     dequantize_q5_0,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q5_1_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_1,    2,     dequantize_q5_1,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q8_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q8_0,    2,     dequantize_q8_0,    float, float>;
template [[host_name("kernel_mul_mm_tensor_f8_e4m3_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_f8_e4m3, 2,     dequantize_f8_e4m3, float, float>;
template [[host_name("kernel_mul_mm_tensor_mxfp4_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_mxfp4,   2,     dequantize_mxfp4,   float, float>;
template [[host_name("kernel_mul_mm_tensor_nvfp4_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_nvfp4,   4,     dequantize_nvfp4,   float, float>;
template [[host_name("kernel_mul_mm_tensor_q2_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q2_K,    QK_NL, dequantize_q2_K,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q3_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q3_K,    QK_NL, dequantize_q3_K,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q4_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K_t,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q5_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q6_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K_t,    float, float>;
template [[host_name("kernel_mul_mm_tensor_w2_q8_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q8_0,    2,     dequantize_q8_0,    float, float, 2, 1, true>;
template [[host_name("kernel_mul_mm_tensor_w2_q4_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K_t,    float, float, 2, 1, true>;
template [[host_name("kernel_mul_mm_tensor_w2_q5_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, float, 2, 1, true>;
template [[host_name("kernel_mul_mm_tensor_w2_q6_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K_t,    float, float, 2, 1, true>;
template [[host_name("kernel_mul_mm_tensor_w2k64_q8_0_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q8_0,    2,     dequantize_q8_0,    float, float, 2, 2, true>;
template [[host_name("kernel_mul_mm_tensor_w2k64_q4_K_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K_t,    float, float, 2, 2, true>;
template [[host_name("kernel_mul_mm_tensor_w2k64_q5_K_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, float, 2, 2, true>;
template [[host_name("kernel_mul_mm_tensor_w2k64_q6_K_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K_t,    float, float, 2, 2, true>;
template [[host_name("kernel_mul_mm_tensor_iq2_xxs_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs_t, float, float>;
template [[host_name("kernel_mul_mm_tensor_iq2_xs_f32")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs_t,  float, float>;
template [[host_name("kernel_mul_mm_tensor_iq3_xxs_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs_t, float, float>;
template [[host_name("kernel_mul_mm_tensor_iq3_s_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float>;
template [[host_name("kernel_mul_mm_tensor_iq2_s_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s_t,   float, float>;
template [[host_name("kernel_mul_mm_tensor_iq1_s_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, float>;
template [[host_name("kernel_mul_mm_tensor_iq1_m_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, float>;
template [[host_name("kernel_mul_mm_tensor_iq4_nl_f32")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq4_nl,  2,     dequantize_iq4_nl,  float, float>;
template [[host_name("kernel_mul_mm_tensor_iq4_xs_f32")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, float>;
template [[host_name("kernel_mul_mm_tensor_tq2_0_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, float>;

template [[host_name("kernel_mul_mm_tensor_f32_f16")]]     kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, float4x4,      1,     dequantize_f32,     float, half>;
template [[host_name("kernel_mul_mm_tensor_f16_f16")]]     kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, half4x4,       1,     dequantize_f16,     half,  half>;
template [[host_name("kernel_mul_mm_tensor_q1_0_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q1_0,    8,     dequantize_q1_0,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q2_0_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q2_0,    4,     dequantize_q2_0,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q4_0_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_0,    2,     dequantize_q4_0,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q4_1_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_1,    2,     dequantize_q4_1,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q5_0_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_0,    2,     dequantize_q5_0,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q5_1_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_1,    2,     dequantize_q5_1,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q8_0_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q8_0,    2,     dequantize_q8_0,    float, half>;
template [[host_name("kernel_mul_mm_tensor_f8_e4m3_f16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_f8_e4m3, 2,     dequantize_f8_e4m3, float, half>;
template [[host_name("kernel_mul_mm_tensor_mxfp4_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_mxfp4,   2,     dequantize_mxfp4,   float, half>;
template [[host_name("kernel_mul_mm_tensor_nvfp4_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_nvfp4,   4,     dequantize_nvfp4,   float, half>;
template [[host_name("kernel_mul_mm_tensor_q2_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q2_K,    QK_NL, dequantize_q2_K,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q3_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q3_K,    QK_NL, dequantize_q3_K,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q4_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K_t,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q5_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q6_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K_t,    float, half>;
template [[host_name("kernel_mul_mm_tensor_w2_q8_0_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q8_0,    2,     dequantize_q8_0,    float, half, 2, 1, true>;
template [[host_name("kernel_mul_mm_tensor_w2_q4_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K_t,    float, half, 2, 1, true>;
template [[host_name("kernel_mul_mm_tensor_w2_q5_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, half, 2, 1, true>;
template [[host_name("kernel_mul_mm_tensor_w2_q6_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K_t,    float, half, 2, 1, true>;
template [[host_name("kernel_mul_mm_tensor_w2k64_q8_0_f16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q8_0,    2,     dequantize_q8_0,    float, half, 2, 2, true>;
template [[host_name("kernel_mul_mm_tensor_w2k64_q4_K_f16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K_t,    float, half, 2, 2, true>;
template [[host_name("kernel_mul_mm_tensor_w2k64_q5_K_f16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, half, 2, 2, true>;
template [[host_name("kernel_mul_mm_tensor_w2k64_q6_K_f16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K_t,    float, half, 2, 2, true>;
template [[host_name("kernel_mul_mm_tensor_wn2_q8_0_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q8_0,    2,     dequantize_q8_0,    float, half, 1, 1, true, 2, 2, true>;
template [[host_name("kernel_mul_mm_tensor_wn2_q4_K_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K_t,    float, half, 1, 1, true, 2, 2, true>;
template [[host_name("kernel_mul_mm_tensor_wn2_q5_K_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, half, 1, 1, true, 2, 2, true>;
template [[host_name("kernel_mul_mm_tensor_wn2_q6_K_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K_t,    float, half, 1, 1, true, 2, 2, true>;
template [[host_name("kernel_mul_mm_tensor_wn2s4_q8_0_f16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q8_0,    2,     dequantize_q8_0,    float, half, 1, 1, true, 2, 1, true>;
template [[host_name("kernel_mul_mm_tensor_wn2s4_q4_K_f16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K_t,    float, half, 1, 1, true, 2, 1, true>;
template [[host_name("kernel_mul_mm_tensor_wn2s4_q5_K_f16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, half, 1, 1, true, 2, 1, true>;
template [[host_name("kernel_mul_mm_tensor_wn2s4_q6_K_f16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K_t,    float, half, 1, 1, true, 2, 1, true>;
template [[host_name("kernel_mul_mm_tensor_w2n2_q8_0_f16")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q8_0,    2,     dequantize_q8_0,    float, half, 2, 1, true, 2, 2, true>;
template [[host_name("kernel_mul_mm_tensor_w2n2_q4_K_f16")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K_t,    float, half, 2, 1, true, 2, 2, true>;
template [[host_name("kernel_mul_mm_tensor_w2n2_q5_K_f16")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, half, 2, 1, true, 2, 2, true>;
template [[host_name("kernel_mul_mm_tensor_w2n2_q6_K_f16")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K_t,    float, half, 2, 1, true, 2, 2, true>;
template [[host_name("kernel_mul_mm_tensor_iq2_xxs_f16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs_t, float, half>;
template [[host_name("kernel_mul_mm_tensor_iq2_xs_f16")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs_t,  float, half>;
template [[host_name("kernel_mul_mm_tensor_iq3_xxs_f16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs_t, float, half>;
template [[host_name("kernel_mul_mm_tensor_iq3_s_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, half>;
template [[host_name("kernel_mul_mm_tensor_iq2_s_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s_t,   float, half>;
template [[host_name("kernel_mul_mm_tensor_iq1_s_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, half>;
template [[host_name("kernel_mul_mm_tensor_iq1_m_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, half>;
template [[host_name("kernel_mul_mm_tensor_iq4_nl_f16")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq4_nl,  2,     dequantize_iq4_nl,  float, half>;
template [[host_name("kernel_mul_mm_tensor_iq4_xs_f16")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, half>;
template [[host_name("kernel_mul_mm_tensor_tq2_0_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, half>;

//
// direct matrix-matrix multiplication
//

typedef decltype(kernel_mul_mm_tensor_direct<half,   float>) mul_mm_tensor_direct_f16_f32_t;
typedef decltype(kernel_mul_mm_tensor_direct<half,   half>)  mul_mm_tensor_direct_f16_f16_t;

template [[host_name("kernel_mul_mm_tensor_direct_f16_f32")]] kernel mul_mm_tensor_direct_f16_f32_t kernel_mul_mm_tensor_direct<half,   float>;
template [[host_name("kernel_mul_mm_tensor_direct_f16_f16")]] kernel mul_mm_tensor_direct_f16_f16_t kernel_mul_mm_tensor_direct<half,   half>;

#if defined(GGML_METAL_HAS_BF16)
typedef decltype(kernel_mul_mm_tensor_direct<bfloat, float>)  mul_mm_tensor_direct_bf16_f32_t;
typedef decltype(kernel_mul_mm_tensor_direct<bfloat, bfloat>) mul_mm_tensor_direct_bf16_bf16_t;

template [[host_name("kernel_mul_mm_tensor_direct_bf16_f32")]] kernel mul_mm_tensor_direct_bf16_f32_t kernel_mul_mm_tensor_direct<bfloat, float>;
template [[host_name("kernel_mul_mm_tensor_direct_bf16_bf16")]] kernel mul_mm_tensor_direct_bf16_bf16_t kernel_mul_mm_tensor_direct<bfloat, bfloat>;
#endif

//
// indirect matrix-matrix multiplication
//

typedef decltype(kernel_mul_mm_id_tensor<half, half, float4x4, 1, dequantize_f32, float, float>) mul_mm_id_tensor_t;

template [[host_name("kernel_mul_mm_id_tensor_f32_f32")]]     kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, float4x4, 1, dequantize_f32, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_f16_f32")]]     kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, half4x4,  1, dequantize_f16, half,  float>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_tensor_bf16_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<bfloat, bfloat, bfloat4x4, 1, dequantize_bf16, bfloat, float>;
#endif
template [[host_name("kernel_mul_mm_id_tensor_q1_0_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q1_0, 8, dequantize_q1_0, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q2_0_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q2_0, 4, dequantize_q2_0, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q4_0_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q4_0, 2, dequantize_q4_0, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q4_1_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q4_1, 2, dequantize_q4_1, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q5_0_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q5_0, 2, dequantize_q5_0, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q5_1_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q5_1, 2, dequantize_q5_1, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q8_0_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q8_0, 2, dequantize_q8_0, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_f8_e4m3_f32")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_f8_e4m3, 2, dequantize_f8_e4m3, float, float>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_tensor_mxfp4_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<bfloat, bfloat, block_mxfp4, 2, dequantize_mxfp4, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_nvfp4_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<bfloat, bfloat, block_nvfp4, 4, dequantize_nvfp4, float, float>;
#else
template [[host_name("kernel_mul_mm_id_tensor_mxfp4_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_mxfp4, 2, dequantize_mxfp4, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_nvfp4_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_nvfp4, 4, dequantize_nvfp4, float, float>;
#endif
template [[host_name("kernel_mul_mm_id_tensor_q2_K_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q2_K,    QK_NL, dequantize_q2_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q3_K_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q3_K,    QK_NL, dequantize_q3_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q4_K_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K_t,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q5_K_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q6_K_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K_t,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xxs_f32")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs_t, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xs_f32")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs_t,  float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_xxs_f32")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs_t, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_s_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_s_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s_t,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq1_s_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq1_m_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq4_nl_f32")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq4_nl,  2,     dequantize_iq4_nl,  float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq4_xs_f32")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_tensor_tq2_0_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, float>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_tensor_f32_f32_prec_bf16")]]     kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<bfloat, bfloat, float4x4, 1, dequantize_f32, float, float>;
#endif

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_tensor_f16_f32_prec_bf16")]]     kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, half4x4,       1,     dequantize_f16,     half,  float>;
template [[host_name("kernel_mul_mm_id_tensor_q1_0_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q1_0,    8,     dequantize_q1_0,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q2_0_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q2_0,    4,     dequantize_q2_0,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q4_0_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q4_0,    2,     dequantize_q4_0,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q4_1_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q4_1,    2,     dequantize_q4_1,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q5_0_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q5_0,    2,     dequantize_q5_0,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q5_1_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q5_1,    2,     dequantize_q5_1,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q8_0_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q8_0,    2,     dequantize_q8_0,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q2_K_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q2_K,    QK_NL, dequantize_q2_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q3_K_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q3_K,    QK_NL, dequantize_q3_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q4_K_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q4_K,    QK_NL, dequantize_q4_K_t,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q5_K_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q6_K_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q6_K,    QK_NL, dequantize_q6_K_t,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xxs_f32_prec_bf16")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq2_xxs, QK_NL, dequantize_iq2_xxs_t, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xs_f32_prec_bf16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq2_xs,  QK_NL, dequantize_iq2_xs_t,  float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_xxs_f32_prec_bf16")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq3_xxs, QK_NL, dequantize_iq3_xxs_t, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_s_f32_prec_bf16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_s_f32_prec_bf16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq2_s,   QK_NL, dequantize_iq2_s_t,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq1_s_f32_prec_bf16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq1_m_f32_prec_bf16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq4_nl_f32_prec_bf16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq4_nl,  2,     dequantize_iq4_nl,  float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq4_xs_f32_prec_bf16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_tensor_tq2_0_f32_prec_bf16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, float>;
#endif

template [[host_name("kernel_mul_mm_id_tensor_f32_f16")]]     kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, float4x4,   1, dequantize_f32,  float, half>;
template [[host_name("kernel_mul_mm_id_tensor_f16_f16")]]     kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, half4x4,    1, dequantize_f16,  half,  half>;
template [[host_name("kernel_mul_mm_id_tensor_q1_0_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q1_0, 8, dequantize_q1_0, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q2_0_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q2_0, 4, dequantize_q2_0, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q4_0_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q4_0, 2, dequantize_q4_0, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q4_1_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q4_1, 2, dequantize_q4_1, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q5_0_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q5_0, 2, dequantize_q5_0, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q5_1_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q5_1, 2, dequantize_q5_1, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q8_0_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q8_0, 2, dequantize_q8_0, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_f8_e4m3_f16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_f8_e4m3, 2, dequantize_f8_e4m3, float, half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_tensor_mxfp4_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<bfloat, bfloat, block_mxfp4, 2, dequantize_mxfp4, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_nvfp4_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<bfloat, bfloat, block_nvfp4, 4, dequantize_nvfp4, float, half>;
#else
template [[host_name("kernel_mul_mm_id_tensor_mxfp4_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_mxfp4, 2, dequantize_mxfp4, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_nvfp4_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_nvfp4, 4, dequantize_nvfp4, float, half>;
#endif
template [[host_name("kernel_mul_mm_id_tensor_q2_K_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q2_K,    QK_NL, dequantize_q2_K,    float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q3_K_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q3_K,    QK_NL, dequantize_q3_K,    float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q4_K_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K_t,    float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q5_K_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q6_K_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K_t,    float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xxs_f16")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs_t, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xs_f16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs_t,  float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_xxs_f16")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs_t, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_s_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_s_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s_t,   float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq1_s_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq1_m_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq4_nl_f16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq4_nl,  2,     dequantize_iq4_nl,  float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq4_xs_f16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, half>;
template [[host_name("kernel_mul_mm_id_tensor_tq2_0_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, half>;

typedef decltype(kernel_mul_mm_id_tensor_swiglu<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs_t, float, float>) mul_mm_id_tensor_swiglu_t;
template [[host_name("kernel_mul_mm_id_tensor_swiglu_iq2_xxs_f32")]] kernel mul_mm_id_tensor_swiglu_t kernel_mul_mm_id_tensor_swiglu<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs_t, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_swiglu_iq2_xs_f32")]]  kernel mul_mm_id_tensor_swiglu_t kernel_mul_mm_id_tensor_swiglu<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs_t,  float, float>;
template [[host_name("kernel_mul_mm_id_tensor_swiglu_iq2_s_f32")]]   kernel mul_mm_id_tensor_swiglu_t kernel_mul_mm_id_tensor_swiglu<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s_t,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_swiglu_iq3_xxs_f32")]] kernel mul_mm_id_tensor_swiglu_t kernel_mul_mm_id_tensor_swiglu<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs_t, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_swiglu_q4_K_f32")]]    kernel mul_mm_id_tensor_swiglu_t kernel_mul_mm_id_tensor_swiglu<half, half, block_q4_K,    QK_NL, dequantize_q4_K_t,    float, float>;

typedef decltype(kernel_mul_mm_id_tensor_w2<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs_t, float, float>) mul_mm_id_tensor_w2_t;
template [[host_name("kernel_mul_mm_id_tensor_w2_iq2_xxs_f32")]] kernel mul_mm_id_tensor_w2_t kernel_mul_mm_id_tensor_w2<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs_t, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_w2_iq2_xs_f32")]]  kernel mul_mm_id_tensor_w2_t kernel_mul_mm_id_tensor_w2<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs_t,  float, float>;
template [[host_name("kernel_mul_mm_id_tensor_w2_iq2_s_f32")]]   kernel mul_mm_id_tensor_w2_t kernel_mul_mm_id_tensor_w2<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s_t,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_w2_iq3_xxs_f32")]] kernel mul_mm_id_tensor_w2_t kernel_mul_mm_id_tensor_w2<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs_t, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_w2_q4_K_f32")]]    kernel mul_mm_id_tensor_w2_t kernel_mul_mm_id_tensor_w2<half, half, block_q4_K,    QK_NL, dequantize_q4_K_t,    float, float>;

typedef decltype(kernel_mul_mm_id_tensor_reduce<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs_t, float, float>) mul_mm_id_tensor_reduce_t;
template [[host_name("kernel_mul_mm_id_tensor_reduce_iq2_xxs_f32")]] kernel mul_mm_id_tensor_reduce_t kernel_mul_mm_id_tensor_reduce<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs_t, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_reduce_iq2_xs_f32")]]  kernel mul_mm_id_tensor_reduce_t kernel_mul_mm_id_tensor_reduce<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs_t,  float, float>;
template [[host_name("kernel_mul_mm_id_tensor_reduce_iq2_s_f32")]]   kernel mul_mm_id_tensor_reduce_t kernel_mul_mm_id_tensor_reduce<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s_t,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_reduce_iq3_xxs_f32")]] kernel mul_mm_id_tensor_reduce_t kernel_mul_mm_id_tensor_reduce<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs_t, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_reduce_q4_K_f32")]]    kernel mul_mm_id_tensor_reduce_t kernel_mul_mm_id_tensor_reduce<half, half, block_q4_K,    QK_NL, dequantize_q4_K_t,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_reduce_q8_0_f32")]]    kernel mul_mm_id_tensor_reduce_t kernel_mul_mm_id_tensor_reduce<half, half, block_q8_0,    2,     dequantize_q8_0,    float, float>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_tensor_f8_e4m3_bf16")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<bfloat, bfloat, block_f8_e4m3, 2, dequantize_f8_e4m3, float, bfloat>;
#endif

#endif // GGML_METAL_HAS_TENSOR
