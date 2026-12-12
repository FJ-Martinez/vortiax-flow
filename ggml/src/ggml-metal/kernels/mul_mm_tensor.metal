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

// WR = 2 (GGML_METAL_MM_WIDE, 2026-12-12): tiles of 128 weight rows with 8 simdgroups instead of 64 rows with 4, so each
//   threadgroup reads its 128 tokens of src1 for twice as many rows (half the src1 traffic of long prefill batches)
// NK_MUL = 2 (GGML_METAL_MM_NK64): 64-col K tiles (halves threadgroup barriers)
// STATIC_K = true: static K extent in matmul2d_descriptor when K % NK_TOTAL == 0 (no dynamic_extent or per-element K bounds)
template<
    typename SA, typename SB,
    typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<SA>::type &),
    typename T0, typename T1, short WR = 1, short NK_MUL = 1, bool STATIC_K = false>
kernel void kernel_mul_mm_tensor(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * srcA,
        device const char * srcB,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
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
    constexpr int NRB = SZ_SIMDGROUP * N_MM_BLOCK_X * N_MM_SIMD_GROUP_X;
    constexpr int NRA = SZ_SIMDGROUP * N_MM_BLOCK_Y * N_MM_SIMD_GROUP_Y * WR;
    constexpr int NK_CHUNK = N_MM_NK * NK_MUL;
    constexpr int NK_TOTAL = SZ_SIMDGROUP * NK_CHUNK;

    // Tile offsets in output matrix
    const int ra = tgpig.y * NRA;
    const int rb = tgpig.x * NRB;

    // Threadgroup memory for dequantized A tile only
    threadgroup SA * sa = (threadgroup SA *)(shmem);

    // Work-item count for A loading
    constexpr int A_WORK_ITEMS = NRA * NK_CHUNK;
    constexpr int NUM_THREADS = N_SIMDWIDTH * N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y * WR;

#if defined(GGML_METAL_HAS_BF16)
    constexpr bool use_lut = is_same<block_q, block_f8_e4m3>::value && (is_same<SA, half>::value || is_same<SA, bfloat>::value);
#else
    constexpr bool use_lut = is_same<SA, half>::value && is_same<block_q, block_f8_e4m3>::value;
#endif

    threadgroup SA * lut = (threadgroup SA *)(shmem + NRA*NK_TOTAL*sizeof(SA));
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
        execution_simdgroups<N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y * WR>> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();

    // Accumulate partial results over K dimension
    for (int loop_k = 0; loop_k < K; loop_k += NK_TOTAL) {
        // === PHASE 1: Dequantization of A into threadgroup memory ===
        for (int work = tiitg; work < A_WORK_ITEMS; work += NUM_THREADS) {
            const int row = work / NK_CHUNK;
            const int k_chunk = work % NK_CHUNK;
            const int k_pos = loop_k + k_chunk * 16;
            const short k_base = k_chunk * 16;

            // Bounds check: skip device read if row is out of matrix bounds
            if (ra + row < M) {
                if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
                    // Element-wise reads when K is not aligned (nb01 not aligned for half4x4/float4x4).
                    // MSL spec Table 2.5: half4x4 requires 8-byte alignment. When K is odd,
                    // nb01 = K*2 is not 8-byte aligned, so odd-row pointers are misaligned.
                    // Mirrors the legacy kernel's existing guard.
                    device const T0 * row_ptr = (device const T0 *)(srcA + args.nb01 * (ra + row) + offset0);

                    FOR_UNROLL (short i = 0; i < 16; i++) {
                        sa[row * NK_TOTAL + (k_base + i)] = (k_pos + i < K) ? (SA) row_ptr[k_pos + i] : (SA)0;
                    }
                } else {
                    const int block_idx = k_pos / (16 * nl);
                    const short il = (k_pos / 16) % nl;

                    device const block_q * row_ptr = (device const block_q *)(srcA + args.nb01 * (ra + row) + offset0);

                    SA_4x4 temp_a;
                    mul_mm_tensor_dequant<SA, block_q, nl, dequantize_func, T0, T1>::apply(row_ptr + block_idx, il, temp_a, lut);

                    if (STATIC_K || !FC_mul_mm_bc_inp) {
                        threadgroup vec<SA, 4> * sa4 = (threadgroup vec<SA, 4> *) (sa + row * NK_TOTAL + k_base);
                        sa4[0] = temp_a[0];
                        sa4[1] = temp_a[1];
                        sa4[2] = temp_a[2];
                        sa4[3] = temp_a[3];
                    } else {
                        FOR_UNROLL (short i = 0; i < 16; i++) {
                            // Zero-pad A for K positions beyond valid range (handles partial K iterations)
                            sa[row * NK_TOTAL + (k_base + i)] = (k_pos + i < K) ? temp_a[i/4][i%4] : (SA)0;
                        }
                    }
                }
            } else {
                // Zero-pad rows beyond matrix bounds
                threadgroup vec<SA, 4> * sa4 = (threadgroup vec<SA, 4> *) (sa + row * NK_TOTAL + k_base);
                const vec<SA, 4> z = vec<SA, 4>(0);
                sa4[0] = z; sa4[1] = z; sa4[2] = z; sa4[3] = z;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // === PHASE 2: Tensor matmul ===
        const int kExt = STATIC_K ? NK_TOTAL : min(NK_TOTAL, K - loop_k);

        auto tAv = tensor(sa, dextents<int32_t, 2>(kExt, NRA), array<int, 2>({1, NK_TOTAL}));
        auto tBv = tensor(ptrB + loop_k + rb * strideB, dextents<int32_t, 2>(kExt, N - rb), array<int, 2>({1, strideB}));

        mm.run(tBv, tAv, cT);

        threadgroup_barrier(mem_flags::mem_threadgroup);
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
kernel void kernel_mul_mm_tensor_hc_up_pre_q4_K_f32(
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
            dequantize_q4_K(row_ptr + block_idx, il, temp_a);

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
                const float4 xv = ((device const float4 *) (srcX + (uint64_t)(rb + jj) * args.nb_x2 + (uint64_t) h * args.nb_x1 + (uint64_t) ra * sizeof(float)))[col4];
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

    const int tile = tgpig.x; // entry tile, described by the prepass
    const int r0   = tgpig.y*NR0;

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

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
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
                if (NR1 > 32) {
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
            if (NR1 > 32) {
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

        device float  * D  = (device float  *) dst + r0 + (uint64_t) ide*args.ne0 + (uint64_t) idt*args.ne1*args.ne0;
        device float4 * D4 = (device float4 *) D;

        threadgroup float  * C  = (threadgroup float  *) shmem + j*NR0;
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

// Fused MoE gate_up + SwiGLU tensor kernel (GGML_METAL_FUSION_MMID_SWIGLU):
//   Reads input X (sb) ONCE per K-step, reuses sa (4 KB) for gate (rows r0) and up (rows n_ff + r0),
//   and computes silu(gate) * up in quarters of 16 tokens using only 8 KB threadgroup memory total.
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

    constexpr int NR0 = 64;
    const int NR1 = FC_mul_mm_id_ntile;
    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;
    constexpr short NR1H = 16;

    const int tile = tgpig.x;
    const int n_ff = args.ne0;
    const int r0   = tgpig.y * NR0;

    device const uint32_t * tpe_u32 = (device const uint32_t *) htpe;
    device const int32_t  * ids_i32 = (device const int32_t  *) hids;

    if (tile >= (int) tpe_u32[0]) {
        return;
    }

    const int im  = tpe_u32[1 + 3*tile];
    const int idb = tpe_u32[1 + 3*tile + 1];
    const short nr1 = (short) ((tpe_u32[1 + 3*tile + 2] < NR1) ? tpe_u32[1 + 3*tile + 2] : NR1);
    const short nr0 = (n_ff - r0 < NR0) ? (n_ff - r0) : NR0;

    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1;
    const short il0 = (tiitg % NL0);
    const uint64_t offset0 = (uint64_t) im * args.nb02;
    const short    offset1 = il0 / nl;

    const short iy   = 8 * (tiitg % NL1);
    const short lr1  = ((short)tiitg/NL1)      < nr1 ? ((short)tiitg/NL1)      : nr1 - 1;
    const short lr1b = ((short)tiitg/NL1 + 32) < nr1 ? ((short)tiitg/NL1 + 32) : nr1 - 1;

    const int id   = ids_i32[idb + lr1];
    const int id_b = ids_i32[idb + lr1b];

    device const block_q * x_g = (device const block_q *)(src0 + args.nb01*(r0 + lr0)        + offset0) + offset1;
    device const block_q * x_u = (device const block_q *)(src0 + args.nb01*(n_ff + r0 + lr0) + offset0) + offset1;

    device const T1 * y = (device const T1 *)(src1
        + args.nb12*(id / args.ne20)
        + args.nb11*((id % args.ne20) % args.ne11)
        + args.nb10*iy);
    device const T1 * y_b = (device const T1 *)(src1
        + args.nb12*(id_b / args.ne20)
        + args.nb11*((id_b % args.ne20) % args.ne11)
        + args.nb10*iy);

    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + NR0*NK*sizeof(S0));

    auto tA  = tensor<threadgroup S0, dextents<int32_t, 2>, tensor_inline>(sa,             dextents<int32_t, 2>(NK, NR0));
    auto tB0 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb,             dextents<int32_t, 2>(NK, NR1H));
    auto tB1 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb +   NR1H*NK, dextents<int32_t, 2>(NK, NR1H));
    auto tB2 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb + 2*NR1H*NK, dextents<int32_t, 2>(NK, NR1H));
    auto tB3 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb + 3*NR1H*NK, dextents<int32_t, 2>(NK, NR1H));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NR1H, NR0, NK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    const bool has_hi = nr1 > NR1H;
    const bool has_q2 = NR1 > 32 && nr1 > 2*NR1H;
    const bool has_q3 = NR1 > 32 && nr1 > 3*NR1H;

    auto cTg0 = mm.get_destination_cooperative_tensor<decltype(tB0), decltype(tA), float>();
    auto cTg1 = mm.get_destination_cooperative_tensor<decltype(tB1), decltype(tA), float>();
    auto cTg2 = mm.get_destination_cooperative_tensor<decltype(tB2), decltype(tA), float>();
    auto cTg3 = mm.get_destination_cooperative_tensor<decltype(tB3), decltype(tA), float>();

    auto cTu0 = mm.get_destination_cooperative_tensor<decltype(tB0), decltype(tA), float>();
    auto cTu1 = mm.get_destination_cooperative_tensor<decltype(tB1), decltype(tA), float>();
    auto cTu2 = mm.get_destination_cooperative_tensor<decltype(tB2), decltype(tA), float>();
    auto cTu3 = mm.get_destination_cooperative_tensor<decltype(tB3), decltype(tA), float>();

    short il = il0;
    const short sb_row = tiitg / NL1;
    const short sb_col = 8 * (tiitg % NL1);
    threadgroup vec<S0, 4> * sa4 = (threadgroup vec<S0, 4> *) (sa + (tiitg / NL0) * NK + 16 * il0);

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        S0_4x4 temp_g, temp_u;
        dequantize_func(x_g, il, temp_g);
        dequantize_func(x_u, il, temp_u);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load X (sb) ONCE and gate weights (sa)
        *(threadgroup S1_2x4 *)(sb + NK * sb_row + sb_col) = (S1_2x4)(*((device T1_2x4 *) y));
        if (NR1 > 32) {
            *(threadgroup S1_2x4 *)(sb + NK * (32 + sb_row) + sb_col) = (S1_2x4)(*((device T1_2x4 *) y_b));
        }
        sa4[0] = temp_g[0]; sa4[1] = temp_g[1]; sa4[2] = temp_g[2]; sa4[3] = temp_g[3];

        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA  = tA.slice(0, 0);
        auto sB0 = tB0.slice(0, 0);
        auto sB1 = tB1.slice(0, 0);
        auto sB2 = tB2.slice(0, 0);
        auto sB3 = tB3.slice(0, 0);
        mm.run(sB0, sA, cTg0);
        if (has_hi) { mm.run(sB1, sA, cTg1); }
        if (has_q2) { mm.run(sB2, sA, cTg2); }
        if (has_q3) { mm.run(sB3, sA, cTg3); }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Reuse sa for up weights against the SAME sb!
        sa4[0] = temp_u[0]; sa4[1] = temp_u[1]; sa4[2] = temp_u[2]; sa4[3] = temp_u[3];

        threadgroup_barrier(mem_flags::mem_threadgroup);

        mm.run(sB0, sA, cTu0);
        if (has_hi) { mm.run(sB1, sA, cTu1); }
        if (has_q2) { mm.run(sB2, sA, cTu2); }
        if (has_q3) { mm.run(sB3, sA, cTu3); }

        il  = (il + 2 < nl) ? il + 2 : il % 2;
        if (il < 2) {
            const short step = (2 + nl - 1) / nl;
            x_g += step;
            x_u += step;
        }
        y   += NK;
        y_b += NK;
    }

    // Epilogue: 16 tokens at a time -> 8 KB shmem total (sc_g = 4 KB, sc_u = 4 KB)
    threadgroup float * sc_g = (threadgroup float *) shmem;
    threadgroup float * sc_u = (threadgroup float *) (shmem + NR1H * NR0 * sizeof(float));
    auto tCg = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_g, dextents<int32_t, 2>(NR0, NR1H));
    auto tCu = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc_u, dextents<int32_t, 2>(NR0, NR1H));

    auto flush_quarter = [&](short j0, short q_len) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short jj = sgitg; jj < q_len; jj += 4) {
            const int id_out = ids_i32[idb + j0 + jj];
            const short ide = id_out % args.ne20;
            const int   idt = id_out / args.ne20;
            device float4 * D4 = (device float4 *) ((device float *) dst + r0 + (uint64_t) ide * n_ff + (uint64_t) idt * args.ne1 * n_ff);
            threadgroup float4 * G4 = (threadgroup float4 *) (sc_g + jj * NR0);
            threadgroup float4 * U4 = (threadgroup float4 *) (sc_u + jj * NR0);
            for (int i = tiisg; i < nr0 / 4; i += 32) {
                const float4 g = G4[i];
                const float4 u = U4[i];
                D4[i] = (g / (1.0f + exp(-g))) * u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    };

    threadgroup_barrier(mem_flags::mem_threadgroup);
    cTg0.store(tCg); cTu0.store(tCu);
    flush_quarter(0, min(NR1H, nr1));

    if (has_hi) {
        cTg1.store(tCg); cTu1.store(tCu);
        flush_quarter(NR1H, min(NR1H, (short)(nr1 - NR1H)));
    }
    if (has_q2) {
        cTg2.store(tCg); cTu2.store(tCu);
        flush_quarter(2*NR1H, min(NR1H, (short)(nr1 - 2*NR1H)));
    }
    if (has_q3) {
        cTg3.store(tCg); cTu3.store(tCu);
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
template [[host_name("kernel_mul_mm_tensor_q4_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q5_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q6_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K,    float, float>;
template [[host_name("kernel_mul_mm_tensor_w2_q8_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q8_0,    2,     dequantize_q8_0,    float, float, 2, 1, true>;
template [[host_name("kernel_mul_mm_tensor_w2_q4_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, float, 2, 1, true>;
template [[host_name("kernel_mul_mm_tensor_w2_q5_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, float, 2, 1, true>;
template [[host_name("kernel_mul_mm_tensor_w2_q6_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K,    float, float, 2, 1, true>;
template [[host_name("kernel_mul_mm_tensor_w2k64_q8_0_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q8_0,    2,     dequantize_q8_0,    float, float, 2, 2, true>;
template [[host_name("kernel_mul_mm_tensor_w2k64_q4_K_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, float, 2, 2, true>;
template [[host_name("kernel_mul_mm_tensor_w2k64_q5_K_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, float, 2, 2, true>;
template [[host_name("kernel_mul_mm_tensor_w2k64_q6_K_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K,    float, float, 2, 2, true>;
template [[host_name("kernel_mul_mm_tensor_iq2_xxs_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, float>;
template [[host_name("kernel_mul_mm_tensor_iq2_xs_f32")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, float>;
template [[host_name("kernel_mul_mm_tensor_iq3_xxs_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, float>;
template [[host_name("kernel_mul_mm_tensor_iq3_s_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float>;
template [[host_name("kernel_mul_mm_tensor_iq2_s_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, float>;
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
template [[host_name("kernel_mul_mm_tensor_q4_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q5_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q6_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K,    float, half>;
template [[host_name("kernel_mul_mm_tensor_iq2_xxs_f16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, half>;
template [[host_name("kernel_mul_mm_tensor_iq2_xs_f16")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, half>;
template [[host_name("kernel_mul_mm_tensor_iq3_xxs_f16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, half>;
template [[host_name("kernel_mul_mm_tensor_iq3_s_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, half>;
template [[host_name("kernel_mul_mm_tensor_iq2_s_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, half>;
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
template [[host_name("kernel_mul_mm_id_tensor_q4_K_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q5_K_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q6_K_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xxs_f32")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xs_f32")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_xxs_f32")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_s_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_s_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, float>;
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
template [[host_name("kernel_mul_mm_id_tensor_q4_K_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q4_K,    QK_NL, dequantize_q4_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q5_K_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q6_K_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q6_K,    QK_NL, dequantize_q6_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xxs_f32_prec_bf16")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xs_f32_prec_bf16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_xxs_f32_prec_bf16")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_s_f32_prec_bf16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_s_f32_prec_bf16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, float>;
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
template [[host_name("kernel_mul_mm_id_tensor_q4_K_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q5_K_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q6_K_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K,    float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xxs_f16")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xs_f16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_xxs_f16")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_s_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_s_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq1_s_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq1_m_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq4_nl_f16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq4_nl,  2,     dequantize_iq4_nl,  float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq4_xs_f16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, half>;
template [[host_name("kernel_mul_mm_id_tensor_tq2_0_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, half>;

typedef decltype(kernel_mul_mm_id_tensor_swiglu<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, float>) mul_mm_id_tensor_swiglu_t;
template [[host_name("kernel_mul_mm_id_tensor_swiglu_iq2_xxs_f32")]] kernel mul_mm_id_tensor_swiglu_t kernel_mul_mm_id_tensor_swiglu<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_swiglu_iq2_xs_f32")]]  kernel mul_mm_id_tensor_swiglu_t kernel_mul_mm_id_tensor_swiglu<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_tensor_swiglu_iq2_s_f32")]]   kernel mul_mm_id_tensor_swiglu_t kernel_mul_mm_id_tensor_swiglu<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_swiglu_iq3_xxs_f32")]] kernel mul_mm_id_tensor_swiglu_t kernel_mul_mm_id_tensor_swiglu<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_swiglu_q4_K_f32")]]    kernel mul_mm_id_tensor_swiglu_t kernel_mul_mm_id_tensor_swiglu<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, float>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_tensor_f8_e4m3_bf16")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<bfloat, bfloat, block_f8_e4m3, 2, dequantize_f8_e4m3, float, bfloat>;
#endif

#endif // GGML_METAL_HAS_TENSOR
