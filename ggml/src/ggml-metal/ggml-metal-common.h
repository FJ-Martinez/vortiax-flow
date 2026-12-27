// helper functions for ggml-metal that are too difficult to implement in Objective-C

#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_tensor;
struct ggml_cgraph;

enum ggml_mem_range_type {
    MEM_RANGE_TYPE_SRC = 0,
    MEM_RANGE_TYPE_DST = 1,
};

// a helper object that can be used for reordering operations to improve concurrency
//
// the fundamental idea is that a set of tasks (either ggml ops, or something else) can run concurrently if they
//   don't write to a memory that is being read by another task or written to by another task in the set
//
// with this structure, we can add tasks to the set, setting memory constraints. we can also check if a new task
//   can be added to the set without violating the constraints (i.e. if it can be executed concurrently with the
//   tasks already in the set)
//
typedef struct ggml_mem_ranges * ggml_mem_ranges_t;

ggml_mem_ranges_t ggml_mem_ranges_init(int debug);
void ggml_mem_ranges_set_align(ggml_mem_ranges_t mrs, uint64_t align);
void ggml_mem_ranges_free(ggml_mem_ranges_t mrs);

// remove all ranges from the set
void ggml_mem_ranges_reset(ggml_mem_ranges_t mrs);

// add src or dst ranges to track
bool ggml_mem_ranges_add(ggml_mem_ranges_t mrs, const struct ggml_tensor * tensor);

// return false if:
// - new src range overlaps with any existing dst range
// - new dst range overlaps with any existing range (src or dst)
bool ggml_mem_ranges_check(ggml_mem_ranges_t mrs, const struct ggml_tensor * tensor);

// reorder the nodes in the graph to improve concurrency, while respecting the fusions of a device with props
//
// note: this implementation is generic and not specific to metal
//       if it proves to work well, we can start using it for other backends in the future
void ggml_graph_optimize(struct ggml_cgraph * gf);

// mat-mat vs mat-vec dispatch; used by both supports_op and ggml_metal_op_mul_mat*
bool ggml_metal_op_mul_mat_use_fwht (const struct ggml_tensor * op, size_t max_tg_mem);
bool ggml_metal_op_mul_mat_use_mm   (const struct ggml_tensor * op, bool has_simdgroup_mm);
bool ggml_metal_op_mul_mat_id_use_mm(const struct ggml_tensor * op, bool has_simdgroup_mm);

bool ggml_metal_op_mul_mat_use_mma    (const struct ggml_tensor * op);
bool ggml_metal_op_mul_mat_may_use_mma(const struct ggml_tensor * op); // graph structure only

// kernel choice for small batches of quantized rows (GGML_METAL_MMA_MIN, GGML_METAL_MV_EXT_KQ_MIN), read again by every new context
void    ggml_metal_kernel_choice_refresh(void);
int64_t ggml_metal_mv_ext_kq_min(void);
// 8 threads along the row (4 rows per simdgroup) for a batch of 2 in the few-column mat-vec kernels, instead of 16
bool ggml_metal_mv_ext_nx8(enum ggml_type type);
// expert-grouped multi-column MUL_MAT_ID for small speculative verification batches (=1: split8; =2: +iq1_s/iq2_s; =3: all)
int ggml_metal_mmid_group(void);
// vectorized IQ2/IQ1 MUL_MAT_ID (GGML_METAL_IQ2_FAST=1: split8 + iq1_s/iq2_s; =2: all)
int ggml_metal_iq2_fast(void);
// FP16 activations (half4 sh_y + half4 weight unpack) in vectorized IQ2/IQ1 MUL_MAT_ID (GGML_METAL_MMID_F16Y=1)
bool ggml_metal_mmid_f16y(void);
// superblock-fused nxpsg=8 multi-column K-quant mat-vec (=1: q4_K/q5_K k=2..3; =2: k=2..4; =3: +q6_K k=2..4)
int ggml_metal_kq_r1(void);
// 4-bit LUT Stage-1 Q1_0 shortlist kernel for T=1..4 (GGML_METAL_SHORTLIST_LUT=1)
bool ggml_metal_shortlist_lut(void);
// FP16 B-operand (half x half -> float) in few-row MMA kernels (GGML_METAL_MMA_F16B=1)
bool ggml_metal_mma_f16b(void);
// optional NT cap for few-row MMA kernels (GGML_METAL_MMA_NT_MAX=1|2|4, 0 = default)
int  ggml_metal_mma_nt_max(void);
// use generic x16 MMA kernel for q5_K (GGML_METAL_MMA_Q5K_GEN=1)
bool ggml_metal_mma_q5k_gen(void);

// the few-row MMA kernel for a src0 type and rt src1 tiles: per 32-weight block (q4_0, q8_0 with one tile), q5_K, or the generic 64-weight chunk kernel
enum ggml_metal_mma_kind { GGML_METAL_MMA_KIND_BLK, GGML_METAL_MMA_KIND_Q5_K, GGML_METAL_MMA_KIND_GEN };
enum ggml_metal_mma_kind ggml_metal_mul_mv_mma_kind(enum ggml_type type, int rt);

// the src1 tiles of the few-row MMA kernels for mat-mul op: one 8-row tile, or two above 8 rows
int ggml_metal_mul_mv_mma_rt(const struct ggml_tensor * op);

// the weights of K per simdgroup step of the few-row MMA kernel for a src0 type and rt src1 tiles, 0 if none takes the type
int64_t ggml_metal_mul_mv_mma_k_step(enum ggml_type type, int rt);

#ifdef __cplusplus
}
#endif
