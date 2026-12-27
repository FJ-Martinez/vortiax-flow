#include "common.h"

// Fast coalesced float4 zeroing for fused MMID reduce (zeroes [ne0, ne1] moe_out before atomic adds)
kernel void kernel_zero_f32_4(
        constant uint64_t & n4,
        device float4 * dst,
        uint tid [[thread_position_in_grid]]) {
    if ((uint64_t) tid < n4) {
        dst[tid] = float4(0.0f);
    }
}

kernel void kernel_argmax_f32(
        constant ggml_metal_kargs_argmax & args,
        device   const char * src0,
        device         char * dst,
        threadgroup    char * shmem [[threadgroup(0)]],
        uint  tgpig[[threadgroup_position_in_grid]],
        uint  tpitg[[thread_position_in_threadgroup]],
        uint  sgitg[[simdgroup_index_in_threadgroup]],
        uint  tiisg[[thread_index_in_simdgroup]],
        uint    ntg[[threads_per_threadgroup]]) {
    device const float * x_row = (device const float *) ((device const char *) src0 + tgpig * args.nb01);

    float   lmax = -INFINITY;
    int32_t larg = -1;

    for (int i00 = tpitg; i00 < args.ne00; i00 += ntg) {
        if (x_row[i00] > lmax || (larg < 0 && x_row[i00] == lmax)) {
            lmax = x_row[i00];
            larg = i00;
        }
    }

    // find the argmax value in the block
    float max_val = simd_max(lmax);
    int32_t arg_val = simd_max(select(-1, larg, lmax == max_val));

    device int32_t * dst_i32 = (device int32_t *) dst;

    threadgroup   float * shared_maxval = (threadgroup   float *) shmem;
    threadgroup int32_t * shared_argmax = (threadgroup int32_t *) shmem + N_SIMDWIDTH;

    if (ntg > N_SIMDWIDTH) {
        if (sgitg == 0) {
            shared_maxval[tiisg] = -INFINITY;
            shared_argmax[tiisg] = -1;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            shared_maxval[sgitg] = max_val;
            shared_argmax[sgitg] = arg_val;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        max_val = shared_maxval[tiisg];
        arg_val = shared_argmax[tiisg];

        float max_val_reduced   = simd_max(max_val);
        int32_t arg_val_reduced = simd_max(select(-1, arg_val, max_val == max_val_reduced));

        dst_i32[tgpig] = arg_val_reduced;

        return;
    }

    dst_i32[tgpig] = arg_val;
}

kernel void kernel_argmax_part_f32(
        constant ggml_metal_kargs_argmax & args,
        device   const char * src0,
        device         char * tmp,
        threadgroup    char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint  sgitg[[simdgroup_index_in_threadgroup]],
        uint  tiisg[[thread_index_in_simdgroup]],
        uint3  ntg[[threads_per_threadgroup]]) {
    const int row  = tgpig.y;
    const int part = tgpig.x;
    const int ne00 = (int) args.ne00;
    const int npart = (int) args.npart;
    const int chunk = (ne00 + npart - 1) / npart;
    const int start = part * chunk;
    const int end   = min(start + chunk, ne00);

    device const float * x_row = (device const float *) ((device const char *) src0 + row * args.nb01);

    float   lmax = -INFINITY;
    int32_t larg = -1;

    for (int i00 = start + tpitg.x; i00 < end; i00 += ntg.x) {
        if (x_row[i00] > lmax || (larg < 0 && x_row[i00] == lmax)) {
            lmax = x_row[i00];
            larg = i00;
        }
    }

    // find the argmax value in the block
    float max_val = simd_max(lmax);
    int32_t arg_val = simd_max(select(-1, larg, lmax == max_val));

    threadgroup   float * shared_maxval = (threadgroup   float *) shmem;
    threadgroup int32_t * shared_argmax = (threadgroup int32_t *) shmem + N_SIMDWIDTH;

    if (ntg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            shared_maxval[tiisg] = -INFINITY;
            shared_argmax[tiisg] = -1;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            shared_maxval[sgitg] = max_val;
            shared_argmax[sgitg] = arg_val;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        max_val = shared_maxval[tiisg];
        arg_val = shared_argmax[tiisg];

        float max_val_reduced   = simd_max(max_val);
        int32_t arg_val_reduced = simd_max(select(-1, arg_val, max_val == max_val_reduced));

        max_val = max_val_reduced;
        arg_val = arg_val_reduced;
    }

    if (tpitg.x == 0) {
        device float * tmp_max = (device float *) tmp;
        device int32_t * tmp_arg = (device int32_t *) tmp + npart * (int) args.ne01;

        tmp_max[row*npart + part] = max_val;
        tmp_arg[row*npart + part] = arg_val;
    }
}

kernel void kernel_argmax_final_f32(
        constant ggml_metal_kargs_argmax & args,
        device   const char * tmp,
        device         char * dst,
        threadgroup    char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint  sgitg[[simdgroup_index_in_threadgroup]],
        uint  tiisg[[thread_index_in_simdgroup]],
        uint3  ntg[[threads_per_threadgroup]]) {
    const int row = tgpig.x;
    const int npart = (int) args.npart;

    device const float * tmp_max = (device const float *) tmp;
    device const int32_t * tmp_arg = (device const int32_t *) tmp + npart * (int) args.ne01;

    float   lmax = -INFINITY;
    int32_t larg = -1;

    for (int i = tpitg.x; i < npart; i += ntg.x) {
        if (tmp_arg[row*npart + i] >= 0 && (tmp_max[row*npart + i] > lmax || (larg < 0 && tmp_max[row*npart + i] == lmax))) {
            lmax = tmp_max[row*npart + i];
            larg = tmp_arg[row*npart + i];
        }
    }

    // find the argmax value in the block
    float max_val = simd_max(lmax);
    int32_t arg_val = simd_max(select(-1, larg, lmax == max_val));

    threadgroup   float * shared_maxval = (threadgroup   float *) shmem;
    threadgroup int32_t * shared_argmax = (threadgroup int32_t *) shmem + N_SIMDWIDTH;

    if (ntg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            shared_maxval[tiisg] = -INFINITY;
            shared_argmax[tiisg] = -1;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            shared_maxval[sgitg] = max_val;
            shared_argmax[sgitg] = arg_val;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        max_val = shared_maxval[tiisg];
        arg_val = shared_argmax[tiisg];

        float max_val_reduced   = simd_max(max_val);
        int32_t arg_val_reduced = simd_max(select(-1, arg_val, max_val == max_val_reduced));

        max_val = max_val_reduced;
        arg_val = arg_val_reduced;
    }

    if (tpitg.x == 0) {
        ((device int32_t *) dst)[row] = arg_val;
    }
}

kernel void kernel_diag_f32(
        constant ggml_metal_kargs_diag & args,
        device   const char * src0,
        device         char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;

    const int32_t i3 = tgpig.z;
    const int32_t i2 = tgpig.y;
    const int32_t i1 = tgpig.x;

    device const float * src0_ptr = (device const float *)(src0 +                i2*args.nb02 + i3*args.nb03);
    device       float * dst_ptr  = (device       float *)(dst  + i1*args.nb01 + i2*args.nb2  + i3*args.nb3);

    for (int i0 = tiitg; i0 < args.ne0; i0 += NW) {
        dst_ptr[i0] = i0 == i1 ? src0_ptr[i0] : 0.0f;
    }
}

kernel void kernel_roll_f32(
    constant ggml_metal_kargs_roll & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    const int64_t i3 = tgpig.z;
    const int64_t i2 = tgpig.y;
    const int64_t i1 = tgpig.x;

    device const float * src0_ptr = (device const float *) src0;
    device       float * dst_ptr  = (device       float *) dst;

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        // apply shifts and wrap around
        int64_t i00 = i0 - args.s0;
        int64_t i01 = i1 - args.s1;
        int64_t i02 = i2 - args.s2;
        int64_t i03 = i3 - args.s3;

        if (i00 < 0) { i00 += args.ne00; } else if (i00 >= args.ne00) { i00 -= args.ne00; }
        if (i01 < 0) { i01 += args.ne01; } else if (i01 >= args.ne01) { i01 -= args.ne01; }
        if (i02 < 0) { i02 += args.ne02; } else if (i02 >= args.ne02) { i02 -= args.ne02; }
        if (i03 < 0) { i03 += args.ne03; } else if (i03 >= args.ne03) { i03 -= args.ne03; }

        int64_t src_idx = i03*args.ne02*args.ne01*args.ne00 + i02*args.ne01*args.ne00 + i01*args.ne00 + i00;
        int64_t dst_idx = i3 *args.ne2 *args.ne1 *args.ne0  + i2 *args.ne1 *args.ne0  + i1 *args.ne0  + i0;

        dst_ptr[dst_idx] = src0_ptr[src_idx];
    }
}

constant bool FC_pad_circular [[function_constant(FC_PAD + 0)]];

// circular means on a torus, so the coordinates wrap around
static inline int32_t wrap_around(int32_t coord, int32_t size) {
    return ((coord % size) + size) % size;
}

kernel void kernel_pad_f32(
    constant ggml_metal_kargs_pad & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {
    const int32_t i3 = tgpig.z;
    const int32_t i2 = tgpig.y;
    const int32_t k0 = tgpig.x/args.ne1;
    const int32_t i1 = tgpig.x - k0*args.ne1;

    const int32_t ne00 = args.ne00;
    const int32_t ne01 = args.ne01;
    const int32_t ne02 = args.ne02;
    const int32_t ne03 = args.ne03;

    int32_t i01 = i1 - args.lp1;
    int32_t i02 = i2 - args.lp2;
    int32_t i03 = i3 - args.lp3;

    if (FC_pad_circular) {
        i01 = wrap_around(i01, ne01);
        i02 = wrap_around(i02, ne02);
        i03 = wrap_around(i03, ne03);
    }

    device float * dst_ptr = (device float *) (dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1);

    // the row lies in the padded region, so no source row backs it
    if (i01 < 0 || i01 >= ne01 ||
        i02 < 0 || i02 >= ne02 ||
        i03 < 0 || i03 >= ne03) {
        for (int32_t l0 = 0; l0 < 1024; l0 += ntg.x) {
            const int32_t i0 = k0*1024 + tpitg.x + l0;
            if (i0 >= args.ne0) {
                break;
            }

            dst_ptr[i0] = 0.0f;
        }

        return;
    }

    device const char * src0_row = src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01;

    for (int32_t l0 = 0; l0 < 1024; l0 += ntg.x) {
        const int32_t i0 = k0*1024 + tpitg.x + l0;
        if (i0 >= args.ne0) {
            break;
        }

        int32_t i00 = i0 - args.lp0;

        if (FC_pad_circular) {
            i00 = wrap_around(i00, ne00);
        }

        dst_ptr[i0] = i00 >= 0 && i00 < ne00 ? *((device const float *) (src0_row + i00*args.nb00)) : 0.0f;
    }
}

// TODO: this is slow - optimize
kernel void kernel_pad_reflect_1d_f32(
    constant   ggml_metal_kargs_pad_reflect_1d & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3  tgpg[[threadgroups_per_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    const int64_t i3 = tgpig.z;
    const int64_t i2 = tgpig.y;
    const int64_t i1 = tgpig.x;

    const int64_t i03 = i3;
    const int64_t i02 = i2;
    const int64_t i01 = i1;

    device const float * src0_ptr = (device const float *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device       float * dst_ptr  = (device       float *) (dst  +  i3*args.nb3  +  i2*args.nb2  +  i1*args.nb1);

    if (i1 < args.ne01 && i2 < args.ne02 && i3 < args.ne03) {
        for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
            if (i0 < args.p0) {
                dst_ptr[i0] = src0_ptr[args.p0 - i0];
            } else if (i0 < args.ne0 - args.p1) {
                dst_ptr[i0] = src0_ptr[i0 - args.p0];
            } else {
                dst_ptr[i0] = src0_ptr[(args.ne0 - args.p1 - args.p0) - (args.p1 + 1 - (args.ne0 - i0)) - 1];
            }
        }
    }
}

kernel void kernel_arange_f32(
    constant   ggml_metal_kargs_arange & args,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    device float * dst_ptr = (device float *) dst;

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        dst_ptr[i0] = args.start + args.step * i0;
    }
}

// per-head mask with the bias gathered by distance: dst[kv, i, h, s] = mask[kv, i, 0, s] + table[rel[kv, t], h, t]
template <typename TM, typename TD>
kernel void kernel_rel_bias_mask(
    constant ggml_metal_kargs_rel_bias_mask & args,
    device const char * table,
    device const char * rel,
    device const char * mask,
    device       char * dst,
    device const char * sinks,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {
    const int i = tgpig.x;
    const int h = tgpig.y;
    const int s = tgpig.z;
    const int t = s*args.n_i + i;

    device const int32_t * rp = (device const int32_t *) (rel + t*args.nb_r1);
    device const float   * tp = (device const float *) (table + h*args.nb_t1 + t*args.nb_t2);
    device const TM      * mp = (device const TM *) (mask + i*args.nb_m1 + s*args.nb_m3);
    device       TD      * dp = (device TD *) (dst + i*args.nb1 + h*args.nb2 + s*args.nb3);

    // with sinks: t - s as the separate SUB, through an integer XOR with a runtime zero so fast math cannot fold it into the
    //   sum with the mask
    const float sk = args.has_sink ? *((device const float *) (sinks + h*args.nb_s1 + t*args.nb_s2)) : 0.0f;

    for (int kv = tpitg.x; kv < args.n_kv; kv += ntg.x) {
        const int32_t r = rp[kv];
        float tv = r < args.n_rows ? tp[r] : 0.0f;
        if (args.has_sink) {
            tv = as_type<float>(as_type<uint>(tv - sk) ^ args.zero);
        }
        dp[kv] = (TD) ((float) mp[kv] + tv);
    }
}

typedef decltype(kernel_rel_bias_mask<half, half>) kernel_rel_bias_mask_t;

template [[host_name("kernel_rel_bias_mask_f16_f16")]] kernel kernel_rel_bias_mask_t kernel_rel_bias_mask<half,  half>;
template [[host_name("kernel_rel_bias_mask_f16_f32")]] kernel kernel_rel_bias_mask_t kernel_rel_bias_mask<half,  float>;
template [[host_name("kernel_rel_bias_mask_f32_f16")]] kernel kernel_rel_bias_mask_t kernel_rel_bias_mask<float, half>;
template [[host_name("kernel_rel_bias_mask_f32_f32")]] kernel kernel_rel_bias_mask_t kernel_rel_bias_mask<float, float>;

// Inkling clip, one row per threadgroup: the separate kernels' operations (mul, sqr, sum_rows, sqrt, scale with
//   bias, div, clamp, mul) in the same order, with the sum of squares reduced as kernel_sum_rows does it (same threads,
//   simd_sum, threadgroup step, then sum() of the float4)
template <typename T>
kernel void kernel_clip_rows(
        constant ggml_metal_kargs_clip_rows & args,
        device const char * src0,
        device const char * scale,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int row = tgpig.x;

    threadgroup T * shmem_t = (threadgroup T *) shmem;

    if (sgitg == 0) {
        shmem_t[tiisg] = 0.0f;
    }

    device const T * x = (device const T *) src0 + (int64_t) row*args.ne00;
    device const T * s = (device const T *) scale + (int64_t) (row % args.ne01)*args.ne00;
    device       T * y = (device       T *) dst  + (int64_t) row*args.ne00;

    T sumf = T(0.0f);

    for (int i0 = tpitg.x; i0 < args.ne00; i0 += ntg.x) {
        const T v = args.has_scale ? x[i0]*s[i0] : x[i0];
        sumf += v*v;
    }

    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_t[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_t[tiisg];
    sumf = simd_sum(sumf);

    const float norm   = args.one * sqrt(sum(sumf)) + args.eps;
    const float factor = clamp(args.threshold / norm, 0.0f, 1.0f);

    for (int i0 = tpitg.x; i0 < args.ne00; i0 += ntg.x) {
        const T v = args.has_scale ? x[i0]*s[i0] : x[i0];
        y[i0] = v*factor;
    }
}

// concat(rms_norm(a), rms_norm(b)): each half with the loops and reductions of kernel_rms_norm_fuse_impl<float4, 1> (the caller
//   dispatches the same thread count as ggml_metal_op_norm), so both halves are bit for bit those of the RMS_NORM kernel
kernel void kernel_rms_norm_cat_f32_4(
        constant ggml_metal_kargs_rms_norm_cat & args,
        device const char * srca,
        device const char * srcb,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const uint64_t i1 = tgpig.x, i2 = tgpig.y, i3 = tgpig.z;
    device float4 * y = (device float4 *) (dst + i1*args.nb1[2] + i2*args.nb2[2] + i3*args.nb3[2]);

    for (short h = 0; h < 2; h++) {
        if (h == 1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);   // every thread has read shmem_f32 for the first half
        }
        if (sgitg == 0) {
            shmem_f32[tiisg] = 0.0f;
        }

        device const float4 * x = (device const float4 *) ((h ? srcb : srca) + i1*args.nb1[h] + i2*args.nb2[h] + i3*args.nb3[h]);

        float sumf = 0.0f;

        // parallel sum
        for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
            sumf += dot(x[i00], x[i00]);
        }
        sumf = simd_sum(sumf);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            shmem_f32[sgitg] = sumf;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        sumf = shmem_f32[tiisg];
        sumf = simd_sum(sumf);

        const float mean  = sumf/args.ne00;
        const float scale = 1.0f/sqrt(mean + args.eps);

        for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
            y[h*args.ne00_t + i00] = (x[i00]*scale);
        }
    }
}

// ggml_delta_conv_step: the short convolution of a DeltaProduct layer for 1-4 tokens, reading q, k and v and the history where
//   they are, with the expressions of kernel_ssm_conv_f32_f32_strided_4 (sum = 0 + dot(x, w), silu), the zeros that the
//   delta net kernel needs (see ggml.h) and the new history. One thread per channel; hist and state may be the same memory:
//   a thread reads all of its columns before writing them
kernel void kernel_delta_conv_step_f32(
        constant ggml_metal_kargs_delta_conv_step & args,
        device const float  * q,
        device const float  * k,
        device const float  * v,
        device const float  * hist,
        device const float4 * w,
        device       float  * state,
        device const int    * cols,
        device       float  * dst,
        uint tgpig [[threadgroup_position_in_grid]],
        uint tpitg [[thread_position_in_threadgroup]],
        uint ntg   [[threads_per_threadgroup]]) {
    const int c = tgpig*ntg + tpitg;
    if (c >= args.nq + args.nk + args.nv) {
        return;
    }
    const int  part = c < args.nq ? 0 : (c < args.nq + args.nk ? 1 : 2);
    const int  cc   = part == 0 ? c : (part == 1 ? c - args.nq : c - args.nq - args.nk);
    const int  n    = part == 0 ? args.nq : (part == 1 ? args.nk : args.nv);
    const int  wd   = part == 2 ? args.dv : args.d;
    const int  i    = cc % wd;
    const int  j    = (cc / wd) % args.h;
    const int  step = args.h*args.d;
    const int  s    = part == 0 ? args.r - 1 : cc / (wd*args.h);
    device const float * src = part == 0 ? q : (part == 1 ? k : v);

    float x[7];
    for (int m = 0; m < 3; ++m) {
        x[m] = hist[c*args.cs_h + (args.has_cols ? cols[m] : m)*args.js_h];
    }
    for (int t = 0; t < args.T; ++t) {
        x[3 + t] = src[t*n + cc];
    }
    const float4 wr = w[c];
    for (int t = 0; t < args.T; ++t) {
        float sumf = 0.0f;
        sumf += dot(float4(x[t], x[t + 1], x[t + 2], x[t + 3]), wr);
        device float * o = dst + (part*args.T + t)*args.r*step + j*args.d + i;
        o[s*step] = sumf/(1.0f + exp(-sumf));
        if (part == 0) {
            for (int z = 0; z < args.r - 1; ++z) {
                o[z*step] = 0.0f;
            }
        }
        if (part == 2) {
            for (int z = args.dv; i + z < args.d; z += args.dv) {
                o[s*step + z] = 0.0f;
            }
        }
    }
    for (int m = 0; m < args.n_dst; ++m) {
        state[c*args.cs_s + m*args.js_s] = x[3 + args.T - args.n_dst + m];
    }
}

// ggml_delta_conv_step_mixed: as above for 1-5 tokens with q, k and v in one row per token, without padding
kernel void kernel_delta_conv_step_mixed_f32(
        constant ggml_metal_kargs_delta_conv_step_mixed & args,
        device const float  * src,
        device const float  * hist,
        device const float4 * w,
        device       float  * state,
        device const int    * cols,
        device       float  * dst,
        uint tgpig [[threadgroup_position_in_grid]],
        uint tpitg [[thread_position_in_threadgroup]],
        uint ntg   [[threads_per_threadgroup]]) {
    const int c = tgpig*ntg + tpitg;
    if (c >= args.C) {
        return;
    }
    float x[8];
    for (int m = 0; m < 3; ++m) {
        x[m] = hist[c*args.cs_h + (args.has_cols ? cols[m] : m)*args.js_h];
    }
    for (int t = 0; t < args.T; ++t) {
        x[3 + t] = src[t*args.js_x + c];
    }
    const float4 wr = w[c];
    for (int t = 0; t < args.T; ++t) {
        float sumf = 0.0f;
        sumf += dot(float4(x[t], x[t + 1], x[t + 2], x[t + 3]), wr);
        dst[t*args.C + c] = sumf/(1.0f + exp(-sumf));
    }
    for (int m = 0; m < args.n_dst; ++m) {
        state[c*args.cs_s + m*args.js_s] = x[3 + args.T - args.n_dst + m];
    }
}

// one token of the Inkling short convolution: the expressions of kernel_ssm_conv_f32_f32_4 (sum = 0 + dot(x, w)), the ADD
//   (cur + sum) and the SCALE ((...)*scale), each result through an integer XOR with a runtime zero so fast math cannot fold
//   them; and the new state (the last 3 inputs) written in the same pass. One thread per channel
kernel void kernel_short_conv_step_f32(
        constant ggml_metal_kargs_short_conv_step & args,
        device const float * cur,
        device const char  * past,
        device const char  * w,
        device       float * state,
        device       float * dst,
        uint tgpig [[threadgroup_position_in_grid]],
        uint tpitg [[thread_position_in_threadgroup]],
        uint ntg   [[threads_per_threadgroup]]) {
    const int c = tgpig*ntg + tpitg;
    if (c >= args.C) {
        return;
    }
    device const float * p = (device const float *) (past + c*args.nb_past);
    const float xc = cur[c];
    const float4 x = float4(p[0], p[1], p[2], xc);
    const float4 wr = *((device const float4 *) (w + c*args.nb_w));
    float sumf = 0.0f;
    sumf += dot(x, wr);
    sumf = as_type<float>(as_type<uint>(sumf) ^ args.zero);
    float o = xc + sumf;
    o = as_type<float>(as_type<uint>(o) ^ args.zero);
    dst[c] = o*args.scale;
    state[3*c + 0] = x[1];
    state[3*c + 1] = x[2];
    state[3*c + 2] = x[3];
}

// situ activation of the MoE experts (Inkling): the expressions of the separate kernels in the same order (MUL by the
//   per-expert scale as kernel_bin, SCALE as kernel_unary_impl: scale*x + bias, precise::tanh, the sigmoid of the fused
//   UNARY + MUL kernel, plain products); every result goes through an integer XOR with a runtime zero so fast math cannot
//   fold or reorder them. One threadgroup per row (expert, token)
static inline float situ_keep(float x, uint zero) {
    return as_type<float>(as_type<uint>(x) ^ zero);
}

kernel void kernel_situ_f32(
        constant ggml_metal_kargs_situ & args,
        device const char * gate,
        device const char * up,
        device const char * scale,
        device       char * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  tpitg [[thread_position_in_threadgroup]],
        uint3  ntg   [[threads_per_threadgroup]]) {
    const int i1 = tgpig.x;
    const int i2 = tgpig.y;

    device const float * gr = (device const float *) (gate + i2*args.nbg2 + i1*args.nbg1);
    device const float * ur = (device const float *) (up   + i2*args.nbu2 + i1*args.nbu1);
    device       float * dr = (device       float *) (dst  + i2*args.nb2  + i1*args.nb1);
    const float s = args.has_scale ? *((device const float *) (scale + i2*args.nbs2 + i1*args.nbs1)) : 1.0f;

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        float g = gr[i0];
        float v = ur[i0];
        if (args.has_scale) {
            g = situ_keep(g * s, args.zero);
            v = situ_keep(v * s, args.zero);
        }
        float t = situ_keep(args.inv_beta * g + args.bias, args.zero);
        t = situ_keep(precise::tanh(t), args.zero);
        const float a  = situ_keep(args.beta * t + args.bias, args.zero);
        const float sg = situ_keep(1 / (1 + exp(-g)), args.zero);
        const float act = situ_keep(a * sg, args.zero);
        if (args.lb > 0.0f) {
            float w = situ_keep(args.inv_lb * v + args.bias, args.zero);
            w = situ_keep(precise::tanh(w), args.zero);
            v = situ_keep(args.lb * w + args.bias, args.zero);
        }
        dr[i0] = act * v;
    }
}

// attention over the depth (Inkling), after the scores: the softmax with the expressions and the lane layout of
//   kernel_soft_max / kernel_soft_max_4 with 32 threads (the encoder's choice for rows of at most 32 values, so simd_max and
//   simd_sum reduce the same lanes), then each output value as kernel_mul_mv_t_t_short: a plain sum over the states in order,
//   reading the states without the transposed copy. Every threadgroup recomputes the softmax of its query (32 values)
kernel void kernel_depth_mix_f32(
        constant ggml_metal_kargs_depth_mix & args,
        device const float * scores,
        device const float * states,
        device       float * dst,
        threadgroup  float * shp [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  tpitg [[thread_position_in_threadgroup]],
        uint   sgitg [[simdgroup_index_in_threadgroup]],
        uint   tiisg [[thread_index_in_simdgroup]],
        uint3  ntg   [[threads_per_threadgroup]]) {
    const int q = tgpig.y;
    device const float * s = scores + q*args.nb;

    if (sgitg == 0) {
        if (args.nb % 4 == 0) {
            device const float4 * s4 = (device const float4 *) s;
            const int i = tiisg;
            float4 lmax4 = -INFINITY;
            if (i < args.nb/4) {
                lmax4 = fmax(lmax4, s4[i]*args.scale + (float4)(0.0f));
            }
            const float lmax = MAX(MAX(lmax4[0], lmax4[1]), MAX(lmax4[2], lmax4[3]));
            const float max_val = simd_max(lmax);
            float4 lsum4 = 0.0f;
            float4 e4 = 0.0f;
            if (i < args.nb/4) {
                e4 = exp((s4[i]*args.scale + (float4)(0.0f)) - max_val);
                lsum4 += e4;
            }
            const float lsum = lsum4[0] + lsum4[1] + lsum4[2] + lsum4[3];
            const float sum = simd_sum(lsum);
            const float inv_sum = 1.0f/sum;
            if (i < args.nb/4) {
                e4 *= inv_sum;
                shp[4*i + 0] = e4[0];
                shp[4*i + 1] = e4[1];
                shp[4*i + 2] = e4[2];
                shp[4*i + 3] = e4[3];
            }
        } else {
            const int i = tiisg;
            float lmax = -INFINITY;
            if (i < args.nb) {
                lmax = MAX(lmax, s[i]*args.scale + 0.0f);
            }
            const float max_val = simd_max(lmax);
            float lsum = 0.0f;
            float e = 0.0f;
            if (i < args.nb) {
                e = exp((s[i]*args.scale + 0.0f) - max_val);
                lsum += e;
            }
            const float sum = simd_sum(lsum);
            const float inv_sum = 1.0f/sum;
            if (i < args.nb) {
                e *= inv_sum;
                shp[i] = e;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int i0 = tgpig.x*ntg.x + tpitg.x;
    if (i0 >= args.n) {
        return;
    }

    float res = 0.0f;
    for (int b = 0; b < args.nb; ++b) {
        res += (float) states[b*args.n + i0] * (float) shp[b];
    }
    dst[q*args.n + i0] = res;
}

// Inkling loop controller mix: (a - tanh(f)*a) + tanh(g)*m with the expressions of the separate kernels (precise::tanh as
//   kernel_unary_impl, plain products and sums as kernel_bin); the products go through an integer XOR with a runtime zero
//   so fast math cannot fuse them into the sums (an fma would round once instead of twice)
kernel void kernel_loop_mix_f32(
        constant ggml_metal_kargs_loop_mix & args,
        device const char * srca,
        device const char * srcm,
        device const char * srcg,
        device const char * srcf,
        device       char * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  tpitg [[thread_position_in_threadgroup]],
        uint3  ntg   [[threads_per_threadgroup]]) {
    const uint64_t i1 = tgpig.x, i2 = tgpig.y, i3 = tgpig.z;
    device const float * a = (device const float *) (srca + i1*args.nb1[0] + i2*args.nb2[0] + i3*args.nb3[0]);
    device const float * m = (device const float *) (srcm + i1*args.nb1[1] + i2*args.nb2[1] + i3*args.nb3[1]);
    device const float * g = (device const float *) (srcg + i1*args.nb1[2] + i2*args.nb2[2] + i3*args.nb3[2]);
    device const float * f = (device const float *) (srcf + i1*args.nb1[3] + i2*args.nb2[3] + i3*args.nb3[3]);
    device       float * y = (device       float *) (dst  + i1*args.nb1[4] + i2*args.nb2[4] + i3*args.nb3[4]);

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        const float tf = as_type<float>(as_type<uint>(precise::tanh(f[i0])) ^ args.zero);
        const float tg = as_type<float>(as_type<uint>(precise::tanh(g[i0])) ^ args.zero);
        const float p  = as_type<float>(as_type<uint>(tf*a[i0]) ^ args.zero);
        const float q  = as_type<float>(as_type<uint>(tg*m[i0]) ^ args.zero);
        const float s  = as_type<float>(as_type<uint>(a[i0] - p) ^ args.zero);
        y[i0] = s + q;
    }
}

typedef decltype(kernel_clip_rows<float>) kernel_clip_rows_t;

template [[host_name("kernel_clip_rows_f32")]]   kernel kernel_clip_rows_t kernel_clip_rows<float>;
template [[host_name("kernel_clip_rows_f32_4")]] kernel kernel_clip_rows_t kernel_clip_rows<float4>;

kernel void kernel_timestep_embedding_f32(
    constant  ggml_metal_kargs_timestep_embedding & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    int i = tgpig.x;
    device float * embed_data = (device float *)(dst + i*args.nb1);

    int half_ = args.dim / 2;
    for (int j = tpitg.x; j < half_; j += ntg.x) {
        float timestep = ((device float *)src0)[i];
        float freq = (float)exp(-log((float)args.max_period) * j / half_);
        float arg = timestep * freq;
        embed_data[j        ] = cos(arg);
        embed_data[j + half_] = sin(arg);
    }

    if (args.dim % 2 != 0 && tpitg.x == 0) {
        embed_data[2 * half_] = 0.f;
    }
}

kernel void kernel_opt_step_adamw_f32(
        constant    ggml_metal_kargs_opt_step_adamw & args,
        device       float * x,
        device const float * g,
        device       float * g_m,
        device       float * g_v,
        device const float * pars,
        uint        gid[[thread_position_in_grid]]) {

    if (gid >= args.np) {
        return;
    }

    const float alpha  = pars[0];
    const float beta1  = pars[1];
    const float beta2  = pars[2];
    const float eps    = pars[3];
    const float wd     = pars[4];
    const float beta1h = pars[5];
    const float beta2h = pars[6];

    const float gi = g[gid];
    const float gmi = g_m[gid] * beta1 +      gi * (1.0f - beta1);
    const float gvi = g_v[gid] * beta2 + gi * gi * (1.0f - beta2);

    g_m[gid] = gmi;
    g_v[gid] = gvi;

    const float mh =      gmi * beta1h;
    const float vh = sqrt(gvi * beta2h) + eps;

    x[gid] = x[gid] * (1.0f - alpha * wd) - alpha * mh / vh;
}

kernel void kernel_opt_step_sgd_f32(
        constant    ggml_metal_kargs_opt_step_sgd & args,
        device       float * x,
        device const float * g,
        device const float * pars,
        uint        gid[[thread_position_in_grid]]) {

    if (gid >= args.np) {
        return;
    }

    x[gid] = x[gid] * (1.0f - pars[0] * pars[1]) - pars[0] * g[gid];
}

template<typename T>
kernel void kernel_memset(
        constant ggml_metal_kargs_memset & args,
        device T * dst,
        uint tpig[[thread_position_in_grid]]) {
    dst[tpig] = args.val;
}

typedef decltype(kernel_memset<int64_t>) kernel_memset_t;

template [[host_name("kernel_memset_i64")]] kernel kernel_memset_t kernel_memset<int64_t>;

constant short FC_count_equal_nsg [[function_constant(FC_COUNT_EQUAL + 0)]];

template<typename T>
kernel void kernel_count_equal(
        constant ggml_metal_kargs_count_equal & args,
        device   const char * src0,
        device   const char * src1,
        device   atomic_int * dst,
        threadgroup int32_t * shmem_i32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    using T4 = typename value_type_4<T>::type;

    const short NSG = FC_count_equal_nsg;

    const int i3 = tgpig.z;
    const int i2 = tgpig.y;
    const int i1 = tgpig.x;

    if (i3 >= args.ne03 || i2 >= args.ne02 || i1 >= args.ne01) {
        return;
    }

    int sum = 0;

    device const char * base0 = src0 + i1*args.nb01 + i2*args.nb02 + i3*args.nb03;
    device const char * base1 = src1 + i1*args.nb11 + i2*args.nb12 + i3*args.nb13;

    for (int64_t i0 = tpitg.x; i0 < args.ne00; i0 += ntg.x) {
        const T v0 = *(device const T *)(base0 + i0*args.nb00);
        const T v1 = *(device const T *)(base1 + i0*args.nb10);
        sum += (v0 == v1);
    }

    sum = simd_sum(sum);

    if (tiisg == 0) {
        shmem_i32[sgitg] = sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = 0.0f;
        if (tpitg.x < NSG) {
            v = shmem_i32[tpitg.x];
        }

        float total = simd_sum(v);
        if (tpitg.x == 0) {
            atomic_fetch_add_explicit(dst, (int32_t) total, memory_order_relaxed);
        }
    }
}

typedef decltype(kernel_count_equal<int32_t>) kernel_count_equal_t;

template [[host_name("kernel_count_equal_i32")]] kernel kernel_count_equal_t kernel_count_equal<int32_t>;

template <typename T>
kernel void kernel_snake(
        constant ggml_metal_kargs_snake & args,
        device const T     * x,
        device const float * a,
        device const float * inv_b,
        device       T     * dst,
        uint         tgpig [[threadgroup_position_in_grid]],
        uint         tpitg [[thread_position_in_threadgroup]],
        uint         ntg   [[threads_per_threadgroup]]) {

    const int idx = tgpig * ntg + tpitg;
    if (idx >= args.T * args.C) {
        return;
    }

    const int   c  = idx / args.T;  // x is [T, C], a / inv_b collapse to [1, C]
    const float xi = float(x[idx]);
    const float si = sin(a[c] * xi);
    dst[idx] = T(xi + si * si * inv_b[c]);
}

// fused SIGMOID + ADD of one row of biases: the expressions of kernel_unary_impl and kernel_bin, with the XOR described below
kernel void kernel_fused_sigmoid_add_f32(
        constant ggml_metal_kargs_fused_sigmoid_add & args,
        device const float * x,
        device const float * b,
        device       float * dst,
        uint tpig [[thread_position_in_grid]]) {
    float u = 1 / (1 + exp(-x[tpig]));
    u = as_type<float>(as_type<uint>(u) ^ args.zero);
    dst[tpig] = u + b[(int) tpig % args.ne0];
}

// fused UNARY + MUL (and ADD + UNARY + MUL). Same expressions as kernel_unary_impl and kernel_bin, in the same
//   order; f(g) goes through an integer XOR with a runtime zero so fast math cannot fold it into the product (x * (1/d)
//   into x / d, (g/d) * x into (g*x) / d): the result is bit for bit the one of the separate kernels.
kernel void kernel_fused_unary_mul_f32(
        constant ggml_metal_kargs_fused_unary_mul & args,
        device const char * srcx,
        device const char * srcg,
        device const char * srcb,
        device       char * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  tpitg [[thread_position_in_threadgroup]],
        uint3  ntg   [[threads_per_threadgroup]]) {
    const int i1 = tgpig.x;
    const int i2 = tgpig.y;
    const int i3 = tgpig.z;

    device const char * xr = srcx + (i3 % args.nex3)*args.nbx3 + (i2 % args.nex2)*args.nbx2 + (i1 % args.nex1)*args.nbx1;
    device const char * gr = srcg + (i3 % args.neg3)*args.nbg3 + (i2 % args.neg2)*args.nbg2 + (i1 % args.neg1)*args.nbg1;
    device const char * br = srcb + (i3 % args.neb3)*args.nbb3 + (i2 % args.neb2)*args.nbb2 + (i1 % args.neb1)*args.nbb1;
    device float * dr = (device float *) (dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1);

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        float g = *((device const float *) (gr + (i0 % args.neg0)*args.nbg0));
        if (args.has_add) {
            g = g + *((device const float *) (br + (i0 % args.neb0)*args.nbb0));
            g = as_type<float>(as_type<uint>(g) ^ args.zero);
        }
        float u;
        if (args.op == OP_UNARY_NUM_SIGMOID) {
            u = 1 / (1 + exp(-g));
        } else if (args.op == OP_UNARY_NUM_SILU) {
            u = g / (1 + exp(-g));
        } else {
            u = select(log(1 + exp(g)), g, g > 20);
        }
        u = as_type<float>(as_type<uint>(u) ^ args.zero);
        const float x = *((device const float *) (xr + (i0 % args.nex0)*args.nbx0));
        dr[i0] = x * u;
    }
}

// fused ABS + POOL_1D (max over the row) + SCALE + LOG + SCALE + CEIL + CLAMP + SCALE + EXP + DIV by the result
//   (build_amax_src1_f16). One SIMDgroup per row. Same expressions as kernel_unary_impl, kernel_pool_1d_max_f32 and
//   kernel_bin in the same order; every step goes through an XOR with a runtime zero so fast math cannot fold them
//   (e.g. log(x) * log2(e) into log2(x)). The max does not depend on the order: same bits as the separate kernels.
kernel void kernel_fused_amax_div_f32(
        constant ggml_metal_kargs_fused_amax_div & args,
        device const char  * src,
        device       char  * dst,
        device       float * e_out,
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const int row = (int) tgpig;
    if (row >= args.nrows) {
        return;
    }
    device const float * x = (device const float *) (src + row*args.nb01);
    device       float * y = (device       float *) (dst + row*args.nb1);

    float m = -INFINITY;
    for (int i = tiisg; i < args.ne00; i += N_SIMDWIDTH) {
        float a = fabs(x[i]);
        a = as_type<float>(as_type<uint>(a) ^ args.zero);
        m = max(m, a);
    }
    m = simd_max(m);

    float v = args.s0 * m + args.b0;
    v = as_type<float>(as_type<uint>(v) ^ args.zero);
    v = log(v);
    v = as_type<float>(as_type<uint>(v) ^ args.zero);
    v = args.s1 * v + args.b1;
    v = as_type<float>(as_type<uint>(v) ^ args.zero);
    v = ceil(v);
    v = as_type<float>(as_type<uint>(v) ^ args.zero);
    v = clamp(v, args.cmin, args.cmax);
    v = as_type<float>(as_type<uint>(v) ^ args.zero);
    v = args.s2 * v + args.b2;
    v = as_type<float>(as_type<uint>(v) ^ args.zero);
    v = exp(v);
    v = as_type<float>(as_type<uint>(v) ^ args.zero);

    if (tiisg == 0) {
        e_out[row] = v;
    }
    for (int i = tiisg; i < args.ne00; i += N_SIMDWIDTH) {
        y[i] = x[i] / v;
    }
}

template [[host_name("kernel_snake_f32")]]  kernel void kernel_snake<float>(constant ggml_metal_kargs_snake &, device const float *, device const float *, device const float *, device float *, uint, uint, uint);
template [[host_name("kernel_snake_f16")]]  kernel void kernel_snake<half>(constant ggml_metal_kargs_snake &, device const half *, device const float *, device const float *, device half *, uint, uint, uint);
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_snake_bf16")]] kernel void kernel_snake<bfloat>(constant ggml_metal_kargs_snake &, device const bfloat *, device const float *, device const float *, device bfloat *, uint, uint, uint);
#endif

template<int N, typename src_t>
kernel void kernel_fwht(
        constant ggml_metal_kargs_fwht & args,
        device const src_t * src,
        device float * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {

    constexpr int NW = N_SIMDWIDTH;
    constexpr int NE = N / NW;

    const float scale = 1.0f / sqrt((float) N);

    const int sg_per_tg = ntg.x / NW;
    const int64_t r = tgpig.x * sg_per_tg + sgitg;
    if (r >= args.nrows) {
        return;
    }

    src += r * N;
    dst += r * N;

    const int lane = tiisg;

    float reg[NE];
    for (int i = 0; i < NE; i++) {
        reg[i] = float(src[i*NW + lane])*scale;
    }
    for (int i = 1; i < NW; i *= 2) {
        for (int j = 0; j < NE; j++) {
            const float val = reg[j];
            const float val2 = simd_shuffle_xor(val, i);
            reg[j] = val2 - val + 2*((lane & i) == 0)*val;
        }
    }

    for (int i = NW; i < N; i *= 2) {
        const int step = i / NW;
        for (int j = 0; j < NE; j += (2 * step)) {
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k ];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

    for (int i = 0; i < NE; i++) {
        dst[i*NW + lane] = reg[i];
    }
}

// Wide blocks: one row per threadgroup instead of per simdgroup, so each thread keeps
// N/NT values rather than N/32. Butterflies below the simdgroup width still shuffle;
// those up to NT go through threadgroup memory; the rest stay in registers.
// TODO: try avoiding branch https://github.com/ggml-org/llama.cpp/pull/29094#discussion_r4049563223
// TODO: try to unroll loops
template<int N, int NT, typename src_t>
kernel void kernel_fwht_tg(
        constant ggml_metal_kargs_fwht & args,
        device const src_t * src,
        device float * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {

    constexpr int NW = N_SIMDWIDTH;
    constexpr int NE = N / NT;

    threadgroup float shmem[N];

    const float scale = 1.0f / sqrt((float) N);

    const int64_t r = tgpig.x;
    if (r >= args.nrows) {
        return;
    }

    src += r * N;
    dst += r * N;

    const int tid = sgitg * NW + tiisg;

    float reg[NE];
    for (int i = 0; i < NE; i++) {
        reg[i] = float(src[i*NT + tid])*scale;
    }

    for (int i = 1; i < NW; i *= 2) {
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = simd_shuffle_xor(val, i);
            reg[j] = (tid & i) == 0 ? val2 + val : val2 - val;
        }
    }

    for (int i = NW; i < NT; i *= 2) {
        for (int j = 0; j < NE; j++) {
            shmem[j*NT + tid] = reg[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = shmem[j*NT + (tid ^ i)];
            reg[j] = (tid & i) == 0 ? val2 + val : val2 - val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = NT; i < N; i *= 2) {
        const int step = i / NT;
        for (int j = 0; j < NE; j += (2 * step)) {
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k ];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

    for (int i = 0; i < NE; i++) {
        dst[i*NT + tid] = reg[i];
    }
}

typedef decltype(kernel_fwht<64, float>) kernel_fwht_f32_t;
typedef decltype(kernel_fwht<64, half>)  kernel_fwht_f16_t;

template [[host_name("kernel_fwht_f32_64")]]  kernel kernel_fwht_f32_t kernel_fwht<64,  float>;
template [[host_name("kernel_fwht_f32_128")]] kernel kernel_fwht_f32_t kernel_fwht<128, float>;
template [[host_name("kernel_fwht_f32_256")]] kernel kernel_fwht_f32_t kernel_fwht<256, float>;

template [[host_name("kernel_fwht_f16_64")]]  kernel kernel_fwht_f16_t kernel_fwht<64,  half>;
template [[host_name("kernel_fwht_f16_128")]] kernel kernel_fwht_f16_t kernel_fwht<128, half>;
template [[host_name("kernel_fwht_f16_256")]] kernel kernel_fwht_f16_t kernel_fwht<256, half>;

template [[host_name("kernel_fwht_f32_512")]]  kernel kernel_fwht_f32_t kernel_fwht_tg<512,  GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_1024")]] kernel kernel_fwht_f32_t kernel_fwht_tg<1024, GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_2048")]] kernel kernel_fwht_f32_t kernel_fwht_tg<2048, GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_4096")]] kernel kernel_fwht_f32_t kernel_fwht_tg<4096, GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_8192")]] kernel kernel_fwht_f32_t kernel_fwht_tg<8192, GGML_METAL_FWHT_TG_NT, float>;

template [[host_name("kernel_fwht_f16_512")]]  kernel kernel_fwht_f16_t kernel_fwht_tg<512,  GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_1024")]] kernel kernel_fwht_f16_t kernel_fwht_tg<1024, GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_2048")]] kernel kernel_fwht_f16_t kernel_fwht_tg<2048, GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_4096")]] kernel kernel_fwht_f16_t kernel_fwht_tg<4096, GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_8192")]] kernel kernel_fwht_f16_t kernel_fwht_tg<8192, GGML_METAL_FWHT_TG_NT, half>;

constant int FC_dsv4_hc_n_hc [[function_constant(FC_DSV4_HC + 0)]];

kernel void kernel_dsv4_hc_comb_f32(
        constant ggml_metal_kargs_dsv4_hc_comb & args,
        device const char * mixes,
        device const char * scale,
        device const char * base,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr ushort hc = 4;
    constexpr ushort comb_offset = 2*hc;

    const int it = tgpig.x*ntg.y + sgitg;
    if (it >= args.n_tokens) {
        return;
    }

    float scale_lane = 0.0f;
    if (tiisg == 0) {
        scale_lane = *(device const float *) (scale + 2*args.nb_s0);
    }
    const float scale_comb = simd_shuffle(scale_lane, 0);

    float v = 0.0f;
    if (tiisg < hc*hc) {
        v = *(device const float *) (mixes + (comb_offset + tiisg)*args.nb_m0 + it*args.nb_m1)*scale_comb
          + *(device const float *) (base   + (comb_offset + tiisg)*args.nb_b0);
    }

    // Softmax across destinations (the four contiguous lanes for each source).
    float vmax = max(v, simd_shuffle_xor(v, 1));
    vmax = max(vmax, simd_shuffle_xor(vmax, 2));
    v = exp(v - vmax);

    float sum = v + simd_shuffle_xor(v, 1);
    sum += simd_shuffle_xor(sum, 2);
    v = v/sum + args.eps;

    // Normalize columns: equal destination indices are four lanes apart.
    sum = v + simd_shuffle_xor(v, 4);
    sum += simd_shuffle_xor(sum, 8);
    v /= sum + args.eps;

    for (int i = 1; i < args.n_iter; ++i) {
        sum = v + simd_shuffle_xor(v, 1);
        sum += simd_shuffle_xor(sum, 2);
        v /= sum + args.eps;

        sum = v + simd_shuffle_xor(v, 4);
        sum += simd_shuffle_xor(sum, 8);
        v /= sum + args.eps;
    }

    if (tiisg < hc*hc) {
        const ushort idst = tiisg & 3;
        const ushort isrc = tiisg >> 2;
        *(device float *) (dst + idst*args.nb_d0 + isrc*args.nb_d1 + it*args.nb_d2) = v;
    }
}

kernel void kernel_dsv4_hc_pre_f32(
        constant ggml_metal_kargs_dsv4_hc_pre & args,
        device const char * x,
        device const char * weights,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    if (i0 >= args.n_embd) {
        return;
    }

    device const char * xb = x + i0*args.nb_x0 + it*args.nb_x2;
    float result = 0.0f;
    FOR_UNROLL (int ih = 0; ih < FC_dsv4_hc_n_hc; ++ih) {
        const float xv = *(device const float *) (xb + ih*args.nb_x1);
        const float wv = *(device const float *) (weights + ih*args.nb_w0 + it*args.nb_w1);
        result = fma(xv, wv, result);
    }

    *(device float *) (dst + i0*args.nb_d0 + it*args.nb_d1) = args.scale*result;
}

template <typename TX>
kernel void kernel_dsv4_hc_pre_gated_impl(
        constant ggml_metal_kargs_dsv4_hc_pre & args,
        device const char * x,
        device const char * gate,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    if (i0 >= args.n_embd) {
        return;
    }

    device const char * xb = x    + i0*args.nb_x0 + it*args.nb_x2;
    device const char * gb = gate + i0*args.nb_w0 + it*args.nb_w2;
    float result = 0.0f;
    FOR_UNROLL (int ih = 0; ih < FC_dsv4_hc_n_hc; ++ih) {
        const float g  = 1.0f/(1.0f + exp(-*(device const float *) (gb + ih*args.nb_w1)));
        const float xv = (float) *(device const TX *) (xb + ih*args.nb_x1);
        result = fma(xv, g, result);
    }

    *(device float *) (dst + i0*args.nb_d0 + it*args.nb_d1) = args.scale*result;
}

typedef decltype(kernel_dsv4_hc_pre_gated_impl<float>) kernel_dsv4_hc_pre_gated_t;
template [[host_name("kernel_dsv4_hc_pre_gated_f32")]] kernel kernel_dsv4_hc_pre_gated_t kernel_dsv4_hc_pre_gated_impl<float>;
template [[host_name("kernel_dsv4_hc_pre_gated_f16")]] kernel kernel_dsv4_hc_pre_gated_t kernel_dsv4_hc_pre_gated_impl<half>;

kernel void kernel_dsv4_hc_post_nocomb_f32(
        constant ggml_metal_kargs_dsv4_hc_post & args,
        device const char * x,
        device const char * residual,
        device const char * post,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr ushort hc = 4;

    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    float post_lane = 0.0f;
    if (tiisg < hc) {
        post_lane = *(device const float *) (post + tiisg*args.nb_p0 + it*args.nb_p1);
        if (args.post_scale != 0.0f) {
            // the sigmoid of kernel_unary (1/(1 + exp(-x))) and its SCALE (scale*x + bias), kept apart by the runtime zero
            float u = 1 / (1 + exp(-post_lane));
            u = as_type<float>(as_type<uint>(u) ^ args.zero);
            u = args.post_scale * u + args.post_bias;
            post_lane = as_type<float>(as_type<uint>(u) ^ args.zero);
        }
    }

    float post_reg[hc];
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        post_reg[idst] = simd_shuffle(post_lane, idst);
    }

    if (i0 >= args.n_embd) {
        return;
    }

    const float xv = *(device const float *) (x + i0*args.nb_x0 + it*args.nb_x1);
    device const char * rb = residual + i0*args.nb_r0 + it*args.nb_r2;
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        const float rv = *(device const float *) (rb + idst*args.nb_r1);
        *(device float *) (dst + i0*args.nb_d0 + idst*args.nb_d1 + it*args.nb_d2) = xv*post_reg[idst] + rv;
    }
}

kernel void kernel_dsv4_hc_post_f32(
        constant ggml_metal_kargs_dsv4_hc_post & args,
        device const char * x,
        device const char * residual,
        device const char * post,
        device const char * comb,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr ushort hc = 4;

    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    float coeff_lane = 0.0f;
    if (tiisg < hc) {
        coeff_lane = *(device const float *) (post + tiisg*args.nb_p0 + it*args.nb_p1);
    } else if (tiisg < hc + hc*hc) {
        const ushort idx  = tiisg - hc;
        const ushort idst = idx & 3;
        const ushort isrc = idx >> 2;
        coeff_lane = *(device const float *) (comb + idst*args.nb_c0 + isrc*args.nb_c1 + it*args.nb_c2);
    }

    float post_reg[hc];
    float comb_reg[hc][hc];
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        post_reg[idst] = simd_shuffle(coeff_lane, idst);
    }
    FOR_UNROLL (ushort isrc = 0; isrc < hc; ++isrc) {
        FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
            comb_reg[isrc][idst] = simd_shuffle(coeff_lane, hc + idst + hc*isrc);
        }
    }

    if (i0 >= args.n_embd) {
        return;
    }

    const float xv = *(device const float *) (x + i0*args.nb_x0 + it*args.nb_x1);
    float result[hc];
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        result[idst] = xv*post_reg[idst];
    }

    device const char * rb = residual + i0*args.nb_r0 + it*args.nb_r2;
    FOR_UNROLL (ushort isrc = 0; isrc < hc; ++isrc) {
        const float rv = *(device const float *) (rb + isrc*args.nb_r1);
        FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
            result[idst] = fma(rv, comb_reg[isrc][idst], result[idst]);
        }
    }

    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        *(device float *) (dst + i0*args.nb_d0 + idst*args.nb_d1 + it*args.nb_d2) = result[idst];
    }
}

constant bool FC_top_k_mask_has_score  [[function_constant(FC_TOP_K_MASK + 0)]];
constant bool FC_top_k_mask_has_blocks [[function_constant(FC_TOP_K_MASK + 1)]];
constant bool FC_top_k_mask_has_extra  [[function_constant(FC_TOP_K_MASK + 2)]];
constant bool FC_top_k_mask_vec        [[function_constant(FC_TOP_K_MASK + 3)]];

// the fill runs before the scatter, both are fully parallel over the whole dst and over the picks of one row
template <typename T>
kernel void kernel_top_k_mask_fill(
        constant ggml_metal_kargs_top_k_mask & args,
        device char * dst,
        uint  tid[[thread_position_in_grid]],
        uint ntot[[threads_per_grid]]) {
    using T4 = typename value_type_4<T>::type;

    const T ninf = T(-INFINITY);

    if (FC_top_k_mask_vec) {
        device T4 * dst_4 = (device T4 *) dst;
        for (int64_t i = tid; i < args.n_elems/4; i += ntot) {
            dst_4[i] = T4(ninf);
        }
    } else {
        device T * dst_t = (device T *) dst;
        for (int64_t i = tid; i < args.n_elems; i += ntot) {
            dst_t[i] = ninf;
        }
    }
}

typedef decltype(kernel_top_k_mask_fill<half>)  kernel_top_k_mask_fill_h_t;
typedef decltype(kernel_top_k_mask_fill<float>) kernel_top_k_mask_fill_f_t;

template [[host_name("kernel_top_k_mask_fill_f16")]] kernel kernel_top_k_mask_fill_h_t kernel_top_k_mask_fill<half>;
template [[host_name("kernel_top_k_mask_fill_f32")]] kernel kernel_top_k_mask_fill_f_t kernel_top_k_mask_fill<float>;

// one threadgroup per row: copy the mask cells of the live picks and of the extra cells over the fill
template <typename T>
kernel void kernel_top_k_mask(
        constant ggml_metal_kargs_top_k_mask & args,
        device const  char * mask,
        device const  char * top_k,
        device const  char * score,
        device const  char * blocks,
        device const  char * extra,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        uint3   tpitg[[thread_position_in_threadgroup]],
        uint3 ntg_max[[threads_per_threadgroup]]) {
    using T4 = typename value_type_4<T>::type;

    const int i1 = tgpig.x;
    const int i2 = tgpig.y;
    const int i3 = tgpig.z;

    const int   tiitg = tpitg.x;
    const int     ntg = ntg_max.x;

    device const char * mask_row  = mask  + (i1 % args.m1)*args.nbm1 + (i2 % args.m2)*args.nbm2 + (i3 % args.m3)*args.nbm3;
    device       char * dst_row   = dst   + i1*args.nb1 + i2*args.nb2 + i3*args.nb3;
    device const char * top_k_row = top_k + i1*args.nbk1 + i2*args.nbk2 + i3*args.nbk3;

    device const T * mask_row_t = (device const T *) mask_row;
    device       T * dst_row_t  = (device       T *) dst_row;

    for (int i = tiitg; i < args.n_top; i += ntg) {
        const int32_t p = *(device const int32_t *) (top_k_row + i*args.nbk0);
        if (p < 0 || p >= args.n_pick) {
            continue;
        }
        if (FC_top_k_mask_has_score && !(*(device const float *) (score + p*args.nbs0 + i1*args.nbs1 + i2*args.nbs2 + i3*args.nbs3) > -INFINITY)) {
            continue;
        }
        if (FC_top_k_mask_has_blocks) {
            FOR_UNROLL (int k = 0; k < args.n_blk; ++k) {
                const int32_t c = *(device const int32_t *) (blocks + k*args.nbb0 + p*args.nbb1);
                if (c >= 0 && c < args.n_kv) {
                    dst_row_t[c] = mask_row_t[c];
                }
            }
        } else if (p < args.n_kv) {
            dst_row_t[p] = mask_row_t[p];
        }
    }

    if (FC_top_k_mask_has_extra) {
        for (int i = tiitg; i < args.n_extra; i += ntg) {
            const int32_t c = *(device const int32_t *) (extra + i*args.nbe0 + i1*args.nbe1 + i2*args.nbe2 + i3*args.nbe3);
            if (c >= 0 && c < args.n_kv) {
                dst_row_t[c] = mask_row_t[c];
            }
        }
    }
}

typedef decltype(kernel_top_k_mask<half>)  kernel_top_k_mask_h_t;
typedef decltype(kernel_top_k_mask<float>) kernel_top_k_mask_f_t;

template [[host_name("kernel_top_k_mask_f16")]] kernel kernel_top_k_mask_h_t kernel_top_k_mask<half>;
template [[host_name("kernel_top_k_mask_f32")]] kernel kernel_top_k_mask_f_t kernel_top_k_mask<float>;

// GPU filler for a host-op stop (GGML_METAL_HOST_SPIN): spins until the CPU publishes the end of the host op in a shared
//   flag (args.x = expected value) or args.y rounds pass, so the GPU keeps its clock instead of idling while the CPU works.
//   Touches no model data: results do not change.
kernel void kernel_host_spin(
        constant uint4 & args,   // x = expected flag, y = rounds, z = fma per round (fewer = mostly waiting on the load)
        device atomic_uint * flag,
        device float * sink,
        uint tid [[thread_position_in_grid]]) {
    float acc = (float) tid;
    for (uint i = 0; i < args.y; ++i) {
        if (atomic_load_explicit(flag, memory_order_relaxed) == args.x) {
            break;
        }
        for (uint j = 0; j < args.z; ++j) {
            acc = fma(acc, 1.0001f, 0.5f);
        }
    }
    if (acc == -1.0f) {
        sink[tid] = acc; // never taken: keeps the loop
    }
}


// nearest E4M3 value of x > 0, ties to even, saturated at 448
static inline float round_nvfp4_e4m3(float x) {
    int e;
    frexp(x, e);
    // spacing of the 3 mantissa bits, subnormals below 2^-6 share the spacing 2^-9
    const int s = max(e - 4, -9);
    return min(ldexp(rint(ldexp(x, -s)), s), 448.0f);
}

// nearest E2M1 value of x, ties to even, saturated at 6
static inline float round_nvfp4_e2m1(float x) {
    const float ax = fabs(x);
    const float r = ax <= 0.25f ? 0.0f : ax <  0.75f ? 0.5f : ax <= 1.25f ? 1.0f : ax <  1.75f ? 1.5f :
                    ax <= 2.5f  ? 2.0f : ax <  3.5f  ? 3.0f : ax <= 5.0f  ? 4.0f : 6.0f;
    return copysign(r, x);
}

// one thread per group of 16 values
kernel void kernel_round_nvfp4_f32(
        constant ggml_metal_kargs_round_nvfp4 & args,
        device const char * src0,
        device       char * dst,
        uint tgpig[[threadgroup_position_in_grid]],
        uint tpitg[[thread_position_in_threadgroup]],
        uint   ntg[[threads_per_threadgroup]]) {
    const int64_t ig = (int64_t) tgpig*ntg + tpitg;
    if (ig >= args.n_groups) {
        return;
    }

    const int64_t i0 = (ig % args.n_groups_row)*16;
    const int64_t ir = ig / args.n_groups_row;
    const int64_t i1 = ir % args.ne01;
    const int64_t i2 = (ir / args.ne01) % args.ne02;
    const int64_t i3 = ir / (args.ne01*args.ne02);

    device const float * x = (device const float *) (src0 + i1*args.nb01 + i2*args.nb02 + i3*args.nb03) + i0;
    device       float * y = (device       float *) (dst  + i1*args.nb1  + i2*args.nb2  + i3*args.nb3)  + i0;

    float v[16];
    float amax = 0.0f;
    FOR_UNROLL (short j = 0; j < 16; ++j) {
        v[j] = x[j];
        amax = max(amax, fabs(v[j]));
    }

    // precise divisions: fast math would move values across the rounding ties
    const float scale = round_nvfp4_e4m3(max(precise::divide(amax, 6.0f), 0.001953125f));
    FOR_UNROLL (short j = 0; j < 16; ++j) {
        y[j] = round_nvfp4_e2m1(precise::divide(v[j], scale))*scale;
    }
}

// SCALE + TANH + SCALE + RELU + SQR (the squared relu with a soft clamp of NemoChonk) in one kernel. Same expressions as
//   kernel_unary_impl, each result through an integer XOR with a runtime zero so fast math cannot merge the steps
static inline float4 act_keep(float4 x, uint zero) {
    return as_type<float4>(as_type<uint4>(x) ^ zero);
}

kernel void kernel_fused_relu_clamp_sqr_f32_4(
        constant ggml_metal_kargs_fused_relu_clamp_sqr & args,
        device const float4 * src,
        device       float4 * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i0 = tgpig.x*ntg.x + tpitg.x;
    if (i0 >= args.n) {
        return;
    }

    const float4 x = src[i0];
    float4 t = act_keep(args.scale0 * x + args.bias0, args.zero);
    t = act_keep(precise::tanh(t), args.zero);
    t = act_keep(args.scale1 * t + args.bias1, args.zero);
    t = act_keep(fmax(0, t), args.zero);
    dst[i0] = t * t;
}

// hyper-connection write of NemoChonk: MUL_MAT(mix [n, n], streams [n, N]) + MUL_MAT(w [1, n], u [1, N]) + ADD in one
//   kernel, one thread per column. The products are the ones of kernel_mul_mv_t_t_short_impl, the sum the one of kernel_bin
kernel void kernel_fused_hc_mix_f32(
        constant ggml_metal_kargs_fused_hc_mix & args,
        device const float * mix,
        device const float * strm,
        device const float * w,
        device const float * u,
        device       float * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i1 = tgpig.x*ntg.x + tpitg.x;
    if (i1 >= args.n_col) {
        return;
    }

    float s[4];
    for (int i = 0; i < args.n; ++i) {
        s[i] = strm[i1*args.n + i];
    }
    const float uv = u[i1];

    for (int r = 0; r < args.n; ++r) {
        float a = 0.0f;
        for (int i = 0; i < args.n; ++i) {
            a += mix[r*args.n + i] * s[i];
        }
        a = as_type<float>(as_type<uint>(a) ^ args.zero);
        const float b = as_type<float>(as_type<uint>(w[r] * uv) ^ args.zero);
        dst[i1*args.n + r] = a + b;
    }
}

// MUL + ADD chain of the MoE output with the roundings of the separate kernels (kernel_moe_reduce_f32_4 uses fma)
kernel void kernel_moe_reduce_exact_f32_4(
        constant   ggml_metal_kargs_moe_reduce_exact & args,
        device const float4 * experts,
        device const float  * weights,
        device       float4 * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int col = tgpig.y*ntg.x + tpitg.x;
    if (col >= args.ne00_4) {
        return;
    }

    device const float4 * e = experts + (int64_t) tgpig.x*args.n_expert*args.ne00_4 + col;
    device const float  * w = weights + (int64_t) tgpig.x*args.n_expert;

    float4 sum = act_keep(e[0]*w[0], args.zero);
    for (int i = 1; i < args.n_expert; ++i) {
        const float4 p = act_keep(e[i*args.ne00_4]*w[i], args.zero);
        sum = act_keep(sum + p, args.zero);
    }
    dst[(int64_t) tgpig.x*args.ne00_4 + col] = sum;
}

// Fused exact MoE reduction + RMS_NORM + MUL(ffn_routed_norm) in one TG per token (bit-exact with separate kernels)
kernel void kernel_moe_reduce_exact_norm_f32_4(
        constant   ggml_metal_kargs_moe_reduce_exact_norm & args,
        device const float4 * experts,
        device const float  * weights,
        device const float4 * norm_w,
        device       float4 * dst,
        threadgroup  float  * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int col = (int) tpitg.x;
    float4 sum  = float4(0.0f);
    float  sumf = 0.0f;
    if (col < args.ne00_4) {
        device const float4 * e = experts + (int64_t) tgpig.x*args.n_expert*args.ne00_4 + col;
        device const float  * w = weights + (int64_t) tgpig.x*args.n_expert;

        sum = act_keep(e[0]*w[0], args.zero);
        for (int i = 1; i < args.n_expert; ++i) {
            const float4 p = act_keep(e[i*args.ne00_4]*w[i], args.zero);
            sum = act_keep(sum + p, args.zero);
        }
        sumf = dot(sum, sum);
    }

    sumf = simd_sum(sumf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean  = sumf / float(args.ne00_4 * 4);
    const float scale = 1.0f / sqrt(mean + args.eps);
    if (col < args.ne00_4) {
        dst[(int64_t) tgpig.x*args.ne00_4 + col] = (sum * scale) * norm_w[col];
    }
}
