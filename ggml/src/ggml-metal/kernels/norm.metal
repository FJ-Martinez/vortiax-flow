#include "common.h"

constant bool FC_norm_use_scale [[function_constant(FC_NORM + 0)]];

// F == 1 : norm (no fuse)
// F == 2 : norm + mul
// F == 3 : norm + mul + add
template <typename T, short F>
kernel void kernel_norm_fuse_impl(
        constant ggml_metal_kargs_norm & args,
        device const char * src0,
        device const char * src1_0,
        device const char * src1_1,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const T * x = (device const T *) (src0 + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);

    device const T * f0 = (device const T *) (src1_0 + (i03%args.nef3[1])*args.nbf3[1] + (i02%args.nef2[1])*args.nbf2[1] + (i01%args.nef1[1])*args.nbf1[1]);
    device const T * f1 = (device const T *) (src1_1 + (i03%args.nef3[2])*args.nbf3[2] + (i02%args.nef2[2])*args.nbf2[2] + (i01%args.nef1[2])*args.nbf1[2]);

    T sumft(0.0f);

    float sumf = 0.0f;

    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        sumft += x[i00];
    }
    sumf = dot(sumft, T(1.0f));
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean = sumf/args.ne00;

    device T * y = (device T *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);

    sumf = 0.0f;
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        y[i00] = x[i00] - mean;
        sumf += dot(y[i00], y[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float variance = sumf/args.ne00;

    const float scale = 1.0f/sqrt(variance + args.eps);
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        if (F == 1) {
            y[i00] = (y[i00]*scale);
        }
        if (F == 2) {
            if (FC_norm_use_scale) {
                y[i00] = (y[i00]*scale) * args.scale;
            } else {
                y[i00] = (y[i00]*scale)*f0[i00];
            }
        }
        if (F == 3) {
            y[i00] = (y[i00]*scale)*f0[i00] + f1[i00];
        }
    }
}

typedef decltype(kernel_norm_fuse_impl<float4, 1>) kernel_norm_fuse_t;

template [[host_name("kernel_norm_f32")]]         kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float, 1>;
template [[host_name("kernel_norm_mul_f32")]]     kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float, 2>;
template [[host_name("kernel_norm_mul_add_f32")]] kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float, 3>;

template [[host_name("kernel_norm_f32_4")]]         kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float4, 1>;
template [[host_name("kernel_norm_mul_f32_4")]]     kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float4, 2>;
template [[host_name("kernel_norm_mul_add_f32_4")]] kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float4, 3>;

// F == 1 : rms_norm (no fuse)
// F == 2 : rms_norm + mul
// F == 3 : rms_norm + mul + add
template <typename T, short F>
kernel void kernel_rms_norm_fuse_impl(
        constant ggml_metal_kargs_norm & args,
        device const char * src0,
        device const char * src1_0,
        device const char * src1_1,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const T * x = (device const T *) (src0 + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);

    device const T * f0 = (device const T *) (src1_0 + (i03%args.nef3[1])*args.nbf3[1] + (i02%args.nef2[1])*args.nbf2[1] + (i01%args.nef1[1])*args.nbf1[1]);
    device const T * f1 = (device const T *) (src1_1 + (i03%args.nef3[2])*args.nbf3[2] + (i02%args.nef2[2])*args.nbf2[2] + (i01%args.nef1[2])*args.nbf1[2]);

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

    device T * y = (device T *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        if (F == 1) {
            y[i00] = (x[i00]*scale);
        }
        if (F == 2) {
            if (FC_norm_use_scale) {
                y[i00] = (x[i00]*scale) * args.scale;
            } else {
                y[i00] = (x[i00]*scale)*f0[i00];
            }
        }
        if (F == 3) {
            y[i00] = (x[i00]*scale)*f0[i00] + f1[i00];
        }
    }
}

typedef decltype(kernel_rms_norm_fuse_impl<float4, 1>) kernel_rms_norm_fuse_t;

template [[host_name("kernel_rms_norm_f32")]]         kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float, 1>;
template [[host_name("kernel_rms_norm_mul_f32")]]     kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float, 2>;
template [[host_name("kernel_rms_norm_mul_add_f32")]] kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float, 3>;

template [[host_name("kernel_rms_norm_f32_4")]]         kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 1>;
template [[host_name("kernel_rms_norm_mul_f32_4")]]     kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 2>;
template [[host_name("kernel_rms_norm_mul_add_f32_4")]] kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 3>;

// ADD (NA = 1: a + b, NA = 2: (a + b) + c) + RMS_NORM + MUL in one kernel. The sum is written (it is the residual,
//   read later) and the norm reads it back, with the same threads, loops and reductions as kernel_rms_norm_fuse_impl<T, 2>
//   (the caller dispatches the same thread count): bit for bit the result of the separate ADD and RMS_NORM + MUL kernels.
template <typename T, short NA>
kernel void kernel_fused_add_rms_norm_mul_impl(
        constant ggml_metal_kargs_norm & args,
        device const char * srca,
        device const char * srcb,
        device const char * srcc,
        device const char * srcw,
        device       char * dstr,
        device       char * dst,
        constant ggml_metal_kargs_fused_add_norm & zargs,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    const uint64_t offs = i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0];
    device const T * a = (device const T *) (srca + offs);
    device const T * b = (device const T *) (srcb + offs);
    device const T * c = (device const T *) (srcc + offs);
    device       T * r = (device       T *) (dstr + offs);

    device const T * f0 = (device const T *) (srcw + (i03%args.nef3[1])*args.nbf3[1] + (i02%args.nef2[1])*args.nbf2[1] + (i01%args.nef1[1])*args.nbf1[1]);

    float sumf = 0.0f;

    // parallel sum
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        T x = a[i00] + b[i00];
        if (NA == 2) {
            x = as_type<T>(as_type<uint4>(x) ^ zargs.zero);
            x = x + c[i00];
        }
        r[i00] = x;
        x = as_type<T>(as_type<uint4>(x) ^ zargs.zero);
        sumf += dot(x, x);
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

    device T * y = (device T *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        y[i00] = (r[i00]*scale)*f0[i00];
    }
}

// hyper-connection read of NemoChonk: MUL_MAT(weights [n], streams [n, N]) + RMS_NORM + MUL in one kernel. The products are
//   the ones of kernel_mul_mv_t_t_short_impl; threads, loops and reductions as kernel_rms_norm_fuse_impl<float4, 2>
static inline float4 hc_read4(device const float * w, device const float * s, int n, uint zero) {
    float4 r;
    for (int j = 0; j < 4; ++j) {
        float res = 0.0f;
        for (int i = 0; i < n; ++i) {
            res += w[i] * s[j*n + i];
        }
        r[j] = res;
    }
    return as_type<float4>(as_type<uint4>(r) ^ zero);
}

kernel void kernel_fused_hc_read_rms_norm_mul_f32_4(
        constant ggml_metal_kargs_fused_hc_read & args,
        device const float  * w,
        device const float  * strm,
        device const float4 * f0,
        device       float4 * dst,
        threadgroup  float  * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    device const float  * s = strm + (int64_t) tgpig.x*args.ne00*args.n;
    device       float4 * y = dst  + (int64_t) tgpig.x*args.ne00_4;

    float  sumf  = 0.0f;
    float4 first = 0.0f;

    for (int i00 = tpitg.x; i00 < args.ne00_4; i00 += ntg.x) {
        const float4 x = hc_read4(w, s + 4*i00*args.n, args.n, args.zero);
        if (i00 == tpitg.x) {
            first = x;
        }
        sumf += dot(x, x);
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

    for (int i00 = tpitg.x; i00 < args.ne00_4; i00 += ntg.x) {
        const float4 x = i00 == tpitg.x ? first : hc_read4(w, s + 4*i00*args.n, args.n, args.zero);
        y[i00] = (x*scale)*f0[i00];
    }
}

typedef decltype(kernel_fused_add_rms_norm_mul_impl<float4, 1>) kernel_fused_add_rms_norm_mul_t;

template [[host_name("kernel_fused_add_rms_norm_mul_f32_4_a1")]] kernel kernel_fused_add_rms_norm_mul_t kernel_fused_add_rms_norm_mul_impl<float4, 1>;
template [[host_name("kernel_fused_add_rms_norm_mul_f32_4_a2")]] kernel kernel_fused_add_rms_norm_mul_t kernel_fused_add_rms_norm_mul_impl<float4, 2>;

// Fused DSV4_HC_POST (nocomb) + RMS_NORM + MUL [+ CAST(F16)] (GGML_METAL_FUSION_HC_POST_NORM[_F16]):
//   Grid: (hc=4, n_tokens, 1). Computes res_new = block_out * post_s + residual in float4 registers,
//   writes res_new once to dstr, and normalizes + scales straight from registers with zero re-read of dstr.
template <typename TY4>
kernel void kernel_fused_hc_post_rms_norm_mul_impl(
        constant ggml_metal_kargs_hc_post_norm & args,
        device const char * srcx,
        device const char * srcr,
        device const char * srcp,
        device const char * srcw,
        device       char * dstr,
        device       char * dsty,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int s  = tgpig.x; // stream 0..3
    const int it = tgpig.y; // token

    float post_s = *(device const float *) (srcp + s * args.nb_p0 + it * args.nb_p1);
    if (args.post_scale != 0.0f) {
        float u = 1.0f / (1.0f + exp(-post_s));
        u = as_type<float>(as_type<uint>(u) ^ args.zero);
        u = args.post_scale * u + args.post_bias;
        post_s = as_type<float>(as_type<uint>(u) ^ args.zero);
    }

    device const float4 * x4  = (device const float4 *) (srcx + it * args.nb_x1);
    device const float4 * r4  = (device const float4 *) (srcr + s * args.nb_r1 + it * args.nb_r2);
    device       float4 * dr4 = (device       float4 *) (dstr + s * args.nb_dr1 + it * args.nb_dr2);
    device const float4 * w4  = (device const float4 *) (srcw + (s % args.ne_w1) * args.nb_w1);
    device       TY4    * y4  = (device       TY4    *) (dsty + s * args.nb_y1 + it * args.nb_y2);

    float4 reg_v[2];
    float sumf = 0.0f;
    int k = 0;
    for (int i00 = tpitg.x; i00 < args.n_embd_4; i00 += ntg.x, ++k) {
        float4 v = x4[i00] * post_s + r4[i00];
        dr4[i00] = v;
        v = as_type<float4>(as_type<uint4>(v) ^ args.zero);
        if (k < 2) {
            reg_v[k] = v;
        }
        sumf += dot(v, v);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean  = sumf / args.n_embd;
    const float scale = 1.0f / sqrt(mean + args.eps);

    k = 0;
    for (int i00 = tpitg.x; i00 < args.n_embd_4; i00 += ntg.x, ++k) {
        const float4 v = (k < 2) ? reg_v[k] : dr4[i00];
        y4[i00] = TY4((v * scale) * w4[i00]);
    }
}

typedef decltype(kernel_fused_hc_post_rms_norm_mul_impl<float4>) kernel_fused_hc_post_rms_norm_mul_t;
template [[host_name("kernel_fused_hc_post_rms_norm_mul_f32_4")]] kernel kernel_fused_hc_post_rms_norm_mul_t kernel_fused_hc_post_rms_norm_mul_impl<float4>;
template [[host_name("kernel_fused_hc_post_rms_norm_mul_f16_4")]] kernel kernel_fused_hc_post_rms_norm_mul_t kernel_fused_hc_post_rms_norm_mul_impl<half4>;

// Fused RMS_NORM + MUL(w) + SIGMOID(gate) + MUL (GGML_METAL_FUSION_NORM_GATED):
//   Fast zero-barrier single-simdgroup path for head_dim=128 (ne00_4 == 32, ntg.x == 32),
//   general register-resident path for wider rows.
kernel void kernel_rms_norm_mul_sigmoid_mul_f32_4(
        constant ggml_metal_kargs_norm_gated & args,
        device const char * srcx,
        device const char * srcw,
        device const char * srcg,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const float4 * x4 = (device const float4 *) (srcx + i03 * args.nb_x3 + i02 * args.nb_x2 + i01 * args.nb_x1);
    device const float4 * w4 = (device const float4 *) (srcw + (i03 % args.ne_w3) * args.nb_w3 + (i02 % args.ne_w2) * args.nb_w2 + (i01 % args.ne_w1) * args.nb_w1);
    device const float4 * g4 = (device const float4 *) (srcg + (i03 % args.ne_g3) * args.nb_g3 + (i02 % args.ne_g2) * args.nb_g2 + (i01 % args.ne_g1) * args.nb_g1);
    device       float4 * d4 = (device       float4 *) (dst  + i03 * args.nb_d3 + i02 * args.nb_d2 + i01 * args.nb_d1);

    if (ntg.x == 32 && args.ne00_4 == 32) {
        const float4 xv = x4[tiisg];
        const float sumf = simd_sum(dot(xv, xv));
        const float mean = sumf / args.ne00;
        const float scale = 1.0f / sqrt(mean + args.eps);
        float4 tmp = xv * scale;
        tmp = as_type<float4>(as_type<uint4>(tmp) ^ args.zero);
        float4 normed = tmp * w4[tiisg];
        normed = as_type<float4>(as_type<uint4>(normed) ^ args.zero);
        const float4 gv = g4[tiisg];
        float4 sig = 1.0f / (1.0f + exp(-gv));
        sig = as_type<float4>(as_type<uint4>(sig) ^ args.zero);
        d4[tiisg] = normed * sig;
        return;
    }

    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    float4 reg_x[2];
    float sumf = 0.0f;
    int k = 0;
    for (int i00 = tpitg.x; i00 < args.ne00_4; i00 += ntg.x, ++k) {
        const float4 xv = x4[i00];
        if (k < 2) {
            reg_x[k] = xv;
        }
        sumf += dot(xv, xv);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float scale = 1.0f / sqrt(sumf / args.ne00 + args.eps);

    k = 0;
    for (int i00 = tpitg.x; i00 < args.ne00_4; i00 += ntg.x, ++k) {
        const float4 xv = (k < 2) ? reg_x[k] : x4[i00];
        float4 tmp = xv * scale;
        tmp = as_type<float4>(as_type<uint4>(tmp) ^ args.zero);
        float4 normed = tmp * w4[i00];
        normed = as_type<float4>(as_type<uint4>(normed) ^ args.zero);
        const float4 gv = g4[i00];
        float4 sig = 1.0f / (1.0f + exp(-gv));
        sig = as_type<float4>(as_type<uint4>(sig) ^ args.zero);
        d4[i00] = normed * sig;
    }
}

template <typename T0, typename T>
kernel void kernel_l2_norm_impl(
        constant ggml_metal_kargs_l2_norm & args,
        device const char * src0,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i03 = tgpig.z;
    const int i02 = tgpig.y;
    const int i01 = tgpig.x;

    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    device const T0 * x = (device const T0 *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device       T  * y = (device       T  *) (dst  + i03*args.nb3  + i02*args.nb2  + i01*args.nb1);

    float sumf = 0.0f;

    // parallel sum
    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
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

    const float scale = 1.0f/max(sqrt(sumf), args.eps);

    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        y[i00] = x[i00] * scale;
    }
}

typedef decltype(kernel_l2_norm_impl<float, float>) kernel_l2_norm_t;

template [[host_name("kernel_l2_norm_f32_f32")]]   kernel kernel_l2_norm_t kernel_l2_norm_impl<float,  float>;
template [[host_name("kernel_l2_norm_f32_f32_4")]] kernel kernel_l2_norm_t kernel_l2_norm_impl<float4, float4>;

constant bool FC_group_norm_flat [[function_constant(FC_GROUP_NORM + 0)]];

kernel void kernel_group_norm_f32(
        constant ggml_metal_kargs_group_norm & args,
        device const char * src0,
        device       char * dst,
        threadgroup float  * buf [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int64_t ne00 = args.ne00;
    const int64_t ne01 = args.ne01;
    const int64_t ne02 = args.ne02;

    const int64_t ngrp = args.ngrp;

    const int64_t i03 = tgpig.z; // batch index
    const int64_t ig  = tgpig.x; // group index

    const int64_t cpg = (ne02 + ngrp - 1)/ngrp;

    const int64_t c0 =  ig*cpg;
    const int64_t c1 = (c0 + cpg < ne02) ? c0 + cpg : ne02;

    const int64_t npf  = ne00*ne01;      // elements per channel
    const int64_t gs   = npf*(c1 - c0);  // elements in this group

    device const char * x03 = src0 + i03*args.nb03 + c0*args.nb02;
    device       char * y03 = dst  + i03*args.nb3  + c0*args.nb2;

    float tmp = 0.0f; // partial sum for thread in warp

    if (FC_group_norm_flat) {
        device const float * x = (device const float *) x03;
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            tmp += x[e];
        }
    } else {
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            const int64_t i02 = c0 + e/npf;
            const int64_t ir  = e - (i02 - c0)*npf;
            const int64_t i01 = ir/ne00;
            const int64_t i00 = ir - i01*ne00;

            tmp += *(device const float *)(x03 + (i02 - c0)*args.nb02 + i01*args.nb01 + i00*sizeof(float));
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    tmp = simd_sum(tmp);
    if (ntg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            buf[tiisg] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            buf[sgitg] = tmp;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        tmp = buf[tiisg];
        tmp = simd_sum(tmp);
    }

    const float mean = tmp / gs;
    tmp = 0.0f;

    if (FC_group_norm_flat) {
        device const float * x = (device const float *) x03;
        device       float * y = (device       float *) y03;
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            const float xi = x[e] - mean;
            y[e] = xi;
            tmp += xi*xi;
        }
    } else {
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            const int64_t i02 = c0 + e/npf;
            const int64_t ir  = e - (i02 - c0)*npf;
            const int64_t i01 = ir/ne00;
            const int64_t i00 = ir - i01*ne00;

            const float xi = *(device const float *)(x03 + (i02 - c0)*args.nb02 + i01*args.nb01 + i00*sizeof(float)) - mean;

            *(device float *)(y03 + (i02 - c0)*args.nb2 + i01*args.nb1 + i00*sizeof(float)) = xi;

            tmp += xi*xi;
        }
    }

    tmp = simd_sum(tmp);
    if (ntg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            buf[tiisg] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            buf[sgitg] = tmp;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        tmp = buf[tiisg];
        tmp = simd_sum(tmp);
    }

    const float variance = tmp / gs;
    const float scale = 1.0f/sqrt(variance + args.eps);

    if (FC_group_norm_flat) {
        device float * y = (device float *) y03;
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            y[e] *= scale;
        }
    } else {
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            const int64_t i02 = c0 + e/npf;
            const int64_t ir  = e - (i02 - c0)*npf;
            const int64_t i01 = ir/ne00;
            const int64_t i00 = ir - i01*ne00;

            *(device float *)(y03 + (i02 - c0)*args.nb2 + i01*args.nb1 + i00*sizeof(float)) *= scale;
        }
    }
}
