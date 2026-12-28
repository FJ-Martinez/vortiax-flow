#include "common.h"
#include "dequantize.h"
// Q1_0 dot product: dot = d * (2 * Σ(yl[i] where bit=1) - sumy)
inline float block_q_n_dot_y(device const block_q1_0 * qb_curr, float sumy, thread float * yl, int il) {
    device const uint8_t * qs = qb_curr->qs + il / 8;
    const uint8_t b0 = qs[0];
    const uint8_t b1 = qs[1];

    float acc = 0.0f;

    acc += select(0.0f, yl[ 0], bool(b0 & 0x01));
    acc += select(0.0f, yl[ 1], bool(b0 & 0x02));
    acc += select(0.0f, yl[ 2], bool(b0 & 0x04));
    acc += select(0.0f, yl[ 3], bool(b0 & 0x08));
    acc += select(0.0f, yl[ 4], bool(b0 & 0x10));
    acc += select(0.0f, yl[ 5], bool(b0 & 0x20));
    acc += select(0.0f, yl[ 6], bool(b0 & 0x40));
    acc += select(0.0f, yl[ 7], bool(b0 & 0x80));

    acc += select(0.0f, yl[ 8], bool(b1 & 0x01));
    acc += select(0.0f, yl[ 9], bool(b1 & 0x02));
    acc += select(0.0f, yl[10], bool(b1 & 0x04));
    acc += select(0.0f, yl[11], bool(b1 & 0x08));
    acc += select(0.0f, yl[12], bool(b1 & 0x10));
    acc += select(0.0f, yl[13], bool(b1 & 0x20));
    acc += select(0.0f, yl[14], bool(b1 & 0x40));
    acc += select(0.0f, yl[15], bool(b1 & 0x80));

    return qb_curr->d * (2.0f * acc - sumy);
}

// Q2_0 dot: d * (sum_lo(y) + 2*sum_hi(y) - sumy) via per-bit conditional adds
inline float block_q_n_dot_y(device const block_q2_0 * qb_curr, float sumy, thread float * yl, int il) {
    device const uint8_t * qs = qb_curr->qs + (il / 4);
    const uint8_t b0 = qs[0];
    const uint8_t b1 = qs[1];
    const uint8_t b2 = qs[2];
    const uint8_t b3 = qs[3];

    // Accumulate where low bit is set (bits 0,2,4,6 of each byte)
    float acc_lo = 0.0f;
    acc_lo += select(0.0f, yl[ 0], bool(b0 & 0x01));
    acc_lo += select(0.0f, yl[ 1], bool(b0 & 0x04));
    acc_lo += select(0.0f, yl[ 2], bool(b0 & 0x10));
    acc_lo += select(0.0f, yl[ 3], bool(b0 & 0x40));
    acc_lo += select(0.0f, yl[ 4], bool(b1 & 0x01));
    acc_lo += select(0.0f, yl[ 5], bool(b1 & 0x04));
    acc_lo += select(0.0f, yl[ 6], bool(b1 & 0x10));
    acc_lo += select(0.0f, yl[ 7], bool(b1 & 0x40));
    acc_lo += select(0.0f, yl[ 8], bool(b2 & 0x01));
    acc_lo += select(0.0f, yl[ 9], bool(b2 & 0x04));
    acc_lo += select(0.0f, yl[10], bool(b2 & 0x10));
    acc_lo += select(0.0f, yl[11], bool(b2 & 0x40));
    acc_lo += select(0.0f, yl[12], bool(b3 & 0x01));
    acc_lo += select(0.0f, yl[13], bool(b3 & 0x04));
    acc_lo += select(0.0f, yl[14], bool(b3 & 0x10));
    acc_lo += select(0.0f, yl[15], bool(b3 & 0x40));

    // Accumulate where high bit is set (bits 1,3,5,7 of each byte)
    float acc_hi = 0.0f;
    acc_hi += select(0.0f, yl[ 0], bool(b0 & 0x02));
    acc_hi += select(0.0f, yl[ 1], bool(b0 & 0x08));
    acc_hi += select(0.0f, yl[ 2], bool(b0 & 0x20));
    acc_hi += select(0.0f, yl[ 3], bool(b0 & 0x80));
    acc_hi += select(0.0f, yl[ 4], bool(b1 & 0x02));
    acc_hi += select(0.0f, yl[ 5], bool(b1 & 0x08));
    acc_hi += select(0.0f, yl[ 6], bool(b1 & 0x20));
    acc_hi += select(0.0f, yl[ 7], bool(b1 & 0x80));
    acc_hi += select(0.0f, yl[ 8], bool(b2 & 0x02));
    acc_hi += select(0.0f, yl[ 9], bool(b2 & 0x08));
    acc_hi += select(0.0f, yl[10], bool(b2 & 0x20));
    acc_hi += select(0.0f, yl[11], bool(b2 & 0x80));
    acc_hi += select(0.0f, yl[12], bool(b3 & 0x02));
    acc_hi += select(0.0f, yl[13], bool(b3 & 0x08));
    acc_hi += select(0.0f, yl[14], bool(b3 & 0x20));
    acc_hi += select(0.0f, yl[15], bool(b3 & 0x80));

    return qb_curr->d * (acc_lo + 2.0f * acc_hi - sumy);
}

// function for calculate inner product between half a q4_0 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q4 quants begin (0 or QK4_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q4_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 1 + il/2);

    for (int i = 0; i < 8; i += 2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 8] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 9] * (qs[i / 2] & 0xF000);
    }

    return d * (sumy * -8.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

// function for calculate inner product between half a q4_1 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q4 quants begin (0 or QK4_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q4_1 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
    float m = qb_curr->m;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 2 + il/2);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 8] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 9] * (qs[i / 2] & 0xF000);
    }

    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}

// function for calculate inner product between half a q5_0 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q5 quants begin (0 or QK5_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q5_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs =  ((device const uint16_t *)qb_curr + 3 + il/2);
           const uint32_t   qh = *((device const uint32_t *)qb_curr->qh);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * ((qs[i / 2] & 0x000F) | ((qh >> (i+0+il        ) << 4 ) & 0x00010));
        acc[1] += yl[i + 1] * ((qs[i / 2] & 0x0F00) | ((qh >> (i+1+il        ) << 12) & 0x01000));
        acc[2] += yl[i + 8] * ((qs[i / 2] & 0x00F0) | ((qh >> (i+0+il+QK5_0/2) << 8 ) & 0x00100));
        acc[3] += yl[i + 9] * ((qs[i / 2] & 0xF000) | ((qh >> (i+1+il+QK5_0/2) << 16) & 0x10000));
    }

    return d * (sumy * -16.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

// function for calculate inner product between half a q5_1 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q5 quants begin (0 or QK5_1/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q5_1 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
    float m = qb_curr->m;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs =  ((device const uint16_t *)qb_curr + 4 + il/2);
           const uint32_t   qh = *((device const uint32_t *)qb_curr->qh);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * ((qs[i / 2] & 0x000F) | ((qh >> (i+0+il        ) << 4 ) & 0x00010));
        acc[1] += yl[i + 1] * ((qs[i / 2] & 0x0F00) | ((qh >> (i+1+il        ) << 12) & 0x01000));
        acc[2] += yl[i + 8] * ((qs[i / 2] & 0x00F0) | ((qh >> (i+0+il+QK5_0/2) << 8 ) & 0x00100));
        acc[3] += yl[i + 9] * ((qs[i / 2] & 0xF000) | ((qh >> (i+1+il+QK5_0/2) << 16) & 0x10000));
    }

    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}

template<short NR0>
static inline void helper_mv_reduce_and_write(
        device float * dst_f32,
        float sumf[NR0],
        const int r0,
        const int ne01,
        ushort tiisg,
        ushort sgitg,
        threadgroup char * shmem) {
    constexpr short NW = N_SIMDWIDTH;

    threadgroup float * shmem_f32[NR0];

    for (short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *) shmem + NW*row;

        if (sgitg == 0) {
            shmem_f32[row][tiisg] = 0.0f;
        }

        sumf[row] = simd_sum(sumf[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
        float tot = simd_sum(shmem_f32[row][tiisg]);

        if (tiisg == 0 && sgitg == 0) {
            dst_f32[r0 + row] = tot;
        }
    }
}

constant short FC_mul_mv_nsg   [[function_constant(FC_MUL_MV + 0)]];
constant short FC_mul_mv_nxpsg [[function_constant(FC_MUL_MV + 1)]];
constant short FC_mul_mv_ne12  [[function_constant(FC_MUL_MV + 2)]];
constant short FC_mul_mv_r2    [[function_constant(FC_MUL_MV + 3)]];
constant short FC_mul_mv_r3    [[function_constant(FC_MUL_MV + 4)]];
constant bool  FC_mul_mv_split [[function_constant(FC_MUL_MV + 5)]];
// iq3_xxs mat-vec with balanced lanes for rows of 32*k + 16 blocks (GGML_METAL_IQ3XXS_BALANCED): the last 16 blocks of
//   each row go to all 32 lanes instead of half of them. Every row is still summed in the same order, so the result is
//   the same as the original kernel
constant bool  FC_mul_mv_iq3_bal_raw [[function_constant(FC_MUL_MV + 6)]];
constant bool  FC_mul_mv_iq3_bal = is_function_constant_defined(FC_mul_mv_iq3_bal_raw) ? FC_mul_mv_iq3_bal_raw : false;
// kernel_mul_mv_id: false when the graph marks the ids as never -1 (op_params[0] = 1, GGML_METAL_MV_ID_NONEG): no branch
//   for the skipped pairs (upstream 701fd25b3 made the IQ4 family 8-11 % slower with it, docs/gemma4-26b.md)
constant bool  FC_mul_mv_id_neg_raw [[function_constant(FC_MUL_MV + 8)]];
constant bool  FC_mul_mv_id_neg = is_function_constant_defined(FC_mul_mv_id_neg_raw) ? FC_mul_mv_id_neg_raw : true;
constant short FC_shortlist_ksg_raw [[function_constant(FC_MUL_MV + 10)]];
constant short FC_shortlist_ksg = is_function_constant_defined(FC_shortlist_ksg_raw) ? FC_shortlist_ksg_raw : 2;
constant short FC_shortlist_nc_raw  [[function_constant(FC_MUL_MV + 11)]];
constant bool  FC_mul_mv_tg_lut_raw [[function_constant(FC_MUL_MV + 12)]];
constant bool  FC_mul_mv_f16y_raw   [[function_constant(FC_MUL_MV + 13)]];
constant short FC_mul_mv_group_max_c [[function_constant(FC_MUL_MV + 14)]];
constant bool  FC_mul_mv_relu_clamp_sqr [[function_constant(FC_MUL_MV + 15)]];
constant short FC_shortlist_nc  = is_function_constant_defined(FC_shortlist_nc_raw)  ? FC_shortlist_nc_raw  : 1;

template<typename block_q_type, short NR0, typename args_t>
void mul_vec_q_n_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 16;

    const int nb = args.ne00/QK4_0;

    const int r0 = (tgpig.x*NSG + sgitg)*NR0;
  //const int r0 =  tgpig.x*NR0;
    const int r1 =  tgpig.y;
    const int im =  tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q_type * x = (device const block_q_type *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q_type * ax[NR0];
    FOR_UNROLL (int row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q_type *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = {0.f};

    const short ix = (tiisg/(NW/NQ));
    const short il = (tiisg%(NW/NQ))*8;

    //const int ib0 = sgitg*NQ + ix;
    const int ib0 = ix;

    float yl[16]; // src1 vector cache

    //device const float * yb = y + ix*QK4_0 + il;
    device const float * yb = y + ib0*QK4_0 + il;

    // each thread in a SIMD group deals with half a block.
    //for (int ib = ib0; ib < nb; ib += NSG*NQ) {
    for (int ib = ib0; ib < nb; ib += NQ) {
        float sumy[2] = { 0.f, 0.f };

        FOR_UNROLL (short i = 0; i < 8; i += 2) {
            sumy[0]  += yb[i +  0] + yb[i +  1];
            yl[i + 0] = yb[i +  0];
            yl[i + 1] = yb[i +  1]/256.f;

            sumy[1]  += yb[i + 16] + yb[i + 17];
            yl[i + 8] = yb[i + 16]/16.f;
            yl[i + 9] = yb[i + 17]/4096.f;
        }

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy[0] + sumy[1], yl, il);
        }

        yb += QK4_0 * 16;
        //yb += NSG*NQ*QK4_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    //helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);

    for (int row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && r0 + row < args.ne01) {
            dst_f32[r0 + row] = tot;
        }
    }
}

template<int nr0, typename args_t>
void kernel_mul_mv_q1_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK1_0;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q1_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_q1_0 *) ((device char *) src0 + offset0);
    }

    float yl[16];
    float sumf[nr0] = {0.f};

    const short ix = (tiisg/8);
    const short il = (tiisg%8)*16;

    device const float * yb = y + ix*QK1_0 + il;

    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/8) {
        float sumy = 0.f;

        FOR_UNROLL (short i = 0; i < 16; i++) {
            yl[i] = yb[i];
            sumy += yb[i];
        }

        FOR_UNROLL (short row = 0; row < nr0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy, yl, il);
        }

        yb += QK1_0 * (N_SIMDWIDTH/8);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q1_0_f32")]]
kernel void kernel_mul_mv_q1_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q1_0_f32_impl<N_R0_Q1_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q2_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK2_0;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q2_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_q2_0 *) ((device char *) src0 + offset0);
    }

    float yl[16];
    float sumf[nr0] = {0.f};

    // group 64: 4 sub-blocks of 16 weights per Q2_0 block
    const short ix = (tiisg/4);
    const short il = (tiisg%4)*16;

    device const float * yb = y + ix*QK2_0 + il;

    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/4) {
        float sumy = 0.f;

        FOR_UNROLL (short i = 0; i < 16; i++) {
            yl[i] = yb[i];
            sumy += yb[i];
        }

        FOR_UNROLL (short row = 0; row < nr0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy, yl, il);
        }

        yb += QK2_0 * (N_SIMDWIDTH/4);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q2_0_f32")]]
kernel void kernel_mul_mv_q2_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q2_0_f32_impl<N_R0_Q2_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q4_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q4_0, N_R0_Q4_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q4_1_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
     mul_vec_q_n_f32_impl<block_q4_1, N_R0_Q4_1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q5_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q5_0, N_R0_Q5_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q5_1_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q5_1, N_R0_Q5_1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<short NR0, typename args_t>
void kernel_mul_mv_q8_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q8_0 * x = (device const block_q8_0 *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    // each thread in a SIMD group deals with NQ quants at a time
    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

[[host_name("kernel_mul_mv_q8_0_f32")]]
kernel void kernel_mul_mv_q8_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// q8_0 without threadgroup memory or barriers (GGML_METAL_Q8_0_SG=1, audit 2026-11-30 B3): each simdgroup computes its own
//   NR0 rows whole, with the VSG partial sums the VSG simdgroups of kernel_mul_mv_q8_0_f32 compute for one row (the same
//   blocks in the same order), and joins them as helper_mv_reduce_and_write does: the simd_sum of each partial, then the
//   simd_sum of a lane vector holding partial v in lane v and zeros elsewhere. The same values in the same lanes: the same
//   bits. A threadgroup covers NR0*nsg rows (the pipeline's nr0); rows past the end read the last row and are not written
template<short NR0, typename args_t>
void kernel_mul_mv_q8_0_f32_sg_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    constexpr short VSG = N_SG_Q8_0;
    constexpr short NW  = N_SIMDWIDTH;
    constexpr short NQ  = 8;

    const int nb = args.ne00/QK8_0;

    const int r0 = (tgpig.x*FC_mul_mv_nsg + sgitg)*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int rr = min(r0 + row, (int) args.ne01 - 1);
        const uint64_t offset0 = rr*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[VSG][NR0];
    FOR_UNROLL (short v = 0; v < VSG; ++v) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumf[v][row] = 0.f;
        }
    }

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    float yl[NQ];

    FOR_UNROLL (short v = 0; v < VSG; ++v) {
        const int ib0 = v*NQ + ix;

        device const float * yb = y + ib0*QK8_0 + il*NQ;

        for (int ib = ib0; ib < nb; ib += VSG*NQ) {
            for (short i = 0; i < NQ; ++i) {
                yl[i] = yb[i];
            }

            for (short row = 0; row < NR0; row++) {
                device const int8_t * qs = ax[row][ib].qs + il*NQ;

                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NQ; ++i) {
                    sumq += qs[i] * yl[i];
                }

                sumf[v][row] += sumq*ax[row][ib].d;
            }

            yb += VSG*NQ*QK8_0;
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (short row = 0; row < NR0; ++row) {
        float lane = 0.0f;
        FOR_UNROLL (short v = 0; v < VSG; ++v) {
            const float p = simd_sum(sumf[v][row]);
            if (tiisg == v) {
                lane = p;
            }
        }
        const float tot = simd_sum(lane);

        if (tiisg == 0 && r0 + row < args.ne01) {
            dst_f32[r0 + row] = tot;
        }
    }
    (void) shmem;
}

[[host_name("kernel_mul_mv_q8_0_f32_sg")]]
kernel void kernel_mul_mv_q8_0_f32_sg(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_sg_impl<N_R0_Q8_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// mat-vec kernel processing in chunks of float4
// chpb - chunks per quantization block
template<short r1ptg, typename q_t, short chpb, void (*deq_t4)(device const q_t *, short, thread float4 &) >
void kernel_mul_mv_ext_q4_f32_impl(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 4; // chunks per thread

  //const short nxpsg = (32);
    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%FC_mul_mv_ne12;
    const int i13 = i1m/FC_mul_mv_ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const q_t * xq = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;

    device const float4 * y4[r1ptg];

    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4 *) src1;
    }

    float sumf[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb; // current chunk index

    for (int ich = tx; 4*ich < args.ne00; ich += chpt*nxpsg) {
        float4 lx[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            deq_t4(xq, cch, lx[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq  += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                sumf[ir1] += dot(lx[ch], y4[ir1][ch*nxpsg]);
            }
        }

#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4[ir1] += chpt*nxpsg;
        }
    }

    // reduce only the threads in each row
    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
        }
        if (nxpsg >= 16) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  8);
        }
        if (nxpsg >= 8) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  4);
        }
        if (nxpsg >= 4) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  2);
        }
        if (nxpsg >= 2) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  1);
        }

        //sumf[ir1] = simd_sum(sumf[ir1]);
    }

    if (tx == 0) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            device float * dst_f32 = (device float *) dst + (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;

            if (i01 < args.ne01) {
                dst_f32[i01] = sumf[ir1];
            }
        }
    }
}

// mat-vec kernel processing in chunks of float4x4
template<short r1ptg, typename q_t, short chpb, void (*deq_t4x4)(device const q_t *, short, thread float4x4 &) >
void kernel_mul_mv_ext_q4x4_f32_impl(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 1;

  //const short nxpsg = (32);
    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%FC_mul_mv_ne12;
    const int i13 = i1m/FC_mul_mv_ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const q_t * xq = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;

    device const float4x4 * y4x4[r1ptg];

    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4x4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4x4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4x4 *) src1;
    }

    float sumf[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb;

    for (int ich = tx; 16*ich < args.ne00; ich += chpt*nxpsg) {
        float4x4 lx[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            deq_t4x4(xq, cch, lx[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq  += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                sumf[ir1] +=
                    dot(lx[ch][0], y4x4[ir1][ch*nxpsg][0]) +
                    dot(lx[ch][1], y4x4[ir1][ch*nxpsg][1]) +
                    dot(lx[ch][2], y4x4[ir1][ch*nxpsg][2]) +
                    dot(lx[ch][3], y4x4[ir1][ch*nxpsg][3]);

            }
        }

#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4x4[ir1] += chpt*nxpsg;
        }
    }

    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
        }
        if (nxpsg >= 16) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  8);
        }
        if (nxpsg >= 8) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  4);
        }
        if (nxpsg >= 4) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  2);
        }
        if (nxpsg >= 2) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  1);
        }

        //sumf[ir1] = simd_sum(sumf[ir1]);
    }

    if (tx == 0) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            device float * dst_f32 = (device float *) dst + (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;

            if (i01 < args.ne01) {
                dst_f32[i01] = sumf[ir1];
            }
        }
    }
}

// dispatchers needed for compile-time nxpsg
// epb - elements per quantization block
template<short r1ptg, typename q_t, short epb, void (*deq_t4)(device const q_t *, short, thread float4 &)>
kernel void kernel_mul_mv_ext_q4_f32_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q4_f32_impl<r1ptg, q_t, epb/4, deq_t4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

template<short r1ptg, typename q_t, short epb, void (*deq_t4x4)(device const q_t *, short, thread float4x4 &)>
kernel void kernel_mul_mv_ext_q4x4_f32_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q4x4_f32_impl<r1ptg, q_t, epb/16, deq_t4x4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_ext_q4_f32_disp  <2, block_q8_0, 32,  dequantize_q8_0_t4>) mul_mv_ext_q4_f32_t;
typedef decltype(kernel_mul_mv_ext_q4x4_f32_disp<2, block_q4_K, 256, dequantize_q4_K_x16>)    mul_mv_ext_q4x4_f32_t;

template [[host_name("kernel_mul_mv_ext_f32_f32_r1_2")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_3")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_4")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_5")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, float4,       4,  dequantize_f32_t4>;

template [[host_name("kernel_mul_mv_ext_f16_f32_r1_2")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_3")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_4")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_5")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, half4,        4,  dequantize_f16_t4>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, bfloat4,      4,  dequantize_bf16_t4>;
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, bfloat4,      4,  dequantize_bf16_t4>;
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, bfloat4,      4,  dequantize_bf16_t4>;
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, bfloat4,      4,  dequantize_bf16_t4>;
#endif

template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q1_0,   128, dequantize_q1_0_t4>;
template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q1_0,   128, dequantize_q1_0_t4>;
template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q1_0,   128, dequantize_q1_0_t4>;
template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q1_0,   128, dequantize_q1_0_t4>;

template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q2_0,    64, dequantize_q2_0_t4>;
template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q2_0,    64, dequantize_q2_0_t4>;
template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q2_0,    64, dequantize_q2_0_t4>;
template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q2_0,    64, dequantize_q2_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q4_0,   32, dequantize_q4_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q4_1,   32, dequantize_q4_1_t4>;

template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q5_0,   32, dequantize_q5_0_t4>;

template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q5_1,   32, dequantize_q5_1_t4>;

template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q8_0,   32, dequantize_q8_0_t4>;

template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_2")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_3")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_4")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_5")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_mxfp4,  32, dequantize_mxfp4_t4>;

template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_2")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_nvfp4,  64, dequantize_nvfp4_t4>;
template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_3")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_nvfp4,  64, dequantize_nvfp4_t4>;
template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_4")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_nvfp4,  64, dequantize_nvfp4_t4>;
template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_5")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_nvfp4,  64, dequantize_nvfp4_t4>;

template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_2")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_3")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_4")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_5")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_iq4_nl, 32, dequantize_iq4_nl_t4>;

template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q4_K, 256, dequantize_q4_K_x16>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q4_K, 256, dequantize_q4_K_x16>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q4_K, 256, dequantize_q4_K_x16>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q4_K, 256, dequantize_q4_K_x16>;

template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q5_K, 256, dequantize_q5_K_x16>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q5_K, 256, dequantize_q5_K_x16>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q5_K, 256, dequantize_q5_K_x16>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q5_K, 256, dequantize_q5_K_x16>;

template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q6_K, 256, dequantize_q6_K_x16>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q6_K, 256, dequantize_q6_K_x16>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q6_K, 256, dequantize_q6_K_x16>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q6_K, 256, dequantize_q6_K_x16>;

template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q2_K, 256, dequantize_q2_K>;
template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q2_K, 256, dequantize_q2_K>;
template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q2_K, 256, dequantize_q2_K>;
template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q2_K, 256, dequantize_q2_K>;

template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q3_K, 256, dequantize_q3_K>;
template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q3_K, 256, dequantize_q3_K>;
template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q3_K, 256, dequantize_q3_K>;
template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q3_K, 256, dequantize_q3_K>;

template<typename T0, typename T1, short NR0, typename args_t>
void kernel_mul_mv_t_t_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB = 32;
    constexpr short NF = 8;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const T0 * x = (device const T0 *) (src0 + offset0);
    device const T1 * y = (device const T1 *) (src1 + offset1);

    // pointers to src0 rows
    device const T0 * ax [NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const T0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T1 yl[NF];

    device const T1 * yb = y + (ib0*NB + il*NF);

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T0 * xb = ax[row] + (ib*NB + il*NF);

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF; ++i) {
                sumq += xb[i] * yl[i];
            }

            sumf[row] += sumq;
        }

        yb += NSG*NF*NW;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
      //case 1: kernel_mul_mv_t_t_impl<T0, T1, 1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_impl<T0, T1, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 3: kernel_mul_mv_t_t_impl<T0, T1, 3, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 4: kernel_mul_mv_t_t_impl<T0, T1, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    }
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_disp<T0, T1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t<half, half>) mul_mv_t_t;

template [[host_name("kernel_mul_mv_f32_f32")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<float, float>;
template [[host_name("kernel_mul_mv_f16_f32")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32")]]  kernel mul_mv_t_t kernel_mul_mv_t_t<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16")]] kernel mul_mv_t_t kernel_mul_mv_t_t<bfloat, bfloat>;
template [[host_name("kernel_mul_mv_f32_bf16")]]  kernel mul_mv_t_t kernel_mul_mv_t_t<float,  bfloat>;

#endif

template<typename T0, typename T1, short NR0, typename args_t>
void kernel_mul_mv_t_t_4_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    using T04 = typename value_type_4<T0>::type;
    using T14 = typename value_type_4<T1>::type;

    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const T1  * y  = (device const T1  *) (src1 + offset1);
    device const T14 * y4 = (device const T14 *) (src1 + offset1);

    // pointers to src0 rows
    device const T0  * ax [NR0];
    device const T04 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax [row] = (device const T0  *) ((device char *) src0 + offset0);
        ax4[row] = (device const T04 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T14 yl4[NF4];

    device const T14 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T04 * xb4 = ax4[row] + (ib*NB + il*NF)/4;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                sumq += dot(float4(xb4[i]), float4(yl4[i]));
            }

            sumf[row] += sumq;
        }

        yb4 += NSG*NF*NW/4;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_4_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
      //case 1: kernel_mul_mv_t_t_4_impl<T0, T1, 1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_4_impl<T0, T1, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 3: kernel_mul_mv_t_t_4_impl<T0, T1, 3, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 4: kernel_mul_mv_t_t_4_impl<T0, T1, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    };
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t_4(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_4_disp<T0, T1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t_4<half, half>) mul_mv_t_t_4;

template [[host_name("kernel_mul_mv_f32_f32_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<float, float>;
template [[host_name("kernel_mul_mv_f16_f32_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32_4")]]  kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16_4")]] kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<bfloat, bfloat>;
template [[host_name("kernel_mul_mv_f32_bf16_4")]]  kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<float,  bfloat>;
#endif

template<short NR0, typename T1, typename args_t>
void kernel_mul_mv_f8_e4m3_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB = 32;
    constexpr short NF = 8;

    threadgroup float * lut = (threadgroup float *) shmem;
    for (int i = tiisg + sgitg*NW; i < 256; i += NSG*NW) {
        lut[i] = f8_e4m3_to_fp32((uint8_t) i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const T1 * y = (device const T1 *) (src1 + offset1);

    device const uint8_t * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const uint8_t *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short row = 0; row < NR0; row++) {
            device const uint8_t * xb = ax[row] + ib*NB + il*NF;
            device const T1      * yb = y       + ib*NB + il*NF;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF; ++i) {
                sumq += lut[xb[i]] * (float) yb[i];
            }

            sumf[row] += sumq;
        }
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += lut[ax[row][i]] * (float) y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem + 256*sizeof(float));
}

template<typename T1, typename args_t>
void kernel_mul_mv_f8_e4m3_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
        case 2: kernel_mul_mv_f8_e4m3_impl<2, T1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    }
}

template<typename T1>
kernel void kernel_mul_mv_f8_e4m3(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_f8_e4m3_disp<T1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_f8_e4m3<float>) mul_mv_f8_e4m3;

template [[host_name("kernel_mul_mv_f8_e4m3_f32")]]  kernel mul_mv_f8_e4m3 kernel_mul_mv_f8_e4m3<float>;
template [[host_name("kernel_mul_mv_f8_e4m3_f16")]]  kernel mul_mv_f8_e4m3 kernel_mul_mv_f8_e4m3<half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_f8_e4m3_bf16")]] kernel mul_mv_f8_e4m3 kernel_mul_mv_f8_e4m3<bfloat>;
#endif

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_short_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg) {
    const int n0 = args.nr0;
    const int n1 = 32/n0;

    const int r0 = tgpig.x*n0 + tiisg%n0;
    const int r1 = tgpig.y*n1 + tiisg/n0;
    const int im = tgpig.z;

    if (tiisg >= n0*n1 || r0 >= args.ne01 || r1 >= args.ne11) {
        return;
    }

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

    device const T0 * x = (device const T0 *) (src0 + offset0);

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1;

    const uint64_t offset1 = r1*args.nb11 + (i12   )*args.nb12 + (i13   )*args.nb13;

    device const T1 * y = (device const T1 *) (src1 + offset1);

    float res = 0.0f;

    for (int i = 0; i < args.ne00; ++i) {
        res += (float) x[i] * (float) y[i];
    }

    dst_f32[(uint64_t)r1*args.ne0 + r0] = res;
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t_short(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    kernel_mul_mv_t_t_short_impl<T0, T1, constant ggml_metal_kargs_mul_mv &>(
        args,
        src0,
        src1,
        dst,
        tgpig,
        tiisg);
}

typedef decltype(kernel_mul_mv_t_t_short<half, half>) mul_mv_t_t_short_t;

template [[host_name("kernel_mul_mv_f32_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<float, float>;
template [[host_name("kernel_mul_mv_f16_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16_short")]] kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<bfloat, bfloat>;
template [[host_name("kernel_mul_mv_f32_bf16_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<float,  bfloat>;
#endif

template<int nr0, typename args_t>
void kernel_mul_mv_q2_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q2_K * x = (device const block_q2_K *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3
    const short is = (8*ir)/16;// 0 or 1

    device const float * y4 = y + ix * QK_K + 128 * iq + 8 * ir;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+ 8] = y4[i+32]; sumy[1] += yl[i+ 8];
            yl[i+16] = y4[i+64]; sumy[2] += yl[i+16];
            yl[i+24] = y4[i+96]; sumy[3] += yl[i+24];
        }

        device const uint8_t  * sc = (device const uint8_t  *)x[ib].scales + 8*iq + is;
        device const uint16_t * qs = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh = &x[ib].d;

        for (short row = 0; row < nr0; row++) {
            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};
            for (int i = 0; i < 8; i += 2) {
                acc1[0] += yl[i+ 0] * (qs[i/2] & 0x0003);
                acc2[0] += yl[i+ 1] * (qs[i/2] & 0x0300);
                acc1[1] += yl[i+ 8] * (qs[i/2] & 0x000c);
                acc2[1] += yl[i+ 9] * (qs[i/2] & 0x0c00);
                acc1[2] += yl[i+16] * (qs[i/2] & 0x0030);
                acc2[2] += yl[i+17] * (qs[i/2] & 0x3000);
                acc1[3] += yl[i+24] * (qs[i/2] & 0x00c0);
                acc2[3] += yl[i+25] * (qs[i/2] & 0xc000);
            }
            float dall = dh[0];
            float dmin = dh[1] * 1.f/16.f;
            sumf[row] += dall * ((acc1[0] + 1.f/256.f * acc2[0]) * (sc[0] & 0xF) * 1.f/ 1.f +
                                 (acc1[1] + 1.f/256.f * acc2[1]) * (sc[2] & 0xF) * 1.f/ 4.f +
                                 (acc1[2] + 1.f/256.f * acc2[2]) * (sc[4] & 0xF) * 1.f/16.f +
                                 (acc1[3] + 1.f/256.f * acc2[3]) * (sc[6] & 0xF) * 1.f/64.f) -
                         dmin * (sumy[0] * (sc[0] & 0xF0) + sumy[1] * (sc[2] & 0xF0) + sumy[2] * (sc[4] & 0xF0) + sumy[3] * (sc[6] & 0xF0));

            qs += args.nb01/2;
            sc += args.nb01;
            dh += args.nb01/2;
        }

        y4 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_q2_K_f32")]]
kernel void kernel_mul_mv_q2_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q2_K_f32_impl<N_R0_Q2_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q3_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q3_K * x = (device const block_q3_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float yl[32];

    //const uint16_t kmask1 = 0x3030;
    //const uint16_t kmask2 = 0x0f0f;

    const short tid = tiisg/4;
    const short ix  = tiisg%4;
    const short ip  = tid/4;          // 0 or 1
    const short il  = 2*((tid%4)/2);  // 0 or 2
    const short ir  = tid%2;
    const short l0  = 8*ir;

    // One would think that the Metal compiler would figure out that ip and il can only have
    // 4 possible states, and optimize accordingly. Well, no. It needs help, and we do it
    // with these two tales.
    //
    // Possible masks for the high bit
    const ushort4 mm[4] = {{0x0001, 0x0100, 0x0002, 0x0200},  // ip = 0, il = 0
                           {0x0004, 0x0400, 0x0008, 0x0800},  // ip = 0, il = 2
                           {0x0010, 0x1000, 0x0020, 0x2000},  // ip = 1, il = 0
                           {0x0040, 0x4000, 0x0080, 0x8000}}; // ip = 1, il = 2

    // Possible masks for the low 2 bits
    const int4 qm[2] = {{0x0003, 0x0300, 0x000c, 0x0c00}, {0x0030, 0x3000, 0x00c0, 0xc000}};

    const ushort4 hm = mm[2*ip + il/2];

    const short shift = 2*il;

    const float v1 = il == 0 ? 4.f : 64.f;
    const float v2 = 4.f * v1;

    const uint16_t s_shift1 = 4*ip;
    const uint16_t s_shift2 = s_shift1 + il;

    const short q_offset = 32*ip + l0;
    const short y_offset = 128*ip + 32*il + l0;

    device const float * y1 = yy + ix*QK_K + y_offset;

    uint32_t scales32, aux32;
    thread uint16_t * scales16 = (thread uint16_t *)&scales32;
    thread const int8_t * scales = (thread const int8_t *)&scales32;

    float sumf1[nr0] = {0.f};
    float sumf2[nr0] = {0.f};

    for (int i = ix; i < nb; i += 4) {
        for (short l = 0; l < 8; ++l) {
            yl[l+ 0] = y1[l+ 0];
            yl[l+ 8] = y1[l+16];
            yl[l+16] = y1[l+32];
            yl[l+24] = y1[l+48];
        }

        device const uint16_t * q = (device const uint16_t *)(x[i].qs + q_offset);
        device const uint16_t * h = (device const uint16_t *)(x[i].hmask + l0);
        device const uint16_t * a = (device const uint16_t *)(x[i].scales);
        device const half * dh = &x[i].d;

        for (short row = 0; row < nr0; ++row) {
            const float d_all = (float)dh[0];

            scales16[0] = a[4];
            scales16[1] = a[5];
            aux32 = ((scales32 >> s_shift2) << 4) & 0x30303030;
            scales16[0] = a[il+0];
            scales16[1] = a[il+1];
            scales32 = ((scales32 >> s_shift1) & 0x0f0f0f0f) | aux32;

            float s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0;
            for (short l = 0; l < 8; l += 2) {
                const int32_t qs = q[l/2];
                s1 += yl[l+0] * (qs & qm[il/2][0]);
                s2 += yl[l+1] * (qs & qm[il/2][1]);
                s3 += ((h[l/2] & hm[0]) ? 0.f : yl[l+0]) + ((h[l/2] & hm[1]) ? 0.f : yl[l+1]);
                s4 += yl[l+16] * (qs & qm[il/2][2]);
                s5 += yl[l+17] * (qs & qm[il/2][3]);
                s6 += ((h[l/2] & hm[2]) ? 0.f : yl[l+16]) + ((h[l/2] & hm[3]) ? 0.f : yl[l+17]);
            }
            float d1 = d_all * (s1 + 1.f/256.f * s2 - s3*v1);
            float d2 = d_all * (s4 + 1.f/256.f * s5 - s6*v2);
            sumf1[row] += d1 * (scales[0] - 32);
            sumf2[row] += d2 * (scales[2] - 32);

            s1 = s2 = s3 = s4 = s5 = s6 = 0;
            for (short l = 0; l < 8; l += 2) {
                const int32_t qs = q[l/2+8];
                s1 += yl[l+8] * (qs & qm[il/2][0]);
                s2 += yl[l+9] * (qs & qm[il/2][1]);
                s3 += ((h[l/2+8] & hm[0]) ? 0.f : yl[l+8]) + ((h[l/2+8] & hm[1]) ? 0.f : yl[l+9]);
                s4 += yl[l+24] * (qs & qm[il/2][2]);
                s5 += yl[l+25] * (qs & qm[il/2][3]);
                s6 += ((h[l/2+8] & hm[2]) ? 0.f : yl[l+24]) + ((h[l/2+8] & hm[3]) ? 0.f : yl[l+25]);
            }
            d1 = d_all * (s1 + 1.f/256.f * s2 - s3*v1);
            d2 = d_all * (s4 + 1.f/256.f * s5 - s6*v2);
            sumf1[row] += d1 * (scales[1] - 32);
            sumf2[row] += d2 * (scales[3] - 32);

            q  += args.nb01/2;
            h  += args.nb01/2;
            a  += args.nb01/2;
            dh += args.nb01/2;
        }

        y1 += 4 * QK_K;
    }

    for (int row = 0; row < nr0; ++row) {
        const float sumf = (sumf1[row] + 0.25f * sumf2[row]) / (1 << shift);
        sumf1[row] = simd_sum(sumf);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    if (tiisg == 0) {
        for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
            dst_f32[first_row + row] = sumf1[row];
        }
    }
}

[[host_name("kernel_mul_mv_q3_K_f32")]]
kernel void kernel_mul_mv_q3_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q3_K_f32_impl<N_R0_Q3_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q4_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q4_K * x = (device const block_q4_K *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    float yl[16];
    float yh[16];

    float sumf[nr0]={0.f};

    device const float * y4 = y + ix * QK_K + 64 * iq + 8 * ir;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};

        for (short i = 0; i < 8; ++i) {
            yl[i+0] = y4[i+  0]; sumy[0] += yl[i+0];
            yl[i+8] = y4[i+ 32]; sumy[1] += yl[i+8];
            yh[i+0] = y4[i+128]; sumy[2] += yh[i+0];
            yh[i+8] = y4[i+160]; sumy[3] += yh[i+8];
        }

        device const uint16_t * sc = (device const uint16_t *)x[ib].scales + iq;
        device const uint16_t * q1 = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh = &x[ib].d;

        for (short row = 0; row < nr0; row++) {
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

            device const uint16_t * q2 = q1 + 32;

            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};

            FOR_UNROLL (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2*i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2*i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2*i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2*i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2*i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2*i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2*i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2*i + 9] * (q2[i] & 0xF000);
            }

            sumf[row] += dh[0] * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                                  (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                                  (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                                  (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01/2;
            sc += args.nb01/2;
            dh += args.nb01/2;
        }

        y4 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (int64_t)im*args.ne0*args.ne1 + (int64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_q4_K_f32")]]
kernel void kernel_mul_mv_q4_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q4_K_f32_impl<N_R0_Q4_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

// q4_K rows of a single block (ne00 == QK_K; Qwen4's hyper-connection gate, 256 -> 8192; GGML_METAL_Q4K_K1=1). In the general
//   kernel only the 8 lanes with ix = 0 have a block to read and the other 24 idle; here each group of 8 lanes (ig) does what
//   those 8 do for its own nr0 rows: the same loads, products and sums per lane, and per row a simd_sum in which only its
//   group is not zero (an aligned group of 8 lanes, the others adding exact zeros). The same bits as the general kernel
//   (checked bit for bit on the Mac, 8192 and 8200 rows) with a quarter of the simdgroups: the host gives it nr0 = 4*nr0 rows
//   per simdgroup for the dispatch. Instances with 1, 2 (N_R0_Q4_K), 4 and 8 rows per lane group
template<short nr0>
kernel void kernel_mul_mv_q4_K_f32_k1(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short ig = tiisg/8;  // 0...3: the row group (the lanes of block ix in the general kernel)
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = ((r0 * NSG + sgitg) * 4 + ig) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q4_K * x = (device const block_q4_K *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    float yl[16];
    float yh[16];

    float sumf[nr0]={0.f};

    device const float * y4 = y + 64 * iq + 8 * ir;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    if (first_row < args.ne01) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};

        for (short i = 0; i < 8; ++i) {
            yl[i+0] = y4[i+  0]; sumy[0] += yl[i+0];
            yl[i+8] = y4[i+ 32]; sumy[1] += yl[i+8];
            yh[i+0] = y4[i+128]; sumy[2] += yh[i+0];
            yh[i+8] = y4[i+160]; sumy[3] += yh[i+8];
        }

        device const uint16_t * sc = (device const uint16_t *)x[0].scales + iq;
        device const uint16_t * q1 = (device const uint16_t *)x[0].qs + 16 * iq + 4 * ir;
        device const half     * dh = &x[0].d;

        for (short row = 0; row < nr0 && first_row + row < args.ne01; row++) {
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

            device const uint16_t * q2 = q1 + 32;

            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};

            FOR_UNROLL (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2*i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2*i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2*i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2*i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2*i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2*i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2*i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2*i + 9] * (q2[i] & 0xF000);
            }

            sumf[row] += dh[0] * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                                  (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                                  (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                                  (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01/2;
            sc += args.nb01/2;
            dh += args.nb01/2;
        }
    }

    device float * dst_f32 = (device float *) dst + (int64_t)im*args.ne0*args.ne1 + (int64_t)r1*args.ne0;

    const int sg_row = ((r0 * NSG + sgitg) * 4) * nr0;
    for (short g = 0; g < 4; ++g) {
        for (short row = 0; row < nr0; ++row) {
            const float sum_all = simd_sum(ig == g ? sumf[row] : 0.f);
            const int dr = sg_row + g*nr0 + row;
            if (tiisg == 8*g && dr < args.ne0) {
                dst_f32[dr] = sum_all;
            }
        }
    }
}

typedef decltype(kernel_mul_mv_q4_K_f32_k1<1>) kernel_mul_mv_q4_K_k1_t;
template [[host_name("kernel_mul_mv_q4_K_f32_k1")]]   kernel kernel_mul_mv_q4_K_k1_t kernel_mul_mv_q4_K_f32_k1<N_R0_Q4_K>;
template [[host_name("kernel_mul_mv_q4_K_f32_k1r1")]] kernel kernel_mul_mv_q4_K_k1_t kernel_mul_mv_q4_K_f32_k1<1>;
template [[host_name("kernel_mul_mv_q4_K_f32_k1r4")]] kernel kernel_mul_mv_q4_K_k1_t kernel_mul_mv_q4_K_f32_k1<4>;
template [[host_name("kernel_mul_mv_q4_K_f32_k1r8")]] kernel kernel_mul_mv_q4_K_k1_t kernel_mul_mv_q4_K_f32_k1<8>;

template<int nr0, typename args_t>
void kernel_mul_mv_q5_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q5_K * x = (device const block_q5_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0]={0.f};

    float yl[16], yh[16];

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short tid = tiisg/4;
    const short ix  = tiisg%4;
    const short iq  = tid/4;
    const short ir  = tid%4;

    const short l0 = 8*ir;
    const short q_offset = 32*iq + l0;
    const short y_offset = 64*iq + l0;

    const uint8_t hm1 = 1u << (2*iq);
    const uint8_t hm2 = hm1 << 1;
    const uint8_t hm3 = hm1 << 4;
    const uint8_t hm4 = hm2 << 4;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    device const float * y1 = yy + ix*QK_K + y_offset;

    for (int i = ix; i < nb; i += 4) {
        device const uint8_t * q1 = x[i].qs + q_offset;
        device const uint8_t * qh = x[i].qh + l0;
        device const half * dh = &x[i].d;
        device const uint16_t * a = (device const uint16_t *)x[i].scales + iq;

        device const float * y2 = y1 + 128;
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short l = 0; l < 8; ++l) {
            yl[l+0] = y1[l+ 0]; sumy[0] += yl[l+0];
            yl[l+8] = y1[l+32]; sumy[1] += yl[l+8];
            yh[l+0] = y2[l+ 0]; sumy[2] += yh[l+0];
            yh[l+8] = y2[l+32]; sumy[3] += yh[l+8];
        }

        for (short row = 0; row < nr0; ++row) {
            device const uint8_t * q2 = q1 + 64;

            sc16[0] = a[0] & kmask1;
            sc16[1] = a[2] & kmask1;
            sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
            sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);

            float4 acc1 = {0.f};
            float4 acc2 = {0.f};
            FOR_UNROLL (short l = 0; l < 8; ++l) {
                uint8_t h = qh[l];
                acc1[0] += yl[l+0] * (q1[l] & 0x0F);
                acc1[1] += yl[l+8] * (q1[l] & 0xF0);
                acc1[2] += yh[l+0] * (q2[l] & 0x0F);
                acc1[3] += yh[l+8] * (q2[l] & 0xF0);
                acc2[0] += h & hm1 ? yl[l+0] : 0.f;
                acc2[1] += h & hm2 ? yl[l+8] : 0.f;
                acc2[2] += h & hm3 ? yh[l+0] : 0.f;
                acc2[3] += h & hm4 ? yh[l+8] : 0.f;
            }

            sumf[row] += dh[0] * (sc8[0] * (acc1[0]      + 16.f*acc2[0]) +
                                  sc8[1] * (acc1[1]/16.f + 16.f*acc2[1]) +
                                  sc8[4] * (acc1[2]      + 16.f*acc2[2]) +
                                  sc8[5] * (acc1[3]/16.f + 16.f*acc2[3])) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01;
            qh += args.nb01;
            dh += args.nb01/2;
            a  += args.nb01/2;
        }

        y1 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q5_K_f32")]]
kernel void kernel_mul_mv_q5_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q5_K_f32_impl<N_R0_Q5_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

// 1 row per simdgroup (the value before N_R0_Q5_K = 4): A/B on other GPUs with GGML_METAL_Q5K_NR0_1=1 (same results)
[[host_name("kernel_mul_mv_q5_K_f32_nr1")]]
kernel void kernel_mul_mv_q5_K_f32_nr1(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q5_K_f32_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q6_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q6_K * x = (device const block_q6_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0] = { 0.f };

    float yl[16];

    const short tid = tiisg/2;
    const short ix  = tiisg%2;
    const short ip  = tid/8;         // 0 or 1
    const short il  = tid%8;
    const short l0  = 4*il;
    const short is  = 8*ip + l0/16;

    const short y_offset   = 128*ip + l0;
    const short q_offset_l =  64*ip + l0;
    const short q_offset_h =  32*ip + l0;

    for (int i = ix; i < nb; i += 2) {
        device const uint8_t * q1 = x[i].ql + q_offset_l;
        device const uint8_t * q2 = q1 + 32;
        device const uint8_t * qh = x[i].qh + q_offset_h;
        device const int8_t  * sc = x[i].scales + is;
        device const half    * dh = &x[i].d;

        device const float * y = yy + i * QK_K + y_offset;

        for (short l = 0; l < 4; ++l) {
            yl[4*l + 0] = y[l +  0];
            yl[4*l + 1] = y[l + 32];
            yl[4*l + 2] = y[l + 64];
            yl[4*l + 3] = y[l + 96];
        }

        for (short row = 0; row < nr0; ++row) {
            float4 sums = {0.f, 0.f, 0.f, 0.f};

            FOR_UNROLL (short l = 0; l < 4; ++l) {
                sums[0] += yl[4*l + 0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                sums[1] += yl[4*l + 1] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                sums[2] += yl[4*l + 2] * ((int8_t)((q1[l]  >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                sums[3] += yl[4*l + 3] * ((int8_t)((q2[l]  >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
            }

            sumf[row] += dh[0] * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);

            q1 += args.nb01;
            q2 += args.nb01;
            qh += args.nb01;
            sc += args.nb01;
            dh += args.nb01/2;
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_q6_K_f32")]]
kernel void kernel_mul_mv_q6_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_impl<N_R0_Q6_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

// ======================= "True" 2-bit

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_xxs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_xxs * x = (device const block_iq2_xxs *) (src0 + offset0);
    device const float         * y = (device const float         *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint64_t * svalues = (threadgroup uint64_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 256);
    {
        int nval = 4;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2xxs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xxs * xr = x + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            device const uint8_t * aux8 = (device const uint8_t *)q2;
            const uint32_t aux32 = q2[2] | (q2[3] << 16);
            const float d = db * (0.5f + (aux32 >> 28));

            float sum = 0;
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + aux8[l]);
                const uint8_t signs = ssigns[(aux32 >> 7*l) & 127];
                for (short j = 0; j < 8; ++j) {
                    sum += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            sumf[row] += d * sum;

            dh += args.nb01/2;
            q2 += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_xxs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq2_xxs_f32_impl<N_R0_IQ2_XXS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq2_xxs_f32_impl<N_R0_IQ2_XXS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_xxs_f32")]]
kernel void kernel_mul_mv_iq2_xxs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_iq2_xxs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// iq2_xxs with the grid and sign tables read straight from constant memory (GGML_METAL_IQ2XXS_CONST_TABLES=1): no copy to
//   threadgroup memory and no barrier in each threadgroup. Same arithmetic in the same order as the kernel above (same
//   results); on the A20 Pro GPU the 8 routed experts of Qwen3.6-35B go from 125.3 to 119.2 us per layer. The kernel above
//   is left untouched for the GPUs it was measured on
template<int nr0, typename args_t>
void kernel_mul_mv_iq2_xxs_f32_ct_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_xxs * x = (device const block_iq2_xxs *) (src0 + offset0);
    device const float         * y = (device const float         *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xxs * xr = x + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            device const uint8_t * aux8 = (device const uint8_t *)q2;
            const uint32_t aux32 = q2[2] | (q2[3] << 16);
            const float d = db * (0.5f + (aux32 >> 28));

            float sum = 0;
            for (short l = 0; l < 4; ++l) {
                constant uint8_t * grid = (constant uint8_t *)(iq2xxs_grid + aux8[l]);
                const uint8_t signs = ksigns_iq2xs[(aux32 >> 7*l) & 127];
                for (short j = 0; j < 8; ++j) {
                    sum += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            sumf[row] += d * sum;

            dh += args.nb01/2;
            q2 += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_xxs_f32_ct_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq2_xxs_f32_ct_impl<N_R0_IQ2_XXS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq2_xxs_f32_ct_impl<N_R0_IQ2_XXS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_xxs_f32_ct")]]
kernel void kernel_mul_mv_iq2_xxs_f32_ct(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_iq2_xxs_f32_ct_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_xs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_xs * x = (device const block_iq2_xs *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint64_t * svalues = (threadgroup uint64_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 512);
    {
        int nval = 8;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2xs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xs * xr = x + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const uint8_t  * sc = xr->scales + ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const uint8_t ls1 = sc[0] & 0xf;
            const uint8_t ls2 = sc[0] >>  4;
            const float d1 = db * (0.5f + ls1);
            const float d2 = db * (0.5f + ls2);

            float sum1 = 0, sum2 = 0;
            for (short l = 0; l < 2; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + (q2[l] & 511));
                const uint8_t signs = ssigns[(q2[l] >> 9)];
                for (short j = 0; j < 8; ++j) {
                    sum1 += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            for (short l = 2; l < 4; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + (q2[l] & 511));
                const uint8_t signs = ssigns[(q2[l] >> 9)];
                for (short j = 0; j < 8; ++j) {
                    sum2 += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            sumf[row] += d1 * sum1 + d2 * sum2;

            dh += args.nb01/2;
            q2 += args.nb01/2;
            sc += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_xs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq2_xs_f32_impl<N_R0_IQ2_XS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq2_xs_f32_impl<N_R0_IQ2_XS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_xs_f32")]]
kernel void kernel_mul_mv_iq2_xs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_xs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// iq2_xs with the grid and sign tables read straight from constant memory (GGML_METAL_IQ2XS_CONST_TABLES=1), as
//   kernel_mul_mv_iq2_xxs_f32_ct: no copy of 4224 bytes to threadgroup memory and no barrier in each threadgroup. Same
//   arithmetic in the same order as the kernel above, which is left untouched
template<int nr0, typename args_t>
void kernel_mul_mv_iq2_xs_f32_ct_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_xs * x = (device const block_iq2_xs *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xs * xr = x + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const uint8_t  * sc = xr->scales + ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const uint8_t ls1 = sc[0] & 0xf;
            const uint8_t ls2 = sc[0] >>  4;
            const float d1 = db * (0.5f + ls1);
            const float d2 = db * (0.5f + ls2);

            float sum1 = 0, sum2 = 0;
            for (short l = 0; l < 2; ++l) {
                constant uint8_t * grid = (constant uint8_t *)(iq2xs_grid + (q2[l] & 511));
                const uint8_t signs = ksigns_iq2xs[(q2[l] >> 9)];
                for (short j = 0; j < 8; ++j) {
                    sum1 += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            for (short l = 2; l < 4; ++l) {
                constant uint8_t * grid = (constant uint8_t *)(iq2xs_grid + (q2[l] & 511));
                const uint8_t signs = ksigns_iq2xs[(q2[l] >> 9)];
                for (short j = 0; j < 8; ++j) {
                    sum2 += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            sumf[row] += d1 * sum1 + d2 * sum2;

            dh += args.nb01/2;
            q2 += args.nb01/2;
            sc += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_xs_f32_ct_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq2_xs_f32_ct_impl<N_R0_IQ2_XS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq2_xs_f32_ct_impl<N_R0_IQ2_XS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_xs_f32_ct")]]
kernel void kernel_mul_mv_iq2_xs_f32_ct(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_xs_f32_ct_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// FC_mul_mv_split: for nb32 < 32 (nb32 divides 32), 32/nb32 threads share each chunk and each takes a slice of the rows
template<int nr0, typename args_t>
void kernel_mul_mv_iq3_xxs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq3_xxs * x = (device const block_iq3_xxs *) (src0 + offset0);
    device const float         * y = (device const float         *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint32_t * svalues = (threadgroup uint32_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 256);
    {
        int nval = 4;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq3xxs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq3_xxs * xr = x + ibl;
        device const uint8_t  * q3 = xr->qs + 8 * ib;
        device const uint16_t * gas = (device const uint16_t *)(xr->qs + QK_K/4) + 2 * ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const uint32_t aux32 = gas[0] | (gas[1] << 16);
            const float d = db * (0.5f + (aux32 >> 28));

            float2 sum = {0};
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(svalues + q3[2*l+0]);
                const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(svalues + q3[2*l+1]);
                const uint8_t signs = ssigns[(aux32 >> 7*l) & 127];
                for (short j = 0; j < 4; ++j) {
                    sum[0] += yl[8*l + j + 0] * grid1[j] * (signs & kmask_iq2xs[j+0] ? -1.f : 1.f);
                    sum[1] += yl[8*l + j + 4] * grid2[j] * (signs & kmask_iq2xs[j+4] ? -1.f : 1.f);
                }
            }
            sumf[row] += d * (sum[0] + sum[1]);

            dh  += args.nb01/2;
            q3  += args.nb01;
            gas += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.5f;
        }
    }
}

// one block of 32 values of an iq3_xxs row against yl: (scale, sum), as in kernel_mul_mv_iq3_xxs_f32_impl
inline float2 iq3_xxs_block_bal(device const block_iq3_xxs * xr, int ib, thread const float * yl, threadgroup char * shmem) {
    threadgroup const uint32_t * svalues = (threadgroup const uint32_t *) shmem;
    threadgroup const uint8_t  * ssigns  = (threadgroup const uint8_t  *)(shmem + 1024);

    device const uint8_t  * q3  = xr->qs + 8 * ib;
    device const uint16_t * gas = (device const uint16_t *)(xr->qs + QK_K/4) + 2 * ib;
    const float db = xr->d;
    const uint32_t aux32 = gas[0] | (gas[1] << 16);
    const float d = db * (0.5f + (aux32 >> 28));

    float2 sum = {0};
    for (short l = 0; l < 4; ++l) {
        const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(svalues + q3[2*l+0]);
        const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(svalues + q3[2*l+1]);
        const uint8_t signs = ssigns[(aux32 >> 7*l) & 127];
        for (short j = 0; j < 4; ++j) {
            sum[0] += yl[8*l + j + 0] * grid1[j] * (signs & kmask_iq2xs[j+0] ? -1.f : 1.f);
            sum[1] += yl[8*l + j + 4] * grid2[j] * (signs & kmask_iq2xs[j+4] ? -1.f : 1.f);
        }
    }
    return float2(d, sum[0] + sum[1]);
}

inline float2 iq3_xxs_block_row_bal(device const char * x, int row, uint64_t nb01, int ib32, thread const float * yl, threadgroup char * shmem) {
    device const block_iq3_xxs * xr = (device const block_iq3_xxs *)(x + row*nb01) + ib32 / (QK_K / 32);
    return iq3_xxs_block_bal(xr, ib32 % (QK_K / 32), yl, shmem);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq3_xxs_f32_bal(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    // rows of 32*k + 16 blocks: the last 16 blocks go to all the lanes
    const bool bal   = (nb32 % 32) == 16 && (nr0 % 2) == 0;
    const int  nfull = bal ? 32*(nb32/32) : nb32;

    const short ix = tiisg;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const char  * x = src0 + offset0;
    device const float * y = (device const float *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    // tables: byte grid (1024 bytes, whole words as in the original kernel), then the 128 sign bytes
    {
        threadgroup uint32_t * sv = (threadgroup uint32_t *) shmem;
        constant    uint32_t * gw = (constant uint32_t *) iq3xxs_grid;
        const ushort tid = 32*sgitg + tiisg;
        const ushort nth = 32*NSG;
        for (int i = tid; i < 256; i += nth) sv[i] = gw[i];
        threadgroup uint8_t * ss = (threadgroup uint8_t *)(shmem + 1024);
        for (int i = tid; i < 128; i += nth) ss[i] = ksigns_iq2xs[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nfull; ib32 += 32) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        for (short row = 0; row < nr0; row++) {
            const float2 ds = iq3_xxs_block_row_bal(x, row, args.nb01, ib32, yl, shmem);
            sumf[row] += ds[0] * ds[1];
        }

        y4 += 32 * 32;
    }

    if (bal) {
        // block nfull + (lane % 16) of rows [0, nr0/2) (lanes 0-15) or [nr0/2, nr0) (lanes 16-31)
        const int   ib32 = nfull + (tiisg & 15);
        const short rh   = tiisg < 16 ? 0 : nr0/2;

        device const float * yt = y + 32 * ib32;
        for (short i = 0; i < 32; ++i) {
            yl[i] = yt[i];
        }

        float2 ds[nr0/2];
        for (short k = 0; k < nr0/2; ++k) {
            ds[k] = iq3_xxs_block_row_bal(x, rh + k, args.nb01, ib32, yl, shmem);
        }
        for (short k = 0; k < nr0/2; ++k) {
            const float2 dr = simd_shuffle_down(ds[k], 16);
            if (tiisg < 16) {
                sumf[k]         += ds[k][0] * ds[k][1];
                sumf[nr0/2 + k] += dr[0]    * dr[1];
            }
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.5f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq3_xxs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq3_xxs_f32_impl<N_R0_IQ3_XXS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else if (FC_mul_mv_iq3_bal) {
        kernel_mul_mv_iq3_xxs_f32_bal<N_R0_IQ3_XXS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq3_xxs_f32_impl<N_R0_IQ3_XXS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq3_xxs_f32")]]
kernel void kernel_mul_mv_iq3_xxs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_xxs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq3_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq3_s * x = (device const block_iq3_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint32_t * svalues = (threadgroup uint32_t *) shmem;
    {
        int nval = 8;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq3s_grid[pos + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq3_s * xr = x + ibl;
        device const uint8_t * qs = xr->qs + 8 * ib;
        device const uint8_t * qh = xr->qh + ib;
        device const uint8_t * sc = xr->scales + (ib/2);
        device const uint8_t * signs = xr->signs + 4 * ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const float d = db * (1 + 2*((sc[0] >> 4*(ib%2)) & 0xf));

            float2 sum = {0};
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint32_t * table1 = qh[0] & kmask_iq2xs[2*l+0] ? svalues + 256 : svalues;
                const threadgroup uint32_t * table2 = qh[0] & kmask_iq2xs[2*l+1] ? svalues + 256 : svalues;
                const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(table1 + qs[2*l+0]);
                const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(table2 + qs[2*l+1]);
                for (short j = 0; j < 4; ++j) {
                    sum[0] += yl[8*l + j + 0] * grid1[j] * select(1, -1, signs[l] & kmask_iq2xs[j+0]);
                    sum[1] += yl[8*l + j + 4] * grid2[j] * select(1, -1, signs[l] & kmask_iq2xs[j+4]);
                }
            }
            sumf[row] += d * (sum[0] + sum[1]);

            dh    += args.nb01/2;
            qs    += args.nb01;
            qh    += args.nb01;
            sc    += args.nb01;
            signs += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq3_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq3_s_f32_impl<N_R0_IQ3_S_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq3_s_f32_impl<N_R0_IQ3_S, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq3_s_f32")]]
kernel void kernel_mul_mv_iq3_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_s * x = (device const block_iq2_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    //threadgroup uint64_t * svalues = (threadgroup uint64_t *) shmem;
    //{
    //    int nval = 32;
    //    int pos  = (32*sgitg + tiisg)*nval;
    //    for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2s_grid[pos + i];
    //    threadgroup_barrier(mem_flags::mem_threadgroup);
    //}

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_s * xr = x + ibl;
        device const uint8_t * qs = xr->qs + 4 * ib;
        device const uint8_t * qh = xr->qh + ib;
        device const uint8_t * sc = xr->scales + ib;
        device const uint8_t * signs = qs + QK_K/8;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const float d1 = db * (0.5f + (sc[0] & 0xf));
            const float d2 = db * (0.5f + (sc[0] >>  4));

            float2 sum = {0};
            for (short l = 0; l < 2; ++l) {
                //const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(svalues + (qs[l+0] | ((qh[0] << (8-2*l)) & 0x300)));
                //const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(svalues + (qs[l+2] | ((qh[0] << (4-2*l)) & 0x300)));
                constant uint8_t * grid1 = (constant uint8_t *)(iq2s_grid + (qs[l+0] | ((qh[0] << (8-2*l)) & 0x300)));
                constant uint8_t * grid2 = (constant uint8_t *)(iq2s_grid + (qs[l+2] | ((qh[0] << (4-2*l)) & 0x300)));
                for (short j = 0; j < 8; ++j) {
                    sum[0] += yl[8*l + j +  0] * grid1[j] * select(1, -1, signs[l+0] & kmask_iq2xs[j]);
                    sum[1] += yl[8*l + j + 16] * grid2[j] * select(1, -1, signs[l+2] & kmask_iq2xs[j]);
                }
            }
            sumf[row] += d1 * sum[0] + d2 * sum[1];

            dh    += args.nb01/2;
            qs    += args.nb01;
            qh    += args.nb01;
            sc    += args.nb01;
            signs += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq2_s_f32_impl<N_R0_IQ2_S_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq2_s_f32_impl<N_R0_IQ2_S, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_s_f32")]]
kernel void kernel_mul_mv_iq2_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq1_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq1_s * x = (device const block_iq1_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        float sumy = 0;
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
            sumy += yl[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq1_s * xr = x + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint16_t * qh = xr->qh + ib;
        device const half     * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((qh[0] << 8) & 0x700)));
            constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((qh[0] << 5) & 0x700)));
            constant uint8_t * grid3 = (constant uint8_t *)(iq1s_grid_gpu + (qs[2] | ((qh[0] << 2) & 0x700)));
            constant uint8_t * grid4 = (constant uint8_t *)(iq1s_grid_gpu + (qs[3] | ((qh[0] >> 1) & 0x700)));

            float sum = 0;
            for (short j = 0; j < 4; ++j) {
                sum += yl[j+ 0] * (grid1[j] & 0xf) + yl[j+ 4] * (grid1[j] >> 4)
                     + yl[j+ 8] * (grid2[j] & 0xf) + yl[j+12] * (grid2[j] >> 4)
                     + yl[j+16] * (grid3[j] & 0xf) + yl[j+20] * (grid3[j] >> 4)
                     + yl[j+24] * (grid4[j] & 0xf) + yl[j+28] * (grid4[j] >> 4);
            }
            sumf[row] += (float)dh[0] * (sum + sumy * (qh[0] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA)) * (2*((qh[0] >> 12) & 7) + 1);

            dh += args.nb01/2;
            qs += args.nb01;
            qh += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq1_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq1_s_f32_impl<N_R0_IQ1_S_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq1_s_f32_impl<N_R0_IQ1_S, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq1_s_f32")]]
kernel void kernel_mul_mv_iq1_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq1_m_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq1_m * x = (device const block_iq1_m *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    device const float * y4 = y + 32 * ix;

    iq1m_scale_t scale;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        float4 sumy = {0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+ 8] = y4[i+ 8]; sumy[1] += yl[i+ 8];
            yl[i+16] = y4[i+16]; sumy[2] += yl[i+16];
            yl[i+24] = y4[i+24]; sumy[3] += yl[i+24];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq1_m * xr = x + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint8_t  * qh = xr->qh + 2 * ib;
        device const uint16_t * sc = (device const uint16_t *)xr->scales;

        for (short row = row0; row < row1; row++) {
            scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);

            constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((qh[0] << 8) & 0x700)));
            constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((qh[0] << 4) & 0x700)));
            constant uint8_t * grid3 = (constant uint8_t *)(iq1s_grid_gpu + (qs[2] | ((qh[1] << 8) & 0x700)));
            constant uint8_t * grid4 = (constant uint8_t *)(iq1s_grid_gpu + (qs[3] | ((qh[1] << 4) & 0x700)));

            float2 sum = {0.f};
            for (short j = 0; j < 4; ++j) {
                sum[0] += yl[j+ 0] * (grid1[j] & 0xf) + yl[j+ 4] * (grid1[j] >> 4)
                        + yl[j+ 8] * (grid2[j] & 0xf) + yl[j+12] * (grid2[j] >> 4);
                sum[1] += yl[j+16] * (grid3[j] & 0xf) + yl[j+20] * (grid3[j] >> 4)
                        + yl[j+24] * (grid4[j] & 0xf) + yl[j+28] * (grid4[j] >> 4);
            }
            const float delta1 = sumy[0] * (qh[0] & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA) + sumy[1] * (qh[0] & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);
            const float delta2 = sumy[2] * (qh[1] & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA) + sumy[3] * (qh[1] & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);

            sumf[row] += (float)scale.f16 * ((sum[0] + delta1) * (2*((sc[ib/2] >> (6*(ib%2)+0)) & 7) + 1) +
                                             (sum[1] + delta2) * (2*((sc[ib/2] >> (6*(ib%2)+3)) & 7) + 1));

            sc += args.nb01/2;
            qs += args.nb01;
            qh += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq1_m_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq1_m_f32_impl<N_R0_IQ1_M_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq1_m_f32_impl<N_R0_IQ1_M, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq1_m_f32")]]
kernel void kernel_mul_mv_iq1_m_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_m_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int NR0, typename args_t>
void kernel_mul_mv_iq4_nl_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq4_nl * x = (device const block_iq4_nl *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    const int nb   = args.ne00/QK4_NL;
    const int ns01 = args.nb01/args.nb00;

    const short ix = tiisg/2;  // 0...15
    const short it = tiisg%2;  // 0 or 1

    shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK4_NL + it*8;

    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *)aux32;

    float4 qf1, qf2;

    // [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += 16) {
        device const float4 * y4 = (device const float4 *)yb;
        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        for (short row = 0; row < NR0; row++) {
            device const block_iq4_nl & xb = x[row*ns01 + ib];
            device const uint16_t * q4 = (device const uint16_t *)(xb.qs + 8*it);

            float4 acc1 = {0.f}, acc2 = {0.f};

            aux32[0] = q4[0] | (q4[1] << 16);
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[0] * qf1;
            acc2 += yl[1] * qf2;

            aux32[0] = q4[2] | (q4[3] << 16);
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[2] * qf1;
            acc2 += yl[3] * qf2;

            acc1 += acc2;

            sumf[row] += (float)xb.d * (acc1[0] + acc1[1] + acc1[2] + acc1[3]);
        }

        yb += 16 * QK4_NL;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_iq4_nl_f32")]]
kernel void kernel_mul_mv_iq4_nl_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_nl_f32_impl<N_R0_IQ4_NL, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int NR0, typename args_t>
void kernel_mul_mv_iq4_xs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq4_xs * x = (device const block_iq4_xs *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    const int nb   = args.ne00/QK_K;
    const int ns01 = args.nb01/args.nb00;

    const short ix = tiisg/16;  // 0 or 1
    const short it = tiisg%16;  // 0...15
    const short ib = it/2;
    const short il = it%2;

    shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix * QK_K + ib * 32 + il * 8;

    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *)aux32;

    float4 qf1, qf2;

    // [TAG_MUL_MV_WEIRD]
    for (int ibl = ix; ibl < nb && ibl < ns01; ibl += 2) {
        device const float4 * y4 = (device const float4 *)yb;
        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        for (short row = 0; row < NR0; ++row) {
            device const block_iq4_xs & xb = x[row*ns01 + ibl];
            device const uint32_t * q4 = (device const uint32_t *)(xb.qs + 16*ib + 8*il);

            float4 acc1 = {0.f}, acc2 = {0.f};

            aux32[0] = (q4[0]     ) & 0x0f0f0f0f;
            aux32[1] = (q4[0] >> 4) & 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[0] * qf1;
            acc2 += yl[1] * qf2;

            aux32[0] = (q4[1]     ) & 0x0f0f0f0f;
            aux32[1] = (q4[1] >> 4) & 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[2] * qf1;
            acc2 += yl[3] * qf2;

            acc1 += acc2;

            const int ls = (((xb.scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((xb.scales_h >> 2*ib) & 3) << 4)) - 32;
            sumf[row] += (float)xb.d * ls * (acc1[0] + acc1[1] + acc1[2] + acc1[3]);
        }

        yb += 2 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_iq4_xs_f32")]]
kernel void kernel_mul_mv_iq4_xs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_xs_f32_impl<N_R0_IQ4_XS, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// decode the E2M1 value in the low nibble of n, scaled by 2^-14, without a lookup table: the 3 magnitude bits
// land in the fp16 exponent/mantissa (e=0 gives the 0.5 subnormal). same decode as MLX's fp4_e2m1
static inline half e2m1_dq1(uint32_t n) {
    const half c = as_type<half>(ushort((n & 7) << 9));
    return (n & 8) ? -c : c;
}

// low / high nibbles of the 4 bytes of w, in byte order, scaled by 2^-14
static inline float4 e2m1_lo4(uint32_t w) {
    return float4(e2m1_dq1(w), e2m1_dq1(w >> 8), e2m1_dq1(w >> 16), e2m1_dq1(w >> 24));
}

static inline float4 e2m1_hi4(uint32_t w) {
    return float4(e2m1_dq1(w >> 4), e2m1_dq1(w >> 12), e2m1_dq1(w >> 20), e2m1_dq1(w >> 28));
}

template<int NR0, typename args_t>
void kernel_mul_mv_mxfp4_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_mxfp4 * x = (device const block_mxfp4 *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    const int nb   = args.ne00/QK_MXFP4;
    const int ns01 = args.nb01/args.nb00; // this can be larger than nb for permuted src0 tensors

    const short ix = tiisg/2;  // 0...15
    const short it = tiisg%2;  // 0 or 1

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK_MXFP4 + it*8;

    // note: just the check `ib < nb` is enough, but adding the redundant `&& ib < ns01` check makes the kernel a bit faster
    //       no idea why that is - needs some deeper investigation [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += 16) {
        device const float4 * y4 = (device const float4 *) yb;

        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_mxfp4 & xb = x[row*ns01 + ib];
            device const uint8_t     * q2 = (device const uint8_t *)(xb.qs + 8*it);

            // blocks are 17 bytes, so the 8 quant bytes are only byte aligned: read the aligned words that cover them
            // and funnel-shift. the third word is read only when needed so no word past the block end is touched
            device const uint32_t * pw = (device const uint32_t *)((ulong) q2 & ~3ul);
            const uint sh = ((uint)(ulong) q2 & 3u)*8;
            const uint32_t a = pw[0];
            const uint32_t b = pw[1];
            const uint32_t c = pw[sh ? 2 : 1];
            const uint32_t w0 = (a >> sh) | ((b << 1) << (31 - sh));
            const uint32_t w1 = (b >> sh) | ((c << 1) << (31 - sh));

            float4 acc1 = yl[0]*e2m1_lo4(w0);
            float4 acc2 = yl[1]*e2m1_hi4(w0);
            float4 acc3 = yl[2]*e2m1_lo4(w1);
            float4 acc4 = yl[3]*e2m1_hi4(w1);

            acc1 = (acc1 + acc3) + (acc2 + acc4);

            // 16384 undoes the 2^-14 of the decode
            sumf[row] += (e8m0_to_fp32(xb.e)*16384.0f) * ((acc1[0] + acc1[1]) + (acc1[2] + acc1[3]));
        }

        yb += 16 * QK_MXFP4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_mxfp4_f32")]]
kernel void kernel_mul_mv_mxfp4_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_impl<N_R0_MXFP4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// NVFP4 (64-element blocks: 4 UE4M3 scales, then 32 bytes of E2M1 pairs; a 16-element sub-block is 8 bytes holding elements
//   0-7 in the low nibbles and 8-15 in the high ones). each thread takes half a sub-block per step, one aligned word (blocks are
//   36 bytes, the quants start at byte 4): its 4 bytes hold 4 elements in the low nibbles and the 4 elements 8 further on in the
//   high ones. the E2M1 nibbles go to the bit positions of a half two at a time (magnitude to bits 9-11, sign to bit 15: the
//   half is the value times 2^-14, subnormals included), and the UE4M3 scale shifted by 7 is a half worth the scale times 2^-8
static inline float nvfp4_scale(uint8_t x) {
    // as the CPU decode: sign bit ignored except that 0x7F (NaN) gives 0; 2^22 undoes the 2^-14 and the 2^-8
    return x == 0x7F ? 0.0f : float(as_type<half>(ushort((x & 0x7F) << 7)))*4194304.0f;
}

template<int NR0, typename args_t>
void kernel_mul_mv_nvfp4_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_nvfp4 * x = (device const block_nvfp4 *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    const int nu   = args.ne00/8;           // half sub-blocks per row
    const int ns01 = args.nb01/args.nb00;   // blocks per row (larger than ne00/QK_NVFP4 for permuted src0)

    float sumf[NR0]={0.f};

    for (int u = tiisg; u < nu; u += 32) {
        device const float * yb = y + (u/2)*QK_NVFP4_SUB + 4*(u & 1);
        const float4 ylo = *((device const float4 *) yb);
        const float4 yhi = *((device const float4 *) (yb + 8));

        const int ib = u/8;
        const int iw = u%8;

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_nvfp4 & xb = x[row*ns01 + ib];
            const uint32_t w = ((device const uint32_t *) xb.qs)[iw];

            // lanes: (byte 0, byte 2) and (byte 1, byte 3), low and high nibbles
            const float2 l02 = float2(as_type<half2>(((w & 0x00070007u) << 9) | ((w & 0x00080008u) << 12)));
            const float2 l13 = float2(as_type<half2>(((w & 0x07000700u) << 1) | ((w & 0x08000800u) << 4)));
            const float2 h02 = float2(as_type<half2>(((w & 0x00700070u) << 5) | ((w & 0x00800080u) << 8)));
            const float2 h13 = float2(as_type<half2>(((w & 0x70007000u) >> 3) |  (w & 0x80008000u)));

            const float2 acc = (l02*ylo.xz + l13*ylo.yw) + (h02*yhi.xz + h13*yhi.yw);

            sumf[row] += nvfp4_scale(xb.d[iw/2]) * (acc.x + acc.y);
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_nvfp4_f32")]]
kernel void kernel_mul_mv_nvfp4_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_nvfp4_f32_impl<N_R0_NVFP4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_tq2_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_tq2_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_tq2_0 *) ((device char *) src0 + offset0);
    }

    float sumf[nr0] = {0.f};

    // 8 threads per block, NBLOCK blocks per pass, 2 halves per block per pass
    constexpr short NBLOCK = 4;

    constexpr short NB = N_SIMDWIDTH/NBLOCK; // threads per block

    const short blk = tiisg / NB;    // 0..NBLOCK-1, block handled by this thread
    const short htg = tiisg % NB;    // 0..NB-1, thread within block (0..7)

    // byte and y base offsets within the block (32 elements per thread, 4 per byte)
    device const float4 * yb4 = (device const float4 *)(y + 4*htg + blk*QK_K);

    // hoisted per-byte coefficients (from y) and total y-sum, shared across rows
    // ref: https://github.com/ggml-org/llama.cpp/pull/26980
    float4 coef[4];

    for (int ib = blk; ib < nb; ib += NBLOCK) {
        FOR_UNROLL (short h0 = 0; h0 < 2; ++h0) {
            const float4 y0 = yb4[ 0 + 32*h0];
            const float4 y1 = yb4[ 8 + 32*h0];
            const float4 y2 = yb4[16 + 32*h0];
            const float4 y3 = yb4[24 + 32*h0];

            float sumy = 0.f;
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                coef[j] = float4(
                        y0[j],
                        y1[j] - 4.0f*y0[j],
                        y2[j] - 4.0f*y1[j],
                        y3[j] - 4.0f*y2[j]);

                sumy += (y0[j] + y1[j]) + (y2[j] + y3[j]);
            }

            FOR_UNROLL (short row = 0; row < nr0; ++row) {
                device const block_tq2_0 & xb = ax[row][ib];
                device const uchar * qs = xb.qs + 4*htg + 32*h0;

                float sum = -sumy;
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    // express the 2-bit field shifts (v>>2, v>>4, v>>6) as float floor ops
                    const float v = (float)qs[j];

                    const float f0 = v;
                    const float f1 = floor(v*0.25f);    // v>>2
                    const float f2 = floor(v*0.0625);   // v>>4
                    const float f3 = floor(v*0.015625); // v>>6

                    sum += coef[j][0]*f0 + coef[j][1]*f1 + coef[j][2]*f2 + coef[j][3]*f3;
                }

                sumf[row] += xb.d * sum;
            }
        }

        yb4 += QK_K * NBLOCK / 4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_tq2_0_f32")]]
kernel void kernel_mul_mv_tq2_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_tq2_0_f32_impl<N_R0_TQ2_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

//
// matrix-vector multiplication
//

typedef void (kernel_mul_mv_disp_t)(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg);

typedef void (kernel_mul_mv2_disp_t)(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg);

template<kernel_mul_mv_disp_t disp_fn>
void mmv_fn(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    disp_fn(args, src0, src1, dst, tgpig, tiisg);
}

template<kernel_mul_mv2_disp_t disp_fn>
void mmv_fn(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    disp_fn(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(mmv_fn<kernel_mul_mv_t_t_disp<half, half, ggml_metal_kargs_mul_mv>>) mul_mv_disp_fn_t;

template<mul_mv_disp_fn_t disp_fn>
kernel void kernel_mul_mv_id(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const int iid1 = tgpig.z/args.nei0;
    const int idx  = tgpig.z%args.nei0;

    tgpig.z = 0;

    const int32_t i02 = ((device const int32_t *) (ids + iid1*args.nbi1))[idx];

    const int64_t i11 = idx % args.ne11;
    const int64_t i12 = iid1;

    const int64_t i1 = idx;
    const int64_t i2 = i12;

    device char * dst_cur = dst + (i1*args.ne0 + i2*args.ne1*args.ne0)*sizeof(float);

    if (FC_mul_mv_id_neg && i02 == -1) {
        // every x group targets this same row: one of them clears it whole
        if (tgpig.x != 0) { return; }
        device float * dst_f32 = (device float *) dst_cur;
        const ushort nth = ntg.x*ntg.y*ntg.z;
        for (int i0 = tiitg; i0 < args.ne0; i0 += nth) {
            dst_f32[i0] = 0.0f;
        }
        return;
    }

    device const char * src0_cur = src0s + i02*args.nb02;
    device const char * src1_cur = src1  + i11*args.nb11 + i12*args.nb12;

    ggml_metal_kargs_mul_mv args0 = {
        /*.ne00 =*/ args.ne00,
        /*.ne01 =*/ args.ne01,
        /*.ne02 =*/ 1, // args.ne02,
        /*.nb00 =*/ args.nb00,
        /*.nb01 =*/ args.nb01,
        /*.nb02 =*/ args.nb02,
        /*.nb03 =*/ args.nb02, // args.ne02 == 1
        /*.ne10 =*/ args.ne10,
        /*.ne11 =*/ 1, // args.ne11,
        /*.ne12 =*/ 1, // args.ne12,
        /*.nb10 =*/ args.nb10,
        /*.nb11 =*/ args.nb11,
        /*.nb12 =*/ args.nb12,
        /*.nb13 =*/ args.nb12, // ne12 == 1
        /*.ne0  =*/ args.ne0,
        /*.ne1  =*/ 1, // args.ne1,
        /*.nr0  =*/ args.nr0,
        /*.r2   =*/ 1,
        /*.r3   =*/ 1,
    };

    disp_fn(
        args0,
        /* src0 */ src0_cur,
        /* src1 */ src1_cur,
        /* dst  */ dst_cur,
        shmem,
        tgpig,
        tiitg,
        tiisg,
        sgitg);
}



typedef decltype(kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<float, float>>>) kernel_mul_mv_id_t;

typedef decltype(kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<float, float>>>) kernel_mul_mv_id_4_t;

template [[host_name("kernel_mul_mv_id_f32_f32")]]     kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<float, float>>>;
template [[host_name("kernel_mul_mv_id_f16_f32")]]     kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<half,  float>>>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_id_bf16_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<bfloat, float>>>;
#endif
template [[host_name("kernel_mul_mv_id_f32_f32_4")]]   kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<float, float>>>;
template [[host_name("kernel_mul_mv_id_f16_f32_4")]]   kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<half,  float>>>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_id_bf16_f32_4")]]  kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<bfloat, float>>>;
#endif

template [[host_name("kernel_mul_mv_id_f8_e4m3_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_f8_e4m3_disp<float>>>;
template [[host_name("kernel_mul_mv_id_f8_e4m3_f16")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_f8_e4m3_disp<half>>>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_id_f8_e4m3_bf16")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_f8_e4m3_disp<bfloat>>>;
#endif

template [[host_name("kernel_mul_mv_id_q8_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0>>>;
template [[host_name("kernel_mul_mv_id_q8_0_f32_sg")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q8_0_f32_sg_impl<N_R0_Q8_0>>>;

template [[host_name("kernel_mul_mv_id_q1_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q1_0_f32_impl<N_R0_Q1_0>>>;
template [[host_name("kernel_mul_mv_id_q2_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q2_0_f32_impl<N_R0_Q2_0>>>;
template [[host_name("kernel_mul_mv_id_q4_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q4_0, N_R0_Q4_0>>>;
template [[host_name("kernel_mul_mv_id_q4_1_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q4_1, N_R0_Q4_1>>>;
template [[host_name("kernel_mul_mv_id_q5_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q5_0, N_R0_Q5_0>>>;
template [[host_name("kernel_mul_mv_id_q5_1_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q5_1, N_R0_Q5_1>>>;

template [[host_name("kernel_mul_mv_id_mxfp4_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_mxfp4_f32_impl<N_R0_MXFP4>>>;
template [[host_name("kernel_mul_mv_id_nvfp4_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_nvfp4_f32_impl<N_R0_NVFP4>>>;

template [[host_name("kernel_mul_mv_id_q2_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q2_K_f32_impl   <N_R0_Q2_K>>>;
template [[host_name("kernel_mul_mv_id_q3_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q3_K_f32_impl   <N_R0_Q3_K>>>;
template [[host_name("kernel_mul_mv_id_q4_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q4_K_f32_impl   <N_R0_Q4_K>>>;
template [[host_name("kernel_mul_mv_id_q5_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q5_K_f32_impl   <N_R0_Q5_K>>>;
template [[host_name("kernel_mul_mv_id_q6_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q6_K_f32_impl   <N_R0_Q6_K>>>;
template [[host_name("kernel_mul_mv_id_iq1_s_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq1_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq1_m_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq1_m_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_xxs_f32")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_xxs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_xxs_f32_ct")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_xxs_f32_ct_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_xs_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_xs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_xs_f32_ct")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_xs_f32_ct_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq3_xxs_f32")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq3_xxs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq3_s_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq3_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_s_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq4_nl_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq4_nl_f32_impl <N_R0_IQ4_NL>>>;
template [[host_name("kernel_mul_mv_id_iq4_xs_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq4_xs_f32_impl <N_R0_IQ4_XS>>>;
template [[host_name("kernel_mul_mv_id_tq2_0_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_tq2_0_f32_impl  <N_R0_TQ2_0>>>;

// =================================================================================================
// Two-stage shortlist LM head (LLAMA_HEAD_SHORTLIST=q1_0:1024|q1_0:2048):
//   Stage 1: Zero-barrier XOR-half4 multi-column Q1_0 kernel reading W ONCE across T=1..6 columns
//            (bit-twiddle sign flip on half4 inputs in L1, zero barriers, zero TG mem, th_max=1024).
//   Stage 1.5: 512 strided simdgroups scan dst -> top-K_SG cand_ids + in-place -INFINITY clear.
//   Stage 2: evaluates exact Q5_K dot product on only the M shortlisted rows per column and scatters
//            into the -INFINITY-initialized dst tensor.
// =================================================================================================

template<int NT_COL>
kernel void kernel_head_shortlist_stage1_q1_0_f32(
        constant ggml_metal_kargs_head_shortlist & args,
        device const char * src0_s1,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr int NSG = 4;
    constexpr int NR0 = 4;

    threadgroup ushort4 sh_y[NT_COL][160]; // 512 halfs/col padded 4+1 (eliminates 8-way bank conflict)

    const int tid = (int) sgitg * 32 + (int) tiisg;
    const int first_row = ((int) tgpig.x * NSG + (int) sgitg) * NR0;

    const int ib_local = (int) (tiisg >> 3); // 0..3 blocks per 512-chunk
    const int iq       = (int) (tiisg & 7);  // 0..7 ushort (16 weights) per block
    const int y4_base  = (int) tiisg * 5;    // 4 contiguous half4s + 1 pad per lane

    float sumf[NT_COL][NR0];
    FOR_UNROLL (int t = 0; t < NT_COL; ++t) {
        FOR_UNROLL (int r = 0; r < NR0; ++r) {
            sumf[t][r] = 0.0f;
        }
    }

    const int n_chunks = args.ne00 / 512;
    const int tid_pad  = tid + (tid >> 2);

    for (int ch = 0; ch < n_chunks; ++ch) {
        FOR_UNROLL (int t = 0; t < NT_COL; ++t) {
            device const float4 * y_src = (device const float4 *) (src1 + (uint64_t) t * args.nb11) + ch * 128;
            sh_y[t][tid_pad] = as_type<ushort4>(half4(y_src[tid]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (first_row < args.ne01) {
            const int blk = ch * 4 + ib_local;
            FOR_UNROLL (int r = 0; r < NR0; ++r) {
                const int row = min(first_row + r, args.ne01 - 1);
                device const block_q1_0 * xb = (device const block_q1_0 *) (src0_s1 + (uint64_t) row * args.nb01_s1) + blk;
                const float d = float(xb->d);
                const ushort inv = ~(((device const ushort *) xb->qs)[iq]);
                const ushort4 m0 = (ushort4(inv) << ushort4(15, 14, 13, 12)) & 0x8000u;
                const ushort4 m1 = (ushort4(inv) << ushort4(11, 10,  9,  8)) & 0x8000u;
                const ushort4 m2 = (ushort4(inv) << ushort4( 7,  6,  5,  4)) & 0x8000u;
                const ushort4 m3 = (ushort4(inv) << ushort4( 3,  2,  1,  0)) & 0x8000u;

                FOR_UNROLL (int t = 0; t < NT_COL; ++t) {
                    half4 a = as_type<half4>(sh_y[t][y4_base + 0] ^ m0) +
                              as_type<half4>(sh_y[t][y4_base + 1] ^ m1) +
                              as_type<half4>(sh_y[t][y4_base + 2] ^ m2) +
                              as_type<half4>(sh_y[t][y4_base + 3] ^ m3);
                    const float acc = float(a.x + a.y) + float(a.z + a.w);
                    sumf[t][r] = fma(d, acc, sumf[t][r]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (first_row < args.ne01) {
        FOR_UNROLL (int t = 0; t < NT_COL; ++t) {
            device float * dst_col = (device float *) (dst + (uint64_t) t * args.nb1);
            FOR_UNROLL (int r = 0; r < NR0; ++r) {
                const float tot = simd_sum(sumf[t][r]);
                if (tiisg == 0 && first_row + r < args.ne01) {
                    dst_col[first_row + r] = tot;
                }
            }
        }
    }
}

typedef decltype(kernel_head_shortlist_stage1_q1_0_f32<1>) kernel_head_shortlist_stage1_q1_0_t;
template [[host_name("kernel_head_shortlist_stage1_q1_0_f32_t1")]] kernel kernel_head_shortlist_stage1_q1_0_t kernel_head_shortlist_stage1_q1_0_f32<1>;
template [[host_name("kernel_head_shortlist_stage1_q1_0_f32_t2")]] kernel kernel_head_shortlist_stage1_q1_0_t kernel_head_shortlist_stage1_q1_0_f32<2>;
template [[host_name("kernel_head_shortlist_stage1_q1_0_f32_t3")]] kernel kernel_head_shortlist_stage1_q1_0_t kernel_head_shortlist_stage1_q1_0_f32<3>;
template [[host_name("kernel_head_shortlist_stage1_q1_0_f32_t4")]] kernel kernel_head_shortlist_stage1_q1_0_t kernel_head_shortlist_stage1_q1_0_f32<4>;
template [[host_name("kernel_head_shortlist_stage1_q1_0_f32_t5")]] kernel kernel_head_shortlist_stage1_q1_0_t kernel_head_shortlist_stage1_q1_0_f32<5>;
template [[host_name("kernel_head_shortlist_stage1_q1_0_f32_t6")]] kernel kernel_head_shortlist_stage1_q1_0_t kernel_head_shortlist_stage1_q1_0_f32<6>;

[[host_name("kernel_shortlist_pick_and_clear_f32")]]
kernel void kernel_shortlist_pick_and_clear_f32(
        constant ggml_metal_kargs_head_shortlist & args,
        device       char    * dst,
        device       int32_t * cand_ids,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr int NSG = 4;
    constexpr int N_SG_TOTAL = 512; // 128 TGs x 4 SGs
    const short K_SG = FC_shortlist_ksg;
    const int sg_global = (int) tgpig.x * NSG + (int) sgitg;
    const int col = (int) tgpig.y;
    if (col >= args.ne11) {
        return;
    }

    device float * dst_col = (device float *) (dst + (uint64_t) col * args.nb1);

    float   v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY;
    int32_t i0 = -1,        i1 = -1,        i2 = -1,        i3 = -1;

    // 100% coalesced 32-lane strided scan across the full vocabulary + in-place -INFINITY clear
    for (int r = sg_global * 32 + (int) tiisg; r < args.ne01; r += N_SG_TOTAL * 32) {
        const float val = dst_col[r];
        dst_col[r] = -INFINITY;
        if (K_SG == 1) {
            if (val > v0) { v0 = val; i0 = r; }
        } else if (K_SG == 2) {
            if (val > v1) {
                if (val > v0) { v1 = v0; i1 = i0; v0 = val; i0 = r; }
                else          { v1 = val; i1 = r; }
            }
        } else {
            if (val > v3) {
                if (val > v0)      { v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = val; i0 = r; }
                else if (val > v1) { v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = val; i1 = r; }
                else if (val > v2) { v3 = v2; i3 = i2; v2 = val; i2 = r; }
                else               { v3 = val; i3 = r; }
            }
        }
    }

    device int32_t * cand_out = cand_ids + (uint64_t) col * args.n_cands + (uint64_t) sg_global * K_SG;

    float   cur_v = v0;
    int32_t cur_i = i0;
    short   cur_k = 0;
    for (short p = 0; p < K_SG; ++p) {
        const float mx = simd_max(cur_v);
        const uint32_t bmask = uint32_t(simd_vote::vote_t(simd_ballot(cur_v == mx && cur_i >= 0)));
        const int win_lane = (bmask != 0u) ? (int) ctz(bmask) : 0;
        const int32_t win_row = (bmask != 0u) ? simd_broadcast(cur_i, win_lane) : -1;
        if (tiisg == 0) {
            cand_out[p] = win_row;
        }
        if (p + 1 < K_SG && (int) tiisg == win_lane) {
            ++cur_k;
            if (cur_k == 1)      { cur_v = v1; cur_i = i1; }
            else if (cur_k == 2) { cur_v = v2; cur_i = i2; }
            else if (cur_k == 3) { cur_v = v3; cur_i = i3; }
            else                 { cur_v = -INFINITY; cur_i = -1; }
        }
    }
}

[[host_name("kernel_head_shortlist_stage2_q5_K_f32")]]
kernel void kernel_head_shortlist_stage2_q5_K_f32(
        constant ggml_metal_kargs_head_shortlist & args,
        device const char    * src0_s2,
        device const char    * src1,
        device const int32_t * cand_ids,
        device       char    * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int ci  = (int) tgpig.x * 4 + (int) sgitg;
    const int col = (int) tgpig.y;
    if (ci >= args.n_cands || col >= args.ne11) {
        return;
    }
    const int row = cand_ids[(uint64_t) col * args.n_cands + ci];
    if (row < 0 || row >= args.ne01) {
        return;
    }

    const int nb = args.ne00 / QK_K;
    device const block_q5_K * x  = (device const block_q5_K *) (src0_s2 + (uint64_t) row * args.nb01_s2);
    device const float      * yy = (device const float      *) (src1    + (uint64_t) col * args.nb11);

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short tid = tiisg / 4;
    const short ix  = tiisg % 4;
    const short iq  = tid / 4;
    const short ir  = tid % 4;
    const short l0  = 8 * ir;
    const short q_offset = 32 * iq + l0;
    const short y_offset = 64 * iq + l0;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *) sc16;

    float sumf = 0.0f;
    device const float4 * y1 = (device const float4 *) (yy + ix * QK_K + y_offset);
    const short s1 = 2 * iq;
    const short s2 = s1 + 1;
    const short s3 = s1 + 4;
    const short s4 = s2 + 4;

    for (int i = ix; i < nb; i += 4) {
        const uint2 q1_w = *((device const uint2 *) (x[i].qs + q_offset));
        const uint2 q2_w = *((device const uint2 *) (x[i].qs + q_offset + 64));
        const uint2 qh_w = *((device const uint2 *) (x[i].qh + l0));
        device const half     * dh = &x[i].d;
        device const uint16_t * a  = (device const uint16_t *) x[i].scales + iq;

        device const float4 * y2 = y1 + 32;
        const float4 yl0 = y1[0], yl1 = y1[1];
        const float4 yl2 = y1[8], yl3 = y1[9];
        const float4 yh0 = y2[0], yh1 = y2[1];
        const float4 yh2 = y2[8], yh3 = y2[9];

        const float4 sy0 = yl0 + yl1;
        const float4 sy1 = yl2 + yl3;
        const float4 sy2 = yh0 + yh1;
        const float4 sy3 = yh2 + yh3;
        const float4 sumy = float4(
            (sy0.x + sy0.y) + (sy0.z + sy0.w),
            (sy1.x + sy1.y) + (sy1.z + sy1.w),
            (sy2.x + sy2.y) + (sy2.z + sy2.w),
            (sy3.x + sy3.y) + (sy3.z + sy3.w));

        sc16[0] = a[0] & kmask1;
        sc16[1] = a[2] & kmask1;
        sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
        sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);

        const uint q1_lo0 =  (q1_w.x       & 0x0F0F0F0Fu) | (((qh_w.x >> s1) & 0x01010101u) << 4);
        const uint q1_lo1 =  (q1_w.y       & 0x0F0F0F0Fu) | (((qh_w.y >> s1) & 0x01010101u) << 4);
        const uint q1_hi0 = ((q1_w.x >> 4) & 0x0F0F0F0Fu) | (((qh_w.x >> s2) & 0x01010101u) << 4);
        const uint q1_hi1 = ((q1_w.y >> 4) & 0x0F0F0F0Fu) | (((qh_w.y >> s2) & 0x01010101u) << 4);
        const uint q2_lo0 =  (q2_w.x       & 0x0F0F0F0Fu) | (((qh_w.x >> s3) & 0x01010101u) << 4);
        const uint q2_lo1 =  (q2_w.y       & 0x0F0F0F0Fu) | (((qh_w.y >> s3) & 0x01010101u) << 4);
        const uint q2_hi0 = ((q2_w.x >> 4) & 0x0F0F0F0Fu) | (((qh_w.x >> s4) & 0x01010101u) << 4);
        const uint q2_hi1 = ((q2_w.y >> 4) & 0x0F0F0F0Fu) | (((qh_w.y >> s4) & 0x01010101u) << 4);

        const half4 hl0 = half4(yl0), hl1 = half4(yl1);
        const half4 hl2 = half4(yl2), hl3 = half4(yl3);
        const half4 hh0 = half4(yh0), hh1 = half4(yh1);
        const half4 hh2 = half4(yh2), hh3 = half4(yh3);

        const half4 p0 = fma(hl0, half4(as_type<uchar4>(q1_lo0)), hl1 * half4(as_type<uchar4>(q1_lo1)));
        const half4 p1 = fma(hl2, half4(as_type<uchar4>(q1_hi0)), hl3 * half4(as_type<uchar4>(q1_hi1)));
        const half4 p2 = fma(hh0, half4(as_type<uchar4>(q2_lo0)), hh1 * half4(as_type<uchar4>(q2_lo1)));
        const half4 p3 = fma(hh2, half4(as_type<uchar4>(q2_hi0)), hh3 * half4(as_type<uchar4>(q2_hi1)));

        const float4 f0 = float4(p0), f1 = float4(p1), f2 = float4(p2), f3 = float4(p3);
        const float a0 = (f0.x + f0.y) + (f0.z + f0.w);
        const float a1 = (f1.x + f1.y) + (f1.z + f1.w);
        const float a2 = (f2.x + f2.y) + (f2.z + f2.w);
        const float a3 = (f3.x + f3.y) + (f3.z + f3.w);

        sumf += dh[0] * (sc8[0] * a0 + sc8[1] * a1 + sc8[4] * a2 + sc8[5] * a3) -
                dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

        y1 += QK_K;
    }

    const float tot = simd_sum(sumf);
    if (tiisg == 0) {
        ((device float *) (dst + (uint64_t) col * args.nb1))[row] = tot;
    }
}

// =================================================================================================
// Fast vectorized IQ2/IQ1 MUL_MAT_ID kernels with ntx=8 (zero idle lanes for nb32=24) and
// expert-grouped multi-column execution (GGML_METAL_MMID_GROUP=1 / GGML_METAL_IQ2_FAST=1).
// =================================================================================================

[[host_name("kernel_mul_mv_id_group_map")]]
kernel void kernel_mul_mv_id_group_map(
        constant ggml_metal_kargs_mul_mv_id_group_map & args,
        device const char * ids,
        device       char * grp_buf,
        ushort tiisg[[thread_index_in_simdgroup]]) {
    if (tiisg != 0) {
        return;
    }
    threadgroup ggml_metal_mv_id_group tmp[128];
    int32_t ng = 0;

    for (int32_t tok = 0; tok < args.nei1; ++tok) {
        device const int32_t * row_ids = (device const int32_t *) (ids + (uint64_t) tok * args.nbi1);
        for (int32_t slot = 0; slot < args.nei0; ++slot) {
            const int32_t e = row_ids[slot];
            int32_t found = -1;
            if (e >= 0) {
                for (int32_t g = 0; g < ng; ++g) {
                    if (tmp[g].expert == e && tmp[g].count < FC_mul_mv_group_max_c) {
                        found = g;
                        break;
                    }
                }
            }
            if (found >= 0) {
                const int32_t c = tmp[found].count++;
                tmp[found].idx[c] = (int16_t) slot;
                tmp[found].tok[c] = (int16_t) tok;
            } else {
                tmp[ng].expert = e;
                tmp[ng].count  = 1;
                tmp[ng].idx[0] = (int16_t) slot;
                tmp[ng].tok[0] = (int16_t) tok;
                ++ng;
            }
        }
    }

    *((device int32_t *) grp_buf) = ng;
    device ggml_metal_mv_id_group * out = (device ggml_metal_mv_id_group *) (grp_buf + 16);
    for (int32_t g = 0; g < ng; ++g) {
        out[g] = tmp[g];
    }
}

inline uint iq2_signs(uint s7) {
    return s7 | ((popcount(s7) & 1u) << 7);
}

template<int NC>
inline void iq2_xxs_subblock_dot_tg(
        device const block_iq2_xxs * xr,
        short ib,
        threadgroup const uint64_t * sh_grid,
        threadgroup const float4 * sh_y,
        int y_off,
        int y_stride,
        thread const float (&sumy)[NC],
        thread float (&sumf)[NC]) {
    (void) sumy;
    device const uint16_t * q2 = xr->qs + 4 * ib;
    const uint16_t q2_0 = q2[0];
    const uint16_t q2_1 = q2[1];
    const uint16_t q2_2 = q2[2];
    const uint16_t q2_3 = q2[3];
    const uint32_t aux32 = uint32_t(q2_2) | (uint32_t(q2_3) << 16);
    const float d = float(xr->d) * (0.5f + float(aux32 >> 28));
    const uchar4 aux8 = uchar4(q2_0 & 0xFFu, q2_0 >> 8, q2_1 & 0xFFu, q2_1 >> 8);

    float acc[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) { acc[c] = 0.0f; }

    FOR_UNROLL (short l = 0; l < 4; ++l) {
        const uint2 g_u2 = as_type<uint2>(FC_mul_mv_tg_lut_raw ? sh_grid[aux8[l]] : iq2xxs_grid[aux8[l]]);
        const uint signs = iq2_signs((aux32 >> (7 * l)) & 127u);
        const uint4 s0 = (uint4(signs) << uint4(31, 30, 29, 28)) & 0x80000000u;
        const uint4 s1 = (uint4(signs) << uint4(27, 26, 25, 24)) & 0x80000000u;
        const float4 w0 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.x))) ^ s0);
        const float4 w1 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.y))) ^ s1);
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            threadgroup const float4 * yc = sh_y + c * y_stride + y_off;
            acc[c] += dot(w0, yc[2 * l + 0]) + dot(w1, yc[2 * l + 1]);
        }
    }
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        sumf[c] = fma(d, acc[c], sumf[c]);
    }
}

template<int NC>
inline void iq2_xs_subblock_dot_tg(
        device const block_iq2_xs * xr,
        short ib,
        threadgroup const uint64_t * sh_grid,
        threadgroup const float4 * sh_y,
        int y_off,
        int y_stride,
        thread const float (&sumy)[NC],
        thread float (&sumf)[NC]) {
    (void) sumy;
    device const uint16_t * q2 = xr->qs + 4 * ib;
    const uint8_t sc = xr->scales[ib];
    const float db = float(xr->d);
    const float d1 = db * (0.5f + float(sc & 0x0Fu));
    const float d2 = db * (0.5f + float(sc >> 4));

    float acc1[NC], acc2[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) { acc1[c] = 0.0f; acc2[c] = 0.0f; }

    FOR_UNROLL (short l = 0; l < 2; ++l) {
        const uint16_t ql = q2[l];
        const uint2 g_u2 = as_type<uint2>(FC_mul_mv_tg_lut_raw ? sh_grid[ql & 511u] : iq2xs_grid[ql & 511u]);
        const uint signs = iq2_signs(ql >> 9);
        const uint4 s0 = (uint4(signs) << uint4(31, 30, 29, 28)) & 0x80000000u;
        const uint4 s1 = (uint4(signs) << uint4(27, 26, 25, 24)) & 0x80000000u;
        const float4 w0 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.x))) ^ s0);
        const float4 w1 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.y))) ^ s1);
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            threadgroup const float4 * yc = sh_y + c * y_stride + y_off;
            acc1[c] += dot(w0, yc[2 * l + 0]) + dot(w1, yc[2 * l + 1]);
        }
    }
    FOR_UNROLL (short l = 2; l < 4; ++l) {
        const uint16_t ql = q2[l];
        const uint2 g_u2 = as_type<uint2>(FC_mul_mv_tg_lut_raw ? sh_grid[ql & 511u] : iq2xs_grid[ql & 511u]);
        const uint signs = iq2_signs(ql >> 9);
        const uint4 s0 = (uint4(signs) << uint4(31, 30, 29, 28)) & 0x80000000u;
        const uint4 s1 = (uint4(signs) << uint4(27, 26, 25, 24)) & 0x80000000u;
        const float4 w0 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.x))) ^ s0);
        const float4 w1 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.y))) ^ s1);
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            threadgroup const float4 * yc = sh_y + c * y_stride + y_off;
            acc2[c] += dot(w0, yc[2 * l + 0]) + dot(w1, yc[2 * l + 1]);
        }
    }
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        sumf[c] = fma(d1, acc1[c], fma(d2, acc2[c], sumf[c]));
    }
}

template<int NC>
inline void iq2_s_subblock_dot_tg(
        device const block_iq2_s * xr,
        short ib,
        threadgroup const uint64_t * sh_grid,
        threadgroup const float4 * sh_y,
        int y_off,
        int y_stride,
        thread const float (&sumy)[NC],
        thread float (&sumf)[NC]) {
    (void) sumy;
    device const uint8_t * qs = xr->qs + 4 * ib;
    device const uint8_t * signs_p = qs + QK_K / 8;
    const uint qh = xr->qh[ib];
    const uint8_t sc = xr->scales[ib];
    const float db = float(xr->d);
    const float d1 = db * (0.5f + float(sc & 0x0Fu));
    const float d2 = db * (0.5f + float(sc >> 4));

    float acc1[NC], acc2[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) { acc1[c] = 0.0f; acc2[c] = 0.0f; }

    FOR_UNROLL (short l = 0; l < 2; ++l) {
        const uint idx = qs[l] | ((qh << (8 - 2 * l)) & 0x300u);
        const uint2 g_u2 = as_type<uint2>(FC_mul_mv_tg_lut_raw ? sh_grid[idx] : iq2s_grid[idx]);
        const uint signs = signs_p[l];
        const uint4 s0 = (uint4(signs) << uint4(31, 30, 29, 28)) & 0x80000000u;
        const uint4 s1 = (uint4(signs) << uint4(27, 26, 25, 24)) & 0x80000000u;
        const float4 w0 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.x))) ^ s0);
        const float4 w1 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.y))) ^ s1);
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            threadgroup const float4 * yc = sh_y + c * y_stride + y_off;
            acc1[c] += dot(w0, yc[2 * l + 0]) + dot(w1, yc[2 * l + 1]);
        }
    }
    FOR_UNROLL (short l = 2; l < 4; ++l) {
        const uint idx = qs[l] | ((qh << (8 - 2 * l)) & 0x300u);
        const uint2 g_u2 = as_type<uint2>(FC_mul_mv_tg_lut_raw ? sh_grid[idx] : iq2s_grid[idx]);
        const uint signs = signs_p[l];
        const uint4 s0 = (uint4(signs) << uint4(31, 30, 29, 28)) & 0x80000000u;
        const uint4 s1 = (uint4(signs) << uint4(27, 26, 25, 24)) & 0x80000000u;
        const float4 w0 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.x))) ^ s0);
        const float4 w1 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.y))) ^ s1);
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            threadgroup const float4 * yc = sh_y + c * y_stride + y_off;
            acc2[c] += dot(w0, yc[2 * l + 0]) + dot(w1, yc[2 * l + 1]);
        }
    }
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        sumf[c] = fma(d1, acc1[c], fma(d2, acc2[c], sumf[c]));
    }
}

template<int NC>
inline void iq1_s_subblock_dot_tg(
        device const block_iq1_s * xr,
        short ib,
        threadgroup const uint32_t * sh_grid,
        threadgroup const float4 * sh_y,
        int y_off,
        int y_stride,
        thread const float (&sumy)[NC],
        thread float (&sumf)[NC]) {
    device const uint8_t * qs = xr->qs + 4 * ib;
    const uint16_t qh = xr->qh[ib];
    const float dl = float(xr->d) * float(2 * ((qh >> 12) & 7) + 1);
    const float delta = (qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);

    const uint32_t grids[4] = {
        FC_mul_mv_tg_lut_raw ? sh_grid[qs[0] | ((qh << 8) & 0x700u)] : iq1s_grid_gpu[qs[0] | ((qh << 8) & 0x700u)],
        FC_mul_mv_tg_lut_raw ? sh_grid[qs[1] | ((qh << 5) & 0x700u)] : iq1s_grid_gpu[qs[1] | ((qh << 5) & 0x700u)],
        FC_mul_mv_tg_lut_raw ? sh_grid[qs[2] | ((qh << 2) & 0x700u)] : iq1s_grid_gpu[qs[2] | ((qh << 2) & 0x700u)],
        FC_mul_mv_tg_lut_raw ? sh_grid[qs[3] | ((qh >> 1) & 0x700u)] : iq1s_grid_gpu[qs[3] | ((qh >> 1) & 0x700u)],
    };

    float acc[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) { acc[c] = 0.0f; }

    FOR_UNROLL (short l = 0; l < 4; ++l) {
        const uint32_t g = grids[l];
        const float4 w0 = float4(as_type<uchar4>(g & 0x0F0F0F0Fu));
        const float4 w1 = float4(as_type<uchar4>((g >> 4) & 0x0F0F0F0Fu));
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            threadgroup const float4 * yc = sh_y + c * y_stride + y_off;
            acc[c] += dot(w0, yc[2 * l + 0]) + dot(w1, yc[2 * l + 1]);
        }
    }
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        sumf[c] = fma(dl, fma(delta, sumy[c], acc[c]), sumf[c]);
    }
}

inline void iq2_xxs_subblock_dot_reg1(
        device const block_iq2_xxs * xr,
        short ib,
        threadgroup const uint64_t * sh_grid,
        thread const float4 (&yl)[8],
        float /*sumy*/,
        thread float & sumf) {
    device const uint16_t * q2 = xr->qs + 4 * ib;
    const uint16_t q2_0 = q2[0], q2_1 = q2[1], q2_2 = q2[2], q2_3 = q2[3];
    const uint32_t aux32 = uint32_t(q2_2) | (uint32_t(q2_3) << 16);
    const float d = float(xr->d) * (0.5f + float(aux32 >> 28));
    const uchar4 aux8 = uchar4(q2_0 & 0xFFu, q2_0 >> 8, q2_1 & 0xFFu, q2_1 >> 8);
    float acc = 0.0f;
    FOR_UNROLL (short l = 0; l < 4; ++l) {
        const uint2 g_u2 = as_type<uint2>(FC_mul_mv_tg_lut_raw ? sh_grid[aux8[l]] : iq2xxs_grid[aux8[l]]);
        const uint signs = iq2_signs((aux32 >> (7 * l)) & 127u);
        const uint4 s0 = (uint4(signs) << uint4(31, 30, 29, 28)) & 0x80000000u;
        const uint4 s1 = (uint4(signs) << uint4(27, 26, 25, 24)) & 0x80000000u;
        const float4 w0 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.x))) ^ s0);
        const float4 w1 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.y))) ^ s1);
        acc += dot(w0, yl[2 * l + 0]) + dot(w1, yl[2 * l + 1]);
    }
    sumf = fma(d, acc, sumf);
}

inline void iq2_xs_subblock_dot_reg1(
        device const block_iq2_xs * xr,
        short ib,
        threadgroup const uint64_t * sh_grid,
        thread const float4 (&yl)[8],
        float /*sumy*/,
        thread float & sumf) {
    device const uint16_t * q2 = xr->qs + 4 * ib;
    const uint8_t sc = xr->scales[ib];
    const float db = float(xr->d);
    const float d1 = db * (0.5f + float(sc & 0x0Fu));
    const float d2 = db * (0.5f + float(sc >> 4));
    float acc1 = 0.0f, acc2 = 0.0f;
    FOR_UNROLL (short l = 0; l < 2; ++l) {
        const uint16_t ql = q2[l];
        const uint2 g_u2 = as_type<uint2>(sh_grid[ql & 511u]);
        const uint signs = iq2_signs(ql >> 9);
        const uint4 s0 = (uint4(signs) << uint4(31, 30, 29, 28)) & 0x80000000u;
        const uint4 s1 = (uint4(signs) << uint4(27, 26, 25, 24)) & 0x80000000u;
        const float4 w0 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.x))) ^ s0);
        const float4 w1 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.y))) ^ s1);
        acc1 += dot(w0, yl[2 * l + 0]) + dot(w1, yl[2 * l + 1]);
    }
    FOR_UNROLL (short l = 2; l < 4; ++l) {
        const uint16_t ql = q2[l];
        const uint2 g_u2 = as_type<uint2>(sh_grid[ql & 511u]);
        const uint signs = iq2_signs(ql >> 9);
        const uint4 s0 = (uint4(signs) << uint4(31, 30, 29, 28)) & 0x80000000u;
        const uint4 s1 = (uint4(signs) << uint4(27, 26, 25, 24)) & 0x80000000u;
        const float4 w0 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.x))) ^ s0);
        const float4 w1 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.y))) ^ s1);
        acc2 += dot(w0, yl[2 * l + 0]) + dot(w1, yl[2 * l + 1]);
    }
    sumf = fma(d1, acc1, fma(d2, acc2, sumf));
}

inline void iq2_s_subblock_dot_reg1(
        device const block_iq2_s * xr,
        short ib,
        threadgroup const uint64_t * sh_grid,
        thread const float4 (&yl)[8],
        float /*sumy*/,
        thread float & sumf) {
    device const uint8_t * qs = xr->qs + 4 * ib;
    device const uint8_t * signs_p = qs + QK_K / 8;
    const uint qh = xr->qh[ib];
    const uint8_t sc = xr->scales[ib];
    const float db = float(xr->d);
    const float d1 = db * (0.5f + float(sc & 0x0Fu));
    const float d2 = db * (0.5f + float(sc >> 4));
    float acc1 = 0.0f, acc2 = 0.0f;
    FOR_UNROLL (short l = 0; l < 2; ++l) {
        const uint idx = qs[l] | ((qh << (8 - 2 * l)) & 0x300u);
        const uint2 g_u2 = as_type<uint2>(sh_grid[idx]);
        const uint signs = signs_p[l];
        const uint4 s0 = (uint4(signs) << uint4(31, 30, 29, 28)) & 0x80000000u;
        const uint4 s1 = (uint4(signs) << uint4(27, 26, 25, 24)) & 0x80000000u;
        const float4 w0 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.x))) ^ s0);
        const float4 w1 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.y))) ^ s1);
        acc1 += dot(w0, yl[2 * l + 0]) + dot(w1, yl[2 * l + 1]);
    }
    FOR_UNROLL (short l = 2; l < 4; ++l) {
        const uint idx = qs[l] | ((qh << (8 - 2 * l)) & 0x300u);
        const uint2 g_u2 = as_type<uint2>(sh_grid[idx]);
        const uint signs = signs_p[l];
        const uint4 s0 = (uint4(signs) << uint4(31, 30, 29, 28)) & 0x80000000u;
        const uint4 s1 = (uint4(signs) << uint4(27, 26, 25, 24)) & 0x80000000u;
        const float4 w0 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.x))) ^ s0);
        const float4 w1 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.y))) ^ s1);
        acc2 += dot(w0, yl[2 * l + 0]) + dot(w1, yl[2 * l + 1]);
    }
    sumf = fma(d1, acc1, fma(d2, acc2, sumf));
}

inline void iq1_s_subblock_dot_reg1(
        device const block_iq1_s * xr,
        short ib,
        threadgroup const uint32_t * sh_grid,
        thread const float4 (&yl)[8],
        float sumy,
        thread float & sumf) {
    device const uint8_t * qs = xr->qs + 4 * ib;
    const uint16_t qh = xr->qh[ib];
    const float dl = float(xr->d) * float(2 * ((qh >> 12) & 7) + 1);
    const float delta = (qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
    const uint32_t g0 = FC_mul_mv_tg_lut_raw ? sh_grid[qs[0] | ((qh << 8) & 0x700u)] : iq1s_grid_gpu[qs[0] | ((qh << 8) & 0x700u)];
    const uint32_t g1 = FC_mul_mv_tg_lut_raw ? sh_grid[qs[1] | ((qh << 5) & 0x700u)] : iq1s_grid_gpu[qs[1] | ((qh << 5) & 0x700u)];
    const uint32_t g2 = FC_mul_mv_tg_lut_raw ? sh_grid[qs[2] | ((qh << 2) & 0x700u)] : iq1s_grid_gpu[qs[2] | ((qh << 2) & 0x700u)];
    const uint32_t g3 = FC_mul_mv_tg_lut_raw ? sh_grid[qs[3] | ((qh >> 1) & 0x700u)] : iq1s_grid_gpu[qs[3] | ((qh >> 1) & 0x700u)];
    float acc = 0.0f;
    acc += dot(float4(as_type<uchar4>(g0 & 0x0F0F0F0Fu)), yl[0]) + dot(float4(as_type<uchar4>((g0 >> 4) & 0x0F0F0F0Fu)), yl[1]);
    acc += dot(float4(as_type<uchar4>(g1 & 0x0F0F0F0Fu)), yl[2]) + dot(float4(as_type<uchar4>((g1 >> 4) & 0x0F0F0F0Fu)), yl[3]);
    acc += dot(float4(as_type<uchar4>(g2 & 0x0F0F0F0Fu)), yl[4]) + dot(float4(as_type<uchar4>((g2 >> 4) & 0x0F0F0F0Fu)), yl[5]);
    acc += dot(float4(as_type<uchar4>(g3 & 0x0F0F0F0Fu)), yl[6]) + dot(float4(as_type<uchar4>((g3 >> 4) & 0x0F0F0F0Fu)), yl[7]);
    sumf = fma(dl, fma(delta, sumy, acc), sumf);
}

// half4 variants for GGML_METAL_MMID_F16Y=1 (halves sh_y -> unlocks TG-LUT for iq2_xs at k=4,
// and enables zero-sh_y multi-column register grouping for ffn_moe_down).
template<int NC>
inline void iq2_xxs_subblock_dot_tg_h4(
        device const block_iq2_xxs * xr,
        short ib,
        threadgroup const uint4 * sh_grid_h,
        threadgroup const half4 * sh_y,
        int y_off,
        int y_stride,
        thread const float (&sumy)[NC],
        thread float (&sumf)[NC]) {
    (void) sumy;
    const ushort4 q2_v = ushort4(*(device const packed_ushort4 *) (xr->qs + 4 * ib));
    const uint32_t aux32 = uint32_t(q2_v[2]) | (uint32_t(q2_v[3]) << 16);
    const float d = float(xr->d) * (0.5f + float(aux32 >> 28));
    const uchar4 aux8 = uchar4(q2_v[0] & 0xFFu, q2_v[0] >> 8, q2_v[1] & 0xFFu, q2_v[1] >> 8);

    half4 acc_h[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) { acc_h[c] = half4(0.0h); }

    FOR_UNROLL (short l = 0; l < 4; ++l) {
        const uint signs = iq2_signs((aux32 >> (7 * l)) & 127u);
        const ushort4 s0 = (ushort4(signs) << ushort4(15, 14, 13, 12)) & 0x8000u;
        const ushort4 s1 = (ushort4(signs) << ushort4(11, 10,  9,  8)) & 0x8000u;
        half4 w0, w1;
        if (FC_mul_mv_tg_lut_raw) {
            const uint4 gh = sh_grid_h[aux8[l]];
            w0 = as_type<half4>(as_type<ushort4>(gh.xy) ^ s0);
            w1 = as_type<half4>(as_type<ushort4>(gh.zw) ^ s1);
        } else {
            const uint2 g_u2 = as_type<uint2>(iq2xxs_grid[aux8[l]]);
            w0 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.x))) ^ s0);
            w1 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.y))) ^ s1);
        }
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            threadgroup const half4 * yc = sh_y + c * y_stride + y_off;
            acc_h[c] = fma(w0, yc[2 * l + 0], fma(w1, yc[2 * l + 1], acc_h[c]));
        }
    }
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        const float4 pf = float4(acc_h[c]);
        sumf[c] = fma(d, (pf.x + pf.y) + (pf.z + pf.w), sumf[c]);
    }
}

template<int NC>
inline void iq2_xs_subblock_dot_tg_h4(
        device const block_iq2_xs * xr,
        short ib,
        threadgroup const uint4 * sh_grid_h,
        threadgroup const half4 * sh_y,
        int y_off,
        int y_stride,
        thread const float (&sumy)[NC],
        thread float (&sumf)[NC]) {
    (void) sumy;
    const ushort4 q2_v = ushort4(*(device const packed_ushort4 *) (xr->qs + 4 * ib));
    const uint8_t sc = xr->scales[ib];
    const float db = float(xr->d);
    const float d1 = db * (0.5f + float(sc & 0x0Fu));
    const float d2 = db * (0.5f + float(sc >> 4));

    half4 acc1_h[NC], acc2_h[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) { acc1_h[c] = half4(0.0h); acc2_h[c] = half4(0.0h); }

    FOR_UNROLL (short l = 0; l < 2; ++l) {
        const uint16_t ql = q2_v[l];
        const uint signs = iq2_signs(ql >> 9);
        const ushort4 s0 = (ushort4(signs) << ushort4(15, 14, 13, 12)) & 0x8000u;
        const ushort4 s1 = (ushort4(signs) << ushort4(11, 10,  9,  8)) & 0x8000u;
        half4 w0, w1;
        if (FC_mul_mv_tg_lut_raw) {
            const uint4 gh = sh_grid_h[ql & 511u];
            w0 = as_type<half4>(as_type<ushort4>(gh.xy) ^ s0);
            w1 = as_type<half4>(as_type<ushort4>(gh.zw) ^ s1);
        } else {
            const uint2 g_u2 = as_type<uint2>(iq2xs_grid[ql & 511u]);
            w0 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.x))) ^ s0);
            w1 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.y))) ^ s1);
        }
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            threadgroup const half4 * yc = sh_y + c * y_stride + y_off;
            acc1_h[c] = fma(w0, yc[2 * l + 0], fma(w1, yc[2 * l + 1], acc1_h[c]));
        }
    }
    FOR_UNROLL (short l = 2; l < 4; ++l) {
        const uint16_t ql = q2_v[l];
        const uint signs = iq2_signs(ql >> 9);
        const ushort4 s0 = (ushort4(signs) << ushort4(15, 14, 13, 12)) & 0x8000u;
        const ushort4 s1 = (ushort4(signs) << ushort4(11, 10,  9,  8)) & 0x8000u;
        half4 w0, w1;
        if (FC_mul_mv_tg_lut_raw) {
            const uint4 gh = sh_grid_h[ql & 511u];
            w0 = as_type<half4>(as_type<ushort4>(gh.xy) ^ s0);
            w1 = as_type<half4>(as_type<ushort4>(gh.zw) ^ s1);
        } else {
            const uint2 g_u2 = as_type<uint2>(iq2xs_grid[ql & 511u]);
            w0 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.x))) ^ s0);
            w1 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.y))) ^ s1);
        }
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            threadgroup const half4 * yc = sh_y + c * y_stride + y_off;
            acc2_h[c] = fma(w0, yc[2 * l + 0], fma(w1, yc[2 * l + 1], acc2_h[c]));
        }
    }
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        const float4 p1 = float4(acc1_h[c]);
        const float4 p2 = float4(acc2_h[c]);
        sumf[c] = fma(d1, (p1.x + p1.y) + (p1.z + p1.w), fma(d2, (p2.x + p2.y) + (p2.z + p2.w), sumf[c]));
    }
}

template<int NC>
inline void iq2_s_subblock_dot_tg_h4(
        device const block_iq2_s * xr,
        short ib,
        threadgroup const uint64_t * sh_grid,
        threadgroup const half4 * sh_y,
        int y_off,
        int y_stride,
        thread const float (&sumy)[NC],
        thread float (&sumf)[NC]) {
    (void) sumy;
    const uchar4 q4 = uchar4(*(device const packed_uchar4 *) (xr->qs + 4 * ib));
    const uchar4 sg4 = uchar4(*(device const packed_uchar4 *) (xr->qs + 4 * ib + QK_K / 8));
    const uint qh = xr->qh[ib];
    const uint8_t sc = xr->scales[ib];
    const float db = float(xr->d);
    const float d1 = db * (0.5f + float(sc & 0x0Fu));
    const float d2 = db * (0.5f + float(sc >> 4));

    half4 acc1_h[NC], acc2_h[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) { acc1_h[c] = half4(0.0h); acc2_h[c] = half4(0.0h); }

    FOR_UNROLL (short l = 0; l < 2; ++l) {
        const uint idx = q4[l] | ((qh << (8 - 2 * l)) & 0x300u);
        const uint2 g_u2 = as_type<uint2>(FC_mul_mv_tg_lut_raw ? sh_grid[idx] : iq2s_grid[idx]);
        const uint signs = sg4[l];
        const ushort4 s0 = (ushort4(signs) << ushort4(15, 14, 13, 12)) & 0x8000u;
        const ushort4 s1 = (ushort4(signs) << ushort4(11, 10,  9,  8)) & 0x8000u;
        const half4 w0 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.x))) ^ s0);
        const half4 w1 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.y))) ^ s1);
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            threadgroup const half4 * yc = sh_y + c * y_stride + y_off;
            acc1_h[c] = fma(w0, yc[2 * l + 0], fma(w1, yc[2 * l + 1], acc1_h[c]));
        }
    }
    FOR_UNROLL (short l = 2; l < 4; ++l) {
        const uint idx = q4[l] | ((qh << (8 - 2 * l)) & 0x300u);
        const uint2 g_u2 = as_type<uint2>(FC_mul_mv_tg_lut_raw ? sh_grid[idx] : iq2s_grid[idx]);
        const uint signs = sg4[l];
        const ushort4 s0 = (ushort4(signs) << ushort4(15, 14, 13, 12)) & 0x8000u;
        const ushort4 s1 = (ushort4(signs) << ushort4(11, 10,  9,  8)) & 0x8000u;
        const half4 w0 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.x))) ^ s0);
        const half4 w1 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.y))) ^ s1);
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            threadgroup const half4 * yc = sh_y + c * y_stride + y_off;
            acc2_h[c] = fma(w0, yc[2 * l + 0], fma(w1, yc[2 * l + 1], acc2_h[c]));
        }
    }
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        const float4 p1 = float4(acc1_h[c]);
        const float4 p2 = float4(acc2_h[c]);
        sumf[c] = fma(d1, (p1.x + p1.y) + (p1.z + p1.w), fma(d2, (p2.x + p2.y) + (p2.z + p2.w), sumf[c]));
    }
}

template<int NC>
inline void iq1_s_subblock_dot_tg_h4(
        device const block_iq1_s * xr,
        short ib,
        threadgroup const uint32_t * sh_grid,
        threadgroup const half4 * sh_y,
        int y_off,
        int y_stride,
        thread const float (&sumy)[NC],
        thread float (&sumf)[NC]) {
    const uchar4 q4 = uchar4(*(device const packed_uchar4 *) (xr->qs + 4 * ib));
    const uint16_t qh = xr->qh[ib];
    const float dl = float(xr->d) * float(2 * ((qh >> 12) & 7) + 1);
    const float delta = (qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);

    const uint32_t grids[4] = {
        FC_mul_mv_tg_lut_raw ? sh_grid[q4[0] | ((qh << 8) & 0x700u)] : iq1s_grid_gpu[q4[0] | ((qh << 8) & 0x700u)],
        FC_mul_mv_tg_lut_raw ? sh_grid[q4[1] | ((qh << 5) & 0x700u)] : iq1s_grid_gpu[q4[1] | ((qh << 5) & 0x700u)],
        FC_mul_mv_tg_lut_raw ? sh_grid[q4[2] | ((qh << 2) & 0x700u)] : iq1s_grid_gpu[q4[2] | ((qh << 2) & 0x700u)],
        FC_mul_mv_tg_lut_raw ? sh_grid[q4[3] | ((qh >> 1) & 0x700u)] : iq1s_grid_gpu[q4[3] | ((qh >> 1) & 0x700u)],
    };

    half4 acc_h[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) { acc_h[c] = half4(0.0h); }

    FOR_UNROLL (short l = 0; l < 4; ++l) {
        const uint32_t g = grids[l];
        const half4 w0 = half4(as_type<uchar4>(g & 0x0F0F0F0Fu));
        const half4 w1 = half4(as_type<uchar4>((g >> 4) & 0x0F0F0F0Fu));
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            threadgroup const half4 * yc = sh_y + c * y_stride + y_off;
            acc_h[c] = fma(w0, yc[2 * l + 0], fma(w1, yc[2 * l + 1], acc_h[c]));
        }
    }
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        const float4 pf = float4(acc_h[c]);
        sumf[c] = fma(dl, fma(delta, sumy[c], (pf.x + pf.y) + (pf.z + pf.w)), sumf[c]);
    }
}

// Multi-column register-resident dot for full-width rows (ffn_moe_down, 0 sh_y, 0 extra barriers)
template<int NC>
inline void iq2_xxs_subblock_dot_reg_h4(
        device const block_iq2_xxs * xr,
        short ib,
        threadgroup const uint4 * sh_grid_h,
        thread const half4 (&yl)[NC][8],
        thread const float (&sumy)[NC],
        thread float (&sumf)[NC]) {
    (void) sumy;
    const ushort4 q2_v = ushort4(*(device const packed_ushort4 *) (xr->qs + 4 * ib));
    const uint32_t aux32 = uint32_t(q2_v[2]) | (uint32_t(q2_v[3]) << 16);
    const float d = float(xr->d) * (0.5f + float(aux32 >> 28));
    const uchar4 aux8 = uchar4(q2_v[0] & 0xFFu, q2_v[0] >> 8, q2_v[1] & 0xFFu, q2_v[1] >> 8);
    half4 acc_h[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) { acc_h[c] = half4(0.0h); }
    FOR_UNROLL (short l = 0; l < 4; ++l) {
        const uint signs = iq2_signs((aux32 >> (7 * l)) & 127u);
        const ushort4 s0 = (ushort4(signs) << ushort4(15, 14, 13, 12)) & 0x8000u;
        const ushort4 s1 = (ushort4(signs) << ushort4(11, 10,  9,  8)) & 0x8000u;
        half4 w0, w1;
        if (FC_mul_mv_tg_lut_raw) {
            const uint4 gh = sh_grid_h[aux8[l]];
            w0 = as_type<half4>(as_type<ushort4>(gh.xy) ^ s0);
            w1 = as_type<half4>(as_type<ushort4>(gh.zw) ^ s1);
        } else {
            const uint2 g_u2 = as_type<uint2>(iq2xxs_grid[aux8[l]]);
            w0 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.x))) ^ s0);
            w1 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.y))) ^ s1);
        }
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            acc_h[c] = fma(w0, yl[c][2 * l + 0], fma(w1, yl[c][2 * l + 1], acc_h[c]));
        }
    }
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        const float4 pf = float4(acc_h[c]);
        sumf[c] = fma(d, (pf.x + pf.y) + (pf.z + pf.w), sumf[c]);
    }
}

template<int NC>
inline void iq2_xs_subblock_dot_reg_h4(
        device const block_iq2_xs * xr,
        short ib,
        threadgroup const uint4 * sh_grid_h,
        thread const half4 (&yl)[NC][8],
        thread const float (&sumy)[NC],
        thread float (&sumf)[NC]) {
    (void) sumy;
    const ushort4 q2_v = ushort4(*(device const packed_ushort4 *) (xr->qs + 4 * ib));
    const uint8_t sc = xr->scales[ib];
    const float db = float(xr->d);
    const float d1 = db * (0.5f + float(sc & 0x0Fu));
    const float d2 = db * (0.5f + float(sc >> 4));
    half4 acc1_h[NC], acc2_h[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) { acc1_h[c] = half4(0.0h); acc2_h[c] = half4(0.0h); }
    FOR_UNROLL (short l = 0; l < 2; ++l) {
        const uint16_t ql = q2_v[l];
        const uint signs = iq2_signs(ql >> 9);
        const ushort4 s0 = (ushort4(signs) << ushort4(15, 14, 13, 12)) & 0x8000u;
        const ushort4 s1 = (ushort4(signs) << ushort4(11, 10,  9,  8)) & 0x8000u;
        half4 w0, w1;
        if (FC_mul_mv_tg_lut_raw) {
            const uint4 gh = sh_grid_h[ql & 511u];
            w0 = as_type<half4>(as_type<ushort4>(gh.xy) ^ s0);
            w1 = as_type<half4>(as_type<ushort4>(gh.zw) ^ s1);
        } else {
            const uint2 g_u2 = as_type<uint2>(iq2xs_grid[ql & 511u]);
            w0 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.x))) ^ s0);
            w1 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.y))) ^ s1);
        }
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            acc1_h[c] = fma(w0, yl[c][2 * l + 0], fma(w1, yl[c][2 * l + 1], acc1_h[c]));
        }
    }
    FOR_UNROLL (short l = 2; l < 4; ++l) {
        const uint16_t ql = q2_v[l];
        const uint signs = iq2_signs(ql >> 9);
        const ushort4 s0 = (ushort4(signs) << ushort4(15, 14, 13, 12)) & 0x8000u;
        const ushort4 s1 = (ushort4(signs) << ushort4(11, 10,  9,  8)) & 0x8000u;
        half4 w0, w1;
        if (FC_mul_mv_tg_lut_raw) {
            const uint4 gh = sh_grid_h[ql & 511u];
            w0 = as_type<half4>(as_type<ushort4>(gh.xy) ^ s0);
            w1 = as_type<half4>(as_type<ushort4>(gh.zw) ^ s1);
        } else {
            const uint2 g_u2 = as_type<uint2>(iq2xs_grid[ql & 511u]);
            w0 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.x))) ^ s0);
            w1 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.y))) ^ s1);
        }
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            acc2_h[c] = fma(w0, yl[c][2 * l + 0], fma(w1, yl[c][2 * l + 1], acc2_h[c]));
        }
    }
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        const float4 p1 = float4(acc1_h[c]);
        const float4 p2 = float4(acc2_h[c]);
        sumf[c] = fma(d1, (p1.x + p1.y) + (p1.z + p1.w), fma(d2, (p2.x + p2.y) + (p2.z + p2.w), sumf[c]));
    }
}

template<int NC>
inline void iq2_s_subblock_dot_reg_h4(
        device const block_iq2_s * xr,
        short ib,
        threadgroup const uint64_t * sh_grid,
        thread const half4 (&yl)[NC][8],
        thread const float (&sumy)[NC],
        thread float (&sumf)[NC]) {
    (void) sumy;
    const uchar4 q4 = uchar4(*(device const packed_uchar4 *) (xr->qs + 4 * ib));
    const uchar4 sg4 = uchar4(*(device const packed_uchar4 *) (xr->qs + 4 * ib + QK_K / 8));
    const uint qh = xr->qh[ib];
    const uint8_t sc = xr->scales[ib];
    const float db = float(xr->d);
    const float d1 = db * (0.5f + float(sc & 0x0Fu));
    const float d2 = db * (0.5f + float(sc >> 4));
    half4 acc1_h[NC], acc2_h[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) { acc1_h[c] = half4(0.0h); acc2_h[c] = half4(0.0h); }
    FOR_UNROLL (short l = 0; l < 2; ++l) {
        const uint idx = q4[l] | ((qh << (8 - 2 * l)) & 0x300u);
        const uint2 g_u2 = as_type<uint2>(FC_mul_mv_tg_lut_raw ? sh_grid[idx] : iq2s_grid[idx]);
        const uint signs = sg4[l];
        const ushort4 s0 = (ushort4(signs) << ushort4(15, 14, 13, 12)) & 0x8000u;
        const ushort4 s1 = (ushort4(signs) << ushort4(11, 10,  9,  8)) & 0x8000u;
        const half4 w0 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.x))) ^ s0);
        const half4 w1 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.y))) ^ s1);
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            acc1_h[c] = fma(w0, yl[c][2 * l + 0], fma(w1, yl[c][2 * l + 1], acc1_h[c]));
        }
    }
    FOR_UNROLL (short l = 2; l < 4; ++l) {
        const uint idx = q4[l] | ((qh << (8 - 2 * l)) & 0x300u);
        const uint2 g_u2 = as_type<uint2>(FC_mul_mv_tg_lut_raw ? sh_grid[idx] : iq2s_grid[idx]);
        const uint signs = sg4[l];
        const ushort4 s0 = (ushort4(signs) << ushort4(15, 14, 13, 12)) & 0x8000u;
        const ushort4 s1 = (ushort4(signs) << ushort4(11, 10,  9,  8)) & 0x8000u;
        const half4 w0 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.x))) ^ s0);
        const half4 w1 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.y))) ^ s1);
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            acc2_h[c] = fma(w0, yl[c][2 * l + 0], fma(w1, yl[c][2 * l + 1], acc2_h[c]));
        }
    }
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        const float4 p1 = float4(acc1_h[c]);
        const float4 p2 = float4(acc2_h[c]);
        sumf[c] = fma(d1, (p1.x + p1.y) + (p1.z + p1.w), fma(d2, (p2.x + p2.y) + (p2.z + p2.w), sumf[c]));
    }
}

template<int NC>
inline void iq1_s_subblock_dot_reg_h4(
        device const block_iq1_s * xr,
        short ib,
        threadgroup const uint32_t * sh_grid,
        thread const half4 (&yl)[NC][8],
        thread const float (&sumy)[NC],
        thread float (&sumf)[NC]) {
    const uchar4 q4 = uchar4(*(device const packed_uchar4 *) (xr->qs + 4 * ib));
    const uint16_t qh = xr->qh[ib];
    const float dl = float(xr->d) * float(2 * ((qh >> 12) & 7) + 1);
    const float delta = (qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
    const uint32_t grids[4] = {
        FC_mul_mv_tg_lut_raw ? sh_grid[q4[0] | ((qh << 8) & 0x700u)] : iq1s_grid_gpu[q4[0] | ((qh << 8) & 0x700u)],
        FC_mul_mv_tg_lut_raw ? sh_grid[q4[1] | ((qh << 5) & 0x700u)] : iq1s_grid_gpu[q4[1] | ((qh << 5) & 0x700u)],
        FC_mul_mv_tg_lut_raw ? sh_grid[q4[2] | ((qh << 2) & 0x700u)] : iq1s_grid_gpu[q4[2] | ((qh << 2) & 0x700u)],
        FC_mul_mv_tg_lut_raw ? sh_grid[q4[3] | ((qh >> 1) & 0x700u)] : iq1s_grid_gpu[q4[3] | ((qh >> 1) & 0x700u)],
    };
    half4 acc_h[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) { acc_h[c] = half4(0.0h); }
    FOR_UNROLL (short l = 0; l < 4; ++l) {
        const uint32_t g = grids[l];
        const half4 w0 = half4(as_type<uchar4>(g & 0x0F0F0F0Fu));
        const half4 w1 = half4(as_type<uchar4>((g >> 4) & 0x0F0F0F0Fu));
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            acc_h[c] = fma(w0, yl[c][2 * l + 0], fma(w1, yl[c][2 * l + 1], acc_h[c]));
        }
    }
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        const float4 pf = float4(acc_h[c]);
        sumf[c] = fma(dl, fma(delta, sumy[c], (pf.x + pf.y) + (pf.z + pf.w)), sumf[c]);
    }
}

// FP32 multi-column L1-resident dot for full-width grouped rows when GGML_METAL_MMID_F16Y=0
template<int NC>
inline void iq2_xxs_subblock_dot_reg_f32(
        device const block_iq2_xxs * xr,
        short ib,
        threadgroup const uint64_t * sh_grid,
        device const float4 * const y4[NC],
        thread const float (&sumy)[NC],
        thread float (&sumf)[NC]) {
    (void) sumy;
    device const uint16_t * q2 = xr->qs + 4 * ib;
    const uint16_t q2_0 = q2[0], q2_1 = q2[1], q2_2 = q2[2], q2_3 = q2[3];
    const uint32_t aux32 = uint32_t(q2_2) | (uint32_t(q2_3) << 16);
    const float d = float(xr->d) * (0.5f + float(aux32 >> 28));
    const uchar4 aux8 = uchar4(q2_0 & 0xFFu, q2_0 >> 8, q2_1 & 0xFFu, q2_1 >> 8);
    float acc[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) { acc[c] = 0.0f; }
    FOR_UNROLL (short l = 0; l < 4; ++l) {
        const uint2 g_u2 = as_type<uint2>(FC_mul_mv_tg_lut_raw ? sh_grid[aux8[l]] : iq2xxs_grid[aux8[l]]);
        const uint signs = iq2_signs((aux32 >> (7 * l)) & 127u);
        const uint4 s0 = (uint4(signs) << uint4(31, 30, 29, 28)) & 0x80000000u;
        const uint4 s1 = (uint4(signs) << uint4(27, 26, 25, 24)) & 0x80000000u;
        const float4 w0 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.x))) ^ s0);
        const float4 w1 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.y))) ^ s1);
        FOR_UNROLL (short c = 0; c < NC; ++c) { acc[c] += dot(w0, y4[c][2 * l + 0]) + dot(w1, y4[c][2 * l + 1]); }
    }
    FOR_UNROLL (short c = 0; c < NC; ++c) { sumf[c] = fma(d, acc[c], sumf[c]); }
}

template<int NC>
inline void iq2_xs_subblock_dot_reg_f32(
        device const block_iq2_xs * xr,
        short ib,
        threadgroup const uint64_t * sh_grid,
        device const float4 * const y4[NC],
        thread const float (&sumy)[NC],
        thread float (&sumf)[NC]) {
    (void) sumy;
    device const uint16_t * q2 = xr->qs + 4 * ib;
    const uint8_t sc = xr->scales[ib];
    const float db = float(xr->d);
    const float d1 = db * (0.5f + float(sc & 0x0Fu));
    const float d2 = db * (0.5f + float(sc >> 4));
    float acc1[NC], acc2[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) { acc1[c] = 0.0f; acc2[c] = 0.0f; }
    FOR_UNROLL (short l = 0; l < 2; ++l) {
        const uint16_t ql = q2[l];
        const uint2 g_u2 = as_type<uint2>(FC_mul_mv_tg_lut_raw ? sh_grid[ql & 511u] : iq2xs_grid[ql & 511u]);
        const uint signs = iq2_signs(ql >> 9);
        const uint4 s0 = (uint4(signs) << uint4(31, 30, 29, 28)) & 0x80000000u;
        const uint4 s1 = (uint4(signs) << uint4(27, 26, 25, 24)) & 0x80000000u;
        const float4 w0 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.x))) ^ s0);
        const float4 w1 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.y))) ^ s1);
        FOR_UNROLL (short c = 0; c < NC; ++c) { acc1[c] += dot(w0, y4[c][2 * l + 0]) + dot(w1, y4[c][2 * l + 1]); }
    }
    FOR_UNROLL (short l = 2; l < 4; ++l) {
        const uint16_t ql = q2[l];
        const uint2 g_u2 = as_type<uint2>(FC_mul_mv_tg_lut_raw ? sh_grid[ql & 511u] : iq2xs_grid[ql & 511u]);
        const uint signs = iq2_signs(ql >> 9);
        const uint4 s0 = (uint4(signs) << uint4(31, 30, 29, 28)) & 0x80000000u;
        const uint4 s1 = (uint4(signs) << uint4(27, 26, 25, 24)) & 0x80000000u;
        const float4 w0 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.x))) ^ s0);
        const float4 w1 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.y))) ^ s1);
        FOR_UNROLL (short c = 0; c < NC; ++c) { acc2[c] += dot(w0, y4[c][2 * l + 0]) + dot(w1, y4[c][2 * l + 1]); }
    }
    FOR_UNROLL (short c = 0; c < NC; ++c) { sumf[c] = fma(d1, acc1[c], fma(d2, acc2[c], sumf[c])); }
}

template<int NC>
inline void iq2_s_subblock_dot_reg_f32(
        device const block_iq2_s * xr,
        short ib,
        threadgroup const uint64_t * sh_grid,
        device const float4 * const y4[NC],
        thread const float (&sumy)[NC],
        thread float (&sumf)[NC]) {
    (void) sumy;
    device const uint8_t * qs = xr->qs + 4 * ib;
    device const uint8_t * signs_p = qs + QK_K / 8;
    const uint qh = xr->qh[ib];
    const uint8_t sc = xr->scales[ib];
    const float db = float(xr->d);
    const float d1 = db * (0.5f + float(sc & 0x0Fu));
    const float d2 = db * (0.5f + float(sc >> 4));
    float acc1[NC], acc2[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) { acc1[c] = 0.0f; acc2[c] = 0.0f; }
    FOR_UNROLL (short l = 0; l < 2; ++l) {
        const uint idx = qs[l] | ((qh << (8 - 2 * l)) & 0x300u);
        const uint2 g_u2 = as_type<uint2>(FC_mul_mv_tg_lut_raw ? sh_grid[idx] : iq2s_grid[idx]);
        const uint signs = signs_p[l];
        const uint4 s0 = (uint4(signs) << uint4(31, 30, 29, 28)) & 0x80000000u;
        const uint4 s1 = (uint4(signs) << uint4(27, 26, 25, 24)) & 0x80000000u;
        const float4 w0 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.x))) ^ s0);
        const float4 w1 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.y))) ^ s1);
        FOR_UNROLL (short c = 0; c < NC; ++c) { acc1[c] += dot(w0, y4[c][2 * l + 0]) + dot(w1, y4[c][2 * l + 1]); }
    }
    FOR_UNROLL (short l = 2; l < 4; ++l) {
        const uint idx = qs[l] | ((qh << (8 - 2 * l)) & 0x300u);
        const uint2 g_u2 = as_type<uint2>(FC_mul_mv_tg_lut_raw ? sh_grid[idx] : iq2s_grid[idx]);
        const uint signs = signs_p[l];
        const uint4 s0 = (uint4(signs) << uint4(31, 30, 29, 28)) & 0x80000000u;
        const uint4 s1 = (uint4(signs) << uint4(27, 26, 25, 24)) & 0x80000000u;
        const float4 w0 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.x))) ^ s0);
        const float4 w1 = as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(g_u2.y))) ^ s1);
        FOR_UNROLL (short c = 0; c < NC; ++c) { acc2[c] += dot(w0, y4[c][2 * l + 0]) + dot(w1, y4[c][2 * l + 1]); }
    }
    FOR_UNROLL (short c = 0; c < NC; ++c) { sumf[c] = fma(d1, acc1[c], fma(d2, acc2[c], sumf[c])); }
}

template<int NC>
inline void iq1_s_subblock_dot_reg_f32(
        device const block_iq1_s * xr,
        short ib,
        threadgroup const uint32_t * sh_grid,
        device const float4 * const y4[NC],
        thread const float (&sumy)[NC],
        thread float (&sumf)[NC]) {
    device const uint8_t * qs = xr->qs + 4 * ib;
    const uint16_t qh = xr->qh[ib];
    const float dl = float(xr->d) * float(2 * ((qh >> 12) & 7) + 1);
    const float delta = (qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
    const uint32_t grids[4] = {
        FC_mul_mv_tg_lut_raw ? sh_grid[qs[0] | ((qh << 8) & 0x700u)] : iq1s_grid_gpu[qs[0] | ((qh << 8) & 0x700u)],
        FC_mul_mv_tg_lut_raw ? sh_grid[qs[1] | ((qh << 5) & 0x700u)] : iq1s_grid_gpu[qs[1] | ((qh << 5) & 0x700u)],
        FC_mul_mv_tg_lut_raw ? sh_grid[qs[2] | ((qh << 2) & 0x700u)] : iq1s_grid_gpu[qs[2] | ((qh << 2) & 0x700u)],
        FC_mul_mv_tg_lut_raw ? sh_grid[qs[3] | ((qh >> 1) & 0x700u)] : iq1s_grid_gpu[qs[3] | ((qh >> 1) & 0x700u)],
    };
    float acc[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) { acc[c] = 0.0f; }
    FOR_UNROLL (short l = 0; l < 4; ++l) {
        const uint32_t g = grids[l];
        const float4 w0 = float4(as_type<uchar4>(g & 0x0F0F0F0Fu));
        const float4 w1 = float4(as_type<uchar4>((g >> 4) & 0x0F0F0F0Fu));
        FOR_UNROLL (short c = 0; c < NC; ++c) { acc[c] += dot(w0, y4[c][2 * l + 0]) + dot(w1, y4[c][2 * l + 1]); }
    }
    FOR_UNROLL (short c = 0; c < NC; ++c) { sumf[c] = fma(dl, fma(delta, sumy[c], acc[c]), sumf[c]); }
}

// Zero-sh_y L1 half4 multi-column dot for full-width grouped rows (NC >= 3, keeps <= 8 KiB TG mem -> 4 TGs/core!)
template<int NC>
inline void iq2_xxs_subblock_dot_reg_l1_h4(
        device const block_iq2_xxs * xr,
        short ib,
        threadgroup const uint4 * sh_grid_h,
        device const float4 * const y4[NC],
        thread const float (&sumy)[NC],
        thread float (&sumf)[NC]) {
    (void) sumy;
    const ushort4 q2_v = ushort4(*(device const packed_ushort4 *) (xr->qs + 4 * ib));
    const uint32_t aux32 = uint32_t(q2_v[2]) | (uint32_t(q2_v[3]) << 16);
    const float d = float(xr->d) * (0.5f + float(aux32 >> 28));
    const uchar4 aux8 = uchar4(q2_v[0] & 0xFFu, q2_v[0] >> 8, q2_v[1] & 0xFFu, q2_v[1] >> 8);
    half4 acc_h[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) { acc_h[c] = half4(0.0h); }
    FOR_UNROLL (short l = 0; l < 4; ++l) {
        const uint signs = iq2_signs((aux32 >> (7 * l)) & 127u);
        const ushort4 s0 = (ushort4(signs) << ushort4(15, 14, 13, 12)) & 0x8000u;
        const ushort4 s1 = (ushort4(signs) << ushort4(11, 10,  9,  8)) & 0x8000u;
        half4 w0, w1;
        if (FC_mul_mv_tg_lut_raw) {
            const uint4 gh = sh_grid_h[aux8[l]];
            w0 = as_type<half4>(as_type<ushort4>(gh.xy) ^ s0);
            w1 = as_type<half4>(as_type<ushort4>(gh.zw) ^ s1);
        } else {
            const uint2 g_u2 = as_type<uint2>(iq2xxs_grid[aux8[l]]);
            w0 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.x))) ^ s0);
            w1 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.y))) ^ s1);
        }
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            const half4 y0 = half4(y4[c][2 * l + 0]);
            const half4 y1 = half4(y4[c][2 * l + 1]);
            acc_h[c] = fma(w0, y0, fma(w1, y1, acc_h[c]));
        }
    }
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        const float4 pf = float4(acc_h[c]);
        sumf[c] = fma(d, (pf.x + pf.y) + (pf.z + pf.w), sumf[c]);
    }
}

template<int NC>
inline void iq2_xs_subblock_dot_reg_l1_h4(
        device const block_iq2_xs * xr,
        short ib,
        threadgroup const uint4 * sh_grid_h,
        device const float4 * const y4[NC],
        thread const float (&sumy)[NC],
        thread float (&sumf)[NC]) {
    (void) sumy;
    const ushort4 q2_v = ushort4(*(device const packed_ushort4 *) (xr->qs + 4 * ib));
    const uint8_t sc = xr->scales[ib];
    const float db = float(xr->d);
    const float d1 = db * (0.5f + float(sc & 0x0Fu));
    const float d2 = db * (0.5f + float(sc >> 4));
    half4 acc1_h[NC], acc2_h[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) { acc1_h[c] = half4(0.0h); acc2_h[c] = half4(0.0h); }
    FOR_UNROLL (short l = 0; l < 2; ++l) {
        const uint16_t ql = q2_v[l];
        const uint signs = iq2_signs(ql >> 9);
        const ushort4 s0 = (ushort4(signs) << ushort4(15, 14, 13, 12)) & 0x8000u;
        const ushort4 s1 = (ushort4(signs) << ushort4(11, 10,  9,  8)) & 0x8000u;
        half4 w0, w1;
        if (FC_mul_mv_tg_lut_raw) {
            const uint4 gh = sh_grid_h[ql & 511u];
            w0 = as_type<half4>(as_type<ushort4>(gh.xy) ^ s0);
            w1 = as_type<half4>(as_type<ushort4>(gh.zw) ^ s1);
        } else {
            const uint2 g_u2 = as_type<uint2>(iq2xs_grid[ql & 511u]);
            w0 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.x))) ^ s0);
            w1 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.y))) ^ s1);
        }
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            const half4 y0 = half4(y4[c][2 * l + 0]);
            const half4 y1 = half4(y4[c][2 * l + 1]);
            acc1_h[c] = fma(w0, y0, fma(w1, y1, acc1_h[c]));
        }
    }
    FOR_UNROLL (short l = 2; l < 4; ++l) {
        const uint16_t ql = q2_v[l];
        const uint signs = iq2_signs(ql >> 9);
        const ushort4 s0 = (ushort4(signs) << ushort4(15, 14, 13, 12)) & 0x8000u;
        const ushort4 s1 = (ushort4(signs) << ushort4(11, 10,  9,  8)) & 0x8000u;
        half4 w0, w1;
        if (FC_mul_mv_tg_lut_raw) {
            const uint4 gh = sh_grid_h[ql & 511u];
            w0 = as_type<half4>(as_type<ushort4>(gh.xy) ^ s0);
            w1 = as_type<half4>(as_type<ushort4>(gh.zw) ^ s1);
        } else {
            const uint2 g_u2 = as_type<uint2>(iq2xs_grid[ql & 511u]);
            w0 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.x))) ^ s0);
            w1 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.y))) ^ s1);
        }
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            const half4 y0 = half4(y4[c][2 * l + 0]);
            const half4 y1 = half4(y4[c][2 * l + 1]);
            acc2_h[c] = fma(w0, y0, fma(w1, y1, acc2_h[c]));
        }
    }
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        const float4 p1 = float4(acc1_h[c]);
        const float4 p2 = float4(acc2_h[c]);
        sumf[c] = fma(d1, (p1.x + p1.y) + (p1.z + p1.w), fma(d2, (p2.x + p2.y) + (p2.z + p2.w), sumf[c]));
    }
}

template<int NC>
inline void iq2_s_subblock_dot_reg_l1_h4(
        device const block_iq2_s * xr,
        short ib,
        threadgroup const uint64_t * sh_grid,
        device const float4 * const y4[NC],
        thread const float (&sumy)[NC],
        thread float (&sumf)[NC]) {
    (void) sumy;
    const uchar4 q4 = uchar4(*(device const packed_uchar4 *) (xr->qs + 4 * ib));
    const uchar4 sg4 = uchar4(*(device const packed_uchar4 *) (xr->qs + 4 * ib + QK_K / 8));
    const uint qh = xr->qh[ib];
    const uint8_t sc = xr->scales[ib];
    const float db = float(xr->d);
    const float d1 = db * (0.5f + float(sc & 0x0Fu));
    const float d2 = db * (0.5f + float(sc >> 4));
    half4 acc1_h[NC], acc2_h[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) { acc1_h[c] = half4(0.0h); acc2_h[c] = half4(0.0h); }
    FOR_UNROLL (short l = 0; l < 2; ++l) {
        const uint idx = q4[l] | ((qh << (8 - 2 * l)) & 0x300u);
        const uint2 g_u2 = as_type<uint2>(FC_mul_mv_tg_lut_raw ? sh_grid[idx] : iq2s_grid[idx]);
        const uint signs = sg4[l];
        const ushort4 s0 = (ushort4(signs) << ushort4(15, 14, 13, 12)) & 0x8000u;
        const ushort4 s1 = (ushort4(signs) << ushort4(11, 10,  9,  8)) & 0x8000u;
        const half4 w0 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.x))) ^ s0);
        const half4 w1 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.y))) ^ s1);
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            const half4 y0 = half4(y4[c][2 * l + 0]);
            const half4 y1 = half4(y4[c][2 * l + 1]);
            acc1_h[c] = fma(w0, y0, fma(w1, y1, acc1_h[c]));
        }
    }
    FOR_UNROLL (short l = 2; l < 4; ++l) {
        const uint idx = q4[l] | ((qh << (8 - 2 * l)) & 0x300u);
        const uint2 g_u2 = as_type<uint2>(FC_mul_mv_tg_lut_raw ? sh_grid[idx] : iq2s_grid[idx]);
        const uint signs = sg4[l];
        const ushort4 s0 = (ushort4(signs) << ushort4(15, 14, 13, 12)) & 0x8000u;
        const ushort4 s1 = (ushort4(signs) << ushort4(11, 10,  9,  8)) & 0x8000u;
        const half4 w0 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.x))) ^ s0);
        const half4 w1 = as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(g_u2.y))) ^ s1);
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            const half4 y0 = half4(y4[c][2 * l + 0]);
            const half4 y1 = half4(y4[c][2 * l + 1]);
            acc2_h[c] = fma(w0, y0, fma(w1, y1, acc2_h[c]));
        }
    }
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        const float4 p1 = float4(acc1_h[c]);
        const float4 p2 = float4(acc2_h[c]);
        sumf[c] = fma(d1, (p1.x + p1.y) + (p1.z + p1.w), fma(d2, (p2.x + p2.y) + (p2.z + p2.w), sumf[c]));
    }
}

template<int NC>
inline void iq1_s_subblock_dot_reg_l1_h4(
        device const block_iq1_s * xr,
        short ib,
        threadgroup const uint32_t * sh_grid,
        device const float4 * const y4[NC],
        thread const float (&sumy)[NC],
        thread float (&sumf)[NC]) {
    const uchar4 q4 = uchar4(*(device const packed_uchar4 *) (xr->qs + 4 * ib));
    const uint16_t qh = xr->qh[ib];
    const float dl = float(xr->d) * float(2 * ((qh >> 12) & 7) + 1);
    const float delta = (qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
    const uint32_t grids[4] = {
        FC_mul_mv_tg_lut_raw ? sh_grid[q4[0] | ((qh << 8) & 0x700u)] : iq1s_grid_gpu[q4[0] | ((qh << 8) & 0x700u)],
        FC_mul_mv_tg_lut_raw ? sh_grid[q4[1] | ((qh << 5) & 0x700u)] : iq1s_grid_gpu[q4[1] | ((qh << 5) & 0x700u)],
        FC_mul_mv_tg_lut_raw ? sh_grid[q4[2] | ((qh << 2) & 0x700u)] : iq1s_grid_gpu[q4[2] | ((qh << 2) & 0x700u)],
        FC_mul_mv_tg_lut_raw ? sh_grid[q4[3] | ((qh >> 1) & 0x700u)] : iq1s_grid_gpu[q4[3] | ((qh >> 1) & 0x700u)],
    };
    half4 acc_h[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) { acc_h[c] = half4(0.0h); }
    FOR_UNROLL (short l = 0; l < 4; ++l) {
        const uint32_t g = grids[l];
        const half4 w0 = half4(as_type<uchar4>(g & 0x0F0F0F0Fu));
        const half4 w1 = half4(as_type<uchar4>((g >> 4) & 0x0F0F0F0Fu));
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            const half4 y0 = half4(y4[c][2 * l + 0]);
            const half4 y1 = half4(y4[c][2 * l + 1]);
            acc_h[c] = fma(w0, y0, fma(w1, y1, acc_h[c]));
        }
    }
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        const float4 pf = float4(acc_h[c]);
        sumf[c] = fma(dl, fma(delta, sumy[c], (pf.x + pf.y) + (pf.z + pf.w)), sumf[c]);
    }
}

struct iq2_xxs_vec_traits {
    typedef block_iq2_xxs block_t;
    static constant constexpr float final_scale   = 0.25f;
    static constant constexpr bool  need_sumy     = false;
    static constant constexpr int   grid_bytes    = 256 * 8;
    static constant constexpr int   grid_bytes_h4 = 256 * 16;
    static inline void load_grid(threadgroup char * shmem, int tid, int nth) {
        threadgroup uint4 * dst = (threadgroup uint4 *) shmem;
        if (FC_mul_mv_f16y_raw) {
            constant uint2 * src = (constant uint2 *) iq2xxs_grid;
            for (int i = tid; i < 256; i += nth) {
                const uint2 g = src[i];
                const uint2 h0 = as_type<uint2>(half4(as_type<uchar4>(g.x)));
                const uint2 h1 = as_type<uint2>(half4(as_type<uchar4>(g.y)));
                dst[i] = uint4(h0, h1);
            }
        } else {
            constant uint4 * src = (constant uint4 *) iq2xxs_grid;
            for (int i = tid; i < grid_bytes / 16; i += nth) { dst[i] = src[i]; }
        }
    }
    template<int NC>
    static inline void dot_sub(device const block_t * xr, short ib, threadgroup const char * shmem, threadgroup const float4 * sh_y, int y_off, int y_stride, thread const float (&sumy)[NC], thread float (&sumf)[NC]) {
        iq2_xxs_subblock_dot_tg<NC>(xr, ib, (threadgroup const uint64_t *) shmem, sh_y, y_off, y_stride, sumy, sumf);
    }
    template<int NC>
    static inline void dot_sub_h4(device const block_t * xr, short ib, threadgroup const char * shmem, threadgroup const half4 * sh_y, int y_off, int y_stride, thread const float (&sumy)[NC], thread float (&sumf)[NC]) {
        iq2_xxs_subblock_dot_tg_h4<NC>(xr, ib, (threadgroup const uint4 *) shmem, sh_y, y_off, y_stride, sumy, sumf);
    }
    template<int NC>
    static inline void dot_reg_h4(device const block_t * xr, short ib, threadgroup const char * shmem, thread const half4 (&yl)[NC][8], thread const float (&sumy)[NC], thread float (&sumf)[NC]) {
        iq2_xxs_subblock_dot_reg_h4<NC>(xr, ib, (threadgroup const uint4 *) shmem, yl, sumy, sumf);
    }
    template<int NC>
    static inline void dot_reg_l1_h4(device const block_t * xr, short ib, threadgroup const char * shmem, device const float4 * const y4[NC], thread const float (&sumy)[NC], thread float (&sumf)[NC]) {
        iq2_xxs_subblock_dot_reg_l1_h4<NC>(xr, ib, (threadgroup const uint4 *) shmem, y4, sumy, sumf);
    }
    template<int NC>
    static inline void dot_reg_f32(device const block_t * xr, short ib, threadgroup const char * shmem, device const float4 * const y4[NC], thread const float (&sumy)[NC], thread float (&sumf)[NC]) {
        iq2_xxs_subblock_dot_reg_f32<NC>(xr, ib, (threadgroup const uint64_t *) shmem, y4, sumy, sumf);
    }
    static inline void dot_reg1(device const block_t * xr, short ib, threadgroup const char * shmem, thread const float4 (&yl)[8], float sumy, thread float & sumf) {
        iq2_xxs_subblock_dot_reg1(xr, ib, (threadgroup const uint64_t *) shmem, yl, sumy, sumf);
    }
};
struct iq2_xs_vec_traits {
    typedef block_iq2_xs block_t;
    static constant constexpr float final_scale   = 0.25f;
    static constant constexpr bool  need_sumy     = false;
    static constant constexpr int   grid_bytes    = 512 * 8;
    static constant constexpr int   grid_bytes_h4 = 512 * 16;
    static inline void load_grid(threadgroup char * shmem, int tid, int nth) {
        threadgroup uint4 * dst = (threadgroup uint4 *) shmem;
        if (FC_mul_mv_f16y_raw) {
            constant uint2 * src = (constant uint2 *) iq2xs_grid;
            for (int i = tid; i < 512; i += nth) {
                const uint2 g = src[i];
                const uint2 h0 = as_type<uint2>(half4(as_type<uchar4>(g.x)));
                const uint2 h1 = as_type<uint2>(half4(as_type<uchar4>(g.y)));
                dst[i] = uint4(h0, h1);
            }
        } else {
            constant uint4 * src = (constant uint4 *) iq2xs_grid;
            for (int i = tid; i < grid_bytes / 16; i += nth) { dst[i] = src[i]; }
        }
    }
    template<int NC>
    static inline void dot_sub(device const block_t * xr, short ib, threadgroup const char * shmem, threadgroup const float4 * sh_y, int y_off, int y_stride, thread const float (&sumy)[NC], thread float (&sumf)[NC]) {
        iq2_xs_subblock_dot_tg<NC>(xr, ib, (threadgroup const uint64_t *) shmem, sh_y, y_off, y_stride, sumy, sumf);
    }
    template<int NC>
    static inline void dot_sub_h4(device const block_t * xr, short ib, threadgroup const char * shmem, threadgroup const half4 * sh_y, int y_off, int y_stride, thread const float (&sumy)[NC], thread float (&sumf)[NC]) {
        iq2_xs_subblock_dot_tg_h4<NC>(xr, ib, (threadgroup const uint4 *) shmem, sh_y, y_off, y_stride, sumy, sumf);
    }
    template<int NC>
    static inline void dot_reg_h4(device const block_t * xr, short ib, threadgroup const char * shmem, thread const half4 (&yl)[NC][8], thread const float (&sumy)[NC], thread float (&sumf)[NC]) {
        iq2_xs_subblock_dot_reg_h4<NC>(xr, ib, (threadgroup const uint4 *) shmem, yl, sumy, sumf);
    }
    template<int NC>
    static inline void dot_reg_l1_h4(device const block_t * xr, short ib, threadgroup const char * shmem, device const float4 * const y4[NC], thread const float (&sumy)[NC], thread float (&sumf)[NC]) {
        iq2_xs_subblock_dot_reg_l1_h4<NC>(xr, ib, (threadgroup const uint4 *) shmem, y4, sumy, sumf);
    }
    template<int NC>
    static inline void dot_reg_f32(device const block_t * xr, short ib, threadgroup const char * shmem, device const float4 * const y4[NC], thread const float (&sumy)[NC], thread float (&sumf)[NC]) {
        iq2_xs_subblock_dot_reg_f32<NC>(xr, ib, (threadgroup const uint64_t *) shmem, y4, sumy, sumf);
    }
    static inline void dot_reg1(device const block_t * xr, short ib, threadgroup const char * shmem, thread const float4 (&yl)[8], float sumy, thread float & sumf) {
        iq2_xs_subblock_dot_reg1(xr, ib, (threadgroup const uint64_t *) shmem, yl, sumy, sumf);
    }
};
struct iq2_s_vec_traits {
    typedef block_iq2_s block_t;
    static constant constexpr float final_scale   = 0.25f;
    static constant constexpr bool  need_sumy     = false;
    static constant constexpr int   grid_bytes    = 1024 * 8;
    static constant constexpr int   grid_bytes_h4 = 1024 * 8;
    static inline void load_grid(threadgroup char * shmem, int tid, int nth) {
        threadgroup uint4 * dst = (threadgroup uint4 *) shmem;
        constant    uint4 * src = (constant    uint4 *) iq2s_grid;
        for (int i = tid; i < grid_bytes / 16; i += nth) { dst[i] = src[i]; }
    }
    template<int NC>
    static inline void dot_sub(device const block_t * xr, short ib, threadgroup const char * shmem, threadgroup const float4 * sh_y, int y_off, int y_stride, thread const float (&sumy)[NC], thread float (&sumf)[NC]) {
        iq2_s_subblock_dot_tg<NC>(xr, ib, (threadgroup const uint64_t *) shmem, sh_y, y_off, y_stride, sumy, sumf);
    }
    template<int NC>
    static inline void dot_sub_h4(device const block_t * xr, short ib, threadgroup const char * shmem, threadgroup const half4 * sh_y, int y_off, int y_stride, thread const float (&sumy)[NC], thread float (&sumf)[NC]) {
        iq2_s_subblock_dot_tg_h4<NC>(xr, ib, (threadgroup const uint64_t *) shmem, sh_y, y_off, y_stride, sumy, sumf);
    }
    template<int NC>
    static inline void dot_reg_h4(device const block_t * xr, short ib, threadgroup const char * shmem, thread const half4 (&yl)[NC][8], thread const float (&sumy)[NC], thread float (&sumf)[NC]) {
        iq2_s_subblock_dot_reg_h4<NC>(xr, ib, (threadgroup const uint64_t *) shmem, yl, sumy, sumf);
    }
    template<int NC>
    static inline void dot_reg_l1_h4(device const block_t * xr, short ib, threadgroup const char * shmem, device const float4 * const y4[NC], thread const float (&sumy)[NC], thread float (&sumf)[NC]) {
        iq2_s_subblock_dot_reg_l1_h4<NC>(xr, ib, (threadgroup const uint64_t *) shmem, y4, sumy, sumf);
    }
    template<int NC>
    static inline void dot_reg_f32(device const block_t * xr, short ib, threadgroup const char * shmem, device const float4 * const y4[NC], thread const float (&sumy)[NC], thread float (&sumf)[NC]) {
        iq2_s_subblock_dot_reg_f32<NC>(xr, ib, (threadgroup const uint64_t *) shmem, y4, sumy, sumf);
    }
    static inline void dot_reg1(device const block_t * xr, short ib, threadgroup const char * shmem, thread const float4 (&yl)[8], float sumy, thread float & sumf) {
        iq2_s_subblock_dot_reg1(xr, ib, (threadgroup const uint64_t *) shmem, yl, sumy, sumf);
    }
};
struct iq1_s_vec_traits {
    typedef block_iq1_s block_t;
    static constant constexpr float final_scale   = 1.0f;
    static constant constexpr bool  need_sumy     = true;
    static constant constexpr int   grid_bytes    = 2048 * 4;
    static constant constexpr int   grid_bytes_h4 = 2048 * 4;
    static inline void load_grid(threadgroup char * shmem, int tid, int nth) {
        threadgroup uint4 * dst = (threadgroup uint4 *) shmem;
        constant    uint4 * src = (constant    uint4 *) iq1s_grid_gpu;
        for (int i = tid; i < grid_bytes / 16; i += nth) { dst[i] = src[i]; }
    }
    template<int NC>
    static inline void dot_sub(device const block_t * xr, short ib, threadgroup const char * shmem, threadgroup const float4 * sh_y, int y_off, int y_stride, thread const float (&sumy)[NC], thread float (&sumf)[NC]) {
        iq1_s_subblock_dot_tg<NC>(xr, ib, (threadgroup const uint32_t *) shmem, sh_y, y_off, y_stride, sumy, sumf);
    }
    template<int NC>
    static inline void dot_sub_h4(device const block_t * xr, short ib, threadgroup const char * shmem, threadgroup const half4 * sh_y, int y_off, int y_stride, thread const float (&sumy)[NC], thread float (&sumf)[NC]) {
        iq1_s_subblock_dot_tg_h4<NC>(xr, ib, (threadgroup const uint32_t *) shmem, sh_y, y_off, y_stride, sumy, sumf);
    }
    template<int NC>
    static inline void dot_reg_h4(device const block_t * xr, short ib, threadgroup const char * shmem, thread const half4 (&yl)[NC][8], thread const float (&sumy)[NC], thread float (&sumf)[NC]) {
        iq1_s_subblock_dot_reg_h4<NC>(xr, ib, (threadgroup const uint32_t *) shmem, yl, sumy, sumf);
    }
    template<int NC>
    static inline void dot_reg_l1_h4(device const block_t * xr, short ib, threadgroup const char * shmem, device const float4 * const y4[NC], thread const float (&sumy)[NC], thread float (&sumf)[NC]) {
        iq1_s_subblock_dot_reg_l1_h4<NC>(xr, ib, (threadgroup const uint32_t *) shmem, y4, sumy, sumf);
    }
    template<int NC>
    static inline void dot_reg_f32(device const block_t * xr, short ib, threadgroup const char * shmem, device const float4 * const y4[NC], thread const float (&sumy)[NC], thread float (&sumf)[NC]) {
        iq1_s_subblock_dot_reg_f32<NC>(xr, ib, (threadgroup const uint32_t *) shmem, y4, sumy, sumf);
    }
    static inline void dot_reg1(device const block_t * xr, short ib, threadgroup const char * shmem, thread const float4 (&yl)[8], float sumy, thread float & sumf) {
        iq1_s_subblock_dot_reg1(xr, ib, (threadgroup const uint32_t *) shmem, yl, sumy, sumf);
    }
};

// 1-barrier grouped IQ2/IQ1 mat-vec for split8 (ffn_moe_up 768x4096):
// Stages TG LUT + full row sh_y (9-padded float4 or half4, 0 bank conflicts) under a single barrier,
// then runs NR_ROW=4 r-outer loop (only NC scalar accumulators live -> zero register spills).
template<typename Traits, int NC>
inline void mul_mv_id_vec_run_split8(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0_exp,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        thread const int16_t (&slot_arr)[4],
        thread const int16_t (&tok_arr)[4],
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    constexpr short NR_ROW = 4;
    const short NSG  = FC_mul_mv_nsg;
    const short ix   = tiisg & 7;
    const short irep = tiisg >> 3;
    const int   tid  = (int) sgitg * 32 + (int) tiisg;
    const int   nth  = (int) NSG * 32;

    const int first_row = (((int) tgpig.x * NSG + (int) sgitg) * 4 + irep) * NR_ROW;
    const int nb32 = args.ne00 / 32;
    const int n_f4 = args.ne00 / 4;
    const int y_stride = nb32 * 9;

    device const float4 * y_base[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        const int64_t i11 = (int64_t) slot_arr[c] % args.ne11;
        const int64_t i12 = (int64_t) tok_arr[c];
        y_base[c] = (device const float4 *) (src1 + i11 * args.nb11 + i12 * args.nb12);
    }

    if (FC_mul_mv_f16y_raw) {
        if (NC == 1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int r0 = min(first_row + 0, args.ne01 - 1);
            const int r1 = min(first_row + 1, args.ne01 - 1);
            const int r2 = min(first_row + 2, args.ne01 - 1);
            const int r3 = min(first_row + 3, args.ne01 - 1);

            float s0[NC], s1[NC], s2[NC], s3[NC];
            FOR_UNROLL (short c = 0; c < NC; ++c) {
                s0[c] = 0.0f; s1[c] = 0.0f; s2[c] = 0.0f; s3[c] = 0.0f;
            }

            for (int ib32 = ix; ib32 < nb32; ib32 += 8) {
                half4 yl[NC][8];
                float sumy[NC];
                FOR_UNROLL (short c = 0; c < NC; ++c) {
                    device const float4 * yc = y_base[c] + ib32 * 8;
                    const float4 v0 = yc[0], v1 = yc[1], v2 = yc[2], v3 = yc[3];
                    const float4 v4 = yc[4], v5 = yc[5], v6 = yc[6], v7 = yc[7];
                    yl[c][0] = half4(v0); yl[c][1] = half4(v1); yl[c][2] = half4(v2); yl[c][3] = half4(v3);
                    yl[c][4] = half4(v4); yl[c][5] = half4(v5); yl[c][6] = half4(v6); yl[c][7] = half4(v7);
                    float sy = 0.0f;
                    if (Traits::need_sumy) {
                        float4 ys = (v0 + v1) + (v2 + v3) + (v4 + v5) + (v6 + v7);
                        sy = (ys.x + ys.y) + (ys.z + ys.w);
                    }
                    sumy[c] = sy;
                }
                const int ibl = ib32 >> 3;
                Traits::template dot_reg_h4<NC>((device const typename Traits::block_t *) (src0_exp + (uint64_t) r0 * args.nb01) + ibl, ix, shmem, yl, sumy, s0);
                Traits::template dot_reg_h4<NC>((device const typename Traits::block_t *) (src0_exp + (uint64_t) r1 * args.nb01) + ibl, ix, shmem, yl, sumy, s1);
                Traits::template dot_reg_h4<NC>((device const typename Traits::block_t *) (src0_exp + (uint64_t) r2 * args.nb01) + ibl, ix, shmem, yl, sumy, s2);
                Traits::template dot_reg_h4<NC>((device const typename Traits::block_t *) (src0_exp + (uint64_t) r3 * args.nb01) + ibl, ix, shmem, yl, sumy, s3);
            }

            FOR_UNROLL (short c = 0; c < NC; ++c) {
                float t[4] = { s0[c], s1[c], s2[c], s3[c] };
                FOR_UNROLL (short r = 0; r < 4; ++r) {
                    float tot = t[r];
                    tot += simd_shuffle_down(tot, 4);
                    tot += simd_shuffle_down(tot, 2);
                    tot += simd_shuffle_down(tot, 1);
                    if (ix == 0 && first_row + r < args.ne01) {
                        float val = tot * Traits::final_scale;
                        if (FC_mul_mv_relu_clamp_sqr) {
                            if (val <= 0.0f) {
                                val = 0.0f;
                            } else {
                                float tv = args.act_scale1 * precise::tanh(args.act_scale0 * val);
                                val = tv * tv;
                            }
                        }
                        const uint64_t dst_off = ((uint64_t) slot_arr[c] * args.ne0 + (uint64_t) tok_arr[c] * args.ne1 * args.ne0) * sizeof(float);
                        ((device float *) (dst + dst_off))[first_row + r] = val;
                    }
                }
            }
        } else {
            threadgroup half4 * sh_y = (threadgroup half4 *) (shmem + (FC_mul_mv_tg_lut_raw ? Traits::grid_bytes_h4 : 0));
            for (int i = tid; i < n_f4; i += nth) {
                const int dst_idx = (i >> 3) * 9 + (i & 7);
                FOR_UNROLL (short c = 0; c < NC; ++c) {
                    sh_y[c * y_stride + dst_idx] = half4(y_base[c][i]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (short r = 0; r < NR_ROW; ++r) {
                const int cur_row = first_row + r;
                const int sr = min(cur_row, args.ne01 - 1);
                device const typename Traits::block_t * x_row =
                    (device const typename Traits::block_t *) (src0_exp + (uint64_t) sr * args.nb01);

                float sumf[NC];
                FOR_UNROLL (short c = 0; c < NC; ++c) { sumf[c] = 0.0f; }

                for (int ib32 = ix; ib32 < nb32; ib32 += 8) {
                    const int y_off = ib32 * 9;
                    float sumy[NC];
                    FOR_UNROLL (short c = 0; c < NC; ++c) {
                        float sy = 0.0f;
                        if (Traits::need_sumy) {
                            threadgroup const half4 * yc = sh_y + c * y_stride + y_off;
                            float4 ys = (float4(yc[0]) + float4(yc[1])) + (float4(yc[2]) + float4(yc[3])) +
                                        (float4(yc[4]) + float4(yc[5])) + (float4(yc[6]) + float4(yc[7]));
                            sy = (ys.x + ys.y) + (ys.z + ys.w);
                        }
                        sumy[c] = sy;
                    }
                    Traits::template dot_sub_h4<NC>(x_row + (ib32 >> 3), ix, shmem, sh_y, y_off, y_stride, sumy, sumf);
                }

                FOR_UNROLL (short c = 0; c < NC; ++c) {
                    float tot = sumf[c];
                    tot += simd_shuffle_down(tot, 4);
                    tot += simd_shuffle_down(tot, 2);
                    tot += simd_shuffle_down(tot, 1);
                    if (ix == 0 && cur_row < args.ne01) {
                        float val = tot * Traits::final_scale;
                        if (FC_mul_mv_relu_clamp_sqr) {
                            if (val <= 0.0f) {
                                val = 0.0f;
                            } else {
                                float t = args.act_scale1 * precise::tanh(args.act_scale0 * val);
                                val = t * t;
                            }
                        }
                        const uint64_t dst_off = ((uint64_t) slot_arr[c] * args.ne0 + (uint64_t) tok_arr[c] * args.ne1 * args.ne0) * sizeof(float);
                        ((device float *) (dst + dst_off))[cur_row] = val;
                    }
                }
            }
        }
    } else {
        threadgroup float4 * sh_y = (threadgroup float4 *) (shmem + (FC_mul_mv_tg_lut_raw ? Traits::grid_bytes : 0));
        for (int i = tid; i < n_f4; i += nth) {
            const int dst_idx = (i >> 3) * 9 + (i & 7);
            FOR_UNROLL (short c = 0; c < NC; ++c) {
                sh_y[c * y_stride + dst_idx] = y_base[c][i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short r = 0; r < NR_ROW; ++r) {
            const int cur_row = first_row + r;
            const int sr = min(cur_row, args.ne01 - 1);
            device const typename Traits::block_t * x_row =
                (device const typename Traits::block_t *) (src0_exp + (uint64_t) sr * args.nb01);

            float sumf[NC];
            FOR_UNROLL (short c = 0; c < NC; ++c) { sumf[c] = 0.0f; }

            for (int ib32 = ix; ib32 < nb32; ib32 += 8) {
                const int y_off = ib32 * 9;
                float sumy[NC];
                FOR_UNROLL (short c = 0; c < NC; ++c) {
                    float sy = 0.0f;
                    if (Traits::need_sumy) {
                        threadgroup const float4 * yc = sh_y + c * y_stride + y_off;
                        float4 ys = (yc[0] + yc[1]) + (yc[2] + yc[3]) + (yc[4] + yc[5]) + (yc[6] + yc[7]);
                        sy = (ys.x + ys.y) + (ys.z + ys.w);
                    }
                    sumy[c] = sy;
                }
                Traits::template dot_sub<NC>(x_row + (ib32 >> 3), ix, shmem, sh_y, y_off, y_stride, sumy, sumf);
            }

            FOR_UNROLL (short c = 0; c < NC; ++c) {
                float tot = sumf[c];
                tot += simd_shuffle_down(tot, 4);
                tot += simd_shuffle_down(tot, 2);
                tot += simd_shuffle_down(tot, 1);
                if (ix == 0 && cur_row < args.ne01) {
                    float val = tot * Traits::final_scale;
                    if (FC_mul_mv_relu_clamp_sqr) {
                        if (val <= 0.0f) {
                            val = 0.0f;
                        } else {
                            float t = args.act_scale1 * precise::tanh(args.act_scale0 * val);
                            val = t * t;
                        }
                    }
                    const uint64_t dst_off = ((uint64_t) slot_arr[c] * args.ne0 + (uint64_t) tok_arr[c] * args.ne1 * args.ne0) * sizeof(float);
                    ((device float *) (dst + dst_off))[cur_row] = val;
                }
            }
        }
    }
}

// Zero-sh_y, 1-barrier grouped IQ2/IQ1 mat-vec for full-width rows (ffn_moe_down 4096x768):
// Cap-4 grouping with ib32-outer NR_ROW=4 (maximizes L1 y4 + TG-LUT reuse across 4 rows; proven -1.31 ms at k=4 on A20 Pro).
template<typename Traits, int NC>
inline void mul_mv_id_vec_run_full(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0_exp,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        thread const int16_t (&slot_arr)[4],
        thread const int16_t (&tok_arr)[4],
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int first_row = ((int) tgpig.x * NSG + (int) sgitg) * 4;
    const int r0 = min(first_row + 0, args.ne01 - 1);
    const int r1 = min(first_row + 1, args.ne01 - 1);
    const int r2 = min(first_row + 2, args.ne01 - 1);
    const int r3 = min(first_row + 3, args.ne01 - 1);

    device const float4 * y4[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        const int64_t i11 = (int64_t) slot_arr[c] % args.ne11;
        const int64_t i12 = (int64_t) tok_arr[c];
        y4[c] = (device const float4 *) (src1 + i11 * args.nb11 + i12 * args.nb12) + 8 * tiisg;
    }

    float s0[NC], s1[NC], s2[NC], s3[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        s0[c] = 0.0f; s1[c] = 0.0f; s2[c] = 0.0f; s3[c] = 0.0f;
    }

    const int nb32 = args.ne00 / 32;
    const short ib = tiisg & 7;

    if (FC_mul_mv_f16y_raw) {
        if (NC <= 2) {
            for (int ib32 = tiisg; ib32 < nb32; ib32 += 32) {
                half4 yl[NC][8];
                float sumy[NC];
                uint4 nz = uint4(0u);
                FOR_UNROLL (short c = 0; c < NC; ++c) {
                    const float4 v0 = y4[c][0], v1 = y4[c][1], v2 = y4[c][2], v3 = y4[c][3];
                    const float4 v4 = y4[c][4], v5 = y4[c][5], v6 = y4[c][6], v7 = y4[c][7];
                    nz |= (as_type<uint4>(v0) | as_type<uint4>(v1)) | (as_type<uint4>(v2) | as_type<uint4>(v3)) |
                          (as_type<uint4>(v4) | as_type<uint4>(v5)) | (as_type<uint4>(v6) | as_type<uint4>(v7));
                    yl[c][0] = half4(v0); yl[c][1] = half4(v1); yl[c][2] = half4(v2); yl[c][3] = half4(v3);
                    yl[c][4] = half4(v4); yl[c][5] = half4(v5); yl[c][6] = half4(v6); yl[c][7] = half4(v7);
                    float sy = 0.0f;
                    if (Traits::need_sumy) {
                        float4 ys = (v0 + v1) + (v2 + v3) + (v4 + v5) + (v6 + v7);
                        sy = (ys.x + ys.y) + (ys.z + ys.w);
                    }
                    sumy[c] = sy;
                    y4[c] += 256;
                }
                if (((nz.x | nz.y) | (nz.z | nz.w)) == 0u) {
                    continue;
                }
                const int ibl = ib32 >> 3;
                Traits::template dot_reg_h4<NC>((device const typename Traits::block_t *) (src0_exp + (uint64_t) r0 * args.nb01) + ibl, ib, shmem, yl, sumy, s0);
                Traits::template dot_reg_h4<NC>((device const typename Traits::block_t *) (src0_exp + (uint64_t) r1 * args.nb01) + ibl, ib, shmem, yl, sumy, s1);
                Traits::template dot_reg_h4<NC>((device const typename Traits::block_t *) (src0_exp + (uint64_t) r2 * args.nb01) + ibl, ib, shmem, yl, sumy, s2);
                Traits::template dot_reg_h4<NC>((device const typename Traits::block_t *) (src0_exp + (uint64_t) r3 * args.nb01) + ibl, ib, shmem, yl, sumy, s3);
            }
        } else {
            for (int ib32 = tiisg; ib32 < nb32; ib32 += 32) {
                float sumy[NC];
                uint4 nz = uint4(0u);
                FOR_UNROLL (short c = 0; c < NC; ++c) {
                    const float4 v0 = y4[c][0], v1 = y4[c][1], v2 = y4[c][2], v3 = y4[c][3];
                    const float4 v4 = y4[c][4], v5 = y4[c][5], v6 = y4[c][6], v7 = y4[c][7];
                    nz |= (as_type<uint4>(v0) | as_type<uint4>(v1)) | (as_type<uint4>(v2) | as_type<uint4>(v3)) |
                          (as_type<uint4>(v4) | as_type<uint4>(v5)) | (as_type<uint4>(v6) | as_type<uint4>(v7));
                    float sy = 0.0f;
                    if (Traits::need_sumy) {
                        float4 ys = (v0 + v1) + (v2 + v3) + (v4 + v5) + (v6 + v7);
                        sy = (ys.x + ys.y) + (ys.z + ys.w);
                    }
                    sumy[c] = sy;
                }
                if (((nz.x | nz.y) | (nz.z | nz.w)) != 0u) {
                    const int ibl = ib32 >> 3;
                    Traits::template dot_reg_l1_h4<NC>((device const typename Traits::block_t *) (src0_exp + (uint64_t) r0 * args.nb01) + ibl, ib, shmem, y4, sumy, s0);
                    Traits::template dot_reg_l1_h4<NC>((device const typename Traits::block_t *) (src0_exp + (uint64_t) r1 * args.nb01) + ibl, ib, shmem, y4, sumy, s1);
                    Traits::template dot_reg_l1_h4<NC>((device const typename Traits::block_t *) (src0_exp + (uint64_t) r2 * args.nb01) + ibl, ib, shmem, y4, sumy, s2);
                    Traits::template dot_reg_l1_h4<NC>((device const typename Traits::block_t *) (src0_exp + (uint64_t) r3 * args.nb01) + ibl, ib, shmem, y4, sumy, s3);
                }
                FOR_UNROLL (short c = 0; c < NC; ++c) { y4[c] += 256; }
            }
        }
    } else {
        for (int ib32 = tiisg; ib32 < nb32; ib32 += 32) {
            float sumy[NC];
            FOR_UNROLL (short c = 0; c < NC; ++c) {
                float sy = 0.0f;
                if (Traits::need_sumy) {
                    float4 ys = (y4[c][0] + y4[c][1]) + (y4[c][2] + y4[c][3]) + (y4[c][4] + y4[c][5]) + (y4[c][6] + y4[c][7]);
                    sy = (ys.x + ys.y) + (ys.z + ys.w);
                }
                sumy[c] = sy;
            }
            const int ibl = ib32 >> 3;
            Traits::template dot_reg_f32<NC>((device const typename Traits::block_t *) (src0_exp + (uint64_t) r0 * args.nb01) + ibl, ib, shmem, y4, sumy, s0);
            Traits::template dot_reg_f32<NC>((device const typename Traits::block_t *) (src0_exp + (uint64_t) r1 * args.nb01) + ibl, ib, shmem, y4, sumy, s1);
            Traits::template dot_reg_f32<NC>((device const typename Traits::block_t *) (src0_exp + (uint64_t) r2 * args.nb01) + ibl, ib, shmem, y4, sumy, s2);
            Traits::template dot_reg_f32<NC>((device const typename Traits::block_t *) (src0_exp + (uint64_t) r3 * args.nb01) + ibl, ib, shmem, y4, sumy, s3);
            FOR_UNROLL (short c = 0; c < NC; ++c) { y4[c] += 256; }
        }
    }

    FOR_UNROLL (short c = 0; c < NC; ++c) {
        const float t0 = simd_sum(s0[c]);
        const float t1 = simd_sum(s1[c]);
        const float t2 = simd_sum(s2[c]);
        const float t3 = simd_sum(s3[c]);
        if (tiisg == 0) {
            const uint64_t dst_off = ((uint64_t) slot_arr[c] * args.ne0 + (uint64_t) tok_arr[c] * args.ne1 * args.ne0) * sizeof(float);
            device float * dst_f32 = (device float *) (dst + dst_off);
            if (first_row + 0 < args.ne01) dst_f32[first_row + 0] = t0 * Traits::final_scale;
            if (first_row + 1 < args.ne01) dst_f32[first_row + 1] = t1 * Traits::final_scale;
            if (first_row + 2 < args.ne01) dst_f32[first_row + 2] = t2 * Traits::final_scale;
            if (first_row + 3 < args.ne01) dst_f32[first_row + 3] = t3 * Traits::final_scale;
        }
    }
}

template<typename Traits, int MAX_C>
kernel void kernel_mul_mv_id_grouped_vec(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * grp_buf,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int32_t ng = *((device const int32_t *) grp_buf);
    if ((int32_t) tgpig.z >= ng) {
        return;
    }
    const ggml_metal_mv_id_group g = ((device const ggml_metal_mv_id_group *) (grp_buf + 16))[tgpig.z];

    const short NSG = FC_mul_mv_nsg;
    if (g.expert < 0) {
        const short ix   = FC_mul_mv_split ? (tiisg & 7) : tiisg;
        const short irep = FC_mul_mv_split ? (tiisg >> 3) : 0;
        const short nrep = FC_mul_mv_split ? 4 : 1;
        const int first_row = (((int) tgpig.x * NSG + (int) sgitg) * nrep + irep) * 4;
        if (ix == 0) {
            for (int32_t c = 0; c < g.count; ++c) {
                const uint64_t dst_off = ((uint64_t) g.idx[c] * args.ne0 + (uint64_t) g.tok[c] * args.ne1 * args.ne0) * sizeof(float);
                device float * dst_f32 = (device float *) (dst + dst_off);
                for (int r = 0; r < 4 && first_row + r < args.ne01; ++r) {
                    dst_f32[first_row + r] = 0.0f;
                }
            }
        }
        return;
    }

    const int tid = (int) sgitg * 32 + (int) tiisg;
    const int nth = (int) NSG * 32;
    if (FC_mul_mv_tg_lut_raw) {
        Traits::load_grid(shmem, tid, nth);
    }

    device const char * src0_exp = src0s + (uint64_t) g.expert * args.nb02;
    int16_t slot_arr[4] = { g.idx[0], g.idx[1], g.idx[2], g.idx[3] };
    int16_t tok_arr[4]  = { g.tok[0], g.tok[1], g.tok[2], g.tok[3] };

    if (FC_mul_mv_split) {
        if (g.count == 1) {
            mul_mv_id_vec_run_split8<Traits, 1>(args, src0_exp, src1, dst, shmem, slot_arr, tok_arr, tgpig, tiisg, sgitg);
        } else if (MAX_C == 2 || g.count == 2) {
            mul_mv_id_vec_run_split8<Traits, 2>(args, src0_exp, src1, dst, shmem, slot_arr, tok_arr, tgpig, tiisg, sgitg);
        } else if (MAX_C == 3 || g.count == 3) {
            mul_mv_id_vec_run_split8<Traits, 3>(args, src0_exp, src1, dst, shmem, slot_arr, tok_arr, tgpig, tiisg, sgitg);
        } else {
            mul_mv_id_vec_run_split8<Traits, 4>(args, src0_exp, src1, dst, shmem, slot_arr, tok_arr, tgpig, tiisg, sgitg);
        }
    } else {
        if (g.count == 1) {
            mul_mv_id_vec_run_full<Traits, 1>(args, src0_exp, src1, dst, shmem, slot_arr, tok_arr, tgpig, tiisg, sgitg);
        } else if (MAX_C == 2 || g.count == 2) {
            mul_mv_id_vec_run_full<Traits, 2>(args, src0_exp, src1, dst, shmem, slot_arr, tok_arr, tgpig, tiisg, sgitg);
        } else if (MAX_C == 3 || g.count == 3) {
            mul_mv_id_vec_run_full<Traits, 3>(args, src0_exp, src1, dst, shmem, slot_arr, tok_arr, tgpig, tiisg, sgitg);
        } else {
            mul_mv_id_vec_run_full<Traits, 4>(args, src0_exp, src1, dst, shmem, slot_arr, tok_arr, tgpig, tiisg, sgitg);
        }
    }
}

template<typename Traits>
kernel void kernel_mul_mv_id_fast_vec(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int32_t tok  = (int32_t) tgpig.z / args.nei0;
    const int32_t slot = (int32_t) tgpig.z % args.nei0;
    const int32_t e    = ((device const int32_t *) (ids + (uint64_t) tok * args.nbi1))[slot];

    const short NSG = FC_mul_mv_nsg;
    if (e < 0) {
        const short ix   = FC_mul_mv_split ? (tiisg & 7) : tiisg;
        const short irep = FC_mul_mv_split ? (tiisg >> 3) : 0;
        const short nrep = FC_mul_mv_split ? 4 : 1;
        const short nr_row = 4;
        const int first_row = (((int) tgpig.x * NSG + (int) sgitg) * nrep + irep) * nr_row;
        if (ix == 0) {
            const uint64_t dst_off = ((uint64_t) slot * args.ne0 + (uint64_t) tok * args.ne1 * args.ne0) * sizeof(float);
            device float * dst_f32 = (device float *) (dst + dst_off);
            for (int r = 0; r < nr_row && first_row + r < args.ne01; ++r) {
                dst_f32[first_row + r] = 0.0f;
            }
        }
        return;
    }

    const int tid = (int) sgitg * 32 + (int) tiisg;
    const int nth = (int) NSG * 32;
    if (FC_mul_mv_tg_lut_raw) {
        Traits::load_grid(shmem, tid, nth);
    }

    device const char * src0_exp = src0s + (uint64_t) e * args.nb02;
    if (FC_mul_mv_split) {
        int16_t slot_arr[4] = { (int16_t) slot, 0, 0, 0 };
        int16_t tok_arr[4]  = { (int16_t) tok,  0, 0, 0 };
        mul_mv_id_vec_run_split8<Traits, 1>(args, src0_exp, src1, dst, shmem, slot_arr, tok_arr, tgpig, tiisg, sgitg);
    } else {
        // Full-width rows (ne00 >= 1024, e.g. ffn_moe_down 4096x768): 4 rows/SG with register float4 yl[8]
        // and TG-staged LUT (1 initial barrier, zero sh_y barriers).
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int first_row = ((int) tgpig.x * NSG + (int) sgitg) * 4;
        const int64_t i11 = (int64_t) slot % args.ne11;
        const int64_t i12 = (int64_t) tok;
        device const float4 * y4 = (device const float4 *) (src1 + i11 * args.nb11 + i12 * args.nb12) + 8 * tiisg;

        const int r0 = min(first_row + 0, args.ne01 - 1);
        const int r1 = min(first_row + 1, args.ne01 - 1);
        const int r2 = min(first_row + 2, args.ne01 - 1);
        const int r3 = min(first_row + 3, args.ne01 - 1);

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        const int nb32 = args.ne00 / 32;
        const short ib = tiisg & 7;

        if (FC_mul_mv_f16y_raw) {
            for (int ib32 = tiisg; ib32 < nb32; ib32 += 32) {
                half4 yl[1][8];
                float4 ys = float4(0.0f);
                uint4 nz = uint4(0u);
                FOR_UNROLL (short k = 0; k < 8; ++k) {
                    const float4 v = y4[k];
                    nz |= as_type<uint4>(v);
                    if (Traits::need_sumy) { ys += v; }
                    yl[0][k] = half4(v);
                }
                y4 += 256;
                if (((nz.x | nz.y) | (nz.z | nz.w)) == 0u) {
                    continue;
                }
                float sumy[1] = { Traits::need_sumy ? ((ys.x + ys.y) + (ys.z + ys.w)) : 0.0f };
                float a0[1] = { s0 }, a1[1] = { s1 }, a2[1] = { s2 }, a3[1] = { s3 };
                const int ibl = ib32 >> 3;
                Traits::template dot_reg_h4<1>((device const typename Traits::block_t *) (src0_exp + (uint64_t) r0 * args.nb01) + ibl, ib, shmem, yl, sumy, a0);
                Traits::template dot_reg_h4<1>((device const typename Traits::block_t *) (src0_exp + (uint64_t) r1 * args.nb01) + ibl, ib, shmem, yl, sumy, a1);
                Traits::template dot_reg_h4<1>((device const typename Traits::block_t *) (src0_exp + (uint64_t) r2 * args.nb01) + ibl, ib, shmem, yl, sumy, a2);
                Traits::template dot_reg_h4<1>((device const typename Traits::block_t *) (src0_exp + (uint64_t) r3 * args.nb01) + ibl, ib, shmem, yl, sumy, a3);
                s0 = a0[0]; s1 = a1[0]; s2 = a2[0]; s3 = a3[0];
            }
        } else {
            for (int ib32 = tiisg; ib32 < nb32; ib32 += 32) {
                float4 yl[8];
                FOR_UNROLL (short k = 0; k < 8; ++k) {
                    yl[k] = y4[k];
                }
                float sumy = 0.0f;
                if (Traits::need_sumy) {
                    float4 ys = (yl[0] + yl[1]) + (yl[2] + yl[3]) + (yl[4] + yl[5]) + (yl[6] + yl[7]);
                    sumy = (ys.x + ys.y) + (ys.z + ys.w);
                }
                const int ibl = ib32 >> 3;
                Traits::dot_reg1((device const typename Traits::block_t *) (src0_exp + (uint64_t) r0 * args.nb01) + ibl, ib, shmem, yl, sumy, s0);
                Traits::dot_reg1((device const typename Traits::block_t *) (src0_exp + (uint64_t) r1 * args.nb01) + ibl, ib, shmem, yl, sumy, s1);
                Traits::dot_reg1((device const typename Traits::block_t *) (src0_exp + (uint64_t) r2 * args.nb01) + ibl, ib, shmem, yl, sumy, s2);
                Traits::dot_reg1((device const typename Traits::block_t *) (src0_exp + (uint64_t) r3 * args.nb01) + ibl, ib, shmem, yl, sumy, s3);
                y4 += 256;
            }
        }

        const float t0 = simd_sum(s0);
        const float t1 = simd_sum(s1);
        const float t2 = simd_sum(s2);
        const float t3 = simd_sum(s3);
        if (tiisg == 0) {
            const uint64_t dst_off = ((uint64_t) slot * args.ne0 + (uint64_t) tok * args.ne1 * args.ne0) * sizeof(float);
            device float * dst_f32 = (device float *) (dst + dst_off);
            if (first_row + 0 < args.ne01) dst_f32[first_row + 0] = t0 * Traits::final_scale;
            if (first_row + 1 < args.ne01) dst_f32[first_row + 1] = t1 * Traits::final_scale;
            if (first_row + 2 < args.ne01) dst_f32[first_row + 2] = t2 * Traits::final_scale;
            if (first_row + 3 < args.ne01) dst_f32[first_row + 3] = t3 * Traits::final_scale;
        }
    }
}

typedef decltype(kernel_mul_mv_id_grouped_vec<iq2_xxs_vec_traits, 2>) kernel_mul_mv_id_grouped_vec_t;
#define MUL_MV_ID_GROUPED_INST(tname, traits) \
template [[host_name("kernel_mul_mv_id_grouped2_" tname "_f32")]] kernel kernel_mul_mv_id_grouped_vec_t kernel_mul_mv_id_grouped_vec<traits, 2>; \
template [[host_name("kernel_mul_mv_id_grouped3_" tname "_f32")]] kernel kernel_mul_mv_id_grouped_vec_t kernel_mul_mv_id_grouped_vec<traits, 3>; \
template [[host_name("kernel_mul_mv_id_grouped4_" tname "_f32")]] kernel kernel_mul_mv_id_grouped_vec_t kernel_mul_mv_id_grouped_vec<traits, 4>;

MUL_MV_ID_GROUPED_INST("iq2_xxs", iq2_xxs_vec_traits)
MUL_MV_ID_GROUPED_INST("iq2_xs",  iq2_xs_vec_traits)
MUL_MV_ID_GROUPED_INST("iq2_s",   iq2_s_vec_traits)
MUL_MV_ID_GROUPED_INST("iq1_s",   iq1_s_vec_traits)
#undef MUL_MV_ID_GROUPED_INST

typedef decltype(kernel_mul_mv_id_fast_vec<iq2_xxs_vec_traits>) kernel_mul_mv_id_fast_vec_t;
template [[host_name("kernel_mul_mv_id_fast_iq2_xxs_f32")]] kernel kernel_mul_mv_id_fast_vec_t kernel_mul_mv_id_fast_vec<iq2_xxs_vec_traits>;
template [[host_name("kernel_mul_mv_id_fast_iq2_xs_f32")]]  kernel kernel_mul_mv_id_fast_vec_t kernel_mul_mv_id_fast_vec<iq2_xs_vec_traits>;
template [[host_name("kernel_mul_mv_id_fast_iq2_s_f32")]]   kernel kernel_mul_mv_id_fast_vec_t kernel_mul_mv_id_fast_vec<iq2_s_vec_traits>;
template [[host_name("kernel_mul_mv_id_fast_iq1_s_f32")]]   kernel kernel_mul_mv_id_fast_vec_t kernel_mul_mv_id_fast_vec<iq1_s_vec_traits>;

// =================================================================================================
// Superblock-fused multi-column q5_K and q4_K kernels (GGML_METAL_KQ_R1=1, nxpsg=8, 4 rows/SG)
// Pairs il=tx (0..7) and il=tx+8 (8..15) in one superblock iteration so d, dmin, scales, and qh
// are loaded ONCE per 256-weight superblock, and defers dl*acc - ml*sumy (saves 16 FMAs / 16 wts).
// =================================================================================================

template<int NC>
kernel void kernel_mul_mv_ext_q5_K_sb_f32(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short nxpsg = 8;
    constexpr short nypsg = 4;

    const short tx = tiisg & 7;  // 0..7 -> handles il = tx and il = tx + 8 in every superblock
    const short ty = tiisg >> 3; // 0..3 -> row within simdgroup

    const int i01 = (int) tgpig.x * (nypsg * NSG) + nypsg * (int) sgitg + ty;
    const int i1m = (int) tgpig.z;
    const int i12 = i1m % FC_mul_mv_ne12;
    const int i13 = i1m / FC_mul_mv_ne12;

    const uint64_t offset0 = (uint64_t) min(i01, args.ne01 - 1) * args.nb01 + (i12 / FC_mul_mv_r2) * args.nb02 + (i13 / FC_mul_mv_r3) * args.nb03;
    const uint64_t offset1 = (i12) * args.nb12 + (i13) * args.nb13;

    device const block_q5_K * xq = (device const block_q5_K *) (src0 + offset0);

    device const float4x4 * y4x4[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        y4x4[c] = (device const float4x4 *) (src1 + offset1 + (uint64_t) c * args.nb11) + tx;
    }

    float sumf[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) { sumf[c] = 0.0f; }

    const short sub     = tx & 3;
    const short lo_sh   = (sub >= 2) ? 4 : 0;
    const short q_off0  = 32 * (tx >> 2) + 16 * (tx & 1);
    const short q_off1  = q_off0 + 64; // il + 8 shifts (il>>2) by +2 -> +64 bytes in qs
    const short qh_off  = 16 * (tx & 1);
    const short qh_sh0  = tx >> 1;
    const short qh_sh1  = qh_sh0 + 4;
    const short is0     = (tx >> 2) * 2;
    const short is1     = is0 + 4;
    const short sub_hi  = sub >> 1;

    const int nb = args.ne00 / QK_K;
    for (int ib = 0; ib < nb; ++ib) {
        device const block_q5_K * xb = xq + ib;
        const float d    = float(xb->d);
        const float dmin = float(xb->dmin);
        const uint4 qh_raw = *(device const uint4 *) (xb->qh + qh_off);

        // First half: il = tx (0..7)
        {
            const uint4 lo = (*(device const uint4 *) (xb->qs + q_off0) >> lo_sh) & 0x0F0F0F0Fu;
            const uint4 hi = (qh_raw >> qh_sh0) & 0x01010101u;
            const uint4 q  = lo | (hi << 4);
            const uchar2 sc = get_scale_min_k4_just2(is0, sub_hi, xb->scales);
            const float dl = d    * sc[0];
            const float ml = dmin * sc[1];

            const float4 w0 = float4(as_type<uchar4>(q[0]));
            const float4 w1 = float4(as_type<uchar4>(q[1]));
            const float4 w2 = float4(as_type<uchar4>(q[2]));
            const float4 w3 = float4(as_type<uchar4>(q[3]));

            FOR_UNROLL (short c = 0; c < NC; ++c) {
                const float4x4 yv = y4x4[c][0];
                const float aq = dot(w0, yv[0]) + dot(w1, yv[1]) + dot(w2, yv[2]) + dot(w3, yv[3]);
                const float4 ys = (yv[0] + yv[1]) + (yv[2] + yv[3]);
                const float sy = (ys.x + ys.y) + (ys.z + ys.w);
                sumf[c] = fma(dl, aq, fma(-ml, sy, sumf[c]));
            }
        }

        // Second half: il = tx + 8 (8..15) — reuses d, dmin, qh_raw, scales!
        {
            const uint4 lo = (*(device const uint4 *) (xb->qs + q_off1) >> lo_sh) & 0x0F0F0F0Fu;
            const uint4 hi = (qh_raw >> qh_sh1) & 0x01010101u;
            const uint4 q  = lo | (hi << 4);
            const uchar2 sc = get_scale_min_k4_just2(is1, sub_hi, xb->scales);
            const float dl = d    * sc[0];
            const float ml = dmin * sc[1];

            const float4 w0 = float4(as_type<uchar4>(q[0]));
            const float4 w1 = float4(as_type<uchar4>(q[1]));
            const float4 w2 = float4(as_type<uchar4>(q[2]));
            const float4 w3 = float4(as_type<uchar4>(q[3]));

            FOR_UNROLL (short c = 0; c < NC; ++c) {
                const float4x4 yv = y4x4[c][8];
                const float aq = dot(w0, yv[0]) + dot(w1, yv[1]) + dot(w2, yv[2]) + dot(w3, yv[3]);
                const float4 ys = (yv[0] + yv[1]) + (yv[2] + yv[3]);
                const float sy = (ys.x + ys.y) + (ys.z + ys.w);
                sumf[c] = fma(dl, aq, fma(-ml, sy, sumf[c]));
                y4x4[c] += 16;
            }
        }
    }

    FOR_UNROLL (short c = 0; c < NC; ++c) {
        float tot = sumf[c];
        tot += simd_shuffle_down(tot, 4);
        tot += simd_shuffle_down(tot, 2);
        tot += simd_shuffle_down(tot, 1);
        if (tx == 0 && i01 < args.ne01) {
            device float * dst_f32 = (device float *) dst + (uint64_t) i1m * args.ne0 * args.ne1 + (uint64_t) c * args.ne0;
            dst_f32[i01] = tot;
        }
    }
}

template<int NC>
kernel void kernel_mul_mv_ext_q4_K_sb_f32(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short nypsg = 4;

    const short tx = tiisg & 7;
    const short ty = tiisg >> 3;

    const int i01 = (int) tgpig.x * (nypsg * NSG) + nypsg * (int) sgitg + ty;
    const int i1m = (int) tgpig.z;
    const int i12 = i1m % FC_mul_mv_ne12;
    const int i13 = i1m / FC_mul_mv_ne12;

    const uint64_t offset0 = (uint64_t) min(i01, args.ne01 - 1) * args.nb01 + (i12 / FC_mul_mv_r2) * args.nb02 + (i13 / FC_mul_mv_r3) * args.nb03;
    const uint64_t offset1 = (i12) * args.nb12 + (i13) * args.nb13;

    device const block_q4_K * xq = (device const block_q4_K *) (src0 + offset0);

    device const float4x4 * y4x4[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        y4x4[c] = (device const float4x4 *) (src1 + offset1 + (uint64_t) c * args.nb11) + tx;
    }

    float sumf[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) { sumf[c] = 0.0f; }

    const short sub     = tx & 3;
    const short lo_sh   = (sub >= 2) ? 4 : 0;
    const short q_off0  = 32 * (tx >> 2) + 16 * (tx & 1);
    const short q_off1  = q_off0 + 64;
    const short is0     = (tx >> 2) * 2;
    const short is1     = is0 + 4;
    const short sub_hi  = sub >> 1;

    const int nb = args.ne00 / QK_K;
    for (int ib = 0; ib < nb; ++ib) {
        device const block_q4_K * xb = xq + ib;
        const float d    = float(xb->d);
        const float dmin = float(xb->dmin);

        // First half: il = tx (0..7)
        {
            const uint4 q = (*(device const uint4 *) (xb->qs + q_off0) >> lo_sh) & 0x0F0F0F0Fu;
            const uchar2 sc = get_scale_min_k4_just2(is0, sub_hi, xb->scales);
            const float dl = d    * sc[0];
            const float ml = dmin * sc[1];

            const float4 w0 = float4(as_type<uchar4>(q[0]));
            const float4 w1 = float4(as_type<uchar4>(q[1]));
            const float4 w2 = float4(as_type<uchar4>(q[2]));
            const float4 w3 = float4(as_type<uchar4>(q[3]));

            FOR_UNROLL (short c = 0; c < NC; ++c) {
                const float4x4 yv = y4x4[c][0];
                const float aq = dot(w0, yv[0]) + dot(w1, yv[1]) + dot(w2, yv[2]) + dot(w3, yv[3]);
                const float4 ys = (yv[0] + yv[1]) + (yv[2] + yv[3]);
                const float sy = (ys.x + ys.y) + (ys.z + ys.w);
                sumf[c] = fma(dl, aq, fma(-ml, sy, sumf[c]));
            }
        }

        // Second half: il = tx + 8 (8..15)
        {
            const uint4 q = (*(device const uint4 *) (xb->qs + q_off1) >> lo_sh) & 0x0F0F0F0Fu;
            const uchar2 sc = get_scale_min_k4_just2(is1, sub_hi, xb->scales);
            const float dl = d    * sc[0];
            const float ml = dmin * sc[1];

            const float4 w0 = float4(as_type<uchar4>(q[0]));
            const float4 w1 = float4(as_type<uchar4>(q[1]));
            const float4 w2 = float4(as_type<uchar4>(q[2]));
            const float4 w3 = float4(as_type<uchar4>(q[3]));

            FOR_UNROLL (short c = 0; c < NC; ++c) {
                const float4x4 yv = y4x4[c][8];
                const float aq = dot(w0, yv[0]) + dot(w1, yv[1]) + dot(w2, yv[2]) + dot(w3, yv[3]);
                const float4 ys = (yv[0] + yv[1]) + (yv[2] + yv[3]);
                const float sy = (ys.x + ys.y) + (ys.z + ys.w);
                sumf[c] = fma(dl, aq, fma(-ml, sy, sumf[c]));
                y4x4[c] += 16;
            }
        }
    }

    FOR_UNROLL (short c = 0; c < NC; ++c) {
        float tot = sumf[c];
        tot += simd_shuffle_down(tot, 4);
        tot += simd_shuffle_down(tot, 2);
        tot += simd_shuffle_down(tot, 1);
        if (tx == 0 && i01 < args.ne01) {
            device float * dst_f32 = (device float *) dst + (uint64_t) i1m * args.ne0 * args.ne1 + (uint64_t) c * args.ne0;
            dst_f32[i01] = tot;
        }
    }
}

template<int NC>
kernel void kernel_mul_mv_ext_q6_K_sb_f32(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short nypsg = 4;

    const short tx = tiisg & 7;  // 0..7 -> pairs il0 = (tx&3)+8*(tx>>2) and il1 = il0+4 (identical ql/qh bytes!)
    const short ty = tiisg >> 3; // 0..3 -> row within simdgroup

    const int i01 = (int) tgpig.x * (nypsg * NSG) + nypsg * (int) sgitg + ty;
    const int i1m = (int) tgpig.z;
    const int i12 = i1m % FC_mul_mv_ne12;
    const int i13 = i1m / FC_mul_mv_ne12;

    const uint64_t offset0 = (uint64_t) min(i01, args.ne01 - 1) * args.nb01 + (i12 / FC_mul_mv_r2) * args.nb02 + (i13 / FC_mul_mv_r3) * args.nb03;
    const uint64_t offset1 = (i12) * args.nb12 + (i13) * args.nb13;

    device const block_q6_K * xq = (device const block_q6_K *) (src0 + offset0);

    const short il0    = (tx & 3) + 8 * (tx >> 2); // {0,1,2,3, 8,9,10,11}
    const short il1    = il0 + 4;                  // {4,5,6,7, 12,13,14,15}
    const short ql_off = 64 * (il0 >> 3) + 32 * ((il0 >> 1) & 1) + 16 * (il0 & 1);
    const short qh_off = 32 * (il0 >> 3) + 16 * (il0 & 1);
    const short h_sh0  = 2 * ((il0 >> 1) & 1);     // 0 or 2
    const short h_sh1  = h_sh0 + 4;                // 4 or 6

    device const float4x4 * y4x4[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        y4x4[c] = (device const float4x4 *) (src1 + offset1 + (uint64_t) c * args.nb11) + il0;
    }

    float sumf[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) { sumf[c] = 0.0f; }

    const int nb = args.ne00 / QK_K;
    for (int ib = 0; ib < nb; ++ib) {
        device const block_q6_K * xb = xq + ib;
        const float d = float(xb->d);

        // Read ql (16B) and qh (16B) ONCE for both il0 (low nibble) and il1 = il0+4 (high nibble)
        device const packed_ushort4 * pl = (device const packed_ushort4 *) (xb->ql + ql_off);
        device const packed_ushort4 * ph = (device const packed_ushort4 *) (xb->qh + qh_off);
        const uint4 l = uint4(as_type<uint2>(ushort4(pl[0])), as_type<uint2>(ushort4(pl[1])));
        const uint4 h = uint4(as_type<uint2>(ushort4(ph[0])), as_type<uint2>(ushort4(ph[1])));

        // First half: il0 (low nibble of l, bits h_sh0..h_sh0+1 of h)
        {
            const uint4 q  = (l & 0x0F0F0F0Fu) | (((h >> h_sh0) & 0x03030303u) << 4);
            const float dl = d * float(xb->scales[il0]);
            const float4 w0 = float4(as_type<uchar4>(q[0]));
            const float4 w1 = float4(as_type<uchar4>(q[1]));
            const float4 w2 = float4(as_type<uchar4>(q[2]));
            const float4 w3 = float4(as_type<uchar4>(q[3]));

            FOR_UNROLL (short c = 0; c < NC; ++c) {
                const float4x4 yv = y4x4[c][0];
                const float aq = dot(w0, yv[0]) + dot(w1, yv[1]) + dot(w2, yv[2]) + dot(w3, yv[3]);
                const float4 ys = (yv[0] + yv[1]) + (yv[2] + yv[3]);
                const float sy = (ys.x + ys.y) + (ys.z + ys.w);
                sumf[c] = fma(dl, fma(-32.0f, sy, aq), sumf[c]);
            }
        }

        // Second half: il1 = il0 + 4 (high nibble of l, bits h_sh1..h_sh1+1 of h)
        {
            const uint4 q  = ((l >> 4) & 0x0F0F0F0Fu) | (((h >> h_sh1) & 0x03030303u) << 4);
            const float dl = d * float(xb->scales[il1]);
            const float4 w0 = float4(as_type<uchar4>(q[0]));
            const float4 w1 = float4(as_type<uchar4>(q[1]));
            const float4 w2 = float4(as_type<uchar4>(q[2]));
            const float4 w3 = float4(as_type<uchar4>(q[3]));

            FOR_UNROLL (short c = 0; c < NC; ++c) {
                const float4x4 yv = y4x4[c][4];
                const float aq = dot(w0, yv[0]) + dot(w1, yv[1]) + dot(w2, yv[2]) + dot(w3, yv[3]);
                const float4 ys = (yv[0] + yv[1]) + (yv[2] + yv[3]);
                const float sy = (ys.x + ys.y) + (ys.z + ys.w);
                sumf[c] = fma(dl, fma(-32.0f, sy, aq), sumf[c]);
                y4x4[c] += 16;
            }
        }
    }

    FOR_UNROLL (short c = 0; c < NC; ++c) {
        float tot = sumf[c];
        tot += simd_shuffle_down(tot, 4);
        tot += simd_shuffle_down(tot, 2);
        tot += simd_shuffle_down(tot, 1);
        if (tx == 0 && i01 < args.ne01) {
            device float * dst_f32 = (device float *) dst + (uint64_t) i1m * args.ne0 * args.ne1 + (uint64_t) c * args.ne0;
            dst_f32[i01] = tot;
        }
    }
}

typedef decltype(kernel_mul_mv_ext_q5_K_sb_f32<2>) kernel_mul_mv_ext_kq_sb_t;
template [[host_name("kernel_mul_mv_ext_q5_K_sb_f32_r1_2")]] kernel kernel_mul_mv_ext_kq_sb_t kernel_mul_mv_ext_q5_K_sb_f32<2>;
template [[host_name("kernel_mul_mv_ext_q5_K_sb_f32_r1_3")]] kernel kernel_mul_mv_ext_kq_sb_t kernel_mul_mv_ext_q5_K_sb_f32<3>;
template [[host_name("kernel_mul_mv_ext_q5_K_sb_f32_r1_4")]] kernel kernel_mul_mv_ext_kq_sb_t kernel_mul_mv_ext_q5_K_sb_f32<4>;
template [[host_name("kernel_mul_mv_ext_q4_K_sb_f32_r1_2")]] kernel kernel_mul_mv_ext_kq_sb_t kernel_mul_mv_ext_q4_K_sb_f32<2>;
template [[host_name("kernel_mul_mv_ext_q4_K_sb_f32_r1_3")]] kernel kernel_mul_mv_ext_kq_sb_t kernel_mul_mv_ext_q4_K_sb_f32<3>;
template [[host_name("kernel_mul_mv_ext_q4_K_sb_f32_r1_4")]] kernel kernel_mul_mv_ext_kq_sb_t kernel_mul_mv_ext_q4_K_sb_f32<4>;
template [[host_name("kernel_mul_mv_ext_q6_K_sb_f32_r1_2")]] kernel kernel_mul_mv_ext_kq_sb_t kernel_mul_mv_ext_q6_K_sb_f32<2>;
template [[host_name("kernel_mul_mv_ext_q6_K_sb_f32_r1_3")]] kernel kernel_mul_mv_ext_kq_sb_t kernel_mul_mv_ext_q6_K_sb_f32<3>;
template [[host_name("kernel_mul_mv_ext_q6_K_sb_f32_r1_4")]] kernel kernel_mul_mv_ext_kq_sb_t kernel_mul_mv_ext_q6_K_sb_f32<4>;

// =================================================================================================
// 4-bit LUT Stage-1 Q1_0 shortlist kernel (GGML_METAL_SHORTLIST_LUT=1, T=1..4)
// Precomputes 16-entry half LUT per 4-weight group in TG memory (padded to 18 halfs = bank-conflict-free!),
// amortized across 32 rows/TG: 4 LUT lookups + 3 half adds per 16 weights (~15x fewer ALU ops).
// =================================================================================================

template<int NT_COL>
kernel void kernel_head_shortlist_stage1_q1_0_lut_f32(
        constant ggml_metal_kargs_head_shortlist & args,
        device const char * src0_s1,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr int NSG = 4;
    constexpr int NR0 = 8;
    // T<=2: 16-entry LUT (4.5 / 9.0 KiB, zero sign-flip ALU, 4B-aligned);
    // T>=3: 8-entry antisymmetric LUT (6.75 / 9.0 KiB -> 3 TGs/core at T=4 instead of 1!)
    constexpr bool HALF_LUT = (NT_COL >= 3);
    constexpr int  LUT_STRIDE = HALF_LUT ? 9 : 18;

    threadgroup half sh_lut[NT_COL][128][LUT_STRIDE];

    const int tid = (int) sgitg * 32 + (int) tiisg;
    const int first_row = ((int) tgpig.x * NSG + (int) sgitg) * NR0;

    const int ib_local = (int) (tiisg >> 3); // 0..3 blocks per 512-chunk
    const int iq       = (int) (tiisg & 7);  // 0..7 ushort (16 weights) per block
    const int g_base   = (int) tiisg * 4;    // 4 groups of 4 weights

    float sumf[NT_COL][NR0];
    FOR_UNROLL (int t = 0; t < NT_COL; ++t) {
        FOR_UNROLL (int r = 0; r < NR0; ++r) {
            sumf[t][r] = 0.0f;
        }
    }

    const int n_chunks = args.ne00 / 512;

    for (int ch = 0; ch < n_chunks; ++ch) {
        FOR_UNROLL (int t = 0; t < NT_COL; ++t) {
            device const float4 * y_src = (device const float4 *) (src1 + (uint64_t) t * args.nb11) + ch * 128;
            const float4 v = y_src[tid];
            const half x0 = half(v.x), x1 = half(v.y), x2 = half(v.z), x3 = half(v.w);
            const half a0 = -x0 - x1, a1 = x0 - x1, a2 = -x0 + x1, a3 = x0 + x1;
            const half b0 = -x2 - x3, b1 = x2 - x3;
            threadgroup half * lp = sh_lut[t][tid];
            lp[0] = a0 + b0; lp[1] = a1 + b0; lp[2] = a2 + b0; lp[3] = a3 + b0;
            lp[4] = a0 + b1; lp[5] = a1 + b1; lp[6] = a2 + b1; lp[7] = a3 + b1;
            if (!HALF_LUT) {
                const half b2 = -x2 + x3, b3 = x2 + x3;
                lp[ 8] = a0 + b2; lp[ 9] = a1 + b2; lp[10] = a2 + b2; lp[11] = a3 + b2;
                lp[12] = a0 + b3; lp[13] = a1 + b3; lp[14] = a2 + b3; lp[15] = a3 + b3;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (first_row < args.ne01) {
            const int blk = ch * 4 + ib_local;
            FOR_UNROLL (int r = 0; r < NR0; ++r) {
                const int row = min(first_row + r, args.ne01 - 1);
                device const block_q1_0 * xb = (device const block_q1_0 *) (src0_s1 + (uint64_t) row * args.nb01_s1) + blk;
                const float d = float(xb->d);
                const ushort qs = ((device const ushort *) xb->qs)[iq];
                const ushort n0 =  qs        & 0xFu;
                const ushort n1 = (qs >>  4) & 0xFu;
                const ushort n2 = (qs >>  8) & 0xFu;
                const ushort n3 = (qs >> 12);
                if (HALF_LUT) {
                    const ushort i0 = (n0 & 8u) ? (n0 ^ 0xFu) : n0;
                    const ushort i1 = (n1 & 8u) ? (n1 ^ 0xFu) : n1;
                    const ushort i2 = (n2 & 8u) ? (n2 ^ 0xFu) : n2;
                    const ushort i3 = (n3 & 8u) ? (n3 ^ 0xFu) : n3;
                    const ushort s0 = (n0 & 8u) << 12;
                    const ushort s1 = (n1 & 8u) << 12;
                    const ushort s2 = (n2 & 8u) << 12;
                    const ushort s3 = (n3 & 8u) << 12;

                    FOR_UNROLL (int t = 0; t < NT_COL; ++t) {
                        const half v0 = as_type<half>(ushort(as_type<ushort>(sh_lut[t][g_base + 0][i0]) ^ s0));
                        const half v1 = as_type<half>(ushort(as_type<ushort>(sh_lut[t][g_base + 1][i1]) ^ s1));
                        const half v2 = as_type<half>(ushort(as_type<ushort>(sh_lut[t][g_base + 2][i2]) ^ s2));
                        const half v3 = as_type<half>(ushort(as_type<ushort>(sh_lut[t][g_base + 3][i3]) ^ s3));
                        const half acc = (v0 + v1) + (v2 + v3);
                        sumf[t][r] = fma(d, float(acc), sumf[t][r]);
                    }
                } else {
                    FOR_UNROLL (int t = 0; t < NT_COL; ++t) {
                        const half acc = (sh_lut[t][g_base + 0][n0] + sh_lut[t][g_base + 1][n1])
                                       + (sh_lut[t][g_base + 2][n2] + sh_lut[t][g_base + 3][n3]);
                        sumf[t][r] = fma(d, float(acc), sumf[t][r]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (first_row < args.ne01) {
        FOR_UNROLL (int t = 0; t < NT_COL; ++t) {
            device float * dst_col = (device float *) (dst + (uint64_t) t * args.nb1);
            FOR_UNROLL (int r = 0; r < NR0; ++r) {
                const float tot = simd_sum(sumf[t][r]);
                if (tiisg == 0 && first_row + r < args.ne01) {
                    dst_col[first_row + r] = tot;
                }
            }
        }
    }
}

typedef decltype(kernel_head_shortlist_stage1_q1_0_lut_f32<1>) kernel_head_shortlist_stage1_q1_0_lut_t;
template [[host_name("kernel_head_shortlist_stage1_q1_0_lut_f32_t1")]] kernel kernel_head_shortlist_stage1_q1_0_lut_t kernel_head_shortlist_stage1_q1_0_lut_f32<1>;
template [[host_name("kernel_head_shortlist_stage1_q1_0_lut_f32_t2")]] kernel kernel_head_shortlist_stage1_q1_0_lut_t kernel_head_shortlist_stage1_q1_0_lut_f32<2>;
template [[host_name("kernel_head_shortlist_stage1_q1_0_lut_f32_t3")]] kernel kernel_head_shortlist_stage1_q1_0_lut_t kernel_head_shortlist_stage1_q1_0_lut_f32<3>;
template [[host_name("kernel_head_shortlist_stage1_q1_0_lut_f32_t4")]] kernel kernel_head_shortlist_stage1_q1_0_lut_t kernel_head_shortlist_stage1_q1_0_lut_f32<4>;
