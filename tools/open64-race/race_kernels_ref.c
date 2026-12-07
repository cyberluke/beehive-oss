#include "open64_race_abi.h"

#include <math.h>
#include <string.h>

/*
 * Pure C99 scalar reference oracle for all 9 Wukong/KVarN/Ternary/GDN kernel families.
 * Compiles identically with opencc, clang, gcc, clang-cl, and MSVC.
 */

static float race_max_abs_f32(const float * x, int n) {
    float m = 0.0f;
    int i;
    for (i = 0; i < n; ++i) {
        float ax = x[i] < 0.0f ? -x[i] : x[i];
        if (ax > m) m = ax;
    }
    return m;
}

static int race_round_i32(float x) {
    return (int) (x >= 0.0f ? x + 0.5f : x - 0.5f);
}

/* 1. C-27 VPPERM PTQ1_0 x16 GEMV (exact scalar match to wukong_c27_gemv_ptq1_0_x16) */
static void c27_unpack_oct_row(const uint8_t oct[5][16], int r, uint8_t out8[8]) {
    uint8_t p0 = oct[0][r];
    uint8_t p1 = oct[1][r];
    uint8_t p2 = oct[2][r];
    uint8_t p3 = oct[3][r];
    uint8_t p4 = oct[4][r];
    out8[0] = (uint8_t) (p0 & 0x1Fu);
    out8[1] = (uint8_t) (((p0 >> 5) | (p1 << 3)) & 0x1Fu);
    out8[2] = (uint8_t) ((p1 >> 2) & 0x1Fu);
    out8[3] = (uint8_t) (((p1 >> 7) | (p2 << 1)) & 0x1Fu);
    out8[4] = (uint8_t) (((p2 >> 4) | (p3 << 4)) & 0x1Fu);
    out8[5] = (uint8_t) ((p3 >> 1) & 0x1Fu);
    out8[6] = (uint8_t) (((p3 >> 6) | (p4 << 2)) & 0x1Fu);
    out8[7] = (uint8_t) ((p4 >> 3) & 0x1Fu);
}

static void c27_unpack_tail4_row(const uint8_t tail4[3][16], int r, uint8_t out4[4]) {
    uint8_t p0 = tail4[0][r];
    uint8_t p1 = tail4[1][r];
    uint8_t p2 = tail4[2][r];
    out4[0] = (uint8_t) (p0 & 0x1Fu);
    out4[1] = (uint8_t) (((p0 >> 5) | (p1 << 3)) & 0x1Fu);
    out4[2] = (uint8_t) ((p1 >> 2) & 0x1Fu);
    out4[3] = (uint8_t) (((p1 >> 7) | (p2 << 1)) & 0x1Fu);
}

static void ref_gemv_ptq1_0_c27x16(
    int n, float * s, const race_block_ptq1_0_c27x16 * vx,
    const race_block_q8_0 * vy, const race_c27_triplet_lut * lut, int nc) {
    const int nb = n / RACE_QK_PTQ1_0;
    int col;
    for (col = 0; col < nc; col += 16) {
        const race_block_ptq1_0_c27x16 * bx = vx + (size_t) (col / 16) * (size_t) nb;
        float sumf[16];
        int r, b, o, sb, k;
        for (r = 0; r < 16; ++r) sumf[r] = 0.0f;
        for (b = 0; b < nb; ++b) {
            const race_c27_triplet_lut * blut = lut + (size_t) b * 44;
            const race_block_q8_0 * by = vy + (size_t) b * 4;
            uint8_t idx[16][44];
            for (r = 0; r < 16; ++r) {
                for (o = 0; o < 5; ++o) {
                    c27_unpack_oct_row(bx[b].octs[o], r, &idx[r][o * 8]);
                }
                c27_unpack_tail4_row(bx[b].tail4, r, &idx[r][40]);
            }
            for (r = 0; r < 16; ++r) {
                const float d0 = race_fp16_to_fp32(bx[b].d[r]);
                for (sb = 0; sb < 4; ++sb) {
                    int32_t isum = 0;
                    for (k = 0; k < 11; ++k) {
                        const race_c27_triplet_lut * L = &blut[sb * 11 + k];
                        const uint8_t ix = idx[r][sb * 11 + k];
                        isum += (int16_t) ((uint16_t) L->lo[ix] | ((uint16_t) L->hi[ix] << 8));
                    }
                    sumf[r] += d0 * race_fp16_to_fp32(by[sb].d) * (float) isum;
                }
            }
        }
        for (r = 0; r < 16; ++r) s[col + r] = sumf[r];
    }
}

/* 2. Packed ternary dot PQ2_0 4x4 GEMV (exact scalar match to ggml_gemv_pq2_0_4x4_q8_0) */
static void ref_gemv_pq2_0_4x4(
    int n, float * s, const race_block_pq2_0x4 * vx,
    const race_block_q8_0 * vy, int nc) {
    const int nb = n / RACE_QK_PQ2_0;
    int col;
    for (col = 0; col < nc; col += 4) {
        const race_block_pq2_0x4 * bx = vx + (size_t) (col / 4) * (size_t) nb;
        float sumf[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        int b, sb, r, j, k;
        for (b = 0; b < nb; ++b) {
            for (sb = 0; sb < 4; ++sb) {
                const race_block_q8_0 * yb = &vy[b * 4 + sb];
                const float d1 = race_fp16_to_fp32(yb->d);
                for (r = 0; r < 4; ++r) {
                    int32_t isum = 0;
                    for (j = 0; j < 2; ++j) {
                        const uint8_t * qs = &bx[b].qs[(sb * 2 + j) * 16 + r * 4];
                        for (k = 0; k < 4; ++k) {
                            const int w0 = (int) ((qs[0] >> (2 * k)) & 3u) - 1;
                            const int w1 = (int) ((qs[1] >> (2 * k)) & 3u) - 1;
                            const int w2 = (int) ((qs[2] >> (2 * k)) & 3u) - 1;
                            const int w3 = (int) ((qs[3] >> (2 * k)) & 3u) - 1;
                            isum += w0 * (int) yb->qs[j * 16 + k * 4 + 0];
                            isum += w1 * (int) yb->qs[j * 16 + k * 4 + 1];
                            isum += w2 * (int) yb->qs[j * 16 + k * 4 + 2];
                            isum += w3 * (int) yb->qs[j * 16 + k * 4 + 3];
                        }
                    }
                    sumf[r] += race_fp16_to_fp32(bx[b].d[r]) * d1 * (float) isum;
                }
            }
        }
        for (r = 0; r < 4; ++r) s[col + r] = sumf[r];
    }
}

/* 3. Q4_K 4x4 GEMV (exact scalar match to ggml_gemv_q4_K_4x4_q8_K_generic) */
static void ref_gemv_q4_k_4x4(
    int n, float * s, const race_block_q4_Kx4 * vx,
    const race_block_q8_K * vy, int nc) {
    const int nb = n / RACE_QK_K;
    int x;
    for (x = 0; x < nc / 4; ++x) {
        const race_block_q4_Kx4 * b_ptr = vx + (size_t) x * (size_t) nb;
        float sumf[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        int l, col, sb, k, j;
        for (l = 0; l < nb; ++l) {
            const float da = vy[l].d;
            uint8_t sc[4][8], mn[4][8];
            for (col = 0; col < 4; ++col) {
                const uint8_t * s0 = b_ptr[l].scales;
                for (j = 0; j < 4; ++j) {
                    sc[col][j] = s0[j * 4 + col] & 63u;
                    mn[col][j] = s0[(j + 4) * 4 + col] & 63u;
                }
                for (j = 0; j < 4; ++j) {
                    sc[col][j + 4] = (uint8_t) ((s0[(j + 8) * 4 + col] & 15u) | ((s0[j * 4 + col] >> 6) << 4));
                    mn[col][j + 4] = (uint8_t) ((s0[(j + 8) * 4 + col] >> 4)  | ((s0[(j + 4) * 4 + col] >> 6) << 4));
                }
            }
            for (col = 0; col < 4; ++col) {
                const float d  = da * race_fp16_to_fp32(b_ptr[l].d[col]);
                const float dm = da * race_fp16_to_fp32(b_ptr[l].dmin[col]);
                int32_t acc_s = 0;
                int32_t acc_m = 0;
                for (sb = 0; sb < 4; ++sb) {
                    const uint8_t * qp = b_ptr[l].qs + sb * 128;
                    const int8_t  * ap = vy[l].qs + sb * 64;
                    int32_t sum_lo = 0, sum_hi = 0;
                    for (k = 0; k < 8; ++k) {
                        for (j = 0; j < 4; ++j) {
                            const uint8_t b = qp[k * 16 + col * 4 + j];
                            sum_lo += (int32_t) (b & 0x0Fu) * (int32_t) ap[k * 4 + j];
                            sum_hi += (int32_t) (b >> 4)    * (int32_t) ap[32 + k * 4 + j];
                        }
                    }
                    acc_s += sum_lo * (int32_t) sc[col][sb * 2 + 0] + sum_hi * (int32_t) sc[col][sb * 2 + 1];
                    acc_m += ((int32_t) vy[l].bsums[sb * 4 + 0] + (int32_t) vy[l].bsums[sb * 4 + 1]) * (int32_t) mn[col][sb * 2 + 0]
                           + ((int32_t) vy[l].bsums[sb * 4 + 2] + (int32_t) vy[l].bsums[sb * 4 + 3]) * (int32_t) mn[col][sb * 2 + 1];
                }
                sumf[col] += d * (float) acc_s - dm * (float) acc_m;
            }
        }
        for (col = 0; col < 4; ++col) s[x * 4 + col] = sumf[col];
    }
}

/* 4. Q6_K 4x4 GEMV (exact scalar match to ggml_gemv_q6_K_4x4_q8_K_generic) */
static void ref_gemv_q6_k_4x4(
    int n, float * s, const race_block_q6_Kx4 * vx,
    const race_block_q8_K * vy, int nc) {
    const int nb = n / RACE_QK_K;
    int x;
    for (x = 0; x < nc / 4; ++x) {
        const race_block_q6_Kx4 * b_ptr = vx + (size_t) x * (size_t) nb;
        float sumf[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        int l, col, half, g, j;
        for (l = 0; l < nb; ++l) {
            const float da = vy[l].d;
            for (col = 0; col < 4; ++col) {
                int32_t iacc = 0;
                for (half = 0; half < 2; ++half) {
                    const uint8_t * ql = b_ptr[l].ql + half * 256;
                    const uint8_t * qh = b_ptr[l].qh + half * 128;
                    const int8_t  * sc = b_ptr[l].scales + half * 32;
                    const int8_t  * aq = vy[l].qs + half * 128;
                    for (g = 0; g < 8; ++g) {
                        const int32_t sc0 = sc[0  + g];
                        const int32_t sc1 = sc[8  + g];
                        const int32_t sc2 = sc[16 + g];
                        const int32_t sc3 = sc[24 + g];
                        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                        const uint8_t * ql0 = ql + (0 + g) * 16 + col * 4;
                        const uint8_t * ql1 = ql + (8 + g) * 16 + col * 4;
                        const uint8_t * qhp = qh + g * 16 + col * 4;
                        for (j = 0; j < 4; ++j) {
                            const int32_t q0 = ((int32_t) (ql0[j] & 0x0Fu) | ((int32_t) (qhp[j] & 0x03u) << 4)) - 32;
                            const int32_t q1 = ((int32_t) (ql1[j] & 0x0Fu) | ((int32_t) ((qhp[j] >> 2) & 0x03u) << 4)) - 32;
                            const int32_t q2 = ((int32_t) (ql0[j] >> 4)    | ((int32_t) ((qhp[j] >> 4) & 0x03u) << 4)) - 32;
                            const int32_t q3 = ((int32_t) (ql1[j] >> 4)    | ((int32_t) ((qhp[j] >> 6) & 0x03u) << 4)) - 32;
                            d0 += q0 * (int32_t) aq[0  + g * 4 + j];
                            d1 += q1 * (int32_t) aq[32 + g * 4 + j];
                            d2 += q2 * (int32_t) aq[64 + g * 4 + j];
                            d3 += q3 * (int32_t) aq[96 + g * 4 + j];
                        }
                        iacc += d0 * sc0 + d1 * sc1 + d2 * sc2 + d3 * sc3;
                    }
                }
                sumf[col] += da * race_fp16_to_fp32(b_ptr[l].d[col]) * (float) iacc;
            }
        }
        for (col = 0; col < 4; ++col) s[x * 4 + col] = sumf[col];
    }
}

/* 5. Q8_0 4x4 GEMV (exact scalar match to ggml_gemv_q8_0_4x4_q8_0_generic) */
static void ref_gemv_q8_0_4x4(
    int n, float * s, const race_block_q8_0x4 * vx,
    const race_block_q8_0 * vy, int nc) {
    const int nb = n / RACE_QK8_0;
    int x;
    for (x = 0; x < nc / 4; ++x) {
        const race_block_q8_0x4 * b_ptr = vx + (size_t) x * (size_t) nb;
        float sumf[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        int l, col, k, j;
        for (l = 0; l < nb; ++l) {
            const float da = race_fp16_to_fp32(vy[l].d);
            for (col = 0; col < 4; ++col) {
                int32_t isum = 0;
                for (k = 0; k < 8; ++k) {
                    for (j = 0; j < 4; ++j) {
                        isum += (int32_t) b_ptr[l].qs[k * 16 + col * 4 + j] * (int32_t) vy[l].qs[k * 4 + j];
                    }
                }
                sumf[col] += da * race_fp16_to_fp32(b_ptr[l].d[col]) * (float) isum;
            }
        }
        for (col = 0; col < 4; ++col) s[x * 4 + col] = sumf[col];
    }
}

/* 6a. FWHT-512 F32 (out = (1/sqrt(512)) * H_512 * (signs ? signs * src : src)) */
static void ref_fwht_512_block(float * buf) {
    int len, i, j;
    for (len = 1; len < RACE_FWHT_BLK; len <<= 1) {
        for (i = 0; i < RACE_FWHT_BLK; i += (len << 1)) {
            for (j = 0; j < len; ++j) {
                float u = buf[i + j];
                float v = buf[i + j + len];
                buf[i + j]       = u + v;
                buf[i + j + len] = u - v;
            }
        }
    }
}

static void ref_fwht_512_f32(int n_elems, float * dst, const float * src, const float * signs) {
    const float inv_sqrt_512 = 1.0f / 22.62741699796952f;
    int off, i;
    for (off = 0; off < n_elems; off += RACE_FWHT_BLK) {
        float tmp[RACE_FWHT_BLK];
        if (signs) {
            for (i = 0; i < RACE_FWHT_BLK; ++i) tmp[i] = src[off + i] * signs[off + i];
        } else {
            for (i = 0; i < RACE_FWHT_BLK; ++i) tmp[i] = src[off + i];
        }
        ref_fwht_512_block(tmp);
        for (i = 0; i < RACE_FWHT_BLK; ++i) dst[off + i] = tmp[i] * inv_sqrt_512;
    }
}

/* 6b. Fused Sign + FWHT-512 -> Q8_0 (folds 1/sqrt(512) into block_q8_0.d) */
static void ref_fwht_512_q8_0(int n_elems, race_block_q8_0 * dst, const float * src, const float * signs) {
    const float inv_sqrt_512 = 1.0f / 22.62741699796952f;
    int off, i, g;
    for (off = 0; off < n_elems; off += RACE_FWHT_BLK) {
        float tmp[RACE_FWHT_BLK];
        race_block_q8_0 * out_blks = dst + (off / RACE_QK8_0);
        if (signs) {
            for (i = 0; i < RACE_FWHT_BLK; ++i) tmp[i] = src[off + i] * signs[off + i];
        } else {
            for (i = 0; i < RACE_FWHT_BLK; ++i) tmp[i] = src[off + i];
        }
        ref_fwht_512_block(tmp);
        for (g = 0; g < 16; ++g) {
            const float * blk = tmp + g * 32;
            float amax = race_max_abs_f32(blk, 32);
            float d = (amax * inv_sqrt_512) / 127.0f;
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            out_blks[g].d = race_fp32_to_fp16(d);
            for (i = 0; i < 32; ++i) {
                int q = race_round_i32(blk[i] * id);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                out_blks[g].qs[i] = (int8_t) q;
            }
        }
    }
}

/* 7. KVarN4 8-token record-blocked QK + PV step */
static void ref_kvarn4_rb_qk_pv(
    const race_kvarn4_record_128 * k_rec,
    const race_kvarn4_record_128 * v_rec,
    int pos8,
    int gqa,
    const float * Q_scaled,
    const float * k_bias,
    const float * k_other,
    const float * v_scale,
    const float * v_zp,
    float * M_rec,
    float * S_rec,
    float * zp_sum,
    float * acc_rec) {
    int g, b, d;
    for (g = 0; g < gqa; ++g) {
        const float * qg = Q_scaled + g * RACE_KVARN_GROUP;
        float scores[8];
        float m_blk = -1e30f;
        for (b = 0; b < 8; ++b) {
            const int p = pos8 + b;
            const int byte_off = p >> 1;
            const int shift = (p & 1) * 4;
            float dot = 0.0f;
            for (d = 0; d < RACE_KVARN_GROUP; ++d) {
                const uint8_t q4 = (k_rec->payload[d * 64 + byte_off] >> shift) & 0x0Fu;
                dot += qg[d] * (float) q4;
            }
            scores[b] = (dot + k_bias[g]) * k_other[p];
            if (scores[b] > m_blk) m_blk = scores[b];
        }
        {
            const float prev_m = M_rec[g];
            const float next_m = (prev_m > m_blk) ? prev_m : m_blk;
            const float old_s  = (prev_m <= -1e29f) ? 0.0f : expf(prev_m - next_m);
            float w[8];
            float sw = 0.0f;
            if (prev_m > -1e29f && old_s != 1.0f) {
                for (d = 0; d < RACE_KVARN_GROUP; ++d) {
                    acc_rec[g * RACE_KVARN_GROUP + d] *= old_s;
                }
                zp_sum[g] *= old_s;
                S_rec[g]  *= old_s;
            }
            M_rec[g] = next_m;
            for (b = 0; b < 8; ++b) {
                w[b] = expf(scores[b] - next_m);
                sw += w[b];
            }
            S_rec[g] += sw;
            for (b = 0; b < 8; ++b) {
                const int p = pos8 + b;
                const uint8_t * vrow = v_rec->payload + p * 64;
                const float w_sc = w[b] * v_scale[p];
                zp_sum[g] += w[b] * v_zp[p];
                for (d = 0; d < RACE_KVARN_GROUP; d += 2) {
                    const uint8_t byte = vrow[d >> 1];
                    acc_rec[g * RACE_KVARN_GROUP + d + 0] += w_sc * (float) (byte & 0x0Fu);
                    acc_rec[g * RACE_KVARN_GROUP + d + 1] += w_sc * (float) (byte >> 4);
                }
            }
        }
    }
}

/* 8. KVarN4 16-token integer QK dot product */
static void ref_kvarn4_int_qk(
    const race_kvarn4_record_128 * k_rec,
    int pos16,
    int gqa,
    const int8_t * q_i8,
    const float * q_scale,
    const float * k_bias,
    const float * k_other,
    float * raw_dot_out) {
    int g, b, d;
    for (g = 0; g < gqa; ++g) {
        const int8_t * qg = q_i8 + g * RACE_KVARN_GROUP;
        const float qsc = q_scale[g];
        const float kb  = k_bias[g];
        for (b = 0; b < 16; ++b) {
            const int p = pos16 + b;
            const int byte_off = p >> 1;
            const int shift = (p & 1) * 4;
            int32_t idot = 0;
            for (d = 0; d < RACE_KVARN_GROUP; ++d) {
                const uint8_t q4 = (k_rec->payload[d * 64 + byte_off] >> shift) & 0x0Fu;
                idot += (int32_t) qg[d] * (int32_t) q4;
            }
            raw_dot_out[g * 16 + b] = ((float) idot * qsc + kb) * k_other[p];
        }
    }
}

/* 9. Gated DeltaNet single-head single-step state update */
static void ref_gdn_state_update(
    int head_size,
    float * S,
    float * attn_out,
    const float * k,
    const float * v,
    const float * q,
    float g_exp,
    float beta,
    float scale) {
    float kq_dot = 0.0f;
    int i, j;
    for (i = 0; i < head_size; ++i) {
        kq_dot += k[i] * q[i];
    }
    for (j = 0; j < head_size; ++j) {
        float * row = S + (size_t) j * (size_t) head_size;
        float sk = 0.0f;
        float sq = 0.0f;
        float delta;
        for (i = 0; i < head_size; ++i) {
            const float sij = row[i];
            sk += sij * k[i];
            sq += sij * q[i];
        }
        delta = (v[j] - g_exp * sk) * beta;
        attn_out[j] = (g_exp * sq + delta * kq_dot) * scale;
        for (i = 0; i < head_size; ++i) {
            row[i] = g_exp * row[i] + delta * k[i];
        }
    }
}

static const beehive_race_kernels_v1 g_ref_kernels = {
    BEEHIVE_RACE_ABI_VERSION,
    "ref-c99",
    "scalar-c99-oracle",
    ref_gemv_ptq1_0_c27x16,
    ref_gemv_pq2_0_4x4,
    ref_gemv_q4_k_4x4,
    ref_gemv_q6_k_4x4,
    ref_gemv_q8_0_4x4,
    ref_fwht_512_f32,
    ref_fwht_512_q8_0,
    ref_kvarn4_rb_qk_pv,
    ref_kvarn4_int_qk,
    ref_gdn_state_update
};

const beehive_race_kernels_v1 * beehive_race_get_kernels_ref(void) {
    return &g_ref_kernels;
}
