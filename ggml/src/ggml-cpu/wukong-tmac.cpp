#include "wukong-tmac.h"

#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "ggml-quants.h"
#include "quants.h"
#include "repack.h"
#include "simd-mappings.h"
#include "wukong-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#    if defined(_MSC_VER)
#        include <intrin.h>
#    else
#        include <x86intrin.h>
#    endif
#endif

static inline float tmac_fp16_to_fp32(ggml_half h) {
    return GGML_CPU_FP16_TO_FP32(h);
}

#if defined(__SSSE3__) || defined(__AVX__)
static inline __m128 tmac_load_f16x4_128(const ggml_half * d) {
#if defined(__F16C__)
    return _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) d));
#else
    return _mm_set_ps(tmac_fp16_to_fp32(d[3]), tmac_fp16_to_fp32(d[2]),
                      tmac_fp16_to_fp32(d[1]), tmac_fp16_to_fp32(d[0]));
#endif
}

// Transpose four 4x4 byte blocks (r=0..3, 4..7, 8..11, 12..15) into 2 packed XMMs:
//   out_ev: low 64b = sb_lo even rows [0,2,4,6,8,10,12,14], high 64b = sb_hi even rows
//   out_od: low 64b = sb_lo odd  rows [1,3,5,7,9,11,13,15], high 64b = sb_hi odd  rows
static inline void tmac_pack_4x4_ev_od(
        const __m128i g0, const __m128i g1, const __m128i g2, const __m128i g3,
        __m128i & out_01_ev, __m128i & out_23_ev,
        __m128i & out_01_od, __m128i & out_23_od) {
    const __m128i shuf_eo = _mm_set_epi8(15, 7, 14, 6, 13, 5, 12, 4, 11, 3, 10, 2, 9, 1, 8, 0);
    const __m128i t0 = _mm_shuffle_epi8(g0, shuf_eo);
    const __m128i t1 = _mm_shuffle_epi8(g1, shuf_eo);
    const __m128i t2 = _mm_shuffle_epi8(g2, shuf_eo);
    const __m128i t3 = _mm_shuffle_epi8(g3, shuf_eo);
    const __m128i e01 = _mm_unpacklo_epi16(t0, t1);
    const __m128i e23 = _mm_unpacklo_epi16(t2, t3);
    const __m128i o01 = _mm_unpackhi_epi16(t0, t1);
    const __m128i o23 = _mm_unpackhi_epi16(t2, t3);
    out_01_ev = _mm_unpacklo_epi32(e01, e23);
    out_23_ev = _mm_unpackhi_epi32(e01, e23);
    out_01_od = _mm_unpacklo_epi32(o01, o23);
    out_23_od = _mm_unpackhi_epi32(o01, o23);
}

static inline void tmac_load_12b_4rows_xmm(
        const uint8_t * base, __m128i & w0, __m128i & w1, __m128i & w2) {
    // Load 4 rows x 12 bytes (caller guarantees >=4 bytes readable past row 3, e.g., bp[] follows scales[]).
    const __m128i r0 = _mm_loadu_si128((const __m128i *) (base +  0));
    const __m128i r1 = _mm_loadu_si128((const __m128i *) (base + 12));
    const __m128i r2 = _mm_loadu_si128((const __m128i *) (base + 24));
    const __m128i r3 = _mm_loadu_si128((const __m128i *) (base + 36));
    const __m128i t0 = _mm_unpacklo_epi32(r0, r1); // [r0.w0, r1.w0, r0.w1, r1.w1]
    const __m128i t1 = _mm_unpacklo_epi32(r2, r3); // [r2.w0, r3.w0, r2.w1, r3.w1]
    const __m128i t2 = _mm_unpackhi_epi32(r0, r1); // [r0.w2, r1.w2, ...]
    const __m128i t3 = _mm_unpackhi_epi32(r2, r3); // [r2.w2, r3.w2, ...]
    w0 = _mm_unpacklo_epi64(t0, t1);
    w1 = _mm_unpackhi_epi64(t0, t1);
    w2 = _mm_unpacklo_epi64(t2, t3);
}
#endif

static inline void decode_q4k_scales_row(const uint8_t * sc, uint8_t * s8, uint8_t * m8) {
    for (int j = 0; j < 4; ++j) {
        s8[j]     = sc[j] & 63;
        m8[j]     = sc[j + 4] & 63;
        s8[j + 4] = (sc[j + 8] & 0x0F) | ((sc[j]     >> 6) << 4);
        m8[j + 4] = (sc[j + 8] >> 4)   | ((sc[j + 4] >> 6) << 4);
    }
}

static inline void decode_q3k_scales_row(const uint8_t * sc, int8_t * out16) {
    uint32_t aux[3];
    std::memcpy(aux, sc, 12);
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    const uint32_t words[4] = {
        (aux[0] & kmask2)        | (((aux[2] >> 0) & kmask1) << 4),
        (aux[1] & kmask2)        | (((aux[2] >> 2) & kmask1) << 4),
        ((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4),
        ((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4),
    };
    for (int w = 0; w < 4; ++w) {
        for (int k = 0; k < 4; ++k) {
            out16[w * 4 + k] = (int8_t) ((int) ((words[w] >> (k * 8)) & 0xFFu) - 32);
        }
    }
}

void wukong_tmac_pack_q4_Kx16(const block_q4_K * src_16_rows_blk, int64_t row_stride_blocks, block_tmac_q4_Kx16 * dst) {
    std::memset(dst->bp, 0, sizeof(dst->bp));
    for (int row = 0; row < 16; ++row) {
        const block_q4_K & b = src_16_rows_blk[(size_t) row * row_stride_blocks];
        dst->d[row]    = b.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
        dst->dmin[row] = b.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
        std::memcpy(&dst->scales[row * K_SCALE_SIZE], b.scales, K_SCALE_SIZE);

        const int r_byte  = row >> 1;
        const int r_shift = (row & 1) * 4;

        for (int sb = 0; sb < 4; ++sb) {
            for (int sub = 0; sub < 2; ++sub) {
                for (int k = 0; k < 8; ++k) {
                    const int g = sb * 16 + sub * 8 + k;
                    uint8_t nib[4];
                    for (int i = 0; i < 4; ++i) {
                        const uint8_t qb = b.qs[sb * 32 + k * 4 + i];
                        nib[i] = (sub == 0) ? (qb & 0x0Fu) : (qb >> 4);
                    }
                    for (int p = 0; p < 4; ++p) {
                        const uint8_t pat = (uint8_t) (
                            (((nib[0] >> p) & 1u) << 0) |
                            (((nib[1] >> p) & 1u) << 1) |
                            (((nib[2] >> p) & 1u) << 2) |
                            (((nib[3] >> p) & 1u) << 3));
                        dst->bp[(g * 4 + p) * 8 + r_byte] |= (uint8_t) (pat << r_shift);
                    }
                }
            }
        }
    }
}

void wukong_tmac_unpack_q4_Kx16(const block_tmac_q4_Kx16 * src, block_q4_K * dst_16_rows_blk, int64_t row_stride_blocks) {
    for (int row = 0; row < 16; ++row) {
        block_q4_K & b = dst_16_rows_blk[(size_t) row * row_stride_blocks];
        b.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d    = src->d[row];
        b.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin = src->dmin[row];
        std::memcpy(b.scales, &src->scales[row * K_SCALE_SIZE], K_SCALE_SIZE);
        std::memset(b.qs, 0, sizeof(b.qs));

        const int r_byte  = row >> 1;
        const int r_shift = (row & 1) * 4;

        for (int sb = 0; sb < 4; ++sb) {
            for (int sub = 0; sub < 2; ++sub) {
                for (int k = 0; k < 8; ++k) {
                    const int g = sb * 16 + sub * 8 + k;
                    uint8_t nib[4] = { 0, 0, 0, 0 };
                    for (int p = 0; p < 4; ++p) {
                        const uint8_t pat = (src->bp[(g * 4 + p) * 8 + r_byte] >> r_shift) & 0x0Fu;
                        for (int i = 0; i < 4; ++i) {
                            nib[i] |= (uint8_t) (((pat >> i) & 1u) << p);
                        }
                    }
                    for (int i = 0; i < 4; ++i) {
                        b.qs[sb * 32 + k * 4 + i] |= (uint8_t) (nib[i] << (sub * 4));
                    }
                }
            }
        }
    }
}

void wukong_tmac_pack_q3_Kx16(const block_q3_K * src_16_rows_blk, int64_t row_stride_blocks, block_tmac_q3_Kx16 * dst) {
    std::memset(dst->bp, 0, sizeof(dst->bp));
    for (int row = 0; row < 16; ++row) {
        const block_q3_K & b = src_16_rows_blk[(size_t) row * row_stride_blocks];
        dst->d[row] = b.d;
        std::memcpy(&dst->scales[row * 12], b.scales, 12);

        const int r_byte  = row >> 1;
        const int r_shift = (row & 1) * 4;

        for (int half = 0; half < 2; ++half) {
            for (int qg = 0; qg < 4; ++qg) {
                const int hbit = half * 4 + qg;
                for (int sub = 0; sub < 2; ++sub) {
                    const int sb = half * 8 + qg * 2 + sub;
                    for (int k = 0; k < 4; ++k) {
                        const int g = sb * 4 + k;
                        uint8_t w[4];
                        for (int i = 0; i < 4; ++i) {
                            const uint8_t q2 = (b.qs[half * 32 + sub * 16 + k * 4 + i] >> (2 * qg)) & 3u;
                            const uint8_t hb = (b.hmask[sub * 16 + k * 4 + i] >> hbit) & 1u;
                            w[i] = (uint8_t) (q2 | (hb << 2));
                        }
                        for (int p = 0; p < 3; ++p) {
                            const uint8_t pat = (uint8_t) (
                                (((w[0] >> p) & 1u) << 0) |
                                (((w[1] >> p) & 1u) << 1) |
                                (((w[2] >> p) & 1u) << 2) |
                                (((w[3] >> p) & 1u) << 3));
                            dst->bp[(g * 3 + p) * 8 + r_byte] |= (uint8_t) (pat << r_shift);
                        }
                    }
                }
            }
        }
    }
}

void wukong_tmac_unpack_q3_Kx16(const block_tmac_q3_Kx16 * src, block_q3_K * dst_16_rows_blk, int64_t row_stride_blocks) {
    for (int row = 0; row < 16; ++row) {
        block_q3_K & b = dst_16_rows_blk[(size_t) row * row_stride_blocks];
        b.d = src->d[row];
        std::memcpy(b.scales, &src->scales[row * 12], 12);
        std::memset(b.qs, 0, sizeof(b.qs));
        std::memset(b.hmask, 0, sizeof(b.hmask));

        const int r_byte  = row >> 1;
        const int r_shift = (row & 1) * 4;

        for (int half = 0; half < 2; ++half) {
            for (int qg = 0; qg < 4; ++qg) {
                const int hbit = half * 4 + qg;
                for (int sub = 0; sub < 2; ++sub) {
                    const int sb = half * 8 + qg * 2 + sub;
                    for (int k = 0; k < 4; ++k) {
                        const int g = sb * 4 + k;
                        uint8_t w[4] = { 0, 0, 0, 0 };
                        for (int p = 0; p < 3; ++p) {
                            const uint8_t pat = (src->bp[(g * 3 + p) * 8 + r_byte] >> r_shift) & 0x0Fu;
                            for (int i = 0; i < 4; ++i) {
                                w[i] |= (uint8_t) (((pat >> i) & 1u) << p);
                            }
                        }
                        for (int i = 0; i < 4; ++i) {
                            b.qs[half * 32 + sub * 16 + k * 4 + i] |= (uint8_t) ((w[i] & 3u) << (2 * qg));
                            b.hmask[sub * 16 + k * 4 + i]          |= (uint8_t) (((w[i] >> 2) & 1u) << hbit);
                        }
                    }
                }
            }
        }
    }
}

void wukong_tmac_build_lut_q8k_ref(const block_q8_K * a, int nb, wukong_tmac_q8k_lut * lut) {
    for (int l = 0; l < nb; ++l) {
        for (int g = 0; g < 64; ++g) {
            const int16_t a0 = a[l].qs[g * 4 + 0];
            const int16_t a1 = a[l].qs[g * 4 + 1];
            const int16_t a2 = a[l].qs[g * 4 + 2];
            const int16_t a3 = a[l].qs[g * 4 + 3];
            for (int m = 0; m < 16; ++m) {
                const int16_t v =
                    ((m & 1) ? a0 : 0) +
                    ((m & 2) ? a1 : 0) +
                    ((m & 4) ? a2 : 0) +
                    ((m & 8) ? a3 : 0);
                lut[l].lo[g][m] = (uint8_t) ((uint16_t) v & 0xFFu);
                lut[l].hi[g][m] = (uint8_t) (((uint16_t) v >> 8) & 0xFFu);
            }
        }
    }
}

void wukong_tmac_build_lut_q8k(const block_q8_K * a, int nb, wukong_tmac_q8k_lut * lut) {
#if defined(__SSSE3__) || defined(__AVX__)
    const __m128i m_even_lo = _mm_set_epi8(14, 12, 10, 8, 6, 4, 2, 0, 14, 12, 10, 8, 6, 4, 2, 0);
    const __m128i m_even_hi = _mm_set_epi8(15, 13, 11, 9, 7, 5, 3, 1, 15, 13, 11, 9, 7, 5, 3, 1);
    for (int l = 0; l < nb; ++l) {
        for (int g = 0; g < 64; ++g) {
            const int16_t a0 = a[l].qs[g * 4 + 0];
            const int16_t a1 = a[l].qs[g * 4 + 1];
            const int16_t a2 = a[l].qs[g * 4 + 2];
            const int16_t a3 = a[l].qs[g * 4 + 3];
            // Build 8 entries [0..7] in v0 and 8 entries [8..15] in v1 (int16 each).
            const __m128i base01 = _mm_set_epi16(a0 + a1, a1, a0, 0, a0 + a1, a1, a0, 0);
            const __m128i add2   = _mm_set_epi16(a2, a2, a2, a2, 0, 0, 0, 0);
            const __m128i v0     = _mm_add_epi16(base01, add2);
            const __m128i v1     = _mm_add_epi16(v0, _mm_set1_epi16(a3));
            const __m128i lo_0   = _mm_shuffle_epi8(v0, m_even_lo);
            const __m128i lo_1   = _mm_shuffle_epi8(v1, m_even_lo);
            const __m128i hi_0   = _mm_shuffle_epi8(v0, m_even_hi);
            const __m128i hi_1   = _mm_shuffle_epi8(v1, m_even_hi);
            _mm_storeu_si128((__m128i *) lut[l].lo[g], _mm_unpacklo_epi64(lo_0, lo_1));
            _mm_storeu_si128((__m128i *) lut[l].hi[g], _mm_unpacklo_epi64(hi_0, hi_1));
        }
    }
    return;
#endif
    wukong_tmac_build_lut_q8k_ref(a, nb, lut);
}

void wukong_tmac_gemv_q4_Kx16_ref(
        int n, float * GGML_RESTRICT s, const block_tmac_q4_Kx16 * GGML_RESTRICT vx,
        const block_q8_K * GGML_RESTRICT vy, const wukong_tmac_q8k_lut * GGML_RESTRICT lut, int nc) {
    assert(n % QK_K == 0);
    assert(nc % 16 == 0);
    const int nb = n / QK_K;

    for (int x = 0; x < nc / 16; ++x) {
        const block_tmac_q4_Kx16 * bp = vx + (size_t) x * nb;
        float sumf[16] = {};
        for (int l = 0; l < nb; ++l) {
            const float da = vy[l].d;
            uint8_t s8[16][8], m8[16][8];
            for (int r = 0; r < 16; ++r) {
                decode_q4k_scales_row(&bp[l].scales[r * K_SCALE_SIZE], s8[r], m8[r]);
            }
            int32_t iacc[16] = {};
            int32_t imin[16] = {};
            for (int sb = 0; sb < 8; ++sb) {
                int32_t sub[16] = {};
                for (int k = 0; k < 8; ++k) {
                    const int g = sb * 8 + k;
                    for (int p = 0; p < 4; ++p) {
                        const uint8_t * prow = &bp[l].bp[(g * 4 + p) * 8];
                        for (int r = 0; r < 16; ++r) {
                            const uint8_t idx = (prow[r >> 1] >> ((r & 1) * 4)) & 0x0Fu;
                            const int16_t val = (int16_t) ((uint16_t) lut[l].lo[g][idx] | ((uint16_t) lut[l].hi[g][idx] << 8));
                            sub[r] += ((int32_t) val) << p;
                        }
                    }
                }
                const int32_t bsum = (int32_t) vy[l].bsums[sb * 2 + 0] + (int32_t) vy[l].bsums[sb * 2 + 1];
                for (int r = 0; r < 16; ++r) {
                    iacc[r] += sub[r] * (int32_t) s8[r][sb];
                    imin[r] += bsum   * (int32_t) m8[r][sb];
                }
            }
            for (int r = 0; r < 16; ++r) {
                const float d  = tmac_fp16_to_fp32(bp[l].d[r])    * da;
                const float dm = tmac_fp16_to_fp32(bp[l].dmin[r]) * da;
                sumf[r] += (float) iacc[r] * d - (float) imin[r] * dm;
            }
        }
        for (int r = 0; r < 16; ++r) {
            s[x * 16 + r] = sumf[r];
        }
    }
}

void wukong_tmac_gemv_q4_Kx16_simd(
        int n, float * GGML_RESTRICT s, const block_tmac_q4_Kx16 * GGML_RESTRICT vx,
        const block_q8_K * GGML_RESTRICT vy, const wukong_tmac_q8k_lut * GGML_RESTRICT lut, int nc, bool use_vpperm) {
#if !(defined(__XOP__) && !defined(GGML_WUKONG_NO_XOP)) || defined(__AVX2__)
    GGML_UNUSED(use_vpperm);
#endif
#if defined(__SSSE3__) || defined(__AVX__)
    assert(n % QK_K == 0);
    assert(nc % 16 == 0);
    static_assert(offsetof(block_tmac_q4_Kx16, scales) + 15 * K_SCALE_SIZE + 16 <= sizeof(block_tmac_q4_Kx16),
                  "block_tmac_q4_Kx16 must allow 16B scale loads across all 16 rows");
    const int nb = n / QK_K;
    const __m128i m0f  = _mm_set1_epi8(0x0F);
    const __m128i m63  = _mm_set1_epi8(0x3F);
    const __m128i m48  = _mm_set1_epi8(0x30);
    const __m128i zero = _mm_setzero_si128();

    for (int x = 0; x < nc / 16; ++x) {
        const block_tmac_q4_Kx16 * bp = vx + (size_t) x * nb;
        __m128 sum_ev0 = _mm_setzero_ps(), sum_ev1 = _mm_setzero_ps();
        __m128 sum_od0 = _mm_setzero_ps(), sum_od1 = _mm_setzero_ps();
        for (int l = 0; l < nb; ++l) {
            if (l + 2 < nb) {
                _mm_prefetch((const char *) &bp[l + 2], _MM_HINT_NTA);
            }
            const __m128 da = _mm_set1_ps(vy[l].d);

            // Decode all 16 rows x 8 subblocks of s8/m8 directly in XMM (zero scalar->stack->XMM stalls!).
            __m128i s03_g[4], s47_g[4], m03_g[4], m47_g[4];
            for (int g = 0; g < 4; ++g) {
                __m128i w0, w1, w2;
                tmac_load_12b_4rows_xmm(&bp[l].scales[g * 4 * K_SCALE_SIZE], w0, w1, w2);
                s03_g[g] = _mm_and_si128(w0, m63);
                m03_g[g] = _mm_and_si128(w1, m63);
                s47_g[g] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(w0, 2), m48), _mm_and_si128(w2, m0f));
                m47_g[g] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(w1, 2), m48), _mm_and_si128(_mm_srli_epi16(w2, 4), m0f));
            }
            __m128i s_ev_p[4], s_od_p[4], m_ev_p[4], m_od_p[4];
            tmac_pack_4x4_ev_od(s03_g[0], s03_g[1], s03_g[2], s03_g[3], s_ev_p[0], s_ev_p[1], s_od_p[0], s_od_p[1]);
            tmac_pack_4x4_ev_od(s47_g[0], s47_g[1], s47_g[2], s47_g[3], s_ev_p[2], s_ev_p[3], s_od_p[2], s_od_p[3]);
            tmac_pack_4x4_ev_od(m03_g[0], m03_g[1], m03_g[2], m03_g[3], m_ev_p[0], m_ev_p[1], m_od_p[0], m_od_p[1]);
            tmac_pack_4x4_ev_od(m47_g[0], m47_g[1], m47_g[2], m47_g[3], m_ev_p[2], m_ev_p[3], m_od_p[2], m_od_p[3]);

            __m128i iacc_ev_lo = _mm_setzero_si128(), iacc_ev_hi = _mm_setzero_si128();
            __m128i iacc_od_lo = _mm_setzero_si128(), iacc_od_hi = _mm_setzero_si128();
            __m128i imin_ev_lo = _mm_setzero_si128(), imin_ev_hi = _mm_setzero_si128();
            __m128i imin_od_lo = _mm_setzero_si128(), imin_od_hi = _mm_setzero_si128();

            for (int sb = 0; sb < 8; ++sb) {
                const int pidx = sb >> 1;
                const __m128i sc_ev = (sb & 1) ? _mm_unpackhi_epi8(s_ev_p[pidx], zero) : _mm_unpacklo_epi8(s_ev_p[pidx], zero);
                const __m128i sc_od = (sb & 1) ? _mm_unpackhi_epi8(s_od_p[pidx], zero) : _mm_unpacklo_epi8(s_od_p[pidx], zero);
                const __m128i mn_ev = (sb & 1) ? _mm_unpackhi_epi8(m_ev_p[pidx], zero) : _mm_unpacklo_epi8(m_ev_p[pidx], zero);
                const __m128i mn_od = (sb & 1) ? _mm_unpackhi_epi8(m_od_p[pidx], zero) : _mm_unpacklo_epi8(m_od_p[pidx], zero);

                // Split 8 groups (32 weights) into two 4-group halves (<= 16*15*128 = 30720 <= 32767) to prevent int16 overflow!
                for (int kh = 0; kh < 2; ++kh) {
                    __m128i sub_ev = _mm_setzero_si128();
                    __m128i sub_od = _mm_setzero_si128();
                    for (int k = kh * 4; k < kh * 4 + 4; ++k) {
                        const int g = sb * 8 + k;
                        const __m128i llo = _mm_loadu_si128((const __m128i *) lut[l].lo[g]);
                        const __m128i lhi = _mm_loadu_si128((const __m128i *) lut[l].hi[g]);
                        for (int p = 0; p < 4; ++p) {
                            const __m128i packed = _mm_loadl_epi64((const __m128i *) &bp[l].bp[(g * 4 + p) * 8]);
                            const __m128i idx = _mm_unpacklo_epi64(
                                _mm_and_si128(packed, m0f),
                                _mm_and_si128(_mm_srli_epi16(packed, 4), m0f));
                            __m128i vlo, vhi;
#if defined(__XOP__) && !defined(GGML_WUKONG_NO_XOP)
                            if (use_vpperm) {
                                vlo = _mm_perm_epi8(llo, llo, idx);
                                vhi = _mm_perm_epi8(lhi, lhi, idx);
                            } else
#endif
                            {
                                vlo = _mm_shuffle_epi8(llo, idx);
                                vhi = _mm_shuffle_epi8(lhi, idx);
                            }
                            const __m128i val_ev = _mm_unpacklo_epi8(vlo, vhi);
                            const __m128i val_od = _mm_unpackhi_epi8(vlo, vhi);
                            sub_ev = _mm_add_epi16(sub_ev, p == 0 ? val_ev : _mm_slli_epi16(val_ev, p));
                            sub_od = _mm_add_epi16(sub_od, p == 0 ? val_od : _mm_slli_epi16(val_od, p));
                        }
                    }
                    const __m128i lo_ev = _mm_mullo_epi16(sub_ev, sc_ev), hi_ev = _mm_mulhi_epi16(sub_ev, sc_ev);
                    const __m128i lo_od = _mm_mullo_epi16(sub_od, sc_od), hi_od = _mm_mulhi_epi16(sub_od, sc_od);
                    iacc_ev_lo = _mm_add_epi32(iacc_ev_lo, _mm_unpacklo_epi16(lo_ev, hi_ev));
                    iacc_ev_hi = _mm_add_epi32(iacc_ev_hi, _mm_unpackhi_epi16(lo_ev, hi_ev));
                    iacc_od_lo = _mm_add_epi32(iacc_od_lo, _mm_unpacklo_epi16(lo_od, hi_od));
                    iacc_od_hi = _mm_add_epi32(iacc_od_hi, _mm_unpackhi_epi16(lo_od, hi_od));
                }

                const int16_t bsum16 = (int16_t) ((int32_t) vy[l].bsums[sb * 2 + 0] + (int32_t) vy[l].bsums[sb * 2 + 1]);
                const __m128i vbs16 = _mm_set1_epi16(bsum16);
                const __m128i mlo_ev = _mm_mullo_epi16(mn_ev, vbs16), mhi_ev = _mm_mulhi_epi16(mn_ev, vbs16);
                const __m128i mlo_od = _mm_mullo_epi16(mn_od, vbs16), mhi_od = _mm_mulhi_epi16(mn_od, vbs16);
                imin_ev_lo = _mm_add_epi32(imin_ev_lo, _mm_unpacklo_epi16(mlo_ev, mhi_ev));
                imin_ev_hi = _mm_add_epi32(imin_ev_hi, _mm_unpackhi_epi16(mlo_ev, mhi_ev));
                imin_od_lo = _mm_add_epi32(imin_od_lo, _mm_unpacklo_epi16(mlo_od, mhi_od));
                imin_od_hi = _mm_add_epi32(imin_od_hi, _mm_unpackhi_epi16(mlo_od, mhi_od));
            }

            const __m128 d03   = tmac_load_f16x4_128(bp[l].d +  0);
            const __m128 d47   = tmac_load_f16x4_128(bp[l].d +  4);
            const __m128 d811  = tmac_load_f16x4_128(bp[l].d +  8);
            const __m128 d1215 = tmac_load_f16x4_128(bp[l].d + 12);
            const __m128 dm03   = tmac_load_f16x4_128(bp[l].dmin +  0);
            const __m128 dm47   = tmac_load_f16x4_128(bp[l].dmin +  4);
            const __m128 dm811  = tmac_load_f16x4_128(bp[l].dmin +  8);
            const __m128 dm1215 = tmac_load_f16x4_128(bp[l].dmin + 12);

            const __m128 d_ev0  = _mm_mul_ps(_mm_shuffle_ps(d03,   d47,    _MM_SHUFFLE(2,0,2,0)), da);
            const __m128 d_od0  = _mm_mul_ps(_mm_shuffle_ps(d03,   d47,    _MM_SHUFFLE(3,1,3,1)), da);
            const __m128 d_ev1  = _mm_mul_ps(_mm_shuffle_ps(d811,  d1215,  _MM_SHUFFLE(2,0,2,0)), da);
            const __m128 d_od1  = _mm_mul_ps(_mm_shuffle_ps(d811,  d1215,  _MM_SHUFFLE(3,1,3,1)), da);
            const __m128 dm_ev0 = _mm_mul_ps(_mm_shuffle_ps(dm03,  dm47,   _MM_SHUFFLE(2,0,2,0)), da);
            const __m128 dm_od0 = _mm_mul_ps(_mm_shuffle_ps(dm03,  dm47,   _MM_SHUFFLE(3,1,3,1)), da);
            const __m128 dm_ev1 = _mm_mul_ps(_mm_shuffle_ps(dm811, dm1215, _MM_SHUFFLE(2,0,2,0)), da);
            const __m128 dm_od1 = _mm_mul_ps(_mm_shuffle_ps(dm811, dm1215, _MM_SHUFFLE(3,1,3,1)), da);

            sum_ev0 = _mm_add_ps(sum_ev0, _mm_sub_ps(_mm_mul_ps(_mm_cvtepi32_ps(iacc_ev_lo), d_ev0), _mm_mul_ps(_mm_cvtepi32_ps(imin_ev_lo), dm_ev0)));
            sum_ev1 = _mm_add_ps(sum_ev1, _mm_sub_ps(_mm_mul_ps(_mm_cvtepi32_ps(iacc_ev_hi), d_ev1), _mm_mul_ps(_mm_cvtepi32_ps(imin_ev_hi), dm_ev1)));
            sum_od0 = _mm_add_ps(sum_od0, _mm_sub_ps(_mm_mul_ps(_mm_cvtepi32_ps(iacc_od_lo), d_od0), _mm_mul_ps(_mm_cvtepi32_ps(imin_od_lo), dm_od0)));
            sum_od1 = _mm_add_ps(sum_od1, _mm_sub_ps(_mm_mul_ps(_mm_cvtepi32_ps(iacc_od_hi), d_od1), _mm_mul_ps(_mm_cvtepi32_ps(imin_od_hi), dm_od1)));
        }
        _mm_storeu_ps(s + x * 16 +  0, _mm_unpacklo_ps(sum_ev0, sum_od0));
        _mm_storeu_ps(s + x * 16 +  4, _mm_unpackhi_ps(sum_ev0, sum_od0));
        _mm_storeu_ps(s + x * 16 +  8, _mm_unpacklo_ps(sum_ev1, sum_od1));
        _mm_storeu_ps(s + x * 16 + 12, _mm_unpackhi_ps(sum_ev1, sum_od1));
    }
#else
    wukong_tmac_gemv_q4_Kx16_ref(n, s, vx, vy, lut, nc);
#endif
}

void wukong_tmac_gemv_q3_Kx16_ref(
        int n, float * GGML_RESTRICT s, const block_tmac_q3_Kx16 * GGML_RESTRICT vx,
        const block_q8_K * GGML_RESTRICT vy, const wukong_tmac_q8k_lut * GGML_RESTRICT lut, int nc) {
    assert(n % QK_K == 0);
    assert(nc % 16 == 0);
    const int nb = n / QK_K;

    for (int x = 0; x < nc / 16; ++x) {
        const block_tmac_q3_Kx16 * bp = vx + (size_t) x * nb;
        float sumf[16] = {};
        for (int l = 0; l < nb; ++l) {
            const float da = vy[l].d;
            int8_t sc[16][16];
            for (int r = 0; r < 16; ++r) {
                decode_q3k_scales_row(&bp[l].scales[r * 12], sc[r]);
            }
            int32_t iacc[16] = {};
            for (int sb = 0; sb < 16; ++sb) {
                int32_t sub[16] = {};
                for (int k = 0; k < 4; ++k) {
                    const int g = sb * 4 + k;
                    for (int p = 0; p < 3; ++p) {
                        const uint8_t * prow = &bp[l].bp[(g * 3 + p) * 8];
                        for (int r = 0; r < 16; ++r) {
                            const uint8_t idx = (prow[r >> 1] >> ((r & 1) * 4)) & 0x0Fu;
                            const int16_t val = (int16_t) ((uint16_t) lut[l].lo[g][idx] | ((uint16_t) lut[l].hi[g][idx] << 8));
                            sub[r] += ((int32_t) val) << p;
                        }
                    }
                }
                const int32_t sub_bias = 4 * (int32_t) vy[l].bsums[sb];
                for (int r = 0; r < 16; ++r) {
                    iacc[r] += (sub[r] - sub_bias) * (int32_t) sc[r][sb];
                }
            }
            for (int r = 0; r < 16; ++r) {
                sumf[r] += (float) iacc[r] * tmac_fp16_to_fp32(bp[l].d[r]) * da;
            }
        }
        for (int r = 0; r < 16; ++r) {
            s[x * 16 + r] = sumf[r];
        }
    }
}

void wukong_tmac_gemv_q3_Kx16_simd(
        int n, float * GGML_RESTRICT s, const block_tmac_q3_Kx16 * GGML_RESTRICT vx,
        const block_q8_K * GGML_RESTRICT vy, const wukong_tmac_q8k_lut * GGML_RESTRICT lut, int nc, bool use_vpperm) {
#if !(defined(__XOP__) && !defined(GGML_WUKONG_NO_XOP)) || defined(__AVX2__)
    GGML_UNUSED(use_vpperm);
#endif
#if defined(__SSSE3__) || defined(__AVX__)
    assert(n % QK_K == 0);
    assert(nc % 16 == 0);
    static_assert(offsetof(block_tmac_q3_Kx16, scales) + 15 * 12 + 16 <= sizeof(block_tmac_q3_Kx16),
                  "block_tmac_q3_Kx16 must allow 16B scale loads across all 16 rows");
    const int nb = n / QK_K;
    const __m128i m0f  = _mm_set1_epi8(0x0F);
    const __m128i m30  = _mm_set1_epi8(0x30);
    const __m128i m32  = _mm_set1_epi8(32);
    const __m128i zero = _mm_setzero_si128();

    for (int x = 0; x < nc / 16; ++x) {
        const block_tmac_q3_Kx16 * bp = vx + (size_t) x * nb;
        __m128 sum_ev0 = _mm_setzero_ps(), sum_ev1 = _mm_setzero_ps();
        __m128 sum_od0 = _mm_setzero_ps(), sum_od1 = _mm_setzero_ps();
        for (int l = 0; l < nb; ++l) {
            if (l + 2 < nb) {
                _mm_prefetch((const char *) &bp[l + 2], _MM_HINT_NTA);
            }
            const __m128 da = _mm_set1_ps(vy[l].d);

            __m128i s0_g[4], s1_g[4], s2_g[4], s3_g[4];
            for (int g = 0; g < 4; ++g) {
                __m128i w0, w1, w2;
                tmac_load_12b_4rows_xmm(&bp[l].scales[g * 4 * 12], w0, w1, w2);
                s0_g[g] = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(w0, m0f), _mm_and_si128(_mm_slli_epi16(w2, 4), m30)), m32);
                s1_g[g] = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(w1, m0f), _mm_and_si128(_mm_slli_epi16(w2, 2), m30)), m32);
                s2_g[g] = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(w0, 4), m0f), _mm_and_si128(w2, m30)), m32);
                s3_g[g] = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(w1, 4), m0f), _mm_and_si128(_mm_srli_epi16(w2, 2), m30)), m32);
            }
            __m128i sc_ev_p[8], sc_od_p[8];
            tmac_pack_4x4_ev_od(s0_g[0], s0_g[1], s0_g[2], s0_g[3], sc_ev_p[0], sc_ev_p[1], sc_od_p[0], sc_od_p[1]);
            tmac_pack_4x4_ev_od(s1_g[0], s1_g[1], s1_g[2], s1_g[3], sc_ev_p[2], sc_ev_p[3], sc_od_p[2], sc_od_p[3]);
            tmac_pack_4x4_ev_od(s2_g[0], s2_g[1], s2_g[2], s2_g[3], sc_ev_p[4], sc_ev_p[5], sc_od_p[4], sc_od_p[5]);
            tmac_pack_4x4_ev_od(s3_g[0], s3_g[1], s3_g[2], s3_g[3], sc_ev_p[6], sc_ev_p[7], sc_od_p[6], sc_od_p[7]);

            __m128i iacc_ev_lo = _mm_setzero_si128(), iacc_ev_hi = _mm_setzero_si128();
            __m128i iacc_od_lo = _mm_setzero_si128(), iacc_od_hi = _mm_setzero_si128();

            for (int sb = 0; sb < 16; ++sb) {
                __m128i sub_ev = _mm_setzero_si128();
                __m128i sub_od = _mm_setzero_si128();
                for (int k = 0; k < 4; ++k) {
                    const int g = sb * 4 + k;
                    const __m128i llo = _mm_loadu_si128((const __m128i *) lut[l].lo[g]);
                    const __m128i lhi = _mm_loadu_si128((const __m128i *) lut[l].hi[g]);
                    for (int p = 0; p < 3; ++p) {
                        const __m128i packed = _mm_loadl_epi64((const __m128i *) &bp[l].bp[(g * 3 + p) * 8]);
                        const __m128i idx = _mm_unpacklo_epi64(
                            _mm_and_si128(packed, m0f),
                            _mm_and_si128(_mm_srli_epi16(packed, 4), m0f));
                        __m128i vlo, vhi;
#if defined(__XOP__) && !defined(GGML_WUKONG_NO_XOP)
                        if (use_vpperm) {
                            vlo = _mm_perm_epi8(llo, llo, idx);
                            vhi = _mm_perm_epi8(lhi, lhi, idx);
                        } else
#endif
                        {
                            vlo = _mm_shuffle_epi8(llo, idx);
                            vhi = _mm_shuffle_epi8(lhi, idx);
                        }
                        const __m128i val_ev = _mm_unpacklo_epi8(vlo, vhi);
                        const __m128i val_od = _mm_unpackhi_epi8(vlo, vhi);
                        sub_ev = _mm_add_epi16(sub_ev, p == 0 ? val_ev : _mm_slli_epi16(val_ev, p));
                        sub_od = _mm_add_epi16(sub_od, p == 0 ? val_od : _mm_slli_epi16(val_od, p));
                    }
                }
                const __m128i bias16 = _mm_set1_epi16((int16_t) (4 * vy[l].bsums[sb]));
                sub_ev = _mm_sub_epi16(sub_ev, bias16);
                sub_od = _mm_sub_epi16(sub_od, bias16);

                const int pidx = sb >> 1;
                const __m128i sc_ev = _mm_srai_epi16(
                    (sb & 1) ? _mm_unpackhi_epi8(zero, sc_ev_p[pidx]) : _mm_unpacklo_epi8(zero, sc_ev_p[pidx]), 8);
                const __m128i sc_od = _mm_srai_epi16(
                    (sb & 1) ? _mm_unpackhi_epi8(zero, sc_od_p[pidx]) : _mm_unpacklo_epi8(zero, sc_od_p[pidx]), 8);
                const __m128i lo_ev = _mm_mullo_epi16(sub_ev, sc_ev), hi_ev = _mm_mulhi_epi16(sub_ev, sc_ev);
                const __m128i lo_od = _mm_mullo_epi16(sub_od, sc_od), hi_od = _mm_mulhi_epi16(sub_od, sc_od);
                iacc_ev_lo = _mm_add_epi32(iacc_ev_lo, _mm_unpacklo_epi16(lo_ev, hi_ev));
                iacc_ev_hi = _mm_add_epi32(iacc_ev_hi, _mm_unpackhi_epi16(lo_ev, hi_ev));
                iacc_od_lo = _mm_add_epi32(iacc_od_lo, _mm_unpacklo_epi16(lo_od, hi_od));
                iacc_od_hi = _mm_add_epi32(iacc_od_hi, _mm_unpackhi_epi16(lo_od, hi_od));
            }

            const __m128 d03   = tmac_load_f16x4_128(bp[l].d +  0);
            const __m128 d47   = tmac_load_f16x4_128(bp[l].d +  4);
            const __m128 d811  = tmac_load_f16x4_128(bp[l].d +  8);
            const __m128 d1215 = tmac_load_f16x4_128(bp[l].d + 12);
            const __m128 d_ev0 = _mm_mul_ps(_mm_shuffle_ps(d03,  d47,   _MM_SHUFFLE(2,0,2,0)), da);
            const __m128 d_od0 = _mm_mul_ps(_mm_shuffle_ps(d03,  d47,   _MM_SHUFFLE(3,1,3,1)), da);
            const __m128 d_ev1 = _mm_mul_ps(_mm_shuffle_ps(d811, d1215, _MM_SHUFFLE(2,0,2,0)), da);
            const __m128 d_od1 = _mm_mul_ps(_mm_shuffle_ps(d811, d1215, _MM_SHUFFLE(3,1,3,1)), da);

            sum_ev0 = _mm_add_ps(sum_ev0, _mm_mul_ps(_mm_cvtepi32_ps(iacc_ev_lo), d_ev0));
            sum_ev1 = _mm_add_ps(sum_ev1, _mm_mul_ps(_mm_cvtepi32_ps(iacc_ev_hi), d_ev1));
            sum_od0 = _mm_add_ps(sum_od0, _mm_mul_ps(_mm_cvtepi32_ps(iacc_od_lo), d_od0));
            sum_od1 = _mm_add_ps(sum_od1, _mm_mul_ps(_mm_cvtepi32_ps(iacc_od_hi), d_od1));
        }
        _mm_storeu_ps(s + x * 16 +  0, _mm_unpacklo_ps(sum_ev0, sum_od0));
        _mm_storeu_ps(s + x * 16 +  4, _mm_unpackhi_ps(sum_ev0, sum_od0));
        _mm_storeu_ps(s + x * 16 +  8, _mm_unpacklo_ps(sum_ev1, sum_od1));
        _mm_storeu_ps(s + x * 16 + 12, _mm_unpackhi_ps(sum_ev1, sum_od1));
    }
#else
    wukong_tmac_gemv_q3_Kx16_ref(n, s, vx, vy, lut, nc);
#endif
}

bool wukong_tmac_autotune_beats_4x4(ggml_type wtype, int64_t n, int64_t nc,
                                    double * out_tmac_us, double * out_xop4x4_us) {
    const int64_t nb = n / QK_K;
    if (nb <= 0 || nc < 16 || (nc % 16) != 0) {
        return false;
    }
    const char * env = std::getenv("GGML_WUKONG_TMAC");
    if (env && (std::strcmp(env, "off") == 0 || std::strcmp(env, "0") == 0)) {
        return false;
    }
    const bool forced = env && (std::strcmp(env, "on") == 0 || std::strcmp(env, "1") == 0);

    char cache_key[64];
    std::snprintf(cache_key, sizeof(cache_key), "TMAC_%s:%lldx%lld", ggml_type_name(wtype), (long long) n, (long long) nc);
    if (!forced && !out_tmac_us && !out_xop4x4_us) {
        int cached_dec = -1;
        if (ggml_wukong_autotune_cache_lookup(cache_key, &cached_dec)) {
            GGML_LOG_INFO("cpu-wukong-tmac: type=%s (cached) choose=%s\n",
                          ggml_type_name(wtype), cached_dec == 1 ? "tmac" : "xop_4x4");
            return cached_dec == 1;
        }
    }

    std::vector<float> src((size_t) nc * n);
    std::vector<float> act((size_t) n);
    for (size_t i = 0; i < src.size(); ++i) src[i] = std::sin((float) (i + 1) * 0.017f) * 0.5f;
    for (size_t i = 0; i < act.size(); ++i) act[i] = std::cos((float) (i + 3) * 0.013f) * 0.25f;

    std::vector<block_q8_K> a((size_t) nb);
    quantize_row_q8_K_ref(act.data(), a.data(), n);
    std::vector<wukong_tmac_q8k_lut> lut((size_t) nb);
    std::vector<float> out((size_t) nc, 0.0f);

    double tmac_us = 0.0, xop_us = 0.0;
    const int iters = 16;

    if (wtype == GGML_TYPE_Q4_K) {
        std::vector<block_q4_K> w((size_t) nc * nb);
        for (int64_t r = 0; r < nc; ++r) {
            quantize_row_q4_K_ref(src.data() + (size_t) r * n, w.data() + (size_t) r * nb, n);
        }
        std::vector<block_q4_Kx4> p4((size_t) (nc / 4) * nb);
        for (int64_t x = 0; x < nc / 4; ++x) {
            for (int64_t l = 0; l < nb; ++l) {
                block_q4_K tmp[4];
                for (int m = 0; m < 4; ++m) tmp[m] = w[(size_t) (x * 4 + m) * nb + l];
                // Minimal byte layout copy matching block_q4_Kx4 test buffer
                for (int m = 0; m < 4; ++m) {
                    p4[(size_t) x * nb + l].d[m]    = tmp[m].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
                    p4[(size_t) x * nb + l].dmin[m] = tmp[m].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
                    std::memcpy(&p4[(size_t) x * nb + l].qs[m * 128], tmp[m].qs, 128);
                }
            }
        }
        std::vector<block_tmac_q4_Kx16> tm((size_t) (nc / 16) * nb);
        for (int64_t x = 0; x < nc / 16; ++x) {
            for (int64_t l = 0; l < nb; ++l) {
                wukong_tmac_pack_q4_Kx16(&w[(size_t) (x * 16) * nb + l], nb, &tm[(size_t) x * nb + l]);
            }
        }
        for (int i = 0; i < 2; ++i) {
            wukong_tmac_build_lut_q8k(a.data(), (int) nb, lut.data());
            wukong_tmac_gemv_q4_Kx16_simd((int) n, out.data(), tm.data(), a.data(), lut.data(), (int) nc, false);
            ggml_gemv_q4_K_4x4_q8_K((int) n, out.data(), 0, p4.data(), a.data(), 1, (int) nc);
        }
        const int64_t t0 = ggml_time_us();
        for (int i = 0; i < iters; ++i) {
            wukong_tmac_build_lut_q8k(a.data(), (int) nb, lut.data());
            wukong_tmac_gemv_q4_Kx16_simd((int) n, out.data(), tm.data(), a.data(), lut.data(), (int) nc, false);
        }
        const int64_t t1 = ggml_time_us();
        for (int i = 0; i < iters; ++i) {
            ggml_gemv_q4_K_4x4_q8_K((int) n, out.data(), 0, p4.data(), a.data(), 1, (int) nc);
        }
        const int64_t t2 = ggml_time_us();
        tmac_us = (double) (t1 - t0) / iters;
        xop_us  = (double) (t2 - t1) / iters;
    } else if (wtype == GGML_TYPE_Q3_K) {
        std::vector<block_q3_K> w((size_t) nc * nb);
        for (int64_t r = 0; r < nc; ++r) {
            quantize_row_q3_K_ref(src.data() + (size_t) r * n, w.data() + (size_t) r * nb, n);
        }
        std::vector<block_q3_Kx4> p4((size_t) (nc / 4) * nb);
        std::memset(p4.data(), 0, p4.size() * sizeof(block_q3_Kx4));
        std::vector<block_tmac_q3_Kx16> tm((size_t) (nc / 16) * nb);
        for (int64_t x = 0; x < nc / 16; ++x) {
            for (int64_t l = 0; l < nb; ++l) {
                wukong_tmac_pack_q3_Kx16(&w[(size_t) (x * 16) * nb + l], nb, &tm[(size_t) x * nb + l]);
            }
        }
        for (int i = 0; i < 2; ++i) {
            wukong_tmac_build_lut_q8k(a.data(), (int) nb, lut.data());
            wukong_tmac_gemv_q3_Kx16_simd((int) n, out.data(), tm.data(), a.data(), lut.data(), (int) nc, false);
            ggml_gemv_q3_K_4x4_q8_K((int) n, out.data(), 0, p4.data(), a.data(), 1, (int) nc);
        }
        const int64_t t0 = ggml_time_us();
        for (int i = 0; i < iters; ++i) {
            wukong_tmac_build_lut_q8k(a.data(), (int) nb, lut.data());
            wukong_tmac_gemv_q3_Kx16_simd((int) n, out.data(), tm.data(), a.data(), lut.data(), (int) nc, false);
        }
        const int64_t t1 = ggml_time_us();
        for (int i = 0; i < iters; ++i) {
            ggml_gemv_q3_K_4x4_q8_K((int) n, out.data(), 0, p4.data(), a.data(), 1, (int) nc);
        }
        const int64_t t2 = ggml_time_us();
        tmac_us = (double) (t1 - t0) / iters;
        xop_us  = (double) (t2 - t1) / iters;
    } else {
        return false;
    }

    if (out_tmac_us)   *out_tmac_us   = tmac_us;
    if (out_xop4x4_us) *out_xop4x4_us = xop_us;
    const bool beats = forced || (tmac_us > 0.0 && tmac_us < xop_us * 0.95);
    if (!forced) {
        ggml_wukong_autotune_cache_store(cache_key, beats ? 1 : 0, tmac_us, xop_us);
    }
    GGML_LOG_INFO("cpu-wukong-tmac: type=%s n=%lld nc=%lld tmac=%.2fus xop4x4=%.2fus choose=%s\n",
                  ggml_type_name(wtype), (long long) n, (long long) nc, tmac_us, xop_us,
                  beats ? "tmac" : "xop_4x4");
    return beats;
}
