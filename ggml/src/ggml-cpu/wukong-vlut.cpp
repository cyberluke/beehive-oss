#include "wukong-vlut.h"

#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "quants.h"
#include "wukong-ternary.h"

#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#    define _CRT_SECURE_NO_WARNINGS 1
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64) || defined(__i386__) || defined(_M_IX86)
#    define WUKONG_VLUT_X86 1
#    if defined(_MSC_VER) && !defined(__clang__)
#        include <intrin.h>
#    else
#        include <x86intrin.h>
#    endif
#    include <immintrin.h>
#else
#    define WUKONG_VLUT_X86 0
#endif

// ============================================================================
// Portable x86 SIMD Helpers (128-bit XMM for Piledriver bdver2 + 256-bit AVX2)
// Guarded cleanly for MSVC x64 (_M_AMD64/_M_X64, /arch:AVX2 defines __AVX2__
// without __FMA__ or __F16C__) and GCC/Clang (__XOP__, __AVX__, __AVX2__,
// __FMA__, __FMA4__, __F16C__, __SSSE3__, __SSE4_1__).
// ============================================================================

#if WUKONG_VLUT_X86 && defined(__AVX2__)
#    define WUKONG_VLUT_AVX2 1
#else
#    define WUKONG_VLUT_AVX2 0
#endif

#if WUKONG_VLUT_X86 && (defined(__FMA__) || (defined(_MSC_VER) && defined(__AVX2__)))
#    define WUKONG_VLUT_FMA 1
#else
#    define WUKONG_VLUT_FMA 0
#endif

#if WUKONG_VLUT_X86 && (defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__)))
#    define WUKONG_VLUT_F16C 1
#else
#    define WUKONG_VLUT_F16C 0
#endif

static inline float vlut_fp16_to_fp32(ggml_half h) {
    return GGML_FP16_TO_FP32(h);
}

static inline ggml_half vlut_fp32_to_fp16(float f) {
    return GGML_FP32_TO_FP16(f);
}

static inline uint32_t vlut_popcnt32(uint32_t x) {
#if WUKONG_VLUT_X86 && (defined(__POPCNT__) || defined(__AVX__) || defined(__SSE4_2__) || defined(__SSE4A__))
#    if defined(_MSC_VER) && !defined(__clang__)
    return __popcnt(x);
#    else
    return (uint32_t) __builtin_popcount(x);
#    endif
#else
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    x = (x + (x >> 4)) & 0x0F0F0F0Fu;
    return (x * 0x01010101u) >> 24;
#endif
}

static inline uint32_t vlut_popcnt64(uint64_t x) {
#if WUKONG_VLUT_X86 && (defined(__POPCNT__) || defined(__AVX__) || defined(__SSE4_2__) || defined(__SSE4A__)) && (defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64))
#    if defined(_MSC_VER) && !defined(__clang__)
    return (uint32_t) __popcnt64(x);
#    else
    return (uint32_t) __builtin_popcountll(x);
#    endif
#else
    return vlut_popcnt32((uint32_t) x) + vlut_popcnt32((uint32_t) (x >> 32));
#endif
}

#if WUKONG_VLUT_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__) || defined(_M_AMD64) || defined(_M_X64))
#    define WUKONG_VLUT_SIMD 1

static inline __m128 vlut_fp16x4_to_fp32(const ggml_half * h) {
#if WUKONG_VLUT_F16C
    const __m128i h4 = _mm_loadl_epi64((const __m128i *) h);
    return _mm_cvtph_ps(h4);
#else
    alignas(16) float tmp[4] = {
        vlut_fp16_to_fp32(h[0]),
        vlut_fp16_to_fp32(h[1]),
        vlut_fp16_to_fp32(h[2]),
        vlut_fp16_to_fp32(h[3]),
    };
    return _mm_load_ps(tmp);
#endif
}

static inline __m128 vlut_fmadd_ps(__m128 a, __m128 b, __m128 c) {
#if defined(__FMA4__)
    return _mm_macc_ps(a, b, c);
#elif WUKONG_VLUT_FMA
    return _mm_fmadd_ps(a, b, c);
#else
    return _mm_add_ps(_mm_mul_ps(a, b), c);
#endif
}

static inline __m128i vlut_cvtepi8_epi16_lo(const int8_t * p) {
#if defined(__SSE4_1__) || defined(__AVX__) || defined(__XOP__)
    return _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *) p));
#else
    const __m128i v = _mm_loadl_epi64((const __m128i *) p);
    return _mm_srai_epi16(_mm_unpacklo_epi8(v, v), 8);
#endif
}

static inline void vlut_cvtepi16_epi32_pair(__m128i v, __m128i * lo, __m128i * hi) {
#if defined(__SSE4_1__) || defined(__AVX__) || defined(__XOP__)
    *lo = _mm_cvtepi16_epi32(v);
    *hi = _mm_cvtepi16_epi32(_mm_srli_si128(v, 8));
#else
    const __m128i sign = _mm_srai_epi16(v, 15);
    *lo = _mm_unpacklo_epi16(v, sign);
    *hi = _mm_unpackhi_epi16(v, sign);
#endif
}

static inline __m128i vlut_negate_if_mask(__m128i v, __m128i mask_all_ones) {
    // Branchless conditional negate: (v ^ mask) - mask (where mask is 0 or -1)
    return _mm_sub_epi16(_mm_xor_si128(v, mask_all_ones), mask_all_ones);
}

static inline __m128i vlut_sign_epi16(__m128i v, __m128i s_pm1) {
#if defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__)
    return _mm_sign_epi16(v, s_pm1);
#else
    const __m128i neg_mask = _mm_cmpgt_epi16(_mm_setzero_si128(), s_pm1);
    return vlut_negate_if_mask(v, neg_mask);
#endif
}

static inline __m128i vlut_cmov_si128(__m128i on_one, __m128i on_zero, __m128i mask) {
#if defined(__XOP__)
    return _mm_cmov_si128(on_one, on_zero, mask);
#else
    return _mm_or_si128(_mm_and_si128(mask, on_one), _mm_andnot_si128(mask, on_zero));
#endif
}

static inline void vlut_transpose_8x8_u8(const int8_t * src_rows[8], int8_t * dst_cols_stride_B, int B_stride) {
    // Load 8 rows x 8 int8_t and transpose to 8 x 8 at dst[k * B_stride + 0..7]
    const __m128i r0 = _mm_loadl_epi64((const __m128i *) src_rows[0]);
    const __m128i r1 = _mm_loadl_epi64((const __m128i *) src_rows[1]);
    const __m128i r2 = _mm_loadl_epi64((const __m128i *) src_rows[2]);
    const __m128i r3 = _mm_loadl_epi64((const __m128i *) src_rows[3]);
    const __m128i r4 = _mm_loadl_epi64((const __m128i *) src_rows[4]);
    const __m128i r5 = _mm_loadl_epi64((const __m128i *) src_rows[5]);
    const __m128i r6 = _mm_loadl_epi64((const __m128i *) src_rows[6]);
    const __m128i r7 = _mm_loadl_epi64((const __m128i *) src_rows[7]);

    const __m128i a0 = _mm_unpacklo_epi8(r0, r1);
    const __m128i a1 = _mm_unpacklo_epi8(r2, r3);
    const __m128i a2 = _mm_unpacklo_epi8(r4, r5);
    const __m128i a3 = _mm_unpacklo_epi8(r6, r7);

    const __m128i b0 = _mm_unpacklo_epi16(a0, a1);
    const __m128i b1 = _mm_unpackhi_epi16(a0, a1);
    const __m128i b2 = _mm_unpacklo_epi16(a2, a3);
    const __m128i b3 = _mm_unpackhi_epi16(a2, a3);

    const __m128i c0 = _mm_unpacklo_epi32(b0, b2);
    const __m128i c1 = _mm_unpackhi_epi32(b0, b2);
    const __m128i c2 = _mm_unpacklo_epi32(b1, b3);
    const __m128i c3 = _mm_unpackhi_epi32(b1, b3);

    _mm_storel_epi64((__m128i *) (dst_cols_stride_B + 0 * B_stride), c0);
    _mm_storel_epi64((__m128i *) (dst_cols_stride_B + 1 * B_stride), _mm_srli_si128(c0, 8));
    _mm_storel_epi64((__m128i *) (dst_cols_stride_B + 2 * B_stride), c1);
    _mm_storel_epi64((__m128i *) (dst_cols_stride_B + 3 * B_stride), _mm_srli_si128(c1, 8));
    _mm_storel_epi64((__m128i *) (dst_cols_stride_B + 4 * B_stride), c2);
    _mm_storel_epi64((__m128i *) (dst_cols_stride_B + 5 * B_stride), _mm_srli_si128(c2, 8));
    _mm_storel_epi64((__m128i *) (dst_cols_stride_B + 6 * B_stride), c3);
    _mm_storel_epi64((__m128i *) (dst_cols_stride_B + 7 * B_stride), _mm_srli_si128(c3, 8));
}

#if WUKONG_VLUT_AVX2
static inline __m256i vlut_set_m128i(__m128i hi, __m128i lo) {
    return _mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

static inline __m256i vlut_bcast_si128(__m128i v) {
    return _mm256_insertf128_si256(_mm256_castsi128_si256(v), v, 1);
}

static inline __m256 vlut_fmadd256_ps(__m256 a, __m256 b, __m256 c) {
#if WUKONG_VLUT_FMA
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

static inline __m256 vlut_fp16x8_to_fp32(const ggml_half * h) {
#if WUKONG_VLUT_F16C
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) h));
#else
    alignas(32) float tmp[8] = {
        vlut_fp16_to_fp32(h[0]), vlut_fp16_to_fp32(h[1]),
        vlut_fp16_to_fp32(h[2]), vlut_fp16_to_fp32(h[3]),
        vlut_fp16_to_fp32(h[4]), vlut_fp16_to_fp32(h[5]),
        vlut_fp16_to_fp32(h[6]), vlut_fp16_to_fp32(h[7]),
    };
    return _mm256_load_ps(tmp);
#endif
}

static inline void vlut_transpose_16x16_u8(const int8_t * src_rows[16], int8_t * dst_cols_stride_B, int B_stride) {
    const __m256i t0 = vlut_set_m128i(_mm_loadu_si128((const __m128i *) src_rows[ 8]), _mm_loadu_si128((const __m128i *) src_rows[ 0]));
    const __m256i t1 = vlut_set_m128i(_mm_loadu_si128((const __m128i *) src_rows[ 9]), _mm_loadu_si128((const __m128i *) src_rows[ 1]));
    const __m256i t2 = vlut_set_m128i(_mm_loadu_si128((const __m128i *) src_rows[10]), _mm_loadu_si128((const __m128i *) src_rows[ 2]));
    const __m256i t3 = vlut_set_m128i(_mm_loadu_si128((const __m128i *) src_rows[11]), _mm_loadu_si128((const __m128i *) src_rows[ 3]));
    const __m256i t4 = vlut_set_m128i(_mm_loadu_si128((const __m128i *) src_rows[12]), _mm_loadu_si128((const __m128i *) src_rows[ 4]));
    const __m256i t5 = vlut_set_m128i(_mm_loadu_si128((const __m128i *) src_rows[13]), _mm_loadu_si128((const __m128i *) src_rows[ 5]));
    const __m256i t6 = vlut_set_m128i(_mm_loadu_si128((const __m128i *) src_rows[14]), _mm_loadu_si128((const __m128i *) src_rows[ 6]));
    const __m256i t7 = vlut_set_m128i(_mm_loadu_si128((const __m128i *) src_rows[15]), _mm_loadu_si128((const __m128i *) src_rows[ 7]));

    const __m256i a0 = _mm256_unpacklo_epi8(t0, t1);
    const __m256i a1 = _mm256_unpacklo_epi8(t2, t3);
    const __m256i a2 = _mm256_unpacklo_epi8(t4, t5);
    const __m256i a3 = _mm256_unpacklo_epi8(t6, t7);
    const __m256i a4 = _mm256_unpackhi_epi8(t0, t1);
    const __m256i a5 = _mm256_unpackhi_epi8(t2, t3);
    const __m256i a6 = _mm256_unpackhi_epi8(t4, t5);
    const __m256i a7 = _mm256_unpackhi_epi8(t6, t7);

    const __m256i b0 = _mm256_unpacklo_epi16(a0, a1);
    const __m256i b1 = _mm256_unpackhi_epi16(a0, a1);
    const __m256i b2 = _mm256_unpacklo_epi16(a2, a3);
    const __m256i b3 = _mm256_unpackhi_epi16(a2, a3);
    const __m256i b4 = _mm256_unpacklo_epi16(a4, a5);
    const __m256i b5 = _mm256_unpackhi_epi16(a4, a5);
    const __m256i b6 = _mm256_unpacklo_epi16(a6, a7);
    const __m256i b7 = _mm256_unpackhi_epi16(a6, a7);

    const __m256i c0 = _mm256_permute4x64_epi64(_mm256_unpacklo_epi32(b0, b2), 0xD8);
    const __m256i c1 = _mm256_permute4x64_epi64(_mm256_unpackhi_epi32(b0, b2), 0xD8);
    const __m256i c2 = _mm256_permute4x64_epi64(_mm256_unpacklo_epi32(b1, b3), 0xD8);
    const __m256i c3 = _mm256_permute4x64_epi64(_mm256_unpackhi_epi32(b1, b3), 0xD8);
    const __m256i c4 = _mm256_permute4x64_epi64(_mm256_unpacklo_epi32(b4, b6), 0xD8);
    const __m256i c5 = _mm256_permute4x64_epi64(_mm256_unpackhi_epi32(b4, b6), 0xD8);
    const __m256i c6 = _mm256_permute4x64_epi64(_mm256_unpacklo_epi32(b5, b7), 0xD8);
    const __m256i c7 = _mm256_permute4x64_epi64(_mm256_unpackhi_epi32(b5, b7), 0xD8);

    auto store_pair = [&](int k0, __m256i c) {
        _mm_storeu_si128((__m128i *) (dst_cols_stride_B + (size_t) (k0 + 0) * B_stride), _mm256_castsi256_si128(c));
        _mm_storeu_si128((__m128i *) (dst_cols_stride_B + (size_t) (k0 + 1) * B_stride), _mm256_extracti128_si256(c, 1));
    };
    store_pair( 0, c0);
    store_pair( 2, c1);
    store_pair( 4, c2);
    store_pair( 6, c3);
    store_pair( 8, c4);
    store_pair(10, c5);
    store_pair(12, c6);
    store_pair(14, c7);
}
#endif // WUKONG_VLUT_AVX2

#else
#    define WUKONG_VLUT_SIMD 0
#endif

// ============================================================================
// Trit & 2-Bit Codecs (100% Lossless Roundtrip with ggml-quants.c)
// ============================================================================

static const size_t vlut_ptq1_0_stages[3] = { 16, 8, 4 };

static inline void vlut_ptq1_0_decode_trits(const block_ptq1_0 * blk, uint8_t trits[128]) {
    static const uint8_t pow3[6] = { 1, 3, 9, 27, 81, 243 };
    size_t out = 0;
    size_t j = 0;
    for (size_t s = 0; s < 3; ++s) {
        const size_t c = vlut_ptq1_0_stages[s];
        for (; j + c <= sizeof(blk->qs); j += c) {
            for (size_t n = 0; n < 5; ++n) {
                for (size_t m = 0; m < c; ++m) {
                    const uint8_t q = (uint8_t) (blk->qs[j + m] * pow3[n]);
                    trits[out++] = (uint8_t) (((uint16_t) q * 3u) >> 8);
                }
            }
        }
    }
    for (size_t n = 0; n < 4; ++n) {
        for (size_t h = 0; h < sizeof(blk->qh); ++h) {
            const uint8_t q = (uint8_t) (blk->qh[h] * pow3[n]);
            trits[out++] = (uint8_t) (((uint16_t) q * 3u) >> 8);
        }
    }
}

static inline void vlut_ptq1_0_encode_trits(const uint8_t trits[128], ggml_half d, block_ptq1_0 * blk) {
    blk->d = d;
    size_t in = 0;
    size_t j = 0;
    for (size_t s = 0; s < 3; ++s) {
        const size_t c = vlut_ptq1_0_stages[s];
        for (; j + c <= sizeof(blk->qs); j += c) {
            for (size_t m = 0; m < c; ++m) {
                uint16_t q = 0;
                for (size_t n = 0; n < 5; ++n) {
                    q = (uint16_t) (q * 3u + trits[in + n * c + m]);
                }
                q = (uint16_t) ((q * 256u + 242u) / 243u);
                blk->qs[j + m] = (uint8_t) q;
            }
            in += 5 * c;
        }
    }
    for (size_t h = 0; h < sizeof(blk->qh); ++h) {
        uint16_t q = 0;
        for (size_t n = 0; n < 4; ++n) {
            q = (uint16_t) (q * 3u + trits[in + n * sizeof(blk->qh) + h]);
        }
        q *= 3u;
        q = (uint16_t) ((q * 256u + 242u) / 243u);
        blk->qh[h] = (uint8_t) q;
    }
}

static inline void vlut_tq1_0_decode_trits(const block_tq1_0 * blk, uint8_t trits[256]) {
    static const uint8_t pow3[6] = { 1, 3, 9, 27, 81, 243 };
    size_t out = 0;
    for (size_t j = 0; j < sizeof(blk->qs) - sizeof(blk->qs) % 32; j += 32) {
        for (size_t n = 0; n < 5; ++n) {
            for (size_t m = 0; m < 32; ++m) {
                const uint8_t q = (uint8_t) (blk->qs[j + m] * pow3[n]);
                trits[out++] = (uint8_t) (((uint16_t) q * 3u) >> 8);
            }
        }
    }
    for (size_t j = sizeof(blk->qs) - sizeof(blk->qs) % 32; j < sizeof(blk->qs); j += 16) {
        for (size_t n = 0; n < 5; ++n) {
            for (size_t m = 0; m < 16; ++m) {
                const uint8_t q = (uint8_t) (blk->qs[j + m] * pow3[n]);
                trits[out++] = (uint8_t) (((uint16_t) q * 3u) >> 8);
            }
        }
    }
    for (size_t n = 0; n < 4; ++n) {
        for (size_t h = 0; h < sizeof(blk->qh); ++h) {
            const uint8_t q = (uint8_t) (blk->qh[h] * pow3[n]);
            trits[out++] = (uint8_t) (((uint16_t) q * 3u) >> 8);
        }
    }
}

static inline void vlut_tq1_0_encode_trits(const uint8_t trits[256], ggml_half d, block_tq1_0 * blk) {
    blk->d = d;
    size_t in = 0;
    for (size_t j = 0; j < sizeof(blk->qs) - sizeof(blk->qs) % 32; j += 32) {
        for (size_t m = 0; m < 32; ++m) {
            uint16_t q = 0;
            for (size_t n = 0; n < 5; ++n) {
                q = (uint16_t) (q * 3u + trits[in + n * 32 + m]);
            }
            q = (uint16_t) ((q * 256u + 242u) / 243u);
            blk->qs[j + m] = (uint8_t) q;
        }
        in += 5 * 32;
    }
    for (size_t j = sizeof(blk->qs) - sizeof(blk->qs) % 32; j < sizeof(blk->qs); j += 16) {
        for (size_t m = 0; m < 16; ++m) {
            uint16_t q = 0;
            for (size_t n = 0; n < 5; ++n) {
                q = (uint16_t) (q * 3u + trits[in + n * 16 + m]);
            }
            q = (uint16_t) ((q * 256u + 242u) / 243u);
            blk->qs[j + m] = (uint8_t) q;
        }
        in += 5 * 16;
    }
    for (size_t h = 0; h < sizeof(blk->qh); ++h) {
        uint16_t q = 0;
        for (size_t n = 0; n < 4; ++n) {
            q = (uint16_t) (q * 3u + trits[in + n * sizeof(blk->qh) + h]);
        }
        q *= 3u;
        q = (uint16_t) ((q * 256u + 242u) / 243u);
        blk->qh[h] = (uint8_t) q;
    }
}

static inline void vlut_tq2_0_decode_trits(const block_tq2_0 * blk, uint8_t trits[256]) {
    size_t out = 0;
    for (size_t j = 0; j < sizeof(blk->qs); j += 32) {
        for (size_t l = 0; l < 4; ++l) {
            for (size_t m = 0; m < 32; ++m) {
                trits[out++] = (uint8_t) ((blk->qs[j + m] >> (2 * l)) & 3u);
            }
        }
    }
}

static inline void vlut_tq2_0_encode_trits(const uint8_t trits[256], ggml_half d, block_tq2_0 * blk) {
    blk->d = d;
    size_t in = 0;
    for (size_t j = 0; j < sizeof(blk->qs); j += 32) {
        for (size_t m = 0; m < 32; ++m) {
            uint8_t q = 0;
            for (size_t l = 0; l < 4; ++l) {
                q |= (uint8_t) ((trits[in + l * 32 + m] & 3u) << (2 * l));
            }
            blk->qs[j + m] = q;
        }
        in += 4 * 32;
    }
}

// Canonical encoders/decoders for triplets (C-14 / C-27) and quads (C-41 / I4)
static inline void vlut_c14_encode_triplet(uint8_t t0, uint8_t t1, uint8_t t2, uint8_t * out_c, uint8_t * out_s) {
    const uint8_t u = (uint8_t) (t0 + 3u * t1 + 9u * t2);
    if (u >= 13u) {
        *out_c = (uint8_t) (u - 13u);
        *out_s = 0u;
    } else {
        *out_c = (uint8_t) (13u - u);
        *out_s = 1u;
    }
}

static inline void vlut_c14_decode_triplet(uint8_t c, uint8_t s, uint8_t * t0, uint8_t * t1, uint8_t * t2) {
    const uint8_t u = (s == 0u) ? (uint8_t) (13u + c) : (uint8_t) (13u - c);
    *t0 = (uint8_t) (u % 3u);
    *t1 = (uint8_t) ((u / 3u) % 3u);
    *t2 = (uint8_t) (u / 9u);
}

static inline uint8_t vlut_c41_encode_quad(uint8_t t0, uint8_t t1, uint8_t t2, uint8_t t3) {
    const uint8_t u = (uint8_t) (t0 + 3u * t1 + 9u * t2 + 27u * t3);
    if (u >= 40u) {
        return (uint8_t) (u - 40u); // sgn=0, canon in [0..40]
    }
    return (uint8_t) (0x80u | (40u - u)); // sgn=1, canon in [1..40]
}

static inline void vlut_c41_decode_quad(uint8_t b, uint8_t * t0, uint8_t * t1, uint8_t * t2, uint8_t * t3) {
    const uint8_t s = b >> 7;
    const uint8_t c = b & 0x3Fu;
    const uint8_t u = (s == 0u) ? (uint8_t) (40u + c) : (uint8_t) (40u - c);
    *t0 = (uint8_t) (u % 3u);
    *t1 = (uint8_t) ((u / 3u) % 3u);
    *t2 = (uint8_t) ((u / 9u) % 3u);
    *t3 = (uint8_t) (u / 27u);
}

static inline uint8_t vlut_i4_encode_quad(uint8_t t0, uint8_t t1, uint8_t t2, uint8_t t3) {
    return (uint8_t) (t0 + 3u * t1 + 9u * t2 + 27u * t3);
}

static inline void vlut_i4_decode_quad(uint8_t u, uint8_t * t0, uint8_t * t1, uint8_t * t2, uint8_t * t3) {
    *t0 = (uint8_t) (u % 3u);
    *t1 = (uint8_t) ((u / 3u) % 3u);
    *t2 = (uint8_t) ((u / 9u) % 3u);
    *t3 = (uint8_t) (u / 27u);
}

// ============================================================================
// Policy & Introspection
// ============================================================================

static bool vlut_is_ternary_only(enum ggml_type t) {
    return t == GGML_TYPE_PTQ1_0 || t == GGML_TYPE_TQ1_0 || t == GGML_TYPE_TQ2_0;
}

static bool vlut_is_2bit_4val(enum ggml_type t) {
    return t == GGML_TYPE_PQ2_0 || t == GGML_TYPE_Q2_0;
}

static int vlut_qk_for_type(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_PTQ1_0: return QK_PTQ1_0;
        case GGML_TYPE_TQ1_0:  return QK_K;
        case GGML_TYPE_TQ2_0:  return QK_K;
        case GGML_TYPE_PQ2_0:  return QK_PQ2_0;
        case GGML_TYPE_Q2_0:   return QK2_0;
        default:               return 0;
    }
}

static size_t vlut_src_block_bytes(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_PTQ1_0: return sizeof(block_ptq1_0);
        case GGML_TYPE_TQ1_0:  return sizeof(block_tq1_0);
        case GGML_TYPE_TQ2_0:  return sizeof(block_tq2_0);
        case GGML_TYPE_PQ2_0:  return sizeof(block_pq2_0);
        case GGML_TYPE_Q2_0:   return sizeof(block_q2_0);
        default:               return 0;
    }
}

const char * wukong_vlut_encoding_name(enum wukong_vlut_encoding enc) {
    switch (enc) {
        case WUKONG_VLUT_ENC_C14_X16:   return "c14_x16";
        case WUKONG_VLUT_ENC_C27_X16:   return "c27_x16";
        case WUKONG_VLUT_ENC_C16_X16:   return "c16_x16";
        case WUKONG_VLUT_ENC_C14_TILED: return "c14_tiled";
        case WUKONG_VLUT_ENC_C27_TILED: return "c27_tiled";
        case WUKONG_VLUT_ENC_C41_TILED: return "c41_tiled";
        case WUKONG_VLUT_ENC_I4_TILED:  return "i4_tiled";
        case WUKONG_VLUT_ENC_C16_TILED: return "c16_tiled";
        default:                        return "unknown";
    }
}

const char * wukong_vlut_sign_mode_name(enum wukong_vlut_sign_mode mode) {
    switch (mode) {
        case WUKONG_VLUT_SIGN_AUTO:    return "auto";
        case WUKONG_VLUT_SIGN_VPSIGNW: return "vpsignw";
        case WUKONG_VLUT_SIGN_XOR:     return "xor";
        case WUKONG_VLUT_SIGN_VPCMOV:  return "vpcmov";
        default:                       return "unknown";
    }
}

const char * wukong_vlut_simd_mode(void) {
#if WUKONG_VLUT_AVX2
    return "AVX2-256bit";
#elif WUKONG_VLUT_SIMD
    return "XMM-128bit";
#else
    return "scalar";
#endif
}

bool wukong_vlut_supports_type(enum ggml_type src_type, enum wukong_vlut_encoding enc) {
    switch (enc) {
        case WUKONG_VLUT_ENC_C27_X16:
            return src_type == GGML_TYPE_PTQ1_0 || src_type == GGML_TYPE_TQ1_0;
        case WUKONG_VLUT_ENC_C14_X16:
        case WUKONG_VLUT_ENC_C14_TILED:
        case WUKONG_VLUT_ENC_C27_TILED:
        case WUKONG_VLUT_ENC_C41_TILED:
        case WUKONG_VLUT_ENC_I4_TILED:
            return vlut_is_ternary_only(src_type);
        case WUKONG_VLUT_ENC_C16_X16:
        case WUKONG_VLUT_ENC_C16_TILED:
            return vlut_is_2bit_4val(src_type) || src_type == GGML_TYPE_TQ2_0;
        default:
            return false;
    }
}

enum wukong_vlut_act_type wukong_vlut_default_act_type(enum ggml_type src_type) {
    if (src_type == GGML_TYPE_TQ1_0 || src_type == GGML_TYPE_TQ2_0) {
        return WUKONG_VLUT_ACT_Q8_K;
    }
    return WUKONG_VLUT_ACT_Q8_0;
}

int wukong_vlut_select_tile_m(int64_t m_rows, enum wukong_vlut_encoding enc) {
    // Keep L1D (16 KiB) LUT + register accumulator pressure optimal
    if (m_rows <= 4) {
        return 4;
    }
    if (m_rows <= 8) {
        return 8;
    }
    if (enc == WUKONG_VLUT_ENC_I4_TILED || enc == WUKONG_VLUT_ENC_C27_TILED || enc == WUKONG_VLUT_ENC_C27_X16) {
        return 16;
    }
    if (m_rows <= 16) {
        return 16;
    }
    return (m_rows >= 32 && (enc == WUKONG_VLUT_ENC_C14_TILED || enc == WUKONG_VLUT_ENC_C41_TILED || enc == WUKONG_VLUT_ENC_C16_TILED))
        ? 32
        : 16;
}

enum wukong_vlut_sign_mode wukong_vlut_resolve_sign_mode(enum wukong_vlut_sign_mode req) {
    if (req != WUKONG_VLUT_SIGN_AUTO) {
        return req;
    }
    // XOR + POPCNT removes data-dependent VPSIGNW from the critical path and uses 1-cycle VPXOR
    return WUKONG_VLUT_SIGN_XOR;
}

bool wukong_vlut_should_dispatch(enum ggml_type src_type, int64_t m_rows, int64_t n_rows, int64_t k_cols) {
    if (!vlut_is_ternary_only(src_type) && !vlut_is_2bit_4val(src_type)) {
        return false;
    }
    if (m_rows < 4 || n_rows < 16 || k_cols < vlut_qk_for_type(src_type)) {
        return false;
    }
    // Measured Windows AVX/128-bit crossovers (B=4/8/16/32):
    //   - Tiled ternary (PTQ1_0/TQ1_0/TQ2_0): wins/ties at M >= 4..6 (up to 2.45x ST / 2.31x MT)
    //   - Existing x16 ternary (C14_X16): wins at M >= 16
    //   - Tiled 4-valued (PQ2_0/Q2_0 C16_TILED): wins vs Strategy A 4x4 at M >= 4 ST / M >= 6..8 MT (up to 3.51x ST)
    if (vlut_is_ternary_only(src_type)) {
        return (src_type == GGML_TYPE_TQ1_0 || src_type == GGML_TYPE_TQ2_0) ? (m_rows >= 4) : (m_rows >= 6);
    }
    return m_rows >= 6;
}

// ============================================================================
// Tiled Layout Geometry (NC_ST = 64 super-tiles + 4-col tail blocks)
// For each super-tile st of width st_cols (64 or 4) and K-block b:
//   ggml_half d[st_cols]
//   uint64_t  w[n_sb][st_cols]   (8 bytes per col per 32-weight sub-block)
// ============================================================================

static constexpr int VLUT_NC_ST = 64;

static inline size_t vlut_tiled_blk_bytes(int n_sb, int st_cols) {
    return (size_t) st_cols * (sizeof(ggml_half) + (size_t) n_sb * sizeof(uint64_t));
}

size_t wukong_vlut_packed_size(
    enum ggml_type src_type, enum wukong_vlut_encoding enc, int64_t n_rows, int64_t k_cols) {
    if (!wukong_vlut_supports_type(src_type, enc) || n_rows <= 0 || k_cols <= 0) {
        return 0;
    }
    const int qk = vlut_qk_for_type(src_type);
    if (k_cols % qk != 0) {
        return 0;
    }
    const int64_t nb = k_cols / qk;

    if (enc == WUKONG_VLUT_ENC_C14_X16 || enc == WUKONG_VLUT_ENC_C27_X16 || enc == WUKONG_VLUT_ENC_C16_X16) {
        if (n_rows % 16 != 0) {
            return 0;
        }
        const int64_t np = n_rows / 16;
        size_t blk_sz = 0;
        if (enc == WUKONG_VLUT_ENC_C14_X16) {
            if (src_type == GGML_TYPE_PTQ1_0)      blk_sz = sizeof(block_ptq1_0_c14x16);
            else if (src_type == GGML_TYPE_TQ1_0)  blk_sz = sizeof(block_tq1_0_c14x16);
            else if (src_type == GGML_TYPE_TQ2_0)  blk_sz = sizeof(block_tq2_0_c14x16);
        } else if (enc == WUKONG_VLUT_ENC_C27_X16) {
            if (src_type == GGML_TYPE_PTQ1_0)      blk_sz = sizeof(block_ptq1_0_c27x16);
            else if (src_type == GGML_TYPE_TQ1_0)  blk_sz = sizeof(block_tq1_0_c27x16);
        } else {
            if (src_type == GGML_TYPE_PQ2_0)       blk_sz = sizeof(block_pq2_0_c16x16);
            else if (src_type == GGML_TYPE_Q2_0)   blk_sz = sizeof(block_q2_0_c16x16);
            else if (src_type == GGML_TYPE_TQ2_0)  blk_sz = sizeof(block_tq2_0_c16x16);
        }
        return (size_t) np * (size_t) nb * blk_sz;
    }

    if (n_rows % 4 != 0) {
        return 0;
    }
    const int n_sb = qk / 32;
    return (size_t) n_rows * (size_t) nb * (sizeof(ggml_half) + (size_t) n_sb * sizeof(uint64_t));
}

// Encode 32 weights (either trits {0,1,2} or 2-bit {0,1,2,3}) into one 64-bit word for tiled encodings
static inline uint64_t vlut_encode_sb_word(enum wukong_vlut_encoding enc, const uint8_t w[32]) {
    uint64_t out = 0;
    if (enc == WUKONG_VLUT_ENC_C14_TILED) {
        uint64_t sgn_bits = 0;
        for (int k = 0; k < 10; ++k) {
            uint8_t c = 0, s = 0;
            vlut_c14_encode_triplet(w[k * 3 + 0], w[k * 3 + 1], w[k * 3 + 2], &c, &s);
            out |= ((uint64_t) c) << (4 * k);
            sgn_bits |= ((uint64_t) s) << k;
        }
        uint8_t c10 = 0, s10 = 0;
        vlut_c14_encode_triplet(w[30], w[31], 1u, &c10, &s10);
        out |= ((uint64_t) c10) << 40;
        sgn_bits |= ((uint64_t) s10) << 10;
        out |= sgn_bits << 48;
    } else if (enc == WUKONG_VLUT_ENC_C27_TILED) {
        for (int k = 0; k < 10; ++k) {
            const uint8_t u = (uint8_t) (w[k * 3 + 0] + 3u * w[k * 3 + 1] + 9u * w[k * 3 + 2]);
            out |= ((uint64_t) u) << (5 * k);
        }
        const uint8_t u10 = (uint8_t) (w[30] + 3u * w[31] + 9u * 1u);
        out |= ((uint64_t) u10) << 50;
    } else if (enc == WUKONG_VLUT_ENC_C41_TILED) {
        for (int q = 0; q < 8; ++q) {
            const uint8_t b = vlut_c41_encode_quad(w[q * 4 + 0], w[q * 4 + 1], w[q * 4 + 2], w[q * 4 + 3]);
            out |= ((uint64_t) b) << (8 * q);
        }
    } else if (enc == WUKONG_VLUT_ENC_I4_TILED) {
        for (int q = 0; q < 8; ++q) {
            const uint8_t b = vlut_i4_encode_quad(w[q * 4 + 0], w[q * 4 + 1], w[q * 4 + 2], w[q * 4 + 3]);
            out |= ((uint64_t) b) << (8 * q);
        }
    } else if (enc == WUKONG_VLUT_ENC_C16_TILED) {
        for (int p = 0; p < 16; ++p) {
            const uint8_t nib = (uint8_t) ((w[p * 2 + 0] & 3u) | ((w[p * 2 + 1] & 3u) << 2));
            out |= ((uint64_t) nib) << (4 * p);
        }
    }
    return out;
}

static inline void vlut_decode_sb_word(enum wukong_vlut_encoding enc, uint64_t word, uint8_t w[32]) {
    if (enc == WUKONG_VLUT_ENC_C14_TILED) {
        const uint32_t sgn = (uint32_t) (word >> 48);
        for (int k = 0; k < 10; ++k) {
            const uint8_t c = (uint8_t) ((word >> (4 * k)) & 0x0Fu);
            const uint8_t s = (uint8_t) ((sgn >> k) & 1u);
            vlut_c14_decode_triplet(c, s, &w[k * 3 + 0], &w[k * 3 + 1], &w[k * 3 + 2]);
        }
        uint8_t dummy = 1u;
        vlut_c14_decode_triplet((uint8_t) ((word >> 40) & 0x0Fu), (uint8_t) ((sgn >> 10) & 1u), &w[30], &w[31], &dummy);
    } else if (enc == WUKONG_VLUT_ENC_C27_TILED) {
        for (int k = 0; k < 10; ++k) {
            const uint8_t u = (uint8_t) ((word >> (5 * k)) & 0x1Fu);
            w[k * 3 + 0] = (uint8_t) (u % 3u);
            w[k * 3 + 1] = (uint8_t) ((u / 3u) % 3u);
            w[k * 3 + 2] = (uint8_t) (u / 9u);
        }
        const uint8_t u10 = (uint8_t) ((word >> 50) & 0x1Fu);
        w[30] = (uint8_t) (u10 % 3u);
        w[31] = (uint8_t) ((u10 / 3u) % 3u);
    } else if (enc == WUKONG_VLUT_ENC_C41_TILED) {
        for (int q = 0; q < 8; ++q) {
            const uint8_t b = (uint8_t) ((word >> (8 * q)) & 0xFFu);
            vlut_c41_decode_quad(b, &w[q * 4 + 0], &w[q * 4 + 1], &w[q * 4 + 2], &w[q * 4 + 3]);
        }
    } else if (enc == WUKONG_VLUT_ENC_I4_TILED) {
        for (int q = 0; q < 8; ++q) {
            const uint8_t b = (uint8_t) ((word >> (8 * q)) & 0xFFu);
            vlut_i4_decode_quad(b, &w[q * 4 + 0], &w[q * 4 + 1], &w[q * 4 + 2], &w[q * 4 + 3]);
        }
    } else if (enc == WUKONG_VLUT_ENC_C16_TILED) {
        for (int p = 0; p < 16; ++p) {
            const uint8_t nib = (uint8_t) ((word >> (4 * p)) & 0x0Fu);
            w[p * 2 + 0] = (uint8_t) (nib & 3u);
            w[p * 2 + 1] = (uint8_t) (nib >> 2);
        }
    }
}

static inline void vlut_decode_src_block(
    enum ggml_type src_type, const void * blk_ptr, ggml_half * out_d, uint8_t * out_w) {
    if (src_type == GGML_TYPE_PTQ1_0) {
        const block_ptq1_0 * blk = (const block_ptq1_0 *) blk_ptr;
        *out_d = blk->d;
        vlut_ptq1_0_decode_trits(blk, out_w);
    } else if (src_type == GGML_TYPE_TQ1_0) {
        const block_tq1_0 * blk = (const block_tq1_0 *) blk_ptr;
        *out_d = blk->d;
        vlut_tq1_0_decode_trits(blk, out_w);
    } else if (src_type == GGML_TYPE_TQ2_0) {
        const block_tq2_0 * blk = (const block_tq2_0 *) blk_ptr;
        *out_d = blk->d;
        vlut_tq2_0_decode_trits(blk, out_w);
    } else if (src_type == GGML_TYPE_PQ2_0) {
        const block_pq2_0 * blk = (const block_pq2_0 *) blk_ptr;
        *out_d = blk->d;
        for (int j = 0; j < QK_PQ2_0; ++j) {
            out_w[j] = (uint8_t) ((blk->qs[j / 4] >> ((j % 4) * 2)) & 3u);
        }
    } else if (src_type == GGML_TYPE_Q2_0) {
        const block_q2_0 * blk = (const block_q2_0 *) blk_ptr;
        *out_d = blk->d;
        for (int j = 0; j < QK2_0; ++j) {
            out_w[j] = (uint8_t) ((blk->qs[j / 4] >> ((j % 4) * 2)) & 3u);
        }
    }
}

static inline void vlut_encode_src_block(
    enum ggml_type src_type, const uint8_t * w, ggml_half d, void * blk_ptr) {
    if (src_type == GGML_TYPE_PTQ1_0) {
        vlut_ptq1_0_encode_trits(w, d, (block_ptq1_0 *) blk_ptr);
    } else if (src_type == GGML_TYPE_TQ1_0) {
        vlut_tq1_0_encode_trits(w, d, (block_tq1_0 *) blk_ptr);
    } else if (src_type == GGML_TYPE_TQ2_0) {
        vlut_tq2_0_encode_trits(w, d, (block_tq2_0 *) blk_ptr);
    } else if (src_type == GGML_TYPE_PQ2_0) {
        block_pq2_0 * blk = (block_pq2_0 *) blk_ptr;
        blk->d = d;
        std::memset(blk->qs, 0, sizeof(blk->qs));
        for (int j = 0; j < QK_PQ2_0; ++j) {
            blk->qs[j / 4] |= (uint8_t) ((w[j] & 3u) << ((j % 4) * 2));
        }
    } else if (src_type == GGML_TYPE_Q2_0) {
        block_q2_0 * blk = (block_q2_0 *) blk_ptr;
        blk->d = d;
        std::memset(blk->qs, 0, sizeof(blk->qs));
        for (int j = 0; j < QK2_0; ++j) {
            blk->qs[j / 4] |= (uint8_t) ((w[j] & 3u) << ((j % 4) * 2));
        }
    }
}

int wukong_vlut_pack(
    enum ggml_type src_type, enum wukong_vlut_encoding enc,
    const void * src, size_t src_bytes,
    void * dst, size_t dst_bytes,
    int64_t n_rows, int64_t k_cols) {
    const size_t need_dst = wukong_vlut_packed_size(src_type, enc, n_rows, k_cols);
    const int qk = vlut_qk_for_type(src_type);
    const size_t blk_bytes = vlut_src_block_bytes(src_type);
    if (!src || !dst || need_dst == 0 || qk == 0 || dst_bytes < need_dst) {
        return -1;
    }
    const int64_t nb = k_cols / qk;
    const size_t need_src = (size_t) n_rows * (size_t) nb * blk_bytes;
    if (src_bytes != need_src) {
        return -1;
    }

    // X16 layouts delegate directly to existing Wukong packers
    if (enc == WUKONG_VLUT_ENC_C14_X16) {
        for (int64_t r = 0; r < n_rows; r += 16) {
            for (int64_t b = 0; b < nb; ++b) {
                if (src_type == GGML_TYPE_PTQ1_0) {
                    wukong_pack_ptq1_0_c14x16((const block_ptq1_0 *) src + r * nb + b, nb,
                        (block_ptq1_0_c14x16 *) dst + (r / 16) * nb + b);
                } else if (src_type == GGML_TYPE_TQ1_0) {
                    wukong_pack_tq1_0_c14x16((const block_tq1_0 *) src + r * nb + b, nb,
                        (block_tq1_0_c14x16 *) dst + (r / 16) * nb + b);
                } else if (src_type == GGML_TYPE_TQ2_0) {
                    wukong_pack_tq2_0_c14x16((const block_tq2_0 *) src + r * nb + b, nb,
                        (block_tq2_0_c14x16 *) dst + (r / 16) * nb + b);
                }
            }
        }
        return 0;
    }
    if (enc == WUKONG_VLUT_ENC_C27_X16) {
        for (int64_t r = 0; r < n_rows; r += 16) {
            for (int64_t b = 0; b < nb; ++b) {
                if (src_type == GGML_TYPE_PTQ1_0) {
                    wukong_pack_ptq1_0_c27x16((const block_ptq1_0 *) src + r * nb + b, nb,
                        (block_ptq1_0_c27x16 *) dst + (r / 16) * nb + b);
                } else if (src_type == GGML_TYPE_TQ1_0) {
                    wukong_pack_tq1_0_c27x16((const block_tq1_0 *) src + r * nb + b, nb,
                        (block_tq1_0_c27x16 *) dst + (r / 16) * nb + b);
                }
            }
        }
        return 0;
    }
    if (enc == WUKONG_VLUT_ENC_C16_X16) {
        for (int64_t r = 0; r < n_rows; r += 16) {
            for (int64_t b = 0; b < nb; ++b) {
                if (src_type == GGML_TYPE_PQ2_0) {
                    wukong_pack_pq2_0_c16x16((const block_pq2_0 *) src + r * nb + b, nb,
                        (block_pq2_0_c16x16 *) dst + (r / 16) * nb + b);
                } else if (src_type == GGML_TYPE_Q2_0) {
                    wukong_pack_q2_0_c16x16((const block_q2_0 *) src + r * nb + b, nb,
                        (block_q2_0_c16x16 *) dst + (r / 16) * nb + b);
                } else if (src_type == GGML_TYPE_TQ2_0) {
                    wukong_pack_tq2_0_c16x16((const block_tq2_0 *) src + r * nb + b, nb,
                        (block_tq2_0_c16x16 *) dst + (r / 16) * nb + b);
                }
            }
        }
        return 0;
    }

    // NC_ST = 64 super-tiled + 4-col tail layouts
    const int n_sb = qk / 32;
    const char * src_c = (const char *) src;
    char * dst_c = (char *) dst;

    const int64_t full_st_rows = (n_rows / VLUT_NC_ST) * VLUT_NC_ST;
    auto pack_tile = [&](int64_t r_base, int st_cols) {
        const size_t tile_blk_bytes = vlut_tiled_blk_bytes(n_sb, st_cols);
        for (int64_t b = 0; b < nb; ++b) {
            char * blk_dst = dst_c + (size_t) b * tile_blk_bytes;
            ggml_half * d_dst = (ggml_half *) blk_dst;
            uint64_t * w_dst = (uint64_t *) (blk_dst + (size_t) st_cols * sizeof(ggml_half));
            for (int r = 0; r < st_cols; ++r) {
                uint8_t w[256];
                ggml_half d = 0;
                const char * blk_src = src_c + ((size_t) (r_base + r) * nb + b) * blk_bytes;
                vlut_decode_src_block(src_type, blk_src, &d, w);
                d_dst[r] = d;
                for (int sb = 0; sb < n_sb; ++sb) {
                    w_dst[(size_t) sb * st_cols + r] = vlut_encode_sb_word(enc, w + sb * 32);
                }
            }
        }
        dst_c += (size_t) nb * tile_blk_bytes;
    };

    for (int64_t r = 0; r < full_st_rows; r += VLUT_NC_ST) {
        pack_tile(r, VLUT_NC_ST);
    }
    for (int64_t r = full_st_rows; r < n_rows; r += 4) {
        pack_tile(r, 4);
    }
    return 0;
}

int wukong_vlut_unpack(
    enum ggml_type src_type, enum wukong_vlut_encoding enc,
    const void * src, size_t src_bytes,
    void * dst, size_t dst_bytes,
    int64_t n_rows, int64_t k_cols) {
    const size_t need_src = wukong_vlut_packed_size(src_type, enc, n_rows, k_cols);
    const int qk = vlut_qk_for_type(src_type);
    const size_t blk_bytes = vlut_src_block_bytes(src_type);
    if (!src || !dst || need_src == 0 || qk == 0 || src_bytes < need_src) {
        return -1;
    }
    const int64_t nb = k_cols / qk;
    const size_t need_dst = (size_t) n_rows * (size_t) nb * blk_bytes;
    if (dst_bytes < need_dst) {
        return -1;
    }

    if (enc == WUKONG_VLUT_ENC_C14_X16) {
        for (int64_t r = 0; r < n_rows; r += 16) {
            for (int64_t b = 0; b < nb; ++b) {
                if (src_type == GGML_TYPE_PTQ1_0) {
                    wukong_unpack_ptq1_0_c14x16((const block_ptq1_0_c14x16 *) src + (r / 16) * nb + b,
                        (block_ptq1_0 *) dst + r * nb + b, nb);
                } else if (src_type == GGML_TYPE_TQ1_0) {
                    wukong_unpack_tq1_0_c14x16((const block_tq1_0_c14x16 *) src + (r / 16) * nb + b,
                        (block_tq1_0 *) dst + r * nb + b, nb);
                } else if (src_type == GGML_TYPE_TQ2_0) {
                    wukong_unpack_tq2_0_c14x16((const block_tq2_0_c14x16 *) src + (r / 16) * nb + b,
                        (block_tq2_0 *) dst + r * nb + b, nb);
                }
            }
        }
        return 0;
    }
    if (enc == WUKONG_VLUT_ENC_C27_X16) {
        for (int64_t r = 0; r < n_rows; r += 16) {
            for (int64_t b = 0; b < nb; ++b) {
                if (src_type == GGML_TYPE_PTQ1_0) {
                    wukong_unpack_ptq1_0_c27x16((const block_ptq1_0_c27x16 *) src + (r / 16) * nb + b,
                        (block_ptq1_0 *) dst + r * nb + b, nb);
                } else if (src_type == GGML_TYPE_TQ1_0) {
                    wukong_unpack_tq1_0_c27x16((const block_tq1_0_c27x16 *) src + (r / 16) * nb + b,
                        (block_tq1_0 *) dst + r * nb + b, nb);
                }
            }
        }
        return 0;
    }
    if (enc == WUKONG_VLUT_ENC_C16_X16) {
        for (int64_t r = 0; r < n_rows; r += 16) {
            for (int64_t b = 0; b < nb; ++b) {
                if (src_type == GGML_TYPE_PQ2_0) {
                    wukong_unpack_pq2_0_c16x16((const block_pq2_0_c16x16 *) src + (r / 16) * nb + b,
                        (block_pq2_0 *) dst + r * nb + b, nb);
                } else if (src_type == GGML_TYPE_Q2_0) {
                    wukong_unpack_q2_0_c16x16((const block_q2_0_c16x16 *) src + (r / 16) * nb + b,
                        (block_q2_0 *) dst + r * nb + b, nb);
                } else if (src_type == GGML_TYPE_TQ2_0) {
                    wukong_unpack_tq2_0_c16x16((const block_tq2_0_c16x16 *) src + (r / 16) * nb + b,
                        (block_tq2_0 *) dst + r * nb + b, nb);
                }
            }
        }
        return 0;
    }

    const int n_sb = qk / 32;
    const char * src_c = (const char *) src;
    char * dst_c = (char *) dst;

    const int64_t full_st_rows = (n_rows / VLUT_NC_ST) * VLUT_NC_ST;
    auto unpack_tile = [&](int64_t r_base, int st_cols) {
        const size_t tile_blk_bytes = vlut_tiled_blk_bytes(n_sb, st_cols);
        for (int64_t b = 0; b < nb; ++b) {
            const char * blk_src = src_c + (size_t) b * tile_blk_bytes;
            const ggml_half * d_src = (const ggml_half *) blk_src;
            const uint64_t * w_src = (const uint64_t *) (blk_src + (size_t) st_cols * sizeof(ggml_half));
            for (int r = 0; r < st_cols; ++r) {
                uint8_t w[256];
                for (int sb = 0; sb < n_sb; ++sb) {
                    vlut_decode_sb_word(enc, w_src[(size_t) sb * st_cols + r], w + sb * 32);
                }
                char * blk_dst = dst_c + ((size_t) (r_base + r) * nb + b) * blk_bytes;
                vlut_encode_src_block(src_type, w, d_src[r], blk_dst);
            }
        }
        src_c += (size_t) nb * tile_blk_bytes;
    };

    for (int64_t r = 0; r < full_st_rows; r += VLUT_NC_ST) {
        unpack_tile(r, VLUT_NC_ST);
    }
    for (int64_t r = full_st_rows; r < n_rows; r += 4) {
        unpack_tile(r, 4);
    }
    return 0;
}

// ============================================================================
// Fused Activation Quantization (F32 / Q8_0 / Q8_K -> Vector-Tiled [k][B])
// ============================================================================

static inline size_t vlut_act_block_bytes(enum wukong_vlut_act_type act_type, int tile_m) {
    const int qk = (act_type == WUKONG_VLUT_ACT_Q8_K) ? QK_K : QK8_0;
    const size_t raw = (sizeof(float) + (size_t) qk * sizeof(int8_t)) * (size_t) tile_m;
    return (raw + 63u) & ~size_t(63u);
}

size_t wukong_vlut_act_size(
    enum wukong_vlut_act_type act_type, int64_t m_rows, int64_t k_cols, int tile_m) {
    if (m_rows <= 0 || k_cols <= 0 || (tile_m != 4 && tile_m != 8 && tile_m != 16 && tile_m != 32 && tile_m != 64)) {
        return 0;
    }
    const int qk = (act_type == WUKONG_VLUT_ACT_Q8_K) ? QK_K : QK8_0;
    if (k_cols % qk != 0) {
        return 0;
    }
    const int64_t n_tiles = (m_rows + tile_m - 1) / tile_m;
    const int64_t n_blk   = k_cols / qk;
    return 64u + (size_t) n_tiles * (size_t) n_blk * vlut_act_block_bytes(act_type, tile_m);
}

static inline const char * vlut_act_tile_ptr(const void * vy_act, int64_t tile_idx, int64_t n_blk, size_t blk_bytes) {
    // Base 64-byte aligned inside buffer (+64 slack)
    const uintptr_t base = ((uintptr_t) vy_act + 63u) & ~uintptr_t(63u);
    return (const char *) base + (size_t) tile_idx * (size_t) n_blk * blk_bytes;
}

static inline char * vlut_act_tile_ptr_mut(void * vy_act, int64_t tile_idx, int64_t n_blk, size_t blk_bytes) {
    const uintptr_t base = ((uintptr_t) vy_act + 63u) & ~uintptr_t(63u);
    return (char *) base + (size_t) tile_idx * (size_t) n_blk * blk_bytes;
}

static inline void vlut_quantize_vec32_q8_0(const float * x, float * out_d, int8_t out_q[32]) {
#if WUKONG_VLUT_AVX2
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 m0 = _mm256_and_ps(_mm256_loadu_ps(x +  0), abs_mask);
    __m256 m1 = _mm256_and_ps(_mm256_loadu_ps(x +  8), abs_mask);
    __m256 m2 = _mm256_and_ps(_mm256_loadu_ps(x + 16), abs_mask);
    __m256 m3 = _mm256_and_ps(_mm256_loadu_ps(x + 24), abs_mask);
    m0 = _mm256_max_ps(m0, m1);
    m2 = _mm256_max_ps(m2, m3);
    m0 = _mm256_max_ps(m0, m2);
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m0), _mm256_extractf128_ps(m0, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    const float amax = _mm_cvtss_f32(m128);
    const float d    = amax / 127.0f;
    const float id   = (d != 0.0f) ? (1.0f / d) : 0.0f;
    *out_d = vlut_fp16_to_fp32(vlut_fp32_to_fp16(d));
    const __m256 vid  = _mm256_set1_ps(id);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i i0  = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x +  0), vid));
    const __m256i i1  = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x +  8), vid));
    const __m256i i2  = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 16), vid));
    const __m256i i3  = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 24), vid));
    const __m256i p01 = _mm256_packs_epi32(i0, i1);
    const __m256i p23 = _mm256_packs_epi32(i2, i3);
    const __m256i q   = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm);
    _mm256_storeu_si256((__m256i *) out_q, q);
#elif WUKONG_VLUT_SIMD
    const __m128 abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    __m128 m0 = _mm_and_ps(_mm_loadu_ps(x +  0), abs_mask);
    __m128 m1 = _mm_and_ps(_mm_loadu_ps(x +  4), abs_mask);
    __m128 m2 = _mm_and_ps(_mm_loadu_ps(x +  8), abs_mask);
    __m128 m3 = _mm_and_ps(_mm_loadu_ps(x + 12), abs_mask);
    __m128 m4 = _mm_and_ps(_mm_loadu_ps(x + 16), abs_mask);
    __m128 m5 = _mm_and_ps(_mm_loadu_ps(x + 20), abs_mask);
    __m128 m6 = _mm_and_ps(_mm_loadu_ps(x + 24), abs_mask);
    __m128 m7 = _mm_and_ps(_mm_loadu_ps(x + 28), abs_mask);
    m0 = _mm_max_ps(m0, m1);
    m2 = _mm_max_ps(m2, m3);
    m4 = _mm_max_ps(m4, m5);
    m6 = _mm_max_ps(m6, m7);
    m0 = _mm_max_ps(m0, m2);
    m4 = _mm_max_ps(m4, m6);
    m0 = _mm_max_ps(m0, m4);
    m0 = _mm_max_ps(m0, _mm_movehl_ps(m0, m0));
    m0 = _mm_max_ss(m0, _mm_shuffle_ps(m0, m0, 1));
    const float amax = _mm_cvtss_f32(m0);
    const float d    = amax / 127.0f;
    const float id   = (d != 0.0f) ? (1.0f / d) : 0.0f;
    *out_d = vlut_fp16_to_fp32(vlut_fp32_to_fp16(d));
    const __m128 vid = _mm_set1_ps(id);
    for (int g = 0; g < 2; ++g) {
        const __m128i i0 = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(x + g * 16 +  0), vid));
        const __m128i i1 = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(x + g * 16 +  4), vid));
        const __m128i i2 = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(x + g * 16 +  8), vid));
        const __m128i i3 = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(x + g * 16 + 12), vid));
        const __m128i p0 = _mm_packs_epi32(i0, i1);
        const __m128i p1 = _mm_packs_epi32(i2, i3);
        _mm_storeu_si128((__m128i *) (out_q + g * 16), _mm_packs_epi16(p0, p1));
    }
#else
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float a = std::fabs(x[j]);
        if (a > amax) amax = a;
    }
    const float d  = amax / 127.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    *out_d = vlut_fp16_to_fp32(vlut_fp32_to_fp16(d));
    for (int j = 0; j < 32; ++j) {
        const int v = (int) std::lroundf(x[j] * id);
        out_q[j] = (int8_t) std::max(-128, std::min(127, v));
    }
#endif
}

static inline void vlut_quantize_vec256_q8_K(const float * x, float * out_d, int8_t out_q[256]) {
#if WUKONG_VLUT_AVX2
    __m256 vmax0 = _mm256_loadu_ps(x +  0);
    __m256 vmax1 = _mm256_loadu_ps(x +  8);
    __m256 vmin0 = vmax0;
    __m256 vmin1 = vmax1;
    for (int j = 16; j < QK_K; j += 16) {
        const __m256 x0 = _mm256_loadu_ps(x + j + 0);
        const __m256 x1 = _mm256_loadu_ps(x + j + 8);
        vmax0 = _mm256_max_ps(vmax0, x0);
        vmax1 = _mm256_max_ps(vmax1, x1);
        vmin0 = _mm256_min_ps(vmin0, x0);
        vmin1 = _mm256_min_ps(vmin1, x1);
    }
    const __m256 vmax256 = _mm256_max_ps(vmax0, vmax1);
    const __m256 vmin256 = _mm256_min_ps(vmin0, vmin1);
    __m128 vmax = _mm_max_ps(_mm256_castps256_ps128(vmax256), _mm256_extractf128_ps(vmax256, 1));
    __m128 vmin = _mm_min_ps(_mm256_castps256_ps128(vmin256), _mm256_extractf128_ps(vmin256, 1));
    vmax = _mm_max_ps(vmax, _mm_movehl_ps(vmax, vmax));
    vmin = _mm_min_ps(vmin, _mm_movehl_ps(vmin, vmin));
    vmax = _mm_max_ss(vmax, _mm_shuffle_ps(vmax, vmax, 1));
    vmin = _mm_min_ss(vmin, _mm_shuffle_ps(vmin, vmin, 1));
    const float max_pos = _mm_cvtss_f32(vmax);
    const float min_neg = _mm_cvtss_f32(vmin);
    const float amax    = (max_pos >= -min_neg) ? max_pos : -min_neg;
    if (!(amax > 0.0f)) {
        *out_d = 0.0f;
        std::memset(out_q, 0, QK_K);
        return;
    }
    const float max_val = (max_pos >= -min_neg) ? max_pos : min_neg;
    const float iscale  = -127.0f / max_val;
    *out_d = 1.0f / iscale;
    const __m256 vid     = _mm256_set1_ps(iscale);
    const __m256i vmax16 = _mm256_set1_epi16(127);
    const __m256i perm   = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int g = 0; g < 8; ++g) {
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + g * 32 +  0), vid));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + g * 32 +  8), vid));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + g * 32 + 16), vid));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + g * 32 + 24), vid));
        const __m256i p0 = _mm256_min_epi16(_mm256_packs_epi32(i0, i1), vmax16);
        const __m256i p1 = _mm256_min_epi16(_mm256_packs_epi32(i2, i3), vmax16);
        const __m256i q  = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p0, p1), perm);
        _mm256_storeu_si256((__m256i *) (out_q + g * 32), q);
    }
#else
    float max_val = 0.0f;
    float amax    = 0.0f;
    for (int j = 0; j < QK_K; ++j) {
        const float ax = std::fabs(x[j]);
        if (ax > amax) {
            amax = ax;
            max_val = x[j];
        }
    }
    if (amax == 0.0f) {
        *out_d = 0.0f;
        std::memset(out_q, 0, QK_K);
        return;
    }
    const float iscale = -127.0f / max_val;
    *out_d = 1.0f / iscale;
#if WUKONG_VLUT_SIMD
    const __m128 vid   = _mm_set1_ps(iscale);
    const __m128i vmax = _mm_set1_epi16(127);
    for (int g = 0; g < 16; ++g) {
        const __m128i i0 = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(x + g * 16 +  0), vid));
        const __m128i i1 = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(x + g * 16 +  4), vid));
        const __m128i i2 = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(x + g * 16 +  8), vid));
        const __m128i i3 = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(x + g * 16 + 12), vid));
        const __m128i p0 = _mm_min_epi16(_mm_packs_epi32(i0, i1), vmax);
        const __m128i p1 = _mm_min_epi16(_mm_packs_epi32(i2, i3), vmax);
        _mm_storeu_si128((__m128i *) (out_q + g * 16), _mm_packs_epi16(p0, p1));
    }
#else
    for (int j = 0; j < QK_K; ++j) {
        const int v = (int) std::lrintf(iscale * x[j]);
        out_q[j] = (int8_t) std::min(127, std::max(-128, v));
    }
#endif
#endif
}

template <int B>
static inline void vlut_transpose_block_to_tile(
    const int8_t tmp_q[B][256], int qk, int8_t * dst_qs) {
    if constexpr (B == 4) {
        for (int k = 0; k < qk; ++k) {
            dst_qs[(size_t) k * 4 + 0] = tmp_q[0][k];
            dst_qs[(size_t) k * 4 + 1] = tmp_q[1][k];
            dst_qs[(size_t) k * 4 + 2] = tmp_q[2][k];
            dst_qs[(size_t) k * 4 + 3] = tmp_q[3][k];
        }
        return;
    }
#if WUKONG_VLUT_AVX2
    if constexpr (B >= 16) {
        for (int m0 = 0; m0 < B; m0 += 16) {
            for (int k0 = 0; k0 < qk; k0 += 16) {
                const int8_t * rows[16] = {
                    &tmp_q[m0 +  0][k0], &tmp_q[m0 +  1][k0], &tmp_q[m0 +  2][k0], &tmp_q[m0 +  3][k0],
                    &tmp_q[m0 +  4][k0], &tmp_q[m0 +  5][k0], &tmp_q[m0 +  6][k0], &tmp_q[m0 +  7][k0],
                    &tmp_q[m0 +  8][k0], &tmp_q[m0 +  9][k0], &tmp_q[m0 + 10][k0], &tmp_q[m0 + 11][k0],
                    &tmp_q[m0 + 12][k0], &tmp_q[m0 + 13][k0], &tmp_q[m0 + 14][k0], &tmp_q[m0 + 15][k0],
                };
                vlut_transpose_16x16_u8(rows, dst_qs + (size_t) k0 * B + m0, B);
            }
        }
        return;
    }
#endif
#if WUKONG_VLUT_SIMD
    for (int m0 = 0; m0 < B; m0 += 8) {
        for (int k0 = 0; k0 < qk; k0 += 8) {
            const int8_t * rows[8] = {
                &tmp_q[m0 + 0][k0], &tmp_q[m0 + 1][k0], &tmp_q[m0 + 2][k0], &tmp_q[m0 + 3][k0],
                &tmp_q[m0 + 4][k0], &tmp_q[m0 + 5][k0], &tmp_q[m0 + 6][k0], &tmp_q[m0 + 7][k0],
            };
            vlut_transpose_8x8_u8(rows, dst_qs + (size_t) k0 * B + m0, B);
        }
    }
#else
    for (int k = 0; k < qk; ++k) {
        for (int m = 0; m < B; ++m) {
            dst_qs[(size_t) k * B + m] = tmp_q[m][k];
        }
    }
#endif
}

template <int B>
static void vlut_quantize_act_impl(
    enum wukong_vlut_act_type act_type,
    const float * src1, size_t src1_stride_floats,
    void * dst_act, int64_t m_rows, int64_t k_cols, int ith, int nth) {
    const int qk = (act_type == WUKONG_VLUT_ACT_Q8_K) ? QK_K : QK8_0;
    const int64_t n_tiles   = (m_rows + B - 1) / B;
    const int64_t n_blk     = k_cols / qk;
    const size_t  blk_bytes = vlut_act_block_bytes(act_type, B);
    const int64_t total     = n_tiles * n_blk;

    for (int64_t work = ith; work < total; work += nth) {
        const int64_t t  = work / n_blk;
        const int64_t bk = work % n_blk;
        const int64_t m_base = t * B;
        const int m_eff = (int) std::min<int64_t>(B, m_rows - m_base);

        char * blk_ptr = vlut_act_tile_ptr_mut(dst_act, t, n_blk, blk_bytes) + (size_t) bk * blk_bytes;
        float * dst_d  = (float *) blk_ptr;
        int8_t * dst_qs = (int8_t *) (blk_ptr + sizeof(float) * B);

        alignas(64) int8_t tmp_q[B][256];
        for (int m = 0; m < m_eff; ++m) {
            const float * row_x = src1 + (size_t) (m_base + m) * src1_stride_floats + (size_t) bk * qk;
            if (act_type == WUKONG_VLUT_ACT_Q8_K) {
                vlut_quantize_vec256_q8_K(row_x, &dst_d[m], tmp_q[m]);
            } else {
                vlut_quantize_vec32_q8_0(row_x, &dst_d[m], tmp_q[m]);
            }
        }
        for (int m = m_eff; m < B; ++m) {
            dst_d[m] = 0.0f;
            std::memset(tmp_q[m], 0, (size_t) qk);
        }
        vlut_transpose_block_to_tile<B>(tmp_q, qk, dst_qs);
    }
}

void wukong_vlut_quantize_act(
    enum wukong_vlut_act_type act_type,
    const float * src1, size_t src1_stride_floats,
    void * dst_act, int64_t m_rows, int64_t k_cols, int tile_m,
    int ith, int nth) {
    if (!src1 || !dst_act || m_rows <= 0 || k_cols <= 0 || nth <= 0) return;
    if (tile_m == 4)       vlut_quantize_act_impl<4> (act_type, src1, src1_stride_floats, dst_act, m_rows, k_cols, ith, nth);
    else if (tile_m == 8)  vlut_quantize_act_impl<8> (act_type, src1, src1_stride_floats, dst_act, m_rows, k_cols, ith, nth);
    else if (tile_m == 16) vlut_quantize_act_impl<16>(act_type, src1, src1_stride_floats, dst_act, m_rows, k_cols, ith, nth);
    else if (tile_m == 32) vlut_quantize_act_impl<32>(act_type, src1, src1_stride_floats, dst_act, m_rows, k_cols, ith, nth);
    else if (tile_m == 64) vlut_quantize_act_impl<64>(act_type, src1, src1_stride_floats, dst_act, m_rows, k_cols, ith, nth);
}

template <int B>
static void vlut_pack_q8_0_to_tile(
    const block_q8_0 * src_q8_0, size_t row_stride_blocks,
    void * dst_act, int64_t m_rows, int64_t k_cols, int ith, int nth) {
    const int64_t n_tiles   = (m_rows + B - 1) / B;
    const int64_t n_blk     = k_cols / QK8_0;
    const size_t  blk_bytes = vlut_act_block_bytes(WUKONG_VLUT_ACT_Q8_0, B);
    const int64_t total     = n_tiles * n_blk;

    for (int64_t work = ith; work < total; work += nth) {
        const int64_t t  = work / n_blk;
        const int64_t bk = work % n_blk;
        const int64_t m_base = t * B;
        const int m_eff = (int) std::min<int64_t>(B, m_rows - m_base);

        char * blk_ptr = vlut_act_tile_ptr_mut(dst_act, t, n_blk, blk_bytes) + (size_t) bk * blk_bytes;
        float * dst_d  = (float *) blk_ptr;
        int8_t * dst_qs = (int8_t *) (blk_ptr + sizeof(float) * B);

        alignas(64) int8_t tmp_q[B][256];
        for (int m = 0; m < m_eff; ++m) {
            const block_q8_0 & b = src_q8_0[(size_t) (m_base + m) * row_stride_blocks + bk];
            dst_d[m] = vlut_fp16_to_fp32(b.d);
            std::memcpy(tmp_q[m], b.qs, QK8_0);
        }
        for (int m = m_eff; m < B; ++m) {
            dst_d[m] = 0.0f;
            std::memset(tmp_q[m], 0, QK8_0);
        }
        vlut_transpose_block_to_tile<B>(tmp_q, QK8_0, dst_qs);
    }
}

void wukong_vlut_quantize_act_from_q8_0(
    const void * src_q8_0, size_t row_stride_blocks,
    void * dst_act, int64_t m_rows, int64_t k_cols, int tile_m, int ith, int nth) {
    const block_q8_0 * q = (const block_q8_0 *) src_q8_0;
    if (tile_m == 4)       vlut_pack_q8_0_to_tile<4> (q, row_stride_blocks, dst_act, m_rows, k_cols, ith, nth);
    else if (tile_m == 8)  vlut_pack_q8_0_to_tile<8> (q, row_stride_blocks, dst_act, m_rows, k_cols, ith, nth);
    else if (tile_m == 16) vlut_pack_q8_0_to_tile<16>(q, row_stride_blocks, dst_act, m_rows, k_cols, ith, nth);
    else if (tile_m == 32) vlut_pack_q8_0_to_tile<32>(q, row_stride_blocks, dst_act, m_rows, k_cols, ith, nth);
    else if (tile_m == 64) vlut_pack_q8_0_to_tile<64>(q, row_stride_blocks, dst_act, m_rows, k_cols, ith, nth);
}

template <int B>
static void vlut_pack_q8_K_to_tile(
    const block_q8_K * src_q8_K, size_t row_stride_blocks,
    void * dst_act, int64_t m_rows, int64_t k_cols, int ith, int nth) {
    const int64_t n_tiles   = (m_rows + B - 1) / B;
    const int64_t n_blk     = k_cols / QK_K;
    const size_t  blk_bytes = vlut_act_block_bytes(WUKONG_VLUT_ACT_Q8_K, B);
    const int64_t total     = n_tiles * n_blk;

    for (int64_t work = ith; work < total; work += nth) {
        const int64_t t  = work / n_blk;
        const int64_t bk = work % n_blk;
        const int64_t m_base = t * B;
        const int m_eff = (int) std::min<int64_t>(B, m_rows - m_base);

        char * blk_ptr = vlut_act_tile_ptr_mut(dst_act, t, n_blk, blk_bytes) + (size_t) bk * blk_bytes;
        float * dst_d  = (float *) blk_ptr;
        int8_t * dst_qs = (int8_t *) (blk_ptr + sizeof(float) * B);

        alignas(64) int8_t tmp_q[B][256];
        for (int m = 0; m < m_eff; ++m) {
            const block_q8_K & b = src_q8_K[(size_t) (m_base + m) * row_stride_blocks + bk];
            dst_d[m] = b.d;
            std::memcpy(tmp_q[m], b.qs, QK_K);
        }
        for (int m = m_eff; m < B; ++m) {
            dst_d[m] = 0.0f;
            std::memset(tmp_q[m], 0, QK_K);
        }
        vlut_transpose_block_to_tile<B>(tmp_q, QK_K, dst_qs);
    }
}

void wukong_vlut_quantize_act_from_q8_K(
    const void * src_q8_K, size_t row_stride_blocks,
    void * dst_act, int64_t m_rows, int64_t k_cols, int tile_m, int ith, int nth) {
    const block_q8_K * q = (const block_q8_K *) src_q8_K;
    if (tile_m == 4)       vlut_pack_q8_K_to_tile<4> (q, row_stride_blocks, dst_act, m_rows, k_cols, ith, nth);
    else if (tile_m == 8)  vlut_pack_q8_K_to_tile<8> (q, row_stride_blocks, dst_act, m_rows, k_cols, ith, nth);
    else if (tile_m == 16) vlut_pack_q8_K_to_tile<16>(q, row_stride_blocks, dst_act, m_rows, k_cols, ith, nth);
    else if (tile_m == 32) vlut_pack_q8_K_to_tile<32>(q, row_stride_blocks, dst_act, m_rows, k_cols, ith, nth);
    else if (tile_m == 64) vlut_pack_q8_K_to_tile<64>(q, row_stride_blocks, dst_act, m_rows, k_cols, ith, nth);
}

// ============================================================================
// Streamed Vector-LUT Construction (128-bit XMM / 256-bit AVX2 YMM)
// ============================================================================

template <int B>
struct alignas((B * 2 >= 64) ? 64 : (B * 2)) vlut_vec {
    int16_t v[B];
};

#if WUKONG_VLUT_SIMD
template <int B>
static inline __m128i vlut_load_act_chunk(const int8_t * p) {
    if constexpr (B == 4) {
        int32_t v4 = 0;
        std::memcpy(&v4, p, 4);
#if defined(__SSE4_1__) || defined(__AVX__) || defined(__XOP__)
        return _mm_cvtepi8_epi16(_mm_cvtsi32_si128(v4));
#else
        const __m128i v = _mm_cvtsi32_si128(v4);
        return _mm_srai_epi16(_mm_unpacklo_epi8(v, v), 8);
#endif
    } else {
        return vlut_cvtepi8_epi16_lo(p);
    }
}

template <int B>
static inline void vlut_store_lut_chunk(int16_t * dst, __m128i v) {
    if constexpr (B == 4) {
        _mm_storel_epi64((__m128i *) dst, v);
    } else {
        _mm_store_si128((__m128i *) dst, v);
    }
}

template <int B>
static inline __m128i vlut_load_lut_chunk(const int16_t * src) {
    if constexpr (B == 4) {
        return _mm_loadl_epi64((const __m128i *) src);
    } else {
        return _mm_load_si128((const __m128i *) src);
    }
}
#endif

#if WUKONG_VLUT_AVX2
static inline __m256i vlut_load_act_chunk256(const int8_t * p) {
    return _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) p));
}

static inline void vlut_store_lut_chunk256(int16_t * dst, __m256i v) {
    _mm256_store_si256((__m256i *) dst, v);
}

static inline __m256i vlut_load_lut_chunk256(const int16_t * src) {
    return _mm256_load_si256((const __m256i *) src);
}
#endif

// Build 14-entry C-14 butterfly for triplet (a0, a1, a2) across B tokens
template <int B>
static inline void vlut_build_c14_triplet(
    const int8_t * y0, const int8_t * y1, const int8_t * y2, vlut_vec<B> out[14]) {
#if WUKONG_VLUT_AVX2
    if constexpr (B >= 16) {
        const __m256i zero = _mm256_setzero_si256();
        for (int c = 0; c < B; c += 16) {
            const __m256i a0 = vlut_load_act_chunk256(y0 + c);
            const __m256i a1 = vlut_load_act_chunk256(y1 + c);
            const __m256i a2 = y2 ? vlut_load_act_chunk256(y2 + c) : zero;
            const __m256i d2m1 = _mm256_sub_epi16(a2, a1);
            const __m256i d2p1 = _mm256_add_epi16(a2, a1);
            vlut_store_lut_chunk256(out[ 0].v + c, zero);
            vlut_store_lut_chunk256(out[ 1].v + c, a0);
            vlut_store_lut_chunk256(out[ 2].v + c, _mm256_sub_epi16(a1, a0));
            vlut_store_lut_chunk256(out[ 3].v + c, a1);
            vlut_store_lut_chunk256(out[ 4].v + c, _mm256_add_epi16(a1, a0));
            if (y2) {
                vlut_store_lut_chunk256(out[ 5].v + c, _mm256_sub_epi16(d2m1, a0));
                vlut_store_lut_chunk256(out[ 6].v + c, d2m1);
                vlut_store_lut_chunk256(out[ 7].v + c, _mm256_add_epi16(d2m1, a0));
                vlut_store_lut_chunk256(out[ 8].v + c, _mm256_sub_epi16(a2, a0));
                vlut_store_lut_chunk256(out[ 9].v + c, a2);
                vlut_store_lut_chunk256(out[10].v + c, _mm256_add_epi16(a2, a0));
                vlut_store_lut_chunk256(out[11].v + c, _mm256_sub_epi16(d2p1, a0));
                vlut_store_lut_chunk256(out[12].v + c, d2p1);
                vlut_store_lut_chunk256(out[13].v + c, _mm256_add_epi16(d2p1, a0));
            }
        }
        return;
    }
#endif
#if WUKONG_VLUT_SIMD
    const __m128i zero = _mm_setzero_si128();
    constexpr int STEP = (B == 4) ? 4 : 8;
    for (int c = 0; c < B; c += STEP) {
        const __m128i a0 = vlut_load_act_chunk<B>(y0 + c);
        const __m128i a1 = vlut_load_act_chunk<B>(y1 + c);
        const __m128i a2 = y2 ? vlut_load_act_chunk<B>(y2 + c) : zero;
        const __m128i d2m1 = _mm_sub_epi16(a2, a1);
        const __m128i d2p1 = _mm_add_epi16(a2, a1);
        vlut_store_lut_chunk<B>(out[ 0].v + c, zero);
        vlut_store_lut_chunk<B>(out[ 1].v + c, a0);
        vlut_store_lut_chunk<B>(out[ 2].v + c, _mm_sub_epi16(a1, a0));
        vlut_store_lut_chunk<B>(out[ 3].v + c, a1);
        vlut_store_lut_chunk<B>(out[ 4].v + c, _mm_add_epi16(a1, a0));
        if (y2) {
            vlut_store_lut_chunk<B>(out[ 5].v + c, _mm_sub_epi16(d2m1, a0));
            vlut_store_lut_chunk<B>(out[ 6].v + c, d2m1);
            vlut_store_lut_chunk<B>(out[ 7].v + c, _mm_add_epi16(d2m1, a0));
            vlut_store_lut_chunk<B>(out[ 8].v + c, _mm_sub_epi16(a2, a0));
            vlut_store_lut_chunk<B>(out[ 9].v + c, a2);
            vlut_store_lut_chunk<B>(out[10].v + c, _mm_add_epi16(a2, a0));
            vlut_store_lut_chunk<B>(out[11].v + c, _mm_sub_epi16(d2p1, a0));
            vlut_store_lut_chunk<B>(out[12].v + c, d2p1);
            vlut_store_lut_chunk<B>(out[13].v + c, _mm_add_epi16(d2p1, a0));
        }
    }
#else
    for (int m = 0; m < B; ++m) {
        const int16_t a0 = y0[m];
        const int16_t a1 = y1[m];
        const int16_t a2 = y2 ? y2[m] : 0;
        out[ 0].v[m] = 0;
        out[ 1].v[m] = a0;
        out[ 2].v[m] = (int16_t) (a1 - a0);
        out[ 3].v[m] = a1;
        out[ 4].v[m] = (int16_t) (a1 + a0);
        if (y2) {
            out[ 5].v[m] = (int16_t) (a2 - a1 - a0);
            out[ 6].v[m] = (int16_t) (a2 - a1);
            out[ 7].v[m] = (int16_t) (a2 - a1 + a0);
            out[ 8].v[m] = (int16_t) (a2 - a0);
            out[ 9].v[m] = a2;
            out[10].v[m] = (int16_t) (a2 + a0);
            out[11].v[m] = (int16_t) (a2 + a1 - a0);
            out[12].v[m] = (int16_t) (a2 + a1);
            out[13].v[m] = (int16_t) (a2 + a1 + a0);
        }
    }
#endif
}

template <int B>
static inline void vlut_build_c27_triplet(
    const int8_t * y0, const int8_t * y1, const int8_t * y2, vlut_vec<B> out[27]) {
#if WUKONG_VLUT_AVX2
    if constexpr (B >= 16) {
        const __m256i zero = _mm256_setzero_si256();
        for (int c = 0; c < B; c += 16) {
            const __m256i a0 = vlut_load_act_chunk256(y0 + c);
            const __m256i a1 = vlut_load_act_chunk256(y1 + c);
            const __m256i a2 = y2 ? vlut_load_act_chunk256(y2 + c) : zero;
            const __m256i d2m1 = _mm256_sub_epi16(a2, a1);
            const __m256i d2p1 = _mm256_add_epi16(a2, a1);
            const __m256i e[14] = {
                zero,
                a0,
                _mm256_sub_epi16(a1, a0),
                a1,
                _mm256_add_epi16(a1, a0),
                _mm256_sub_epi16(d2m1, a0),
                d2m1,
                _mm256_add_epi16(d2m1, a0),
                _mm256_sub_epi16(a2, a0),
                a2,
                _mm256_add_epi16(a2, a0),
                _mm256_sub_epi16(d2p1, a0),
                d2p1,
                _mm256_add_epi16(d2p1, a0),
            };
            vlut_store_lut_chunk256(out[13].v + c, zero);
            for (int i = 1; i <= 13; ++i) {
                vlut_store_lut_chunk256(out[13 + i].v + c, e[i]);
                vlut_store_lut_chunk256(out[13 - i].v + c, _mm256_sub_epi16(zero, e[i]));
            }
        }
        return;
    }
#endif
#if WUKONG_VLUT_SIMD
    const __m128i zero = _mm_setzero_si128();
    constexpr int STEP = (B == 4) ? 4 : 8;
    for (int c = 0; c < B; c += STEP) {
        const __m128i a0 = vlut_load_act_chunk<B>(y0 + c);
        const __m128i a1 = vlut_load_act_chunk<B>(y1 + c);
        const __m128i a2 = y2 ? vlut_load_act_chunk<B>(y2 + c) : zero;
        const __m128i d2m1 = _mm_sub_epi16(a2, a1);
        const __m128i d2p1 = _mm_add_epi16(a2, a1);
        const __m128i e[14] = {
            zero,
            a0,
            _mm_sub_epi16(a1, a0),
            a1,
            _mm_add_epi16(a1, a0),
            _mm_sub_epi16(d2m1, a0),
            d2m1,
            _mm_add_epi16(d2m1, a0),
            _mm_sub_epi16(a2, a0),
            a2,
            _mm_add_epi16(a2, a0),
            _mm_sub_epi16(d2p1, a0),
            d2p1,
            _mm_add_epi16(d2p1, a0),
        };
        vlut_store_lut_chunk<B>(out[13].v + c, zero);
        for (int i = 1; i <= 13; ++i) {
            vlut_store_lut_chunk<B>(out[13 + i].v + c, e[i]);
            vlut_store_lut_chunk<B>(out[13 - i].v + c, _mm_sub_epi16(zero, e[i]));
        }
    }
#else
    for (int m = 0; m < B; ++m) {
        const int16_t a0 = y0[m];
        const int16_t a1 = y1[m];
        const int16_t a2 = y2 ? y2[m] : 0;
        for (int t2 = 0; t2 < 3; ++t2) {
            for (int t1 = 0; t1 < 3; ++t1) {
                for (int t0 = 0; t0 < 3; ++t0) {
                    const int idx = t0 + 3 * t1 + 9 * t2;
                    out[idx].v[m] = (int16_t) ((t0 - 1) * a0 + (t1 - 1) * a1 + (t2 - 1) * a2);
                }
            }
        }
    }
#endif
}

template <int B>
static inline void vlut_build_c41_quad(
    const int8_t * y0, const int8_t * y1, const int8_t * y2, const int8_t * y3, vlut_vec<B> out[41]) {
    vlut_build_c14_triplet<B>(y0, y1, y2, out); // fills out[0..13]
#if WUKONG_VLUT_AVX2
    if constexpr (B >= 16) {
        for (int c = 0; c < B; c += 16) {
            const __m256i a3 = vlut_load_act_chunk256(y3 + c);
            vlut_store_lut_chunk256(out[27].v + c, a3);
            for (int i = 1; i <= 13; ++i) {
                const __m256i ei = vlut_load_lut_chunk256(out[i].v + c);
                vlut_store_lut_chunk256(out[27 + i].v + c, _mm256_add_epi16(a3, ei));
                vlut_store_lut_chunk256(out[27 - i].v + c, _mm256_sub_epi16(a3, ei));
            }
        }
        return;
    }
#endif
#if WUKONG_VLUT_SIMD
    constexpr int STEP = (B == 4) ? 4 : 8;
    for (int c = 0; c < B; c += STEP) {
        const __m128i a3 = vlut_load_act_chunk<B>(y3 + c);
        vlut_store_lut_chunk<B>(out[27].v + c, a3);
        for (int i = 1; i <= 13; ++i) {
            const __m128i ei = vlut_load_lut_chunk<B>(out[i].v + c);
            vlut_store_lut_chunk<B>(out[27 + i].v + c, _mm_add_epi16(a3, ei));
            vlut_store_lut_chunk<B>(out[27 - i].v + c, _mm_sub_epi16(a3, ei));
        }
    }
#else
    for (int m = 0; m < B; ++m) {
        const int16_t a3 = y3[m];
        out[27].v[m] = a3;
        for (int i = 1; i <= 13; ++i) {
            out[27 + i].v[m] = (int16_t) (a3 + out[i].v[m]);
            out[27 - i].v[m] = (int16_t) (a3 - out[i].v[m]);
        }
    }
#endif
}

template <int B>
static inline void vlut_build_i4_quad(
    const int8_t * y0, const int8_t * y1, const int8_t * y2, const int8_t * y3, vlut_vec<B> out[81]) {
    alignas(64) vlut_vec<B> c41[41];
    vlut_build_c41_quad<B>(y0, y1, y2, y3, c41);
#if WUKONG_VLUT_AVX2
    if constexpr (B >= 16) {
        const __m256i zero = _mm256_setzero_si256();
        for (int c = 0; c < B; c += 16) {
            vlut_store_lut_chunk256(out[40].v + c, zero);
            for (int i = 1; i <= 40; ++i) {
                const __m256i vi = vlut_load_lut_chunk256(c41[i].v + c);
                vlut_store_lut_chunk256(out[40 + i].v + c, vi);
                vlut_store_lut_chunk256(out[40 - i].v + c, _mm256_sub_epi16(zero, vi));
            }
        }
        return;
    }
#endif
#if WUKONG_VLUT_SIMD
    const __m128i zero = _mm_setzero_si128();
    constexpr int STEP = (B == 4) ? 4 : 8;
    for (int c = 0; c < B; c += STEP) {
        vlut_store_lut_chunk<B>(out[40].v + c, zero);
        for (int i = 1; i <= 40; ++i) {
            const __m128i vi = vlut_load_lut_chunk<B>(c41[i].v + c);
            vlut_store_lut_chunk<B>(out[40 + i].v + c, vi);
            vlut_store_lut_chunk<B>(out[40 - i].v + c, _mm_sub_epi16(zero, vi));
        }
    }
#else
    for (int m = 0; m < B; ++m) {
        out[40].v[m] = 0;
        for (int i = 1; i <= 40; ++i) {
            out[40 + i].v[m] = c41[i].v[m];
            out[40 - i].v[m] = (int16_t) (-c41[i].v[m]);
        }
    }
#endif
}

template <int B>
static inline void vlut_build_c16_pair(
    const int8_t * y0, const int8_t * y1, vlut_vec<B> out[16]) {
#if WUKONG_VLUT_AVX2
    if constexpr (B >= 16) {
        const __m256i zero = _mm256_setzero_si256();
        for (int c = 0; c < B; c += 16) {
            const __m256i a0  = vlut_load_act_chunk256(y0 + c);
            const __m256i a1  = vlut_load_act_chunk256(y1 + c);
            const __m256i na0 = _mm256_sub_epi16(zero, a0);
            const __m256i da0 = _mm256_add_epi16(a0, a0);
            const __m256i da1 = _mm256_add_epi16(a1, a1);
            const __m256i v0[4] = { na0, zero, a0, da0 };
            for (int q0 = 0; q0 < 4; ++q0) {
                vlut_store_lut_chunk256(out[ 0 + q0].v + c, _mm256_sub_epi16(v0[q0], a1));
                vlut_store_lut_chunk256(out[ 4 + q0].v + c, v0[q0]);
                vlut_store_lut_chunk256(out[ 8 + q0].v + c, _mm256_add_epi16(v0[q0], a1));
                vlut_store_lut_chunk256(out[12 + q0].v + c, _mm256_add_epi16(v0[q0], da1));
            }
        }
        return;
    }
#endif
#if WUKONG_VLUT_SIMD
    const __m128i zero = _mm_setzero_si128();
    constexpr int STEP = (B == 4) ? 4 : 8;
    for (int c = 0; c < B; c += STEP) {
        const __m128i a0  = vlut_load_act_chunk<B>(y0 + c);
        const __m128i a1  = vlut_load_act_chunk<B>(y1 + c);
        const __m128i na0 = _mm_sub_epi16(zero, a0);
        const __m128i da0 = _mm_add_epi16(a0, a0);
        const __m128i da1 = _mm_add_epi16(a1, a1);
        const __m128i v0[4] = { na0, zero, a0, da0 };
        for (int q0 = 0; q0 < 4; ++q0) {
            vlut_store_lut_chunk<B>(out[ 0 + q0].v + c, _mm_sub_epi16(v0[q0], a1));
            vlut_store_lut_chunk<B>(out[ 4 + q0].v + c, v0[q0]);
            vlut_store_lut_chunk<B>(out[ 8 + q0].v + c, _mm_add_epi16(v0[q0], a1));
            vlut_store_lut_chunk<B>(out[12 + q0].v + c, _mm_add_epi16(v0[q0], da1));
        }
    }
#else
    for (int m = 0; m < B; ++m) {
        const int16_t a0 = y0[m];
        const int16_t a1 = y1[m];
        for (int q1 = 0; q1 < 4; ++q1) {
            for (int q0 = 0; q0 < 4; ++q0) {
                out[q0 + (q1 << 2)].v[m] = (int16_t) ((q0 - 1) * a0 + (q1 - 1) * a1);
            }
        }
    }
#endif
}

// ============================================================================
// Inner Accumulation & FP32 Flush Helpers
// ============================================================================

template <int B>
struct vlut_vec_traits {
    static constexpr int regs = (B < 8) ? 1 : (B / 8);
};

#if WUKONG_VLUT_AVX2
template <int B>
struct vlut_vec256_traits {
    static constexpr int regs = (B >= 16) ? (B / 16) : 1;
};

template <int B, enum wukong_vlut_sign_mode SignMode>
static inline void vlut_acc_signed_vec256(
    const vlut_vec<B> * entry, uint8_t sgn,
    __m256i acc[vlut_vec256_traits<B>::regs]) {
    constexpr int R = vlut_vec256_traits<B>::regs;
    if constexpr (SignMode == WUKONG_VLUT_SIGN_XOR) {
        alignas(32) static const int16_t xor_tbl[2][16] = {
            { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
            { -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 },
        };
        const __m256i xm = _mm256_load_si256((const __m256i *) xor_tbl[sgn & 1u]);
        for (int k = 0; k < R; ++k) {
            const __m256i v = vlut_load_lut_chunk256(entry->v + k * 16);
            acc[k] = _mm256_add_epi16(acc[k], _mm256_xor_si256(v, xm));
        }
    } else if constexpr (SignMode == WUKONG_VLUT_SIGN_VPSIGNW) {
        alignas(32) static const int16_t pm1_tbl[2][16] = {
            { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 },
            { -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 },
        };
        const __m256i sv = _mm256_load_si256((const __m256i *) pm1_tbl[sgn & 1u]);
        for (int k = 0; k < R; ++k) {
            const __m256i v = vlut_load_lut_chunk256(entry->v + k * 16);
            acc[k] = _mm256_add_epi16(acc[k], _mm256_sign_epi16(v, sv));
        }
    } else { // WUKONG_VLUT_SIGN_VPCMOV
        alignas(32) static const int16_t mask_tbl[2][16] = {
            { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
            { -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 },
        };
        const __m256i m = _mm256_load_si256((const __m256i *) mask_tbl[sgn & 1u]);
        for (int k = 0; k < R; ++k) {
            const __m256i v   = vlut_load_lut_chunk256(entry->v + k * 16);
            const __m256i pos = _mm256_add_epi16(acc[k], v);
            const __m256i neg = _mm256_sub_epi16(acc[k], v);
            acc[k] = _mm256_blendv_epi8(pos, neg, m);
        }
    }
}

template <int B>
static inline void vlut_acc_unsigned_vec256(const vlut_vec<B> * entry, __m256i acc[vlut_vec256_traits<B>::regs]) {
    constexpr int R = vlut_vec256_traits<B>::regs;
    for (int k = 0; k < R; ++k) {
        const __m256i v = vlut_load_lut_chunk256(entry->v + k * 16);
        acc[k] = _mm256_add_epi16(acc[k], v);
    }
}

template <int B>
static inline void vlut_flush_i16_col_to_f32_256(
    const __m256i acc[vlut_vec256_traits<B>::regs], float d0, const float d1[B], float * dst_f32_col) {
    const __m256 vd0 = _mm256_set1_ps(d0);
    constexpr int R = vlut_vec256_traits<B>::regs;
    for (int k = 0; k < R; ++k) {
        const __m256i lo32 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc[k]));
        const __m256i hi32 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc[k], 1));
        const __m256 s0 = _mm256_mul_ps(vd0, _mm256_loadu_ps(d1 + k * 16 + 0));
        const __m256 s1 = _mm256_mul_ps(vd0, _mm256_loadu_ps(d1 + k * 16 + 8));
        const __m256 f0 = _mm256_load_ps(dst_f32_col + k * 16 + 0);
        const __m256 f1 = _mm256_load_ps(dst_f32_col + k * 16 + 8);
        _mm256_store_ps(dst_f32_col + k * 16 + 0, vlut_fmadd256_ps(s0, _mm256_cvtepi32_ps(lo32), f0));
        _mm256_store_ps(dst_f32_col + k * 16 + 8, vlut_fmadd256_ps(s1, _mm256_cvtepi32_ps(hi32), f1));
    }
}

template <int B>
static inline void vlut_flush_4cols_i16_to_f32_256(
    const __m256i acc4[4][vlut_vec256_traits<B>::regs],
    const ggml_half * d0_ptr, const float d1[B], float sum_f32[][B]) {
    const __m128 vd0_vec = vlut_fp16x4_to_fp32(d0_ptr);
    alignas(16) float d0[4];
    _mm_store_ps(d0, vd0_vec);
    for (int c = 0; c < 4; ++c) {
        vlut_flush_i16_col_to_f32_256<B>(acc4[c], d0[c], d1, sum_f32[c]);
    }
}

template <int B>
static inline void vlut_flush_8cols_i16_to_f32_256(
    const __m256i acc8[8][vlut_vec256_traits<B>::regs],
    const ggml_half * d0_ptr, const float d1[B], float sum_f32[][B]) {
    const __m256 vd0_vec = vlut_fp16x8_to_fp32(d0_ptr);
    alignas(32) float d0[8];
    _mm256_store_ps(d0, vd0_vec);
    for (int c = 0; c < 8; ++c) {
        vlut_flush_i16_col_to_f32_256<B>(acc8[c], d0[c], d1, sum_f32[c]);
    }
}
#endif // WUKONG_VLUT_AVX2

template <int B, enum wukong_vlut_sign_mode SignMode>
static inline void vlut_acc_signed_vec(
    const vlut_vec<B> * entry, uint8_t sgn,
    __m128i acc[vlut_vec_traits<B>::regs]) {
#if WUKONG_VLUT_SIMD
    constexpr int R = vlut_vec_traits<B>::regs;
    if constexpr (SignMode == WUKONG_VLUT_SIGN_XOR) {
        alignas(16) static const int16_t xor_tbl[2][8] = {
            { 0, 0, 0, 0, 0, 0, 0, 0 },
            { -1, -1, -1, -1, -1, -1, -1, -1 },
        };
        const __m128i xm = _mm_load_si128((const __m128i *) xor_tbl[sgn & 1u]);
        for (int k = 0; k < R; ++k) {
            const __m128i v = vlut_load_lut_chunk<B>(entry->v + k * 8);
            acc[k] = _mm_add_epi16(acc[k], _mm_xor_si128(v, xm));
        }
    } else if constexpr (SignMode == WUKONG_VLUT_SIGN_VPSIGNW) {
        alignas(16) static const int16_t pm1_tbl[2][8] = {
            { 1, 1, 1, 1, 1, 1, 1, 1 },
            { -1, -1, -1, -1, -1, -1, -1, -1 },
        };
        const __m128i sv = _mm_load_si128((const __m128i *) pm1_tbl[sgn & 1u]);
        for (int k = 0; k < R; ++k) {
            const __m128i v = vlut_load_lut_chunk<B>(entry->v + k * 8);
            acc[k] = _mm_add_epi16(acc[k], vlut_sign_epi16(v, sv));
        }
    } else { // WUKONG_VLUT_SIGN_VPCMOV
        alignas(16) static const int16_t mask_tbl[2][8] = {
            { 0, 0, 0, 0, 0, 0, 0, 0 },
            { -1, -1, -1, -1, -1, -1, -1, -1 },
        };
        const __m128i m = _mm_load_si128((const __m128i *) mask_tbl[sgn & 1u]);
        for (int k = 0; k < R; ++k) {
            const __m128i v   = vlut_load_lut_chunk<B>(entry->v + k * 8);
            const __m128i pos = _mm_add_epi16(acc[k], v);
            const __m128i neg = _mm_sub_epi16(acc[k], v);
            acc[k] = vlut_cmov_si128(neg, pos, m);
        }
    }
#else
    (void) entry; (void) sgn; (void) acc;
#endif
}

template <int B>
static inline void vlut_acc_unsigned_vec(const vlut_vec<B> * entry, __m128i acc[vlut_vec_traits<B>::regs]) {
#if WUKONG_VLUT_SIMD
    constexpr int R = vlut_vec_traits<B>::regs;
    for (int k = 0; k < R; ++k) {
        const __m128i v = vlut_load_lut_chunk<B>(entry->v + k * 8);
        acc[k] = _mm_add_epi16(acc[k], v);
    }
#else
    (void) entry; (void) acc;
#endif
}

#if WUKONG_VLUT_SIMD
template <int B>
static inline void vlut_flush_i16_col_to_f32(
    const __m128i acc[vlut_vec_traits<B>::regs], float d0, const float d1[B], float * dst_f32_col) {
    const __m128 vd0 = _mm_set1_ps(d0);
    if constexpr (B == 4) {
        __m128i lo32, hi32;
        vlut_cvtepi16_epi32_pair(acc[0], &lo32, &hi32);
        const __m128 s0 = _mm_mul_ps(vd0, _mm_loadu_ps(d1));
        const __m128 f0 = _mm_load_ps(dst_f32_col);
        _mm_store_ps(dst_f32_col, vlut_fmadd_ps(s0, _mm_cvtepi32_ps(lo32), f0));
        return;
    }
    constexpr int R = vlut_vec_traits<B>::regs;
    for (int k = 0; k < R; ++k) {
        __m128i lo32, hi32;
        vlut_cvtepi16_epi32_pair(acc[k], &lo32, &hi32);
        const __m128 s0 = _mm_mul_ps(vd0, _mm_loadu_ps(d1 + k * 8 + 0));
        const __m128 s1 = _mm_mul_ps(vd0, _mm_loadu_ps(d1 + k * 8 + 4));
        const __m128 f0 = _mm_load_ps(dst_f32_col + k * 8 + 0);
        const __m128 f1 = _mm_load_ps(dst_f32_col + k * 8 + 4);
        _mm_store_ps(dst_f32_col + k * 8 + 0, vlut_fmadd_ps(s0, _mm_cvtepi32_ps(lo32), f0));
        _mm_store_ps(dst_f32_col + k * 8 + 4, vlut_fmadd_ps(s1, _mm_cvtepi32_ps(hi32), f1));
    }
}

template <int B>
static inline void vlut_flush_4cols_i16_to_f32(
    const __m128i acc4[4][vlut_vec_traits<B>::regs],
    const ggml_half * d0_ptr, const float d1[B], float sum_f32[][B]) {
    const __m128 vd0_vec = vlut_fp16x4_to_fp32(d0_ptr);
    alignas(16) float d0[4];
    _mm_store_ps(d0, vd0_vec);
    for (int c = 0; c < 4; ++c) {
        vlut_flush_i16_col_to_f32<B>(acc4[c], d0[c], d1, sum_f32[c]);
    }
}
#endif

// Transpose col-major sum_f32[col_count][B] -> row-major dst[m * bs + col_start + col]
template <int B>
static inline void vlut_store_tile_dst(
    const float * sum_f32, int col_count, int m_eff,
    float * dst, size_t dst_stride, int64_t m_base, int64_t col_base) {
#if WUKONG_VLUT_SIMD
    if (m_eff == B) {
        int col = 0;
#if WUKONG_VLUT_AVX2
        if constexpr (B >= 8) {
            for (; col + 8 <= col_count; col += 8) {
                const float * c0 = sum_f32 + (size_t) (col + 0) * B;
                const float * c1 = sum_f32 + (size_t) (col + 1) * B;
                const float * c2 = sum_f32 + (size_t) (col + 2) * B;
                const float * c3 = sum_f32 + (size_t) (col + 3) * B;
                const float * c4 = sum_f32 + (size_t) (col + 4) * B;
                const float * c5 = sum_f32 + (size_t) (col + 5) * B;
                const float * c6 = sum_f32 + (size_t) (col + 6) * B;
                const float * c7 = sum_f32 + (size_t) (col + 7) * B;
                for (int m = 0; m < B; m += 8) {
                    const __m256 r0 = _mm256_load_ps(c0 + m);
                    const __m256 r1 = _mm256_load_ps(c1 + m);
                    const __m256 r2 = _mm256_load_ps(c2 + m);
                    const __m256 r3 = _mm256_load_ps(c3 + m);
                    const __m256 r4 = _mm256_load_ps(c4 + m);
                    const __m256 r5 = _mm256_load_ps(c5 + m);
                    const __m256 r6 = _mm256_load_ps(c6 + m);
                    const __m256 r7 = _mm256_load_ps(c7 + m);

                    const __m256 t0 = _mm256_unpacklo_ps(r0, r1);
                    const __m256 t1 = _mm256_unpackhi_ps(r0, r1);
                    const __m256 t2 = _mm256_unpacklo_ps(r2, r3);
                    const __m256 t3 = _mm256_unpackhi_ps(r2, r3);
                    const __m256 t4 = _mm256_unpacklo_ps(r4, r5);
                    const __m256 t5 = _mm256_unpackhi_ps(r4, r5);
                    const __m256 t6 = _mm256_unpacklo_ps(r6, r7);
                    const __m256 t7 = _mm256_unpackhi_ps(r6, r7);

                    const __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
                    const __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
                    const __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
                    const __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
                    const __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
                    const __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
                    const __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
                    const __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

                    _mm256_storeu_ps(dst + (size_t) (m_base + m + 0) * dst_stride + col_base + col, _mm256_permute2f128_ps(s0, s4, 0x20));
                    _mm256_storeu_ps(dst + (size_t) (m_base + m + 1) * dst_stride + col_base + col, _mm256_permute2f128_ps(s1, s5, 0x20));
                    _mm256_storeu_ps(dst + (size_t) (m_base + m + 2) * dst_stride + col_base + col, _mm256_permute2f128_ps(s2, s6, 0x20));
                    _mm256_storeu_ps(dst + (size_t) (m_base + m + 3) * dst_stride + col_base + col, _mm256_permute2f128_ps(s3, s7, 0x20));
                    _mm256_storeu_ps(dst + (size_t) (m_base + m + 4) * dst_stride + col_base + col, _mm256_permute2f128_ps(s0, s4, 0x31));
                    _mm256_storeu_ps(dst + (size_t) (m_base + m + 5) * dst_stride + col_base + col, _mm256_permute2f128_ps(s1, s5, 0x31));
                    _mm256_storeu_ps(dst + (size_t) (m_base + m + 6) * dst_stride + col_base + col, _mm256_permute2f128_ps(s2, s6, 0x31));
                    _mm256_storeu_ps(dst + (size_t) (m_base + m + 7) * dst_stride + col_base + col, _mm256_permute2f128_ps(s3, s7, 0x31));
                }
            }
        }
#endif
        for (; col + 4 <= col_count; col += 4) {
            const float * c0 = sum_f32 + (size_t) (col + 0) * B;
            const float * c1 = sum_f32 + (size_t) (col + 1) * B;
            const float * c2 = sum_f32 + (size_t) (col + 2) * B;
            const float * c3 = sum_f32 + (size_t) (col + 3) * B;
            for (int m = 0; m < B; m += 4) {
                __m128 r0 = _mm_load_ps(c0 + m);
                __m128 r1 = _mm_load_ps(c1 + m);
                __m128 r2 = _mm_load_ps(c2 + m);
                __m128 r3 = _mm_load_ps(c3 + m);
                _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
                _mm_storeu_ps(dst + (size_t) (m_base + m + 0) * dst_stride + col_base + col, r0);
                _mm_storeu_ps(dst + (size_t) (m_base + m + 1) * dst_stride + col_base + col, r1);
                _mm_storeu_ps(dst + (size_t) (m_base + m + 2) * dst_stride + col_base + col, r2);
                _mm_storeu_ps(dst + (size_t) (m_base + m + 3) * dst_stride + col_base + col, r3);
            }
        }
        for (; col < col_count; ++col) {
            const float * c = sum_f32 + (size_t) col * B;
            for (int m = 0; m < m_eff; ++m) {
                dst[(size_t) (m_base + m) * dst_stride + col_base + col] = c[m];
            }
        }
        return;
    }
#endif
    for (int m = 0; m < m_eff; ++m) {
        float * out_row = dst + (size_t) (m_base + m) * dst_stride + col_base;
        for (int col = 0; col < col_count; ++col) {
            out_row[col] = sum_f32[(size_t) col * B + m];
        }
    }
}

// ============================================================================
// Tiled Kernels (ENC_C14_TILED, C27_TILED, C41_TILED, I4_TILED, C16_TILED)
// ============================================================================

template <int B, enum wukong_vlut_encoding Enc, enum wukong_vlut_sign_mode SignMode>
static void vlut_gemm_tiled_sb(
    int64_t k_cols, int qk, int n_sb_per_blk,
    enum wukong_vlut_act_type act_type,
    float * dst, size_t dst_stride,
    const void * vx, const void * vy_act,
    int64_t m_rows, int64_t n_rows, int64_t col_start, int64_t col_end) {
    const int64_t nb_w      = k_cols / qk;
    const int     qk_act    = (act_type == WUKONG_VLUT_ACT_Q8_K) ? QK_K : QK8_0;
    const int64_t n_act_blk = k_cols / qk_act;
    const size_t  act_blk_bytes = vlut_act_block_bytes(act_type, B);
    const int64_t n_m_tiles = (m_rows + B - 1) / B;
    const int64_t full_st_rows = (n_rows / VLUT_NC_ST) * VLUT_NC_ST;

    // L2-resident output tile size <= 32 KiB
    constexpr int NC_TILE_MAX = (B <= 16) ? 512 : ((B == 32) ? 256 : 128);
    alignas(64) float sum_f32[NC_TILE_MAX][B];

    // Helper to get base pointer of super-tile containing col
    auto get_tile_info = [&](int64_t col, const char ** out_st_base, int * out_st_cols, int * out_r0) {
        if (col < full_st_rows) {
            const int64_t st_idx = col / VLUT_NC_ST;
            *out_st_base = (const char *) vx + (size_t) st_idx * (size_t) nb_w * vlut_tiled_blk_bytes(n_sb_per_blk, VLUT_NC_ST);
            *out_st_cols = VLUT_NC_ST;
            *out_r0      = (int) (col % VLUT_NC_ST);
        } else {
            const size_t full_bytes = (size_t) (full_st_rows / VLUT_NC_ST) * (size_t) nb_w * vlut_tiled_blk_bytes(n_sb_per_blk, VLUT_NC_ST);
            const int64_t tail_idx = (col - full_st_rows) / 4;
            *out_st_base = (const char *) vx + full_bytes + (size_t) tail_idx * (size_t) nb_w * vlut_tiled_blk_bytes(n_sb_per_blk, 4);
            *out_st_cols = 4;
            *out_r0      = (int) ((col - full_st_rows) % 4);
        }
    };

    for (int64_t t = 0; t < n_m_tiles; ++t) {
        const int64_t m_base = t * B;
        const int m_eff = (int) std::min<int64_t>(B, m_rows - m_base);
        const char * act_tile = vlut_act_tile_ptr(vy_act, t, n_act_blk, act_blk_bytes);

        for (int64_t col_base = col_start; col_base < col_end; col_base += NC_TILE_MAX) {
            const int col_cnt = (int) std::min<int64_t>(NC_TILE_MAX, col_end - col_base);
            std::memset(sum_f32, 0, (size_t) col_cnt * B * sizeof(float));

            for (int64_t b = 0; b < nb_w; ++b) {
                for (int sb = 0; sb < n_sb_per_blk; ++sb) {
                    const int64_t k_abs = b * qk + sb * 32;
                    const int64_t act_bk = k_abs / qk_act;
                    const int     act_off = (int) (k_abs % qk_act);
                    const char *  ab_ptr = act_tile + (size_t) act_bk * act_blk_bytes;
                    const float * d1 = (const float *) ab_ptr;
                    const int8_t * qs = (const int8_t *) (ab_ptr + sizeof(float) * B) + (size_t) act_off * B;

                    // Precompute L1D-resident LUTs for this 32-weight sub-block
                    if constexpr (Enc == WUKONG_VLUT_ENC_C14_TILED) {
                        alignas(64) vlut_vec<B> lut11[11][14];
                        for (int k = 0; k < 10; ++k) {
                            vlut_build_c14_triplet<B>(qs + (k * 3 + 0) * B, qs + (k * 3 + 1) * B, qs + (k * 3 + 2) * B, lut11[k]);
                        }
                        vlut_build_c14_triplet<B>(qs + 30 * B, qs + 31 * B, nullptr, lut11[10]);

                        int col_off = 0;
                        while (col_off < col_cnt) {
                            const char * st_base = nullptr;
                            int st_cols = 0, r0 = 0;
                            get_tile_info(col_base + col_off, &st_base, &st_cols, &r0);
                            const int span = std::min(col_cnt - col_off, st_cols - r0);
                            const size_t blk_bytes = vlut_tiled_blk_bytes(n_sb_per_blk, st_cols);
                            const char * blk_ptr = st_base + (size_t) b * blk_bytes;
                            const ggml_half * d0_ptr = (const ggml_half *) blk_ptr + r0;
                            const uint64_t *  w_ptr  = (const uint64_t *) (blk_ptr + (size_t) st_cols * sizeof(ggml_half)) + (size_t) sb * st_cols + r0;

                            int r = 0;
#if WUKONG_VLUT_AVX2
                            if constexpr (B >= 16) {
                                constexpr int R256 = vlut_vec256_traits<B>::regs;
                                if constexpr (B == 16) {
                                    for (; r + 8 <= span; r += 8) {
                                        const uint64_t w0 = w_ptr[r + 0], w1 = w_ptr[r + 1], w2 = w_ptr[r + 2], w3 = w_ptr[r + 3];
                                        const uint64_t w4 = w_ptr[r + 4], w5 = w_ptr[r + 5], w6 = w_ptr[r + 6], w7 = w_ptr[r + 7];
                                        const uint32_t s0 = (uint32_t) (w0 >> 48), s1 = (uint32_t) (w1 >> 48);
                                        const uint32_t s2 = (uint32_t) (w2 >> 48), s3 = (uint32_t) (w3 >> 48);
                                        const uint32_t s4 = (uint32_t) (w4 >> 48), s5 = (uint32_t) (w5 >> 48);
                                        const uint32_t s6 = (uint32_t) (w6 >> 48), s7 = (uint32_t) (w7 >> 48);
                                        __m256i acc8[8][R256];
                                        for (int c = 0; c < 8; ++c) for (int m = 0; m < R256; ++m) acc8[c][m] = _mm256_setzero_si256();
                                        for (int k = 0; k < 11; ++k) {
                                            const int sh = 4 * k;
                                            vlut_acc_signed_vec256<B, SignMode>(&lut11[k][(w0 >> sh) & 0x0Fu], (uint8_t) ((s0 >> k) & 1u), acc8[0]);
                                            vlut_acc_signed_vec256<B, SignMode>(&lut11[k][(w1 >> sh) & 0x0Fu], (uint8_t) ((s1 >> k) & 1u), acc8[1]);
                                            vlut_acc_signed_vec256<B, SignMode>(&lut11[k][(w2 >> sh) & 0x0Fu], (uint8_t) ((s2 >> k) & 1u), acc8[2]);
                                            vlut_acc_signed_vec256<B, SignMode>(&lut11[k][(w3 >> sh) & 0x0Fu], (uint8_t) ((s3 >> k) & 1u), acc8[3]);
                                            vlut_acc_signed_vec256<B, SignMode>(&lut11[k][(w4 >> sh) & 0x0Fu], (uint8_t) ((s4 >> k) & 1u), acc8[4]);
                                            vlut_acc_signed_vec256<B, SignMode>(&lut11[k][(w5 >> sh) & 0x0Fu], (uint8_t) ((s5 >> k) & 1u), acc8[5]);
                                            vlut_acc_signed_vec256<B, SignMode>(&lut11[k][(w6 >> sh) & 0x0Fu], (uint8_t) ((s6 >> k) & 1u), acc8[6]);
                                            vlut_acc_signed_vec256<B, SignMode>(&lut11[k][(w7 >> sh) & 0x0Fu], (uint8_t) ((s7 >> k) & 1u), acc8[7]);
                                        }
                                        if constexpr (SignMode == WUKONG_VLUT_SIGN_XOR) {
                                            const uint32_t sg[8] = { s0, s1, s2, s3, s4, s5, s6, s7 };
                                            for (int c = 0; c < 8; ++c) {
                                                const __m256i pc = _mm256_set1_epi16((int16_t) vlut_popcnt32(sg[c] & 0x7FFu));
                                                for (int m = 0; m < R256; ++m) acc8[c][m] = _mm256_add_epi16(acc8[c][m], pc);
                                            }
                                        }
                                        vlut_flush_8cols_i16_to_f32_256<B>(acc8, &d0_ptr[r], d1, &sum_f32[col_off + r]);
                                    }
                                }
                                for (; r + 4 <= span; r += 4) {
                                    const uint64_t w0 = w_ptr[r + 0], w1 = w_ptr[r + 1], w2 = w_ptr[r + 2], w3 = w_ptr[r + 3];
                                    const uint32_t s0 = (uint32_t) (w0 >> 48), s1 = (uint32_t) (w1 >> 48);
                                    const uint32_t s2 = (uint32_t) (w2 >> 48), s3 = (uint32_t) (w3 >> 48);
                                    __m256i acc4[4][R256];
                                    for (int c = 0; c < 4; ++c) for (int m = 0; m < R256; ++m) acc4[c][m] = _mm256_setzero_si256();
                                    for (int k = 0; k < 11; ++k) {
                                        const int sh = 4 * k;
                                        vlut_acc_signed_vec256<B, SignMode>(&lut11[k][(w0 >> sh) & 0x0Fu], (uint8_t) ((s0 >> k) & 1u), acc4[0]);
                                        vlut_acc_signed_vec256<B, SignMode>(&lut11[k][(w1 >> sh) & 0x0Fu], (uint8_t) ((s1 >> k) & 1u), acc4[1]);
                                        vlut_acc_signed_vec256<B, SignMode>(&lut11[k][(w2 >> sh) & 0x0Fu], (uint8_t) ((s2 >> k) & 1u), acc4[2]);
                                        vlut_acc_signed_vec256<B, SignMode>(&lut11[k][(w3 >> sh) & 0x0Fu], (uint8_t) ((s3 >> k) & 1u), acc4[3]);
                                    }
                                    if constexpr (SignMode == WUKONG_VLUT_SIGN_XOR) {
                                        const __m256i p0 = _mm256_set1_epi16((int16_t) vlut_popcnt32(s0 & 0x7FFu));
                                        const __m256i p1 = _mm256_set1_epi16((int16_t) vlut_popcnt32(s1 & 0x7FFu));
                                        const __m256i p2 = _mm256_set1_epi16((int16_t) vlut_popcnt32(s2 & 0x7FFu));
                                        const __m256i p3 = _mm256_set1_epi16((int16_t) vlut_popcnt32(s3 & 0x7FFu));
                                        for (int m = 0; m < R256; ++m) {
                                            acc4[0][m] = _mm256_add_epi16(acc4[0][m], p0);
                                            acc4[1][m] = _mm256_add_epi16(acc4[1][m], p1);
                                            acc4[2][m] = _mm256_add_epi16(acc4[2][m], p2);
                                            acc4[3][m] = _mm256_add_epi16(acc4[3][m], p3);
                                        }
                                    }
                                    vlut_flush_4cols_i16_to_f32_256<B>(acc4, &d0_ptr[r], d1, &sum_f32[col_off + r]);
                                }
                                for (; r < span; ++r) {
                                    const uint64_t w = w_ptr[r];
                                    const float d0 = vlut_fp16_to_fp32(d0_ptr[r]);
                                    __m256i acc[R256];
                                    for (int m = 0; m < R256; ++m) acc[m] = _mm256_setzero_si256();
                                    const uint32_t sgn_bits = (uint32_t) (w >> 48);
                                    for (int k = 0; k < 11; ++k) {
                                        const uint8_t c = (uint8_t) ((w >> (4 * k)) & 0x0Fu);
                                        const uint8_t s = (uint8_t) ((sgn_bits >> k) & 1u);
                                        vlut_acc_signed_vec256<B, SignMode>(&lut11[k][c], s, acc);
                                    }
                                    if constexpr (SignMode == WUKONG_VLUT_SIGN_XOR) {
                                        const __m256i pop = _mm256_set1_epi16((int16_t) vlut_popcnt32(sgn_bits & 0x7FFu));
                                        for (int m = 0; m < R256; ++m) acc[m] = _mm256_add_epi16(acc[m], pop);
                                    }
                                    vlut_flush_i16_col_to_f32_256<B>(acc, d0, d1, sum_f32[col_off + r]);
                                }
                                col_off += span;
                                continue;
                            }
#endif
#if WUKONG_VLUT_SIMD
                            for (; r + 4 <= span; r += 4) {
                                constexpr int R = vlut_vec_traits<B>::regs;
                                const uint64_t w0 = w_ptr[r + 0], w1 = w_ptr[r + 1], w2 = w_ptr[r + 2], w3 = w_ptr[r + 3];
                                const uint32_t s0 = (uint32_t) (w0 >> 48), s1 = (uint32_t) (w1 >> 48);
                                const uint32_t s2 = (uint32_t) (w2 >> 48), s3 = (uint32_t) (w3 >> 48);
                                __m128i acc4[4][R];
                                for (int c = 0; c < 4; ++c) for (int m = 0; m < R; ++m) acc4[c][m] = _mm_setzero_si128();
                                for (int k = 0; k < 11; ++k) {
                                    const int sh = 4 * k;
                                    vlut_acc_signed_vec<B, SignMode>(&lut11[k][(w0 >> sh) & 0x0Fu], (uint8_t) ((s0 >> k) & 1u), acc4[0]);
                                    vlut_acc_signed_vec<B, SignMode>(&lut11[k][(w1 >> sh) & 0x0Fu], (uint8_t) ((s1 >> k) & 1u), acc4[1]);
                                    vlut_acc_signed_vec<B, SignMode>(&lut11[k][(w2 >> sh) & 0x0Fu], (uint8_t) ((s2 >> k) & 1u), acc4[2]);
                                    vlut_acc_signed_vec<B, SignMode>(&lut11[k][(w3 >> sh) & 0x0Fu], (uint8_t) ((s3 >> k) & 1u), acc4[3]);
                                }
                                if constexpr (SignMode == WUKONG_VLUT_SIGN_XOR) {
                                    const __m128i p0 = _mm_set1_epi16((int16_t) vlut_popcnt32(s0 & 0x7FFu));
                                    const __m128i p1 = _mm_set1_epi16((int16_t) vlut_popcnt32(s1 & 0x7FFu));
                                    const __m128i p2 = _mm_set1_epi16((int16_t) vlut_popcnt32(s2 & 0x7FFu));
                                    const __m128i p3 = _mm_set1_epi16((int16_t) vlut_popcnt32(s3 & 0x7FFu));
                                    for (int m = 0; m < R; ++m) {
                                        acc4[0][m] = _mm_add_epi16(acc4[0][m], p0);
                                        acc4[1][m] = _mm_add_epi16(acc4[1][m], p1);
                                        acc4[2][m] = _mm_add_epi16(acc4[2][m], p2);
                                        acc4[3][m] = _mm_add_epi16(acc4[3][m], p3);
                                    }
                                }
                                vlut_flush_4cols_i16_to_f32<B>(acc4, &d0_ptr[r], d1, &sum_f32[col_off + r]);
                            }
#endif
                            for (; r < span; ++r) {
                                const uint64_t w = w_ptr[r];
                                const float d0 = vlut_fp16_to_fp32(d0_ptr[r]);
#if WUKONG_VLUT_SIMD
                                constexpr int R = vlut_vec_traits<B>::regs;
                                __m128i acc[R];
                                for (int m = 0; m < R; ++m) acc[m] = _mm_setzero_si128();
                                const uint32_t sgn_bits = (uint32_t) (w >> 48);
                                for (int k = 0; k < 11; ++k) {
                                    const uint8_t c = (uint8_t) ((w >> (4 * k)) & 0x0Fu);
                                    const uint8_t s = (uint8_t) ((sgn_bits >> k) & 1u);
                                    vlut_acc_signed_vec<B, SignMode>(&lut11[k][c], s, acc);
                                }
                                if constexpr (SignMode == WUKONG_VLUT_SIGN_XOR) {
                                    const __m128i pop = _mm_set1_epi16((int16_t) vlut_popcnt32(sgn_bits & 0x7FFu));
                                    for (int m = 0; m < R; ++m) acc[m] = _mm_add_epi16(acc[m], pop);
                                }
                                vlut_flush_i16_col_to_f32<B>(acc, d0, d1, sum_f32[col_off + r]);
#else
                                const uint32_t sgn_bits = (uint32_t) (w >> 48);
                                int16_t acc[B] = {};
                                for (int k = 0; k < 11; ++k) {
                                    const uint8_t c = (uint8_t) ((w >> (4 * k)) & 0x0Fu);
                                    const bool neg  = ((sgn_bits >> k) & 1u) != 0;
                                    for (int m = 0; m < m_eff; ++m) {
                                        const int16_t v = lut11[k][c].v[m];
                                        acc[m] = (int16_t) (acc[m] + (neg ? -v : v));
                                    }
                                }
                                for (int m = 0; m < m_eff; ++m) sum_f32[col_off + r][m] += d0 * d1[m] * (float) acc[m];
#endif
                            }
                            col_off += span;
                        }
                    } else if constexpr (Enc == WUKONG_VLUT_ENC_C27_TILED) {
                        // For B<=16, all 11*27 fit in L1D (<=9.5 KiB). For B>=32, split 6+5 triplets (<10.4 KiB)
                        constexpr int HALF_SPLIT = (B >= 32) ? 1 : 0;
                        if constexpr (!HALF_SPLIT) {
                            alignas(64) vlut_vec<B> lut11[11][27];
                            for (int k = 0; k < 10; ++k) {
                                vlut_build_c27_triplet<B>(qs + (k * 3 + 0) * B, qs + (k * 3 + 1) * B, qs + (k * 3 + 2) * B, lut11[k]);
                            }
                            vlut_build_c27_triplet<B>(qs + 30 * B, qs + 31 * B, nullptr, lut11[10]);

                            int col_off = 0;
                            while (col_off < col_cnt) {
                                const char * st_base = nullptr;
                                int st_cols = 0, r0 = 0;
                                get_tile_info(col_base + col_off, &st_base, &st_cols, &r0);
                                const int span = std::min(col_cnt - col_off, st_cols - r0);
                                const size_t blk_bytes = vlut_tiled_blk_bytes(n_sb_per_blk, st_cols);
                                const char * blk_ptr = st_base + (size_t) b * blk_bytes;
                                const ggml_half * d0_ptr = (const ggml_half *) blk_ptr + r0;
                                const uint64_t *  w_ptr  = (const uint64_t *) (blk_ptr + (size_t) st_cols * sizeof(ggml_half)) + (size_t) sb * st_cols + r0;

                                int r = 0;
#if WUKONG_VLUT_AVX2
                                if constexpr (B >= 16) {
                                    constexpr int R256 = vlut_vec256_traits<B>::regs;
                                    if constexpr (B == 16) {
                                        for (; r + 8 <= span; r += 8) {
                                            const uint64_t w0 = w_ptr[r + 0], w1 = w_ptr[r + 1], w2 = w_ptr[r + 2], w3 = w_ptr[r + 3];
                                            const uint64_t w4 = w_ptr[r + 4], w5 = w_ptr[r + 5], w6 = w_ptr[r + 6], w7 = w_ptr[r + 7];
                                            __m256i acc8[8][R256];
                                            for (int c = 0; c < 8; ++c) for (int m = 0; m < R256; ++m) acc8[c][m] = _mm256_setzero_si256();
                                            for (int k = 0; k < 11; ++k) {
                                                const int sh = 5 * k;
                                                vlut_acc_unsigned_vec256<B>(&lut11[k][(w0 >> sh) & 0x1Fu], acc8[0]);
                                                vlut_acc_unsigned_vec256<B>(&lut11[k][(w1 >> sh) & 0x1Fu], acc8[1]);
                                                vlut_acc_unsigned_vec256<B>(&lut11[k][(w2 >> sh) & 0x1Fu], acc8[2]);
                                                vlut_acc_unsigned_vec256<B>(&lut11[k][(w3 >> sh) & 0x1Fu], acc8[3]);
                                                vlut_acc_unsigned_vec256<B>(&lut11[k][(w4 >> sh) & 0x1Fu], acc8[4]);
                                                vlut_acc_unsigned_vec256<B>(&lut11[k][(w5 >> sh) & 0x1Fu], acc8[5]);
                                                vlut_acc_unsigned_vec256<B>(&lut11[k][(w6 >> sh) & 0x1Fu], acc8[6]);
                                                vlut_acc_unsigned_vec256<B>(&lut11[k][(w7 >> sh) & 0x1Fu], acc8[7]);
                                            }
                                            vlut_flush_8cols_i16_to_f32_256<B>(acc8, &d0_ptr[r], d1, &sum_f32[col_off + r]);
                                        }
                                    }
                                    for (; r + 4 <= span; r += 4) {
                                        const uint64_t w0 = w_ptr[r + 0], w1 = w_ptr[r + 1], w2 = w_ptr[r + 2], w3 = w_ptr[r + 3];
                                        __m256i acc4[4][R256];
                                        for (int c = 0; c < 4; ++c) for (int m = 0; m < R256; ++m) acc4[c][m] = _mm256_setzero_si256();
                                        for (int k = 0; k < 11; ++k) {
                                            const int sh = 5 * k;
                                            vlut_acc_unsigned_vec256<B>(&lut11[k][(w0 >> sh) & 0x1Fu], acc4[0]);
                                            vlut_acc_unsigned_vec256<B>(&lut11[k][(w1 >> sh) & 0x1Fu], acc4[1]);
                                            vlut_acc_unsigned_vec256<B>(&lut11[k][(w2 >> sh) & 0x1Fu], acc4[2]);
                                            vlut_acc_unsigned_vec256<B>(&lut11[k][(w3 >> sh) & 0x1Fu], acc4[3]);
                                        }
                                        vlut_flush_4cols_i16_to_f32_256<B>(acc4, &d0_ptr[r], d1, &sum_f32[col_off + r]);
                                    }
                                    for (; r < span; ++r) {
                                        const uint64_t w = w_ptr[r];
                                        const float d0 = vlut_fp16_to_fp32(d0_ptr[r]);
                                        __m256i acc[R256];
                                        for (int m = 0; m < R256; ++m) acc[m] = _mm256_setzero_si256();
                                        for (int k = 0; k < 11; ++k) {
                                            const uint8_t idx = (uint8_t) ((w >> (5 * k)) & 0x1Fu);
                                            vlut_acc_unsigned_vec256<B>(&lut11[k][idx], acc);
                                        }
                                        vlut_flush_i16_col_to_f32_256<B>(acc, d0, d1, sum_f32[col_off + r]);
                                    }
                                    col_off += span;
                                    continue;
                                }
#endif
#if WUKONG_VLUT_SIMD
                                for (; r + 4 <= span; r += 4) {
                                    constexpr int R = vlut_vec_traits<B>::regs;
                                    const uint64_t w0 = w_ptr[r + 0], w1 = w_ptr[r + 1], w2 = w_ptr[r + 2], w3 = w_ptr[r + 3];
                                    __m128i acc4[4][R];
                                    for (int c = 0; c < 4; ++c) for (int m = 0; m < R; ++m) acc4[c][m] = _mm_setzero_si128();
                                    for (int k = 0; k < 11; ++k) {
                                        const int sh = 5 * k;
                                        vlut_acc_unsigned_vec<B>(&lut11[k][(w0 >> sh) & 0x1Fu], acc4[0]);
                                        vlut_acc_unsigned_vec<B>(&lut11[k][(w1 >> sh) & 0x1Fu], acc4[1]);
                                        vlut_acc_unsigned_vec<B>(&lut11[k][(w2 >> sh) & 0x1Fu], acc4[2]);
                                        vlut_acc_unsigned_vec<B>(&lut11[k][(w3 >> sh) & 0x1Fu], acc4[3]);
                                    }
                                    vlut_flush_4cols_i16_to_f32<B>(acc4, &d0_ptr[r], d1, &sum_f32[col_off + r]);
                                }
#endif
                                for (; r < span; ++r) {
                                    const uint64_t w = w_ptr[r];
                                    const float d0 = vlut_fp16_to_fp32(d0_ptr[r]);
#if WUKONG_VLUT_SIMD
                                    constexpr int R = vlut_vec_traits<B>::regs;
                                    __m128i acc[R];
                                    for (int m = 0; m < R; ++m) acc[m] = _mm_setzero_si128();
                                    for (int k = 0; k < 11; ++k) {
                                        const uint8_t idx = (uint8_t) ((w >> (5 * k)) & 0x1Fu);
                                        vlut_acc_unsigned_vec<B>(&lut11[k][idx], acc);
                                    }
                                    vlut_flush_i16_col_to_f32<B>(acc, d0, d1, sum_f32[col_off + r]);
#else
                                    int16_t acc[B] = {};
                                    for (int k = 0; k < 11; ++k) {
                                        const uint8_t idx = (uint8_t) ((w >> (5 * k)) & 0x1Fu);
                                        for (int m = 0; m < m_eff; ++m) acc[m] = (int16_t) (acc[m] + lut11[k][idx].v[m]);
                                    }
                                    for (int m = 0; m < m_eff; ++m) sum_f32[col_off + r][m] += d0 * d1[m] * (float) acc[m];
#endif
                                }
                                col_off += span;
                            }
                        } else {
                            alignas(64) int16_t acc_i16[NC_TILE_MAX][B];
                            std::memset(acc_i16, 0, (size_t) col_cnt * B * sizeof(int16_t));
                            alignas(64) vlut_vec<B> lut6[6][27];
                            for (int half = 0; half < 2; ++half) {
                                const int k0 = (half == 0) ? 0 : 6;
                                const int nk = (half == 0) ? 6 : 5;
                                for (int k = 0; k < nk; ++k) {
                                    const int tk = k0 + k;
                                    if (tk < 10) {
                                        vlut_build_c27_triplet<B>(qs + (tk * 3 + 0) * B, qs + (tk * 3 + 1) * B, qs + (tk * 3 + 2) * B, lut6[k]);
                                    } else {
                                        vlut_build_c27_triplet<B>(qs + 30 * B, qs + 31 * B, nullptr, lut6[k]);
                                    }
                                }
                                int col_off = 0;
                                while (col_off < col_cnt) {
                                    const char * st_base = nullptr;
                                    int st_cols = 0, r0 = 0;
                                    get_tile_info(col_base + col_off, &st_base, &st_cols, &r0);
                                    const int span = std::min(col_cnt - col_off, st_cols - r0);
                                    const size_t blk_bytes = vlut_tiled_blk_bytes(n_sb_per_blk, st_cols);
                                    const char * blk_ptr = st_base + (size_t) b * blk_bytes;
                                    const ggml_half * d0_ptr = (const ggml_half *) blk_ptr + r0;
                                    const uint64_t *  w_ptr  = (const uint64_t *) (blk_ptr + (size_t) st_cols * sizeof(ggml_half)) + (size_t) sb * st_cols + r0;
#if WUKONG_VLUT_AVX2
                                    constexpr int R256 = vlut_vec256_traits<B>::regs;
                                    int r = 0;
                                    if constexpr (B <= 32) {
                                        for (; r + 4 <= span; r += 4) {
                                            const uint64_t w0 = w_ptr[r + 0], w1 = w_ptr[r + 1], w2 = w_ptr[r + 2], w3 = w_ptr[r + 3];
                                            __m256i acc4[4][R256];
                                            for (int c = 0; c < 4; ++c) {
                                                for (int m = 0; m < R256; ++m) acc4[c][m] = vlut_load_lut_chunk256(acc_i16[col_off + r + c] + m * 16);
                                            }
                                            for (int k = 0; k < nk; ++k) {
                                                const int sh = 5 * (k0 + k);
                                                vlut_acc_unsigned_vec256<B>(&lut6[k][(w0 >> sh) & 0x1Fu], acc4[0]);
                                                vlut_acc_unsigned_vec256<B>(&lut6[k][(w1 >> sh) & 0x1Fu], acc4[1]);
                                                vlut_acc_unsigned_vec256<B>(&lut6[k][(w2 >> sh) & 0x1Fu], acc4[2]);
                                                vlut_acc_unsigned_vec256<B>(&lut6[k][(w3 >> sh) & 0x1Fu], acc4[3]);
                                            }
                                            if (half == 1) {
                                                vlut_flush_4cols_i16_to_f32_256<B>(acc4, &d0_ptr[r], d1, &sum_f32[col_off + r]);
                                            } else {
                                                for (int c = 0; c < 4; ++c) {
                                                    for (int m = 0; m < R256; ++m) vlut_store_lut_chunk256(acc_i16[col_off + r + c] + m * 16, acc4[c][m]);
                                                }
                                            }
                                        }
                                    }
                                    for (; r < span; ++r) {
                                        const uint64_t w = w_ptr[r];
                                        __m256i acc[R256];
                                        for (int m = 0; m < R256; ++m) acc[m] = vlut_load_lut_chunk256(acc_i16[col_off + r] + m * 16);
                                        for (int k = 0; k < nk; ++k) {
                                            const uint8_t idx = (uint8_t) ((w >> (5 * (k0 + k))) & 0x1Fu);
                                            vlut_acc_unsigned_vec256<B>(&lut6[k][idx], acc);
                                        }
                                        if (half == 1) {
                                            vlut_flush_i16_col_to_f32_256<B>(acc, vlut_fp16_to_fp32(d0_ptr[r]), d1, sum_f32[col_off + r]);
                                        } else {
                                            for (int m = 0; m < R256; ++m) vlut_store_lut_chunk256(acc_i16[col_off + r] + m * 16, acc[m]);
                                        }
                                    }
#else
                                    for (int r = 0; r < span; ++r) {
                                        const uint64_t w = w_ptr[r];
#if WUKONG_VLUT_SIMD
                                        __m128i acc[vlut_vec_traits<B>::regs];
                                        for (int m = 0; m < vlut_vec_traits<B>::regs; ++m) acc[m] = vlut_load_lut_chunk<B>(acc_i16[col_off + r] + m * 8);
                                        for (int k = 0; k < nk; ++k) {
                                            const uint8_t idx = (uint8_t) ((w >> (5 * (k0 + k))) & 0x1Fu);
                                            vlut_acc_unsigned_vec<B>(&lut6[k][idx], acc);
                                        }
                                        if (half == 1) {
                                            vlut_flush_i16_col_to_f32<B>(acc, vlut_fp16_to_fp32(d0_ptr[r]), d1, sum_f32[col_off + r]);
                                        } else {
                                            for (int m = 0; m < vlut_vec_traits<B>::regs; ++m) vlut_store_lut_chunk<B>(acc_i16[col_off + r] + m * 8, acc[m]);
                                        }
#else
                                        for (int k = 0; k < nk; ++k) {
                                            const uint8_t idx = (uint8_t) ((w >> (5 * (k0 + k))) & 0x1Fu);
                                            for (int m = 0; m < m_eff; ++m) acc_i16[col_off + r][m] += lut6[k][idx].v[m];
                                        }
                                        if (half == 1) {
                                            const float d0 = vlut_fp16_to_fp32(d0_ptr[r]);
                                            for (int m = 0; m < m_eff; ++m) sum_f32[col_off + r][m] += d0 * d1[m] * (float) acc_i16[col_off + r][m];
                                        }
#endif
                                    }
#endif
                                    col_off += span;
                                }
                            }
                        }
                    } else if constexpr (Enc == WUKONG_VLUT_ENC_C41_TILED) {
                        // B<=16: 8*41*32 B = 10.5 KiB < 16 KiB L1D. B>=32: split 4+4 quads
                        constexpr int HALF_SPLIT = (B >= 32) ? 1 : 0;
                        if constexpr (!HALF_SPLIT) {
                            alignas(64) vlut_vec<B> lut8[8][41];
                            for (int q = 0; q < 8; ++q) {
                                vlut_build_c41_quad<B>(
                                    qs + (q * 4 + 0) * B, qs + (q * 4 + 1) * B,
                                    qs + (q * 4 + 2) * B, qs + (q * 4 + 3) * B, lut8[q]);
                            }
                            int col_off = 0;
                            while (col_off < col_cnt) {
                                const char * st_base = nullptr;
                                int st_cols = 0, r0 = 0;
                                get_tile_info(col_base + col_off, &st_base, &st_cols, &r0);
                                const int span = std::min(col_cnt - col_off, st_cols - r0);
                                const size_t blk_bytes = vlut_tiled_blk_bytes(n_sb_per_blk, st_cols);
                                const char * blk_ptr = st_base + (size_t) b * blk_bytes;
                                const ggml_half * d0_ptr = (const ggml_half *) blk_ptr + r0;
                                const uint64_t *  w_ptr  = (const uint64_t *) (blk_ptr + (size_t) st_cols * sizeof(ggml_half)) + (size_t) sb * st_cols + r0;

                                int r = 0;
#if WUKONG_VLUT_AVX2
                                if constexpr (B >= 16) {
                                    constexpr int R256 = vlut_vec256_traits<B>::regs;
                                    if constexpr (B == 16) {
                                        for (; r + 8 <= span; r += 8) {
                                            const uint64_t w0 = w_ptr[r + 0], w1 = w_ptr[r + 1], w2 = w_ptr[r + 2], w3 = w_ptr[r + 3];
                                            const uint64_t w4 = w_ptr[r + 4], w5 = w_ptr[r + 5], w6 = w_ptr[r + 6], w7 = w_ptr[r + 7];
                                            __m256i acc8[8][R256];
                                            for (int c = 0; c < 8; ++c) for (int m = 0; m < R256; ++m) acc8[c][m] = _mm256_setzero_si256();
                                            for (int q = 0; q < 8; ++q) {
                                                const int sh = 8 * q;
                                                const uint8_t q0 = (uint8_t) ((w0 >> sh) & 0xFFu), q1 = (uint8_t) ((w1 >> sh) & 0xFFu);
                                                const uint8_t q2 = (uint8_t) ((w2 >> sh) & 0xFFu), q3 = (uint8_t) ((w3 >> sh) & 0xFFu);
                                                const uint8_t q4 = (uint8_t) ((w4 >> sh) & 0xFFu), q5 = (uint8_t) ((w5 >> sh) & 0xFFu);
                                                const uint8_t q6 = (uint8_t) ((w6 >> sh) & 0xFFu), q7 = (uint8_t) ((w7 >> sh) & 0xFFu);
                                                vlut_acc_signed_vec256<B, SignMode>(&lut8[q][q0 & 0x3Fu], q0 >> 7, acc8[0]);
                                                vlut_acc_signed_vec256<B, SignMode>(&lut8[q][q1 & 0x3Fu], q1 >> 7, acc8[1]);
                                                vlut_acc_signed_vec256<B, SignMode>(&lut8[q][q2 & 0x3Fu], q2 >> 7, acc8[2]);
                                                vlut_acc_signed_vec256<B, SignMode>(&lut8[q][q3 & 0x3Fu], q3 >> 7, acc8[3]);
                                                vlut_acc_signed_vec256<B, SignMode>(&lut8[q][q4 & 0x3Fu], q4 >> 7, acc8[4]);
                                                vlut_acc_signed_vec256<B, SignMode>(&lut8[q][q5 & 0x3Fu], q5 >> 7, acc8[5]);
                                                vlut_acc_signed_vec256<B, SignMode>(&lut8[q][q6 & 0x3Fu], q6 >> 7, acc8[6]);
                                                vlut_acc_signed_vec256<B, SignMode>(&lut8[q][q7 & 0x3Fu], q7 >> 7, acc8[7]);
                                            }
                                            if constexpr (SignMode == WUKONG_VLUT_SIGN_XOR) {
                                                const uint64_t ws[8] = { w0, w1, w2, w3, w4, w5, w6, w7 };
                                                for (int c = 0; c < 8; ++c) {
                                                    const __m256i pc = _mm256_set1_epi16((int16_t) vlut_popcnt64(ws[c] & 0x8080808080808080ULL));
                                                    for (int m = 0; m < R256; ++m) acc8[c][m] = _mm256_add_epi16(acc8[c][m], pc);
                                                }
                                            }
                                            vlut_flush_8cols_i16_to_f32_256<B>(acc8, &d0_ptr[r], d1, &sum_f32[col_off + r]);
                                        }
                                    }
                                    for (; r + 4 <= span; r += 4) {
                                        const uint64_t w0 = w_ptr[r + 0], w1 = w_ptr[r + 1], w2 = w_ptr[r + 2], w3 = w_ptr[r + 3];
                                        __m256i acc4[4][R256];
                                        for (int c = 0; c < 4; ++c) for (int m = 0; m < R256; ++m) acc4[c][m] = _mm256_setzero_si256();
                                        for (int q = 0; q < 8; ++q) {
                                            const uint8_t q0 = (uint8_t) ((w0 >> (8 * q)) & 0xFFu);
                                            const uint8_t q1 = (uint8_t) ((w1 >> (8 * q)) & 0xFFu);
                                            const uint8_t q2 = (uint8_t) ((w2 >> (8 * q)) & 0xFFu);
                                            const uint8_t q3 = (uint8_t) ((w3 >> (8 * q)) & 0xFFu);
                                            vlut_acc_signed_vec256<B, SignMode>(&lut8[q][q0 & 0x3Fu], q0 >> 7, acc4[0]);
                                            vlut_acc_signed_vec256<B, SignMode>(&lut8[q][q1 & 0x3Fu], q1 >> 7, acc4[1]);
                                            vlut_acc_signed_vec256<B, SignMode>(&lut8[q][q2 & 0x3Fu], q2 >> 7, acc4[2]);
                                            vlut_acc_signed_vec256<B, SignMode>(&lut8[q][q3 & 0x3Fu], q3 >> 7, acc4[3]);
                                        }
                                        if constexpr (SignMode == WUKONG_VLUT_SIGN_XOR) {
                                            const __m256i p0 = _mm256_set1_epi16((int16_t) vlut_popcnt64(w0 & 0x8080808080808080ULL));
                                            const __m256i p1 = _mm256_set1_epi16((int16_t) vlut_popcnt64(w1 & 0x8080808080808080ULL));
                                            const __m256i p2 = _mm256_set1_epi16((int16_t) vlut_popcnt64(w2 & 0x8080808080808080ULL));
                                            const __m256i p3 = _mm256_set1_epi16((int16_t) vlut_popcnt64(w3 & 0x8080808080808080ULL));
                                            for (int m = 0; m < R256; ++m) {
                                                acc4[0][m] = _mm256_add_epi16(acc4[0][m], p0);
                                                acc4[1][m] = _mm256_add_epi16(acc4[1][m], p1);
                                                acc4[2][m] = _mm256_add_epi16(acc4[2][m], p2);
                                                acc4[3][m] = _mm256_add_epi16(acc4[3][m], p3);
                                            }
                                        }
                                        vlut_flush_4cols_i16_to_f32_256<B>(acc4, &d0_ptr[r], d1, &sum_f32[col_off + r]);
                                    }
                                    for (; r < span; ++r) {
                                        const uint64_t w = w_ptr[r];
                                        const float d0 = vlut_fp16_to_fp32(d0_ptr[r]);
                                        __m256i acc[R256];
                                        for (int m = 0; m < R256; ++m) acc[m] = _mm256_setzero_si256();
                                        for (int q = 0; q < 8; ++q) {
                                            const uint8_t qb = (uint8_t) ((w >> (8 * q)) & 0xFFu);
                                            vlut_acc_signed_vec256<B, SignMode>(&lut8[q][qb & 0x3Fu], qb >> 7, acc);
                                        }
                                        if constexpr (SignMode == WUKONG_VLUT_SIGN_XOR) {
                                            const __m256i pop = _mm256_set1_epi16((int16_t) vlut_popcnt64(w & 0x8080808080808080ULL));
                                            for (int m = 0; m < R256; ++m) acc[m] = _mm256_add_epi16(acc[m], pop);
                                        }
                                        vlut_flush_i16_col_to_f32_256<B>(acc, d0, d1, sum_f32[col_off + r]);
                                    }
                                    col_off += span;
                                    continue;
                                }
#endif
#if WUKONG_VLUT_SIMD
                                for (; r + 4 <= span; r += 4) {
                                    constexpr int R = vlut_vec_traits<B>::regs;
                                    const uint64_t w0 = w_ptr[r + 0], w1 = w_ptr[r + 1], w2 = w_ptr[r + 2], w3 = w_ptr[r + 3];
                                    __m128i acc4[4][R];
                                    for (int c = 0; c < 4; ++c) for (int m = 0; m < R; ++m) acc4[c][m] = _mm_setzero_si128();
                                    for (int q = 0; q < 8; ++q) {
                                        const uint8_t q0 = (uint8_t) ((w0 >> (8 * q)) & 0xFFu);
                                        const uint8_t q1 = (uint8_t) ((w1 >> (8 * q)) & 0xFFu);
                                        const uint8_t q2 = (uint8_t) ((w2 >> (8 * q)) & 0xFFu);
                                        const uint8_t q3 = (uint8_t) ((w3 >> (8 * q)) & 0xFFu);
                                        vlut_acc_signed_vec<B, SignMode>(&lut8[q][q0 & 0x3Fu], q0 >> 7, acc4[0]);
                                        vlut_acc_signed_vec<B, SignMode>(&lut8[q][q1 & 0x3Fu], q1 >> 7, acc4[1]);
                                        vlut_acc_signed_vec<B, SignMode>(&lut8[q][q2 & 0x3Fu], q2 >> 7, acc4[2]);
                                        vlut_acc_signed_vec<B, SignMode>(&lut8[q][q3 & 0x3Fu], q3 >> 7, acc4[3]);
                                    }
                                    if constexpr (SignMode == WUKONG_VLUT_SIGN_XOR) {
                                        const __m128i p0 = _mm_set1_epi16((int16_t) vlut_popcnt64(w0 & 0x8080808080808080ULL));
                                        const __m128i p1 = _mm_set1_epi16((int16_t) vlut_popcnt64(w1 & 0x8080808080808080ULL));
                                        const __m128i p2 = _mm_set1_epi16((int16_t) vlut_popcnt64(w2 & 0x8080808080808080ULL));
                                        const __m128i p3 = _mm_set1_epi16((int16_t) vlut_popcnt64(w3 & 0x8080808080808080ULL));
                                        for (int m = 0; m < R; ++m) {
                                            acc4[0][m] = _mm_add_epi16(acc4[0][m], p0);
                                            acc4[1][m] = _mm_add_epi16(acc4[1][m], p1);
                                            acc4[2][m] = _mm_add_epi16(acc4[2][m], p2);
                                            acc4[3][m] = _mm_add_epi16(acc4[3][m], p3);
                                        }
                                    }
                                    vlut_flush_4cols_i16_to_f32<B>(acc4, &d0_ptr[r], d1, &sum_f32[col_off + r]);
                                }
#endif
                                for (; r < span; ++r) {
                                    const uint64_t w = w_ptr[r];
                                    const float d0 = vlut_fp16_to_fp32(d0_ptr[r]);
#if WUKONG_VLUT_SIMD
                                    constexpr int R = vlut_vec_traits<B>::regs;
                                    __m128i acc[R];
                                    for (int m = 0; m < R; ++m) acc[m] = _mm_setzero_si128();
                                    for (int q = 0; q < 8; ++q) {
                                        const uint8_t qb = (uint8_t) ((w >> (8 * q)) & 0xFFu);
                                        vlut_acc_signed_vec<B, SignMode>(&lut8[q][qb & 0x3Fu], qb >> 7, acc);
                                    }
                                    if constexpr (SignMode == WUKONG_VLUT_SIGN_XOR) {
                                        const __m128i pop = _mm_set1_epi16((int16_t) vlut_popcnt64(w & 0x8080808080808080ULL));
                                        for (int m = 0; m < R; ++m) acc[m] = _mm_add_epi16(acc[m], pop);
                                    }
                                    vlut_flush_i16_col_to_f32<B>(acc, d0, d1, sum_f32[col_off + r]);
#else
                                    int16_t acc[B] = {};
                                    for (int q = 0; q < 8; ++q) {
                                        const uint8_t qb = (uint8_t) ((w >> (8 * q)) & 0xFFu);
                                        const uint8_t c  = qb & 0x3Fu;
                                        const bool neg   = (qb >> 7) != 0;
                                        for (int m = 0; m < m_eff; ++m) {
                                            const int16_t v = lut8[q][c].v[m];
                                            acc[m] = (int16_t) (acc[m] + (neg ? -v : v));
                                        }
                                    }
                                    for (int m = 0; m < m_eff; ++m) sum_f32[col_off + r][m] += d0 * d1[m] * (float) acc[m];
#endif
                                }
                                col_off += span;
                            }
                        } else {
                            alignas(64) int16_t acc_i16[NC_TILE_MAX][B];
                            std::memset(acc_i16, 0, (size_t) col_cnt * B * sizeof(int16_t));
                            alignas(64) vlut_vec<B> lut4[4][41];
                            for (int half = 0; half < 2; ++half) {
                                const int q0 = half * 4;
                                for (int q = 0; q < 4; ++q) {
                                    const int tq = q0 + q;
                                    vlut_build_c41_quad<B>(
                                        qs + (tq * 4 + 0) * B, qs + (tq * 4 + 1) * B,
                                        qs + (tq * 4 + 2) * B, qs + (tq * 4 + 3) * B, lut4[q]);
                                }
                                int col_off = 0;
                                while (col_off < col_cnt) {
                                    const char * st_base = nullptr;
                                    int st_cols = 0, r0 = 0;
                                    get_tile_info(col_base + col_off, &st_base, &st_cols, &r0);
                                    const int span = std::min(col_cnt - col_off, st_cols - r0);
                                    const size_t blk_bytes = vlut_tiled_blk_bytes(n_sb_per_blk, st_cols);
                                    const char * blk_ptr = st_base + (size_t) b * blk_bytes;
                                    const ggml_half * d0_ptr = (const ggml_half *) blk_ptr + r0;
                                    const uint64_t *  w_ptr  = (const uint64_t *) (blk_ptr + (size_t) st_cols * sizeof(ggml_half)) + (size_t) sb * st_cols + r0;
#if WUKONG_VLUT_AVX2
                                    constexpr int R256 = vlut_vec256_traits<B>::regs;
                                    int r = 0;
                                    if constexpr (B <= 32) {
                                        for (; r + 4 <= span; r += 4) {
                                            const uint64_t w0 = w_ptr[r + 0], w1 = w_ptr[r + 1], w2 = w_ptr[r + 2], w3 = w_ptr[r + 3];
                                            __m256i acc4[4][R256];
                                            for (int c = 0; c < 4; ++c) {
                                                for (int m = 0; m < R256; ++m) acc4[c][m] = vlut_load_lut_chunk256(acc_i16[col_off + r + c] + m * 16);
                                            }
                                            for (int q = 0; q < 4; ++q) {
                                                const int sh = 8 * (q0 + q);
                                                const uint8_t qb0 = (uint8_t) ((w0 >> sh) & 0xFFu);
                                                const uint8_t qb1 = (uint8_t) ((w1 >> sh) & 0xFFu);
                                                const uint8_t qb2 = (uint8_t) ((w2 >> sh) & 0xFFu);
                                                const uint8_t qb3 = (uint8_t) ((w3 >> sh) & 0xFFu);
                                                vlut_acc_signed_vec256<B, SignMode>(&lut4[q][qb0 & 0x3Fu], qb0 >> 7, acc4[0]);
                                                vlut_acc_signed_vec256<B, SignMode>(&lut4[q][qb1 & 0x3Fu], qb1 >> 7, acc4[1]);
                                                vlut_acc_signed_vec256<B, SignMode>(&lut4[q][qb2 & 0x3Fu], qb2 >> 7, acc4[2]);
                                                vlut_acc_signed_vec256<B, SignMode>(&lut4[q][qb3 & 0x3Fu], qb3 >> 7, acc4[3]);
                                            }
                                            if (half == 1) {
                                                if constexpr (SignMode == WUKONG_VLUT_SIGN_XOR) {
                                                    const __m256i p0 = _mm256_set1_epi16((int16_t) vlut_popcnt64(w0 & 0x8080808080808080ULL));
                                                    const __m256i p1 = _mm256_set1_epi16((int16_t) vlut_popcnt64(w1 & 0x8080808080808080ULL));
                                                    const __m256i p2 = _mm256_set1_epi16((int16_t) vlut_popcnt64(w2 & 0x8080808080808080ULL));
                                                    const __m256i p3 = _mm256_set1_epi16((int16_t) vlut_popcnt64(w3 & 0x8080808080808080ULL));
                                                    for (int m = 0; m < R256; ++m) {
                                                        acc4[0][m] = _mm256_add_epi16(acc4[0][m], p0);
                                                        acc4[1][m] = _mm256_add_epi16(acc4[1][m], p1);
                                                        acc4[2][m] = _mm256_add_epi16(acc4[2][m], p2);
                                                        acc4[3][m] = _mm256_add_epi16(acc4[3][m], p3);
                                                    }
                                                }
                                                vlut_flush_4cols_i16_to_f32_256<B>(acc4, &d0_ptr[r], d1, &sum_f32[col_off + r]);
                                            } else {
                                                for (int c = 0; c < 4; ++c) {
                                                    for (int m = 0; m < R256; ++m) vlut_store_lut_chunk256(acc_i16[col_off + r + c] + m * 16, acc4[c][m]);
                                                }
                                            }
                                        }
                                    }
                                    for (; r < span; ++r) {
                                        const uint64_t w = w_ptr[r];
                                        __m256i acc[R256];
                                        for (int m = 0; m < R256; ++m) acc[m] = vlut_load_lut_chunk256(acc_i16[col_off + r] + m * 16);
                                        for (int q = 0; q < 4; ++q) {
                                            const uint8_t qb = (uint8_t) ((w >> (8 * (q0 + q))) & 0xFFu);
                                            vlut_acc_signed_vec256<B, SignMode>(&lut4[q][qb & 0x3Fu], qb >> 7, acc);
                                        }
                                        if (half == 1) {
                                            if constexpr (SignMode == WUKONG_VLUT_SIGN_XOR) {
                                                const __m256i pop = _mm256_set1_epi16((int16_t) vlut_popcnt64(w & 0x8080808080808080ULL));
                                                for (int m = 0; m < R256; ++m) acc[m] = _mm256_add_epi16(acc[m], pop);
                                            }
                                            vlut_flush_i16_col_to_f32_256<B>(acc, vlut_fp16_to_fp32(d0_ptr[r]), d1, sum_f32[col_off + r]);
                                        } else {
                                            for (int m = 0; m < R256; ++m) vlut_store_lut_chunk256(acc_i16[col_off + r] + m * 16, acc[m]);
                                        }
                                    }
#else
                                    for (int r = 0; r < span; ++r) {
                                        const uint64_t w = w_ptr[r];
#if WUKONG_VLUT_SIMD
                                        __m128i acc[vlut_vec_traits<B>::regs];
                                        for (int m = 0; m < vlut_vec_traits<B>::regs; ++m) acc[m] = vlut_load_lut_chunk<B>(acc_i16[col_off + r] + m * 8);
                                        for (int q = 0; q < 4; ++q) {
                                            const uint8_t qb = (uint8_t) ((w >> (8 * (q0 + q))) & 0xFFu);
                                            vlut_acc_signed_vec<B, SignMode>(&lut4[q][qb & 0x3Fu], qb >> 7, acc);
                                        }
                                        if (half == 1) {
                                            if constexpr (SignMode == WUKONG_VLUT_SIGN_XOR) {
                                                const __m128i pop = _mm_set1_epi16((int16_t) vlut_popcnt64(w & 0x8080808080808080ULL));
                                                for (int m = 0; m < vlut_vec_traits<B>::regs; ++m) acc[m] = _mm_add_epi16(acc[m], pop);
                                            }
                                            vlut_flush_i16_col_to_f32<B>(acc, vlut_fp16_to_fp32(d0_ptr[r]), d1, sum_f32[col_off + r]);
                                        } else {
                                            for (int m = 0; m < vlut_vec_traits<B>::regs; ++m) vlut_store_lut_chunk<B>(acc_i16[col_off + r] + m * 8, acc[m]);
                                        }
#else
                                        for (int q = 0; q < 4; ++q) {
                                            const uint8_t qb = (uint8_t) ((w >> (8 * (q0 + q))) & 0xFFu);
                                            const uint8_t c  = qb & 0x3Fu;
                                            const bool neg   = (qb >> 7) != 0;
                                            for (int m = 0; m < m_eff; ++m) {
                                                const int16_t v = lut4[q][c].v[m];
                                                acc_i16[col_off + r][m] = (int16_t) (acc_i16[col_off + r][m] + (neg ? -v : v));
                                            }
                                        }
                                        if (half == 1) {
                                            const float d0 = vlut_fp16_to_fp32(d0_ptr[r]);
                                            for (int m = 0; m < m_eff; ++m) sum_f32[col_off + r][m] += d0 * d1[m] * (float) acc_i16[col_off + r][m];
                                        }
#endif
                                    }
#endif
                                    col_off += span;
                                }
                            }
                        }
                    } else if constexpr (Enc == WUKONG_VLUT_ENC_I4_TILED) {
                        // Keep LUT <= 10.4 KiB inside 16 KiB L1D:
                        // B=8 -> 8 quads (10.4 KiB), B=16 -> 4 quads x 2 halves (10.4 KiB), B>=32 -> 2 quads x 4 quarters
                        constexpr int CHUNK_QUADS = (B <= 8) ? 8 : ((B == 16) ? 4 : 2);
                        constexpr int N_CHUNKS    = 8 / CHUNK_QUADS;
                        if constexpr (N_CHUNKS == 1) {
                            alignas(64) vlut_vec<B> lut8[8][81];
                            for (int q = 0; q < 8; ++q) {
                                vlut_build_i4_quad<B>(
                                    qs + (q * 4 + 0) * B, qs + (q * 4 + 1) * B,
                                    qs + (q * 4 + 2) * B, qs + (q * 4 + 3) * B, lut8[q]);
                            }
                            int col_off = 0;
                            while (col_off < col_cnt) {
                                const char * st_base = nullptr;
                                int st_cols = 0, r0 = 0;
                                get_tile_info(col_base + col_off, &st_base, &st_cols, &r0);
                                const int span = std::min(col_cnt - col_off, st_cols - r0);
                                const size_t blk_bytes = vlut_tiled_blk_bytes(n_sb_per_blk, st_cols);
                                const char * blk_ptr = st_base + (size_t) b * blk_bytes;
                                const ggml_half * d0_ptr = (const ggml_half *) blk_ptr + r0;
                                const uint64_t *  w_ptr  = (const uint64_t *) (blk_ptr + (size_t) st_cols * sizeof(ggml_half)) + (size_t) sb * st_cols + r0;
                                int r = 0;
#if WUKONG_VLUT_SIMD
                                for (; r + 4 <= span; r += 4) {
                                    constexpr int R = vlut_vec_traits<B>::regs;
                                    const uint64_t w0 = w_ptr[r + 0], w1 = w_ptr[r + 1], w2 = w_ptr[r + 2], w3 = w_ptr[r + 3];
                                    __m128i acc4[4][R];
                                    for (int c = 0; c < 4; ++c) for (int m = 0; m < R; ++m) acc4[c][m] = _mm_setzero_si128();
                                    for (int q = 0; q < 8; ++q) {
                                        const int sh = 8 * q;
                                        vlut_acc_unsigned_vec<B>(&lut8[q][(w0 >> sh) & 0xFFu], acc4[0]);
                                        vlut_acc_unsigned_vec<B>(&lut8[q][(w1 >> sh) & 0xFFu], acc4[1]);
                                        vlut_acc_unsigned_vec<B>(&lut8[q][(w2 >> sh) & 0xFFu], acc4[2]);
                                        vlut_acc_unsigned_vec<B>(&lut8[q][(w3 >> sh) & 0xFFu], acc4[3]);
                                    }
                                    vlut_flush_4cols_i16_to_f32<B>(acc4, &d0_ptr[r], d1, &sum_f32[col_off + r]);
                                }
#endif
                                for (; r < span; ++r) {
                                    const uint64_t w = w_ptr[r];
                                    const float d0 = vlut_fp16_to_fp32(d0_ptr[r]);
#if WUKONG_VLUT_SIMD
                                    constexpr int R = vlut_vec_traits<B>::regs;
                                    __m128i acc[R];
                                    for (int m = 0; m < R; ++m) acc[m] = _mm_setzero_si128();
                                    for (int q = 0; q < 8; ++q) {
                                        const uint8_t idx = (uint8_t) ((w >> (8 * q)) & 0xFFu);
                                        vlut_acc_unsigned_vec<B>(&lut8[q][idx], acc);
                                    }
                                    vlut_flush_i16_col_to_f32<B>(acc, d0, d1, sum_f32[col_off + r]);
#else
                                    int16_t acc[B] = {};
                                    for (int q = 0; q < 8; ++q) {
                                        const uint8_t idx = (uint8_t) ((w >> (8 * q)) & 0xFFu);
                                        for (int m = 0; m < m_eff; ++m) acc[m] = (int16_t) (acc[m] + lut8[q][idx].v[m]);
                                    }
                                    for (int m = 0; m < m_eff; ++m) sum_f32[col_off + r][m] += d0 * d1[m] * (float) acc[m];
#endif
                                }
                                col_off += span;
                            }
                        } else {
                            alignas(64) int16_t acc_i16[NC_TILE_MAX][B];
                            std::memset(acc_i16, 0, (size_t) col_cnt * B * sizeof(int16_t));
                            alignas(64) vlut_vec<B> lut_c[CHUNK_QUADS][81];
                            for (int ch = 0; ch < N_CHUNKS; ++ch) {
                                const int q0 = ch * CHUNK_QUADS;
                                for (int q = 0; q < CHUNK_QUADS; ++q) {
                                    const int tq = q0 + q;
                                    vlut_build_i4_quad<B>(
                                        qs + (tq * 4 + 0) * B, qs + (tq * 4 + 1) * B,
                                        qs + (tq * 4 + 2) * B, qs + (tq * 4 + 3) * B, lut_c[q]);
                                }
                                int col_off = 0;
                                while (col_off < col_cnt) {
                                    const char * st_base = nullptr;
                                    int st_cols = 0, r0 = 0;
                                    get_tile_info(col_base + col_off, &st_base, &st_cols, &r0);
                                    const int span = std::min(col_cnt - col_off, st_cols - r0);
                                    const size_t blk_bytes = vlut_tiled_blk_bytes(n_sb_per_blk, st_cols);
                                    const char * blk_ptr = st_base + (size_t) b * blk_bytes;
                                    const ggml_half * d0_ptr = (const ggml_half *) blk_ptr + r0;
                                    const uint64_t *  w_ptr  = (const uint64_t *) (blk_ptr + (size_t) st_cols * sizeof(ggml_half)) + (size_t) sb * st_cols + r0;
#if WUKONG_VLUT_AVX2
                                    if constexpr (B >= 16) {
                                        constexpr int R256 = vlut_vec256_traits<B>::regs;
                                        int r = 0;
                                        if constexpr (B <= 32) {
                                            for (; r + 4 <= span; r += 4) {
                                                const uint64_t w0 = w_ptr[r + 0], w1 = w_ptr[r + 1], w2 = w_ptr[r + 2], w3 = w_ptr[r + 3];
                                                __m256i acc4[4][R256];
                                                for (int c = 0; c < 4; ++c) {
                                                    for (int m = 0; m < R256; ++m) acc4[c][m] = vlut_load_lut_chunk256(acc_i16[col_off + r + c] + m * 16);
                                                }
                                                for (int q = 0; q < CHUNK_QUADS; ++q) {
                                                    const int sh = 8 * (q0 + q);
                                                    vlut_acc_unsigned_vec256<B>(&lut_c[q][(w0 >> sh) & 0xFFu], acc4[0]);
                                                    vlut_acc_unsigned_vec256<B>(&lut_c[q][(w1 >> sh) & 0xFFu], acc4[1]);
                                                    vlut_acc_unsigned_vec256<B>(&lut_c[q][(w2 >> sh) & 0xFFu], acc4[2]);
                                                    vlut_acc_unsigned_vec256<B>(&lut_c[q][(w3 >> sh) & 0xFFu], acc4[3]);
                                                }
                                                if (ch == N_CHUNKS - 1) {
                                                    vlut_flush_4cols_i16_to_f32_256<B>(acc4, &d0_ptr[r], d1, &sum_f32[col_off + r]);
                                                } else {
                                                    for (int c = 0; c < 4; ++c) {
                                                        for (int m = 0; m < R256; ++m) vlut_store_lut_chunk256(acc_i16[col_off + r + c] + m * 16, acc4[c][m]);
                                                    }
                                                }
                                            }
                                        }
                                        for (; r < span; ++r) {
                                            const uint64_t w = w_ptr[r];
                                            __m256i acc[R256];
                                            for (int m = 0; m < R256; ++m) acc[m] = vlut_load_lut_chunk256(acc_i16[col_off + r] + m * 16);
                                            for (int q = 0; q < CHUNK_QUADS; ++q) {
                                                const uint8_t idx = (uint8_t) ((w >> (8 * (q0 + q))) & 0xFFu);
                                                vlut_acc_unsigned_vec256<B>(&lut_c[q][idx], acc);
                                            }
                                            if (ch == N_CHUNKS - 1) {
                                                vlut_flush_i16_col_to_f32_256<B>(acc, vlut_fp16_to_fp32(d0_ptr[r]), d1, sum_f32[col_off + r]);
                                            } else {
                                                for (int m = 0; m < R256; ++m) vlut_store_lut_chunk256(acc_i16[col_off + r] + m * 16, acc[m]);
                                            }
                                        }
                                        col_off += span;
                                        continue;
                                    }
#endif
                                    for (int r = 0; r < span; ++r) {
                                        const uint64_t w = w_ptr[r];
#if WUKONG_VLUT_SIMD
                                        __m128i acc[vlut_vec_traits<B>::regs];
                                        for (int m = 0; m < vlut_vec_traits<B>::regs; ++m) acc[m] = vlut_load_lut_chunk<B>(acc_i16[col_off + r] + m * 8);
                                        for (int q = 0; q < CHUNK_QUADS; ++q) {
                                            const uint8_t idx = (uint8_t) ((w >> (8 * (q0 + q))) & 0xFFu);
                                            vlut_acc_unsigned_vec<B>(&lut_c[q][idx], acc);
                                        }
                                        if (ch == N_CHUNKS - 1) {
                                            vlut_flush_i16_col_to_f32<B>(acc, vlut_fp16_to_fp32(d0_ptr[r]), d1, sum_f32[col_off + r]);
                                        } else {
                                            for (int m = 0; m < vlut_vec_traits<B>::regs; ++m) vlut_store_lut_chunk<B>(acc_i16[col_off + r] + m * 8, acc[m]);
                                        }
#else
                                        for (int q = 0; q < CHUNK_QUADS; ++q) {
                                            const uint8_t idx = (uint8_t) ((w >> (8 * (q0 + q))) & 0xFFu);
                                            for (int m = 0; m < m_eff; ++m) acc_i16[col_off + r][m] += lut_c[q][idx].v[m];
                                        }
                                        if (ch == N_CHUNKS - 1) {
                                            const float d0 = vlut_fp16_to_fp32(d0_ptr[r]);
                                            for (int m = 0; m < m_eff; ++m) sum_f32[col_off + r][m] += d0 * d1[m] * (float) acc_i16[col_off + r][m];
                                        }
#endif
                                    }
                                    col_off += span;
                                }
                            }
                        }
                    } else if constexpr (Enc == WUKONG_VLUT_ENC_C16_TILED) {
#if WUKONG_VLUT_AVX2 && defined(__AVXVNNIINT8__)
                        if constexpr (B < 16) {
                            const __m256i m03   = _mm256_set1_epi32(0x03030303);
                            const __m256i ones8 = _mm256_set1_epi8(1);
                            const __m256i sh_u32 = _mm256_setr_epi8(
                                0,-1,-1,-1, 1,-1,-1,-1, 2,-1,-1,-1, 3,-1,-1,-1,
                                4,-1,-1,-1, 5,-1,-1,-1, 6,-1,-1,-1, 7,-1,-1,-1);
                            __m256i act_row[B];
                            if constexpr (B == 4) {
                                const __m256i tr4 = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15));
                                const __m256i a0 = _mm256_shuffle_epi8(vlut_set_m128i(_mm_loadu_si128((const __m128i *) (qs + 64)), _mm_loadu_si128((const __m128i *) (qs +  0))), tr4);
                                const __m256i a1 = _mm256_shuffle_epi8(vlut_set_m128i(_mm_loadu_si128((const __m128i *) (qs + 80)), _mm_loadu_si128((const __m128i *) (qs + 16))), tr4);
                                const __m256i a2 = _mm256_shuffle_epi8(vlut_set_m128i(_mm_loadu_si128((const __m128i *) (qs + 96)), _mm_loadu_si128((const __m128i *) (qs + 32))), tr4);
                                const __m256i a3 = _mm256_shuffle_epi8(vlut_set_m128i(_mm_loadu_si128((const __m128i *) (qs +112)), _mm_loadu_si128((const __m128i *) (qs + 48))), tr4);
                                const __m256i b0 = _mm256_unpacklo_epi32(a0, a1);
                                const __m256i b1 = _mm256_unpackhi_epi32(a0, a1);
                                const __m256i b2 = _mm256_unpacklo_epi32(a2, a3);
                                const __m256i b3 = _mm256_unpackhi_epi32(a2, a3);
                                act_row[0] = _mm256_unpacklo_epi64(b0, b2);
                                act_row[1] = _mm256_unpackhi_epi64(b0, b2);
                                act_row[2] = _mm256_unpacklo_epi64(b1, b3);
                                act_row[3] = _mm256_unpackhi_epi64(b1, b3);
                            } else {
                                static_assert(B == 8, "C16_TILED VPDPBSSD supports B=4 or B=8");
                                const __m256i tr8 = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,8, 1,9, 2,10, 3,11, 4,12, 5,13, 6,14, 7,15));
                                auto load_8x8_pairs = [&](int base_lo, int base_hi, __m256i out_pairs[4]) {
                                    const __m256i p0 = _mm256_shuffle_epi8(vlut_set_m128i(_mm_loadu_si128((const __m128i *) (qs + base_hi +  0)), _mm_loadu_si128((const __m128i *) (qs + base_lo +  0))), tr8);
                                    const __m256i p1 = _mm256_shuffle_epi8(vlut_set_m128i(_mm_loadu_si128((const __m128i *) (qs + base_hi + 16)), _mm_loadu_si128((const __m128i *) (qs + base_lo + 16))), tr8);
                                    const __m256i p2 = _mm256_shuffle_epi8(vlut_set_m128i(_mm_loadu_si128((const __m128i *) (qs + base_hi + 32)), _mm_loadu_si128((const __m128i *) (qs + base_lo + 32))), tr8);
                                    const __m256i p3 = _mm256_shuffle_epi8(vlut_set_m128i(_mm_loadu_si128((const __m128i *) (qs + base_hi + 48)), _mm_loadu_si128((const __m128i *) (qs + base_lo + 48))), tr8);
                                    const __m256i q0 = _mm256_unpacklo_epi16(p0, p1);
                                    const __m256i q1 = _mm256_unpackhi_epi16(p0, p1);
                                    const __m256i q2 = _mm256_unpacklo_epi16(p2, p3);
                                    const __m256i q3 = _mm256_unpackhi_epi16(p2, p3);
                                    out_pairs[0] = _mm256_unpacklo_epi32(q0, q2);
                                    out_pairs[1] = _mm256_unpackhi_epi32(q0, q2);
                                    out_pairs[2] = _mm256_unpacklo_epi32(q1, q3);
                                    out_pairs[3] = _mm256_unpackhi_epi32(q1, q3);
                                };
                                __m256i lo_p[4], hi_p[4];
                                load_8x8_pairs(  0, 128, lo_p);
                                load_8x8_pairs( 64, 192, hi_p);
                                act_row[0] = _mm256_unpacklo_epi64(lo_p[0], hi_p[0]);
                                act_row[1] = _mm256_unpackhi_epi64(lo_p[0], hi_p[0]);
                                act_row[2] = _mm256_unpacklo_epi64(lo_p[1], hi_p[1]);
                                act_row[3] = _mm256_unpackhi_epi64(lo_p[1], hi_p[1]);
                                act_row[4] = _mm256_unpacklo_epi64(lo_p[2], hi_p[2]);
                                act_row[5] = _mm256_unpackhi_epi64(lo_p[2], hi_p[2]);
                                act_row[6] = _mm256_unpacklo_epi64(lo_p[3], hi_p[3]);
                                act_row[7] = _mm256_unpackhi_epi64(lo_p[3], hi_p[3]);
                            }

                            auto unpack_c16_s8 = [&](uint64_t w) -> __m256i {
                                __m256i v = _mm256_shuffle_epi8(_mm256_set1_epi64x((long long) w), sh_u32);
                                v = _mm256_or_si256(v, _mm256_slli_epi32(v, 12));
                                v = _mm256_or_si256(v, _mm256_slli_epi32(v,  6));
                                return _mm256_sub_epi8(_mm256_and_si256(v, m03), ones8);
                            };
                            auto hsum4_256 = [](__m256i a0, __m256i a1, __m256i a2, __m256i a3) -> __m128i {
                                const __m256i h01 = _mm256_hadd_epi32(a0, a1);
                                const __m256i h23 = _mm256_hadd_epi32(a2, a3);
                                const __m256i s   = _mm256_hadd_epi32(h01, h23);
                                return _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
                            };

                            int col_off = 0;
                            while (col_off < col_cnt) {
                                const char * st_base = nullptr;
                                int st_cols = 0, r0 = 0;
                                get_tile_info(col_base + col_off, &st_base, &st_cols, &r0);
                                const int span = std::min(col_cnt - col_off, st_cols - r0);
                                const size_t blk_bytes = vlut_tiled_blk_bytes(n_sb_per_blk, st_cols);
                                const char * blk_ptr = st_base + (size_t) b * blk_bytes;
                                const ggml_half * d0_ptr = (const ggml_half *) blk_ptr + r0;
                                const uint64_t *  w_ptr  = (const uint64_t *) (blk_ptr + (size_t) st_cols * sizeof(ggml_half)) + (size_t) sb * st_cols + r0;
                                int r = 0;
                                for (; r + 4 <= span; r += 4) {
                                    const __m256i w0 = unpack_c16_s8(w_ptr[r + 0]);
                                    const __m256i w1 = unpack_c16_s8(w_ptr[r + 1]);
                                    const __m256i w2 = unpack_c16_s8(w_ptr[r + 2]);
                                    const __m256i w3 = unpack_c16_s8(w_ptr[r + 3]);
                                    const __m128 d0_4 = vlut_fp16x4_to_fp32(&d0_ptr[r]);
                                    for (int m = 0; m < m_eff; ++m) {
                                        const __m256i a = act_row[m];
                                        const __m256i s0 = _mm256_dpbssd_epi32(_mm256_setzero_si256(), w0, a);
                                        const __m256i s1 = _mm256_dpbssd_epi32(_mm256_setzero_si256(), w1, a);
                                        const __m256i s2 = _mm256_dpbssd_epi32(_mm256_setzero_si256(), w2, a);
                                        const __m256i s3 = _mm256_dpbssd_epi32(_mm256_setzero_si256(), w3, a);
                                        const __m128 f4 = _mm_mul_ps(_mm_cvtepi32_ps(hsum4_256(s0, s1, s2, s3)), _mm_mul_ps(d0_4, _mm_set1_ps(d1[m])));
                                        alignas(16) float tmp[4];
                                        _mm_store_ps(tmp, f4);
                                        sum_f32[col_off + r + 0][m] += tmp[0];
                                        sum_f32[col_off + r + 1][m] += tmp[1];
                                        sum_f32[col_off + r + 2][m] += tmp[2];
                                        sum_f32[col_off + r + 3][m] += tmp[3];
                                    }
                                }
                                for (; r < span; ++r) {
                                    const __m256i w0 = unpack_c16_s8(w_ptr[r]);
                                    const float d0 = vlut_fp16_to_fp32(d0_ptr[r]);
                                    for (int m = 0; m < m_eff; ++m) {
                                        const __m256i s0 = _mm256_dpbssd_epi32(_mm256_setzero_si256(), w0, act_row[m]);
                                        const __m256i h1 = _mm256_hadd_epi32(s0, s0);
                                        const __m256i h2 = _mm256_hadd_epi32(h1, h1);
                                        const int32_t dot = _mm_cvtsi128_si32(_mm_add_epi32(_mm256_castsi256_si128(h2), _mm256_extracti128_si256(h2, 1)));
                                        sum_f32[col_off + r][m] += d0 * d1[m] * (float) dot;
                                    }
                                }
                                col_off += span;
                            }
                        } else
#endif
                        {
                        constexpr int HALF_SPLIT = (B >= 32) ? 1 : 0;
                        if constexpr (!HALF_SPLIT) {
                            alignas(64) vlut_vec<B> lut16[16][16];
                            for (int p = 0; p < 16; ++p) {
                                vlut_build_c16_pair<B>(qs + (p * 2 + 0) * B, qs + (p * 2 + 1) * B, lut16[p]);
                            }
                            int col_off = 0;
                            while (col_off < col_cnt) {
                                const char * st_base = nullptr;
                                int st_cols = 0, r0 = 0;
                                get_tile_info(col_base + col_off, &st_base, &st_cols, &r0);
                                const int span = std::min(col_cnt - col_off, st_cols - r0);
                                const size_t blk_bytes = vlut_tiled_blk_bytes(n_sb_per_blk, st_cols);
                                const char * blk_ptr = st_base + (size_t) b * blk_bytes;
                                const ggml_half * d0_ptr = (const ggml_half *) blk_ptr + r0;
                                const uint64_t *  w_ptr  = (const uint64_t *) (blk_ptr + (size_t) st_cols * sizeof(ggml_half)) + (size_t) sb * st_cols + r0;
                                int r = 0;
#if WUKONG_VLUT_AVX2
                                if constexpr (B >= 16) {
                                    constexpr int R256 = vlut_vec256_traits<B>::regs;
                                    if constexpr (B == 16) {
                                        for (; r + 8 <= span; r += 8) {
                                            const uint64_t w0 = w_ptr[r + 0], w1 = w_ptr[r + 1], w2 = w_ptr[r + 2], w3 = w_ptr[r + 3];
                                            const uint64_t w4 = w_ptr[r + 4], w5 = w_ptr[r + 5], w6 = w_ptr[r + 6], w7 = w_ptr[r + 7];
                                            __m256i acc8[8][R256];
                                            for (int c = 0; c < 8; ++c) for (int m = 0; m < R256; ++m) acc8[c][m] = _mm256_setzero_si256();
                                            for (int p = 0; p < 16; ++p) {
                                                const int sh = 4 * p;
                                                vlut_acc_unsigned_vec256<B>(&lut16[p][(w0 >> sh) & 0x0Fu], acc8[0]);
                                                vlut_acc_unsigned_vec256<B>(&lut16[p][(w1 >> sh) & 0x0Fu], acc8[1]);
                                                vlut_acc_unsigned_vec256<B>(&lut16[p][(w2 >> sh) & 0x0Fu], acc8[2]);
                                                vlut_acc_unsigned_vec256<B>(&lut16[p][(w3 >> sh) & 0x0Fu], acc8[3]);
                                                vlut_acc_unsigned_vec256<B>(&lut16[p][(w4 >> sh) & 0x0Fu], acc8[4]);
                                                vlut_acc_unsigned_vec256<B>(&lut16[p][(w5 >> sh) & 0x0Fu], acc8[5]);
                                                vlut_acc_unsigned_vec256<B>(&lut16[p][(w6 >> sh) & 0x0Fu], acc8[6]);
                                                vlut_acc_unsigned_vec256<B>(&lut16[p][(w7 >> sh) & 0x0Fu], acc8[7]);
                                            }
                                            vlut_flush_8cols_i16_to_f32_256<B>(acc8, &d0_ptr[r], d1, &sum_f32[col_off + r]);
                                        }
                                    }
                                    for (; r + 4 <= span; r += 4) {
                                        const uint64_t w0 = w_ptr[r + 0], w1 = w_ptr[r + 1], w2 = w_ptr[r + 2], w3 = w_ptr[r + 3];
                                        __m256i acc4[4][R256];
                                        for (int c = 0; c < 4; ++c) for (int m = 0; m < R256; ++m) acc4[c][m] = _mm256_setzero_si256();
                                        for (int p = 0; p < 16; ++p) {
                                            const int sh = 4 * p;
                                            vlut_acc_unsigned_vec256<B>(&lut16[p][(w0 >> sh) & 0x0Fu], acc4[0]);
                                            vlut_acc_unsigned_vec256<B>(&lut16[p][(w1 >> sh) & 0x0Fu], acc4[1]);
                                            vlut_acc_unsigned_vec256<B>(&lut16[p][(w2 >> sh) & 0x0Fu], acc4[2]);
                                            vlut_acc_unsigned_vec256<B>(&lut16[p][(w3 >> sh) & 0x0Fu], acc4[3]);
                                        }
                                        vlut_flush_4cols_i16_to_f32_256<B>(acc4, &d0_ptr[r], d1, &sum_f32[col_off + r]);
                                    }
                                    for (; r < span; ++r) {
                                        const uint64_t w = w_ptr[r];
                                        const float d0 = vlut_fp16_to_fp32(d0_ptr[r]);
                                        __m256i acc[R256];
                                        for (int m = 0; m < R256; ++m) acc[m] = _mm256_setzero_si256();
                                        for (int p = 0; p < 16; ++p) {
                                            const uint8_t idx = (uint8_t) ((w >> (4 * p)) & 0x0Fu);
                                            vlut_acc_unsigned_vec256<B>(&lut16[p][idx], acc);
                                        }
                                        vlut_flush_i16_col_to_f32_256<B>(acc, d0, d1, sum_f32[col_off + r]);
                                    }
                                    col_off += span;
                                    continue;
                                }
#endif
#if WUKONG_VLUT_SIMD
                                for (; r + 4 <= span; r += 4) {
                                    constexpr int R = vlut_vec_traits<B>::regs;
                                    const uint64_t w0 = w_ptr[r + 0], w1 = w_ptr[r + 1], w2 = w_ptr[r + 2], w3 = w_ptr[r + 3];
                                    __m128i acc4[4][R];
                                    for (int c = 0; c < 4; ++c) for (int m = 0; m < R; ++m) acc4[c][m] = _mm_setzero_si128();
                                    for (int p = 0; p < 16; ++p) {
                                        const int sh = 4 * p;
                                        vlut_acc_unsigned_vec<B>(&lut16[p][(w0 >> sh) & 0x0Fu], acc4[0]);
                                        vlut_acc_unsigned_vec<B>(&lut16[p][(w1 >> sh) & 0x0Fu], acc4[1]);
                                        vlut_acc_unsigned_vec<B>(&lut16[p][(w2 >> sh) & 0x0Fu], acc4[2]);
                                        vlut_acc_unsigned_vec<B>(&lut16[p][(w3 >> sh) & 0x0Fu], acc4[3]);
                                    }
                                    vlut_flush_4cols_i16_to_f32<B>(acc4, &d0_ptr[r], d1, &sum_f32[col_off + r]);
                                }
#endif
                                for (; r < span; ++r) {
                                    const uint64_t w = w_ptr[r];
                                    const float d0 = vlut_fp16_to_fp32(d0_ptr[r]);
#if WUKONG_VLUT_SIMD
                                    constexpr int R = vlut_vec_traits<B>::regs;
                                    __m128i acc[R];
                                    for (int m = 0; m < R; ++m) acc[m] = _mm_setzero_si128();
                                    for (int p = 0; p < 16; ++p) {
                                        const uint8_t idx = (uint8_t) ((w >> (4 * p)) & 0x0Fu);
                                        vlut_acc_unsigned_vec<B>(&lut16[p][idx], acc);
                                    }
                                    vlut_flush_i16_col_to_f32<B>(acc, d0, d1, sum_f32[col_off + r]);
#else
                                    int16_t acc[B] = {};
                                    for (int p = 0; p < 16; ++p) {
                                        const uint8_t idx = (uint8_t) ((w >> (4 * p)) & 0x0Fu);
                                        for (int m = 0; m < m_eff; ++m) acc[m] = (int16_t) (acc[m] + lut16[p][idx].v[m]);
                                    }
                                    for (int m = 0; m < m_eff; ++m) sum_f32[col_off + r][m] += d0 * d1[m] * (float) acc[m];
#endif
                                }
                                col_off += span;
                            }
                        } else {
                            alignas(64) int16_t acc_i16[NC_TILE_MAX][B];
                            std::memset(acc_i16, 0, (size_t) col_cnt * B * sizeof(int16_t));
                            alignas(64) vlut_vec<B> lut8[8][16];
                            for (int half = 0; half < 2; ++half) {
                                const int p0 = half * 8;
                                for (int p = 0; p < 8; ++p) {
                                    const int tp = p0 + p;
                                    vlut_build_c16_pair<B>(qs + (tp * 2 + 0) * B, qs + (tp * 2 + 1) * B, lut8[p]);
                                }
                                int col_off = 0;
                                while (col_off < col_cnt) {
                                    const char * st_base = nullptr;
                                    int st_cols = 0, r0 = 0;
                                    get_tile_info(col_base + col_off, &st_base, &st_cols, &r0);
                                    const int span = std::min(col_cnt - col_off, st_cols - r0);
                                    const size_t blk_bytes = vlut_tiled_blk_bytes(n_sb_per_blk, st_cols);
                                    const char * blk_ptr = st_base + (size_t) b * blk_bytes;
                                    const ggml_half * d0_ptr = (const ggml_half *) blk_ptr + r0;
                                    const uint64_t *  w_ptr  = (const uint64_t *) (blk_ptr + (size_t) st_cols * sizeof(ggml_half)) + (size_t) sb * st_cols + r0;
#if WUKONG_VLUT_AVX2
                                    constexpr int R256 = vlut_vec256_traits<B>::regs;
                                    int r = 0;
                                    if constexpr (B <= 32) {
                                        for (; r + 4 <= span; r += 4) {
                                            const uint64_t w0 = w_ptr[r + 0], w1 = w_ptr[r + 1], w2 = w_ptr[r + 2], w3 = w_ptr[r + 3];
                                            __m256i acc4[4][R256];
                                            for (int c = 0; c < 4; ++c) {
                                                for (int m = 0; m < R256; ++m) acc4[c][m] = vlut_load_lut_chunk256(acc_i16[col_off + r + c] + m * 16);
                                            }
                                            for (int p = 0; p < 8; ++p) {
                                                const int sh = 4 * (p0 + p);
                                                vlut_acc_unsigned_vec256<B>(&lut8[p][(w0 >> sh) & 0x0Fu], acc4[0]);
                                                vlut_acc_unsigned_vec256<B>(&lut8[p][(w1 >> sh) & 0x0Fu], acc4[1]);
                                                vlut_acc_unsigned_vec256<B>(&lut8[p][(w2 >> sh) & 0x0Fu], acc4[2]);
                                                vlut_acc_unsigned_vec256<B>(&lut8[p][(w3 >> sh) & 0x0Fu], acc4[3]);
                                            }
                                            if (half == 1) {
                                                vlut_flush_4cols_i16_to_f32_256<B>(acc4, &d0_ptr[r], d1, &sum_f32[col_off + r]);
                                            } else {
                                                for (int c = 0; c < 4; ++c) {
                                                    for (int m = 0; m < R256; ++m) vlut_store_lut_chunk256(acc_i16[col_off + r + c] + m * 16, acc4[c][m]);
                                                }
                                            }
                                        }
                                    }
                                    for (; r < span; ++r) {
                                        const uint64_t w = w_ptr[r];
                                        __m256i acc[R256];
                                        for (int m = 0; m < R256; ++m) acc[m] = vlut_load_lut_chunk256(acc_i16[col_off + r] + m * 16);
                                        for (int p = 0; p < 8; ++p) {
                                            const uint8_t idx = (uint8_t) ((w >> (4 * (p0 + p))) & 0x0Fu);
                                            vlut_acc_unsigned_vec256<B>(&lut8[p][idx], acc);
                                        }
                                        if (half == 1) {
                                            vlut_flush_i16_col_to_f32_256<B>(acc, vlut_fp16_to_fp32(d0_ptr[r]), d1, sum_f32[col_off + r]);
                                        } else {
                                            for (int m = 0; m < R256; ++m) vlut_store_lut_chunk256(acc_i16[col_off + r] + m * 16, acc[m]);
                                        }
                                    }
#else
                                    for (int r = 0; r < span; ++r) {
                                        const uint64_t w = w_ptr[r];
#if WUKONG_VLUT_SIMD
                                        __m128i acc[vlut_vec_traits<B>::regs];
                                        for (int m = 0; m < vlut_vec_traits<B>::regs; ++m) acc[m] = vlut_load_lut_chunk<B>(acc_i16[col_off + r] + m * 8);
                                        for (int p = 0; p < 8; ++p) {
                                            const uint8_t idx = (uint8_t) ((w >> (4 * (p0 + p))) & 0x0Fu);
                                            vlut_acc_unsigned_vec<B>(&lut8[p][idx], acc);
                                        }
                                        if (half == 1) {
                                            vlut_flush_i16_col_to_f32<B>(acc, vlut_fp16_to_fp32(d0_ptr[r]), d1, sum_f32[col_off + r]);
                                        } else {
                                            for (int m = 0; m < vlut_vec_traits<B>::regs; ++m) vlut_store_lut_chunk<B>(acc_i16[col_off + r] + m * 8, acc[m]);
                                        }
#else
                                        for (int p = 0; p < 8; ++p) {
                                            const uint8_t idx = (uint8_t) ((w >> (4 * (p0 + p))) & 0x0Fu);
                                            for (int m = 0; m < m_eff; ++m) acc_i16[col_off + r][m] += lut8[p][idx].v[m];
                                        }
                                        if (half == 1) {
                                            const float d0 = vlut_fp16_to_fp32(d0_ptr[r]);
                                            for (int m = 0; m < m_eff; ++m) sum_f32[col_off + r][m] += d0 * d1[m] * (float) acc_i16[col_off + r][m];
                                        }
#endif
                                    }
#endif
                                    col_off += span;
                                }
                            }
                        }
                        }
                    }
                }
            }
            vlut_store_tile_dst<B>(&sum_f32[0][0], col_cnt, m_eff, dst, dst_stride, m_base, col_base);
        }
    }
}

// ============================================================================
// Direct Consumption of Existing M=1 X16 Layouts (C14_X16, C27_X16, C16_X16)
// ============================================================================

static inline void vlut_x16_unpack_c14_ptq1_row(
    const block_ptq1_0_c14x16 * bx, int r, uint8_t c[44], uint8_t s[44]) {
    for (int o = 0; o < 5; ++o) {
        const block_c14_oct & oct = bx->octs[o];
        for (int p = 0; p < 4; ++p) {
            const uint8_t b = oct.nib[p][r];
            c[o * 8 + p * 2 + 0] = (uint8_t) (b & 0x0Fu);
            c[o * 8 + p * 2 + 1] = (uint8_t) (b >> 4);
        }
        const uint8_t sg = oct.sgn[r];
        for (int k = 0; k < 8; ++k) s[o * 8 + k] = (uint8_t) ((sg >> k) & 1u);
    }
    const block_c14_tail4 & t4 = bx->tail4;
    c[40] = (uint8_t) (t4.nib[0][r] & 0x0Fu);
    c[41] = (uint8_t) (t4.nib[0][r] >> 4);
    c[42] = (uint8_t) (t4.nib[1][r] & 0x0Fu);
    c[43] = (uint8_t) (t4.nib[1][r] >> 4);
    const uint8_t tsg = t4.sgn[r];
    for (int k = 0; k < 4; ++k) s[40 + k] = (uint8_t) ((tsg >> k) & 1u);
}

static inline void vlut_x16_unpack_c14_tq_row(
    const block_tq1_0_c14x16 * bx, int r, uint8_t c[86], uint8_t s[86]) {
    for (int o = 0; o < 10; ++o) {
        const block_c14_oct & oct = bx->octs[o];
        for (int p = 0; p < 4; ++p) {
            const uint8_t b = oct.nib[p][r];
            c[o * 8 + p * 2 + 0] = (uint8_t) (b & 0x0Fu);
            c[o * 8 + p * 2 + 1] = (uint8_t) (b >> 4);
        }
        const uint8_t sg = oct.sgn[r];
        for (int k = 0; k < 8; ++k) s[o * 8 + k] = (uint8_t) ((sg >> k) & 1u);
    }
    const block_c14_tail6 & t6 = bx->tail6;
    for (int p = 0; p < 3; ++p) {
        const uint8_t b = t6.nib[p][r];
        c[80 + p * 2 + 0] = (uint8_t) (b & 0x0Fu);
        c[80 + p * 2 + 1] = (uint8_t) (b >> 4);
    }
    const uint8_t tsg = t6.sgn[r];
    for (int k = 0; k < 6; ++k) s[80 + k] = (uint8_t) ((tsg >> k) & 1u);
}

static inline void vlut_x16_unpack_c14_ptq1_sb(
    const block_ptq1_0_c14x16 * bx, int r, int sb, uint8_t c11[11], uint8_t s11[11]) {
    if (sb == 0) {
        const block_c14_oct & o0 = bx->octs[0];
        const block_c14_oct & o1 = bx->octs[1];
        for (int p = 0; p < 4; ++p) {
            const uint8_t b = o0.nib[p][r];
            c11[p * 2 + 0] = (uint8_t) (b & 0x0Fu);
            c11[p * 2 + 1] = (uint8_t) (b >> 4);
        }
        const uint8_t b0 = o1.nib[0][r];
        c11[8]  = (uint8_t) (b0 & 0x0Fu);
        c11[9]  = (uint8_t) (b0 >> 4);
        c11[10] = (uint8_t) (o1.nib[1][r] & 0x0Fu);
        const uint8_t sg0 = o0.sgn[r];
        const uint8_t sg1 = o1.sgn[r];
        for (int k = 0; k < 8; ++k) s11[k] = (uint8_t) ((sg0 >> k) & 1u);
        s11[8]  = (uint8_t) (sg1 & 1u);
        s11[9]  = (uint8_t) ((sg1 >> 1) & 1u);
        s11[10] = (uint8_t) ((sg1 >> 2) & 1u);
    } else if (sb == 1) {
        const block_c14_oct & o1 = bx->octs[1];
        const block_c14_oct & o2 = bx->octs[2];
        c11[0] = (uint8_t) (o1.nib[1][r] >> 4);
        c11[1] = (uint8_t) (o1.nib[2][r] & 0x0Fu);
        c11[2] = (uint8_t) (o1.nib[2][r] >> 4);
        c11[3] = (uint8_t) (o1.nib[3][r] & 0x0Fu);
        c11[4] = (uint8_t) (o1.nib[3][r] >> 4);
        for (int p = 0; p < 3; ++p) {
            const uint8_t b = o2.nib[p][r];
            c11[5 + p * 2 + 0] = (uint8_t) (b & 0x0Fu);
            c11[5 + p * 2 + 1] = (uint8_t) (b >> 4);
        }
        const uint8_t sg1 = o1.sgn[r];
        const uint8_t sg2 = o2.sgn[r];
        for (int k = 0; k < 5; ++k) s11[k]     = (uint8_t) ((sg1 >> (3 + k)) & 1u);
        for (int k = 0; k < 6; ++k) s11[5 + k] = (uint8_t) ((sg2 >> k) & 1u);
    } else if (sb == 2) {
        const block_c14_oct & o2 = bx->octs[2];
        const block_c14_oct & o3 = bx->octs[3];
        const block_c14_oct & o4 = bx->octs[4];
        c11[0] = (uint8_t) (o2.nib[3][r] & 0x0Fu);
        c11[1] = (uint8_t) (o2.nib[3][r] >> 4);
        for (int p = 0; p < 4; ++p) {
            const uint8_t b = o3.nib[p][r];
            c11[2 + p * 2 + 0] = (uint8_t) (b & 0x0Fu);
            c11[2 + p * 2 + 1] = (uint8_t) (b >> 4);
        }
        c11[10] = (uint8_t) (o4.nib[0][r] & 0x0Fu);
        const uint8_t sg2 = o2.sgn[r];
        const uint8_t sg3 = o3.sgn[r];
        const uint8_t sg4 = o4.sgn[r];
        s11[0]  = (uint8_t) ((sg2 >> 6) & 1u);
        s11[1]  = (uint8_t) ((sg2 >> 7) & 1u);
        for (int k = 0; k < 8; ++k) s11[2 + k] = (uint8_t) ((sg3 >> k) & 1u);
        s11[10] = (uint8_t) (sg4 & 1u);
    } else {
        const block_c14_oct & o4   = bx->octs[4];
        const block_c14_tail4 & t4 = bx->tail4;
        c11[0] = (uint8_t) (o4.nib[0][r] >> 4);
        for (int p = 1; p < 4; ++p) {
            const uint8_t b = o4.nib[p][r];
            c11[(p - 1) * 2 + 1] = (uint8_t) (b & 0x0Fu);
            c11[(p - 1) * 2 + 2] = (uint8_t) (b >> 4);
        }
        c11[7]  = (uint8_t) (t4.nib[0][r] & 0x0Fu);
        c11[8]  = (uint8_t) (t4.nib[0][r] >> 4);
        c11[9]  = (uint8_t) (t4.nib[1][r] & 0x0Fu);
        c11[10] = (uint8_t) (t4.nib[1][r] >> 4);
        const uint8_t sg4 = o4.sgn[r];
        const uint8_t tsg = t4.sgn[r];
        for (int k = 0; k < 7; ++k) s11[k]     = (uint8_t) ((sg4 >> (1 + k)) & 1u);
        for (int k = 0; k < 4; ++k) s11[7 + k] = (uint8_t) ((tsg >> k) & 1u);
    }
}

static inline void vlut_x16_unpack_c27_oct_row(const uint8_t planes[5][16], int r, uint8_t out[8]) {
    const uint64_t v =
        ((uint64_t) planes[0][r]) |
        ((uint64_t) planes[1][r] << 8) |
        ((uint64_t) planes[2][r] << 16) |
        ((uint64_t) planes[3][r] << 24) |
        ((uint64_t) planes[4][r] << 32);
    for (int k = 0; k < 8; ++k) out[k] = (uint8_t) ((v >> (5 * k)) & 0x1Fu);
}

static inline void vlut_x16_unpack_c27_ptq1_row(const block_ptq1_0_c27x16 * bx, int r, uint8_t idx[44]) {
    for (int o = 0; o < 5; ++o) vlut_x16_unpack_c27_oct_row(bx->octs[o], r, idx + o * 8);
    const uint32_t v =
        ((uint32_t) bx->tail4[0][r]) |
        ((uint32_t) bx->tail4[1][r] << 8) |
        ((uint32_t) bx->tail4[2][r] << 16);
    for (int k = 0; k < 4; ++k) idx[40 + k] = (uint8_t) ((v >> (5 * k)) & 0x1Fu);
}

static inline void vlut_x16_unpack_c27_tq_row(const block_tq1_0_c27x16 * bx, int r, uint8_t idx[86]) {
    for (int o = 0; o < 10; ++o) vlut_x16_unpack_c27_oct_row(bx->octs[o], r, idx + o * 8);
    const uint32_t v =
        ((uint32_t) bx->tail6[0][r]) |
        ((uint32_t) bx->tail6[1][r] << 8) |
        ((uint32_t) bx->tail6[2][r] << 16) |
        ((uint32_t) bx->tail6[3][r] << 24);
    for (int k = 0; k < 6; ++k) idx[80 + k] = (uint8_t) ((v >> (5 * k)) & 0x1Fu);
}

#if WUKONG_VLUT_AVX2
template <int B>
static inline __m256i vlut_pack_lut14_lh_avx2(const vlut_vec<B> lut_entries[14], int m) {
    alignas(16) uint8_t lo[16] = {};
    alignas(16) uint8_t hi[16] = {};
    for (int e = 0; e < 14; ++e) {
        const uint16_t u = (uint16_t) lut_entries[e].v[m];
        lo[e] = (uint8_t) (u & 0xFFu);
        hi[e] = (uint8_t) (u >> 8);
    }
    return vlut_set_m128i(_mm_load_si128((const __m128i *) hi), _mm_load_si128((const __m128i *) lo));
}

template <int B>
static inline void vlut_pack_lut27_lh_avx2(const vlut_vec<B> lut_entries[27], int m, __m256i * outA, __m256i * outB) {
    alignas(16) uint8_t loA[16] = {}, hiA[16] = {}, loB[16] = {}, hiB[16] = {};
    for (int e = 0; e < 16; ++e) {
        const uint16_t u = (uint16_t) lut_entries[e].v[m];
        loA[e] = (uint8_t) (u & 0xFFu);
        hiA[e] = (uint8_t) (u >> 8);
    }
    for (int e = 16; e < 27; ++e) {
        const uint16_t u = (uint16_t) lut_entries[e].v[m];
        loB[e - 16] = (uint8_t) (u & 0xFFu);
        hiB[e - 16] = (uint8_t) (u >> 8);
    }
    *outA = vlut_set_m128i(_mm_load_si128((const __m128i *) hiA), _mm_load_si128((const __m128i *) loA));
    *outB = vlut_set_m128i(_mm_load_si128((const __m128i *) hiB), _mm_load_si128((const __m128i *) loB));
}

template <int B>
static inline void vlut_pack_lut16_pair_avx2(
    const vlut_vec<B> lut_e[16], const vlut_vec<B> lut_o[16], int m, __m256i * out_lo, __m256i * out_hi) {
    alignas(16) uint8_t lo_e[16], hi_e[16], lo_o[16], hi_o[16];
    for (int e = 0; e < 16; ++e) {
        const uint16_t ue = (uint16_t) lut_e[e].v[m];
        const uint16_t uo = (uint16_t) lut_o[e].v[m];
        lo_e[e] = (uint8_t) (ue & 0xFFu);
        hi_e[e] = (uint8_t) (ue >> 8);
        lo_o[e] = (uint8_t) (uo & 0xFFu);
        hi_o[e] = (uint8_t) (uo >> 8);
    }
    *out_lo = vlut_set_m128i(_mm_load_si128((const __m128i *) lo_o), _mm_load_si128((const __m128i *) lo_e));
    *out_hi = vlut_set_m128i(_mm_load_si128((const __m128i *) hi_o), _mm_load_si128((const __m128i *) hi_e));
}

static inline __m256i vlut_lookup16_c14_avx2(__m256i lut_lh, __m128i idx16) {
    const __m256i lh  = _mm256_shuffle_epi8(lut_lh, vlut_bcast_si128(idx16));
    const __m128i lo8 = _mm256_castsi256_si128(lh);
    const __m128i hi8 = _mm256_extracti128_si256(lh, 1);
    return vlut_set_m128i(_mm_unpackhi_epi8(lo8, hi8), _mm_unpacklo_epi8(lo8, hi8));
}

static inline __m256i vlut_lookup16_c27_avx2(__m256i lutA, __m256i lutB, __m128i idx16) {
    const __m256i idx256 = vlut_bcast_si128(idx16);
    const __m256i resA   = _mm256_shuffle_epi8(lutA, idx256);
    const __m256i resB   = _mm256_shuffle_epi8(lutB, idx256);
    const __m256i res    = _mm256_blendv_epi8(resA, resB, _mm256_slli_epi16(idx256, 3));
    const __m128i lo8    = _mm256_castsi256_si128(res);
    const __m128i hi8    = _mm256_extracti128_si256(res, 1);
    return vlut_set_m128i(_mm_unpackhi_epi8(lo8, hi8), _mm_unpacklo_epi8(lo8, hi8));
}

template <enum wukong_vlut_sign_mode SignMode>
static inline void vlut_acc16_c14_avx2(
    __m256i v16, __m256i neg_mask, __m256i ones16, __m256i * acc, __m256i * pop_acc) {
    if constexpr (SignMode == WUKONG_VLUT_SIGN_XOR) {
        *acc     = _mm256_add_epi16(*acc, _mm256_xor_si256(v16, neg_mask));
        *pop_acc = _mm256_sub_epi16(*pop_acc, neg_mask);
    } else if constexpr (SignMode == WUKONG_VLUT_SIGN_VPSIGNW) {
        *acc = _mm256_add_epi16(*acc, _mm256_sign_epi16(v16, _mm256_or_si256(neg_mask, ones16)));
    } else {
        *acc = _mm256_blendv_epi8(_mm256_add_epi16(*acc, v16), _mm256_sub_epi16(*acc, v16), neg_mask);
    }
}

template <int B>
static inline void vlut_flush_16cols_m_avx2(
    __m256i acc16, const ggml_half * d0_ptr, float d1_m, int m, float sum_f32[][B]) {
    const __m256 vd1 = _mm256_set1_ps(d1_m);
    const __m256 s0  = _mm256_mul_ps(vlut_fp16x8_to_fp32(d0_ptr + 0), vd1);
    const __m256 s1  = _mm256_mul_ps(vlut_fp16x8_to_fp32(d0_ptr + 8), vd1);
    const __m256 f0  = _mm256_mul_ps(s0, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16))));
    const __m256 f1  = _mm256_mul_ps(s1, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16, 1))));
    alignas(32) float tmp[16];
    _mm256_store_ps(tmp + 0, f0);
    _mm256_store_ps(tmp + 8, f1);
    for (int r = 0; r < 16; ++r) {
        sum_f32[r][m] += tmp[r];
    }
}

static inline void vlut_x16_unpack_c27_oct_16cols(const uint8_t planes[5][16], __m128i out[8]) {
    const __m128i p0  = _mm_loadu_si128((const __m128i *) planes[0]);
    const __m128i p1  = _mm_loadu_si128((const __m128i *) planes[1]);
    const __m128i p2  = _mm_loadu_si128((const __m128i *) planes[2]);
    const __m128i p3  = _mm_loadu_si128((const __m128i *) planes[3]);
    const __m128i p4  = _mm_loadu_si128((const __m128i *) planes[4]);
    const __m128i m1f = _mm_set1_epi8(0x1F);
    out[0] = _mm_and_si128(p0, m1f);
    out[1] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(p0, 5), _mm_set1_epi8(0x07)),
                          _mm_and_si128(_mm_slli_epi16(p1, 3), _mm_set1_epi8(0x18)));
    out[2] = _mm_and_si128(_mm_srli_epi16(p1, 2), m1f);
    out[3] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(p1, 7), _mm_set1_epi8(0x01)),
                          _mm_and_si128(_mm_slli_epi16(p2, 1), _mm_set1_epi8(0x1E)));
    out[4] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(p2, 4), _mm_set1_epi8(0x0F)),
                          _mm_and_si128(_mm_slli_epi16(p3, 4), _mm_set1_epi8(0x10)));
    out[5] = _mm_and_si128(_mm_srli_epi16(p3, 1), m1f);
    out[6] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(p3, 6), _mm_set1_epi8(0x03)),
                          _mm_and_si128(_mm_slli_epi16(p4, 2), _mm_set1_epi8(0x1C)));
    out[7] = _mm_and_si128(_mm_srli_epi16(p4, 3), m1f);
}

static inline void vlut_x16_unpack_c27_tail4_16cols(const uint8_t planes[3][16], __m128i out[4]) {
    const __m128i p0  = _mm_loadu_si128((const __m128i *) planes[0]);
    const __m128i p1  = _mm_loadu_si128((const __m128i *) planes[1]);
    const __m128i p2  = _mm_loadu_si128((const __m128i *) planes[2]);
    const __m128i m1f = _mm_set1_epi8(0x1F);
    out[0] = _mm_and_si128(p0, m1f);
    out[1] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(p0, 5), _mm_set1_epi8(0x07)),
                          _mm_and_si128(_mm_slli_epi16(p1, 3), _mm_set1_epi8(0x18)));
    out[2] = _mm_and_si128(_mm_srli_epi16(p1, 2), m1f);
    out[3] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(p1, 7), _mm_set1_epi8(0x01)),
                          _mm_and_si128(_mm_slli_epi16(p2, 1), _mm_set1_epi8(0x1E)));
}

static inline void vlut_x16_unpack_c27_tail6_16cols(const uint8_t planes[4][16], __m128i out[6]) {
    const __m128i p0  = _mm_loadu_si128((const __m128i *) planes[0]);
    const __m128i p1  = _mm_loadu_si128((const __m128i *) planes[1]);
    const __m128i p2  = _mm_loadu_si128((const __m128i *) planes[2]);
    const __m128i p3  = _mm_loadu_si128((const __m128i *) planes[3]);
    const __m128i m1f = _mm_set1_epi8(0x1F);
    out[0] = _mm_and_si128(p0, m1f);
    out[1] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(p0, 5), _mm_set1_epi8(0x07)),
                          _mm_and_si128(_mm_slli_epi16(p1, 3), _mm_set1_epi8(0x18)));
    out[2] = _mm_and_si128(_mm_srli_epi16(p1, 2), m1f);
    out[3] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(p1, 7), _mm_set1_epi8(0x01)),
                          _mm_and_si128(_mm_slli_epi16(p2, 1), _mm_set1_epi8(0x1E)));
    out[4] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(p2, 4), _mm_set1_epi8(0x0F)),
                          _mm_and_si128(_mm_slli_epi16(p3, 4), _mm_set1_epi8(0x10)));
    out[5] = _mm_and_si128(_mm_srli_epi16(p3, 1), m1f);
}

static inline void vlut_x16_unpack_c14_ptq1_sb_16cols(
    const block_ptq1_0_c14x16 * bx, int sb, __m128i c16[11], __m256i neg16[11]) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    auto nib_lo = [&](const uint8_t * p) { return _mm_and_si128(_mm_loadu_si128((const __m128i *) p), m0f); };
    auto nib_hi = [&](const uint8_t * p) { return _mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i *) p), 4), m0f); };
    auto sgn_mask = [](__m256i s16, int bit) {
        return _mm256_srai_epi16(_mm256_slli_epi16(s16, 15 - bit), 15);
    };
    if (sb == 0) {
        const block_c14_oct & o0 = bx->octs[0];
        const block_c14_oct & o1 = bx->octs[1];
        for (int p = 0; p < 4; ++p) {
            const __m128i b = _mm_loadu_si128((const __m128i *) o0.nib[p]);
            c16[p * 2 + 0] = _mm_and_si128(b, m0f);
            c16[p * 2 + 1] = _mm_and_si128(_mm_srli_epi16(b, 4), m0f);
        }
        const __m128i b0 = _mm_loadu_si128((const __m128i *) o1.nib[0]);
        c16[8]  = _mm_and_si128(b0, m0f);
        c16[9]  = _mm_and_si128(_mm_srli_epi16(b0, 4), m0f);
        c16[10] = nib_lo(o1.nib[1]);
        const __m256i sg0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) o0.sgn));
        const __m256i sg1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) o1.sgn));
        for (int k = 0; k < 8; ++k) neg16[k] = sgn_mask(sg0, k);
        neg16[ 8] = sgn_mask(sg1, 0);
        neg16[ 9] = sgn_mask(sg1, 1);
        neg16[10] = sgn_mask(sg1, 2);
    } else if (sb == 1) {
        const block_c14_oct & o1 = bx->octs[1];
        const block_c14_oct & o2 = bx->octs[2];
        c16[0] = nib_hi(o1.nib[1]);
        for (int p = 2; p < 4; ++p) {
            const __m128i b = _mm_loadu_si128((const __m128i *) o1.nib[p]);
            c16[(p - 2) * 2 + 1] = _mm_and_si128(b, m0f);
            c16[(p - 2) * 2 + 2] = _mm_and_si128(_mm_srli_epi16(b, 4), m0f);
        }
        for (int p = 0; p < 3; ++p) {
            const __m128i b = _mm_loadu_si128((const __m128i *) o2.nib[p]);
            c16[5 + p * 2 + 0] = _mm_and_si128(b, m0f);
            c16[5 + p * 2 + 1] = _mm_and_si128(_mm_srli_epi16(b, 4), m0f);
        }
        const __m256i sg1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) o1.sgn));
        const __m256i sg2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) o2.sgn));
        for (int k = 0; k < 5; ++k) neg16[k]     = sgn_mask(sg1, 3 + k);
        for (int k = 0; k < 6; ++k) neg16[5 + k] = sgn_mask(sg2, k);
    } else if (sb == 2) {
        const block_c14_oct & o2 = bx->octs[2];
        const block_c14_oct & o3 = bx->octs[3];
        const block_c14_oct & o4 = bx->octs[4];
        const __m128i b2 = _mm_loadu_si128((const __m128i *) o2.nib[3]);
        c16[0] = _mm_and_si128(b2, m0f);
        c16[1] = _mm_and_si128(_mm_srli_epi16(b2, 4), m0f);
        for (int p = 0; p < 4; ++p) {
            const __m128i b = _mm_loadu_si128((const __m128i *) o3.nib[p]);
            c16[2 + p * 2 + 0] = _mm_and_si128(b, m0f);
            c16[2 + p * 2 + 1] = _mm_and_si128(_mm_srli_epi16(b, 4), m0f);
        }
        c16[10] = nib_lo(o4.nib[0]);
        const __m256i sg2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) o2.sgn));
        const __m256i sg3 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) o3.sgn));
        const __m256i sg4 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) o4.sgn));
        neg16[0] = sgn_mask(sg2, 6);
        neg16[1] = sgn_mask(sg2, 7);
        for (int k = 0; k < 8; ++k) neg16[2 + k] = sgn_mask(sg3, k);
        neg16[10] = sgn_mask(sg4, 0);
    } else {
        const block_c14_oct & o4   = bx->octs[4];
        const block_c14_tail4 & t4 = bx->tail4;
        c16[0] = nib_hi(o4.nib[0]);
        for (int p = 1; p < 4; ++p) {
            const __m128i b = _mm_loadu_si128((const __m128i *) o4.nib[p]);
            c16[(p - 1) * 2 + 1] = _mm_and_si128(b, m0f);
            c16[(p - 1) * 2 + 2] = _mm_and_si128(_mm_srli_epi16(b, 4), m0f);
        }
        const __m128i tb0 = _mm_loadu_si128((const __m128i *) t4.nib[0]);
        const __m128i tb1 = _mm_loadu_si128((const __m128i *) t4.nib[1]);
        c16[7]  = _mm_and_si128(tb0, m0f);
        c16[8]  = _mm_and_si128(_mm_srli_epi16(tb0, 4), m0f);
        c16[9]  = _mm_and_si128(tb1, m0f);
        c16[10] = _mm_and_si128(_mm_srli_epi16(tb1, 4), m0f);
        const __m256i sg4 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) o4.sgn));
        const __m256i tsg = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) t4.sgn));
        for (int k = 0; k < 7; ++k) neg16[k]     = sgn_mask(sg4, 1 + k);
        for (int k = 0; k < 4; ++k) neg16[7 + k] = sgn_mask(tsg, k);
    }
}
#endif // WUKONG_VLUT_AVX2

template <int B, enum wukong_vlut_encoding Enc, enum wukong_vlut_sign_mode SignMode>
static void vlut_gemm_x16(
    enum ggml_type src_type, int64_t k_cols, enum wukong_vlut_act_type act_type,
    float * dst, size_t dst_stride,
    const void * vx, const void * vy_act,
    int64_t m_rows, int64_t col_start, int64_t col_end) {
    const int qk = vlut_qk_for_type(src_type);
    const int64_t nb = k_cols / qk;
    const int qk_act = (act_type == WUKONG_VLUT_ACT_Q8_K) ? QK_K : QK8_0;
    const int64_t n_act_blk = k_cols / qk_act;
    const size_t  act_blk_bytes = vlut_act_block_bytes(act_type, B);
    const int64_t n_m_tiles = (m_rows + B - 1) / B;

    constexpr int NC_TILE_MAX = (B <= 16) ? 256 : 128;
    alignas(64) float sum_f32[NC_TILE_MAX][B];

    for (int64_t t = 0; t < n_m_tiles; ++t) {
        const int64_t m_base = t * B;
        const int m_eff = (int) std::min<int64_t>(B, m_rows - m_base);
        const char * act_tile = vlut_act_tile_ptr(vy_act, t, n_act_blk, act_blk_bytes);

        for (int64_t col_base = col_start; col_base < col_end; col_base += NC_TILE_MAX) {
            const int col_cnt = (int) std::min<int64_t>(NC_TILE_MAX, col_end - col_base);
            std::memset(sum_f32, 0, (size_t) col_cnt * B * sizeof(float));

            for (int64_t b = 0; b < nb; ++b) {
                if (src_type == GGML_TYPE_PTQ1_0 && (Enc == WUKONG_VLUT_ENC_C14_X16 || Enc == WUKONG_VLUT_ENC_C27_X16)) {
                    const char * ab_base = act_tile + (size_t) (b * 4) * act_blk_bytes;
                    // Build 44 triplet LUTs in chunks of 11 (one 32-weight Q8_0 sub-block at a time -> fits in L1D!)
                    for (int sb = 0; sb < 4; ++sb) {
                        const char *  ab_ptr = ab_base + (size_t) sb * act_blk_bytes;
                        const float * d1 = (const float *) ab_ptr;
                        const int8_t * qs = (const int8_t *) (ab_ptr + sizeof(float) * B);

                        if constexpr (Enc == WUKONG_VLUT_ENC_C14_X16) {
                            alignas(64) vlut_vec<B> lut11[11][14];
                            for (int k = 0; k < 10; ++k) {
                                vlut_build_c14_triplet<B>(qs + (k * 3 + 0) * B, qs + (k * 3 + 1) * B, qs + (k * 3 + 2) * B, lut11[k]);
                            }
                            vlut_build_c14_triplet<B>(qs + 30 * B, qs + 31 * B, nullptr, lut11[10]);

#if WUKONG_VLUT_AVX2
                            if constexpr (B < 16) {
                                __m256i lut_lh[8][11];
                                for (int m = 0; m < m_eff; ++m) {
                                    for (int k = 0; k < 11; ++k) {
                                        lut_lh[m][k] = vlut_pack_lut14_lh_avx2<B>(lut11[k], m);
                                    }
                                }
                                const __m256i ones16 = _mm256_set1_epi16(1);
                                for (int col = 0; col < col_cnt; col += 16) {
                                    const block_ptq1_0_c14x16 * bx = (const block_ptq1_0_c14x16 *) vx + (size_t) ((col_base + col) / 16) * nb + b;
                                    __m128i c16[11];
                                    __m256i neg16[11];
                                    vlut_x16_unpack_c14_ptq1_sb_16cols(bx, sb, c16, neg16);
                                    for (int m = 0; m < m_eff; ++m) {
                                        __m256i acc16 = _mm256_setzero_si256();
                                        __m256i pop16 = _mm256_setzero_si256();
                                        for (int k = 0; k < 11; ++k) {
                                            const __m256i v16 = vlut_lookup16_c14_avx2(lut_lh[m][k], c16[k]);
                                            vlut_acc16_c14_avx2<SignMode>(v16, neg16[k], ones16, &acc16, &pop16);
                                        }
                                        if constexpr (SignMode == WUKONG_VLUT_SIGN_XOR) {
                                            acc16 = _mm256_add_epi16(acc16, pop16);
                                        }
                                        vlut_flush_16cols_m_avx2<B>(acc16, bx->d, d1[m], m, &sum_f32[col]);
                                    }
                                }
                                continue;
                            }
#endif
                            for (int col = 0; col < col_cnt; col += 16) {
                                const block_ptq1_0_c14x16 * bx = (const block_ptq1_0_c14x16 *) vx + (size_t) ((col_base + col) / 16) * nb + b;
#if WUKONG_VLUT_AVX2
                                if constexpr (B >= 16) {
                                    constexpr int R256 = vlut_vec256_traits<B>::regs;
                                    for (int r = 0; r < 16; r += 4) {
                                        __m256i acc4[4][R256];
                                        for (int c = 0; c < 4; ++c) for (int m = 0; m < R256; ++m) acc4[c][m] = _mm256_setzero_si256();
                                        for (int c = 0; c < 4; ++c) {
                                            uint8_t c11[11], s11[11];
                                            vlut_x16_unpack_c14_ptq1_sb(bx, r + c, sb, c11, s11);
                                            uint32_t pop = 0;
                                            for (int k = 0; k < 11; ++k) {
                                                pop += s11[k];
                                                vlut_acc_signed_vec256<B, SignMode>(&lut11[k][c11[k]], s11[k], acc4[c]);
                                            }
                                            if constexpr (SignMode == WUKONG_VLUT_SIGN_XOR) {
                                                const __m256i vpop = _mm256_set1_epi16((int16_t) pop);
                                                for (int m = 0; m < R256; ++m) acc4[c][m] = _mm256_add_epi16(acc4[c][m], vpop);
                                            }
                                        }
                                        vlut_flush_4cols_i16_to_f32_256<B>(acc4, &bx->d[r], d1, &sum_f32[col + r]);
                                    }
                                    continue;
                                }
#endif
                                for (int r = 0; r < 16; ++r) {
                                    uint8_t c11[11], s11[11];
                                    vlut_x16_unpack_c14_ptq1_sb(bx, r, sb, c11, s11);
                                    const float d0 = vlut_fp16_to_fp32(bx->d[r]);
#if WUKONG_VLUT_SIMD
                                    __m128i acc[vlut_vec_traits<B>::regs];
                                    for (int m = 0; m < vlut_vec_traits<B>::regs; ++m) acc[m] = _mm_setzero_si128();
                                    uint32_t pop = 0;
                                    for (int k = 0; k < 11; ++k) {
                                        const uint8_t ck = c11[k];
                                        const uint8_t sk = s11[k];
                                        pop += sk;
                                        vlut_acc_signed_vec<B, SignMode>(&lut11[k][ck], sk, acc);
                                    }
                                    if constexpr (SignMode == WUKONG_VLUT_SIGN_XOR) {
                                        const __m128i vpop = _mm_set1_epi16((int16_t) pop);
                                        for (int m = 0; m < vlut_vec_traits<B>::regs; ++m) acc[m] = _mm_add_epi16(acc[m], vpop);
                                    }
                                    vlut_flush_i16_col_to_f32<B>(acc, d0, d1, sum_f32[col + r]);
#else
                                    int16_t acc[B] = {};
                                    for (int k = 0; k < 11; ++k) {
                                        const uint8_t ck = c11[k];
                                        const bool neg = s11[k] != 0;
                                        for (int m = 0; m < m_eff; ++m) {
                                            const int16_t v = lut11[k][ck].v[m];
                                            acc[m] = (int16_t) (acc[m] + (neg ? -v : v));
                                        }
                                    }
                                    for (int m = 0; m < m_eff; ++m) sum_f32[col + r][m] += d0 * d1[m] * (float) acc[m];
#endif
                                }
                            }
                        } else { // C27_X16
                            alignas(64) vlut_vec<B> lut11[11][27];
                            for (int k = 0; k < 10; ++k) {
                                vlut_build_c27_triplet<B>(qs + (k * 3 + 0) * B, qs + (k * 3 + 1) * B, qs + (k * 3 + 2) * B, lut11[k]);
                            }
                            vlut_build_c27_triplet<B>(qs + 30 * B, qs + 31 * B, nullptr, lut11[10]);

#if WUKONG_VLUT_AVX2
                            if constexpr (B < 16) {
                                __m256i lutA[8][11], lutB[8][11];
                                for (int m = 0; m < m_eff; ++m) {
                                    for (int k = 0; k < 11; ++k) {
                                        vlut_pack_lut27_lh_avx2<B>(lut11[k], m, &lutA[m][k], &lutB[m][k]);
                                    }
                                }
                                for (int col = 0; col < col_cnt; col += 16) {
                                    const block_ptq1_0_c27x16 * bx = (const block_ptq1_0_c27x16 *) vx + (size_t) ((col_base + col) / 16) * nb + b;
                                    __m128i idx44[44];
                                    for (int o = 0; o < 5; ++o) vlut_x16_unpack_c27_oct_16cols(bx->octs[o], idx44 + o * 8);
                                    vlut_x16_unpack_c27_tail4_16cols(bx->tail4, idx44 + 40);
                                    for (int m = 0; m < m_eff; ++m) {
                                        __m256i acc16 = _mm256_setzero_si256();
                                        for (int k = 0; k < 11; ++k) {
                                            acc16 = _mm256_add_epi16(acc16, vlut_lookup16_c27_avx2(lutA[m][k], lutB[m][k], idx44[sb * 11 + k]));
                                        }
                                        vlut_flush_16cols_m_avx2<B>(acc16, bx->d, d1[m], m, &sum_f32[col]);
                                    }
                                }
                                continue;
                            }
#endif
                            for (int col = 0; col < col_cnt; col += 16) {
                                const block_ptq1_0_c27x16 * bx = (const block_ptq1_0_c27x16 *) vx + (size_t) ((col_base + col) / 16) * nb + b;
#if WUKONG_VLUT_AVX2
                                if constexpr (B >= 16) {
                                    constexpr int R256 = vlut_vec256_traits<B>::regs;
                                    for (int r = 0; r < 16; r += 4) {
                                        __m256i acc4[4][R256];
                                        for (int c = 0; c < 4; ++c) for (int m = 0; m < R256; ++m) acc4[c][m] = _mm256_setzero_si256();
                                        for (int c = 0; c < 4; ++c) {
                                            uint8_t idx44[44];
                                            vlut_x16_unpack_c27_ptq1_row(bx, r + c, idx44);
                                            for (int k = 0; k < 11; ++k) {
                                                vlut_acc_unsigned_vec256<B>(&lut11[k][idx44[sb * 11 + k]], acc4[c]);
                                            }
                                        }
                                        vlut_flush_4cols_i16_to_f32_256<B>(acc4, &bx->d[r], d1, &sum_f32[col + r]);
                                    }
                                    continue;
                                }
#endif
                                for (int r = 0; r < 16; ++r) {
                                    uint8_t idx44[44];
                                    vlut_x16_unpack_c27_ptq1_row(bx, r, idx44);
                                    const float d0 = vlut_fp16_to_fp32(bx->d[r]);
#if WUKONG_VLUT_SIMD
                                    __m128i acc[vlut_vec_traits<B>::regs];
                                    for (int m = 0; m < vlut_vec_traits<B>::regs; ++m) acc[m] = _mm_setzero_si128();
                                    for (int k = 0; k < 11; ++k) {
                                        vlut_acc_unsigned_vec<B>(&lut11[k][idx44[sb * 11 + k]], acc);
                                    }
                                    vlut_flush_i16_col_to_f32<B>(acc, d0, d1, sum_f32[col + r]);
#else
                                    int16_t acc[B] = {};
                                    for (int k = 0; k < 11; ++k) {
                                        const uint8_t ix = idx44[sb * 11 + k];
                                        for (int m = 0; m < m_eff; ++m) acc[m] = (int16_t) (acc[m] + lut11[k][ix].v[m]);
                                    }
                                    for (int m = 0; m < m_eff; ++m) sum_f32[col + r][m] += d0 * d1[m] * (float) acc[m];
#endif
                                }
                            }
                        }
                    }
                } else if ((src_type == GGML_TYPE_TQ1_0 || src_type == GGML_TYPE_TQ2_0) &&
                           (Enc == WUKONG_VLUT_ENC_C14_X16 || Enc == WUKONG_VLUT_ENC_C27_X16)) {
                    const char *  ab_ptr = act_tile + (size_t) b * act_blk_bytes;
                    const float * d1 = (const float *) ab_ptr;
                    const int8_t * qs = (const int8_t *) (ab_ptr + sizeof(float) * B);

                    // Split 86 triplets into 8 chunks of <= 11 triplets so LUT stays < 10 KiB in L1D!
                    // Note chunk_id * 11 triplets -> weight triplet [k0 .. k1-1], flush per half (43 triplets) into int32 or per chunk into sum_f32!
                    alignas(64) int16_t acc_i16[NC_TILE_MAX][B];
                    for (int half = 0; half < 2; ++half) {
                        std::memset(acc_i16, 0, (size_t) col_cnt * B * sizeof(int16_t));
                        const int chunk_start = (half == 0) ? 0 : 4;
                        const int chunk_end   = (half == 0) ? 4 : 8;
                        for (int ch = chunk_start; ch < chunk_end; ++ch) {
                            const int k0 = ch * 11;
                            const int nk = std::min(11, 86 - k0);
                            if constexpr (Enc == WUKONG_VLUT_ENC_C14_X16) {
                                alignas(64) vlut_vec<B> lut11[11][14];
                                for (int k = 0; k < nk; ++k) {
                                    const int tk = k0 + k;
                                    if (tk < 85) {
                                        vlut_build_c14_triplet<B>(qs + (tk * 3 + 0) * B, qs + (tk * 3 + 1) * B, qs + (tk * 3 + 2) * B, lut11[k]);
                                    } else {
                                        alignas(64) int8_t zero_y[B] = {};
                                        vlut_build_c14_triplet<B>(qs + 255 * B, zero_y, nullptr, lut11[k]);
                                    }
                                }
#if WUKONG_VLUT_AVX2
                                if constexpr (B < 16) {
                                    __m256i lut_lh[8][11];
                                    for (int m = 0; m < m_eff; ++m) {
                                        for (int k = 0; k < nk; ++k) {
                                            lut_lh[m][k] = vlut_pack_lut14_lh_avx2<B>(lut11[k], m);
                                        }
                                    }
                                    const __m256i ones16 = _mm256_set1_epi16(1);
                                    const __m128i m0f    = _mm_set1_epi8(0x0F);
                                    for (int col = 0; col < col_cnt; col += 16) {
                                        const block_tq1_0_c14x16 * bx = (const block_tq1_0_c14x16 *) vx + (size_t) ((col_base + col) / 16) * nb + b;
                                        __m128i c16[11];
                                        __m256i neg16[11];
                                        for (int k = 0; k < nk; ++k) {
                                            const int tk = k0 + k;
                                            if (tk < 80) {
                                                const int o = tk >> 3, in_o = tk & 7, p = in_o >> 1;
                                                const __m128i nib = _mm_loadu_si128((const __m128i *) bx->octs[o].nib[p]);
                                                c16[k] = (in_o & 1) ? _mm_and_si128(_mm_srli_epi16(nib, 4), m0f) : _mm_and_si128(nib, m0f);
                                                const __m256i sg = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) bx->octs[o].sgn));
                                                neg16[k] = _mm256_srai_epi16(_mm256_slli_epi16(sg, 15 - in_o), 15);
                                            } else {
                                                const int in_t = tk - 80, p = in_t >> 1;
                                                const __m128i nib = _mm_loadu_si128((const __m128i *) bx->tail6.nib[p]);
                                                c16[k] = (in_t & 1) ? _mm_and_si128(_mm_srli_epi16(nib, 4), m0f) : _mm_and_si128(nib, m0f);
                                                const __m256i sg = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) bx->tail6.sgn));
                                                neg16[k] = _mm256_srai_epi16(_mm256_slli_epi16(sg, 15 - in_t), 15);
                                            }
                                        }
                                        for (int m = 0; m < m_eff; ++m) {
                                            __m256i acc16 = _mm256_setr_epi16(
                                                acc_i16[col +  0][m], acc_i16[col +  1][m], acc_i16[col +  2][m], acc_i16[col +  3][m],
                                                acc_i16[col +  4][m], acc_i16[col +  5][m], acc_i16[col +  6][m], acc_i16[col +  7][m],
                                                acc_i16[col +  8][m], acc_i16[col +  9][m], acc_i16[col + 10][m], acc_i16[col + 11][m],
                                                acc_i16[col + 12][m], acc_i16[col + 13][m], acc_i16[col + 14][m], acc_i16[col + 15][m]);
                                            __m256i pop16 = _mm256_setzero_si256();
                                            for (int k = 0; k < nk; ++k) {
                                                const __m256i v16 = vlut_lookup16_c14_avx2(lut_lh[m][k], c16[k]);
                                                vlut_acc16_c14_avx2<SignMode>(v16, neg16[k], ones16, &acc16, &pop16);
                                            }
                                            if constexpr (SignMode == WUKONG_VLUT_SIGN_XOR) {
                                                acc16 = _mm256_add_epi16(acc16, pop16);
                                            }
                                            if (ch == chunk_end - 1) {
                                                vlut_flush_16cols_m_avx2<B>(acc16, bx->d, d1[m], m, &sum_f32[col]);
                                            } else {
                                                alignas(32) int16_t tmp16[16];
                                                _mm256_store_si256((__m256i *) tmp16, acc16);
                                                for (int r = 0; r < 16; ++r) acc_i16[col + r][m] = tmp16[r];
                                            }
                                        }
                                    }
                                    continue;
                                }
#endif
                                for (int col = 0; col < col_cnt; col += 16) {
                                    const block_tq1_0_c14x16 * bx = (const block_tq1_0_c14x16 *) vx + (size_t) ((col_base + col) / 16) * nb + b;
#if WUKONG_VLUT_AVX2
                                    if constexpr (B >= 16) {
                                        constexpr int R256 = vlut_vec256_traits<B>::regs;
                                        for (int r = 0; r < 16; ++r) {
                                            uint8_t c86[86], s86[86];
                                            vlut_x16_unpack_c14_tq_row(bx, r, c86, s86);
                                            __m256i acc[R256];
                                            for (int m = 0; m < R256; ++m) acc[m] = vlut_load_lut_chunk256(acc_i16[col + r] + m * 16);
                                            uint32_t pop = 0;
                                            for (int k = 0; k < nk; ++k) {
                                                const uint8_t ck = c86[k0 + k];
                                                const uint8_t sk = s86[k0 + k];
                                                pop += sk;
                                                vlut_acc_signed_vec256<B, SignMode>(&lut11[k][ck], sk, acc);
                                            }
                                            if constexpr (SignMode == WUKONG_VLUT_SIGN_XOR) {
                                                const __m256i vpop = _mm256_set1_epi16((int16_t) pop);
                                                for (int m = 0; m < R256; ++m) acc[m] = _mm256_add_epi16(acc[m], vpop);
                                            }
                                            if (ch == chunk_end - 1) {
                                                vlut_flush_i16_col_to_f32_256<B>(acc, vlut_fp16_to_fp32(bx->d[r]), d1, sum_f32[col + r]);
                                            } else {
                                                for (int m = 0; m < R256; ++m) vlut_store_lut_chunk256(acc_i16[col + r] + m * 16, acc[m]);
                                            }
                                        }
                                        continue;
                                    }
#endif
                                    for (int r = 0; r < 16; ++r) {
                                        uint8_t c86[86], s86[86];
                                        vlut_x16_unpack_c14_tq_row(bx, r, c86, s86);
#if WUKONG_VLUT_SIMD
                                        __m128i acc[vlut_vec_traits<B>::regs];
                                        for (int m = 0; m < vlut_vec_traits<B>::regs; ++m) acc[m] = vlut_load_lut_chunk<B>(acc_i16[col + r] + m * 8);
                                        uint32_t pop = 0;
                                        for (int k = 0; k < nk; ++k) {
                                            const uint8_t ck = c86[k0 + k];
                                            const uint8_t sk = s86[k0 + k];
                                            pop += sk;
                                            vlut_acc_signed_vec<B, SignMode>(&lut11[k][ck], sk, acc);
                                        }
                                        if constexpr (SignMode == WUKONG_VLUT_SIGN_XOR) {
                                            const __m128i vpop = _mm_set1_epi16((int16_t) pop);
                                            for (int m = 0; m < vlut_vec_traits<B>::regs; ++m) acc[m] = _mm_add_epi16(acc[m], vpop);
                                        }
                                        if (ch == chunk_end - 1) {
                                            vlut_flush_i16_col_to_f32<B>(acc, vlut_fp16_to_fp32(bx->d[r]), d1, sum_f32[col + r]);
                                        } else {
                                            for (int m = 0; m < vlut_vec_traits<B>::regs; ++m) vlut_store_lut_chunk<B>(acc_i16[col + r] + m * 8, acc[m]);
                                        }
#else
                                        for (int k = 0; k < nk; ++k) {
                                            const uint8_t ck = c86[k0 + k];
                                            const bool neg = s86[k0 + k] != 0;
                                            for (int m = 0; m < m_eff; ++m) {
                                                const int16_t v = lut11[k][ck].v[m];
                                                acc_i16[col + r][m] = (int16_t) (acc_i16[col + r][m] + (neg ? -v : v));
                                            }
                                        }
                                        if (ch == chunk_end - 1) {
                                            const float d0 = vlut_fp16_to_fp32(bx->d[r]);
                                            for (int m = 0; m < m_eff; ++m) sum_f32[col + r][m] += d0 * d1[m] * (float) acc_i16[col + r][m];
                                        }
#endif
                                    }
                                }
                            } else { // C27_X16 TQ
                                constexpr int STEP_K = (B >= 16) ? 6 : 11;
                                (void) STEP_K;
                                // Build 6 triplets at a time if B >= 16, or 11 if B == 8
                                alignas(64) vlut_vec<B> lut11[11][27];
                                for (int k = 0; k < nk; ++k) {
                                    const int tk = k0 + k;
                                    if (tk < 85) {
                                        vlut_build_c27_triplet<B>(qs + (tk * 3 + 0) * B, qs + (tk * 3 + 1) * B, qs + (tk * 3 + 2) * B, lut11[k]);
                                    } else {
                                        alignas(64) int8_t zero_y[B] = {};
                                        vlut_build_c27_triplet<B>(qs + 255 * B, zero_y, nullptr, lut11[k]);
                                    }
                                }
#if WUKONG_VLUT_AVX2
                                if constexpr (B < 16) {
                                    __m256i lutA[8][11], lutB[8][11];
                                    for (int m = 0; m < m_eff; ++m) {
                                        for (int k = 0; k < nk; ++k) {
                                            vlut_pack_lut27_lh_avx2<B>(lut11[k], m, &lutA[m][k], &lutB[m][k]);
                                        }
                                    }
                                    for (int col = 0; col < col_cnt; col += 16) {
                                        const block_tq1_0_c27x16 * bx = (const block_tq1_0_c27x16 *) vx + (size_t) ((col_base + col) / 16) * nb + b;
                                        __m128i idx86_16[86];
                                        const int o_first = k0 / 8;
                                        const int o_last  = std::min(9, (k0 + nk - 1) / 8);
                                        for (int o = o_first; o <= o_last; ++o) {
                                            vlut_x16_unpack_c27_oct_16cols(bx->octs[o], idx86_16 + o * 8);
                                        }
                                        if (k0 + nk > 80) {
                                            vlut_x16_unpack_c27_tail6_16cols(bx->tail6, idx86_16 + 80);
                                        }
                                        for (int m = 0; m < m_eff; ++m) {
                                            __m256i acc16 = _mm256_setr_epi16(
                                                acc_i16[col +  0][m], acc_i16[col +  1][m], acc_i16[col +  2][m], acc_i16[col +  3][m],
                                                acc_i16[col +  4][m], acc_i16[col +  5][m], acc_i16[col +  6][m], acc_i16[col +  7][m],
                                                acc_i16[col +  8][m], acc_i16[col +  9][m], acc_i16[col + 10][m], acc_i16[col + 11][m],
                                                acc_i16[col + 12][m], acc_i16[col + 13][m], acc_i16[col + 14][m], acc_i16[col + 15][m]);
                                            for (int k = 0; k < nk; ++k) {
                                                acc16 = _mm256_add_epi16(acc16, vlut_lookup16_c27_avx2(lutA[m][k], lutB[m][k], idx86_16[k0 + k]));
                                            }
                                            if (ch == chunk_end - 1) {
                                                vlut_flush_16cols_m_avx2<B>(acc16, bx->d, d1[m], m, &sum_f32[col]);
                                            } else {
                                                alignas(32) int16_t tmp16[16];
                                                _mm256_store_si256((__m256i *) tmp16, acc16);
                                                for (int r = 0; r < 16; ++r) acc_i16[col + r][m] = tmp16[r];
                                            }
                                        }
                                    }
                                    continue;
                                }
#endif
                                for (int col = 0; col < col_cnt; col += 16) {
                                    const block_tq1_0_c27x16 * bx = (const block_tq1_0_c27x16 *) vx + (size_t) ((col_base + col) / 16) * nb + b;
#if WUKONG_VLUT_AVX2
                                    if constexpr (B >= 16) {
                                        constexpr int R256 = vlut_vec256_traits<B>::regs;
                                        for (int r = 0; r < 16; ++r) {
                                            uint8_t idx86[86];
                                            vlut_x16_unpack_c27_tq_row(bx, r, idx86);
                                            __m256i acc[R256];
                                            for (int m = 0; m < R256; ++m) acc[m] = vlut_load_lut_chunk256(acc_i16[col + r] + m * 16);
                                            for (int k = 0; k < nk; ++k) {
                                                vlut_acc_unsigned_vec256<B>(&lut11[k][idx86[k0 + k]], acc);
                                            }
                                            if (ch == chunk_end - 1) {
                                                vlut_flush_i16_col_to_f32_256<B>(acc, vlut_fp16_to_fp32(bx->d[r]), d1, sum_f32[col + r]);
                                            } else {
                                                for (int m = 0; m < R256; ++m) vlut_store_lut_chunk256(acc_i16[col + r] + m * 16, acc[m]);
                                            }
                                        }
                                        continue;
                                    }
#endif
                                    for (int r = 0; r < 16; ++r) {
                                        uint8_t idx86[86];
                                        vlut_x16_unpack_c27_tq_row(bx, r, idx86);
#if WUKONG_VLUT_SIMD
                                        __m128i acc[vlut_vec_traits<B>::regs];
                                        for (int m = 0; m < vlut_vec_traits<B>::regs; ++m) acc[m] = vlut_load_lut_chunk<B>(acc_i16[col + r] + m * 8);
                                        for (int k = 0; k < nk; ++k) {
                                            vlut_acc_unsigned_vec<B>(&lut11[k][idx86[k0 + k]], acc);
                                        }
                                        if (ch == chunk_end - 1) {
                                            vlut_flush_i16_col_to_f32<B>(acc, vlut_fp16_to_fp32(bx->d[r]), d1, sum_f32[col + r]);
                                        } else {
                                            for (int m = 0; m < vlut_vec_traits<B>::regs; ++m) vlut_store_lut_chunk<B>(acc_i16[col + r] + m * 8, acc[m]);
                                        }
#else
                                        for (int k = 0; k < nk; ++k) {
                                            const uint8_t ix = idx86[k0 + k];
                                            for (int m = 0; m < m_eff; ++m) acc_i16[col + r][m] += lut11[k][ix].v[m];
                                        }
                                        if (ch == chunk_end - 1) {
                                            const float d0 = vlut_fp16_to_fp32(bx->d[r]);
                                            for (int m = 0; m < m_eff; ++m) sum_f32[col + r][m] += d0 * d1[m] * (float) acc_i16[col + r][m];
                                        }
#endif
                                    }
                                }
                            }
                        }
                    }
                } else if (Enc == WUKONG_VLUT_ENC_C16_X16 && (src_type == GGML_TYPE_PQ2_0 || src_type == GGML_TYPE_Q2_0 || src_type == GGML_TYPE_TQ2_0)) {
                    const int n_sb = qk / 32;
                    for (int sb = 0; sb < n_sb; ++sb) {
                        const int64_t k_abs   = b * qk + sb * 32;
                        const int64_t act_bk  = k_abs / qk_act;
                        const int     act_off = (int) (k_abs % qk_act);
                        const char *  ab_ptr  = act_tile + (size_t) act_bk * act_blk_bytes;
                        const float * d1      = (const float *) ab_ptr;
                        const int8_t * qs     = (const int8_t *) (ab_ptr + sizeof(float) * B) + (size_t) act_off * B;
                        alignas(64) vlut_vec<B> lut16[16][16];
                        for (int p = 0; p < 16; ++p) {
                            vlut_build_c16_pair<B>(qs + (p * 2 + 0) * B, qs + (p * 2 + 1) * B, lut16[p]);
                        }
#if WUKONG_VLUT_AVX2
                        if constexpr (B < 16) {
                            if (m_eff <= 2) {
                                __m256i lut_lo[2][8], lut_hi[2][8];
                                for (int m = 0; m < m_eff; ++m) {
                                    for (int p = 0; p < 8; ++p) {
                                        vlut_pack_lut16_pair_avx2<B>(lut16[p * 2 + 0], lut16[p * 2 + 1], m, &lut_lo[m][p], &lut_hi[m][p]);
                                    }
                                }
                                const __m128i m0f = _mm_set1_epi8(0x0F);
                                for (int col = 0; col < col_cnt; col += 16) {
                                    const ggml_half * d0_ptr = nullptr;
                                    const uint8_t * qs_ptr   = nullptr;
                                    if (src_type == GGML_TYPE_PQ2_0) {
                                        const block_pq2_0_c16x16 * bx = (const block_pq2_0_c16x16 *) vx + (size_t) ((col_base + col) / 16) * nb + b;
                                        d0_ptr = bx->d;
                                        qs_ptr = &bx->qs[sb * 8][0];
                                    } else if (src_type == GGML_TYPE_Q2_0) {
                                        const block_q2_0_c16x16 * bx = (const block_q2_0_c16x16 *) vx + (size_t) ((col_base + col) / 16) * nb + b;
                                        d0_ptr = bx->d;
                                        qs_ptr = &bx->qs[sb * 8][0];
                                    } else {
                                        const block_tq2_0_c16x16 * bx = (const block_tq2_0_c16x16 *) vx + (size_t) ((col_base + col) / 16) * nb + b;
                                        d0_ptr = bx->d;
                                        qs_ptr = &bx->qs[sb * 8][0];
                                    }
                                    __m256i idx256[8];
                                    for (int p = 0; p < 8; ++p) {
                                        const __m128i raw = _mm_loadu_si128((const __m128i *) (qs_ptr + p * 16));
                                        idx256[p] = vlut_set_m128i(
                                            _mm_and_si128(_mm_srli_epi16(raw, 4), m0f),
                                            _mm_and_si128(raw, m0f));
                                    }
                                    for (int m = 0; m < m_eff; ++m) {
                                        __m256i acc_0_7  = _mm256_setzero_si256();
                                        __m256i acc_8_15 = _mm256_setzero_si256();
                                        for (int p = 0; p < 8; ++p) {
                                            const __m256i vlo = _mm256_shuffle_epi8(lut_lo[m][p], idx256[p]);
                                            const __m256i vhi = _mm256_shuffle_epi8(lut_hi[m][p], idx256[p]);
                                            acc_0_7  = _mm256_add_epi16(acc_0_7,  _mm256_unpacklo_epi8(vlo, vhi));
                                            acc_8_15 = _mm256_add_epi16(acc_8_15, _mm256_unpackhi_epi8(vlo, vhi));
                                        }
                                        const __m128i s_0_7  = _mm_add_epi16(_mm256_castsi256_si128(acc_0_7),  _mm256_extracti128_si256(acc_0_7, 1));
                                        const __m128i s_8_15 = _mm_add_epi16(_mm256_castsi256_si128(acc_8_15), _mm256_extracti128_si256(acc_8_15, 1));
                                        vlut_flush_16cols_m_avx2<B>(vlut_set_m128i(s_8_15, s_0_7), d0_ptr, d1[m], m, &sum_f32[col]);
                                    }
                                }
                                continue;
                            }
                        }
#endif
                        for (int col = 0; col < col_cnt; col += 16) {
                            const ggml_half * d0_ptr = nullptr;
                            const uint8_t * qs_ptr   = nullptr;
                            if (src_type == GGML_TYPE_PQ2_0) {
                                const block_pq2_0_c16x16 * bx = (const block_pq2_0_c16x16 *) vx + (size_t) ((col_base + col) / 16) * nb + b;
                                d0_ptr = bx->d;
                                qs_ptr = &bx->qs[sb * 8][0];
                            } else if (src_type == GGML_TYPE_Q2_0) {
                                const block_q2_0_c16x16 * bx = (const block_q2_0_c16x16 *) vx + (size_t) ((col_base + col) / 16) * nb + b;
                                d0_ptr = bx->d;
                                qs_ptr = &bx->qs[sb * 8][0];
                            } else {
                                const block_tq2_0_c16x16 * bx = (const block_tq2_0_c16x16 *) vx + (size_t) ((col_base + col) / 16) * nb + b;
                                d0_ptr = bx->d;
                                qs_ptr = &bx->qs[sb * 8][0];
                            }
#if WUKONG_VLUT_AVX2
                            if constexpr (B >= 16) {
                                constexpr int R256 = vlut_vec256_traits<B>::regs;
                                for (int r = 0; r < 16; r += 4) {
                                    __m256i acc4[4][R256];
                                    for (int c = 0; c < 4; ++c) for (int m = 0; m < R256; ++m) acc4[c][m] = _mm256_setzero_si256();
                                    for (int p = 0; p < 8; ++p) {
                                        const uint8_t b0 = qs_ptr[p * 16 + r + 0];
                                        const uint8_t b1 = qs_ptr[p * 16 + r + 1];
                                        const uint8_t b2 = qs_ptr[p * 16 + r + 2];
                                        const uint8_t b3 = qs_ptr[p * 16 + r + 3];
                                        vlut_acc_unsigned_vec256<B>(&lut16[p * 2 + 0][b0 & 0x0Fu], acc4[0]);
                                        vlut_acc_unsigned_vec256<B>(&lut16[p * 2 + 1][b0 >> 4],    acc4[0]);
                                        vlut_acc_unsigned_vec256<B>(&lut16[p * 2 + 0][b1 & 0x0Fu], acc4[1]);
                                        vlut_acc_unsigned_vec256<B>(&lut16[p * 2 + 1][b1 >> 4],    acc4[1]);
                                        vlut_acc_unsigned_vec256<B>(&lut16[p * 2 + 0][b2 & 0x0Fu], acc4[2]);
                                        vlut_acc_unsigned_vec256<B>(&lut16[p * 2 + 1][b2 >> 4],    acc4[2]);
                                        vlut_acc_unsigned_vec256<B>(&lut16[p * 2 + 0][b3 & 0x0Fu], acc4[3]);
                                        vlut_acc_unsigned_vec256<B>(&lut16[p * 2 + 1][b3 >> 4],    acc4[3]);
                                    }
                                    vlut_flush_4cols_i16_to_f32_256<B>(acc4, &d0_ptr[r], d1, &sum_f32[col + r]);
                                }
                                continue;
                            }
#endif
#if WUKONG_VLUT_SIMD
                            for (int r = 0; r < 16; r += 4) {
                                constexpr int R = vlut_vec_traits<B>::regs;
                                __m128i acc4[4][R];
                                for (int c = 0; c < 4; ++c) for (int m = 0; m < R; ++m) acc4[c][m] = _mm_setzero_si128();
                                for (int p = 0; p < 8; ++p) {
                                    const uint8_t b0 = qs_ptr[p * 16 + r + 0];
                                    const uint8_t b1 = qs_ptr[p * 16 + r + 1];
                                    const uint8_t b2 = qs_ptr[p * 16 + r + 2];
                                    const uint8_t b3 = qs_ptr[p * 16 + r + 3];
                                    vlut_acc_unsigned_vec<B>(&lut16[p * 2 + 0][b0 & 0x0Fu], acc4[0]);
                                    vlut_acc_unsigned_vec<B>(&lut16[p * 2 + 1][b0 >> 4],    acc4[0]);
                                    vlut_acc_unsigned_vec<B>(&lut16[p * 2 + 0][b1 & 0x0Fu], acc4[1]);
                                    vlut_acc_unsigned_vec<B>(&lut16[p * 2 + 1][b1 >> 4],    acc4[1]);
                                    vlut_acc_unsigned_vec<B>(&lut16[p * 2 + 0][b2 & 0x0Fu], acc4[2]);
                                    vlut_acc_unsigned_vec<B>(&lut16[p * 2 + 1][b2 >> 4],    acc4[2]);
                                    vlut_acc_unsigned_vec<B>(&lut16[p * 2 + 0][b3 & 0x0Fu], acc4[3]);
                                    vlut_acc_unsigned_vec<B>(&lut16[p * 2 + 1][b3 >> 4],    acc4[3]);
                                }
                                vlut_flush_4cols_i16_to_f32<B>(acc4, &d0_ptr[r], d1, &sum_f32[col + r]);
                            }
#else
                            for (int r = 0; r < 16; ++r) {
                                const float d0 = vlut_fp16_to_fp32(d0_ptr[r]);
                                int16_t acc[B] = {};
                                for (int p = 0; p < 8; ++p) {
                                    const uint8_t byte = qs_ptr[p * 16 + r];
                                    const uint8_t n0 = byte & 0x0Fu;
                                    const uint8_t n1 = byte >> 4;
                                    for (int m = 0; m < m_eff; ++m) {
                                        acc[m] = (int16_t) (acc[m] + lut16[p * 2 + 0][n0].v[m] + lut16[p * 2 + 1][n1].v[m]);
                                    }
                                }
                                for (int m = 0; m < m_eff; ++m) sum_f32[col + r][m] += d0 * d1[m] * (float) acc[m];
                            }
#endif
                        }
                    }
                }
            }
            vlut_store_tile_dst<B>(&sum_f32[0][0], col_cnt, m_eff, dst, dst_stride, m_base, col_base);
        }
    }
}

// ============================================================================
// Public Dispatch Entrypoint
// ============================================================================

template <int B, enum wukong_vlut_sign_mode SignMode>
static void vlut_gemm_dispatch_enc(
    enum ggml_type src_type, enum wukong_vlut_encoding enc, enum wukong_vlut_act_type act_type,
    int64_t k_cols, float * dst, size_t dst_stride,
    const void * vx, const void * vy_act,
    int64_t m_rows, int64_t n_rows, int64_t col_start, int64_t col_end) {
    const int qk = vlut_qk_for_type(src_type);
    const int n_sb = qk / 32;
    switch (enc) {
        case WUKONG_VLUT_ENC_C14_TILED:
            vlut_gemm_tiled_sb<B, WUKONG_VLUT_ENC_C14_TILED, SignMode>(k_cols, qk, n_sb, act_type, dst, dst_stride, vx, vy_act, m_rows, n_rows, col_start, col_end);
            break;
        case WUKONG_VLUT_ENC_C27_TILED:
            vlut_gemm_tiled_sb<B, WUKONG_VLUT_ENC_C27_TILED, SignMode>(k_cols, qk, n_sb, act_type, dst, dst_stride, vx, vy_act, m_rows, n_rows, col_start, col_end);
            break;
        case WUKONG_VLUT_ENC_C41_TILED:
            vlut_gemm_tiled_sb<B, WUKONG_VLUT_ENC_C41_TILED, SignMode>(k_cols, qk, n_sb, act_type, dst, dst_stride, vx, vy_act, m_rows, n_rows, col_start, col_end);
            break;
        case WUKONG_VLUT_ENC_I4_TILED:
            vlut_gemm_tiled_sb<B, WUKONG_VLUT_ENC_I4_TILED,  SignMode>(k_cols, qk, n_sb, act_type, dst, dst_stride, vx, vy_act, m_rows, n_rows, col_start, col_end);
            break;
        case WUKONG_VLUT_ENC_C16_TILED:
            vlut_gemm_tiled_sb<B, WUKONG_VLUT_ENC_C16_TILED, SignMode>(k_cols, qk, n_sb, act_type, dst, dst_stride, vx, vy_act, m_rows, n_rows, col_start, col_end);
            break;
        case WUKONG_VLUT_ENC_C14_X16:
            vlut_gemm_x16<B, WUKONG_VLUT_ENC_C14_X16, SignMode>(src_type, k_cols, act_type, dst, dst_stride, vx, vy_act, m_rows, col_start, col_end);
            break;
        case WUKONG_VLUT_ENC_C27_X16:
            vlut_gemm_x16<B, WUKONG_VLUT_ENC_C27_X16, SignMode>(src_type, k_cols, act_type, dst, dst_stride, vx, vy_act, m_rows, col_start, col_end);
            break;
        case WUKONG_VLUT_ENC_C16_X16:
            vlut_gemm_x16<B, WUKONG_VLUT_ENC_C16_X16, SignMode>(src_type, k_cols, act_type, dst, dst_stride, vx, vy_act, m_rows, col_start, col_end);
            break;
        default:
            break;
    }
}

template <int B>
static void vlut_gemm_dispatch_sign(
    enum ggml_type src_type, enum wukong_vlut_encoding enc, enum wukong_vlut_act_type act_type,
    int64_t k_cols, float * dst, size_t dst_stride,
    const void * vx, const void * vy_act,
    int64_t m_rows, int64_t n_rows, int64_t col_start, int64_t col_end,
    enum wukong_vlut_sign_mode sign_mode) {
    if (sign_mode == WUKONG_VLUT_SIGN_VPSIGNW) {
        vlut_gemm_dispatch_enc<B, WUKONG_VLUT_SIGN_VPSIGNW>(src_type, enc, act_type, k_cols, dst, dst_stride, vx, vy_act, m_rows, n_rows, col_start, col_end);
    } else if (sign_mode == WUKONG_VLUT_SIGN_VPCMOV) {
        vlut_gemm_dispatch_enc<B, WUKONG_VLUT_SIGN_VPCMOV>(src_type, enc, act_type, k_cols, dst, dst_stride, vx, vy_act, m_rows, n_rows, col_start, col_end);
    } else {
        vlut_gemm_dispatch_enc<B, WUKONG_VLUT_SIGN_XOR>(src_type, enc, act_type, k_cols, dst, dst_stride, vx, vy_act, m_rows, n_rows, col_start, col_end);
    }
}

void wukong_vlut_gemm(
    enum ggml_type src_type, enum wukong_vlut_encoding enc, enum wukong_vlut_act_type act_type,
    int64_t k_cols, float * dst, size_t dst_stride_floats,
    const void * vx, const void * vy_act,
    int64_t m_rows, int64_t n_rows,
    int64_t col_start, int64_t col_end,
    int tile_m, enum wukong_vlut_sign_mode sign_mode) {
    if (!wukong_vlut_supports_type(src_type, enc) || !dst || !vx || !vy_act ||
        m_rows <= 0 || n_rows <= 0 || col_start >= col_end) {
        return;
    }
    const enum wukong_vlut_sign_mode eff_sign = wukong_vlut_resolve_sign_mode(sign_mode);
    if (tile_m == 4)       vlut_gemm_dispatch_sign<4> (src_type, enc, act_type, k_cols, dst, dst_stride_floats, vx, vy_act, m_rows, n_rows, col_start, col_end, eff_sign);
    else if (tile_m == 8)  vlut_gemm_dispatch_sign<8> (src_type, enc, act_type, k_cols, dst, dst_stride_floats, vx, vy_act, m_rows, n_rows, col_start, col_end, eff_sign);
    else if (tile_m == 16) vlut_gemm_dispatch_sign<16>(src_type, enc, act_type, k_cols, dst, dst_stride_floats, vx, vy_act, m_rows, n_rows, col_start, col_end, eff_sign);
    else if (tile_m == 32) vlut_gemm_dispatch_sign<32>(src_type, enc, act_type, k_cols, dst, dst_stride_floats, vx, vy_act, m_rows, n_rows, col_start, col_end, eff_sign);
    else if (tile_m == 64) vlut_gemm_dispatch_sign<64>(src_type, enc, act_type, k_cols, dst, dst_stride_floats, vx, vy_act, m_rows, n_rows, col_start, col_end, eff_sign);
}
