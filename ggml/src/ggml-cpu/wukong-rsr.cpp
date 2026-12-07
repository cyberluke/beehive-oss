#include "wukong-rsr.h"

#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "ggml-quants.h"

#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#    define _CRT_SECURE_NO_WARNINGS 1
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64) || defined(__i386__) || defined(_M_IX86)
#    define WUKONG_RSR_X86 1
#    if defined(_MSC_VER) && !defined(__clang__)
#        include <intrin.h>
#    else
#        include <x86intrin.h>
#    endif
#else
#    define WUKONG_RSR_X86 0
#endif

#if WUKONG_RSR_X86 && (defined(__SSE2__) || defined(_M_AMD64) || defined(_M_X64))
#    define WUKONG_RSR_HAVE_SSE2 1
#else
#    define WUKONG_RSR_HAVE_SSE2 0
#endif

#if WUKONG_RSR_HAVE_SSE2 && (defined(__XOP__) || (defined(_MSC_VER) && !defined(__clang__)))
#    define WUKONG_RSR_CAN_COMPILE_XOP 1
#else
#    define WUKONG_RSR_CAN_COMPILE_XOP 0
#endif

#if WUKONG_RSR_HAVE_SSE2 && (defined(__FMA4__) || (defined(_MSC_VER) && !defined(__clang__)))
#    define WUKONG_RSR_CAN_COMPILE_FMA4 1
#else
#    define WUKONG_RSR_CAN_COMPILE_FMA4 0
#endif

#if WUKONG_RSR_HAVE_SSE2 && (defined(__FMA__) || (defined(_MSC_VER) && !defined(__clang__)))
#    define WUKONG_RSR_CAN_COMPILE_FMA3 1
#else
#    define WUKONG_RSR_CAN_COMPILE_FMA3 0
#endif

#if WUKONG_RSR_HAVE_SSE2 && (defined(__SSE4_1__) || defined(__AVX__) || (defined(_MSC_VER) && !defined(__clang__)))
#    define WUKONG_RSR_CAN_COMPILE_SSE41 1
#else
#    define WUKONG_RSR_CAN_COMPILE_SSE41 0
#endif

#if defined(_MSC_VER)
#    define WR_NOINLINE __declspec(noinline)
#    define WR_ALIGN16  __declspec(align(16))
#    define WR_ALIGN64  __declspec(align(64))
#    define WR_LIKELY(x)   (x)
#    define WR_UNLIKELY(x) (x)
#else
#    define WR_NOINLINE __attribute__((noinline))
#    define WR_ALIGN16  __attribute__((aligned(16)))
#    define WR_ALIGN64  __attribute__((aligned(64)))
#    define WR_LIKELY(x)   __builtin_expect(!!(x), 1)
#    define WR_UNLIKELY(x) __builtin_expect(!!(x), 0)
#endif

namespace {

// ============================================================================
// Portable Bit Ops, Prefetch & Compact 256-byte L1D LUTs (Zero AVX2/BMI2/VNNI)
// ============================================================================

static inline void wr_prefetch_t0(const void * ptr) {
#if WUKONG_RSR_X86
    _mm_prefetch((const char *) ptr, _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 3);
#else
    (void) ptr;
#endif
}

static inline void wr_prefetch_nta(const void * ptr) {
#if WUKONG_RSR_X86
    _mm_prefetch((const char *) ptr, _MM_HINT_NTA);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 0);
#else
    (void) ptr;
#endif
}

static inline uint32_t wr_ctz_u32(uint32_t x) {
#if WUKONG_RSR_X86 && defined(__BMI__)
    return __tzcnt_u32(x);
#elif defined(__GNUC__) || defined(__clang__)
    return (uint32_t) __builtin_ctz(x);
#elif defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return (uint32_t) idx;
#else
    uint32_t c = 0;
    while ((x & 1u) == 0u) {
        x >>= 1;
        ++c;
    }
    return c;
#endif
}

static inline uint32_t wr_blsr_u32(uint32_t x) {
#if WUKONG_RSR_X86 && defined(__BMI__)
    return _blsr_u32(x);
#else
    return x & (x - 1u);
#endif
}

static inline float wr_fp16_to_fp32(ggml_half h) {
    return GGML_FP16_TO_FP32(h);
}

// 256-byte nibble coefficient LUT (fits in 4 L1D cache lines, supports all k <= 16 via 4-bit nibbles!)
WR_ALIGN64 static const float wr_nibble_coeff_lut[16][4] = {
    { 0.0f, 0.0f, 0.0f, 0.0f }, // 0x0
    { 1.0f, 0.0f, 0.0f, 0.0f }, // 0x1
    { 0.0f, 1.0f, 0.0f, 0.0f }, // 0x2
    { 1.0f, 1.0f, 0.0f, 0.0f }, // 0x3
    { 0.0f, 0.0f, 1.0f, 0.0f }, // 0x4
    { 1.0f, 0.0f, 1.0f, 0.0f }, // 0x5
    { 0.0f, 1.0f, 1.0f, 0.0f }, // 0x6
    { 1.0f, 1.0f, 1.0f, 0.0f }, // 0x7
    { 0.0f, 0.0f, 0.0f, 1.0f }, // 0x8
    { 1.0f, 0.0f, 0.0f, 1.0f }, // 0x9
    { 0.0f, 1.0f, 0.0f, 1.0f }, // 0xA
    { 1.0f, 1.0f, 0.0f, 1.0f }, // 0xB
    { 0.0f, 0.0f, 1.0f, 1.0f }, // 0xC
    { 1.0f, 0.0f, 1.0f, 1.0f }, // 0xD
    { 0.0f, 1.0f, 1.0f, 1.0f }, // 0xE
    { 1.0f, 1.0f, 1.0f, 1.0f }, // 0xF
};

#if WUKONG_RSR_CAN_COMPILE_XOP || WUKONG_RSR_CAN_COMPILE_SSE41
WR_ALIGN64 static const uint32_t wr_nibble_mask_u32[16][4] = {
    { 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u },
    { 0xFFFFFFFFu, 0x00000000u, 0x00000000u, 0x00000000u },
    { 0x00000000u, 0xFFFFFFFFu, 0x00000000u, 0x00000000u },
    { 0xFFFFFFFFu, 0xFFFFFFFFu, 0x00000000u, 0x00000000u },
    { 0x00000000u, 0x00000000u, 0xFFFFFFFFu, 0x00000000u },
    { 0xFFFFFFFFu, 0x00000000u, 0xFFFFFFFFu, 0x00000000u },
    { 0x00000000u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0x00000000u },
    { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0x00000000u },
    { 0x00000000u, 0x00000000u, 0x00000000u, 0xFFFFFFFFu },
    { 0xFFFFFFFFu, 0x00000000u, 0x00000000u, 0xFFFFFFFFu },
    { 0x00000000u, 0xFFFFFFFFu, 0x00000000u, 0xFFFFFFFFu },
    { 0xFFFFFFFFu, 0xFFFFFFFFu, 0x00000000u, 0xFFFFFFFFu },
    { 0x00000000u, 0x00000000u, 0xFFFFFFFFu, 0xFFFFFFFFu },
    { 0xFFFFFFFFu, 0x00000000u, 0xFFFFFFFFu, 0xFFFFFFFFu },
    { 0x00000000u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
    { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
};
#endif

// ============================================================================
// GGML Block Size & Lossless Weight Decoders
// ============================================================================

static int wr_ggml_block_k(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_PTQ1_0: return QK_PTQ1_0; // 128
        case GGML_TYPE_TQ1_0:  return QK_K;      // 256
        case GGML_TYPE_TQ2_0:  return QK_K;      // 256
        case GGML_TYPE_PQ2_0:  return QK_PQ2_0;  // 128
        case GGML_TYPE_Q2_0:   return QK2_0;     // 64
        default:               return 0;
    }
}

static void wr_decode_ptq1_0_block(const block_ptq1_0 * blk, int8_t * out_w, float * out_d) {
    static const uint8_t pow3[6]   = { 1, 3, 9, 27, 81, 243 };
    static const size_t  stages[3] = { 32, 16, 8 };

    *out_d = wr_fp16_to_fp32(blk->d);
    size_t out = 0;
    size_t j   = 0;
    for (size_t s = 0; s < 3; ++s) {
        const size_t c = stages[s];
        for (; j + c <= sizeof(blk->qs); j += c) {
            for (size_t n = 0; n < 5; ++n) {
                for (size_t m = 0; m < c; ++m) {
                    const uint8_t q  = (uint8_t) (blk->qs[j + m] * pow3[n]);
                    const int16_t xi = (int16_t) (((uint16_t) q * 3u) >> 8);
                    out_w[out++]     = (int8_t) (xi - 1);
                }
            }
        }
    }
    for (size_t n = 0; n < 4; ++n) {
        for (size_t h = 0; h < sizeof(blk->qh); ++h) {
            const uint8_t q  = (uint8_t) (blk->qh[h] * pow3[n]);
            const int16_t xi = (int16_t) (((uint16_t) q * 3u) >> 8);
            out_w[out++]     = (int8_t) (xi - 1);
        }
    }
}

static void wr_decode_tq1_0_block(const block_tq1_0 * blk, int8_t * out_w, float * out_d) {
    static const uint8_t pow3[6] = { 1, 3, 9, 27, 81, 243 };

    *out_d = wr_fp16_to_fp32(blk->d);
    size_t out = 0;
    for (size_t j = 0; j < sizeof(blk->qs) - sizeof(blk->qs) % 32; j += 32) {
        for (size_t n = 0; n < 5; ++n) {
            for (size_t m = 0; m < 32; ++m) {
                const uint8_t q  = (uint8_t) (blk->qs[j + m] * pow3[n]);
                const int16_t xi = (int16_t) (((uint16_t) q * 3u) >> 8);
                out_w[out++]     = (int8_t) (xi - 1);
            }
        }
    }
    for (size_t j = sizeof(blk->qs) - sizeof(blk->qs) % 32; j < sizeof(blk->qs); j += 16) {
        for (size_t n = 0; n < 5; ++n) {
            for (size_t m = 0; m < 16; ++m) {
                const uint8_t q  = (uint8_t) (blk->qs[j + m] * pow3[n]);
                const int16_t xi = (int16_t) (((uint16_t) q * 3u) >> 8);
                out_w[out++]     = (int8_t) (xi - 1);
            }
        }
    }
    for (size_t n = 0; n < 4; ++n) {
        for (size_t h = 0; h < sizeof(blk->qh); ++h) {
            const uint8_t q  = (uint8_t) (blk->qh[h] * pow3[n]);
            const int16_t xi = (int16_t) (((uint16_t) q * 3u) >> 8);
            out_w[out++]     = (int8_t) (xi - 1);
        }
    }
}

static void wr_decode_tq2_0_block(const block_tq2_0 * blk, int8_t * out_w, float * out_d) {
    *out_d = wr_fp16_to_fp32(blk->d);
#if WUKONG_RSR_CAN_COMPILE_XOP
    if (ggml_cpu_has_xop()) {
        // XOP VPPERM + VPSHLB unpack: 32 bytes -> 4 x 32 trits (128 trits per 32-byte chunk)
        const __m128i id_ctrl = _mm_set_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        const __m128i mask3   = _mm_set1_epi8(0x03);
        const __m128i bias    = _mm_set1_epi8(1);
        size_t out = 0;
        for (size_t j = 0; j < sizeof(blk->qs); j += 32) {
            const __m128i q0 = _mm_loadu_si128((const __m128i *) (blk->qs + j + 0));
            const __m128i q1 = _mm_loadu_si128((const __m128i *) (blk->qs + j + 16));
            for (int l = 0; l < 4; ++l) {
                const __m128i sh = _mm_set1_epi8((char) (-(l * 2)));
                const __m128i r0 = _mm_sub_epi8(_mm_and_si128(_mm_shl_epi8(_mm_perm_epi8(q0, q0, id_ctrl), sh), mask3), bias);
                const __m128i r1 = _mm_sub_epi8(_mm_and_si128(_mm_shl_epi8(_mm_perm_epi8(q1, q1, id_ctrl), sh), mask3), bias);
                _mm_storeu_si128((__m128i *) (out_w + out + 0),  r0);
                _mm_storeu_si128((__m128i *) (out_w + out + 16), r1);
                out += 32;
            }
        }
        return;
    }
#endif
    size_t out = 0;
    for (size_t j = 0; j < sizeof(blk->qs); j += 32) {
        for (size_t l = 0; l < 4; ++l) {
            for (size_t m = 0; m < 32; ++m) {
                const int8_t q = (int8_t) ((blk->qs[j + m] >> (l * 2)) & 3u);
                out_w[out++]   = (int8_t) (q - 1);
            }
        }
    }
}

static void wr_decode_pq2_0_block(const block_pq2_0 * blk, int8_t * out_w, float * out_d) {
    *out_d = wr_fp16_to_fp32(blk->d);
#if WUKONG_RSR_CAN_COMPILE_XOP
    if (ggml_cpu_has_xop()) {
        // XOP VPSHUFB + VPSHLB vectorized 2-bit unpack: 4 bytes -> 16 int8 elements per XMM
        const __m128i shuf_idx = _mm_set_epi8(
            3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
        const __m128i shifts   = _mm_set_epi8(
            -6, -4, -2, 0, -6, -4, -2, 0, -6, -4, -2, 0, -6, -4, -2, 0);
        const __m128i mask3    = _mm_set1_epi8(0x03);
        const __m128i bias     = _mm_set1_epi8(1);
        for (int b = 0; b < 32; b += 4) {
            const uint32_t raw4 = *(const uint32_t *) (blk->qs + b);
            const __m128i v     = _mm_cvtsi32_si128((int) raw4);
            const __m128i dup   = _mm_shuffle_epi8(v, shuf_idx);
            const __m128i sh    = _mm_shl_epi8(dup, shifts);
            const __m128i q     = _mm_and_si128(sh, mask3);
            const __m128i res   = _mm_sub_epi8(q, bias);
            _mm_storeu_si128((__m128i *) (out_w + b * 4), res);
        }
        return;
    }
#endif
    for (int j = 0; j < QK_PQ2_0; ++j) {
        const uint8_t q = (uint8_t) ((blk->qs[j / 4] >> ((j % 4) * 2)) & 0x03u);
        out_w[j]        = (int8_t) ((int) q - 1);
    }
}

static void wr_decode_q2_0_block(const block_q2_0 * blk, int8_t * out_w, float * out_d) {
    *out_d = wr_fp16_to_fp32(blk->d);
#if WUKONG_RSR_CAN_COMPILE_XOP
    if (ggml_cpu_has_xop()) {
        const __m128i shuf_idx = _mm_set_epi8(
            3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
        const __m128i shifts   = _mm_set_epi8(
            -6, -4, -2, 0, -6, -4, -2, 0, -6, -4, -2, 0, -6, -4, -2, 0);
        const __m128i mask3    = _mm_set1_epi8(0x03);
        const __m128i bias     = _mm_set1_epi8(1);
        for (int b = 0; b < 16; b += 4) {
            const uint32_t raw4 = *(const uint32_t *) (blk->qs + b);
            const __m128i v     = _mm_cvtsi32_si128((int) raw4);
            const __m128i dup   = _mm_shuffle_epi8(v, shuf_idx);
            const __m128i sh    = _mm_shl_epi8(dup, shifts);
            const __m128i q     = _mm_and_si128(sh, mask3);
            const __m128i res   = _mm_sub_epi8(q, bias);
            _mm_storeu_si128((__m128i *) (out_w + b * 4), res);
        }
        return;
    }
#endif
    for (int j = 0; j < QK2_0; ++j) {
        const uint8_t q = (uint8_t) ((blk->qs[j / 4] >> ((j % 4) * 2)) & 0x03u);
        out_w[j]        = (int8_t) ((int) q - 1);
    }
}

// ============================================================================
// Counting-Sort Tile Preprocessing (Binary / Split / Unified / Antipodal / RSR++)
// ============================================================================

struct wr_prep_scratch {
    std::vector<int32_t>  col_codes;
    std::vector<uint8_t>  col_pol;     // 0=pos, 1=neg (for antipodal)
    std::vector<uint16_t> col_pm;
    std::vector<uint16_t> col_nm;
    std::vector<int32_t>  counts;
    std::vector<int32_t>  counts_neg;
    std::vector<int32_t>  offsets;
    std::vector<int32_t>  offsets_neg;
    std::vector<uint16_t> bucket_pm;
    std::vector<uint16_t> bucket_nm;
};

struct wr_plane_accum {
    std::vector<uint8_t>             perms_u8;
    std::vector<uint16_t>            perms_u16;
    std::vector<wukong_rsr_group>    groups;
    std::vector<wukong_rsr_tile_meta> tiles;
    uint64_t                         total_active_cols = 0;
};

static inline void wr_push_perm(wr_plane_accum & pa, uint8_t perm_elem_bytes, size_t idx, uint16_t col) {
    if (perm_elem_bytes == 1) {
        pa.perms_u8[idx] = (uint8_t) col;
    } else {
        pa.perms_u16[idx] = col;
    }
}

static void wr_prep_binary_tile(
    const int8_t *     block_w, // [rk][tc], stride = row_stride
    int32_t            row_stride,
    int32_t            rk,
    int32_t            tc,
    int32_t            k,
    int8_t             target_val,
    uint8_t            perm_elem_bytes,
    wr_prep_scratch &  sc,
    wr_plane_accum &   pa,
    int32_t            tile_idx) {
    const int32_t num_buckets = 1 << k;
    sc.col_codes.resize((size_t) tc);
    sc.counts.assign((size_t) num_buckets, 0);
    sc.offsets.resize((size_t) num_buckets);

    int32_t active_cols = 0;
    for (int32_t j = 0; j < tc; ++j) {
        int32_t pat = 0;
        for (int32_t r = 0; r < rk; ++r) {
            if (block_w[(size_t) r * row_stride + j] == target_val) {
                pat |= (1 << r);
            }
        }
        sc.col_codes[j] = pat;
        if (pat != 0) {
            sc.counts[pat]++;
            ++active_cols;
        }
    }

    const size_t perm_base  = (perm_elem_bytes == 1) ? pa.perms_u8.size() : pa.perms_u16.size();
    const size_t group_base = pa.groups.size();
    if (perm_elem_bytes == 1) {
        pa.perms_u8.resize(perm_base + (size_t) active_cols);
    } else {
        pa.perms_u16.resize(perm_base + (size_t) active_cols);
    }

    int32_t cum = 0;
    sc.offsets[0] = 0;
    for (int32_t b = 1; b < num_buckets; ++b) {
        sc.offsets[b] = cum;
        cum += sc.counts[b];
    }

    for (int32_t j = 0; j < tc; ++j) {
        const int32_t pat = sc.col_codes[j];
        if (pat != 0) {
            const int32_t pos = sc.offsets[pat]++;
            wr_push_perm(pa, perm_elem_bytes, perm_base + (size_t) pos, (uint16_t) j);
        }
    }

    int32_t run_end = 0;
    uint32_t n_grp  = 0;
    for (int32_t b = 1; b < num_buckets; ++b) {
        if (sc.counts[b] == 0) {
            continue;
        }
        run_end += sc.counts[b];
        wukong_rsr_group g;
        g.pos_end  = (uint16_t) run_end;
        g.neg_end  = (uint16_t) run_end;
        g.pos_mask = (uint16_t) b;
        g.neg_mask = 0;
        pa.groups.push_back(g);
        ++n_grp;
    }

    pa.tiles[tile_idx].perm_offset  = (uint32_t) perm_base;
    pa.tiles[tile_idx].group_offset = (uint32_t) group_base;
    pa.tiles[tile_idx].n_groups     = n_grp;
    pa.tiles[tile_idx].perm_len     = (uint32_t) active_cols;
    pa.total_active_cols           += (uint64_t) active_cols;
}

static void wr_prep_ternary_unified_tile(
    const int8_t *     block_w, // [rk][tc], stride = row_stride; only {-1,0,+1} encoded here (+2 handled separately if present)
    int32_t            row_stride,
    int32_t            rk,
    int32_t            tc,
    int32_t            k,
    uint8_t            perm_elem_bytes,
    wr_prep_scratch &  sc,
    wr_plane_accum &   pa,
    int32_t            tile_idx) {
    int32_t num_buckets = 1;
    for (int32_t r = 0; r < k; ++r) {
        num_buckets *= 3;
    }
    sc.col_codes.resize((size_t) tc);
    sc.col_pm.resize((size_t) tc);
    sc.col_nm.resize((size_t) tc);
    sc.counts.assign((size_t) num_buckets, 0);
    sc.offsets.resize((size_t) num_buckets);
    sc.bucket_pm.assign((size_t) num_buckets, 0);
    sc.bucket_nm.assign((size_t) num_buckets, 0);

    int32_t active_cols = 0;
    for (int32_t j = 0; j < tc; ++j) {
        int32_t  code = 0;
        uint16_t pm   = 0;
        uint16_t nm   = 0;
        for (int32_t r = 0; r < rk; ++r) {
            const int8_t w = block_w[(size_t) r * row_stride + j];
            int32_t t = 0;
            if (w == 1) {
                t = 1;
                pm |= (uint16_t) (1u << r);
            } else if (w == -1) {
                t = 2;
                nm |= (uint16_t) (1u << r);
            }
            code = code * 3 + t;
        }
        sc.col_codes[j] = code;
        sc.col_pm[j]    = pm;
        sc.col_nm[j]    = nm;
        if (code != 0) {
            if (sc.counts[code] == 0) {
                sc.bucket_pm[code] = pm;
                sc.bucket_nm[code] = nm;
            }
            sc.counts[code]++;
            ++active_cols;
        }
    }

    const size_t perm_base  = (perm_elem_bytes == 1) ? pa.perms_u8.size() : pa.perms_u16.size();
    const size_t group_base = pa.groups.size();
    if (perm_elem_bytes == 1) {
        pa.perms_u8.resize(perm_base + (size_t) active_cols);
    } else {
        pa.perms_u16.resize(perm_base + (size_t) active_cols);
    }

    int32_t cum = 0;
    sc.offsets[0] = 0;
    for (int32_t b = 1; b < num_buckets; ++b) {
        sc.offsets[b] = cum;
        cum += sc.counts[b];
    }

    for (int32_t j = 0; j < tc; ++j) {
        const int32_t code = sc.col_codes[j];
        if (code != 0) {
            const int32_t pos = sc.offsets[code]++;
            wr_push_perm(pa, perm_elem_bytes, perm_base + (size_t) pos, (uint16_t) j);
        }
    }

    int32_t run_end = 0;
    uint32_t n_grp  = 0;
    for (int32_t b = 1; b < num_buckets; ++b) {
        if (sc.counts[b] == 0) {
            continue;
        }
        run_end += sc.counts[b];
        wukong_rsr_group g;
        g.pos_end  = (uint16_t) run_end;
        g.neg_end  = (uint16_t) run_end;
        g.pos_mask = sc.bucket_pm[b];
        g.neg_mask = sc.bucket_nm[b];
        pa.groups.push_back(g);
        ++n_grp;
    }

    pa.tiles[tile_idx].perm_offset  = (uint32_t) perm_base;
    pa.tiles[tile_idx].group_offset = (uint32_t) group_base;
    pa.tiles[tile_idx].n_groups     = n_grp;
    pa.tiles[tile_idx].perm_len     = (uint32_t) active_cols;
    pa.total_active_cols           += (uint64_t) active_cols;
}

static void wr_prep_ternary_antipodal_tile(
    const int8_t *     block_w, // [rk][tc], stride = row_stride; {-1,0,+1} (+2 handled separately if present)
    int32_t            row_stride,
    int32_t            rk,
    int32_t            tc,
    int32_t            k,
    uint8_t            perm_elem_bytes,
    wr_prep_scratch &  sc,
    wr_plane_accum &   pa,
    int32_t            tile_idx) {
    int32_t pow3_k_m1 = 1;
    for (int32_t r = 1; r < k; ++r) {
        pow3_k_m1 *= 3;
    }
    const int32_t num_buckets = 2 * pow3_k_m1; // canonical codes fall in [1, 2*3^(k-1)-1]

    sc.col_codes.resize((size_t) tc);
    sc.col_pol.resize((size_t) tc);
    sc.counts.assign((size_t) num_buckets, 0);
    sc.counts_neg.assign((size_t) num_buckets, 0);
    sc.offsets.resize((size_t) num_buckets);
    sc.offsets_neg.resize((size_t) num_buckets);
    sc.bucket_pm.assign((size_t) num_buckets, 0);
    sc.bucket_nm.assign((size_t) num_buckets, 0);

    int32_t active_cols = 0;
    for (int32_t j = 0; j < tc; ++j) {
        int32_t  c_pos = 0;
        int32_t  c_neg = 0;
        uint16_t pm    = 0;
        uint16_t nm    = 0;
        for (int32_t r = 0; r < rk; ++r) {
            const int8_t w = block_w[(size_t) r * row_stride + j];
            if (w == 1) {
                c_pos = c_pos * 3 + 1;
                c_neg = c_neg * 3 + 2;
                pm |= (uint16_t) (1u << r);
            } else if (w == -1) {
                c_pos = c_pos * 3 + 2;
                c_neg = c_neg * 3 + 1;
                nm |= (uint16_t) (1u << r);
            } else {
                c_pos = c_pos * 3;
                c_neg = c_neg * 3;
            }
        }
        if (c_pos == 0) {
            sc.col_codes[j] = 0;
            sc.col_pol[j]   = 0;
            continue;
        }
        if (c_pos < c_neg) {
            sc.col_codes[j] = c_pos;
            sc.col_pol[j]   = 0; // +canon
            if (sc.counts[c_pos] + sc.counts_neg[c_pos] == 0) {
                sc.bucket_pm[c_pos] = pm;
                sc.bucket_nm[c_pos] = nm;
            }
            sc.counts[c_pos]++;
        } else {
            sc.col_codes[j] = c_neg;
            sc.col_pol[j]   = 1; // -canon
            if (sc.counts[c_neg] + sc.counts_neg[c_neg] == 0) {
                sc.bucket_pm[c_neg] = nm; // swap + and - for canonical -p
                sc.bucket_nm[c_neg] = pm;
            }
            sc.counts_neg[c_neg]++;
        }
        ++active_cols;
    }

    const size_t perm_base  = (perm_elem_bytes == 1) ? pa.perms_u8.size() : pa.perms_u16.size();
    const size_t group_base = pa.groups.size();
    if (perm_elem_bytes == 1) {
        pa.perms_u8.resize(perm_base + (size_t) active_cols);
    } else {
        pa.perms_u16.resize(perm_base + (size_t) active_cols);
    }

    int32_t cum = 0;
    sc.offsets[0]     = 0;
    sc.offsets_neg[0] = 0;
    for (int32_t b = 1; b < num_buckets; ++b) {
        sc.offsets[b]     = cum;
        cum += sc.counts[b];
        sc.offsets_neg[b] = cum;
        cum += sc.counts_neg[b];
    }

    for (int32_t j = 0; j < tc; ++j) {
        const int32_t code = sc.col_codes[j];
        if (code == 0) {
            continue;
        }
        const int32_t pos = (sc.col_pol[j] == 0) ? sc.offsets[code]++ : sc.offsets_neg[code]++;
        wr_push_perm(pa, perm_elem_bytes, perm_base + (size_t) pos, (uint16_t) j);
    }

    int32_t run_end = 0;
    uint32_t n_grp  = 0;
    for (int32_t b = 1; b < num_buckets; ++b) {
        const int32_t cp = sc.counts[b];
        const int32_t cn = sc.counts_neg[b];
        if (cp + cn == 0) {
            continue;
        }
        const int32_t pos_end = run_end + cp;
        const int32_t neg_end = pos_end + cn;
        run_end = neg_end;
        wukong_rsr_group g;
        g.pos_end  = (uint16_t) pos_end;
        g.neg_end  = (uint16_t) neg_end;
        g.pos_mask = sc.bucket_pm[b];
        g.neg_mask = sc.bucket_nm[b];
        pa.groups.push_back(g);
        ++n_grp;
    }

    pa.tiles[tile_idx].perm_offset  = (uint32_t) perm_base;
    pa.tiles[tile_idx].group_offset = (uint32_t) group_base;
    pa.tiles[tile_idx].n_groups     = n_grp;
    pa.tiles[tile_idx].perm_len     = (uint32_t) active_cols;
    pa.total_active_cols           += (uint64_t) active_cols;
}

static void wr_finalize_plane(wr_plane_accum & pa, wukong_rsr_plane & dst, uint8_t perm_elem_bytes) {
    dst.n_perms  = (perm_elem_bytes == 1) ? pa.perms_u8.size() : pa.perms_u16.size();
    dst.n_groups = pa.groups.size();
    if (dst.n_perms > 0) {
        const size_t bytes = dst.n_perms * (size_t) perm_elem_bytes;
        dst.perms = std::malloc(bytes);
        if (perm_elem_bytes == 1) {
            std::memcpy(dst.perms, pa.perms_u8.data(), bytes);
        } else {
            std::memcpy(dst.perms, pa.perms_u16.data(), bytes);
        }
    }
    if (dst.n_groups > 0) {
        const size_t bytes = dst.n_groups * sizeof(wukong_rsr_group);
        dst.groups = (wukong_rsr_group *) std::malloc(bytes);
        std::memcpy(dst.groups, pa.groups.data(), bytes);
    }
    if (!pa.tiles.empty()) {
        const size_t bytes = pa.tiles.size() * sizeof(wukong_rsr_tile_meta);
        dst.tiles = (wukong_rsr_tile_meta *) std::malloc(bytes);
        std::memcpy(dst.tiles, pa.tiles.data(), bytes);
    }
}

static void wr_free_plane(wukong_rsr_plane & p) {
    std::free(p.perms);
    std::free(p.groups);
    std::free(p.tiles);
    std::memset(&p, 0, sizeof(p));
}

// ============================================================================
// Scalar Gather / Scatter / Butterfly Primitives
// ============================================================================

template <typename PermT>
static inline float wr_gather_sum_scalar_t(
    const PermT * GGML_RESTRICT perm, int32_t start, int32_t end, const float * GGML_RESTRICT v) {
    const int32_t len = end - start;
    if (WR_LIKELY(len <= 4)) {
        switch (len) {
            case 4: return (v[perm[start + 0]] + v[perm[start + 1]]) + (v[perm[start + 2]] + v[perm[start + 3]]);
            case 3: return (v[perm[start + 0]] + v[perm[start + 1]]) + v[perm[start + 2]];
            case 2: return v[perm[start + 0]] + v[perm[start + 1]];
            case 1: return v[perm[start + 0]];
            default: return 0.0f;
        }
    }
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int32_t i = start;
    for (; i + 7 < end; i += 8) {
        s0 += v[perm[i + 0]] + v[perm[i + 1]];
        s1 += v[perm[i + 2]] + v[perm[i + 3]];
        s2 += v[perm[i + 4]] + v[perm[i + 5]];
        s3 += v[perm[i + 6]] + v[perm[i + 7]];
    }
    float agg = (s0 + s1) + (s2 + s3);
    for (; i < end; ++i) {
        agg += v[perm[i]];
    }
    return agg;
}

template <typename PermT>
static inline float wr_gather_sum_prefetch_t(
    const PermT * GGML_RESTRICT perm, int32_t start, int32_t end, const float * GGML_RESTRICT v) {
    const int32_t len = end - start;
    if (WR_LIKELY(len <= 4)) {
        switch (len) {
            case 4: return (v[perm[start + 0]] + v[perm[start + 1]]) + (v[perm[start + 2]] + v[perm[start + 3]]);
            case 3: return (v[perm[start + 0]] + v[perm[start + 1]]) + v[perm[start + 2]];
            case 2: return v[perm[start + 0]] + v[perm[start + 1]];
            case 1: return v[perm[start + 0]];
            default: return 0.0f;
        }
    }
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int32_t i = start;
    if constexpr (sizeof(PermT) > 1) {
        constexpr int32_t pf_dist = 48;
        const int32_t pf_limit = end - (pf_dist + 8);
        for (; i <= pf_limit; i += 8) {
            wr_prefetch_t0(&v[perm[i + pf_dist + 0]]);
            wr_prefetch_t0(&v[perm[i + pf_dist + 2]]);
            wr_prefetch_t0(&v[perm[i + pf_dist + 4]]);
            wr_prefetch_t0(&v[perm[i + pf_dist + 6]]);
            s0 += v[perm[i + 0]] + v[perm[i + 1]];
            s1 += v[perm[i + 2]] + v[perm[i + 3]];
            s2 += v[perm[i + 4]] + v[perm[i + 5]];
            s3 += v[perm[i + 6]] + v[perm[i + 7]];
        }
    }
    for (; i + 7 < end; i += 8) {
        s0 += v[perm[i + 0]] + v[perm[i + 1]];
        s1 += v[perm[i + 2]] + v[perm[i + 3]];
        s2 += v[perm[i + 4]] + v[perm[i + 5]];
        s3 += v[perm[i + 6]] + v[perm[i + 7]];
    }
    float agg = (s0 + s1) + (s2 + s3);
    for (; i < end; ++i) {
        agg += v[perm[i]];
    }
    return agg;
}

static inline void wr_scatter_mask_scalar(
    uint32_t pos_mask, uint32_t neg_mask, float agg, float * GGML_RESTRICT bout) {
    while (pos_mask != 0u) {
        const uint32_t r = wr_ctz_u32(pos_mask);
        bout[r] += agg;
        pos_mask = wr_blsr_u32(pos_mask);
    }
    while (neg_mask != 0u) {
        const uint32_t r = wr_ctz_u32(neg_mask);
        bout[r] -= agg;
        neg_mask = wr_blsr_u32(neg_mask);
    }
}

static inline void wr_rsrpp_butterfly_scalar(float * GGML_RESTRICT u, int32_t k, float * GGML_RESTRICT out_tile) {
    for (int32_t s = 0; s < k; ++s) {
        const int32_t m_cur  = 1 << (k - s);
        const int32_t m_next = m_cur >> 1;
        float sum = 0.0f;
        for (int32_t j = 0; j < m_next; ++j) {
            const float ev = u[j * 2];
            const float od = u[j * 2 + 1];
            sum += od;
            u[j] = ev + od;
        }
        out_tile[s] = sum;
    }
}

// ============================================================================
// Piledriver 128-bit XMM / XOP / FMA3 / FMA4 Primitives (Zero AVX2/BMI2/VNNI)
// ============================================================================

#if WUKONG_RSR_HAVE_SSE2

enum wr_xmm_mode {
    WR_XMM_SSE2  = 0,
    WR_XMM_SSE41 = 1,
    WR_XMM_FMA3  = 2,
    WR_XMM_XOP4  = 3, // XOP + FMA4 (Piledriver native)
};

template <wr_xmm_mode Mode>
static inline __m128 wr_fmadd_ps_mode(__m128 a, __m128 b, __m128 c) {
#if WUKONG_RSR_CAN_COMPILE_FMA4
    if constexpr (Mode == WR_XMM_XOP4) {
        return _mm_macc_ps(a, b, c);
    }
#endif
#if WUKONG_RSR_CAN_COMPILE_FMA3
    if constexpr (Mode == WR_XMM_FMA3) {
        return _mm_fmadd_ps(a, b, c);
    }
#endif
    return _mm_add_ps(_mm_mul_ps(a, b), c);
}

template <wr_xmm_mode Mode>
static inline __m128 wr_fnmadd_ps_mode(__m128 a, __m128 b, __m128 c) {
#if WUKONG_RSR_CAN_COMPILE_FMA4
    if constexpr (Mode == WR_XMM_XOP4) {
        return _mm_nmacc_ps(a, b, c);
    }
#endif
#if WUKONG_RSR_CAN_COMPILE_FMA3
    if constexpr (Mode == WR_XMM_FMA3) {
        return _mm_fnmadd_ps(a, b, c);
    }
#endif
    return _mm_sub_ps(c, _mm_mul_ps(a, b));
}

template <wr_xmm_mode Mode>
static inline __m128 wr_cmov_ps_mode(__m128 a, __m128 b, __m128 mask) {
#if WUKONG_RSR_CAN_COMPILE_XOP
    if constexpr (Mode == WR_XMM_XOP4) {
        return _mm_castsi128_ps(_mm_cmov_si128(
            _mm_castps_si128(a), _mm_castps_si128(b), _mm_castps_si128(mask)));
    }
#endif
#if WUKONG_RSR_CAN_COMPILE_SSE41
    if constexpr (Mode == WR_XMM_SSE41 || Mode == WR_XMM_FMA3) {
        return _mm_blendv_ps(b, a, mask);
    }
#endif
    return _mm_or_ps(_mm_and_ps(mask, a), _mm_andnot_ps(mask, b));
}

static inline float wr_hsum_ps(__m128 v) {
    __m128 shuf = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1));
    __m128 sums = _mm_add_ps(v, shuf);
    shuf        = _mm_movehl_ps(shuf, sums);
    sums        = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

static inline void wr_rsrpp_butterfly_xmm(float * GGML_RESTRICT u, int32_t k, float * GGML_RESTRICT out_tile) {
    if (k <= 1) {
        out_tile[0] = u[1];
        return;
    }
    int32_t s = 0;
    for (; s < k - 1; ++s) {
        const int32_t m_cur = 1 << (k - s);
        if (m_cur == 4) {
            const __m128 a    = _mm_load_ps(&u[0]);
            const __m128 ev   = _mm_shuffle_ps(a, a, _MM_SHUFFLE(2, 0, 2, 0)); // [u0, u2, u0, u2]
            const __m128 od   = _mm_shuffle_ps(a, a, _MM_SHUFFLE(3, 1, 3, 1)); // [u1, u3, u1, u3]
            const __m128 s_od = _mm_add_ss(od, _mm_shuffle_ps(od, od, _MM_SHUFFLE(1, 1, 1, 1)));
            out_tile[s]       = _mm_cvtss_f32(s_od);
            const __m128 nx   = _mm_add_ps(ev, od); // [u0+u1, u2+u3, ...]
            out_tile[s + 1]   = _mm_cvtss_f32(_mm_shuffle_ps(nx, nx, _MM_SHUFFLE(1, 1, 1, 1)));
            return;
        }
        __m128 odd_acc = _mm_setzero_ps();
        for (int32_t j = 0; j < m_cur; j += 8) {
            const __m128 a  = _mm_load_ps(&u[j + 0]);
            const __m128 b  = _mm_load_ps(&u[j + 4]);
            const __m128 ev = _mm_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0));
            const __m128 od = _mm_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1));
            odd_acc         = _mm_add_ps(odd_acc, od);
            _mm_store_ps(&u[j >> 1], _mm_add_ps(ev, od));
        }
        out_tile[s] = wr_hsum_ps(odd_acc);
    }
    if (s < k) {
        out_tile[s] = u[1];
    }
}

template <wr_xmm_mode Mode, typename PermT, bool IsTernary, bool IsAntipodal>
static inline void wr_scatter_plane_xmm(
    const PermT *            GGML_RESTRICT perm,
    const wukong_rsr_group * GGML_RESTRICT groups,
    uint32_t                               n_groups,
    const float *            GGML_RESTRICT v,
    int32_t                                k,
    float                                  plane_sign,
    float *                  GGML_RESTRICT tile_out) {
    if (k <= 4) {
        __m128 acc0 = _mm_load_ps(&tile_out[0]);
        int32_t start = 0;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const wukong_rsr_group grp = groups[g];
            float agg;
            if constexpr (IsAntipodal) {
                const float sp = wr_gather_sum_prefetch_t(perm, start, (int32_t) grp.pos_end, v);
                const float sn = wr_gather_sum_prefetch_t(perm, (int32_t) grp.pos_end, (int32_t) grp.neg_end, v);
                agg   = (sp - sn) * plane_sign;
                start = (int32_t) grp.neg_end;
            } else {
                agg   = wr_gather_sum_prefetch_t(perm, start, (int32_t) grp.pos_end, v) * plane_sign;
                start = (int32_t) grp.pos_end;
            }
            const __m128 v_agg = _mm_set1_ps(agg);
            if constexpr (IsTernary) {
                const __m128 pos = _mm_load_ps(wr_nibble_coeff_lut[grp.pos_mask & 0xFu]);
                const __m128 neg = _mm_load_ps(wr_nibble_coeff_lut[grp.neg_mask & 0xFu]);
                acc0 = wr_fmadd_ps_mode<Mode>(v_agg, _mm_sub_ps(pos, neg), acc0);
            } else {
#if WUKONG_RSR_CAN_COMPILE_XOP
                if constexpr (Mode == WR_XMM_XOP4) {
                    const __m128 m0 = _mm_load_ps((const float *) wr_nibble_mask_u32[grp.pos_mask & 0xFu]);
                    acc0 = _mm_add_ps(acc0, wr_cmov_ps_mode<Mode>(v_agg, _mm_setzero_ps(), m0));
                } else
#endif
                {
                    const __m128 pos = _mm_load_ps(wr_nibble_coeff_lut[grp.pos_mask & 0xFu]);
                    acc0 = wr_fmadd_ps_mode<Mode>(v_agg, pos, acc0);
                }
            }
        }
        _mm_store_ps(&tile_out[0], acc0);
        return;
    }

    if (k <= 8) {
        __m128 acc0 = _mm_load_ps(&tile_out[0]);
        __m128 acc1 = _mm_load_ps(&tile_out[4]);
        int32_t start = 0;
        for (uint32_t g = 0; g < n_groups; ++g) {
            const wukong_rsr_group grp = groups[g];
            float agg;
            if constexpr (IsAntipodal) {
                const float sp = wr_gather_sum_prefetch_t(perm, start, (int32_t) grp.pos_end, v);
                const float sn = wr_gather_sum_prefetch_t(perm, (int32_t) grp.pos_end, (int32_t) grp.neg_end, v);
                agg   = (sp - sn) * plane_sign;
                start = (int32_t) grp.neg_end;
            } else {
                agg   = wr_gather_sum_prefetch_t(perm, start, (int32_t) grp.pos_end, v) * plane_sign;
                start = (int32_t) grp.pos_end;
            }
            const __m128 v_agg = _mm_set1_ps(agg);
            const uint32_t pm = grp.pos_mask;
            if constexpr (IsTernary) {
                const uint32_t nm = grp.neg_mask;
                acc0 = wr_fmadd_ps_mode<Mode>(v_agg, _mm_sub_ps(_mm_load_ps(wr_nibble_coeff_lut[pm & 0xFu]),
                                                                _mm_load_ps(wr_nibble_coeff_lut[nm & 0xFu])), acc0);
                acc1 = wr_fmadd_ps_mode<Mode>(v_agg, _mm_sub_ps(_mm_load_ps(wr_nibble_coeff_lut[(pm >> 4) & 0xFu]),
                                                                _mm_load_ps(wr_nibble_coeff_lut[(nm >> 4) & 0xFu])), acc1);
            } else {
#if WUKONG_RSR_CAN_COMPILE_XOP
                if constexpr (Mode == WR_XMM_XOP4) {
                    const __m128 zero = _mm_setzero_ps();
                    acc0 = _mm_add_ps(acc0, wr_cmov_ps_mode<Mode>(v_agg, zero, _mm_load_ps((const float *) wr_nibble_mask_u32[pm & 0xFu])));
                    acc1 = _mm_add_ps(acc1, wr_cmov_ps_mode<Mode>(v_agg, zero, _mm_load_ps((const float *) wr_nibble_mask_u32[(pm >> 4) & 0xFu])));
                } else
#endif
                {
                    acc0 = wr_fmadd_ps_mode<Mode>(v_agg, _mm_load_ps(wr_nibble_coeff_lut[pm & 0xFu]), acc0);
                    acc1 = wr_fmadd_ps_mode<Mode>(v_agg, _mm_load_ps(wr_nibble_coeff_lut[(pm >> 4) & 0xFu]), acc1);
                }
            }
        }
        _mm_store_ps(&tile_out[0], acc0);
        _mm_store_ps(&tile_out[4], acc1);
        return;
    }

    // k = 9..16: 4 XMM register-resident accumulators
    __m128 acc0 = _mm_load_ps(&tile_out[0]);
    __m128 acc1 = _mm_load_ps(&tile_out[4]);
    __m128 acc2 = _mm_load_ps(&tile_out[8]);
    __m128 acc3 = _mm_load_ps(&tile_out[12]);
    int32_t start = 0;
    for (uint32_t g = 0; g < n_groups; ++g) {
        const wukong_rsr_group grp = groups[g];
        float agg;
        if constexpr (IsAntipodal) {
            const float sp = wr_gather_sum_prefetch_t(perm, start, (int32_t) grp.pos_end, v);
            const float sn = wr_gather_sum_prefetch_t(perm, (int32_t) grp.pos_end, (int32_t) grp.neg_end, v);
            agg   = (sp - sn) * plane_sign;
            start = (int32_t) grp.neg_end;
        } else {
            agg   = wr_gather_sum_prefetch_t(perm, start, (int32_t) grp.pos_end, v) * plane_sign;
            start = (int32_t) grp.pos_end;
        }
        const __m128 v_agg = _mm_set1_ps(agg);
        const uint32_t pm = grp.pos_mask;
        if constexpr (IsTernary) {
            const uint32_t nm = grp.neg_mask;
            acc0 = wr_fmadd_ps_mode<Mode>(v_agg, _mm_sub_ps(_mm_load_ps(wr_nibble_coeff_lut[pm & 0xFu]),
                                                            _mm_load_ps(wr_nibble_coeff_lut[nm & 0xFu])), acc0);
            acc1 = wr_fmadd_ps_mode<Mode>(v_agg, _mm_sub_ps(_mm_load_ps(wr_nibble_coeff_lut[(pm >> 4) & 0xFu]),
                                                            _mm_load_ps(wr_nibble_coeff_lut[(nm >> 4) & 0xFu])), acc1);
            if (k > 8) {
                acc2 = wr_fmadd_ps_mode<Mode>(v_agg, _mm_sub_ps(_mm_load_ps(wr_nibble_coeff_lut[(pm >> 8) & 0xFu]),
                                                                _mm_load_ps(wr_nibble_coeff_lut[(nm >> 8) & 0xFu])), acc2);
            }
            if (k > 12) {
                acc3 = wr_fmadd_ps_mode<Mode>(v_agg, _mm_sub_ps(_mm_load_ps(wr_nibble_coeff_lut[(pm >> 12) & 0xFu]),
                                                                _mm_load_ps(wr_nibble_coeff_lut[(nm >> 12) & 0xFu])), acc3);
            }
        } else {
            acc0 = wr_fmadd_ps_mode<Mode>(v_agg, _mm_load_ps(wr_nibble_coeff_lut[pm & 0xFu]), acc0);
            acc1 = wr_fmadd_ps_mode<Mode>(v_agg, _mm_load_ps(wr_nibble_coeff_lut[(pm >> 4) & 0xFu]), acc1);
            if (k > 8) {
                acc2 = wr_fmadd_ps_mode<Mode>(v_agg, _mm_load_ps(wr_nibble_coeff_lut[(pm >> 8) & 0xFu]), acc2);
            }
            if (k > 12) {
                acc3 = wr_fmadd_ps_mode<Mode>(v_agg, _mm_load_ps(wr_nibble_coeff_lut[(pm >> 12) & 0xFu]), acc3);
            }
        }
    }
    _mm_store_ps(&tile_out[0],  acc0);
    _mm_store_ps(&tile_out[4],  acc1);
    _mm_store_ps(&tile_out[8],  acc2);
    _mm_store_ps(&tile_out[12], acc3);
}

// ============================================================================
// Templated Core GEMV Execution (Piledriver SIMD Modes)
// ============================================================================

template <wr_xmm_mode Mode, typename PermT, bool IsRsrpp, bool IsAntipodal, bool IsTernaryUnified, bool PerTileScale>
static WR_NOINLINE void wr_gemv_f32_range_impl(
    const wukong_rsr_matrix * GGML_RESTRICT mat,
    const float *             GGML_RESTRICT v,
    float *                   GGML_RESTRICT out,
    int32_t                                 b_begin,
    int32_t                                 b_end) {
    if (b_begin >= b_end) {
        return;
    }

    const wukong_rsr_desc & d = mat->desc;
    const PermT * perms_pos = (const PermT *) mat->plane_pos.perms;
    const PermT * perms_neg = (const PermT *) mat->plane_neg.perms;
    const PermT * perms_two = (const PermT *) mat->plane_two.perms;
    const wukong_rsr_group * grps_pos = mat->plane_pos.groups;
    const wukong_rsr_group * grps_neg = mat->plane_neg.groups;
    const wukong_rsr_group * grps_two = mat->plane_two.groups;

    WR_ALIGN16 float u_buf[1u << WUKONG_RSR_RSRPP_MAX_K];
    const int32_t n_buckets = IsRsrpp ? (1 << d.k) : 0;
    const bool has_neg = (d.has_neg_plane != 0);
    const bool has_two = (d.has_two_plane != 0);
    const bool per_row_scale = (d.scale_mode == WUKONG_RSR_SCALE_PER_ROW);

    for (int32_t b = b_begin; b < b_end; ++b) {
        WR_ALIGN16 float bout[WUKONG_RSR_MAX_K];
        for (int32_t r = 0; r < d.k; r += 4) {
            _mm_store_ps(&bout[r], _mm_setzero_ps());
        }

        for (int32_t kb = 0; kb < d.num_k_tiles; ++kb) {
            const int32_t tidx = b * d.num_k_tiles + kb;
            const float * v_tile = v + (size_t) kb * d.tile_cols;

            const wukong_rsr_tile_meta & tm_p = mat->plane_pos.tiles[tidx];
            if constexpr (sizeof(PermT) > 1) {
                if (tidx + 1 < d.num_tiles) {
                    const wukong_rsr_tile_meta & tm_next = mat->plane_pos.tiles[tidx + 1];
                    if (tm_next.perm_len > 0) {
                        wr_prefetch_t0(perms_pos + tm_next.perm_offset);
                        wr_prefetch_t0(grps_pos + tm_next.group_offset);
                    }
                }
            }

            WR_ALIGN16 float tile_out[WUKONG_RSR_MAX_K];
            if constexpr (PerTileScale) {
                for (int32_t r = 0; r < d.k; r += 4) {
                    _mm_store_ps(&tile_out[r], _mm_setzero_ps());
                }
            }
            float * acc_dst = PerTileScale ? tile_out : bout;

            if constexpr (IsRsrpp) {
                for (int32_t i = 0; i < n_buckets; i += 4) {
                    _mm_store_ps(&u_buf[i], _mm_setzero_ps());
                }
                if (tm_p.n_groups > 0) {
                    const PermT * p = perms_pos + tm_p.perm_offset;
                    const wukong_rsr_group * g = grps_pos + tm_p.group_offset;
                    int32_t start = 0;
                    if constexpr (IsAntipodal) {
                        for (uint32_t gi = 0; gi < tm_p.n_groups; ++gi) {
                            const wukong_rsr_group grp = g[gi];
                            const float sp = wr_gather_sum_prefetch_t(p, start, (int32_t) grp.pos_end, v_tile);
                            const float sn = wr_gather_sum_prefetch_t(p, (int32_t) grp.pos_end, (int32_t) grp.neg_end, v_tile);
                            const float agg = sp - sn;
                            if (grp.pos_mask) u_buf[grp.pos_mask] += agg;
                            if (grp.neg_mask) u_buf[grp.neg_mask] -= agg;
                            start = (int32_t) grp.neg_end;
                        }
                    } else {
                        for (uint32_t gi = 0; gi < tm_p.n_groups; ++gi) {
                            const wukong_rsr_group grp = g[gi];
                            const float agg = wr_gather_sum_prefetch_t(p, start, (int32_t) grp.pos_end, v_tile);
                            u_buf[grp.pos_mask] += agg;
                            start = (int32_t) grp.pos_end;
                        }
                    }
                }
                if (has_neg) {
                    const wukong_rsr_tile_meta & tm_n = mat->plane_neg.tiles[tidx];
                    if (tm_n.n_groups > 0) {
                        const PermT * p = perms_neg + tm_n.perm_offset;
                        const wukong_rsr_group * g = grps_neg + tm_n.group_offset;
                        int32_t start = 0;
                        for (uint32_t gi = 0; gi < tm_n.n_groups; ++gi) {
                            const wukong_rsr_group grp = g[gi];
                            const float agg = wr_gather_sum_prefetch_t(p, start, (int32_t) grp.pos_end, v_tile);
                            u_buf[grp.pos_mask] -= agg;
                            start = (int32_t) grp.pos_end;
                        }
                    }
                }
                if (has_two) {
                    const wukong_rsr_tile_meta & tm_t = mat->plane_two.tiles[tidx];
                    if (tm_t.n_groups > 0) {
                        const PermT * p = perms_two + tm_t.perm_offset;
                        const wukong_rsr_group * g = grps_two + tm_t.group_offset;
                        int32_t start = 0;
                        for (uint32_t gi = 0; gi < tm_t.n_groups; ++gi) {
                            const wukong_rsr_group grp = g[gi];
                            const float agg = wr_gather_sum_prefetch_t(p, start, (int32_t) grp.pos_end, v_tile);
                            u_buf[grp.pos_mask] += 2.0f * agg;
                            start = (int32_t) grp.pos_end;
                        }
                    }
                }
                WR_ALIGN16 float bf_out[WUKONG_RSR_RSRPP_MAX_K];
                wr_rsrpp_butterfly_xmm(u_buf, d.k, bf_out);
                for (int32_t r = 0; r < d.k; ++r) {
                    acc_dst[r] += bf_out[r];
                }
            } else {
                if (tm_p.n_groups > 0) {
                    wr_scatter_plane_xmm<Mode, PermT, (IsAntipodal || IsTernaryUnified), IsAntipodal>(
                        perms_pos + tm_p.perm_offset, grps_pos + tm_p.group_offset,
                        tm_p.n_groups, v_tile, d.k, 1.0f, acc_dst);
                }
                if (has_neg) {
                    const wukong_rsr_tile_meta & tm_n = mat->plane_neg.tiles[tidx];
                    if (tm_n.n_groups > 0) {
                        wr_scatter_plane_xmm<Mode, PermT, false, false>(
                            perms_neg + tm_n.perm_offset, grps_neg + tm_n.group_offset,
                            tm_n.n_groups, v_tile, d.k, -1.0f, acc_dst);
                    }
                }
                if (has_two) {
                    const wukong_rsr_tile_meta & tm_t = mat->plane_two.tiles[tidx];
                    if (tm_t.n_groups > 0) {
                        wr_scatter_plane_xmm<Mode, PermT, false, false>(
                            perms_two + tm_t.perm_offset, grps_two + tm_t.group_offset,
                            tm_t.n_groups, v_tile, d.k, 2.0f, acc_dst);
                    }
                }
            }

            if constexpr (PerTileScale) {
                const float * ts = mat->tile_scales + (size_t) tidx * d.k;
                for (int32_t r = 0; r < d.k; r += 4) {
                    const __m128 vb = _mm_load_ps(&bout[r]);
                    const __m128 vt = _mm_load_ps(&tile_out[r]);
                    const __m128 vs = _mm_loadu_ps(&ts[r]);
                    _mm_store_ps(&bout[r], wr_fmadd_ps_mode<Mode>(vt, vs, vb));
                }
            }
        }

        if (per_row_scale) {
            const float * rs = mat->row_scales + (size_t) b * d.k;
            for (int32_t r = 0; r < d.k; r += 4) {
                const __m128 vb = _mm_load_ps(&bout[r]);
                const __m128 vs = _mm_loadu_ps(&rs[r]);
                _mm_store_ps(&bout[r], _mm_mul_ps(vb, vs));
            }
        }

        const int32_t row0 = b * d.k;
        const int32_t rk   = std::min(d.k, d.m - row0);
        if (rk == d.k && (d.k % 4) == 0) {
            for (int32_t r = 0; r < rk; r += 4) {
                _mm_storeu_ps(&out[row0 + r], _mm_load_ps(&bout[r]));
            }
        } else {
            for (int32_t r = 0; r < rk; ++r) {
                out[row0 + r] = bout[r];
            }
        }
    }
}

template <wr_xmm_mode Mode, typename PermT>
static void wr_dispatch_gemv_xmm(
    const wukong_rsr_matrix * GGML_RESTRICT mat,
    const float *             GGML_RESTRICT v,
    float *                   GGML_RESTRICT out,
    int32_t                                 b_begin,
    int32_t                                 b_end) {
    const wukong_rsr_desc & d = mat->desc;
    const bool pts = (d.scale_mode == WUKONG_RSR_SCALE_PER_TILE ||
                      d.scale_mode == WUKONG_RSR_SCALE_PER_GGML_BLOCK);
    switch (d.algo) {
        case WUKONG_RSR_ALGO_SPLIT_RSRPP:
        case WUKONG_RSR_ALGO_BINARY_RSRPP:
            if (pts) wr_gemv_f32_range_impl<Mode, PermT, true,  false, false, true >(mat, v, out, b_begin, b_end);
            else     wr_gemv_f32_range_impl<Mode, PermT, true,  false, false, false>(mat, v, out, b_begin, b_end);
            return;
        case WUKONG_RSR_ALGO_TERNARY_ANTIPODAL_RSRPP:
            if (pts) wr_gemv_f32_range_impl<Mode, PermT, true,  true,  false, true >(mat, v, out, b_begin, b_end);
            else     wr_gemv_f32_range_impl<Mode, PermT, true,  true,  false, false>(mat, v, out, b_begin, b_end);
            return;
        case WUKONG_RSR_ALGO_TERNARY_ANTIPODAL:
            if (pts) wr_gemv_f32_range_impl<Mode, PermT, false, true,  false, true >(mat, v, out, b_begin, b_end);
            else     wr_gemv_f32_range_impl<Mode, PermT, false, true,  false, false>(mat, v, out, b_begin, b_end);
            return;
        case WUKONG_RSR_ALGO_TERNARY_UNIFIED:
            if (pts) wr_gemv_f32_range_impl<Mode, PermT, false, false, true,  true >(mat, v, out, b_begin, b_end);
            else     wr_gemv_f32_range_impl<Mode, PermT, false, false, true,  false>(mat, v, out, b_begin, b_end);
            return;
        case WUKONG_RSR_ALGO_SPLIT_SCATTER:
        case WUKONG_RSR_ALGO_BINARY_SCATTER:
        default:
            if (pts) wr_gemv_f32_range_impl<Mode, PermT, false, false, false, true >(mat, v, out, b_begin, b_end);
            else     wr_gemv_f32_range_impl<Mode, PermT, false, false, false, false>(mat, v, out, b_begin, b_end);
            return;
    }
}

// 4-row batched GEMM gather (loads 128-bit XMM [r0, r1, r2, r3] from L1D-packed V_panel)
template <typename PermT>
static inline __m128 wr_gather_sum4_xmm_t(
    const PermT * GGML_RESTRICT perm, int32_t start, int32_t end, const float * GGML_RESTRICT v_panel4) {
    const int32_t len = end - start;
    if (WR_LIKELY(len <= 4)) {
        switch (len) {
            case 4:
                return _mm_add_ps(
                    _mm_add_ps(_mm_load_ps(&v_panel4[(size_t) perm[start + 0] * 4]),
                               _mm_load_ps(&v_panel4[(size_t) perm[start + 1] * 4])),
                    _mm_add_ps(_mm_load_ps(&v_panel4[(size_t) perm[start + 2] * 4]),
                               _mm_load_ps(&v_panel4[(size_t) perm[start + 3] * 4])));
            case 3:
                return _mm_add_ps(
                    _mm_add_ps(_mm_load_ps(&v_panel4[(size_t) perm[start + 0] * 4]),
                               _mm_load_ps(&v_panel4[(size_t) perm[start + 1] * 4])),
                    _mm_load_ps(&v_panel4[(size_t) perm[start + 2] * 4]));
            case 2:
                return _mm_add_ps(_mm_load_ps(&v_panel4[(size_t) perm[start + 0] * 4]),
                                  _mm_load_ps(&v_panel4[(size_t) perm[start + 1] * 4]));
            case 1:
                return _mm_load_ps(&v_panel4[(size_t) perm[start + 0] * 4]);
            default:
                return _mm_setzero_ps();
        }
    }
    constexpr int32_t pf_dist = 32;
    __m128 s0 = _mm_setzero_ps();
    __m128 s1 = _mm_setzero_ps();
    __m128 s2 = _mm_setzero_ps();
    __m128 s3 = _mm_setzero_ps();
    int32_t i = start;
    for (; i + 7 < end; i += 8) {
        if (i + pf_dist + 7 < end) {
            wr_prefetch_t0(&v_panel4[(size_t) perm[i + pf_dist + 0] * 4]);
            wr_prefetch_t0(&v_panel4[(size_t) perm[i + pf_dist + 4] * 4]);
        }
        s0 = _mm_add_ps(s0, _mm_add_ps(_mm_load_ps(&v_panel4[(size_t) perm[i + 0] * 4]),
                                       _mm_load_ps(&v_panel4[(size_t) perm[i + 1] * 4])));
        s1 = _mm_add_ps(s1, _mm_add_ps(_mm_load_ps(&v_panel4[(size_t) perm[i + 2] * 4]),
                                       _mm_load_ps(&v_panel4[(size_t) perm[i + 3] * 4])));
        s2 = _mm_add_ps(s2, _mm_add_ps(_mm_load_ps(&v_panel4[(size_t) perm[i + 4] * 4]),
                                       _mm_load_ps(&v_panel4[(size_t) perm[i + 5] * 4])));
        s3 = _mm_add_ps(s3, _mm_add_ps(_mm_load_ps(&v_panel4[(size_t) perm[i + 6] * 4]),
                                       _mm_load_ps(&v_panel4[(size_t) perm[i + 7] * 4])));
    }
    __m128 agg = _mm_add_ps(_mm_add_ps(s0, s1), _mm_add_ps(s2, s3));
    for (; i < end; ++i) {
        agg = _mm_add_ps(agg, _mm_load_ps(&v_panel4[(size_t) perm[i] * 4]));
    }
    return agg;
}

template <wr_xmm_mode Mode, typename PermT>
static WR_NOINLINE void wr_gemm4_f32_impl(
    const wukong_rsr_matrix * GGML_RESTRICT mat,
    const float *             GGML_RESTRICT V,
    size_t                                  v_stride,
    float *                   GGML_RESTRICT OUT,
    size_t                                  out_stride,
    int                                     ith,
    int                                     nth) {
    const wukong_rsr_desc & d = mat->desc;
    const int32_t b_begin = (d.num_row_blocks * ith) / nth;
    const int32_t b_end   = (d.num_row_blocks * (ith + 1)) / nth;
    if (b_begin >= b_end) {
        return;
    }

    const PermT * perms_pos = (const PermT *) mat->plane_pos.perms;
    const PermT * perms_neg = (const PermT *) mat->plane_neg.perms;
    const PermT * perms_two = (const PermT *) mat->plane_two.perms;
    const wukong_rsr_group * grps_pos = mat->plane_pos.groups;
    const wukong_rsr_group * grps_neg = mat->plane_neg.groups;
    const wukong_rsr_group * grps_two = mat->plane_two.groups;

    const bool is_rsrpp = (d.algo == WUKONG_RSR_ALGO_SPLIT_RSRPP ||
                           d.algo == WUKONG_RSR_ALGO_TERNARY_ANTIPODAL_RSRPP ||
                           d.algo == WUKONG_RSR_ALGO_BINARY_RSRPP);
    const bool is_antipodal = (d.algo == WUKONG_RSR_ALGO_TERNARY_ANTIPODAL ||
                               d.algo == WUKONG_RSR_ALGO_TERNARY_ANTIPODAL_RSRPP);
    const bool per_tile_scale = (d.scale_mode == WUKONG_RSR_SCALE_PER_TILE ||
                                 d.scale_mode == WUKONG_RSR_SCALE_PER_GGML_BLOCK);

    // Transpose V tiles [kb * tile_cols .. +tc] into L1D-friendly [tc][4]
    std::vector<float> v_packed((size_t) d.num_k_tiles * d.tile_cols * 4 + 16, 0.0f);
    // Align base to 16 bytes
    uintptr_t raw_addr = (uintptr_t) v_packed.data();
    float * v_p4 = (float *) ((raw_addr + 15u) & ~(uintptr_t) 15u);

    for (int32_t kb = 0; kb < d.num_k_tiles; ++kb) {
        const int32_t c0 = kb * d.tile_cols;
        const int32_t tc = std::min(d.tile_cols, d.n - c0);
        const float * v0 = V + 0 * v_stride + c0;
        const float * v1 = V + 1 * v_stride + c0;
        const float * v2 = V + 2 * v_stride + c0;
        const float * v3 = V + 3 * v_stride + c0;
        float * dst = v_p4 + (size_t) kb * d.tile_cols * 4;
        for (int32_t j = 0; j < tc; ++j) {
            const __m128 col4 = _mm_set_ps(v3[j], v2[j], v1[j], v0[j]);
            _mm_store_ps(&dst[(size_t) j * 4], col4);
        }
    }

    std::vector<float> u4_buf;
    if (is_rsrpp) {
        u4_buf.resize(((size_t) 1u << d.k) * 4 + 4, 0.0f);
    }
    uintptr_t u4_addr = is_rsrpp ? (uintptr_t) u4_buf.data() : 0;
    float * u4 = is_rsrpp ? (float *) ((u4_addr + 15u) & ~(uintptr_t) 15u) : nullptr;
    const int32_t n_buckets = is_rsrpp ? (1 << d.k) : 0;

    WR_ALIGN16 float bout[WUKONG_RSR_MAX_K * 4];
    WR_ALIGN16 float tile_out[WUKONG_RSR_MAX_K * 4];

    for (int32_t b = b_begin; b < b_end; ++b) {
        for (int32_t r = 0; r < d.k; ++r) {
            _mm_store_ps(&bout[r * 4], _mm_setzero_ps());
        }

        for (int32_t kb = 0; kb < d.num_k_tiles; ++kb) {
            const int32_t tidx = b * d.num_k_tiles + kb;
            const float * vp = v_p4 + (size_t) kb * d.tile_cols * 4;
            const wukong_rsr_tile_meta & tm_p = mat->plane_pos.tiles[tidx];

            if (per_tile_scale) {
                for (int32_t r = 0; r < d.k; ++r) {
                    _mm_store_ps(&tile_out[r * 4], _mm_setzero_ps());
                }
            }
            float * acc_dst = per_tile_scale ? tile_out : bout;

            if (is_rsrpp) {
                for (int32_t i = 0; i < n_buckets; ++i) {
                    _mm_store_ps(&u4[i * 4], _mm_setzero_ps());
                }
                if (tm_p.n_groups > 0) {
                    const PermT * p = perms_pos + tm_p.perm_offset;
                    const wukong_rsr_group * g = grps_pos + tm_p.group_offset;
                    int32_t start = 0;
                    for (uint32_t gi = 0; gi < tm_p.n_groups; ++gi) {
                        const wukong_rsr_group grp = g[gi];
                        __m128 agg;
                        if (is_antipodal) {
                            const __m128 sp = wr_gather_sum4_xmm_t(p, start, (int32_t) grp.pos_end, vp);
                            const __m128 sn = wr_gather_sum4_xmm_t(p, (int32_t) grp.pos_end, (int32_t) grp.neg_end, vp);
                            agg   = _mm_sub_ps(sp, sn);
                            start = (int32_t) grp.neg_end;
                        } else {
                            agg   = wr_gather_sum4_xmm_t(p, start, (int32_t) grp.pos_end, vp);
                            start = (int32_t) grp.pos_end;
                        }
                        if (grp.pos_mask) {
                            float * up = &u4[(size_t) grp.pos_mask * 4];
                            _mm_store_ps(up, _mm_add_ps(_mm_load_ps(up), agg));
                        }
                        if (grp.neg_mask) {
                            float * un = &u4[(size_t) grp.neg_mask * 4];
                            _mm_store_ps(un, _mm_sub_ps(_mm_load_ps(un), agg));
                        }
                    }
                }
                if (d.has_neg_plane) {
                    const wukong_rsr_tile_meta & tm_n = mat->plane_neg.tiles[tidx];
                    if (tm_n.n_groups > 0) {
                        const PermT * p = perms_neg + tm_n.perm_offset;
                        const wukong_rsr_group * g = grps_neg + tm_n.group_offset;
                        int32_t start = 0;
                        for (uint32_t gi = 0; gi < tm_n.n_groups; ++gi) {
                            const wukong_rsr_group grp = g[gi];
                            const __m128 agg = wr_gather_sum4_xmm_t(p, start, (int32_t) grp.pos_end, vp);
                            float * uptr = &u4[(size_t) grp.pos_mask * 4];
                            _mm_store_ps(uptr, _mm_sub_ps(_mm_load_ps(uptr), agg));
                            start = (int32_t) grp.pos_end;
                        }
                    }
                }
                if (d.has_two_plane) {
                    const wukong_rsr_tile_meta & tm_t = mat->plane_two.tiles[tidx];
                    if (tm_t.n_groups > 0) {
                        const PermT * p = perms_two + tm_t.perm_offset;
                        const wukong_rsr_group * g = grps_two + tm_t.group_offset;
                        int32_t start = 0;
                        const __m128 two = _mm_set1_ps(2.0f);
                        for (uint32_t gi = 0; gi < tm_t.n_groups; ++gi) {
                            const wukong_rsr_group grp = g[gi];
                            const __m128 agg = wr_gather_sum4_xmm_t(p, start, (int32_t) grp.pos_end, vp);
                            float * uptr = &u4[(size_t) grp.pos_mask * 4];
                            _mm_store_ps(uptr, wr_fmadd_ps_mode<Mode>(agg, two, _mm_load_ps(uptr)));
                            start = (int32_t) grp.pos_end;
                        }
                    }
                }
                // 4-lane butterfly across [n_buckets][4]
                for (int32_t s = 0; s < d.k; ++s) {
                    const int32_t m_next = 1 << (d.k - s - 1);
                    __m128 sum = _mm_setzero_ps();
                    for (int32_t j = 0; j < m_next; ++j) {
                        const __m128 ev = _mm_load_ps(&u4[(size_t) (j * 2) * 4]);
                        const __m128 od = _mm_load_ps(&u4[(size_t) (j * 2 + 1) * 4]);
                        sum = _mm_add_ps(sum, od);
                        _mm_store_ps(&u4[(size_t) j * 4], _mm_add_ps(ev, od));
                    }
                    _mm_store_ps(&acc_dst[s * 4], _mm_add_ps(_mm_load_ps(&acc_dst[s * 4]), sum));
                }
            } else {
                auto scatter4_plane = [&](const wukong_rsr_tile_meta & tm, const PermT * perms_base,
                                          const wukong_rsr_group * grps_base, float sign_mul, bool antipodal) {
                    if (tm.n_groups == 0) return;
                    const PermT * p = perms_base + tm.perm_offset;
                    const wukong_rsr_group * g = grps_base + tm.group_offset;
                    int32_t start = 0;
                    const __m128 vsign = _mm_set1_ps(sign_mul);
                    for (uint32_t gi = 0; gi < tm.n_groups; ++gi) {
                        const wukong_rsr_group grp = g[gi];
                        __m128 agg;
                        if (antipodal) {
                            const __m128 sp = wr_gather_sum4_xmm_t(p, start, (int32_t) grp.pos_end, vp);
                            const __m128 sn = wr_gather_sum4_xmm_t(p, (int32_t) grp.pos_end, (int32_t) grp.neg_end, vp);
                            agg   = _mm_mul_ps(_mm_sub_ps(sp, sn), vsign);
                            start = (int32_t) grp.neg_end;
                        } else {
                            agg   = _mm_mul_ps(wr_gather_sum4_xmm_t(p, start, (int32_t) grp.pos_end, vp), vsign);
                            start = (int32_t) grp.pos_end;
                        }
                        uint32_t pm = grp.pos_mask;
                        while (pm != 0u) {
                            const uint32_t r = wr_ctz_u32(pm);
                            _mm_store_ps(&acc_dst[r * 4], _mm_add_ps(_mm_load_ps(&acc_dst[r * 4]), agg));
                            pm = wr_blsr_u32(pm);
                        }
                        uint32_t nm = grp.neg_mask;
                        while (nm != 0u) {
                            const uint32_t r = wr_ctz_u32(nm);
                            _mm_store_ps(&acc_dst[r * 4], _mm_sub_ps(_mm_load_ps(&acc_dst[r * 4]), agg));
                            nm = wr_blsr_u32(nm);
                        }
                    }
                };
                scatter4_plane(tm_p, perms_pos, grps_pos, 1.0f, is_antipodal);
                if (d.has_neg_plane) {
                    scatter4_plane(mat->plane_neg.tiles[tidx], perms_neg, grps_neg, -1.0f, false);
                }
                if (d.has_two_plane) {
                    scatter4_plane(mat->plane_two.tiles[tidx], perms_two, grps_two, 2.0f, false);
                }
            }

            if (per_tile_scale) {
                const float * ts = mat->tile_scales + (size_t) tidx * d.k;
                for (int32_t r = 0; r < d.k; ++r) {
                    const __m128 vs = _mm_set1_ps(ts[r]);
                    const __m128 vt = _mm_load_ps(&tile_out[r * 4]);
                    const __m128 vb = _mm_load_ps(&bout[r * 4]);
                    _mm_store_ps(&bout[r * 4], wr_fmadd_ps_mode<Mode>(vt, vs, vb));
                }
            }
        }

        const int32_t row0 = b * d.k;
        const int32_t rk   = std::min(d.k, d.m - row0);
        for (int32_t r = 0; r < rk; ++r) {
            __m128 v = _mm_load_ps(&bout[r * 4]);
            if (d.scale_mode == WUKONG_RSR_SCALE_PER_ROW) {
                v = _mm_mul_ps(v, _mm_set1_ps(mat->row_scales[row0 + r]));
            }
            WR_ALIGN16 float tmp4[4];
            _mm_store_ps(tmp4, v);
            OUT[0 * out_stride + row0 + r] = tmp4[0];
            OUT[1 * out_stride + row0 + r] = tmp4[1];
            OUT[2 * out_stride + row0 + r] = tmp4[2];
            OUT[3 * out_stride + row0 + r] = tmp4[3];
        }
    }
}

#endif // WUKONG_RSR_HAVE_SSE2

// ============================================================================
// Pure Scalar GEMV & GEMM Implementations
// ============================================================================

template <typename PermT>
static WR_NOINLINE void wr_gemv_f32_scalar_range_impl(
    const wukong_rsr_matrix * GGML_RESTRICT mat,
    const float *             GGML_RESTRICT v,
    float *                   GGML_RESTRICT out,
    int32_t                                 b_begin,
    int32_t                                 b_end) {
    const wukong_rsr_desc & d = mat->desc;
    if (b_begin >= b_end) {
        return;
    }

    const PermT * perms_pos = (const PermT *) mat->plane_pos.perms;
    const PermT * perms_neg = (const PermT *) mat->plane_neg.perms;
    const PermT * perms_two = (const PermT *) mat->plane_two.perms;
    const wukong_rsr_group * grps_pos = mat->plane_pos.groups;
    const wukong_rsr_group * grps_neg = mat->plane_neg.groups;
    const wukong_rsr_group * grps_two = mat->plane_two.groups;

    const bool is_rsrpp = (d.algo == WUKONG_RSR_ALGO_SPLIT_RSRPP ||
                           d.algo == WUKONG_RSR_ALGO_TERNARY_ANTIPODAL_RSRPP ||
                           d.algo == WUKONG_RSR_ALGO_BINARY_RSRPP);
    const bool is_antipodal = (d.algo == WUKONG_RSR_ALGO_TERNARY_ANTIPODAL ||
                               d.algo == WUKONG_RSR_ALGO_TERNARY_ANTIPODAL_RSRPP);
    const bool per_tile_scale = (d.scale_mode == WUKONG_RSR_SCALE_PER_TILE ||
                                 d.scale_mode == WUKONG_RSR_SCALE_PER_GGML_BLOCK);

    float u_buf[1u << WUKONG_RSR_RSRPP_MAX_K];
    const int32_t n_buckets = is_rsrpp ? (1 << d.k) : 0;

    for (int32_t b = b_begin; b < b_end; ++b) {
        float bout[WUKONG_RSR_MAX_K] = {};
        for (int32_t kb = 0; kb < d.num_k_tiles; ++kb) {
            const int32_t tidx = b * d.num_k_tiles + kb;
            const float * v_tile = v + (size_t) kb * d.tile_cols;

            float tile_out[WUKONG_RSR_MAX_K] = {};
            float * acc_dst = per_tile_scale ? tile_out : bout;

            const wukong_rsr_tile_meta & tm_p = mat->plane_pos.tiles[tidx];
            if (is_rsrpp) {
                std::memset(u_buf, 0, (size_t) n_buckets * sizeof(float));
                if (tm_p.n_groups > 0) {
                    const PermT * p = perms_pos + tm_p.perm_offset;
                    const wukong_rsr_group * g = grps_pos + tm_p.group_offset;
                    int32_t start = 0;
                    for (uint32_t gi = 0; gi < tm_p.n_groups; ++gi) {
                        const wukong_rsr_group grp = g[gi];
                        float agg;
                        if (is_antipodal) {
                            const float sp = wr_gather_sum_scalar_t(p, start, (int32_t) grp.pos_end, v_tile);
                            const float sn = wr_gather_sum_scalar_t(p, (int32_t) grp.pos_end, (int32_t) grp.neg_end, v_tile);
                            agg   = sp - sn;
                            start = (int32_t) grp.neg_end;
                        } else {
                            agg   = wr_gather_sum_scalar_t(p, start, (int32_t) grp.pos_end, v_tile);
                            start = (int32_t) grp.pos_end;
                        }
                        if (grp.pos_mask) u_buf[grp.pos_mask] += agg;
                        if (grp.neg_mask) u_buf[grp.neg_mask] -= agg;
                    }
                }
                if (d.has_neg_plane) {
                    const wukong_rsr_tile_meta & tm_n = mat->plane_neg.tiles[tidx];
                    if (tm_n.n_groups > 0) {
                        const PermT * p = perms_neg + tm_n.perm_offset;
                        const wukong_rsr_group * g = grps_neg + tm_n.group_offset;
                        int32_t start = 0;
                        for (uint32_t gi = 0; gi < tm_n.n_groups; ++gi) {
                            const wukong_rsr_group grp = g[gi];
                            const float agg = wr_gather_sum_scalar_t(p, start, (int32_t) grp.pos_end, v_tile);
                            u_buf[grp.pos_mask] -= agg;
                            start = (int32_t) grp.pos_end;
                        }
                    }
                }
                if (d.has_two_plane) {
                    const wukong_rsr_tile_meta & tm_t = mat->plane_two.tiles[tidx];
                    if (tm_t.n_groups > 0) {
                        const PermT * p = perms_two + tm_t.perm_offset;
                        const wukong_rsr_group * g = grps_two + tm_t.group_offset;
                        int32_t start = 0;
                        for (uint32_t gi = 0; gi < tm_t.n_groups; ++gi) {
                            const wukong_rsr_group grp = g[gi];
                            const float agg = wr_gather_sum_scalar_t(p, start, (int32_t) grp.pos_end, v_tile);
                            u_buf[grp.pos_mask] += 2.0f * agg;
                            start = (int32_t) grp.pos_end;
                        }
                    }
                }
                float bf_out[WUKONG_RSR_RSRPP_MAX_K];
                wr_rsrpp_butterfly_scalar(u_buf, d.k, bf_out);
                for (int32_t r = 0; r < d.k; ++r) {
                    acc_dst[r] += bf_out[r];
                }
            } else {
                auto scatter_plane = [&](const wukong_rsr_tile_meta & tm, const PermT * perms_base,
                                         const wukong_rsr_group * grps_base, float sign_mul, bool antipodal) {
                    if (tm.n_groups == 0) return;
                    const PermT * p = perms_base + tm.perm_offset;
                    const wukong_rsr_group * g = grps_base + tm.group_offset;
                    int32_t start = 0;
                    for (uint32_t gi = 0; gi < tm.n_groups; ++gi) {
                        const wukong_rsr_group grp = g[gi];
                        float agg;
                        if (antipodal) {
                            const float sp = wr_gather_sum_scalar_t(p, start, (int32_t) grp.pos_end, v_tile);
                            const float sn = wr_gather_sum_scalar_t(p, (int32_t) grp.pos_end, (int32_t) grp.neg_end, v_tile);
                            agg   = (sp - sn) * sign_mul;
                            start = (int32_t) grp.neg_end;
                        } else {
                            agg   = wr_gather_sum_scalar_t(p, start, (int32_t) grp.pos_end, v_tile) * sign_mul;
                            start = (int32_t) grp.pos_end;
                        }
                        wr_scatter_mask_scalar(grp.pos_mask, grp.neg_mask, agg, acc_dst);
                    }
                };
                scatter_plane(tm_p, perms_pos, grps_pos, 1.0f, is_antipodal);
                if (d.has_neg_plane) {
                    scatter_plane(mat->plane_neg.tiles[tidx], perms_neg, grps_neg, -1.0f, false);
                }
                if (d.has_two_plane) {
                    scatter_plane(mat->plane_two.tiles[tidx], perms_two, grps_two, 2.0f, false);
                }
            }

            if (per_tile_scale) {
                const float * ts = mat->tile_scales + (size_t) tidx * d.k;
                for (int32_t r = 0; r < d.k; ++r) {
                    bout[r] += tile_out[r] * ts[r];
                }
            }
        }

        const int32_t row0 = b * d.k;
        const int32_t rk   = std::min(d.k, d.m - row0);
        for (int32_t r = 0; r < rk; ++r) {
            float val = bout[r];
            if (d.scale_mode == WUKONG_RSR_SCALE_PER_ROW) {
                val *= mat->row_scales[row0 + r];
            }
            out[row0 + r] = val;
        }
    }
}

// Runtime ISA resolver (never selects AVX2/BMI2/AVX512/VNNI)
enum wr_resolved_isa {
    WR_RES_SCALAR = 0,
    WR_RES_SSE2   = 1,
    WR_RES_SSE41  = 2,
    WR_RES_FMA3   = 3,
    WR_RES_XOP4   = 4,
};

static wr_resolved_isa wr_resolve_isa(enum wukong_rsr_isa isa) {
    if (isa == WUKONG_RSR_ISA_SCALAR) {
        return WR_RES_SCALAR;
    }
#if WUKONG_RSR_HAVE_SSE2
    const bool has_xop4  = WUKONG_RSR_CAN_COMPILE_XOP && WUKONG_RSR_CAN_COMPILE_FMA4 &&
                           ggml_cpu_has_xop() && ggml_cpu_has_fma4();
    const bool has_fma3  = WUKONG_RSR_CAN_COMPILE_FMA3 && ggml_cpu_has_fma();
    const bool has_sse41 = WUKONG_RSR_CAN_COMPILE_SSE41 && ggml_cpu_has_avx();
    if (has_xop4) {
        return WR_RES_XOP4;
    }
    if (has_fma3) {
        return WR_RES_FMA3;
    }
    if (has_sse41) {
        return WR_RES_SSE41;
    }
    return WR_RES_SSE2;
#else
    (void) isa;
    return WR_RES_SCALAR;
#endif
}

} // namespace

// ============================================================================
// Public C ABI Implementation
// ============================================================================

struct wukong_rsr_prep_params wukong_rsr_default_prep_params(void) {
    struct wukong_rsr_prep_params p;
    p.k         = 4;
    p.tile_cols = 0;
    p.algo      = WUKONG_RSR_ALGO_TERNARY_ANTIPODAL;
    p.n_threads = 1;
    return p;
}

int wukong_rsr_max_k_for_algo(enum wukong_rsr_algo algo) {
    switch (algo) {
        case WUKONG_RSR_ALGO_SPLIT_SCATTER:
        case WUKONG_RSR_ALGO_BINARY_SCATTER:
            return WUKONG_RSR_MAX_K; // 16
        case WUKONG_RSR_ALGO_SPLIT_RSRPP:
        case WUKONG_RSR_ALGO_BINARY_RSRPP:
        case WUKONG_RSR_ALGO_TERNARY_UNIFIED:
        case WUKONG_RSR_ALGO_TERNARY_ANTIPODAL:
        case WUKONG_RSR_ALGO_TERNARY_ANTIPODAL_RSRPP:
            return WUKONG_RSR_RSRPP_MAX_K; // 10
        default:
            return 0;
    }
}

const char * wukong_rsr_algo_name(enum wukong_rsr_algo algo) {
    switch (algo) {
        case WUKONG_RSR_ALGO_SPLIT_SCATTER:           return "split_scatter";
        case WUKONG_RSR_ALGO_SPLIT_RSRPP:             return "split_rsrpp";
        case WUKONG_RSR_ALGO_TERNARY_UNIFIED:         return "ternary_unified";
        case WUKONG_RSR_ALGO_TERNARY_ANTIPODAL:       return "ternary_antipodal";
        case WUKONG_RSR_ALGO_TERNARY_ANTIPODAL_RSRPP: return "ternary_antipodal_rsrpp";
        case WUKONG_RSR_ALGO_BINARY_SCATTER:          return "binary_scatter";
        case WUKONG_RSR_ALGO_BINARY_RSRPP:            return "binary_rsrpp";
        default:                                      return "unknown";
    }
}

bool wukong_rsr_isa_supported(enum wukong_rsr_isa isa) {
    if (isa == WUKONG_RSR_ISA_AUTO || isa == WUKONG_RSR_ISA_SCALAR) {
        return true;
    }
    if (isa == WUKONG_RSR_ISA_PILEDRIVER) {
        return WUKONG_RSR_HAVE_SSE2 != 0;
    }
    return false;
}

static struct wukong_rsr_matrix * wr_build_matrix_from_i8(
    const int8_t *                       W,
    int32_t                              m,
    int32_t                              n,
    const float *                        scales,
    enum wukong_rsr_scale_mode           scale_mode,
    int32_t                              scale_block_k,
    enum ggml_type                       src_type,
    const struct wukong_rsr_prep_params * in_params) {
    if (!W || m <= 0 || n <= 0) {
        return nullptr;
    }
    const auto t0 = std::chrono::steady_clock::now();

    wukong_rsr_prep_params p = in_params ? *in_params : wukong_rsr_default_prep_params();
    if (p.k <= 0) {
        p.k = 4;
    }
    const int32_t max_k = wukong_rsr_max_k_for_algo(p.algo);
    if (max_k <= 0 || p.k > max_k) {
        return nullptr;
    }

    int32_t tile_cols = p.tile_cols;
    if (scale_mode == WUKONG_RSR_SCALE_PER_TILE || scale_mode == WUKONG_RSR_SCALE_PER_GGML_BLOCK) {
        if (scale_block_k <= 0) {
            return nullptr;
        }
        if (tile_cols <= 0) {
            tile_cols = scale_block_k;
        } else if (tile_cols > scale_block_k || (scale_block_k % tile_cols) != 0) {
            // A K-tile cannot straddle two distinct scale blocks!
            return nullptr;
        }
    } else {
        if (tile_cols <= 0) {
            tile_cols = std::min<int32_t>(n, 4096);
        }
    }
    if (tile_cols > 65535) {
        tile_cols = 65535;
    }

    const int32_t k              = p.k;
    const int32_t num_row_blocks = (m + k - 1) / k;
    const int32_t num_k_tiles    = (n + tile_cols - 1) / tile_cols;
    const int32_t num_tiles      = num_row_blocks * num_k_tiles;
    const uint8_t perm_bytes     = (tile_cols <= 256) ? 1 : 2;

    const bool is_split  = (p.algo == WUKONG_RSR_ALGO_SPLIT_SCATTER || p.algo == WUKONG_RSR_ALGO_SPLIT_RSRPP);
    const bool is_binary = (p.algo == WUKONG_RSR_ALGO_BINARY_SCATTER || p.algo == WUKONG_RSR_ALGO_BINARY_RSRPP);
    const bool is_antip  = (p.algo == WUKONG_RSR_ALGO_TERNARY_ANTIPODAL || p.algo == WUKONG_RSR_ALGO_TERNARY_ANTIPODAL_RSRPP);

    // Scan for nonzeros and +2 values (PQ2_0 / Q2_0)
    uint64_t total_nz = 0;
    bool has_two = false;
    for (int32_t r = 0; r < m; ++r) {
        const int8_t * row = W + (size_t) r * n;
        for (int32_t c = 0; c < n; ++c) {
            const int8_t v = row[c];
            if (v != 0) {
                ++total_nz;
                if (v == 2) {
                    has_two = true;
                }
            }
        }
    }
    if (is_binary && has_two) {
        has_two = false; // pure binary algo ignores +2
    }

    // Check if per-tile scales are actually uniform across all K-blocks in every row (when tile_cols == 0 was auto)
    auto * mat = (wukong_rsr_matrix *) std::calloc(1, sizeof(wukong_rsr_matrix));
    mat->desc.magic           = WUKONG_RSR_MAGIC;
    mat->desc.version         = WUKONG_RSR_VERSION;
    mat->desc.m               = m;
    mat->desc.n               = n;
    mat->desc.k               = k;
    mat->desc.tile_cols       = tile_cols;
    mat->desc.num_row_blocks  = num_row_blocks;
    mat->desc.num_k_tiles     = num_k_tiles;
    mat->desc.num_tiles       = num_tiles;
    mat->desc.algo            = p.algo;
    mat->desc.scale_mode      = scale_mode;
    mat->desc.src_type        = src_type;
    mat->desc.perm_elem_bytes = perm_bytes;
    mat->desc.has_neg_plane   = is_split ? 1 : 0;
    mat->desc.has_two_plane   = has_two ? 1 : 0;

    if (scale_mode == WUKONG_RSR_SCALE_PER_ROW) {
        const size_t n_rs = (size_t) num_row_blocks * k;
        mat->row_scales = (float *) std::calloc(n_rs + 4, sizeof(float));
        for (int32_t r = 0; r < m; ++r) {
            mat->row_scales[r] = scales[r];
        }
    } else if (scale_mode == WUKONG_RSR_SCALE_PER_TILE || scale_mode == WUKONG_RSR_SCALE_PER_GGML_BLOCK) {
        const int32_t n_sb = (n + scale_block_k - 1) / scale_block_k;
        const size_t n_ts = (size_t) num_tiles * k;
        mat->tile_scales = (float *) std::calloc(n_ts + 4, sizeof(float));
        for (int32_t b = 0; b < num_row_blocks; ++b) {
            const int32_t row0 = b * k;
            const int32_t rk   = std::min(k, m - row0);
            for (int32_t kb = 0; kb < num_k_tiles; ++kb) {
                const int32_t col0 = kb * tile_cols;
                const int32_t sb   = col0 / scale_block_k;
                float * dst = mat->tile_scales + ((size_t) b * num_k_tiles + kb) * k;
                for (int32_t r = 0; r < rk; ++r) {
                    dst[r] = scales[(size_t) (row0 + r) * n_sb + sb];
                }
            }
        }
    }

    wr_prep_scratch sc;
    wr_plane_accum acc_pos, acc_neg, acc_two;
    acc_pos.tiles.resize((size_t) num_tiles);
    if (is_split) {
        acc_neg.tiles.resize((size_t) num_tiles);
    }
    if (has_two) {
        acc_two.tiles.resize((size_t) num_tiles);
    }

    for (int32_t b = 0; b < num_row_blocks; ++b) {
        const int32_t row0 = b * k;
        const int32_t rk   = std::min(k, m - row0);
        for (int32_t kb = 0; kb < num_k_tiles; ++kb) {
            const int32_t col0 = kb * tile_cols;
            const int32_t tc   = std::min(tile_cols, n - col0);
            const int32_t tidx = b * num_k_tiles + kb;
            const int8_t * block_w = W + (size_t) row0 * n + col0;

            if (is_binary) {
                wr_prep_binary_tile(block_w, n, rk, tc, k, 1, perm_bytes, sc, acc_pos, tidx);
            } else if (is_split) {
                wr_prep_binary_tile(block_w, n, rk, tc, k,  1, perm_bytes, sc, acc_pos, tidx);
                wr_prep_binary_tile(block_w, n, rk, tc, k, -1, perm_bytes, sc, acc_neg, tidx);
            } else if (is_antip) {
                wr_prep_ternary_antipodal_tile(block_w, n, rk, tc, k, perm_bytes, sc, acc_pos, tidx);
            } else {
                wr_prep_ternary_unified_tile(block_w, n, rk, tc, k, perm_bytes, sc, acc_pos, tidx);
            }
            if (has_two) {
                wr_prep_binary_tile(block_w, n, rk, tc, k, 2, perm_bytes, sc, acc_two, tidx);
            }
        }
    }

    wr_finalize_plane(acc_pos, mat->plane_pos, perm_bytes);
    if (is_split) {
        wr_finalize_plane(acc_neg, mat->plane_neg, perm_bytes);
    }
    if (has_two) {
        wr_finalize_plane(acc_two, mat->plane_two, perm_bytes);
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double prep_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const size_t perm_bytes_tot =
        (mat->plane_pos.n_perms + mat->plane_neg.n_perms + mat->plane_two.n_perms) * (size_t) perm_bytes;
    const size_t grp_bytes_tot =
        (mat->plane_pos.n_groups + mat->plane_neg.n_groups + mat->plane_two.n_groups) * sizeof(wukong_rsr_group);
    const size_t tmeta_bytes_tot =
        (size_t) num_tiles * sizeof(wukong_rsr_tile_meta) * (1u + (is_split ? 1u : 0u) + (has_two ? 1u : 0u));
    size_t scale_bytes_tot = 0;
    if (mat->row_scales) {
        scale_bytes_tot += (size_t) num_row_blocks * k * sizeof(float);
    }
    if (mat->tile_scales) {
        scale_bytes_tot += (size_t) num_tiles * k * sizeof(float);
    }

    const uint64_t total_active = acc_pos.total_active_cols + acc_neg.total_active_cols + acc_two.total_active_cols;
    const uint64_t total_grps   = (uint64_t) (mat->plane_pos.n_groups + mat->plane_neg.n_groups + mat->plane_two.n_groups);

    mat->stats.perm_bytes        = perm_bytes_tot;
    mat->stats.group_bytes       = grp_bytes_tot;
    mat->stats.tile_meta_bytes   = tmeta_bytes_tot;
    mat->stats.scale_bytes       = scale_bytes_tot;
    mat->stats.total_bytes       = sizeof(wukong_rsr_matrix) + perm_bytes_tot + grp_bytes_tot + tmeta_bytes_tot + scale_bytes_tot;
    mat->stats.total_nonzeros    = total_nz;
    mat->stats.total_active_cols = total_active;
    mat->stats.total_groups      = total_grps;
    mat->stats.avg_group_len     = total_grps > 0 ? (double) total_active / (double) total_grps : 0.0;
    mat->stats.bits_per_weight   = ((double) mat->stats.total_bytes * 8.0) / ((double) m * (double) n);
    mat->stats.prep_ms           = prep_ms;

    return mat;
}

struct wukong_rsr_matrix * wukong_rsr_preprocess_i8(
    const int8_t *                       W,
    int32_t                              m,
    int32_t                              n,
    const float *                        scales,
    enum wukong_rsr_scale_mode           scale_mode,
    int32_t                              scale_block_k,
    const struct wukong_rsr_prep_params * params) {
    if (scale_mode == WUKONG_RSR_SCALE_PER_ROW && !scales) {
        return nullptr;
    }
    if ((scale_mode == WUKONG_RSR_SCALE_PER_TILE || scale_mode == WUKONG_RSR_SCALE_PER_GGML_BLOCK) && !scales) {
        return nullptr;
    }
    return wr_build_matrix_from_i8(W, m, n, scales, scale_mode, scale_block_k, GGML_TYPE_I8, params);
}

struct wukong_rsr_matrix * wukong_rsr_preprocess_ggml(
    const void *                         W_ggml,
    enum ggml_type                       src_type,
    int32_t                              m,
    int32_t                              n,
    const struct wukong_rsr_prep_params * params) {
    const int32_t qk = wr_ggml_block_k(src_type);
    if (!W_ggml || qk <= 0 || m <= 0 || n <= 0 || (n % qk) != 0) {
        return nullptr;
    }

    const int32_t nb = n / qk;
    std::vector<int8_t> w_i8((size_t) m * n);
    std::vector<float>  scales((size_t) m * nb);

    const size_t row_bytes = ggml_row_size(src_type, n);
    const uint8_t * base   = (const uint8_t *) W_ggml;

    for (int32_t r = 0; r < m; ++r) {
        const uint8_t * row_ptr = base + (size_t) r * row_bytes;
        int8_t * dst_w = w_i8.data() + (size_t) r * n;
        float *  dst_d = scales.data() + (size_t) r * nb;

        for (int32_t b = 0; b < nb; ++b) {
            switch (src_type) {
                case GGML_TYPE_PTQ1_0:
                    wr_decode_ptq1_0_block(((const block_ptq1_0 *) row_ptr) + b, dst_w + (size_t) b * qk, &dst_d[b]);
                    break;
                case GGML_TYPE_TQ1_0:
                    wr_decode_tq1_0_block(((const block_tq1_0 *) row_ptr) + b, dst_w + (size_t) b * qk, &dst_d[b]);
                    break;
                case GGML_TYPE_TQ2_0:
                    wr_decode_tq2_0_block(((const block_tq2_0 *) row_ptr) + b, dst_w + (size_t) b * qk, &dst_d[b]);
                    break;
                case GGML_TYPE_PQ2_0:
                    wr_decode_pq2_0_block(((const block_pq2_0 *) row_ptr) + b, dst_w + (size_t) b * qk, &dst_d[b]);
                    break;
                case GGML_TYPE_Q2_0:
                    wr_decode_q2_0_block(((const block_q2_0 *) row_ptr) + b, dst_w + (size_t) b * qk, &dst_d[b]);
                    break;
                default:
                    return nullptr;
            }
        }
    }

    // Auto-detect if every block along every row shares an identical scale (allows wider K-tiles when tile_cols==0!)
    wukong_rsr_prep_params p = params ? *params : wukong_rsr_default_prep_params();
    if (p.tile_cols == 0) {
        bool all_row_uniform = true;
        for (int32_t r = 0; r < m && all_row_uniform; ++r) {
            const float d0 = scales[(size_t) r * nb];
            for (int32_t b = 1; b < nb; ++b) {
                if (scales[(size_t) r * nb + b] != d0) {
                    all_row_uniform = false;
                    break;
                }
            }
        }
        if (all_row_uniform) {
            std::vector<float> row_d((size_t) m);
            for (int32_t r = 0; r < m; ++r) {
                row_d[r] = scales[(size_t) r * nb];
            }
            return wr_build_matrix_from_i8(
                w_i8.data(), m, n, row_d.data(), WUKONG_RSR_SCALE_PER_ROW, n, src_type, &p);
        }
    }

    return wr_build_matrix_from_i8(
        w_i8.data(), m, n, scales.data(), WUKONG_RSR_SCALE_PER_GGML_BLOCK, qk, src_type, &p);
}

void wukong_rsr_free(struct wukong_rsr_matrix * mat) {
    if (!mat) {
        return;
    }
    wr_free_plane(mat->plane_pos);
    wr_free_plane(mat->plane_neg);
    wr_free_plane(mat->plane_two);
    std::free(mat->row_scales);
    std::free(mat->tile_scales);
    std::free(mat);
}

void wukong_rsr_get_stats(const struct wukong_rsr_matrix * mat, struct wukong_rsr_stats * out_stats) {
    if (!mat || !out_stats) {
        return;
    }
    *out_stats = mat->stats;
}

size_t wukong_rsr_estimate_bytes(const struct wukong_rsr_matrix * mat) {
    return mat ? mat->stats.total_bytes : 0;
}

static void wr_gemv_f32_range(
    const struct wukong_rsr_matrix * GGML_RESTRICT mat,
    const float *                    GGML_RESTRICT v,
    float *                          GGML_RESTRICT out,
    enum wukong_rsr_isa                            isa,
    int32_t                                        b_begin,
    int32_t                                        b_end) {
    if (b_begin >= b_end) {
        return;
    }
    const wr_resolved_isa risa = wr_resolve_isa(isa);
    const bool u8 = (mat->desc.perm_elem_bytes == 1);

#if WUKONG_RSR_HAVE_SSE2
    switch (risa) {
        case WR_RES_XOP4:
            if (u8) wr_dispatch_gemv_xmm<WR_XMM_XOP4, uint8_t>(mat, v, out, b_begin, b_end);
            else    wr_dispatch_gemv_xmm<WR_XMM_XOP4, uint16_t>(mat, v, out, b_begin, b_end);
            return;
        case WR_RES_FMA3:
            if (u8) wr_dispatch_gemv_xmm<WR_XMM_FMA3, uint8_t>(mat, v, out, b_begin, b_end);
            else    wr_dispatch_gemv_xmm<WR_XMM_FMA3, uint16_t>(mat, v, out, b_begin, b_end);
            return;
        case WR_RES_SSE41:
            if (u8) wr_dispatch_gemv_xmm<WR_XMM_SSE41, uint8_t>(mat, v, out, b_begin, b_end);
            else    wr_dispatch_gemv_xmm<WR_XMM_SSE41, uint16_t>(mat, v, out, b_begin, b_end);
            return;
        case WR_RES_SSE2:
            if (u8) wr_dispatch_gemv_xmm<WR_XMM_SSE2, uint8_t>(mat, v, out, b_begin, b_end);
            else    wr_dispatch_gemv_xmm<WR_XMM_SSE2, uint16_t>(mat, v, out, b_begin, b_end);
            return;
        case WR_RES_SCALAR:
        default:
            break;
    }
#endif
    if (u8) wr_gemv_f32_scalar_range_impl<uint8_t>(mat, v, out, b_begin, b_end);
    else    wr_gemv_f32_scalar_range_impl<uint16_t>(mat, v, out, b_begin, b_end);
}

void wukong_rsr_gemv_f32(
    const struct wukong_rsr_matrix * GGML_RESTRICT mat,
    const float *                    GGML_RESTRICT v,
    float *                          GGML_RESTRICT out,
    enum wukong_rsr_isa                            isa,
    int                                            ith,
    int                                            nth) {
    if (!mat || !v || !out || nth <= 0 || ith < 0 || ith >= nth) {
        return;
    }
    const int32_t b_begin = (mat->desc.num_row_blocks * ith) / nth;
    const int32_t b_end   = (mat->desc.num_row_blocks * (ith + 1)) / nth;
    wr_gemv_f32_range(mat, v, out, isa, b_begin, b_end);
}

void wukong_rsr_gemm_f32(
    const struct wukong_rsr_matrix * GGML_RESTRICT mat,
    const float *                    GGML_RESTRICT V,
    int32_t                                        nr,
    size_t                                         v_stride_floats,
    float *                          GGML_RESTRICT OUT,
    size_t                                         out_stride_floats,
    enum wukong_rsr_isa                            isa,
    int                                            ith,
    int                                            nth) {
    if (!mat || !V || !OUT || nr <= 0 || nth <= 0 || ith < 0 || ith >= nth) {
        return;
    }
    int32_t r = 0;
#if WUKONG_RSR_HAVE_SSE2
    const wr_resolved_isa risa = wr_resolve_isa(isa);
    const bool u8 = (mat->desc.perm_elem_bytes == 1);
    if (risa != WR_RES_SCALAR) {
        for (; r + 3 < nr; r += 4) {
            const float * V4   = V + (size_t) r * v_stride_floats;
            float *       OUT4 = OUT + (size_t) r * out_stride_floats;
            switch (risa) {
                case WR_RES_XOP4:
                    if (u8) wr_gemm4_f32_impl<WR_XMM_XOP4, uint8_t>(mat, V4, v_stride_floats, OUT4, out_stride_floats, ith, nth);
                    else    wr_gemm4_f32_impl<WR_XMM_XOP4, uint16_t>(mat, V4, v_stride_floats, OUT4, out_stride_floats, ith, nth);
                    break;
                case WR_RES_FMA3:
                    if (u8) wr_gemm4_f32_impl<WR_XMM_FMA3, uint8_t>(mat, V4, v_stride_floats, OUT4, out_stride_floats, ith, nth);
                    else    wr_gemm4_f32_impl<WR_XMM_FMA3, uint16_t>(mat, V4, v_stride_floats, OUT4, out_stride_floats, ith, nth);
                    break;
                case WR_RES_SSE41:
                    if (u8) wr_gemm4_f32_impl<WR_XMM_SSE41, uint8_t>(mat, V4, v_stride_floats, OUT4, out_stride_floats, ith, nth);
                    else    wr_gemm4_f32_impl<WR_XMM_SSE41, uint16_t>(mat, V4, v_stride_floats, OUT4, out_stride_floats, ith, nth);
                    break;
                case WR_RES_SSE2:
                default:
                    if (u8) wr_gemm4_f32_impl<WR_XMM_SSE2, uint8_t>(mat, V4, v_stride_floats, OUT4, out_stride_floats, ith, nth);
                    else    wr_gemm4_f32_impl<WR_XMM_SSE2, uint16_t>(mat, V4, v_stride_floats, OUT4, out_stride_floats, ith, nth);
                    break;
            }
        }
    }
#endif
    for (; r < nr; ++r) {
        wukong_rsr_gemv_f32(mat, V + (size_t) r * v_stride_floats, OUT + (size_t) r * out_stride_floats, isa, ith, nth);
    }
}

void wukong_rsr_gemv_q8_0(
    const struct wukong_rsr_matrix * GGML_RESTRICT mat,
    const void *                     GGML_RESTRICT vy_q8_0,
    float *                          GGML_RESTRICT out,
    float *                          GGML_RESTRICT scratch_f32,
    enum wukong_rsr_isa                            isa,
    int                                            ith,
    int                                            nth) {
    if (!mat || !vy_q8_0 || !out) {
        return;
    }
    const int32_t n = mat->desc.n;
    const block_q8_0 * by = (const block_q8_0 *) vy_q8_0;
    const int32_t nb = n / QK8_0;

    static thread_local std::vector<float> tls_v;
    float * vf = scratch_f32;
    if (!vf) {
        if ((int32_t) tls_v.size() < n) {
            tls_v.resize((size_t) n);
        }
        vf = tls_v.data();
    }
    for (int32_t b = 0; b < nb; ++b) {
        const float d = wr_fp16_to_fp32(by[b].d);
        float * dst = vf + (size_t) b * QK8_0;
        for (int32_t j = 0; j < QK8_0; ++j) {
            dst[j] = d * (float) by[b].qs[j];
        }
    }
    wukong_rsr_gemv_f32(mat, vf, out, isa, ith, nth);
}

void wukong_rsr_gemv_q8_K(
    const struct wukong_rsr_matrix * GGML_RESTRICT mat,
    const void *                     GGML_RESTRICT vy_q8_K,
    float *                          GGML_RESTRICT out,
    float *                          GGML_RESTRICT scratch_f32,
    enum wukong_rsr_isa                            isa,
    int                                            ith,
    int                                            nth) {
    if (!mat || !vy_q8_K || !out) {
        return;
    }
    const int32_t n = mat->desc.n;
    const block_q8_K * by = (const block_q8_K *) vy_q8_K;
    const int32_t nb = n / QK_K;

    static thread_local std::vector<float> tls_v;
    float * vf = scratch_f32;
    if (!vf) {
        if ((int32_t) tls_v.size() < n) {
            tls_v.resize((size_t) n);
        }
        vf = tls_v.data();
    }
    for (int32_t b = 0; b < nb; ++b) {
        const float d = by[b].d;
        float * dst = vf + (size_t) b * QK_K;
        for (int32_t j = 0; j < QK_K; ++j) {
            dst[j] = d * (float) by[b].qs[j];
        }
    }
    wukong_rsr_gemv_f32(mat, vf, out, isa, ith, nth);
}

void wukong_rsr_gemv_batch_f32(
    int                                            num_mats,
    const struct wukong_rsr_matrix * const *       mats,
    const float *                    GGML_RESTRICT v,
    float * const *                                outs,
    enum wukong_rsr_isa                            isa,
    int                                            ith,
    int                                            nth) {
    if (num_mats <= 0 || !mats || !v || !outs || nth <= 0 || ith < 0 || ith >= nth) {
        return;
    }
    int32_t total_blocks = 0;
    for (int i = 0; i < num_mats; ++i) {
        total_blocks += mats[i]->desc.num_row_blocks;
    }
    const int32_t flat_begin = (total_blocks * ith) / nth;
    const int32_t flat_end   = (total_blocks * (ith + 1)) / nth;

    int32_t cursor = 0;
    for (int l = 0; l < num_mats; ++l) {
        const wukong_rsr_matrix * m = mats[l];
        const int32_t nb = m->desc.num_row_blocks;
        const int32_t b0 = std::max<int32_t>(0, flat_begin - cursor);
        const int32_t b1 = std::min<int32_t>(nb, flat_end - cursor);
        if (b0 < b1) {
            wr_gemv_f32_range(m, v, outs[l], isa, b0, b1);
        }
        cursor += nb;
    }
}

// ============================================================================
// Scalar Reference Implementations (For Parity Verification)
// ============================================================================

void wukong_rsr_ref_gemv_i8(
    const int8_t *             W,
    int32_t                    m,
    int32_t                    n,
    const float *              scales,
    enum wukong_rsr_scale_mode scale_mode,
    int32_t                    scale_block_k,
    const float *              v,
    float *                    out) {
    const int32_t n_sb = (scale_block_k > 0) ? ((n + scale_block_k - 1) / scale_block_k) : 1;
    for (int32_t r = 0; r < m; ++r) {
        const int8_t * row = W + (size_t) r * n;
        double acc = 0.0;
        if (scale_mode == WUKONG_RSR_SCALE_PER_TILE || scale_mode == WUKONG_RSR_SCALE_PER_GGML_BLOCK) {
            for (int32_t sb = 0; sb < n_sb; ++sb) {
                const int32_t c0 = sb * scale_block_k;
                const int32_t c1 = std::min(n, c0 + scale_block_k);
                double block_sum = 0.0;
                for (int32_t c = c0; c < c1; ++c) {
                    block_sum += (double) row[c] * (double) v[c];
                }
                acc += block_sum * (double) scales[(size_t) r * n_sb + sb];
            }
        } else {
            for (int32_t c = 0; c < n; ++c) {
                acc += (double) row[c] * (double) v[c];
            }
            if (scale_mode == WUKONG_RSR_SCALE_PER_ROW && scales) {
                acc *= (double) scales[r];
            }
        }
        out[r] = (float) acc;
    }
}

void wukong_rsr_ref_gemv_ggml(
    const void *   W_ggml,
    enum ggml_type src_type,
    int32_t        m,
    int32_t        n,
    const float *  v,
    float *        out) {
    const auto * traits = ggml_get_type_traits(src_type);
    const size_t row_bytes = ggml_row_size(src_type, n);
    std::vector<float> row_f32((size_t) n);
    const uint8_t * base = (const uint8_t *) W_ggml;
    for (int32_t r = 0; r < m; ++r) {
        traits->to_float(base + (size_t) r * row_bytes, row_f32.data(), n);
        double acc = 0.0;
        for (int32_t c = 0; c < n; ++c) {
            acc += (double) row_f32[c] * (double) v[c];
        }
        out[r] = (float) acc;
    }
}
