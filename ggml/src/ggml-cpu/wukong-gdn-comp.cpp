#include "wukong-gdn-comp.h"

#include "ggml.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "ggml-topology.h"
#include "simd-mappings.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_AMD64) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#    if defined(__clang__) || !defined(_MSC_VER)
#        include <x86intrin.h>
#    else
#        include <intrin.h>
#    endif
#    define WUKONG_GDN_X86 1
#else
#    define WUKONG_GDN_X86 0
#endif

#if WUKONG_GDN_X86 && (defined(__SSE2__) || defined(_M_AMD64) || defined(_M_X64))
#    define WUKONG_GDN_SIMD_128 1
#else
#    define WUKONG_GDN_SIMD_128 0
#endif

#if WUKONG_GDN_X86 && defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#    define WUKONG_GDN_SIMD_256 1
#else
#    define WUKONG_GDN_SIMD_256 0
#endif

#if WUKONG_GDN_SIMD_128 && (defined(__F16C__) || (WUKONG_GDN_SIMD_256 && defined(_MSC_VER)))
#    define WUKONG_GDN_HAS_F16C 1
#else
#    define WUKONG_GDN_HAS_F16C 0
#endif

#if WUKONG_GDN_SIMD_128
#    if defined(__FMA__)
#        define WUKONG_GDN_FMADD(a, b, c)  _mm_fmadd_ps((a), (b), (c))
#        define WUKONG_GDN_FNMADD(a, b, c) _mm_fnmadd_ps((a), (b), (c))
#    elif defined(__FMA4__)
#        define WUKONG_GDN_FMADD(a, b, c)  _mm_macc_ps((a), (b), (c))
#        define WUKONG_GDN_FNMADD(a, b, c) _mm_nmacc_ps((a), (b), (c))
#    else
#        define WUKONG_GDN_FMADD(a, b, c)  _mm_add_ps(_mm_mul_ps((a), (b)), (c))
#        define WUKONG_GDN_FNMADD(a, b, c) _mm_sub_ps((c), _mm_mul_ps((a), (b)))
#    endif

static inline float wukong_hsum_m128(__m128 v) {
    __m128 sh = _mm_movehl_ps(v, v);
    v         = _mm_add_ps(v, sh);
    sh        = _mm_shuffle_ps(v, v, 0x55);
    v         = _mm_add_ss(v, sh);
    return _mm_cvtss_f32(v);
}

static inline void wukong_load_i8x16_to_f32(
        const int8_t * ptr,
        __m128 & f0, __m128 & f1, __m128 & f2, __m128 & f3) {
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ptr));
#if defined(__SSE4_1__) || defined(__AVX__)
    f0 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(v));
    f1 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(v, 4)));
    f2 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(v, 8)));
    f3 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(v, 12)));
#else
    const __m128i lo = _mm_srai_epi16(_mm_unpacklo_epi8(v, v), 8);
    const __m128i hi = _mm_srai_epi16(_mm_unpackhi_epi8(v, v), 8);
    f0 = _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpacklo_epi16(lo, lo), 16));
    f1 = _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpackhi_epi16(lo, lo), 16));
    f2 = _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpacklo_epi16(hi, hi), 16));
    f3 = _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpackhi_epi16(hi, hi), 16));
#endif
}
#endif // WUKONG_GDN_SIMD_128

// Safe FP16 conversion independent of ggml_table_f32_f16 initialization.
static inline float wukong_fp16_to_fp32_scalar(uint16_t h) {
#if WUKONG_GDN_HAS_F16C
#    if defined(_MSC_VER)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
#    else
    return _cvtsh_ss(h);
#    endif
#else
    return ggml_fp16_to_fp32((ggml_fp16_t) h);
#endif
}

static inline uint16_t wukong_fp32_to_fp16_scalar(float f) {
#if WUKONG_GDN_HAS_F16C
#    if defined(_MSC_VER)
    return (uint16_t) _mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT), 0);
#    else
    return (uint16_t) _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT);
#    endif
#else
    return (uint16_t) ggml_fp32_to_fp16(f);
#endif
}

#if WUKONG_GDN_SIMD_128
static inline __m128 wukong_load_f16x4_to_f32(const uint16_t * ptr) {
#if WUKONG_GDN_HAS_F16C
    return _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(ptr)));
#else
    const __m128i h4       = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(ptr));
    const __m128i zero     = _mm_setzero_si128();
    const __m128i h        = _mm_unpacklo_epi16(h4, zero);
    const __m128i exp_mant = _mm_and_si128(h, _mm_set1_epi32(0x7FFF));
    // Special cases: subnormals (1 <= exp_mant < 0x0400) or Inf/NaN (exp_mant >= 0x7C00)
    const __m128i is_nz    = _mm_cmpgt_epi32(exp_mant, zero);
    const __m128i is_sub   = _mm_and_si128(is_nz, _mm_cmplt_epi32(exp_mant, _mm_set1_epi32(0x0400)));
    const __m128i is_inf   = _mm_cmpgt_epi32(exp_mant, _mm_set1_epi32(0x7BFF));
    if (_mm_movemask_epi8(_mm_or_si128(is_sub, is_inf)) != 0) {
        return _mm_set_ps(
            wukong_fp16_to_fp32_scalar(ptr[3]),
            wukong_fp16_to_fp32_scalar(ptr[2]),
            wukong_fp16_to_fp32_scalar(ptr[1]),
            wukong_fp16_to_fp32_scalar(ptr[0]));
    }
    const __m128i sign = _mm_slli_epi32(_mm_and_si128(h, _mm_set1_epi32(0x8000)), 16);
    const __m128i norm = _mm_and_si128(is_nz, _mm_add_epi32(_mm_slli_epi32(exp_mant, 13), _mm_set1_epi32(0x38000000)));
    return _mm_castsi128_ps(_mm_or_si128(sign, norm));
#endif
}

static inline void wukong_store_f32_to_f16x4(uint16_t * ptr, __m128 v) {
#if WUKONG_GDN_HAS_F16C
    _mm_storel_epi64(reinterpret_cast<__m128i *>(ptr), _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
#else
    const __m128i u        = _mm_castps_si128(v);
    const __m128i zero     = _mm_setzero_si128();
    const __m128i abs_u    = _mm_and_si128(u, _mm_set1_epi32(0x7FFFFFFF));
    const __m128i is_nz    = _mm_cmpgt_epi32(abs_u, zero);
    const __m128i is_small = _mm_and_si128(is_nz, _mm_cmplt_epi32(abs_u, _mm_set1_epi32(0x38800000)));
    const __m128i is_large = _mm_cmpgt_epi32(abs_u, _mm_set1_epi32(0x477FDFFF));
    if (_mm_movemask_epi8(_mm_or_si128(is_small, is_large)) != 0) {
        float tmp[4];
        _mm_storeu_ps(tmp, v);
        ptr[0] = wukong_fp32_to_fp16_scalar(tmp[0]);
        ptr[1] = wukong_fp32_to_fp16_scalar(tmp[1]);
        ptr[2] = wukong_fp32_to_fp16_scalar(tmp[2]);
        ptr[3] = wukong_fp32_to_fp16_scalar(tmp[3]);
        return;
    }
    const __m128i sign     = _mm_and_si128(_mm_srli_epi32(u, 16), _mm_set1_epi32(0x8000));
    const __m128i biased   = _mm_sub_epi32(abs_u, _mm_set1_epi32(0x38000000));
    const __m128i rbit     = _mm_and_si128(_mm_srli_epi32(biased, 13), _mm_set1_epi32(1));
    const __m128i rounded  = _mm_add_epi32(biased, _mm_add_epi32(_mm_set1_epi32(0x0FFF), rbit));
    const __m128i mag16    = _mm_and_si128(is_nz, _mm_srli_epi32(rounded, 13));
    const __m128i res32    = _mm_or_si128(sign, mag16);
    const __m128i se32     = _mm_srai_epi32(_mm_slli_epi32(res32, 16), 16);
    _mm_storel_epi64(reinterpret_cast<__m128i *>(ptr), _mm_packs_epi32(se32, se32));
#endif
}
#endif // WUKONG_GDN_SIMD_128

#if WUKONG_GDN_SIMD_256
#    define WUKONG_GDN_FMADD_256(a, b, c)  _mm256_fmadd_ps((a), (b), (c))
#    define WUKONG_GDN_FNMADD_256(a, b, c) _mm256_fnmadd_ps((a), (b), (c))

static inline float wukong_hsum_m256(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    return wukong_hsum_m128(_mm_add_ps(lo, hi));
}

static inline float wukong_hmax_m256(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55));
    return _mm_cvtss_f32(m);
}

static inline __m256 wukong_load_f16x8_to_f32(const uint16_t * ptr) {
#if WUKONG_GDN_HAS_F16C
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(ptr)));
#else
    const __m128 lo = wukong_load_f16x4_to_f32(ptr);
    const __m128 hi = wukong_load_f16x4_to_f32(ptr + 4);
    return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
#endif
}

static inline void wukong_store_f32_to_f16x8(uint16_t * ptr, __m256 v) {
#if WUKONG_GDN_HAS_F16C
    _mm_storeu_si128(reinterpret_cast<__m128i *>(ptr), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
#else
    wukong_store_f32_to_f16x4(ptr,     _mm256_castps256_ps128(v));
    wukong_store_f32_to_f16x4(ptr + 4, _mm256_extractf128_ps(v, 1));
#endif
}

static inline __m256 wukong_load_i8x8_to_f32(const int8_t * ptr) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(ptr))));
}

static inline void wukong_load_i8x32_to_f32(
        const int8_t * ptr,
        __m256 & f0, __m256 & f1, __m256 & f2, __m256 & f3) {
    const __m256i v  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ptr));
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
    f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
    f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
    f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
}

static inline __m256i wukong_pack_i32x32_to_i8x32(
        __m256i i0, __m256i i1, __m256i i2, __m256i i3) {
    const __m256i p01  = _mm256_packs_epi32(i0, i1);
    const __m256i p23  = _mm256_packs_epi32(i2, i3);
    const __m256i p    = _mm256_packs_epi16(p01, p23);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    return _mm256_permutevar8x32_epi32(p, perm);
}

static inline __m128i wukong_pack_i32x16_to_i8x16(__m256i i0, __m256i i1) {
    const __m256i p01 = _mm256_packs_epi32(i0, i1);
    const __m256i ord = _mm256_permute4x64_epi64(p01, 0xD8);
    return _mm_packs_epi16(_mm256_castsi256_si128(ord), _mm256_extracti128_si256(ord, 1));
}
#endif // WUKONG_GDN_SIMD_256

static inline size_t wukong_align_up(size_t val, size_t align) {
    return (val + align - 1) & ~(align - 1);
}

static inline int wukong_round_even_i8(float x) {
#if WUKONG_GDN_SIMD_128
    const int q = _mm_cvtss_si32(_mm_set_ss(x));
#else
    const int q = (int) std::nearbyintf(x);
#endif
    return q < -127 ? -127 : (q > 127 ? 127 : q);
}

enum wukong_storage_kind {
    WUKONG_ST_FP32 = 0,
    WUKONG_ST_FP16 = 1,
    WUKONG_ST_INT8 = 2,
};

static inline enum wukong_storage_kind wukong_c_storage(enum wukong_gdn_coeff_fmt fmt) {
    switch (fmt) {
        case WUKONG_GDN_COEFF_FP32:            return WUKONG_ST_FP32;
        case WUKONG_GDN_COEFF_FP16:            return WUKONG_ST_FP16;
        case WUKONG_GDN_COEFF_INT8:            return WUKONG_ST_INT8;
        case WUKONG_GDN_COEFF_MIXED_FP16_INT8: return WUKONG_ST_FP16;
        case WUKONG_GDN_COEFF_MIXED_INT8_FP16: return WUKONG_ST_INT8;
    }
    return WUKONG_ST_FP32;
}

static inline enum wukong_storage_kind wukong_b_storage(enum wukong_gdn_coeff_fmt fmt) {
    switch (fmt) {
        case WUKONG_GDN_COEFF_FP32:            return WUKONG_ST_FP32;
        case WUKONG_GDN_COEFF_FP16:            return WUKONG_ST_FP16;
        case WUKONG_GDN_COEFF_INT8:            return WUKONG_ST_INT8;
        case WUKONG_GDN_COEFF_MIXED_FP16_INT8: return WUKONG_ST_INT8;
        case WUKONG_GDN_COEFF_MIXED_INT8_FP16: return WUKONG_ST_FP16;
    }
    return WUKONG_ST_FP32;
}

static inline size_t wukong_elem_size(enum wukong_storage_kind kind) {
    switch (kind) {
        case WUKONG_ST_FP32: return sizeof(float);
        case WUKONG_ST_FP16: return sizeof(uint16_t);
        case WUKONG_ST_INT8: return sizeof(int8_t);
    }
    return sizeof(float);
}

static inline int32_t wukong_effective_rank_res(const struct wukong_gdn_comp_config * cfg) {
    return (cfg->update_mode == WUKONG_GDN_UPDATE_FIXED_ONLY) ? 0 : cfg->rank_res;
}

bool wukong_gdn_comp_compute_head_layout(
        const struct wukong_gdn_comp_config      * cfg,
        struct wukong_gdn_comp_head_layout       * out_layout) {
    if (!cfg || !out_layout) {
        return false;
    }
    if (cfg->d_k <= 0 || cfg->d_v <= 0 ||
        cfg->rank_shared < 0 || cfg->rank_shared > WUKONG_GDN_COMP_MAX_RANK ||
        cfg->rank_res < 0 || cfg->rank_res > WUKONG_GDN_COMP_MAX_RANK) {
        return false;
    }
    const int32_t c = cfg->rank_shared;
    const int32_t r = wukong_effective_rank_res(cfg);
    if (c == 0 && r == 0) {
        return false;
    }
    if (c + r > cfg->d_v) {
        return false;
    }

    const enum wukong_storage_kind c_kind = wukong_c_storage(cfg->coeff_fmt);
    const enum wukong_storage_kind b_kind = wukong_b_storage(cfg->coeff_fmt);
    const bool u_fp16 = (cfg->flags & WUKONG_GDN_FLAG_U_FP16) != 0;

    memset(out_layout, 0, sizeof(*out_layout));

    size_t offset = 0;
    size_t logical = 0;

    // C: [c][d_k]
    out_layout->c_col_stride_bytes = wukong_align_up((size_t) cfg->d_k * wukong_elem_size(c_kind), 16);
    out_layout->c_off              = offset;
    out_layout->c_bytes            = (size_t) c * out_layout->c_col_stride_bytes;
    offset  = wukong_align_up(offset + out_layout->c_bytes, 16);
    logical += (size_t) c * (size_t) cfg->d_k * wukong_elem_size(c_kind);

    if (c_kind == WUKONG_ST_INT8 && c > 0) {
        out_layout->c_scales_off   = offset;
        out_layout->c_scales_bytes = (size_t) c * sizeof(float);
        offset  = wukong_align_up(offset + out_layout->c_scales_bytes, 16);
        logical += (size_t) c * sizeof(float);
    }

    // B: [r][d_k]
    out_layout->b_col_stride_bytes = wukong_align_up((size_t) cfg->d_k * wukong_elem_size(b_kind), 16);
    out_layout->b_off              = offset;
    out_layout->b_bytes            = (size_t) r * out_layout->b_col_stride_bytes;
    offset  = wukong_align_up(offset + out_layout->b_bytes, 16);
    logical += (size_t) r * (size_t) cfg->d_k * wukong_elem_size(b_kind);

    if (b_kind == WUKONG_ST_INT8 && r > 0) {
        out_layout->b_scales_off   = offset;
        out_layout->b_scales_bytes = (size_t) r * sizeof(float);
        offset  = wukong_align_up(offset + out_layout->b_scales_bytes, 16);
        logical += (size_t) r * sizeof(float);
    }

    // U: [r][d_v]
    const size_t u_elem_sz = u_fp16 ? sizeof(uint16_t) : sizeof(float);
    out_layout->u_col_stride_bytes = wukong_align_up((size_t) cfg->d_v * u_elem_sz, 16);
    out_layout->u_off              = offset;
    out_layout->u_bytes            = (size_t) r * out_layout->u_col_stride_bytes;
    offset  = wukong_align_up(offset + out_layout->u_bytes, 64);
    logical += (size_t) r * (size_t) cfg->d_v * u_elem_sz;

    out_layout->logical_bytes = logical;
    if (cfg->flags & WUKONG_GDN_FLAG_CONFLICT_FREE_STRIDE) {
        out_layout->total_bytes = ggml_topology_conflict_free_stride(offset, 64);
    } else {
        out_layout->total_bytes = wukong_align_up(offset, 64);
    }
    return true;
}

size_t wukong_gdn_comp_scratch_floats(const struct wukong_gdn_comp_config * cfg) {
    if (!cfg) {
        return 0;
    }
    const int32_t d_k = cfg->d_k;
    const int32_t d_v = cfg->d_v;
    const int32_t c   = cfg->rank_shared;
    const int32_t r   = wukong_effective_rank_res(cfg);
    // Scratch layout:
    //   p[c], dp[c], c_k[c], c_q[c],
    //   s[r], ds[r], b_k[r], b_q[r], a_q[r],
    //   w[d_v], z[d_k], col_tmp[max(d_k, d_v)],
    //   A[r * d_k], U_fp32[r * d_v], dot_vec[max(d_k, d_v)],
    //   plus padding for 16B alignment.
    const size_t max_d = (size_t) (d_k > d_v ? d_k : d_v);
    const size_t n = (size_t) (4 * c + 6 * r + d_v + d_k) + 2 * max_d + (size_t) r * (size_t) (d_k + d_v) + 64;
    return n;
}

// ============================================================================
// 256-bit AVX2 + FMA3 + F16C & 128-bit SIMD Vector Kernels
// ============================================================================

static inline float vec_dot_f32(int32_t n, const float * a, const float * b) {
    int32_t i = 0;
#if WUKONG_GDN_SIMD_256
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    for (; i + 31 < n; i += 32) {
        acc0 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(a + i +  0), _mm256_loadu_ps(b + i +  0), acc0);
        acc1 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(a + i +  8), _mm256_loadu_ps(b + i +  8), acc1);
        acc2 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), acc2);
        acc3 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), acc3);
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    for (; i + 7 < n; i += 8) {
        acc0 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float sum = wukong_hsum_m256(acc0);
#elif WUKONG_GDN_SIMD_128
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    for (; i + 7 < n; i += 8) {
        acc0 = WUKONG_GDN_FMADD(_mm_loadu_ps(a + i),     _mm_loadu_ps(b + i),     acc0);
        acc1 = WUKONG_GDN_FMADD(_mm_loadu_ps(a + i + 4), _mm_loadu_ps(b + i + 4), acc1);
    }
    for (; i + 3 < n; i += 4) {
        acc0 = WUKONG_GDN_FMADD(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i), acc0);
    }
    float sum = wukong_hsum_m128(_mm_add_ps(acc0, acc1));
#else
    float sum = 0.0f;
#endif
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

// Single-pass dual dot product: dot_a = dot(x, a), dot_b = dot(x, b)
static inline void vec_dual_dot_f32(
        int32_t n, const float * x, const float * a, const float * b,
        float * out_a, float * out_b) {
    int32_t i = 0;
#if WUKONG_GDN_SIMD_256
    __m256 aa0 = _mm256_setzero_ps(), aa1 = _mm256_setzero_ps();
    __m256 ab0 = _mm256_setzero_ps(), ab1 = _mm256_setzero_ps();
    for (; i + 15 < n; i += 16) {
        const __m256 vx0 = _mm256_loadu_ps(x + i);
        const __m256 vx1 = _mm256_loadu_ps(x + i + 8);
        aa0 = WUKONG_GDN_FMADD_256(vx0, _mm256_loadu_ps(a + i),     aa0);
        aa1 = WUKONG_GDN_FMADD_256(vx1, _mm256_loadu_ps(a + i + 8), aa1);
        ab0 = WUKONG_GDN_FMADD_256(vx0, _mm256_loadu_ps(b + i),     ab0);
        ab1 = WUKONG_GDN_FMADD_256(vx1, _mm256_loadu_ps(b + i + 8), ab1);
    }
    for (; i + 7 < n; i += 8) {
        const __m256 vx0 = _mm256_loadu_ps(x + i);
        aa0 = WUKONG_GDN_FMADD_256(vx0, _mm256_loadu_ps(a + i), aa0);
        ab0 = WUKONG_GDN_FMADD_256(vx0, _mm256_loadu_ps(b + i), ab0);
    }
    float sa = wukong_hsum_m256(_mm256_add_ps(aa0, aa1));
    float sb = wukong_hsum_m256(_mm256_add_ps(ab0, ab1));
#elif WUKONG_GDN_SIMD_128
    __m128 aa0 = _mm_setzero_ps(), aa1 = _mm_setzero_ps();
    __m128 ab0 = _mm_setzero_ps(), ab1 = _mm_setzero_ps();
    for (; i + 7 < n; i += 8) {
        const __m128 vx0 = _mm_loadu_ps(x + i);
        const __m128 vx1 = _mm_loadu_ps(x + i + 4);
        aa0 = WUKONG_GDN_FMADD(vx0, _mm_loadu_ps(a + i),     aa0);
        aa1 = WUKONG_GDN_FMADD(vx1, _mm_loadu_ps(a + i + 4), aa1);
        ab0 = WUKONG_GDN_FMADD(vx0, _mm_loadu_ps(b + i),     ab0);
        ab1 = WUKONG_GDN_FMADD(vx1, _mm_loadu_ps(b + i + 4), ab1);
    }
    for (; i + 3 < n; i += 4) {
        const __m128 vx0 = _mm_loadu_ps(x + i);
        aa0 = WUKONG_GDN_FMADD(vx0, _mm_loadu_ps(a + i), aa0);
        ab0 = WUKONG_GDN_FMADD(vx0, _mm_loadu_ps(b + i), ab0);
    }
    float sa = wukong_hsum_m128(_mm_add_ps(aa0, aa1));
    float sb = wukong_hsum_m128(_mm_add_ps(ab0, ab1));
#else
    float sa = 0.0f, sb = 0.0f;
#endif
    for (; i < n; ++i) {
        sa += x[i] * a[i];
        sb += x[i] * b[i];
    }
    *out_a = sa;
    *out_b = sb;
}

static inline void vec_dual_dot_f16_save(
        int32_t n, const uint16_t * x, const float * a, const float * b,
        float * save_f32, float * out_a, float * out_b) {
    int32_t i = 0;
#if WUKONG_GDN_SIMD_256
    __m256 aa0 = _mm256_setzero_ps(), aa1 = _mm256_setzero_ps();
    __m256 ab0 = _mm256_setzero_ps(), ab1 = _mm256_setzero_ps();
    for (; i + 15 < n; i += 16) {
        const __m256 vx0 = wukong_load_f16x8_to_f32(x + i);
        const __m256 vx1 = wukong_load_f16x8_to_f32(x + i + 8);
        _mm256_storeu_ps(save_f32 + i,     vx0);
        _mm256_storeu_ps(save_f32 + i + 8, vx1);
        aa0 = WUKONG_GDN_FMADD_256(vx0, _mm256_loadu_ps(a + i),     aa0);
        aa1 = WUKONG_GDN_FMADD_256(vx1, _mm256_loadu_ps(a + i + 8), aa1);
        ab0 = WUKONG_GDN_FMADD_256(vx0, _mm256_loadu_ps(b + i),     ab0);
        ab1 = WUKONG_GDN_FMADD_256(vx1, _mm256_loadu_ps(b + i + 8), ab1);
    }
    for (; i + 7 < n; i += 8) {
        const __m256 vx0 = wukong_load_f16x8_to_f32(x + i);
        _mm256_storeu_ps(save_f32 + i, vx0);
        aa0 = WUKONG_GDN_FMADD_256(vx0, _mm256_loadu_ps(a + i), aa0);
        ab0 = WUKONG_GDN_FMADD_256(vx0, _mm256_loadu_ps(b + i), ab0);
    }
    float sa = wukong_hsum_m256(_mm256_add_ps(aa0, aa1));
    float sb = wukong_hsum_m256(_mm256_add_ps(ab0, ab1));
#elif WUKONG_GDN_SIMD_128
    __m128 aa0 = _mm_setzero_ps(), aa1 = _mm_setzero_ps();
    __m128 ab0 = _mm_setzero_ps(), ab1 = _mm_setzero_ps();
    for (; i + 7 < n; i += 8) {
        const __m128 vx0 = wukong_load_f16x4_to_f32(x + i);
        const __m128 vx1 = wukong_load_f16x4_to_f32(x + i + 4);
        _mm_storeu_ps(save_f32 + i,     vx0);
        _mm_storeu_ps(save_f32 + i + 4, vx1);
        aa0 = WUKONG_GDN_FMADD(vx0, _mm_loadu_ps(a + i),     aa0);
        aa1 = WUKONG_GDN_FMADD(vx1, _mm_loadu_ps(a + i + 4), aa1);
        ab0 = WUKONG_GDN_FMADD(vx0, _mm_loadu_ps(b + i),     ab0);
        ab1 = WUKONG_GDN_FMADD(vx1, _mm_loadu_ps(b + i + 4), ab1);
    }
    for (; i + 3 < n; i += 4) {
        const __m128 vx0 = wukong_load_f16x4_to_f32(x + i);
        _mm_storeu_ps(save_f32 + i, vx0);
        aa0 = WUKONG_GDN_FMADD(vx0, _mm_loadu_ps(a + i), aa0);
        ab0 = WUKONG_GDN_FMADD(vx0, _mm_loadu_ps(b + i), ab0);
    }
    float sa = wukong_hsum_m128(_mm_add_ps(aa0, aa1));
    float sb = wukong_hsum_m128(_mm_add_ps(ab0, ab1));
#else
    float sa = 0.0f, sb = 0.0f;
#endif
    for (; i < n; ++i) {
        const float xf = wukong_fp16_to_fp32_scalar(x[i]);
        save_f32[i] = xf;
        sa += xf * a[i];
        sb += xf * b[i];
    }
    *out_a = sa;
    *out_b = sb;
}

static inline void vec_dual_dot_i8_save(
        int32_t n, const int8_t * qx, float scale, const float * a, const float * b,
        float * save_raw_f32, float * out_a, float * out_b) {
    int32_t i = 0;
#if WUKONG_GDN_SIMD_256
    __m256 aa0 = _mm256_setzero_ps(), aa1 = _mm256_setzero_ps();
    __m256 ab0 = _mm256_setzero_ps(), ab1 = _mm256_setzero_ps();
    for (; i + 31 < n; i += 32) {
        __m256 f0, f1, f2, f3;
        wukong_load_i8x32_to_f32(qx + i, f0, f1, f2, f3);
        _mm256_storeu_ps(save_raw_f32 + i +  0, f0);
        _mm256_storeu_ps(save_raw_f32 + i +  8, f1);
        _mm256_storeu_ps(save_raw_f32 + i + 16, f2);
        _mm256_storeu_ps(save_raw_f32 + i + 24, f3);

        aa0 = WUKONG_GDN_FMADD_256(f0, _mm256_loadu_ps(a + i +  0), aa0);
        aa1 = WUKONG_GDN_FMADD_256(f1, _mm256_loadu_ps(a + i +  8), aa1);
        aa0 = WUKONG_GDN_FMADD_256(f2, _mm256_loadu_ps(a + i + 16), aa0);
        aa1 = WUKONG_GDN_FMADD_256(f3, _mm256_loadu_ps(a + i + 24), aa1);

        ab0 = WUKONG_GDN_FMADD_256(f0, _mm256_loadu_ps(b + i +  0), ab0);
        ab1 = WUKONG_GDN_FMADD_256(f1, _mm256_loadu_ps(b + i +  8), ab1);
        ab0 = WUKONG_GDN_FMADD_256(f2, _mm256_loadu_ps(b + i + 16), ab0);
        ab1 = WUKONG_GDN_FMADD_256(f3, _mm256_loadu_ps(b + i + 24), ab1);
    }
    for (; i + 7 < n; i += 8) {
        const __m256 f0 = wukong_load_i8x8_to_f32(qx + i);
        _mm256_storeu_ps(save_raw_f32 + i, f0);
        aa0 = WUKONG_GDN_FMADD_256(f0, _mm256_loadu_ps(a + i), aa0);
        ab0 = WUKONG_GDN_FMADD_256(f0, _mm256_loadu_ps(b + i), ab0);
    }
    float sa = wukong_hsum_m256(_mm256_add_ps(aa0, aa1));
    float sb = wukong_hsum_m256(_mm256_add_ps(ab0, ab1));
#elif WUKONG_GDN_SIMD_128
    __m128 aa0 = _mm_setzero_ps(), aa1 = _mm_setzero_ps();
    __m128 ab0 = _mm_setzero_ps(), ab1 = _mm_setzero_ps();
    for (; i + 15 < n; i += 16) {
        __m128 f0, f1, f2, f3;
        wukong_load_i8x16_to_f32(qx + i, f0, f1, f2, f3);
        _mm_storeu_ps(save_raw_f32 + i +  0, f0);
        _mm_storeu_ps(save_raw_f32 + i +  4, f1);
        _mm_storeu_ps(save_raw_f32 + i +  8, f2);
        _mm_storeu_ps(save_raw_f32 + i + 12, f3);

        aa0 = WUKONG_GDN_FMADD(f0, _mm_loadu_ps(a + i +  0), aa0);
        aa1 = WUKONG_GDN_FMADD(f1, _mm_loadu_ps(a + i +  4), aa1);
        aa0 = WUKONG_GDN_FMADD(f2, _mm_loadu_ps(a + i +  8), aa0);
        aa1 = WUKONG_GDN_FMADD(f3, _mm_loadu_ps(a + i + 12), aa1);

        ab0 = WUKONG_GDN_FMADD(f0, _mm_loadu_ps(b + i +  0), ab0);
        ab1 = WUKONG_GDN_FMADD(f1, _mm_loadu_ps(b + i +  4), ab1);
        ab0 = WUKONG_GDN_FMADD(f2, _mm_loadu_ps(b + i +  8), ab0);
        ab1 = WUKONG_GDN_FMADD(f3, _mm_loadu_ps(b + i + 12), ab1);
    }
    float sa = wukong_hsum_m128(_mm_add_ps(aa0, aa1));
    float sb = wukong_hsum_m128(_mm_add_ps(ab0, ab1));
#else
    float sa = 0.0f, sb = 0.0f;
#endif
    for (; i < n; ++i) {
        const float xf = (float) qx[i];
        save_raw_f32[i] = xf;
        sa += xf * a[i];
        sb += xf * b[i];
    }
    *out_a = sa * scale;
    *out_b = sb * scale;
}

// Project x onto ncols columns (stride_floats apart): out[j] = dot(cols[j], x).
// Batches 8/4 columns at a time in 256-bit registers (or 4 columns in 128-bit registers) to reuse loads of x.
static void mat_t_vec_f32(
        int32_t d, int32_t ncols, const float * cols, int32_t stride_floats,
        const float * x, float * out) {
    int32_t j = 0;
#if WUKONG_GDN_SIMD_256
    for (; j + 7 < ncols; j += 8) {
        const float * c0 = cols + (size_t) (j + 0) * stride_floats;
        const float * c1 = cols + (size_t) (j + 1) * stride_floats;
        const float * c2 = cols + (size_t) (j + 2) * stride_floats;
        const float * c3 = cols + (size_t) (j + 3) * stride_floats;
        const float * c4 = cols + (size_t) (j + 4) * stride_floats;
        const float * c5 = cols + (size_t) (j + 5) * stride_floats;
        const float * c6 = cols + (size_t) (j + 6) * stride_floats;
        const float * c7 = cols + (size_t) (j + 7) * stride_floats;
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        __m256 s4 = _mm256_setzero_ps(), s5 = _mm256_setzero_ps();
        __m256 s6 = _mm256_setzero_ps(), s7 = _mm256_setzero_ps();
        int32_t i = 0;
        for (; i + 7 < d; i += 8) {
            const __m256 vx = _mm256_loadu_ps(x + i);
            s0 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(c0 + i), vx, s0);
            s1 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(c1 + i), vx, s1);
            s2 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(c2 + i), vx, s2);
            s3 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(c3 + i), vx, s3);
            s4 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(c4 + i), vx, s4);
            s5 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(c5 + i), vx, s5);
            s6 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(c6 + i), vx, s6);
            s7 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(c7 + i), vx, s7);
        }
        float f0 = wukong_hsum_m256(s0), f1 = wukong_hsum_m256(s1);
        float f2 = wukong_hsum_m256(s2), f3 = wukong_hsum_m256(s3);
        float f4 = wukong_hsum_m256(s4), f5 = wukong_hsum_m256(s5);
        float f6 = wukong_hsum_m256(s6), f7 = wukong_hsum_m256(s7);
        for (; i < d; ++i) {
            const float xv = x[i];
            f0 += c0[i] * xv; f1 += c1[i] * xv;
            f2 += c2[i] * xv; f3 += c3[i] * xv;
            f4 += c4[i] * xv; f5 += c5[i] * xv;
            f6 += c6[i] * xv; f7 += c7[i] * xv;
        }
        out[j + 0] = f0; out[j + 1] = f1;
        out[j + 2] = f2; out[j + 3] = f3;
        out[j + 4] = f4; out[j + 5] = f5;
        out[j + 6] = f6; out[j + 7] = f7;
    }
    for (; j + 3 < ncols; j += 4) {
        const float * c0 = cols + (size_t) (j + 0) * stride_floats;
        const float * c1 = cols + (size_t) (j + 1) * stride_floats;
        const float * c2 = cols + (size_t) (j + 2) * stride_floats;
        const float * c3 = cols + (size_t) (j + 3) * stride_floats;
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        int32_t i = 0;
        for (; i + 7 < d; i += 8) {
            const __m256 vx = _mm256_loadu_ps(x + i);
            s0 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(c0 + i), vx, s0);
            s1 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(c1 + i), vx, s1);
            s2 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(c2 + i), vx, s2);
            s3 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(c3 + i), vx, s3);
        }
        float f0 = wukong_hsum_m256(s0);
        float f1 = wukong_hsum_m256(s1);
        float f2 = wukong_hsum_m256(s2);
        float f3 = wukong_hsum_m256(s3);
        for (; i < d; ++i) {
            const float xv = x[i];
            f0 += c0[i] * xv;
            f1 += c1[i] * xv;
            f2 += c2[i] * xv;
            f3 += c3[i] * xv;
        }
        out[j + 0] = f0;
        out[j + 1] = f1;
        out[j + 2] = f2;
        out[j + 3] = f3;
    }
#elif WUKONG_GDN_SIMD_128
    for (; j + 3 < ncols; j += 4) {
        const float * c0 = cols + (size_t) (j + 0) * stride_floats;
        const float * c1 = cols + (size_t) (j + 1) * stride_floats;
        const float * c2 = cols + (size_t) (j + 2) * stride_floats;
        const float * c3 = cols + (size_t) (j + 3) * stride_floats;
        __m128 s0 = _mm_setzero_ps(), s1 = _mm_setzero_ps();
        __m128 s2 = _mm_setzero_ps(), s3 = _mm_setzero_ps();
        int32_t i = 0;
        for (; i + 3 < d; i += 4) {
            const __m128 vx = _mm_loadu_ps(x + i);
            s0 = WUKONG_GDN_FMADD(_mm_loadu_ps(c0 + i), vx, s0);
            s1 = WUKONG_GDN_FMADD(_mm_loadu_ps(c1 + i), vx, s1);
            s2 = WUKONG_GDN_FMADD(_mm_loadu_ps(c2 + i), vx, s2);
            s3 = WUKONG_GDN_FMADD(_mm_loadu_ps(c3 + i), vx, s3);
        }
        float f0 = wukong_hsum_m128(s0);
        float f1 = wukong_hsum_m128(s1);
        float f2 = wukong_hsum_m128(s2);
        float f3 = wukong_hsum_m128(s3);
        for (; i < d; ++i) {
            const float xv = x[i];
            f0 += c0[i] * xv;
            f1 += c1[i] * xv;
            f2 += c2[i] * xv;
            f3 += c3[i] * xv;
        }
        out[j + 0] = f0;
        out[j + 1] = f1;
        out[j + 2] = f2;
        out[j + 3] = f3;
    }
#endif
    for (; j < ncols; ++j) {
        out[j] = vec_dot_f32(d, cols + (size_t) j * stride_floats, x);
    }
}

// dst += cols * coeffs (4 columns batched in registers)
static void mat_vec_acc_f32(
        int32_t d, int32_t ncols, const float * cols, int32_t stride_floats,
        const float * coeffs, float * dst) {
    int32_t j = 0;
#if WUKONG_GDN_SIMD_256
    for (; j + 3 < ncols; j += 4) {
        const float * c0 = cols + (size_t) (j + 0) * stride_floats;
        const float * c1 = cols + (size_t) (j + 1) * stride_floats;
        const float * c2 = cols + (size_t) (j + 2) * stride_floats;
        const float * c3 = cols + (size_t) (j + 3) * stride_floats;
        const __m256 k0 = _mm256_set1_ps(coeffs[j + 0]);
        const __m256 k1 = _mm256_set1_ps(coeffs[j + 1]);
        const __m256 k2 = _mm256_set1_ps(coeffs[j + 2]);
        const __m256 k3 = _mm256_set1_ps(coeffs[j + 3]);
        int32_t i = 0;
        for (; i + 15 < d; i += 16) {
            __m256 vd0 = _mm256_loadu_ps(dst + i);
            __m256 vd1 = _mm256_loadu_ps(dst + i + 8);
            vd0 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(c0 + i),     k0, vd0);
            vd1 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(c0 + i + 8), k0, vd1);
            vd0 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(c1 + i),     k1, vd0);
            vd1 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(c1 + i + 8), k1, vd1);
            vd0 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(c2 + i),     k2, vd0);
            vd1 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(c2 + i + 8), k2, vd1);
            vd0 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(c3 + i),     k3, vd0);
            vd1 = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(c3 + i + 8), k3, vd1);
            _mm256_storeu_ps(dst + i,     vd0);
            _mm256_storeu_ps(dst + i + 8, vd1);
        }
        for (; i + 7 < d; i += 8) {
            __m256 vd = _mm256_loadu_ps(dst + i);
            vd = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(c0 + i), k0, vd);
            vd = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(c1 + i), k1, vd);
            vd = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(c2 + i), k2, vd);
            vd = WUKONG_GDN_FMADD_256(_mm256_loadu_ps(c3 + i), k3, vd);
            _mm256_storeu_ps(dst + i, vd);
        }
        for (; i < d; ++i) {
            dst[i] += c0[i] * coeffs[j + 0] + c1[i] * coeffs[j + 1] +
                      c2[i] * coeffs[j + 2] + c3[i] * coeffs[j + 3];
        }
    }
#elif WUKONG_GDN_SIMD_128
    for (; j + 3 < ncols; j += 4) {
        const float * c0 = cols + (size_t) (j + 0) * stride_floats;
        const float * c1 = cols + (size_t) (j + 1) * stride_floats;
        const float * c2 = cols + (size_t) (j + 2) * stride_floats;
        const float * c3 = cols + (size_t) (j + 3) * stride_floats;
        const __m128 k0 = _mm_set1_ps(coeffs[j + 0]);
        const __m128 k1 = _mm_set1_ps(coeffs[j + 1]);
        const __m128 k2 = _mm_set1_ps(coeffs[j + 2]);
        const __m128 k3 = _mm_set1_ps(coeffs[j + 3]);
        int32_t i = 0;
        for (; i + 3 < d; i += 4) {
            __m128 vd = _mm_loadu_ps(dst + i);
            vd = WUKONG_GDN_FMADD(_mm_loadu_ps(c0 + i), k0, vd);
            vd = WUKONG_GDN_FMADD(_mm_loadu_ps(c1 + i), k1, vd);
            vd = WUKONG_GDN_FMADD(_mm_loadu_ps(c2 + i), k2, vd);
            vd = WUKONG_GDN_FMADD(_mm_loadu_ps(c3 + i), k3, vd);
            _mm_storeu_ps(dst + i, vd);
        }
        for (; i < d; ++i) {
            dst[i] += c0[i] * coeffs[j + 0] + c1[i] * coeffs[j + 1] +
                      c2[i] * coeffs[j + 2] + c3[i] * coeffs[j + 3];
        }
    }
#endif
    for (; j < ncols; ++j) {
        const float * cj = cols + (size_t) j * stride_floats;
        const float kj   = coeffs[j];
        int32_t i = 0;
#if WUKONG_GDN_SIMD_256
        const __m256 vk = _mm256_set1_ps(kj);
        for (; i + 15 < d; i += 16) {
            _mm256_storeu_ps(dst + i,     WUKONG_GDN_FMADD_256(_mm256_loadu_ps(cj + i),     vk, _mm256_loadu_ps(dst + i)));
            _mm256_storeu_ps(dst + i + 8, WUKONG_GDN_FMADD_256(_mm256_loadu_ps(cj + i + 8), vk, _mm256_loadu_ps(dst + i + 8)));
        }
        for (; i + 7 < d; i += 8) {
            _mm256_storeu_ps(dst + i, WUKONG_GDN_FMADD_256(_mm256_loadu_ps(cj + i), vk, _mm256_loadu_ps(dst + i)));
        }
#elif WUKONG_GDN_SIMD_128
        const __m128 vk = _mm_set1_ps(kj);
        for (; i + 3 < d; i += 4) {
            _mm_storeu_ps(dst + i, WUKONG_GDN_FMADD(_mm_loadu_ps(cj + i), vk, _mm_loadu_ps(dst + i)));
        }
#endif
        for (; i < d; ++i) {
            dst[i] += cj[i] * kj;
        }
    }
}

// dst -= cols * coeffs (4 columns batched in registers)
static void mat_vec_sub_f32(
        int32_t d, int32_t ncols, const float * cols, int32_t stride_floats,
        const float * coeffs, float * dst) {
    int32_t j = 0;
#if WUKONG_GDN_SIMD_256
    for (; j + 3 < ncols; j += 4) {
        const float * c0 = cols + (size_t) (j + 0) * stride_floats;
        const float * c1 = cols + (size_t) (j + 1) * stride_floats;
        const float * c2 = cols + (size_t) (j + 2) * stride_floats;
        const float * c3 = cols + (size_t) (j + 3) * stride_floats;
        const __m256 k0 = _mm256_set1_ps(coeffs[j + 0]);
        const __m256 k1 = _mm256_set1_ps(coeffs[j + 1]);
        const __m256 k2 = _mm256_set1_ps(coeffs[j + 2]);
        const __m256 k3 = _mm256_set1_ps(coeffs[j + 3]);
        int32_t i = 0;
        for (; i + 15 < d; i += 16) {
            __m256 vd0 = _mm256_loadu_ps(dst + i);
            __m256 vd1 = _mm256_loadu_ps(dst + i + 8);
            vd0 = WUKONG_GDN_FNMADD_256(_mm256_loadu_ps(c0 + i),     k0, vd0);
            vd1 = WUKONG_GDN_FNMADD_256(_mm256_loadu_ps(c0 + i + 8), k0, vd1);
            vd0 = WUKONG_GDN_FNMADD_256(_mm256_loadu_ps(c1 + i),     k1, vd0);
            vd1 = WUKONG_GDN_FNMADD_256(_mm256_loadu_ps(c1 + i + 8), k1, vd1);
            vd0 = WUKONG_GDN_FNMADD_256(_mm256_loadu_ps(c2 + i),     k2, vd0);
            vd1 = WUKONG_GDN_FNMADD_256(_mm256_loadu_ps(c2 + i + 8), k2, vd1);
            vd0 = WUKONG_GDN_FNMADD_256(_mm256_loadu_ps(c3 + i),     k3, vd0);
            vd1 = WUKONG_GDN_FNMADD_256(_mm256_loadu_ps(c3 + i + 8), k3, vd1);
            _mm256_storeu_ps(dst + i,     vd0);
            _mm256_storeu_ps(dst + i + 8, vd1);
        }
        for (; i + 7 < d; i += 8) {
            __m256 vd = _mm256_loadu_ps(dst + i);
            vd = WUKONG_GDN_FNMADD_256(_mm256_loadu_ps(c0 + i), k0, vd);
            vd = WUKONG_GDN_FNMADD_256(_mm256_loadu_ps(c1 + i), k1, vd);
            vd = WUKONG_GDN_FNMADD_256(_mm256_loadu_ps(c2 + i), k2, vd);
            vd = WUKONG_GDN_FNMADD_256(_mm256_loadu_ps(c3 + i), k3, vd);
            _mm256_storeu_ps(dst + i, vd);
        }
        for (; i < d; ++i) {
            dst[i] -= c0[i] * coeffs[j + 0] + c1[i] * coeffs[j + 1] +
                      c2[i] * coeffs[j + 2] + c3[i] * coeffs[j + 3];
        }
    }
#elif WUKONG_GDN_SIMD_128
    for (; j + 3 < ncols; j += 4) {
        const float * c0 = cols + (size_t) (j + 0) * stride_floats;
        const float * c1 = cols + (size_t) (j + 1) * stride_floats;
        const float * c2 = cols + (size_t) (j + 2) * stride_floats;
        const float * c3 = cols + (size_t) (j + 3) * stride_floats;
        const __m128 k0 = _mm_set1_ps(coeffs[j + 0]);
        const __m128 k1 = _mm_set1_ps(coeffs[j + 1]);
        const __m128 k2 = _mm_set1_ps(coeffs[j + 2]);
        const __m128 k3 = _mm_set1_ps(coeffs[j + 3]);
        int32_t i = 0;
        for (; i + 3 < d; i += 4) {
            __m128 vd = _mm_loadu_ps(dst + i);
            vd = WUKONG_GDN_FNMADD(_mm_loadu_ps(c0 + i), k0, vd);
            vd = WUKONG_GDN_FNMADD(_mm_loadu_ps(c1 + i), k1, vd);
            vd = WUKONG_GDN_FNMADD(_mm_loadu_ps(c2 + i), k2, vd);
            vd = WUKONG_GDN_FNMADD(_mm_loadu_ps(c3 + i), k3, vd);
            _mm_storeu_ps(dst + i, vd);
        }
        for (; i < d; ++i) {
            dst[i] -= c0[i] * coeffs[j + 0] + c1[i] * coeffs[j + 1] +
                      c2[i] * coeffs[j + 2] + c3[i] * coeffs[j + 3];
        }
    }
#endif
    for (; j < ncols; ++j) {
        const float * cj = cols + (size_t) j * stride_floats;
        const float kj   = coeffs[j];
        int32_t i = 0;
#if WUKONG_GDN_SIMD_256
        const __m256 vk = _mm256_set1_ps(kj);
        for (; i + 15 < d; i += 16) {
            _mm256_storeu_ps(dst + i,     WUKONG_GDN_FNMADD_256(_mm256_loadu_ps(cj + i),     vk, _mm256_loadu_ps(dst + i)));
            _mm256_storeu_ps(dst + i + 8, WUKONG_GDN_FNMADD_256(_mm256_loadu_ps(cj + i + 8), vk, _mm256_loadu_ps(dst + i + 8)));
        }
        for (; i + 7 < d; i += 8) {
            _mm256_storeu_ps(dst + i, WUKONG_GDN_FNMADD_256(_mm256_loadu_ps(cj + i), vk, _mm256_loadu_ps(dst + i)));
        }
#elif WUKONG_GDN_SIMD_128
        const __m128 vk = _mm_set1_ps(kj);
        for (; i + 3 < d; i += 4) {
            _mm_storeu_ps(dst + i, WUKONG_GDN_FNMADD(_mm_loadu_ps(cj + i), vk, _mm_loadu_ps(dst + i)));
        }
#endif
        for (; i < d; ++i) {
            dst[i] -= cj[i] * kj;
        }
    }
}

// Column update: dst = alpha * src + delta * k
static void update_col_f32_to_f32(int32_t n, float * dst, const float * src, const float * k, float alpha, float delta) {
    int32_t i = 0;
#if WUKONG_GDN_SIMD_256
    const __m256 va = _mm256_set1_ps(alpha);
    const __m256 vd = _mm256_set1_ps(delta);
    for (; i + 15 < n; i += 16) {
        const __m256 s0 = _mm256_mul_ps(va, _mm256_loadu_ps(src + i));
        const __m256 s1 = _mm256_mul_ps(va, _mm256_loadu_ps(src + i + 8));
        _mm256_storeu_ps(dst + i,     WUKONG_GDN_FMADD_256(vd, _mm256_loadu_ps(k + i),     s0));
        _mm256_storeu_ps(dst + i + 8, WUKONG_GDN_FMADD_256(vd, _mm256_loadu_ps(k + i + 8), s1));
    }
    for (; i + 7 < n; i += 8) {
        const __m256 s = _mm256_mul_ps(va, _mm256_loadu_ps(src + i));
        _mm256_storeu_ps(dst + i, WUKONG_GDN_FMADD_256(vd, _mm256_loadu_ps(k + i), s));
    }
#elif WUKONG_GDN_SIMD_128
    const __m128 va = _mm_set1_ps(alpha);
    const __m128 vd = _mm_set1_ps(delta);
    for (; i + 3 < n; i += 4) {
        const __m128 s = _mm_mul_ps(va, _mm_loadu_ps(src + i));
        _mm_storeu_ps(dst + i, WUKONG_GDN_FMADD(vd, _mm_loadu_ps(k + i), s));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = alpha * src[i] + delta * k[i];
    }
}

static void update_col_f32_to_f16(int32_t n, uint16_t * dst, const float * src, const float * k, float alpha, float delta) {
    int32_t i = 0;
#if WUKONG_GDN_SIMD_256
    const __m256 va = _mm256_set1_ps(alpha);
    const __m256 vd = _mm256_set1_ps(delta);
    for (; i + 15 < n; i += 16) {
        const __m256 s0 = _mm256_mul_ps(va, _mm256_loadu_ps(src + i));
        const __m256 s1 = _mm256_mul_ps(va, _mm256_loadu_ps(src + i + 8));
        wukong_store_f32_to_f16x8(dst + i,     WUKONG_GDN_FMADD_256(vd, _mm256_loadu_ps(k + i),     s0));
        wukong_store_f32_to_f16x8(dst + i + 8, WUKONG_GDN_FMADD_256(vd, _mm256_loadu_ps(k + i + 8), s1));
    }
    for (; i + 7 < n; i += 8) {
        const __m256 s = _mm256_mul_ps(va, _mm256_loadu_ps(src + i));
        wukong_store_f32_to_f16x8(dst + i, WUKONG_GDN_FMADD_256(vd, _mm256_loadu_ps(k + i), s));
    }
#elif WUKONG_GDN_SIMD_128
    const __m128 va = _mm_set1_ps(alpha);
    const __m128 vd = _mm_set1_ps(delta);
    for (; i + 3 < n; i += 4) {
        const __m128 s = _mm_mul_ps(va, _mm_loadu_ps(src + i));
        wukong_store_f32_to_f16x4(dst + i, WUKONG_GDN_FMADD(vd, _mm_loadu_ps(k + i), s));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = wukong_fp32_to_fp16_scalar(alpha * src[i] + delta * k[i]);
    }
}

static void update_col_raw_f32_to_i8(
        int32_t n, int8_t * dst, float * io_scale,
        float * raw_f32_inplace, const float * k, float alpha, float delta) {
    const float alpha_scale = alpha * (*io_scale);
    float max_abs = 0.0f;
    int32_t i = 0;
#if WUKONG_GDN_SIMD_256
    const __m256 vas       = _mm256_set1_ps(alpha_scale);
    const __m256 vd        = _mm256_set1_ps(delta);
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 vmax0 = _mm256_setzero_ps();
    __m256 vmax1 = _mm256_setzero_ps();
    for (; i + 31 < n; i += 32) {
        const __m256 r0 = WUKONG_GDN_FMADD_256(vd, _mm256_loadu_ps(k + i +  0), _mm256_mul_ps(vas, _mm256_loadu_ps(raw_f32_inplace + i +  0)));
        const __m256 r1 = WUKONG_GDN_FMADD_256(vd, _mm256_loadu_ps(k + i +  8), _mm256_mul_ps(vas, _mm256_loadu_ps(raw_f32_inplace + i +  8)));
        const __m256 r2 = WUKONG_GDN_FMADD_256(vd, _mm256_loadu_ps(k + i + 16), _mm256_mul_ps(vas, _mm256_loadu_ps(raw_f32_inplace + i + 16)));
        const __m256 r3 = WUKONG_GDN_FMADD_256(vd, _mm256_loadu_ps(k + i + 24), _mm256_mul_ps(vas, _mm256_loadu_ps(raw_f32_inplace + i + 24)));
        _mm256_storeu_ps(raw_f32_inplace + i +  0, r0);
        _mm256_storeu_ps(raw_f32_inplace + i +  8, r1);
        _mm256_storeu_ps(raw_f32_inplace + i + 16, r2);
        _mm256_storeu_ps(raw_f32_inplace + i + 24, r3);
        vmax0 = _mm256_max_ps(vmax0, _mm256_andnot_ps(sign_mask, r0));
        vmax1 = _mm256_max_ps(vmax1, _mm256_andnot_ps(sign_mask, r1));
        vmax0 = _mm256_max_ps(vmax0, _mm256_andnot_ps(sign_mask, r2));
        vmax1 = _mm256_max_ps(vmax1, _mm256_andnot_ps(sign_mask, r3));
    }
    for (; i + 7 < n; i += 8) {
        const __m256 r0 = WUKONG_GDN_FMADD_256(vd, _mm256_loadu_ps(k + i), _mm256_mul_ps(vas, _mm256_loadu_ps(raw_f32_inplace + i)));
        _mm256_storeu_ps(raw_f32_inplace + i, r0);
        vmax0 = _mm256_max_ps(vmax0, _mm256_andnot_ps(sign_mask, r0));
    }
    max_abs = wukong_hmax_m256(_mm256_max_ps(vmax0, vmax1));
#elif WUKONG_GDN_SIMD_128
    const __m128 vas       = _mm_set1_ps(alpha_scale);
    const __m128 vd        = _mm_set1_ps(delta);
    const __m128 sign_mask = _mm_set1_ps(-0.0f);
    __m128 vmax = _mm_setzero_ps();
    for (; i + 15 < n; i += 16) {
        const __m128 r0 = WUKONG_GDN_FMADD(vd, _mm_loadu_ps(k + i +  0), _mm_mul_ps(vas, _mm_loadu_ps(raw_f32_inplace + i +  0)));
        const __m128 r1 = WUKONG_GDN_FMADD(vd, _mm_loadu_ps(k + i +  4), _mm_mul_ps(vas, _mm_loadu_ps(raw_f32_inplace + i +  4)));
        const __m128 r2 = WUKONG_GDN_FMADD(vd, _mm_loadu_ps(k + i +  8), _mm_mul_ps(vas, _mm_loadu_ps(raw_f32_inplace + i +  8)));
        const __m128 r3 = WUKONG_GDN_FMADD(vd, _mm_loadu_ps(k + i + 12), _mm_mul_ps(vas, _mm_loadu_ps(raw_f32_inplace + i + 12)));
        _mm_storeu_ps(raw_f32_inplace + i +  0, r0);
        _mm_storeu_ps(raw_f32_inplace + i +  4, r1);
        _mm_storeu_ps(raw_f32_inplace + i +  8, r2);
        _mm_storeu_ps(raw_f32_inplace + i + 12, r3);
        vmax = _mm_max_ps(vmax, _mm_andnot_ps(sign_mask, r0));
        vmax = _mm_max_ps(vmax, _mm_andnot_ps(sign_mask, r1));
        vmax = _mm_max_ps(vmax, _mm_andnot_ps(sign_mask, r2));
        vmax = _mm_max_ps(vmax, _mm_andnot_ps(sign_mask, r3));
    }
    float tmp[4];
    _mm_storeu_ps(tmp, vmax);
    max_abs = std::max(std::max(tmp[0], tmp[1]), std::max(tmp[2], tmp[3]));
#endif
    for (; i < n; ++i) {
        const float val = alpha_scale * raw_f32_inplace[i] + delta * k[i];
        raw_f32_inplace[i] = val;
        const float a = fabsf(val);
        if (a > max_abs) max_abs = a;
    }

    if (max_abs == 0.0f) {
        *io_scale = 1.0f;
        memset(dst, 0, (size_t) n);
        return;
    }
    const float sigma     = max_abs / 127.0f;
    const float inv_sigma = 127.0f / max_abs;
    *io_scale = sigma;

    i = 0;
#if WUKONG_GDN_SIMD_256
    const __m256  vinv     = _mm256_set1_ps(inv_sigma);
    const __m256i vmin_i16 = _mm256_set1_epi16(-127);
    const __m256i vmax_i16 = _mm256_set1_epi16( 127);
    for (; i + 31 < n; i += 32) {
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(raw_f32_inplace + i +  0), vinv));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(raw_f32_inplace + i +  8), vinv));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(raw_f32_inplace + i + 16), vinv));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(raw_f32_inplace + i + 24), vinv));
        const __m256i p01 = _mm256_min_epi16(vmax_i16, _mm256_max_epi16(vmin_i16, _mm256_packs_epi32(i0, i1)));
        const __m256i p23 = _mm256_min_epi16(vmax_i16, _mm256_max_epi16(vmin_i16, _mm256_packs_epi32(i2, i3)));
        const __m256i p   = _mm256_packs_epi16(p01, p23);
        const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), _mm256_permutevar8x32_epi32(p, perm));
    }
    for (; i + 15 < n; i += 16) {
        const __m256i i0  = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(raw_f32_inplace + i + 0), vinv));
        const __m256i i1  = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(raw_f32_inplace + i + 8), vinv));
        const __m256i p01 = _mm256_min_epi16(vmax_i16, _mm256_max_epi16(vmin_i16, _mm256_packs_epi32(i0, i1)));
        const __m256i ord = _mm256_permute4x64_epi64(p01, 0xD8);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i),
                         _mm_packs_epi16(_mm256_castsi256_si128(ord), _mm256_extracti128_si256(ord, 1)));
    }
#elif WUKONG_GDN_SIMD_128
    const __m128 vinv   = _mm_set1_ps(inv_sigma);
    const __m128 vmin   = _mm_set1_ps(-127.0f);
    const __m128 vmax_c = _mm_set1_ps( 127.0f);
    for (; i + 15 < n; i += 16) {
        const __m128 f0 = _mm_min_ps(vmax_c, _mm_max_ps(vmin, _mm_mul_ps(_mm_loadu_ps(raw_f32_inplace + i +  0), vinv)));
        const __m128 f1 = _mm_min_ps(vmax_c, _mm_max_ps(vmin, _mm_mul_ps(_mm_loadu_ps(raw_f32_inplace + i +  4), vinv)));
        const __m128 f2 = _mm_min_ps(vmax_c, _mm_max_ps(vmin, _mm_mul_ps(_mm_loadu_ps(raw_f32_inplace + i +  8), vinv)));
        const __m128 f3 = _mm_min_ps(vmax_c, _mm_max_ps(vmin, _mm_mul_ps(_mm_loadu_ps(raw_f32_inplace + i + 12), vinv)));
        const __m128i i0 = _mm_cvtps_epi32(f0);
        const __m128i i1 = _mm_cvtps_epi32(f1);
        const __m128i i2 = _mm_cvtps_epi32(f2);
        const __m128i i3 = _mm_cvtps_epi32(f3);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i),
                         _mm_packs_epi16(_mm_packs_epi32(i0, i1), _mm_packs_epi32(i2, i3)));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = (int8_t) wukong_round_even_i8(raw_f32_inplace[i] * inv_sigma);
    }
}

static float vec_absmax_f32(int32_t n, const float * x) {
    int32_t i = 0;
    float max_abs = 0.0f;
#if WUKONG_GDN_SIMD_256
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 vmax0 = _mm256_setzero_ps();
    __m256 vmax1 = _mm256_setzero_ps();
    for (; i + 31 < n; i += 32) {
        vmax0 = _mm256_max_ps(vmax0, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + i +  0)));
        vmax1 = _mm256_max_ps(vmax1, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + i +  8)));
        vmax0 = _mm256_max_ps(vmax0, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + i + 16)));
        vmax1 = _mm256_max_ps(vmax1, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + i + 24)));
    }
    for (; i + 7 < n; i += 8) {
        vmax0 = _mm256_max_ps(vmax0, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + i)));
    }
    max_abs = wukong_hmax_m256(_mm256_max_ps(vmax0, vmax1));
#elif WUKONG_GDN_SIMD_128
    const __m128 sign_mask = _mm_set1_ps(-0.0f);
    __m128 vmax = _mm_setzero_ps();
    for (; i + 3 < n; i += 4) {
        vmax = _mm_max_ps(vmax, _mm_andnot_ps(sign_mask, _mm_loadu_ps(x + i)));
    }
    float tmp[4];
    _mm_storeu_ps(tmp, vmax);
    max_abs = std::max(std::max(tmp[0], tmp[1]), std::max(tmp[2], tmp[3]));
#endif
    for (; i < n; ++i) {
        const float a = fabsf(x[i]);
        if (a > max_abs) max_abs = a;
    }
    return max_abs;
}

static void pack_col_i8(int32_t n, int8_t * dst, float * out_scale, const float * src) {
    const float max_abs = vec_absmax_f32(n, src);
    if (max_abs == 0.0f) {
        *out_scale = 1.0f;
        memset(dst, 0, (size_t) n);
        return;
    }
    const float sigma     = max_abs / 127.0f;
    const float inv_sigma = 127.0f / max_abs;
    *out_scale = sigma;

    int32_t i = 0;
#if WUKONG_GDN_SIMD_256
    const __m256  vinv     = _mm256_set1_ps(inv_sigma);
    const __m256i vmin_i16 = _mm256_set1_epi16(-127);
    const __m256i vmax_i16 = _mm256_set1_epi16( 127);
    for (; i + 31 < n; i += 32) {
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + i +  0), vinv));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + i +  8), vinv));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + i + 16), vinv));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + i + 24), vinv));
        const __m256i p01 = _mm256_min_epi16(vmax_i16, _mm256_max_epi16(vmin_i16, _mm256_packs_epi32(i0, i1)));
        const __m256i p23 = _mm256_min_epi16(vmax_i16, _mm256_max_epi16(vmin_i16, _mm256_packs_epi32(i2, i3)));
        const __m256i p   = _mm256_packs_epi16(p01, p23);
        const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), _mm256_permutevar8x32_epi32(p, perm));
    }
    for (; i + 15 < n; i += 16) {
        const __m256i i0  = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + i + 0), vinv));
        const __m256i i1  = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + i + 8), vinv));
        const __m256i p01 = _mm256_min_epi16(vmax_i16, _mm256_max_epi16(vmin_i16, _mm256_packs_epi32(i0, i1)));
        const __m256i ord = _mm256_permute4x64_epi64(p01, 0xD8);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i),
                         _mm_packs_epi16(_mm256_castsi256_si128(ord), _mm256_extracti128_si256(ord, 1)));
    }
#elif WUKONG_GDN_SIMD_128
    const __m128 vinv = _mm_set1_ps(inv_sigma);
    const __m128 vmin = _mm_set1_ps(-127.0f);
    const __m128 vmax = _mm_set1_ps( 127.0f);
    for (; i + 15 < n; i += 16) {
        const __m128 f0 = _mm_min_ps(vmax, _mm_max_ps(vmin, _mm_mul_ps(_mm_loadu_ps(src + i +  0), vinv)));
        const __m128 f1 = _mm_min_ps(vmax, _mm_max_ps(vmin, _mm_mul_ps(_mm_loadu_ps(src + i +  4), vinv)));
        const __m128 f2 = _mm_min_ps(vmax, _mm_max_ps(vmin, _mm_mul_ps(_mm_loadu_ps(src + i +  8), vinv)));
        const __m128 f3 = _mm_min_ps(vmax, _mm_max_ps(vmin, _mm_mul_ps(_mm_loadu_ps(src + i + 12), vinv)));
        const __m128i i0 = _mm_cvtps_epi32(f0);
        const __m128i i1 = _mm_cvtps_epi32(f1);
        const __m128i i2 = _mm_cvtps_epi32(f2);
        const __m128i i3 = _mm_cvtps_epi32(f3);
        const __m128i p01 = _mm_packs_epi32(i0, i1);
        const __m128i p23 = _mm_packs_epi32(i2, i3);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), _mm_packs_epi16(p01, p23));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = (int8_t) wukong_round_even_i8(src[i] * inv_sigma);
    }
}

static void unpack_col_i8(int32_t n, float * dst, const int8_t * src, float scale) {
    int32_t i = 0;
#if WUKONG_GDN_SIMD_256
    const __m256 vs = _mm256_set1_ps(scale);
    for (; i + 31 < n; i += 32) {
        __m256 f0, f1, f2, f3;
        wukong_load_i8x32_to_f32(src + i, f0, f1, f2, f3);
        _mm256_storeu_ps(dst + i +  0, _mm256_mul_ps(f0, vs));
        _mm256_storeu_ps(dst + i +  8, _mm256_mul_ps(f1, vs));
        _mm256_storeu_ps(dst + i + 16, _mm256_mul_ps(f2, vs));
        _mm256_storeu_ps(dst + i + 24, _mm256_mul_ps(f3, vs));
    }
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(wukong_load_i8x8_to_f32(src + i), vs));
    }
#elif WUKONG_GDN_SIMD_128
    const __m128 vs = _mm_set1_ps(scale);
    for (; i + 15 < n; i += 16) {
        __m128 f0, f1, f2, f3;
        wukong_load_i8x16_to_f32(src + i, f0, f1, f2, f3);
        _mm_storeu_ps(dst + i +  0, _mm_mul_ps(f0, vs));
        _mm_storeu_ps(dst + i +  4, _mm_mul_ps(f1, vs));
        _mm_storeu_ps(dst + i +  8, _mm_mul_ps(f2, vs));
        _mm_storeu_ps(dst + i + 12, _mm_mul_ps(f3, vs));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = (float) src[i] * scale;
    }
}

static void pack_col_f16(int32_t n, uint16_t * dst, const float * src) {
    int32_t i = 0;
#if WUKONG_GDN_SIMD_256
    for (; i + 15 < n; i += 16) {
        wukong_store_f32_to_f16x8(dst + i,     _mm256_loadu_ps(src + i));
        wukong_store_f32_to_f16x8(dst + i + 8, _mm256_loadu_ps(src + i + 8));
    }
    for (; i + 7 < n; i += 8) {
        wukong_store_f32_to_f16x8(dst + i, _mm256_loadu_ps(src + i));
    }
#elif WUKONG_GDN_SIMD_128
    for (; i + 3 < n; i += 4) {
        wukong_store_f32_to_f16x4(dst + i, _mm_loadu_ps(src + i));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = wukong_fp32_to_fp16_scalar(src[i]);
    }
}

static void unpack_col_f16(int32_t n, float * dst, const uint16_t * src) {
    int32_t i = 0;
#if WUKONG_GDN_SIMD_256
    for (; i + 15 < n; i += 16) {
        _mm256_storeu_ps(dst + i,     wukong_load_f16x8_to_f32(src + i));
        _mm256_storeu_ps(dst + i + 8, wukong_load_f16x8_to_f32(src + i + 8));
    }
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(dst + i, wukong_load_f16x8_to_f32(src + i));
    }
#elif WUKONG_GDN_SIMD_128
    for (; i + 3 < n; i += 4) {
        _mm_storeu_ps(dst + i, wukong_load_f16x4_to_f32(src + i));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = wukong_fp16_to_fp32_scalar(src[i]);
    }
}

// ============================================================================
// Orthogonalization & FP64 Jacobi Eigensolver
// ============================================================================

// Two-pass Modified Gram-Schmidt orthogonalizing `vec[0..d-1]` against `E` and `U[:, 0..ncols_u-1]`.
// Returns normalized vector in-place if norm > tol, else returns false.
static bool orthogonalize_against_E_and_U(
        int32_t d_v,
        int32_t c, const float * E, int32_t E_stride,
        int32_t ncols_u, const float * U, int32_t U_stride,
        float * vec, float * p_tmp, float * s_tmp, float norm_tol) {
    for (int pass = 0; pass < 2; ++pass) {
        if (c > 0 && E) {
            mat_t_vec_f32(d_v, c, E, E_stride, vec, p_tmp);
            mat_vec_sub_f32(d_v, c, E, E_stride, p_tmp, vec);
        }
        if (ncols_u > 0 && U) {
            mat_t_vec_f32(d_v, ncols_u, U, U_stride, vec, s_tmp);
            mat_vec_sub_f32(d_v, ncols_u, U, U_stride, s_tmp, vec);
        }
    }
    const float nrm = sqrtf(vec_dot_f32(d_v, vec, vec));
    if (nrm <= norm_tol || !std::isfinite(nrm)) {
        return false;
    }
    const float inv = 1.0f / nrm;
    int32_t i = 0;
#if WUKONG_GDN_SIMD_256
    const __m256 vinv = _mm256_set1_ps(inv);
    for (; i + 7 < d_v; i += 8) {
        _mm256_storeu_ps(vec + i, _mm256_mul_ps(_mm256_loadu_ps(vec + i), vinv));
    }
#elif WUKONG_GDN_SIMD_128
    const __m128 vinv = _mm_set1_ps(inv);
    for (; i + 3 < d_v; i += 4) {
        _mm_storeu_ps(vec + i, _mm_mul_ps(_mm_loadu_ps(vec + i), vinv));
    }
#endif
    for (; i < d_v; ++i) {
        vec[i] *= inv;
    }
    return true;
}

// Symmetric m x m FP64 Jacobi eigensolver; returns minimum-eigenvalue unit eigenvector in out_min_vec[0..m-1].
static void jacobi_min_eigenvector_f64(int32_t m, double * M, double * out_min_vec) {
    double max_abs = 0.0;
    for (int32_t i = 0; i < m; ++i) {
        for (int32_t j = i; j < m; ++j) {
            const double val = fabs(M[i * m + j]);
            if (val > max_abs) max_abs = val;
        }
    }
    if (max_abs <= 0.0) {
        for (int32_t i = 0; i < m - 1; ++i) out_min_vec[i] = 0.0;
        out_min_vec[m - 1] = 1.0;
        return;
    }
    const double inv_scale = 1.0 / max_abs;
    for (int32_t i = 0; i < m * m; ++i) {
        M[i] *= inv_scale;
    }

    // V stored row-major [m][m], initialized to I_m
    std::vector<double> V((size_t) m * m, 0.0);
    for (int32_t i = 0; i < m; ++i) {
        V[i * m + i] = 1.0;
    }

    for (int sweep = 0; sweep < 20; ++sweep) {
        double max_off = 0.0;
        for (int32_t p = 0; p < m - 1; ++p) {
            for (int32_t q = p + 1; q < m; ++q) {
                const double mpq = M[p * m + q];
                const double apq = fabs(mpq);
                if (apq > max_off) max_off = apq;
                if (apq <= 1e-15) continue;

                const double mpp = M[p * m + p];
                const double mqq = M[q * m + q];
                const double tau = (mqq - mpp) / (2.0 * mpq);
                const double t   = (tau >= 0.0)
                    ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                const double c = 1.0 / sqrt(1.0 + t * t);
                const double s = t * c;

                M[p * m + p] = mpp - t * mpq;
                M[q * m + q] = mqq + t * mpq;
                M[p * m + q] = 0.0;
                M[q * m + p] = 0.0;

                for (int32_t k = 0; k < m; ++k) {
                    if (k == p || k == q) continue;
                    const double mkp = M[k * m + p];
                    const double mkq = M[k * m + q];
                    const double nkp = c * mkp - s * mkq;
                    const double nkq = s * mkp + c * mkq;
                    M[k * m + p] = M[p * m + k] = nkp;
                    M[k * m + q] = M[q * m + k] = nkq;
                }
                for (int32_t k = 0; k < m; ++k) {
                    const double vkp = V[k * m + p];
                    const double vkq = V[k * m + q];
                    V[k * m + p] = c * vkp - s * vkq;
                    V[k * m + q] = s * vkp + c * vkq;
                }
            }
        }
        if (max_off <= 1e-13) break;
    }

    int32_t min_idx = m - 1;
    double  min_ev  = M[(m - 1) * m + (m - 1)];
    for (int32_t i = m - 2; i >= 0; --i) {
        if (M[i * m + i] < min_ev - 1e-14) {
            min_ev  = M[i * m + i];
            min_idx = i;
        }
    }
    double norm2 = 0.0;
    for (int32_t i = 0; i < m; ++i) {
        out_min_vec[i] = V[i * m + min_idx];
        norm2 += out_min_vec[i] * out_min_vec[i];
    }
    const double inv_n = norm2 > 0.0 ? (1.0 / sqrt(norm2)) : 1.0;
    for (int32_t i = 0; i < m; ++i) {
        out_min_vec[i] *= inv_n;
    }
}

// ============================================================================
// Init / Pack / Unpack / Reconstruct
// ============================================================================

bool wukong_gdn_comp_init_head(
        const struct wukong_gdn_comp_config      * cfg,
        const struct wukong_gdn_comp_head_layout * layout,
        void                                     * head_buf,
        const float                              * E,
        int32_t                                    E_col_stride_floats) {
    if (!cfg || !layout || !head_buf) {
        return false;
    }
    const int32_t c = cfg->rank_shared;
    const int32_t r = wukong_effective_rank_res(cfg);
    if (c > 0 && (!E || E_col_stride_floats < cfg->d_v)) {
        return false;
    }

    uint8_t * base = static_cast<uint8_t *>(head_buf);
    memset(base, 0, layout->total_bytes);

    if (layout->c_scales_bytes > 0) {
        float * sc = reinterpret_cast<float *>(base + layout->c_scales_off);
        for (int32_t j = 0; j < c; ++j) sc[j] = 1.0f;
    }
    if (layout->b_scales_bytes > 0) {
        float * sb = reinterpret_cast<float *>(base + layout->b_scales_off);
        for (int32_t j = 0; j < r; ++j) sb[j] = 1.0f;
    }

    if (r > 0) {
        // Initialize U with r orthonormal vectors in the orthogonal complement of E.
        std::vector<float> U_tmp((size_t) r * cfg->d_v, 0.0f);
        std::vector<float> p_tmp((size_t) std::max(1, c), 0.0f);
        std::vector<float> s_tmp((size_t) r, 0.0f);

        int32_t coord = 0;
        for (int32_t j = 0; j < r; ++j) {
            float * u_col = U_tmp.data() + (size_t) j * cfg->d_v;
            bool ok = false;
            while (coord < cfg->d_v && !ok) {
                memset(u_col, 0, (size_t) cfg->d_v * sizeof(float));
                u_col[coord++] = 1.0f;
                ok = orthogonalize_against_E_and_U(
                    cfg->d_v, c, E, E_col_stride_floats,
                    j, U_tmp.data(), cfg->d_v,
                    u_col, p_tmp.data(), s_tmp.data(), 1e-4f);
            }
            if (!ok) {
                return false;
            }
        }

        const bool u_fp16 = (cfg->flags & WUKONG_GDN_FLAG_U_FP16) != 0;
        for (int32_t j = 0; j < r; ++j) {
            const float * src = U_tmp.data() + (size_t) j * cfg->d_v;
            uint8_t * dst     = base + layout->u_off + (size_t) j * layout->u_col_stride_bytes;
            if (u_fp16) {
                pack_col_f16(cfg->d_v, reinterpret_cast<uint16_t *>(dst), src);
            } else {
                memcpy(dst, src, (size_t) cfg->d_v * sizeof(float));
            }
        }
    }

    return true;
}

bool wukong_gdn_comp_pack_head(
        const struct wukong_gdn_comp_config      * cfg,
        const struct wukong_gdn_comp_head_layout * layout,
        void                                     * head_buf,
        const float                              * C_fp32,
        int32_t                                    C_col_stride_floats,
        const float                              * B_fp32,
        int32_t                                    B_col_stride_floats,
        const float                              * U_fp32,
        int32_t                                    U_col_stride_floats) {
    if (!cfg || !layout || !head_buf) {
        return false;
    }
    const int32_t c = cfg->rank_shared;
    const int32_t r = wukong_effective_rank_res(cfg);
    uint8_t * base  = static_cast<uint8_t *>(head_buf);

    const enum wukong_storage_kind c_kind = wukong_c_storage(cfg->coeff_fmt);
    const enum wukong_storage_kind b_kind = wukong_b_storage(cfg->coeff_fmt);
    const bool u_fp16 = (cfg->flags & WUKONG_GDN_FLAG_U_FP16) != 0;

    if (c > 0 && C_fp32) {
        if (C_col_stride_floats < cfg->d_k) return false;
        float * sc = layout->c_scales_bytes > 0 ? reinterpret_cast<float *>(base + layout->c_scales_off) : nullptr;
        for (int32_t j = 0; j < c; ++j) {
            const float * src = C_fp32 + (size_t) j * C_col_stride_floats;
            uint8_t * dst     = base + layout->c_off + (size_t) j * layout->c_col_stride_bytes;
            if (c_kind == WUKONG_ST_FP32) {
                memcpy(dst, src, (size_t) cfg->d_k * sizeof(float));
            } else if (c_kind == WUKONG_ST_FP16) {
                pack_col_f16(cfg->d_k, reinterpret_cast<uint16_t *>(dst), src);
            } else {
                pack_col_i8(cfg->d_k, reinterpret_cast<int8_t *>(dst), sc + j, src);
            }
        }
    }

    if (r > 0 && B_fp32) {
        if (B_col_stride_floats < cfg->d_k) return false;
        float * sb = layout->b_scales_bytes > 0 ? reinterpret_cast<float *>(base + layout->b_scales_off) : nullptr;
        for (int32_t j = 0; j < r; ++j) {
            const float * src = B_fp32 + (size_t) j * B_col_stride_floats;
            uint8_t * dst     = base + layout->b_off + (size_t) j * layout->b_col_stride_bytes;
            if (b_kind == WUKONG_ST_FP32) {
                memcpy(dst, src, (size_t) cfg->d_k * sizeof(float));
            } else if (b_kind == WUKONG_ST_FP16) {
                pack_col_f16(cfg->d_k, reinterpret_cast<uint16_t *>(dst), src);
            } else {
                pack_col_i8(cfg->d_k, reinterpret_cast<int8_t *>(dst), sb + j, src);
            }
        }
    }

    if (r > 0 && U_fp32) {
        if (U_col_stride_floats < cfg->d_v) return false;
        for (int32_t j = 0; j < r; ++j) {
            const float * src = U_fp32 + (size_t) j * U_col_stride_floats;
            uint8_t * dst     = base + layout->u_off + (size_t) j * layout->u_col_stride_bytes;
            if (u_fp16) {
                pack_col_f16(cfg->d_v, reinterpret_cast<uint16_t *>(dst), src);
            } else {
                memcpy(dst, src, (size_t) cfg->d_v * sizeof(float));
            }
        }
    }

    return true;
}

bool wukong_gdn_comp_unpack_head(
        const struct wukong_gdn_comp_config      * cfg,
        const struct wukong_gdn_comp_head_layout * layout,
        const void                               * head_buf,
        float                                    * C_fp32,
        int32_t                                    C_col_stride_floats,
        float                                    * B_fp32,
        int32_t                                    B_col_stride_floats,
        float                                    * U_fp32,
        int32_t                                    U_col_stride_floats) {
    if (!cfg || !layout || !head_buf) {
        return false;
    }
    const int32_t c       = cfg->rank_shared;
    const int32_t r       = wukong_effective_rank_res(cfg);
    const uint8_t * base  = static_cast<const uint8_t *>(head_buf);

    const enum wukong_storage_kind c_kind = wukong_c_storage(cfg->coeff_fmt);
    const enum wukong_storage_kind b_kind = wukong_b_storage(cfg->coeff_fmt);
    const bool u_fp16 = (cfg->flags & WUKONG_GDN_FLAG_U_FP16) != 0;

    if (c > 0 && C_fp32) {
        if (C_col_stride_floats < cfg->d_k) return false;
        const float * sc = layout->c_scales_bytes > 0 ? reinterpret_cast<const float *>(base + layout->c_scales_off) : nullptr;
        for (int32_t j = 0; j < c; ++j) {
            const uint8_t * src = base + layout->c_off + (size_t) j * layout->c_col_stride_bytes;
            float * dst         = C_fp32 + (size_t) j * C_col_stride_floats;
            if (c_kind == WUKONG_ST_FP32) {
                memcpy(dst, src, (size_t) cfg->d_k * sizeof(float));
            } else if (c_kind == WUKONG_ST_FP16) {
                unpack_col_f16(cfg->d_k, dst, reinterpret_cast<const uint16_t *>(src));
            } else {
                unpack_col_i8(cfg->d_k, dst, reinterpret_cast<const int8_t *>(src), sc[j]);
            }
        }
    }

    if (r > 0 && B_fp32) {
        if (B_col_stride_floats < cfg->d_k) return false;
        const float * sb = layout->b_scales_bytes > 0 ? reinterpret_cast<const float *>(base + layout->b_scales_off) : nullptr;
        for (int32_t j = 0; j < r; ++j) {
            const uint8_t * src = base + layout->b_off + (size_t) j * layout->b_col_stride_bytes;
            float * dst         = B_fp32 + (size_t) j * B_col_stride_floats;
            if (b_kind == WUKONG_ST_FP32) {
                memcpy(dst, src, (size_t) cfg->d_k * sizeof(float));
            } else if (b_kind == WUKONG_ST_FP16) {
                unpack_col_f16(cfg->d_k, dst, reinterpret_cast<const uint16_t *>(src));
            } else {
                unpack_col_i8(cfg->d_k, dst, reinterpret_cast<const int8_t *>(src), sb[j]);
            }
        }
    }

    if (r > 0 && U_fp32) {
        if (U_col_stride_floats < cfg->d_v) return false;
        for (int32_t j = 0; j < r; ++j) {
            const uint8_t * src = base + layout->u_off + (size_t) j * layout->u_col_stride_bytes;
            float * dst         = U_fp32 + (size_t) j * U_col_stride_floats;
            if (u_fp16) {
                unpack_col_f16(cfg->d_v, dst, reinterpret_cast<const uint16_t *>(src));
            } else {
                memcpy(dst, src, (size_t) cfg->d_v * sizeof(float));
            }
        }
    }

    return true;
}

bool wukong_gdn_comp_reconstruct_dense(
        const struct wukong_gdn_comp_config      * cfg,
        const struct wukong_gdn_comp_head_layout * layout,
        const void                               * head_buf,
        const float                              * E,
        int32_t                                    E_col_stride_floats,
        float                                    * dst_s,
        bool                                       dst_is_dv_by_dk) {
    if (!cfg || !layout || !head_buf || !dst_s) {
        return false;
    }
    const int32_t d_k = cfg->d_k;
    const int32_t d_v = cfg->d_v;
    const int32_t c   = cfg->rank_shared;
    const int32_t r   = wukong_effective_rank_res(cfg);
    if (c > 0 && (!E || E_col_stride_floats < d_v)) {
        return false;
    }

    std::vector<float> C_fp32((size_t) std::max(1, c) * d_k);
    std::vector<float> B_fp32((size_t) std::max(1, r) * d_k);
    std::vector<float> U_fp32((size_t) std::max(1, r) * d_v);

    if (!wukong_gdn_comp_unpack_head(
            cfg, layout, head_buf,
            c > 0 ? C_fp32.data() : nullptr, d_k,
            r > 0 ? B_fp32.data() : nullptr, d_k,
            r > 0 ? U_fp32.data() : nullptr, d_v)) {
        return false;
    }

    memset(dst_s, 0, (size_t) d_k * d_v * sizeof(float));

    if (dst_is_dv_by_dk) {
        // dst[v * d_k + k] = sum_j E[j][v] * C[j][k] + sum_j U[j][v] * B[j][k]
        for (int32_t v = 0; v < d_v; ++v) {
            float * row = dst_s + (size_t) v * d_k;
            for (int32_t j = 0; j < c; ++j) {
                const float evj = E[(size_t) j * E_col_stride_floats + v];
                const float * cj = C_fp32.data() + (size_t) j * d_k;
                int32_t k = 0;
#if WUKONG_GDN_SIMD_256
                const __m256 ve = _mm256_set1_ps(evj);
                for (; k + 7 < d_k; k += 8) {
                    _mm256_storeu_ps(row + k, WUKONG_GDN_FMADD_256(_mm256_loadu_ps(cj + k), ve, _mm256_loadu_ps(row + k)));
                }
#endif
                for (; k < d_k; ++k) {
                    row[k] += cj[k] * evj;
                }
            }
            for (int32_t j = 0; j < r; ++j) {
                const float uvj = U_fp32[(size_t) j * d_v + v];
                const float * bj = B_fp32.data() + (size_t) j * d_k;
                int32_t k = 0;
#if WUKONG_GDN_SIMD_256
                const __m256 vu = _mm256_set1_ps(uvj);
                for (; k + 7 < d_k; k += 8) {
                    _mm256_storeu_ps(row + k, WUKONG_GDN_FMADD_256(_mm256_loadu_ps(bj + k), vu, _mm256_loadu_ps(row + k)));
                }
#endif
                for (; k < d_k; ++k) {
                    row[k] += bj[k] * uvj;
                }
            }
        }
    } else {
        // row-major dst[k * d_v + v]
        for (int32_t k = 0; k < d_k; ++k) {
            float * row = dst_s + (size_t) k * d_v;
            for (int32_t j = 0; j < c; ++j) {
                const float cjk = C_fp32[(size_t) j * d_k + k];
                const float * ej = E + (size_t) j * E_col_stride_floats;
                int32_t v = 0;
#if WUKONG_GDN_SIMD_256
                const __m256 vc = _mm256_set1_ps(cjk);
                for (; v + 7 < d_v; v += 8) {
                    _mm256_storeu_ps(row + v, WUKONG_GDN_FMADD_256(_mm256_loadu_ps(ej + v), vc, _mm256_loadu_ps(row + v)));
                }
#endif
                for (; v < d_v; ++v) {
                    row[v] += cjk * ej[v];
                }
            }
            for (int32_t j = 0; j < r; ++j) {
                const float bjk = B_fp32[(size_t) j * d_k + k];
                const float * uj = U_fp32.data() + (size_t) j * d_v;
                int32_t v = 0;
#if WUKONG_GDN_SIMD_256
                const __m256 vb = _mm256_set1_ps(bjk);
                for (; v + 7 < d_v; v += 8) {
                    _mm256_storeu_ps(row + v, WUKONG_GDN_FMADD_256(_mm256_loadu_ps(uj + v), vb, _mm256_loadu_ps(row + v)));
                }
#endif
                for (; v < d_v; ++v) {
                    row[v] += bjk * uj[v];
                }
            }
        }
    }

    return true;
}

// ============================================================================
// Direct-Factored Single-Step Kernel (Eq. 3 + Algorithm 1 + Appendix B)
// ============================================================================

void wukong_gdn_comp_step_head(
        const struct wukong_gdn_comp_config      * cfg,
        const struct wukong_gdn_comp_head_layout * layout,
        void                                     * head_buf,
        const float                              * E,
        int32_t                                    E_col_stride_floats,
        const float                              * q,
        const float                              * k,
        const float                              * v,
        float                                      alpha,
        float                                      beta,
        float                                      out_scale,
        float                                    * y_out,
        float                                    * scratch,
        struct wukong_gdn_comp_stats             * stats) {
    const int32_t d_k = cfg->d_k;
    const int32_t d_v = cfg->d_v;
    const int32_t c   = cfg->rank_shared;
    const int32_t r   = wukong_effective_rank_res(cfg);

    uint8_t * base = static_cast<uint8_t *>(head_buf);
    const enum wukong_storage_kind c_kind = wukong_c_storage(cfg->coeff_fmt);
    const enum wukong_storage_kind b_kind = wukong_b_storage(cfg->coeff_fmt);
    const bool u_fp16 = (cfg->flags & WUKONG_GDN_FLAG_U_FP16) != 0;

    // Partition scratch buffer (align vector/matrix bases to 32 bytes for AVX2)
    const size_t max_d = (size_t) (d_k > d_v ? d_k : d_v);
    float * ptr = scratch;
    float * p       = ptr; ptr += c;
    float * dp      = ptr; ptr += c;
    float * c_k     = ptr; ptr += c;
    float * c_q     = ptr; ptr += c;
    float * s       = ptr; ptr += r;
    float * ds      = ptr; ptr += r;
    float * b_k     = ptr; ptr += r;
    float * b_q     = ptr; ptr += r;
    float * a_q     = ptr; ptr += r;
    auto align32 = [](float * x) -> float * {
        return reinterpret_cast<float *>((reinterpret_cast<uintptr_t>(x) + 31u) & ~uintptr_t(31u));
    };
    ptr = align32(ptr);
    float * w       = ptr; ptr = align32(ptr + d_v);
    float * z       = ptr; ptr = align32(ptr + d_k);
    float * col_tmp = ptr; ptr = align32(ptr + max_d);
    float * dot_vec = ptr; ptr = align32(ptr + max_d);
    float * A       = ptr; ptr = align32(ptr + (size_t) r * d_k);
    float * U_work  = ptr; (void) ptr;

    // Unpack U into FP32 U_work (or point directly if U is already contiguous FP32)
    const float * U_ptr = nullptr;
    int32_t U_stride    = d_v;
    if (r > 0) {
        if (!u_fp16 && (layout->u_col_stride_bytes % sizeof(float)) == 0) {
            U_ptr    = reinterpret_cast<const float *>(base + layout->u_off);
            U_stride = (int32_t) (layout->u_col_stride_bytes / sizeof(float));
        } else {
            for (int32_t j = 0; j < r; ++j) {
                const uint8_t * src = base + layout->u_off + (size_t) j * layout->u_col_stride_bytes;
                float * dst         = U_work + (size_t) j * d_v;
                if (u_fp16) {
                    unpack_col_f16(d_v, dst, reinterpret_cast<const uint16_t *>(src));
                } else {
                    memcpy(dst, src, (size_t) d_v * sizeof(float));
                }
            }
            U_ptr    = U_work;
            U_stride = d_v;
        }
    }

    // 1. kq_dot = k^T q
    const float kq_dot = vec_dot_f32(d_k, k, q);

    // 2. Project v onto E and U, and form orthogonal innovation w = v - E p - U s
    //    with two-pass MGS safeguard (Appendix B) preserving v = E p + U s + w.
    memcpy(w, v, (size_t) d_v * sizeof(float));
    if (c > 0) {
        mat_t_vec_f32(d_v, c, E, E_col_stride_floats, w, p);
        mat_vec_sub_f32(d_v, c, E, E_col_stride_floats, p, w);
    }
    if (r > 0) {
        mat_t_vec_f32(d_v, r, U_ptr, U_stride, w, s);
        mat_vec_sub_f32(d_v, r, U_ptr, U_stride, s, w);
    }
    // Second pass re-projection (removes E and U components down to FP32 roundoff)
    if (c > 0) {
        mat_t_vec_f32(d_v, c, E, E_col_stride_floats, w, dp);
        mat_vec_sub_f32(d_v, c, E, E_col_stride_floats, dp, w);
        for (int32_t j = 0; j < c; ++j) p[j] += dp[j];
    }
    if (r > 0) {
        mat_t_vec_f32(d_v, r, U_ptr, U_stride, w, ds);
        mat_vec_sub_f32(d_v, r, U_ptr, U_stride, ds, w);
        for (int32_t j = 0; j < r; ++j) s[j] += ds[j];
    }

    const float rho2 = vec_dot_f32(d_v, w, w);
    const float rho  = sqrtf(rho2);

    // 3. Update shared core C -> C^+ and compute core readout coefficients c_q = (C^+)^T q
    if (c > 0) {
        float * sc = layout->c_scales_bytes > 0 ? reinterpret_cast<float *>(base + layout->c_scales_off) : nullptr;
        for (int32_t j = 0; j < c; ++j) {
            uint8_t * col = base + layout->c_off + (size_t) j * layout->c_col_stride_bytes;
            float ck = 0.0f, cq_old = 0.0f;
            if (c_kind == WUKONG_ST_FP32) {
                float * cf = reinterpret_cast<float *>(col);
                vec_dual_dot_f32(d_k, cf, k, q, &ck, &cq_old);
                c_k[j] = ck;
                const float delta_c = beta * (p[j] - alpha * ck);
                c_q[j] = alpha * cq_old + delta_c * kq_dot;
                update_col_f32_to_f32(d_k, cf, cf, k, alpha, delta_c);
            } else if (c_kind == WUKONG_ST_FP16) {
                uint16_t * ch = reinterpret_cast<uint16_t *>(col);
                vec_dual_dot_f16_save(d_k, ch, k, q, col_tmp, &ck, &cq_old);
                c_k[j] = ck;
                const float delta_c = beta * (p[j] - alpha * ck);
                c_q[j] = alpha * cq_old + delta_c * kq_dot;
                update_col_f32_to_f16(d_k, ch, col_tmp, k, alpha, delta_c);
            } else {
                int8_t * ci = reinterpret_cast<int8_t *>(col);
                vec_dual_dot_i8_save(d_k, ci, sc[j], k, q, col_tmp, &ck, &cq_old);
                c_k[j] = ck;
                const float delta_c = beta * (p[j] - alpha * ck);
                c_q[j] = alpha * cq_old + delta_c * kq_dot;
                update_col_raw_f32_to_i8(d_k, ci, sc + j, col_tmp, k, alpha, delta_c);
            }
        }
    }

    // 4. Update adaptive residual B -> A (in FP32 scratch) and compute pre-reduction residual readout
    float delta_res_sq = rho2;
    if (r > 0) {
        const float * sb = layout->b_scales_bytes > 0 ? reinterpret_cast<const float *>(base + layout->b_scales_off) : nullptr;
        for (int32_t j = 0; j < r; ++j) {
            const uint8_t * col = base + layout->b_off + (size_t) j * layout->b_col_stride_bytes;
            float * a_col       = A + (size_t) j * d_k;
            float bk = 0.0f, bq_old = 0.0f;
            if (b_kind == WUKONG_ST_FP32) {
                const float * bf = reinterpret_cast<const float *>(col);
                vec_dual_dot_f32(d_k, bf, k, q, &bk, &bq_old);
                b_k[j] = bk;
                b_q[j] = bq_old;
                const float diff_s = s[j] - alpha * bk;
                delta_res_sq += diff_s * diff_s;
                const float delta_b = beta * diff_s;
                a_q[j] = alpha * bq_old + delta_b * kq_dot;
                update_col_f32_to_f32(d_k, a_col, bf, k, alpha, delta_b);
            } else if (b_kind == WUKONG_ST_FP16) {
                vec_dual_dot_f16_save(d_k, reinterpret_cast<const uint16_t *>(col), k, q, a_col, &bk, &bq_old);
                b_k[j] = bk;
                b_q[j] = bq_old;
                const float diff_s = s[j] - alpha * bk;
                delta_res_sq += diff_s * diff_s;
                const float delta_b = beta * diff_s;
                a_q[j] = alpha * bq_old + delta_b * kq_dot;
                update_col_f32_to_f32(d_k, a_col, a_col, k, alpha, delta_b);
            } else {
                vec_dual_dot_i8_save(d_k, reinterpret_cast<const int8_t *>(col), sb[j], k, q, a_col, &bk, &bq_old);
                b_k[j] = bk;
                b_q[j] = bq_old;
                const float diff_s = s[j] - alpha * bk;
                delta_res_sq += diff_s * diff_s;
                const float delta_b = beta * diff_s;
                a_q[j] = alpha * bq_old + delta_b * kq_dot;
                update_col_f32_to_f32(d_k, a_col, a_col, k, alpha * sb[j], delta_b);
            }
        }
    }

    // 5. Readout y = (E * c_q + U * a_q + (beta * kq_dot) * w) * out_scale
    //    Includes exact full pre-reduction residual innovation!
    const float w_coeff = beta * kq_dot;
    {
        int32_t i = 0;
#if WUKONG_GDN_SIMD_256
        const __m256 vwc = _mm256_set1_ps(w_coeff);
        for (; i + 15 < d_v; i += 16) {
            _mm256_storeu_ps(y_out + i,     _mm256_mul_ps(vwc, _mm256_loadu_ps(w + i)));
            _mm256_storeu_ps(y_out + i + 8, _mm256_mul_ps(vwc, _mm256_loadu_ps(w + i + 8)));
        }
        for (; i + 7 < d_v; i += 8) {
            _mm256_storeu_ps(y_out + i, _mm256_mul_ps(vwc, _mm256_loadu_ps(w + i)));
        }
#elif WUKONG_GDN_SIMD_128
        const __m128 vwc = _mm_set1_ps(w_coeff);
        for (; i + 3 < d_v; i += 4) {
            _mm_storeu_ps(y_out + i, _mm_mul_ps(vwc, _mm_loadu_ps(w + i)));
        }
#endif
        for (; i < d_v; ++i) {
            y_out[i] = w_coeff * w[i];
        }
    }
    if (c > 0) {
        mat_vec_acc_f32(d_v, c, E, E_col_stride_floats, c_q, y_out);
    }
    if (r > 0) {
        mat_vec_acc_f32(d_v, r, U_ptr, U_stride, a_q, y_out);
    }
    if (out_scale != 1.0f) {
        int32_t i = 0;
#if WUKONG_GDN_SIMD_256
        const __m256 vs = _mm256_set1_ps(out_scale);
        for (; i + 15 < d_v; i += 16) {
            _mm256_storeu_ps(y_out + i,     _mm256_mul_ps(_mm256_loadu_ps(y_out + i),     vs));
            _mm256_storeu_ps(y_out + i + 8, _mm256_mul_ps(_mm256_loadu_ps(y_out + i + 8), vs));
        }
        for (; i + 7 < d_v; i += 8) {
            _mm256_storeu_ps(y_out + i, _mm256_mul_ps(_mm256_loadu_ps(y_out + i), vs));
        }
#elif WUKONG_GDN_SIMD_128
        const __m128 vs = _mm_set1_ps(out_scale);
        for (; i + 3 < d_v; i += 4) {
            _mm_storeu_ps(y_out + i, _mm_mul_ps(_mm_loadu_ps(y_out + i), vs));
        }
#endif
        for (; i < d_v; ++i) {
            y_out[i] *= out_scale;
        }
    }

    if (stats) {
        stats->steps++;
    }

    if (r == 0) {
        return;
    }

    // 6. Relative innovation cutoff (Appendix B):
    //    Omit new direction if ||eta||_2 <= 32 * eps_fp32 * ||delta||_2
    constexpr float kEpsFp32 = 1.1920928955078125e-7f; // 2^-23
    const float delta_res_norm = sqrtf(delta_res_sq);
    const bool omit_innovation = (beta == 0.0f) || (rho <= 32.0f * kEpsFp32 * delta_res_norm) || (rho == 0.0f);

    if (omit_innovation) {
        if (stats) {
            stats->omitted_innovations++;
        }
        // Pack A directly back into B; U remains unchanged.
        float * sb = layout->b_scales_bytes > 0 ? reinterpret_cast<float *>(base + layout->b_scales_off) : nullptr;
        for (int32_t j = 0; j < r; ++j) {
            const float * a_col = A + (size_t) j * d_k;
            uint8_t * dst       = base + layout->b_off + (size_t) j * layout->b_col_stride_bytes;
            if (b_kind == WUKONG_ST_FP32) {
                memcpy(dst, a_col, (size_t) d_k * sizeof(float));
            } else if (b_kind == WUKONG_ST_FP16) {
                pack_col_f16(d_k, reinterpret_cast<uint16_t *>(dst), a_col);
            } else {
                pack_col_i8(d_k, reinterpret_cast<int8_t *>(dst), sb + j, a_col);
            }
        }
        return;
    }

    // Form unit innovation direction u = w / rho (stored back into w) and z = (beta * rho) * k
    {
        const float inv_rho = 1.0f / rho;
        const float brho    = beta * rho;
        int32_t i = 0;
#if WUKONG_GDN_SIMD_256
        const __m256 vir = _mm256_set1_ps(inv_rho);
        for (; i + 15 < d_v; i += 16) {
            _mm256_storeu_ps(w + i,     _mm256_mul_ps(_mm256_loadu_ps(w + i),     vir));
            _mm256_storeu_ps(w + i + 8, _mm256_mul_ps(_mm256_loadu_ps(w + i + 8), vir));
        }
        for (; i + 7 < d_v; i += 8) {
            _mm256_storeu_ps(w + i, _mm256_mul_ps(_mm256_loadu_ps(w + i), vir));
        }
#elif WUKONG_GDN_SIMD_128
        const __m128 vir = _mm_set1_ps(inv_rho);
        for (; i + 3 < d_v; i += 4) {
            _mm_storeu_ps(w + i, _mm_mul_ps(_mm_loadu_ps(w + i), vir));
        }
#endif
        for (; i < d_v; ++i) {
            w[i] *= inv_rho;
        }
        i = 0;
#if WUKONG_GDN_SIMD_256
        const __m256 vbr = _mm256_set1_ps(brho);
        for (; i + 15 < d_k; i += 16) {
            _mm256_storeu_ps(z + i,     _mm256_mul_ps(_mm256_loadu_ps(k + i),     vbr));
            _mm256_storeu_ps(z + i + 8, _mm256_mul_ps(_mm256_loadu_ps(k + i + 8), vbr));
        }
        for (; i + 7 < d_k; i += 8) {
            _mm256_storeu_ps(z + i, _mm256_mul_ps(_mm256_loadu_ps(k + i), vbr));
        }
#elif WUKONG_GDN_SIMD_128
        const __m128 vbr = _mm_set1_ps(brho);
        for (; i + 3 < d_k; i += 4) {
            _mm_storeu_ps(z + i, _mm_mul_ps(_mm_loadu_ps(k + i), vbr));
        }
#endif
        for (; i < d_k; ++i) {
            z[i] = k[i] * brho;
        }
    }

    // 7. Residual rank reduction: Plane (Givens) or Spectral (FP64 Jacobi + Householder)
    if (cfg->update_mode == WUKONG_GDN_UPDATE_PLANE) {
        const double z2 = (double) vec_dot_f32(d_k, z, z);
        int32_t best_j   = 0;
        double  best_loss = 1e300;
        double  best_h    = 1.0;
        double  best_s    = 0.0;

        for (int32_t j = 0; j < r; ++j) {
            const float * a_col = A + (size_t) j * d_k;
            float ajj_f = 0.0f, ajz_f = 0.0f;
            vec_dual_dot_f32(d_k, a_col, a_col, z, &ajj_f, &ajz_f);
            const double ajj = (double) ajj_f;
            const double ajz = (double) ajz_f;

            // Rescale 2x2 Gram matrix before solving (Appendix B safeguard)
            const double scale_g = std::max(std::max(ajj, z2), 1e-30);
            const double g00     = ajj / scale_g;
            const double g11     = z2  / scale_g;
            const double g01     = ajz / scale_g;
            const double tr      = g00 + g11;
            const double diff    = g00 - g11;
            const double disc    = sqrt(diff * diff + 4.0 * g01 * g01);
            const double lmax    = 0.5 * (tr + disc);
            const double det     = std::max(0.0, g00 * g11 - g01 * g01);
            const double lmin    = ((tr + disc) > 0.0) ? ((2.0 * det) / (tr + disc)) : 0.0;
            const double loss    = lmin * scale_g;

            // Break ties by lowest index
            if (j == 0 || loss < best_loss * (1.0 - 1e-12)) {
                best_j    = j;
                best_loss = loss;
                if (fabs(g01) <= 1e-15 * std::max(1.0, tr)) {
                    if (g00 >= g11) {
                        best_h = 1.0; best_s = 0.0;
                    } else {
                        best_h = 0.0; best_s = 1.0;
                    }
                } else {
                    double vx, vy;
                    if (g00 >= g11) {
                        vx = lmax - g11;
                        vy = g01;
                    } else {
                        vx = g01;
                        vy = lmax - g00;
                    }
                    const double vn = sqrt(vx * vx + vy * vy);
                    best_h = vx / vn;
                    best_s = vy / vn;
                }
            }
        }

        const float hf = (float) best_h;
        const float sf = (float) best_s;

        // Rotate U[:, best_j] = hf * U_old[:, best_j] + sf * w, renormalize & rescale paired A[:, best_j]
        float * u_dst_f32 = (U_ptr == U_work)
            ? (U_work + (size_t) best_j * U_stride)
            : (reinterpret_cast<float *>(base + layout->u_off + (size_t) best_j * layout->u_col_stride_bytes));
        {
            int32_t i = 0;
#if WUKONG_GDN_SIMD_256
            const __m256 vhf = _mm256_set1_ps(hf);
            const __m256 vsf = _mm256_set1_ps(sf);
            for (; i + 15 < d_v; i += 16) {
                const __m256 uo0 = _mm256_loadu_ps(u_dst_f32 + i);
                const __m256 uo1 = _mm256_loadu_ps(u_dst_f32 + i + 8);
                _mm256_storeu_ps(u_dst_f32 + i,     WUKONG_GDN_FMADD_256(vsf, _mm256_loadu_ps(w + i),     _mm256_mul_ps(vhf, uo0)));
                _mm256_storeu_ps(u_dst_f32 + i + 8, WUKONG_GDN_FMADD_256(vsf, _mm256_loadu_ps(w + i + 8), _mm256_mul_ps(vhf, uo1)));
            }
            for (; i + 7 < d_v; i += 8) {
                const __m256 uo = _mm256_loadu_ps(u_dst_f32 + i);
                const __m256 un = WUKONG_GDN_FMADD_256(vsf, _mm256_loadu_ps(w + i), _mm256_mul_ps(vhf, uo));
                _mm256_storeu_ps(u_dst_f32 + i, un);
            }
#elif WUKONG_GDN_SIMD_128
            const __m128 vhf = _mm_set1_ps(hf);
            const __m128 vsf = _mm_set1_ps(sf);
            for (; i + 3 < d_v; i += 4) {
                const __m128 uo = _mm_loadu_ps(u_dst_f32 + i);
                const __m128 un = WUKONG_GDN_FMADD(vsf, _mm_loadu_ps(w + i), _mm_mul_ps(vhf, uo));
                _mm_storeu_ps(u_dst_f32 + i, un);
            }
#endif
            for (; i < d_v; ++i) {
                u_dst_f32[i] = hf * u_dst_f32[i] + sf * w[i];
            }
        }
        const float u_norm = sqrtf(vec_dot_f32(d_v, u_dst_f32, u_dst_f32));
        if (u_norm > 0.0f) {
            const float inv_un = 1.0f / u_norm;
            int32_t i = 0;
#if WUKONG_GDN_SIMD_256
            const __m256 vi = _mm256_set1_ps(inv_un);
            for (; i + 15 < d_v; i += 16) {
                _mm256_storeu_ps(u_dst_f32 + i,     _mm256_mul_ps(_mm256_loadu_ps(u_dst_f32 + i),     vi));
                _mm256_storeu_ps(u_dst_f32 + i + 8, _mm256_mul_ps(_mm256_loadu_ps(u_dst_f32 + i + 8), vi));
            }
            for (; i + 7 < d_v; i += 8) {
                _mm256_storeu_ps(u_dst_f32 + i, _mm256_mul_ps(_mm256_loadu_ps(u_dst_f32 + i), vi));
            }
#elif WUKONG_GDN_SIMD_128
            const __m128 vi = _mm_set1_ps(inv_un);
            for (; i + 3 < d_v; i += 4) {
                _mm_storeu_ps(u_dst_f32 + i, _mm_mul_ps(_mm_loadu_ps(u_dst_f32 + i), vi));
            }
#endif
            for (; i < d_v; ++i) {
                u_dst_f32[i] *= inv_un;
            }
        }
        if (u_fp16) {
            uint16_t * uh = reinterpret_cast<uint16_t *>(base + layout->u_off + (size_t) best_j * layout->u_col_stride_bytes);
            pack_col_f16(d_v, uh, u_dst_f32);
        }

        // Rotate A[:, best_j] = u_norm * (hf * A[:, best_j] + sf * z)
        {
            const float ahf = hf * (u_norm > 0.0f ? u_norm : 1.0f);
            const float asf = sf * (u_norm > 0.0f ? u_norm : 1.0f);
            float * a_rot = A + (size_t) best_j * d_k;
            update_col_f32_to_f32(d_k, a_rot, a_rot, z, ahf, asf);
        }

        // Pack all r columns of A into B
        float * sb = layout->b_scales_bytes > 0 ? reinterpret_cast<float *>(base + layout->b_scales_off) : nullptr;
        for (int32_t j = 0; j < r; ++j) {
            const float * a_col = A + (size_t) j * d_k;
            uint8_t * dst       = base + layout->b_off + (size_t) j * layout->b_col_stride_bytes;
            if (b_kind == WUKONG_ST_FP32) {
                memcpy(dst, a_col, (size_t) d_k * sizeof(float));
            } else if (b_kind == WUKONG_ST_FP16) {
                pack_col_f16(d_k, reinterpret_cast<uint16_t *>(dst), a_col);
            } else {
                pack_col_i8(d_k, reinterpret_cast<int8_t *>(dst), sb + j, a_col);
            }
        }
    } else {
        // WUKONG_GDN_UPDATE_SPECTRAL
        const int32_t m = r + 1;
        double M[(WUKONG_GDN_COMP_MAX_RANK + 1) * (WUKONG_GDN_COMP_MAX_RANK + 1)];
        double d_min[WUKONG_GDN_COMP_MAX_RANK + 1];

        for (int32_t j0 = 0; j0 < r; ++j0) {
            const float * col0 = A + (size_t) j0 * d_k;
            for (int32_t j1 = j0; j1 < r; ++j1) {
                const float * col1 = A + (size_t) j1 * d_k;
                const double dot   = (double) vec_dot_f32(d_k, col0, col1);
                M[j0 * m + j1] = M[j1 * m + j0] = dot;
            }
            const double dz = (double) vec_dot_f32(d_k, col0, z);
            M[j0 * m + r] = M[r * m + j0] = dz;
        }
        M[r * m + r] = (double) vec_dot_f32(d_k, z, z);

        jacobi_min_eigenvector_f64(m, M, d_min);

        // Householder vector v_hh = d_min + sign(d_min[r]) * e_r
        double v_hh[WUKONG_GDN_COMP_MAX_RANK + 1];
        for (int32_t j = 0; j < m; ++j) v_hh[j] = d_min[j];
        const double sig = (d_min[r] >= 0.0) ? 1.0 : -1.0;
        v_hh[r] += sig;
        double vv = 0.0;
        for (int32_t j = 0; j < m; ++j) vv += v_hh[j] * v_hh[j];
        const double beta_hh = (vv > 0.0) ? (2.0 / vv) : 0.0;

        float v_hh_f[WUKONG_GDN_COMP_MAX_RANK + 1];
        for (int32_t j = 0; j < m; ++j) v_hh_f[j] = (float) (v_hh[j]);
        const float beta_hh_f = (float) beta_hh;

        // Apply Householder reflection to X = [A, z] -> B_new (stored in-place in A)
        {
            const float kv = v_hh_f[r] * beta_hh_f;
            int32_t i = 0;
#if WUKONG_GDN_SIMD_256
            const __m256 vkv = _mm256_set1_ps(kv);
            for (; i + 7 < d_k; i += 8) {
                _mm256_storeu_ps(dot_vec + i, _mm256_mul_ps(_mm256_loadu_ps(z + i), vkv));
            }
#elif WUKONG_GDN_SIMD_128
            const __m128 vkv = _mm_set1_ps(kv);
            for (; i + 3 < d_k; i += 4) {
                _mm_storeu_ps(dot_vec + i, _mm_mul_ps(_mm_loadu_ps(z + i), vkv));
            }
#endif
            for (; i < d_k; ++i) {
                dot_vec[i] = z[i] * kv;
            }
            for (int32_t j = 0; j < r; ++j) {
                const float * aj = A + (size_t) j * d_k;
                const float vj   = v_hh_f[j] * beta_hh_f;
                i = 0;
#if WUKONG_GDN_SIMD_256
                const __m256 vvj = _mm256_set1_ps(vj);
                for (; i + 7 < d_k; i += 8) {
                    _mm256_storeu_ps(dot_vec + i, WUKONG_GDN_FMADD_256(_mm256_loadu_ps(aj + i), vvj, _mm256_loadu_ps(dot_vec + i)));
                }
#elif WUKONG_GDN_SIMD_128
                const __m128 vvj = _mm_set1_ps(vj);
                for (; i + 3 < d_k; i += 4) {
                    _mm_storeu_ps(dot_vec + i, WUKONG_GDN_FMADD(_mm_loadu_ps(aj + i), vvj, _mm_loadu_ps(dot_vec + i)));
                }
#endif
                for (; i < d_k; ++i) {
                    dot_vec[i] += aj[i] * vj;
                }
            }
            for (int32_t j = 0; j < r; ++j) {
                float * aj     = A + (size_t) j * d_k;
                const float vj = v_hh_f[j];
                i = 0;
#if WUKONG_GDN_SIMD_256
                const __m256 vvj = _mm256_set1_ps(vj);
                for (; i + 7 < d_k; i += 8) {
                    _mm256_storeu_ps(aj + i, WUKONG_GDN_FNMADD_256(vvj, _mm256_loadu_ps(dot_vec + i), _mm256_loadu_ps(aj + i)));
                }
#elif WUKONG_GDN_SIMD_128
                const __m128 vvj = _mm_set1_ps(vj);
                for (; i + 3 < d_k; i += 4) {
                    _mm_storeu_ps(aj + i, WUKONG_GDN_FNMADD(vvj, _mm_loadu_ps(dot_vec + i), _mm_loadu_ps(aj + i)));
                }
#endif
                for (; i < d_k; ++i) {
                    aj[i] -= vj * dot_vec[i];
                }
            }
        }

        // Apply Householder reflection to V = [U, w] -> U_new
        float * U_mut = (U_ptr == U_work)
            ? U_work
            : reinterpret_cast<float *>(base + layout->u_off);
        const int32_t U_mut_stride = (U_ptr == U_work) ? d_v : U_stride;
        {
            const float wv = v_hh_f[r] * beta_hh_f;
            int32_t i = 0;
#if WUKONG_GDN_SIMD_256
            const __m256 vwv = _mm256_set1_ps(wv);
            for (; i + 7 < d_v; i += 8) {
                _mm256_storeu_ps(dot_vec + i, _mm256_mul_ps(_mm256_loadu_ps(w + i), vwv));
            }
#elif WUKONG_GDN_SIMD_128
            const __m128 vwv = _mm_set1_ps(wv);
            for (; i + 3 < d_v; i += 4) {
                _mm_storeu_ps(dot_vec + i, _mm_mul_ps(_mm_loadu_ps(w + i), vwv));
            }
#endif
            for (; i < d_v; ++i) {
                dot_vec[i] = w[i] * wv;
            }
            for (int32_t j = 0; j < r; ++j) {
                const float * uj = U_mut + (size_t) j * U_mut_stride;
                const float vj   = v_hh_f[j] * beta_hh_f;
                i = 0;
#if WUKONG_GDN_SIMD_256
                const __m256 vvj = _mm256_set1_ps(vj);
                for (; i + 7 < d_v; i += 8) {
                    _mm256_storeu_ps(dot_vec + i, WUKONG_GDN_FMADD_256(_mm256_loadu_ps(uj + i), vvj, _mm256_loadu_ps(dot_vec + i)));
                }
#elif WUKONG_GDN_SIMD_128
                const __m128 vvj = _mm_set1_ps(vj);
                for (; i + 3 < d_v; i += 4) {
                    _mm_storeu_ps(dot_vec + i, WUKONG_GDN_FMADD(_mm_loadu_ps(uj + i), vvj, _mm_loadu_ps(dot_vec + i)));
                }
#endif
                for (; i < d_v; ++i) {
                    dot_vec[i] += uj[i] * vj;
                }
            }
            for (int32_t j = 0; j < r; ++j) {
                float * uj     = U_mut + (size_t) j * U_mut_stride;
                const float vj = v_hh_f[j];
                i = 0;
#if WUKONG_GDN_SIMD_256
                const __m256 vvj = _mm256_set1_ps(vj);
                for (; i + 7 < d_v; i += 8) {
                    _mm256_storeu_ps(uj + i, WUKONG_GDN_FNMADD_256(vvj, _mm256_loadu_ps(dot_vec + i), _mm256_loadu_ps(uj + i)));
                }
#elif WUKONG_GDN_SIMD_128
                const __m128 vvj = _mm_set1_ps(vj);
                for (; i + 3 < d_v; i += 4) {
                    _mm_storeu_ps(uj + i, WUKONG_GDN_FNMADD(vvj, _mm_loadu_ps(dot_vec + i), _mm_loadu_ps(uj + i)));
                }
#endif
                for (; i < d_v; ++i) {
                    uj[i] -= vj * dot_vec[i];
                }
            }
        }

        // Orthogonality check & safeguard (Appendix B: tolerance 5e-5)
        double max_u_err = 0.0;
        for (int32_t j0 = 0; j0 < r; ++j0) {
            const float * u0 = U_mut + (size_t) j0 * U_mut_stride;
            for (int32_t j1 = j0; j1 < r; ++j1) {
                const float * u1 = U_mut + (size_t) j1 * U_mut_stride;
                const double dot = (double) vec_dot_f32(d_v, u0, u1);
                const double err = fabs(dot - (j0 == j1 ? 1.0 : 0.0));
                if (err > max_u_err) max_u_err = err;
            }
        }
        if (stats && max_u_err > stats->max_u_orth_err) {
            stats->max_u_orth_err = max_u_err;
        }
        if (max_u_err > 5e-5) {
            if (stats) stats->spectral_repairs++;
            for (int32_t j = 0; j < r; ++j) {
                float * uj = U_mut + (size_t) j * U_mut_stride;
                if (!orthogonalize_against_E_and_U(
                        d_v, c, E, E_col_stride_floats,
                        j, U_mut, U_mut_stride,
                        uj, p, s, 1e-4f)) {
                    for (int32_t coord = 0; coord < d_v; ++coord) {
                        memset(uj, 0, (size_t) d_v * sizeof(float));
                        uj[coord] = 1.0f;
                        if (orthogonalize_against_E_and_U(
                                d_v, c, E, E_col_stride_floats,
                                j, U_mut, U_mut_stride,
                                uj, p, s, 1e-4f)) {
                            break;
                        }
                    }
                }
            }
        }

        if (u_fp16) {
            for (int32_t j = 0; j < r; ++j) {
                uint16_t * uh = reinterpret_cast<uint16_t *>(base + layout->u_off + (size_t) j * layout->u_col_stride_bytes);
                pack_col_f16(d_v, uh, U_mut + (size_t) j * U_mut_stride);
            }
        }

        // Pack B' from A
        float * sb = layout->b_scales_bytes > 0 ? reinterpret_cast<float *>(base + layout->b_scales_off) : nullptr;
        for (int32_t j = 0; j < r; ++j) {
            const float * a_col = A + (size_t) j * d_k;
            uint8_t * dst       = base + layout->b_off + (size_t) j * layout->b_col_stride_bytes;
            if (b_kind == WUKONG_ST_FP32) {
                memcpy(dst, a_col, (size_t) d_k * sizeof(float));
            } else if (b_kind == WUKONG_ST_FP16) {
                pack_col_f16(d_k, reinterpret_cast<uint16_t *>(dst), a_col);
            } else {
                pack_col_i8(d_k, reinterpret_cast<int8_t *>(dst), sb + j, a_col);
            }
        }
    }
}

void wukong_gdn_comp_forward_slice(
        const struct wukong_gdn_comp_config      * cfg,
        const struct wukong_gdn_comp_head_layout * layout,
        void                                     * state_base,
        size_t                                     seq_stride_bytes,
        size_t                                     head_stride_bytes,
        const float                              * E_layer_base,
        int32_t                                    E_col_stride_floats,
        size_t                                     E_head_stride_floats,
        const float                              * q_base,
        size_t                                     q_tok_stride,
        size_t                                     q_head_stride,
        size_t                                     q_seq_stride,
        const float                              * k_base,
        size_t                                     k_tok_stride,
        size_t                                     k_head_stride,
        size_t                                     k_seq_stride,
        const float                              * v_base,
        size_t                                     v_tok_stride,
        size_t                                     v_head_stride,
        size_t                                     v_seq_stride,
        const float                              * g_base,
        size_t                                     g_tok_stride,
        size_t                                     g_head_stride,
        size_t                                     g_seq_stride,
        const float                              * beta_base,
        size_t                                     beta_tok_stride,
        size_t                                     beta_head_stride,
        size_t                                     beta_seq_stride,
        bool                                       raw_gates,
        const float                              * dt_bias,
        const float                              * ssm_a,
        float                                    * y_base,
        size_t                                     y_tok_stride,
        size_t                                     y_head_stride,
        size_t                                     y_seq_stride,
        int64_t                                    n_heads_q,
        int64_t                                    n_heads_k,
        int64_t                                    n_heads_v,
        int64_t                                    n_tokens,
        int64_t                                    ir0,
        int64_t                                    ir1,
        float                                      out_scale,
        float                                    * scratch,
        struct wukong_gdn_comp_stats             * stats) {
    uint8_t * s_bytes = static_cast<uint8_t *>(state_base);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t hv  = ir % n_heads_v;
        const int64_t seq = ir / n_heads_v;
        const int64_t hq  = hv % n_heads_q;
        const int64_t hk  = hv % n_heads_k;

        void * head_buf = s_bytes + (size_t) seq * seq_stride_bytes + (size_t) hv * head_stride_bytes;
        const float * E_head = E_layer_base ? (E_layer_base + (size_t) hv * E_head_stride_floats) : nullptr;

        const float * qp = q_base    + (size_t) seq * q_seq_stride    + (size_t) hq * q_head_stride;
        const float * kp = k_base    + (size_t) seq * k_seq_stride    + (size_t) hk * k_head_stride;
        const float * vp = v_base    + (size_t) seq * v_seq_stride    + (size_t) hv * v_head_stride;
        const float * gp = g_base    + (size_t) seq * g_seq_stride    + (size_t) hv * g_head_stride;
        const float * bp = beta_base + (size_t) seq * beta_seq_stride + (size_t) hv * beta_head_stride;
        float       * yp = y_base    + (size_t) seq * y_seq_stride    + (size_t) hv * y_head_stride;

        for (int64_t t = 0; t < n_tokens; ++t) {
            float g_val    = gp[0];
            float beta_val = bp[0];
            if (raw_gates) {
                beta_val = 1.0f / (1.0f + expf(-beta_val));
                const float x = g_val + dt_bias[hv];
                const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                g_val = sp * ssm_a[hv];
            }
            const float alpha_val = expf(g_val);

            wukong_gdn_comp_step_head(
                cfg, layout, head_buf, E_head, E_col_stride_floats,
                qp, kp, vp, alpha_val, beta_val, out_scale, yp, scratch, stats);

            qp += q_tok_stride;
            kp += k_tok_stride;
            vp += v_tok_stride;
            gp += g_tok_stride;
            bp += beta_tok_stride;
            yp += y_tok_stride;
        }
    }
}

// ============================================================================
// Exact Dense Reference Step (256-bit AVX2 + 128-bit L1D-tiled SIMD paths)
// ============================================================================

void wukong_gdn_comp_dense_step_ref(
        int32_t       d_k,
        int32_t       d_v,
        float       * s_transposed,
        const float * q,
        const float * k,
        const float * v,
        float         alpha,
        float         beta,
        float         out_scale,
        float       * y_out) {
#if WUKONG_GDN_SIMD_256
    if ((d_k % 8 == 0)) {
        const float kq_dot = vec_dot_f32(d_k, k, q);
        const __m256 vg    = _mm256_set1_ps(alpha);

        for (int32_t j0 = 0; j0 < d_v; j0 += 16) {
            const int32_t n_tile = std::min<int32_t>(16, d_v - j0);
            float d_tile[16];

            int32_t jj = 0;
            for (; jj + 3 < n_tile; jj += 4) {
                const float * r0 = s_transposed + (size_t) (j0 + jj + 0) * d_k;
                const float * r1 = s_transposed + (size_t) (j0 + jj + 1) * d_k;
                const float * r2 = s_transposed + (size_t) (j0 + jj + 2) * d_k;
                const float * r3 = s_transposed + (size_t) (j0 + jj + 3) * d_k;

                __m256 sk0 = _mm256_setzero_ps(), sk1 = _mm256_setzero_ps(), sk2 = _mm256_setzero_ps(), sk3 = _mm256_setzero_ps();
                __m256 sq0 = _mm256_setzero_ps(), sq1 = _mm256_setzero_ps(), sq2 = _mm256_setzero_ps(), sq3 = _mm256_setzero_ps();

                for (int32_t i = 0; i < d_k; i += 8) {
                    const __m256 vk = _mm256_loadu_ps(k + i);
                    const __m256 vq = _mm256_loadu_ps(q + i);
                    const __m256 s0 = _mm256_loadu_ps(r0 + i);
                    const __m256 s1 = _mm256_loadu_ps(r1 + i);
                    const __m256 s2 = _mm256_loadu_ps(r2 + i);
                    const __m256 s3 = _mm256_loadu_ps(r3 + i);
                    sk0 = WUKONG_GDN_FMADD_256(s0, vk, sk0); sq0 = WUKONG_GDN_FMADD_256(s0, vq, sq0);
                    sk1 = WUKONG_GDN_FMADD_256(s1, vk, sk1); sq1 = WUKONG_GDN_FMADD_256(s1, vq, sq1);
                    sk2 = WUKONG_GDN_FMADD_256(s2, vk, sk2); sq2 = WUKONG_GDN_FMADD_256(s2, vq, sq2);
                    sk3 = WUKONG_GDN_FMADD_256(s3, vk, sk3); sq3 = WUKONG_GDN_FMADD_256(s3, vq, sq3);
                }

                const float dj0 = (v[j0 + jj + 0] - alpha * wukong_hsum_m256(sk0)) * beta;
                const float dj1 = (v[j0 + jj + 1] - alpha * wukong_hsum_m256(sk1)) * beta;
                const float dj2 = (v[j0 + jj + 2] - alpha * wukong_hsum_m256(sk2)) * beta;
                const float dj3 = (v[j0 + jj + 3] - alpha * wukong_hsum_m256(sk3)) * beta;

                d_tile[jj + 0] = dj0; d_tile[jj + 1] = dj1; d_tile[jj + 2] = dj2; d_tile[jj + 3] = dj3;

                y_out[j0 + jj + 0] = (alpha * wukong_hsum_m256(sq0) + dj0 * kq_dot) * out_scale;
                y_out[j0 + jj + 1] = (alpha * wukong_hsum_m256(sq1) + dj1 * kq_dot) * out_scale;
                y_out[j0 + jj + 2] = (alpha * wukong_hsum_m256(sq2) + dj2 * kq_dot) * out_scale;
                y_out[j0 + jj + 3] = (alpha * wukong_hsum_m256(sq3) + dj3 * kq_dot) * out_scale;
            }
            for (; jj < n_tile; ++jj) {
                const float * r0 = s_transposed + (size_t) (j0 + jj) * d_k;
                float sk = 0.0f, sq = 0.0f;
                vec_dual_dot_f32(d_k, r0, k, q, &sk, &sq);
                const float dj = (v[j0 + jj] - alpha * sk) * beta;
                d_tile[jj] = dj;
                y_out[j0 + jj] = (alpha * sq + dj * kq_dot) * out_scale;
            }

            jj = 0;
            for (; jj + 3 < n_tile; jj += 4) {
                float * r0 = s_transposed + (size_t) (j0 + jj + 0) * d_k;
                float * r1 = s_transposed + (size_t) (j0 + jj + 1) * d_k;
                float * r2 = s_transposed + (size_t) (j0 + jj + 2) * d_k;
                float * r3 = s_transposed + (size_t) (j0 + jj + 3) * d_k;
                const __m256 vd0 = _mm256_set1_ps(d_tile[jj + 0]);
                const __m256 vd1 = _mm256_set1_ps(d_tile[jj + 1]);
                const __m256 vd2 = _mm256_set1_ps(d_tile[jj + 2]);
                const __m256 vd3 = _mm256_set1_ps(d_tile[jj + 3]);

                for (int32_t i = 0; i < d_k; i += 8) {
                    const __m256 vk = _mm256_loadu_ps(k + i);
                    const __m256 s0 = _mm256_mul_ps(vg, _mm256_loadu_ps(r0 + i));
                    const __m256 s1 = _mm256_mul_ps(vg, _mm256_loadu_ps(r1 + i));
                    const __m256 s2 = _mm256_mul_ps(vg, _mm256_loadu_ps(r2 + i));
                    const __m256 s3 = _mm256_mul_ps(vg, _mm256_loadu_ps(r3 + i));
                    _mm256_storeu_ps(r0 + i, WUKONG_GDN_FMADD_256(vd0, vk, s0));
                    _mm256_storeu_ps(r1 + i, WUKONG_GDN_FMADD_256(vd1, vk, s1));
                    _mm256_storeu_ps(r2 + i, WUKONG_GDN_FMADD_256(vd2, vk, s2));
                    _mm256_storeu_ps(r3 + i, WUKONG_GDN_FMADD_256(vd3, vk, s3));
                }
            }
            for (; jj < n_tile; ++jj) {
                float * r0 = s_transposed + (size_t) (j0 + jj) * d_k;
                update_col_f32_to_f32(d_k, r0, r0, k, alpha, d_tile[jj]);
            }
        }
        return;
    }
#elif WUKONG_GDN_SIMD_128
    if ((d_k % 4 == 0)) {
        const float kq_dot = vec_dot_f32(d_k, k, q);
        const __m128 vg    = _mm_set1_ps(alpha);

        for (int32_t j0 = 0; j0 < d_v; j0 += 16) {
            const int32_t n_tile = std::min<int32_t>(16, d_v - j0);
            float d_tile[16];

            int32_t jj = 0;
            for (; jj + 3 < n_tile; jj += 4) {
                const float * r0 = s_transposed + (size_t) (j0 + jj + 0) * d_k;
                const float * r1 = s_transposed + (size_t) (j0 + jj + 1) * d_k;
                const float * r2 = s_transposed + (size_t) (j0 + jj + 2) * d_k;
                const float * r3 = s_transposed + (size_t) (j0 + jj + 3) * d_k;

                __m128 sk0 = _mm_setzero_ps(), sk1 = _mm_setzero_ps(), sk2 = _mm_setzero_ps(), sk3 = _mm_setzero_ps();
                __m128 sq0 = _mm_setzero_ps(), sq1 = _mm_setzero_ps(), sq2 = _mm_setzero_ps(), sq3 = _mm_setzero_ps();

                for (int32_t i = 0; i < d_k; i += 4) {
                    const __m128 vk = _mm_loadu_ps(k + i);
                    const __m128 vq = _mm_loadu_ps(q + i);
                    const __m128 s0 = _mm_loadu_ps(r0 + i);
                    const __m128 s1 = _mm_loadu_ps(r1 + i);
                    const __m128 s2 = _mm_loadu_ps(r2 + i);
                    const __m128 s3 = _mm_loadu_ps(r3 + i);
                    sk0 = WUKONG_GDN_FMADD(s0, vk, sk0); sq0 = WUKONG_GDN_FMADD(s0, vq, sq0);
                    sk1 = WUKONG_GDN_FMADD(s1, vk, sk1); sq1 = WUKONG_GDN_FMADD(s1, vq, sq1);
                    sk2 = WUKONG_GDN_FMADD(s2, vk, sk2); sq2 = WUKONG_GDN_FMADD(s2, vq, sq2);
                    sk3 = WUKONG_GDN_FMADD(s3, vk, sk3); sq3 = WUKONG_GDN_FMADD(s3, vq, sq3);
                }

                const float dj0 = (v[j0 + jj + 0] - alpha * wukong_hsum_m128(sk0)) * beta;
                const float dj1 = (v[j0 + jj + 1] - alpha * wukong_hsum_m128(sk1)) * beta;
                const float dj2 = (v[j0 + jj + 2] - alpha * wukong_hsum_m128(sk2)) * beta;
                const float dj3 = (v[j0 + jj + 3] - alpha * wukong_hsum_m128(sk3)) * beta;

                d_tile[jj + 0] = dj0; d_tile[jj + 1] = dj1; d_tile[jj + 2] = dj2; d_tile[jj + 3] = dj3;

                y_out[j0 + jj + 0] = (alpha * wukong_hsum_m128(sq0) + dj0 * kq_dot) * out_scale;
                y_out[j0 + jj + 1] = (alpha * wukong_hsum_m128(sq1) + dj1 * kq_dot) * out_scale;
                y_out[j0 + jj + 2] = (alpha * wukong_hsum_m128(sq2) + dj2 * kq_dot) * out_scale;
                y_out[j0 + jj + 3] = (alpha * wukong_hsum_m128(sq3) + dj3 * kq_dot) * out_scale;
            }
            for (; jj < n_tile; ++jj) {
                const float * r0 = s_transposed + (size_t) (j0 + jj) * d_k;
                float sk = 0.0f, sq = 0.0f;
                vec_dual_dot_f32(d_k, r0, k, q, &sk, &sq);
                const float dj = (v[j0 + jj] - alpha * sk) * beta;
                d_tile[jj] = dj;
                y_out[j0 + jj] = (alpha * sq + dj * kq_dot) * out_scale;
            }

            jj = 0;
            for (; jj + 3 < n_tile; jj += 4) {
                float * r0 = s_transposed + (size_t) (j0 + jj + 0) * d_k;
                float * r1 = s_transposed + (size_t) (j0 + jj + 1) * d_k;
                float * r2 = s_transposed + (size_t) (j0 + jj + 2) * d_k;
                float * r3 = s_transposed + (size_t) (j0 + jj + 3) * d_k;
                const __m128 vd0 = _mm_set1_ps(d_tile[jj + 0]);
                const __m128 vd1 = _mm_set1_ps(d_tile[jj + 1]);
                const __m128 vd2 = _mm_set1_ps(d_tile[jj + 2]);
                const __m128 vd3 = _mm_set1_ps(d_tile[jj + 3]);

                for (int32_t i = 0; i < d_k; i += 4) {
                    const __m128 vk = _mm_loadu_ps(k + i);
                    const __m128 s0 = _mm_mul_ps(vg, _mm_loadu_ps(r0 + i));
                    const __m128 s1 = _mm_mul_ps(vg, _mm_loadu_ps(r1 + i));
                    const __m128 s2 = _mm_mul_ps(vg, _mm_loadu_ps(r2 + i));
                    const __m128 s3 = _mm_mul_ps(vg, _mm_loadu_ps(r3 + i));
                    _mm_storeu_ps(r0 + i, WUKONG_GDN_FMADD(vd0, vk, s0));
                    _mm_storeu_ps(r1 + i, WUKONG_GDN_FMADD(vd1, vk, s1));
                    _mm_storeu_ps(r2 + i, WUKONG_GDN_FMADD(vd2, vk, s2));
                    _mm_storeu_ps(r3 + i, WUKONG_GDN_FMADD(vd3, vk, s3));
                }
            }
            for (; jj < n_tile; ++jj) {
                float * r0 = s_transposed + (size_t) (j0 + jj) * d_k;
                update_col_f32_to_f32(d_k, r0, r0, k, alpha, d_tile[jj]);
            }
        }
        return;
    }
#endif
    for (int32_t j = 0; j < d_v; ++j) {
        float * row = s_transposed + (size_t) j * d_k;
        float sk = 0.0f;
        for (int32_t i = 0; i < d_k; ++i) {
            row[i] *= alpha;
            sk += row[i] * k[i];
        }
        const float dj = (v[j] - sk) * beta;
        float sq = 0.0f;
        for (int32_t i = 0; i < d_k; ++i) {
            row[i] += dj * k[i];
            sq += row[i] * q[i];
        }
        y_out[j] = sq * out_scale;
    }
}

bool wukong_gdn_comp_bind_numa_heads(
        void    * state_base,
        int64_t   n_rows,
        size_t    row_bytes,
        int64_t   n_heads_v,
        size_t    head_bytes) {
    return ggml_topology_bind_recurrent_numa_heads(state_base, n_rows, row_bytes, n_heads_v, head_bytes);
}

const char * wukong_gdn_comp_active_isa_name(void) {
#if WUKONG_GDN_SIMD_256
    return "256bit-AVX2+FMA3+F16C";
#elif !WUKONG_GDN_SIMD_128
    return "scalar";
#elif defined(__AVX__) && defined(__FMA__) && defined(__F16C__)
    return "128bit-AVX+FMA3+F16C";
#elif defined(__AVX__) && defined(__FMA4__) && defined(__F16C__)
    return "128bit-AVX+FMA4+F16C";
#elif defined(__AVX__)
    return "128bit-AVX+SSE4.1";
#elif defined(__SSE4_1__)
    return "128bit-SSE4.1";
#else
    return "128bit-SSE2";
#endif
}
