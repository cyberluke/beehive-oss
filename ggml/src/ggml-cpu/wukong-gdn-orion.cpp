#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#    define _CRT_SECURE_NO_WARNINGS 1
#endif

#include "wukong-gdn-orion.h"

#include "ggml-cpu-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_AMD64) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#    if defined(_MSC_VER) && !defined(__clang__)
#        include <intrin.h>
#    else
#        include <x86intrin.h>
#    endif
#    define WUKONG_GDN_ORION_X86 1
#else
#    define WUKONG_GDN_ORION_X86 0
#endif

#if WUKONG_GDN_ORION_X86 && (defined(__SSE2__) || defined(_M_AMD64) || defined(_M_X64))
#    define WUKONG_GDN_ORION_SSE2 1
#else
#    define WUKONG_GDN_ORION_SSE2 0
#endif

#if WUKONG_GDN_ORION_SSE2 && defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#    define WUKONG_GDN_ORION_AVX2 1
#else
#    define WUKONG_GDN_ORION_AVX2 0
#endif

namespace {

// ----------------------------------------------------------------------------
// Scalar math helpers (exact match to ggml ops.cpp / test-hadamard-gdn.cpp)
// ----------------------------------------------------------------------------

static inline float orion_softplus_f32(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

static inline float orion_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float orion_silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// ----------------------------------------------------------------------------
// Piledriver-native 128-bit x86 SIMD helpers (zero AVX2/BMI2/AVX512)
// ----------------------------------------------------------------------------

#if WUKONG_GDN_ORION_SSE2

static inline __m128 orion_fmadd_ps(__m128 a, __m128 b, __m128 c) {
#if defined(__FMA4__) && !defined(GGML_WUKONG_NO_FMA4)
    return _mm_macc_ps(a, b, c);
#elif defined(__FMA__)
    return _mm_fmadd_ps(a, b, c);
#else
    return _mm_add_ps(_mm_mul_ps(a, b), c);
#endif
}

static inline __m128 orion_fnmadd_ps(__m128 a, __m128 b, __m128 c) {
#if defined(__FMA4__) && !defined(GGML_WUKONG_NO_FMA4)
    return _mm_nmacc_ps(a, b, c);
#elif defined(__FMA__)
    return _mm_fnmadd_ps(a, b, c);
#else
    return _mm_sub_ps(c, _mm_mul_ps(a, b));
#endif
}

static inline __m128 orion_load_f16x4(const ggml_fp16_t * p) {
#if defined(__F16C__)
    return _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) p));
#else
    return _mm_set_ps(
        GGML_FP16_TO_FP32(p[3]),
        GGML_FP16_TO_FP32(p[2]),
        GGML_FP16_TO_FP32(p[1]),
        GGML_FP16_TO_FP32(p[0]));
#endif
}

static inline void orion_store_f16x4(ggml_fp16_t * p, __m128 v) {
#if defined(__F16C__)
    const __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
    _mm_storel_epi64((__m128i *) p, h);
#else
    alignas(16) float tmp[4];
    _mm_store_ps(tmp, v);
    p[0] = GGML_FP32_TO_FP16(tmp[0]);
    p[1] = GGML_FP32_TO_FP16(tmp[1]);
    p[2] = GGML_FP32_TO_FP16(tmp[2]);
    p[3] = GGML_FP32_TO_FP16(tmp[3]);
#endif
}

static inline float orion_hsum_ps(__m128 v) {
    __m128 sh = _mm_movehl_ps(v, v);
    v = _mm_add_ps(v, sh);
    sh = _mm_shuffle_ps(v, v, 0x55);
    v = _mm_add_ss(v, sh);
    return _mm_cvtss_f32(v);
}

// Pure-XMM 4-row horizontal sum: [sum(v0), sum(v1), sum(v2), sum(v3)]
static inline __m128 orion_hsum4_ps(__m128 v0, __m128 v1, __m128 v2, __m128 v3) {
    const __m128 t0 = _mm_unpacklo_ps(v0, v1);
    const __m128 t1 = _mm_unpackhi_ps(v0, v1);
    const __m128 t2 = _mm_unpacklo_ps(v2, v3);
    const __m128 t3 = _mm_unpackhi_ps(v2, v3);
    const __m128 s0 = _mm_add_ps(t0, t1);
    const __m128 s1 = _mm_add_ps(t2, t3);
    const __m128 lo = _mm_movelh_ps(s0, s1);
    const __m128 hi = _mm_movehl_ps(s1, s0);
    return _mm_add_ps(lo, hi);
}

// 128-bit vectorized expf (adapted from ggml vec.h, ~1.45 ULP max error, FMA3/FMA4 safe)
static inline __m128 orion_expf_ps(__m128 x) {
    const __m128 r = _mm_set1_ps(0x1.8p23f);
    const __m128 z = orion_fmadd_ps(x, _mm_set1_ps(0x1.715476p+0f), r);
    const __m128 n = _mm_sub_ps(z, r);
    const __m128 b = orion_fnmadd_ps(
        n, _mm_set1_ps(0x1.7f7d1cp-20f),
        orion_fnmadd_ps(n, _mm_set1_ps(0x1.62e4p-1f), x));
    const __m128i e = _mm_slli_epi32(_mm_castps_si128(z), 23);
    const __m128 k = _mm_castsi128_ps(_mm_add_epi32(e, _mm_castps_si128(_mm_set1_ps(1.0f))));
    const __m128i c = _mm_castps_si128(
        _mm_cmpgt_ps(_mm_andnot_ps(_mm_set1_ps(-0.0f), n), _mm_set1_ps(126.0f)));
    const __m128 u = _mm_mul_ps(b, b);
    const __m128 p0 = orion_fmadd_ps(_mm_set1_ps(0x1.0e4020p-7f), b, _mm_set1_ps(0x1.573e2ep-5f));
    const __m128 p1 = orion_fmadd_ps(_mm_set1_ps(0x1.555e66p-3f), b, _mm_set1_ps(0x1.fffdb6p-2f));
    const __m128 j = orion_fmadd_ps(
        orion_fmadd_ps(p0, u, p1), u, _mm_mul_ps(_mm_set1_ps(0x1.ffffecp-1f), b));
    if (!_mm_movemask_epi8(c)) {
        return orion_fmadd_ps(j, k, k);
    }
    const __m128i g = _mm_and_si128(
        _mm_castps_si128(_mm_cmple_ps(n, _mm_setzero_ps())),
        _mm_set1_epi32((int) 0x82000000u));
    const __m128 s1 = _mm_castsi128_ps(_mm_add_epi32(g, _mm_set1_epi32(0x7f000000)));
    const __m128 s2 = _mm_castsi128_ps(_mm_sub_epi32(e, g));
    const __m128i d = _mm_castps_si128(
        _mm_cmpgt_ps(_mm_andnot_ps(_mm_set1_ps(-0.0f), n), _mm_set1_ps(192.0f)));
    return _mm_or_ps(
        _mm_and_ps(_mm_castsi128_ps(d), _mm_mul_ps(s1, s1)),
        _mm_andnot_ps(_mm_castsi128_ps(d),
            _mm_or_ps(
                _mm_and_ps(_mm_castsi128_ps(c), _mm_mul_ps(orion_fmadd_ps(s2, j, s2), s1)),
                _mm_andnot_ps(_mm_castsi128_ps(c), orion_fmadd_ps(k, j, k)))));
}

static inline __m128 orion_silu_ps(__m128 x) {
    const __m128 one = _mm_set1_ps(1.0f);
    const __m128 neg_x = _mm_sub_ps(_mm_setzero_ps(), x);
    return _mm_div_ps(x, _mm_add_ps(one, orion_expf_ps(neg_x)));
}

#if WUKONG_GDN_ORION_AVX2

static inline __m256 orion_load_f16x8(const ggml_fp16_t * p) {
#if defined(__F16C__) || defined(_MSC_VER)
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) p));
#else
    return _mm256_set_m128(orion_load_f16x4(p + 4), orion_load_f16x4(p));
#endif
}

static inline void orion_store_f16x8(ggml_fp16_t * p, __m256 v) {
#if defined(__F16C__) || defined(_MSC_VER)
    const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
    _mm_storeu_si128((__m128i *) p, h);
#else
    orion_store_f16x4(p + 0, _mm256_castps256_ps128(v));
    orion_store_f16x4(p + 4, _mm256_extractf128_ps(v, 1));
#endif
}

static inline float orion_hsum256_ps(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    return orion_hsum_ps(_mm_add_ps(lo, hi));
}

static inline __m128 orion_hsum4_256_ps(__m256 v0, __m256 v1, __m256 v2, __m256 v3) {
    const __m128 s0 = _mm_add_ps(_mm256_castps256_ps128(v0), _mm256_extractf128_ps(v0, 1));
    const __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(v1), _mm256_extractf128_ps(v1, 1));
    const __m128 s2 = _mm_add_ps(_mm256_castps256_ps128(v2), _mm256_extractf128_ps(v2, 1));
    const __m128 s3 = _mm_add_ps(_mm256_castps256_ps128(v3), _mm256_extractf128_ps(v3, 1));
    return orion_hsum4_ps(s0, s1, s2, s3);
}

static inline __m256 orion_load_2x128_ps(const float * p_lo, const float * p_hi) {
    return _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm_loadu_ps(p_lo)),
        _mm_loadu_ps(p_hi),
        1);
}

static inline void orion_transpose4x4_256_ps(__m256 & r0, __m256 & r1, __m256 & r2, __m256 & r3) {
    const __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    const __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    const __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    const __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    r0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    r1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    r2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    r3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
}

static inline __m256 orion_expf256_ps(__m256 x) {
    const __m256 r = _mm256_set1_ps(0x1.8p23f);
    const __m256 z = _mm256_fmadd_ps(x, _mm256_set1_ps(0x1.715476p+0f), r);
    const __m256 n = _mm256_sub_ps(z, r);
    const __m256 b = _mm256_fnmadd_ps(
        n, _mm256_set1_ps(0x1.7f7d1cp-20f),
        _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.62e4p-1f), x));
    const __m256i e = _mm256_slli_epi32(_mm256_castps_si256(z), 23);
    const __m256 k = _mm256_castsi256_ps(
        _mm256_add_epi32(e, _mm256_castps_si256(_mm256_set1_ps(1.0f))));
    const __m256 c = _mm256_cmp_ps(
        _mm256_andnot_ps(_mm256_set1_ps(-0.0f), n), _mm256_set1_ps(126.0f), _CMP_GT_OQ);
    const __m256 u = _mm256_mul_ps(b, b);
    const __m256 p0 = _mm256_fmadd_ps(_mm256_set1_ps(0x1.0e4020p-7f), b, _mm256_set1_ps(0x1.573e2ep-5f));
    const __m256 p1 = _mm256_fmadd_ps(_mm256_set1_ps(0x1.555e66p-3f), b, _mm256_set1_ps(0x1.fffdb6p-2f));
    const __m256 j = _mm256_fmadd_ps(
        _mm256_fmadd_ps(p0, u, p1), u, _mm256_mul_ps(_mm256_set1_ps(0x1.ffffecp-1f), b));
    if (!_mm256_movemask_ps(c)) {
        return _mm256_fmadd_ps(j, k, k);
    }
    const __m256i g = _mm256_and_si256(
        _mm256_castps_si256(_mm256_cmp_ps(n, _mm256_setzero_ps(), _CMP_LE_OQ)),
        _mm256_set1_epi32((int) 0x82000000u));
    const __m256 s1 = _mm256_castsi256_ps(_mm256_add_epi32(g, _mm256_set1_epi32(0x7f000000)));
    const __m256 s2 = _mm256_castsi256_ps(_mm256_sub_epi32(e, g));
    const __m256 d = _mm256_cmp_ps(
        _mm256_andnot_ps(_mm256_set1_ps(-0.0f), n), _mm256_set1_ps(192.0f), _CMP_GT_OQ);
    return _mm256_or_ps(
        _mm256_and_ps(d, _mm256_mul_ps(s1, s1)),
        _mm256_andnot_ps(d,
            _mm256_or_ps(
                _mm256_and_ps(c, _mm256_mul_ps(_mm256_fmadd_ps(s2, j, s2), s1)),
                _mm256_andnot_ps(c, _mm256_fmadd_ps(k, j, k)))));
}

static inline __m256 orion_silu256_ps(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg_x = _mm256_sub_ps(_mm256_setzero_ps(), x);
    return _mm256_div_ps(x, _mm256_add_ps(one, orion_expf256_ps(neg_x)));
}

#endif // WUKONG_GDN_ORION_AVX2

#endif // WUKONG_GDN_ORION_SSE2

// ----------------------------------------------------------------------------
// Chunk policy & scratch management
// ----------------------------------------------------------------------------

static constexpr int ORION_MAX_CHUNK = 64;
#if WUKONG_GDN_ORION_AVX2
static constexpr int ORION_L1D_TILE_ROWS = 32; // 32 * 128 * 4B = 16 KiB (< 48 KiB AVX2 L1D)
#else
static constexpr int ORION_L1D_TILE_ROWS = 16; // 16 * 128 * 4B = 8 KiB (< 16 KiB Piledriver L1D)
#endif

static int resolve_chunk_size(int requested, int64_t n_tokens) {
    if (n_tokens <= 1 || requested < 0) {
        return 1;
    }
    int c = requested;
    if (c == 0) {
        const char * env = std::getenv("BEEHIVE_GDN_CHUNK");
        if (env && env[0]) {
            c = std::atoi(env);
        }
    }
    if (c <= 0) {
        c = 16; // Optimal L1D fit: K_blk/Q_blk/K_tile (24 KiB on AVX2, 8 KiB on SSE2) + state tile <= L1D
    }
    if (c < 16) {
        c = 16;
    }
    if (c > ORION_MAX_CHUNK) {
        c = ORION_MAX_CHUNK;
    }
    return c;
}

static float * get_orion_scratch(float * caller_scratch, size_t need_floats) {
    if (caller_scratch) {
        return caller_scratch;
    }
    thread_local std::vector<float> tl_scratch;
    if (tl_scratch.size() < need_floats) {
        tl_scratch.resize(need_floats);
    }
    return tl_scratch.data();
}

static inline float * align64_ptr(float * p) {
    const uintptr_t addr = (uintptr_t) p;
    const uintptr_t aligned = (addr + 63u) & ~(uintptr_t) 63u;
    return (float *) aligned;
}

// ----------------------------------------------------------------------------
// Dot products with 4-way independent FMA3/FMA4 accumulators
// ----------------------------------------------------------------------------

static inline float orion_dot_f32(const float * a, const float * b, int64_t n) {
#if WUKONG_GDN_ORION_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 31 < n; i += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i +  0), _mm256_loadu_ps(b + i +  0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i +  8), _mm256_loadu_ps(b + i +  8), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), acc3);
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    for (; i + 7 < n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float sum = orion_hsum256_ps(acc0);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#elif WUKONG_GDN_ORION_SSE2
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    __m128 acc2 = _mm_setzero_ps();
    __m128 acc3 = _mm_setzero_ps();
    int64_t i = 0;
    for (; i + 15 < n; i += 16) {
        acc0 = orion_fmadd_ps(_mm_loadu_ps(a + i +  0), _mm_loadu_ps(b + i +  0), acc0);
        acc1 = orion_fmadd_ps(_mm_loadu_ps(a + i +  4), _mm_loadu_ps(b + i +  4), acc1);
        acc2 = orion_fmadd_ps(_mm_loadu_ps(a + i +  8), _mm_loadu_ps(b + i +  8), acc2);
        acc3 = orion_fmadd_ps(_mm_loadu_ps(a + i + 12), _mm_loadu_ps(b + i + 12), acc3);
    }
    acc0 = _mm_add_ps(_mm_add_ps(acc0, acc1), _mm_add_ps(acc2, acc3));
    for (; i + 3 < n; i += 4) {
        acc0 = orion_fmadd_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i), acc0);
    }
    float sum = orion_hsum_ps(acc0);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#else
    float sum = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#endif
}

// Computes 4 dot products simultaneously: out[0..3] = dot(a, b_rows[0..3])
static inline void orion_dot_1x4_f32(
        const float * a,
        const float * b0,
        const float * b1,
        const float * b2,
        const float * b3,
        int64_t n,
        float out[4]) {
#if WUKONG_GDN_ORION_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 7 < n; i += 8) {
        const __m256 va = _mm256_loadu_ps(a + i);
        acc0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b0 + i), acc0);
        acc1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b1 + i), acc1);
        acc2 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b2 + i), acc2);
        acc3 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b3 + i), acc3);
    }
    const __m128 res = orion_hsum4_256_ps(acc0, acc1, acc2, acc3);
    _mm_storeu_ps(out, res);
    for (; i < n; ++i) {
        const float va = a[i];
        out[0] += va * b0[i];
        out[1] += va * b1[i];
        out[2] += va * b2[i];
        out[3] += va * b3[i];
    }
#elif WUKONG_GDN_ORION_SSE2
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    __m128 acc2 = _mm_setzero_ps();
    __m128 acc3 = _mm_setzero_ps();
    int64_t i = 0;
    for (; i + 3 < n; i += 4) {
        const __m128 va = _mm_loadu_ps(a + i);
        acc0 = orion_fmadd_ps(va, _mm_loadu_ps(b0 + i), acc0);
        acc1 = orion_fmadd_ps(va, _mm_loadu_ps(b1 + i), acc1);
        acc2 = orion_fmadd_ps(va, _mm_loadu_ps(b2 + i), acc2);
        acc3 = orion_fmadd_ps(va, _mm_loadu_ps(b3 + i), acc3);
    }
    const __m128 res = orion_hsum4_ps(acc0, acc1, acc2, acc3);
    _mm_storeu_ps(out, res);
    for (; i < n; ++i) {
        const float va = a[i];
        out[0] += va * b0[i];
        out[1] += va * b1[i];
        out[2] += va * b2[i];
        out[3] += va * b3[i];
    }
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        const float va = a[i];
        s0 += va * b0[i];
        s1 += va * b1[i];
        s2 += va * b2[i];
        s3 += va * b3[i];
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
#endif
}

// ----------------------------------------------------------------------------
// Decode (n_tokens == 1) register-resident fused decay + state update
// Supports both FP32 state (s_in == s_out or s_in != s_out with zero memcpy)
// and FP16 persistent state (F16C narrow storage, FP32 compute).
// ----------------------------------------------------------------------------

static void gdn_decode_step_f32(
        const float * q_d,
        const float * k_d,
        const float * v_d,
        float         g_exp,
        float         beta_val,
        float         scale,
        const float * s_in,
        float *       s_out,
        float *       attn_data,
        int64_t       S_v) {
    const float kq_dot = orion_dot_f32(k_d, q_d, S_v);

#if WUKONG_GDN_ORION_AVX2
    if (S_v % 8 == 0) {
        const __m256 vg256   = _mm256_set1_ps(g_exp);
        const __m128 vg      = _mm_set1_ps(g_exp);
        const __m128 vbeta   = _mm_set1_ps(beta_val);
        const __m128 vscale  = _mm_set1_ps(scale);
        const __m128 vkq_dot = _mm_set1_ps(kq_dot);

        for (int64_t j0 = 0; j0 < S_v; j0 += ORION_L1D_TILE_ROWS) {
            const int64_t n_tile = std::min((int64_t) ORION_L1D_TILE_ROWS, S_v - j0);
            if (j0 + ORION_L1D_TILE_ROWS < S_v) {
                _mm_prefetch((const char *) (s_in + (j0 + ORION_L1D_TILE_ROWS +  0) * S_v), _MM_HINT_T0);
                _mm_prefetch((const char *) (s_in + (j0 + ORION_L1D_TILE_ROWS +  8) * S_v), _MM_HINT_T0);
                _mm_prefetch((const char *) (s_in + (j0 + ORION_L1D_TILE_ROWS + 16) * S_v), _MM_HINT_T0);
                _mm_prefetch((const char *) (s_in + (j0 + ORION_L1D_TILE_ROWS + 24) * S_v), _MM_HINT_T0);
            }
            alignas(32) float d_tile[ORION_L1D_TILE_ROWS];

            // Pass 1: 4-row unrolled 8-float AVX2+FMA accumulators for sk and sq
            int64_t jj = 0;
            for (; jj + 3 < n_tile; jj += 4) {
                const float * r0 = s_in + (j0 + jj + 0) * S_v;
                const float * r1 = s_in + (j0 + jj + 1) * S_v;
                const float * r2 = s_in + (j0 + jj + 2) * S_v;
                const float * r3 = s_in + (j0 + jj + 3) * S_v;

                __m256 vsk0 = _mm256_setzero_ps(), vsk1 = _mm256_setzero_ps(), vsk2 = _mm256_setzero_ps(), vsk3 = _mm256_setzero_ps();
                __m256 vsq0 = _mm256_setzero_ps(), vsq1 = _mm256_setzero_ps(), vsq2 = _mm256_setzero_ps(), vsq3 = _mm256_setzero_ps();

                for (int64_t i = 0; i < S_v; i += 8) {
                    const __m256 vk = _mm256_loadu_ps(k_d + i);
                    const __m256 vq = _mm256_loadu_ps(q_d + i);
                    const __m256 s0 = _mm256_loadu_ps(r0 + i);
                    const __m256 s1 = _mm256_loadu_ps(r1 + i);
                    const __m256 s2 = _mm256_loadu_ps(r2 + i);
                    const __m256 s3 = _mm256_loadu_ps(r3 + i);
                    vsk0 = _mm256_fmadd_ps(s0, vk, vsk0); vsq0 = _mm256_fmadd_ps(s0, vq, vsq0);
                    vsk1 = _mm256_fmadd_ps(s1, vk, vsk1); vsq1 = _mm256_fmadd_ps(s1, vq, vsq1);
                    vsk2 = _mm256_fmadd_ps(s2, vk, vsk2); vsq2 = _mm256_fmadd_ps(s2, vq, vsq2);
                    vsk3 = _mm256_fmadd_ps(s3, vk, vsk3); vsq3 = _mm256_fmadd_ps(s3, vq, vsq3);
                }

                const __m128 sk_vec = orion_hsum4_256_ps(vsk0, vsk1, vsk2, vsk3);
                const __m128 sq_vec = orion_hsum4_256_ps(vsq0, vsq1, vsq2, vsq3);
                const __m128 vv     = _mm_loadu_ps(v_d + j0 + jj);
                const __m128 dj_vec = _mm_mul_ps(vbeta, orion_fnmadd_ps(vg, sk_vec, vv));
                _mm_store_ps(d_tile + jj, dj_vec);

                const __m128 aq_vec = _mm_mul_ps(
                    vscale,
                    orion_fmadd_ps(dj_vec, vkq_dot, _mm_mul_ps(vg, sq_vec)));
                _mm_storeu_ps(attn_data + j0 + jj, aq_vec);
            }
            for (; jj < n_tile; ++jj) {
                const float * r0 = s_in + (j0 + jj) * S_v;
                __m256 vsk0 = _mm256_setzero_ps(), vsq0 = _mm256_setzero_ps();
                for (int64_t i = 0; i < S_v; i += 8) {
                    const __m256 s0 = _mm256_loadu_ps(r0 + i);
                    vsk0 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(k_d + i), vsk0);
                    vsq0 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(q_d + i), vsq0);
                }
                const float dj = (v_d[j0 + jj] - g_exp * orion_hsum256_ps(vsk0)) * beta_val;
                d_tile[jj] = dj;
                attn_data[j0 + jj] = (g_exp * orion_hsum256_ps(vsq0) + dj * kq_dot) * scale;
            }

            // Pass 2: L1D-hot state update s_out[j] = g_exp * s_in[j] + delta[j] * k_d
            jj = 0;
            for (; jj + 3 < n_tile; jj += 4) {
                const float * r0_in  = s_in  + (j0 + jj + 0) * S_v;
                const float * r1_in  = s_in  + (j0 + jj + 1) * S_v;
                const float * r2_in  = s_in  + (j0 + jj + 2) * S_v;
                const float * r3_in  = s_in  + (j0 + jj + 3) * S_v;
                float *       r0_out = s_out + (j0 + jj + 0) * S_v;
                float *       r1_out = s_out + (j0 + jj + 1) * S_v;
                float *       r2_out = s_out + (j0 + jj + 2) * S_v;
                float *       r3_out = s_out + (j0 + jj + 3) * S_v;

                const __m256 vd0 = _mm256_set1_ps(d_tile[jj + 0]);
                const __m256 vd1 = _mm256_set1_ps(d_tile[jj + 1]);
                const __m256 vd2 = _mm256_set1_ps(d_tile[jj + 2]);
                const __m256 vd3 = _mm256_set1_ps(d_tile[jj + 3]);

                for (int64_t i = 0; i < S_v; i += 8) {
                    const __m256 vk = _mm256_loadu_ps(k_d + i);
                    const __m256 s0 = _mm256_mul_ps(vg256, _mm256_loadu_ps(r0_in + i));
                    const __m256 s1 = _mm256_mul_ps(vg256, _mm256_loadu_ps(r1_in + i));
                    const __m256 s2 = _mm256_mul_ps(vg256, _mm256_loadu_ps(r2_in + i));
                    const __m256 s3 = _mm256_mul_ps(vg256, _mm256_loadu_ps(r3_in + i));
                    _mm256_storeu_ps(r0_out + i, _mm256_fmadd_ps(vd0, vk, s0));
                    _mm256_storeu_ps(r1_out + i, _mm256_fmadd_ps(vd1, vk, s1));
                    _mm256_storeu_ps(r2_out + i, _mm256_fmadd_ps(vd2, vk, s2));
                    _mm256_storeu_ps(r3_out + i, _mm256_fmadd_ps(vd3, vk, s3));
                }
            }
            for (; jj < n_tile; ++jj) {
                const float * r0_in  = s_in  + (j0 + jj) * S_v;
                float *       r0_out = s_out + (j0 + jj) * S_v;
                const __m256 vd0 = _mm256_set1_ps(d_tile[jj]);
                for (int64_t i = 0; i < S_v; i += 8) {
                    const __m256 vk = _mm256_loadu_ps(k_d + i);
                    const __m256 s0 = _mm256_mul_ps(vg256, _mm256_loadu_ps(r0_in + i));
                    _mm256_storeu_ps(r0_out + i, _mm256_fmadd_ps(vd0, vk, s0));
                }
            }
        }
        return;
    }
#elif WUKONG_GDN_ORION_SSE2
    if (S_v % 4 == 0) {
        const __m128 vg      = _mm_set1_ps(g_exp);
        const __m128 vbeta   = _mm_set1_ps(beta_val);
        const __m128 vscale  = _mm_set1_ps(scale);
        const __m128 vkq_dot = _mm_set1_ps(kq_dot);

        const bool stagger = (S_v >= 64) && ((S_v & (S_v - 1)) == 0);
        const int64_t sv_mask = S_v - 1;

        for (int64_t j0 = 0; j0 < S_v; j0 += ORION_L1D_TILE_ROWS) {
            const int64_t n_tile = std::min((int64_t) ORION_L1D_TILE_ROWS, S_v - j0);
            if (j0 + ORION_L1D_TILE_ROWS < S_v) {
                _mm_prefetch((const char *) (s_in + (j0 + ORION_L1D_TILE_ROWS + 0) * S_v), _MM_HINT_T0);
                _mm_prefetch((const char *) (s_in + (j0 + ORION_L1D_TILE_ROWS + 4) * S_v), _MM_HINT_T0);
            }
            alignas(16) float d_tile[ORION_L1D_TILE_ROWS];

            // Pass 1: 4-row unrolled independent accumulators for sk and sq
            int64_t jj = 0;
            for (; jj + 3 < n_tile; jj += 4) {
                const float * r0 = s_in + (j0 + jj + 0) * S_v;
                const float * r1 = s_in + (j0 + jj + 1) * S_v;
                const float * r2 = s_in + (j0 + jj + 2) * S_v;
                const float * r3 = s_in + (j0 + jj + 3) * S_v;

                __m128 sk0 = _mm_setzero_ps(), sk1 = _mm_setzero_ps(), sk2 = _mm_setzero_ps(), sk3 = _mm_setzero_ps();
                __m128 sq0 = _mm_setzero_ps(), sq1 = _mm_setzero_ps(), sq2 = _mm_setzero_ps(), sq3 = _mm_setzero_ps();

                if (stagger) {
                    for (int64_t i = 0; i < S_v; i += 4) {
                        const int64_t i0 = i;
                        const int64_t i1 = (i + 16) & sv_mask;
                        const int64_t i2 = (i + 32) & sv_mask;
                        const int64_t i3 = (i + 48) & sv_mask;
                        const __m128 s0 = _mm_loadu_ps(r0 + i0);
                        const __m128 s1 = _mm_loadu_ps(r1 + i1);
                        const __m128 s2 = _mm_loadu_ps(r2 + i2);
                        const __m128 s3 = _mm_loadu_ps(r3 + i3);
                        sk0 = orion_fmadd_ps(s0, _mm_loadu_ps(k_d + i0), sk0);
                        sq0 = orion_fmadd_ps(s0, _mm_loadu_ps(q_d + i0), sq0);
                        sk1 = orion_fmadd_ps(s1, _mm_loadu_ps(k_d + i1), sk1);
                        sq1 = orion_fmadd_ps(s1, _mm_loadu_ps(q_d + i1), sq1);
                        sk2 = orion_fmadd_ps(s2, _mm_loadu_ps(k_d + i2), sk2);
                        sq2 = orion_fmadd_ps(s2, _mm_loadu_ps(q_d + i2), sq2);
                        sk3 = orion_fmadd_ps(s3, _mm_loadu_ps(k_d + i3), sk3);
                        sq3 = orion_fmadd_ps(s3, _mm_loadu_ps(q_d + i3), sq3);
                    }
                } else {
                    for (int64_t i = 0; i < S_v; i += 4) {
                        const __m128 vk = _mm_loadu_ps(k_d + i);
                        const __m128 vq = _mm_loadu_ps(q_d + i);
                        const __m128 s0 = _mm_loadu_ps(r0 + i);
                        const __m128 s1 = _mm_loadu_ps(r1 + i);
                        const __m128 s2 = _mm_loadu_ps(r2 + i);
                        const __m128 s3 = _mm_loadu_ps(r3 + i);
                        sk0 = orion_fmadd_ps(s0, vk, sk0); sq0 = orion_fmadd_ps(s0, vq, sq0);
                        sk1 = orion_fmadd_ps(s1, vk, sk1); sq1 = orion_fmadd_ps(s1, vq, sq1);
                        sk2 = orion_fmadd_ps(s2, vk, sk2); sq2 = orion_fmadd_ps(s2, vq, sq2);
                        sk3 = orion_fmadd_ps(s3, vk, sk3); sq3 = orion_fmadd_ps(s3, vq, sq3);
                    }
                }

                const __m128 sk_vec = orion_hsum4_ps(sk0, sk1, sk2, sk3);
                const __m128 sq_vec = orion_hsum4_ps(sq0, sq1, sq2, sq3);
                const __m128 vv     = _mm_loadu_ps(v_d + j0 + jj);
                const __m128 dj_vec = _mm_mul_ps(vbeta, orion_fnmadd_ps(vg, sk_vec, vv));
                _mm_store_ps(d_tile + jj, dj_vec);

                const __m128 aq_vec = _mm_mul_ps(
                    vscale,
                    orion_fmadd_ps(dj_vec, vkq_dot, _mm_mul_ps(vg, sq_vec)));
                _mm_storeu_ps(attn_data + j0 + jj, aq_vec);
            }
            for (; jj < n_tile; ++jj) {
                const float * r0 = s_in + (j0 + jj) * S_v;
                __m128 sk0 = _mm_setzero_ps(), sq0 = _mm_setzero_ps();
                for (int64_t i = 0; i < S_v; i += 4) {
                    const __m128 s0 = _mm_loadu_ps(r0 + i);
                    sk0 = orion_fmadd_ps(s0, _mm_loadu_ps(k_d + i), sk0);
                    sq0 = orion_fmadd_ps(s0, _mm_loadu_ps(q_d + i), sq0);
                }
                const float dj = (v_d[j0 + jj] - g_exp * orion_hsum_ps(sk0)) * beta_val;
                d_tile[jj] = dj;
                attn_data[j0 + jj] = (g_exp * orion_hsum_ps(sq0) + dj * kq_dot) * scale;
            }

            // Pass 2: L1D-hot state update s_out[j] = g_exp * s_in[j] + delta[j] * k_d
            jj = 0;
            for (; jj + 3 < n_tile; jj += 4) {
                const float * r0_in  = s_in  + (j0 + jj + 0) * S_v;
                const float * r1_in  = s_in  + (j0 + jj + 1) * S_v;
                const float * r2_in  = s_in  + (j0 + jj + 2) * S_v;
                const float * r3_in  = s_in  + (j0 + jj + 3) * S_v;
                float *       r0_out = s_out + (j0 + jj + 0) * S_v;
                float *       r1_out = s_out + (j0 + jj + 1) * S_v;
                float *       r2_out = s_out + (j0 + jj + 2) * S_v;
                float *       r3_out = s_out + (j0 + jj + 3) * S_v;

                const __m128 vd0 = _mm_set1_ps(d_tile[jj + 0]);
                const __m128 vd1 = _mm_set1_ps(d_tile[jj + 1]);
                const __m128 vd2 = _mm_set1_ps(d_tile[jj + 2]);
                const __m128 vd3 = _mm_set1_ps(d_tile[jj + 3]);

                if (stagger) {
                    for (int64_t i = 0; i < S_v; i += 4) {
                        const int64_t i0 = i;
                        const int64_t i1 = (i + 16) & sv_mask;
                        const int64_t i2 = (i + 32) & sv_mask;
                        const int64_t i3 = (i + 48) & sv_mask;
                        const __m128 s0 = _mm_mul_ps(vg, _mm_loadu_ps(r0_in + i0));
                        const __m128 s1 = _mm_mul_ps(vg, _mm_loadu_ps(r1_in + i1));
                        const __m128 s2 = _mm_mul_ps(vg, _mm_loadu_ps(r2_in + i2));
                        const __m128 s3 = _mm_mul_ps(vg, _mm_loadu_ps(r3_in + i3));
                        _mm_storeu_ps(r0_out + i0, orion_fmadd_ps(vd0, _mm_loadu_ps(k_d + i0), s0));
                        _mm_storeu_ps(r1_out + i1, orion_fmadd_ps(vd1, _mm_loadu_ps(k_d + i1), s1));
                        _mm_storeu_ps(r2_out + i2, orion_fmadd_ps(vd2, _mm_loadu_ps(k_d + i2), s2));
                        _mm_storeu_ps(r3_out + i3, orion_fmadd_ps(vd3, _mm_loadu_ps(k_d + i3), s3));
                    }
                } else {
                    for (int64_t i = 0; i < S_v; i += 4) {
                        const __m128 vk = _mm_loadu_ps(k_d + i);
                        const __m128 s0 = _mm_mul_ps(vg, _mm_loadu_ps(r0_in + i));
                        const __m128 s1 = _mm_mul_ps(vg, _mm_loadu_ps(r1_in + i));
                        const __m128 s2 = _mm_mul_ps(vg, _mm_loadu_ps(r2_in + i));
                        const __m128 s3 = _mm_mul_ps(vg, _mm_loadu_ps(r3_in + i));
                        _mm_storeu_ps(r0_out + i, orion_fmadd_ps(vd0, vk, s0));
                        _mm_storeu_ps(r1_out + i, orion_fmadd_ps(vd1, vk, s1));
                        _mm_storeu_ps(r2_out + i, orion_fmadd_ps(vd2, vk, s2));
                        _mm_storeu_ps(r3_out + i, orion_fmadd_ps(vd3, vk, s3));
                    }
                }
            }
            for (; jj < n_tile; ++jj) {
                const float * r0_in  = s_in  + (j0 + jj) * S_v;
                float *       r0_out = s_out + (j0 + jj) * S_v;
                const __m128 vd0 = _mm_set1_ps(d_tile[jj]);
                for (int64_t i = 0; i < S_v; i += 4) {
                    const __m128 vk = _mm_loadu_ps(k_d + i);
                    const __m128 s0 = _mm_mul_ps(vg, _mm_loadu_ps(r0_in + i));
                    _mm_storeu_ps(r0_out + i, orion_fmadd_ps(vd0, vk, s0));
                }
            }
        }
        return;
    }
#endif

    // Scalar fallback for arbitrary S_v
    for (int64_t j = 0; j < S_v; ++j) {
        const float * r_in  = s_in  + j * S_v;
        float *       r_out = s_out + j * S_v;
        float sk = 0.0f;
        float sq = 0.0f;
        for (int64_t i = 0; i < S_v; ++i) {
            const float s_val = r_in[i] * g_exp;
            r_out[i] = s_val;
            sk += s_val * k_d[i];
            sq += s_val * q_d[i];
        }
        const float dj = (v_d[j] - sk) * beta_val;
        for (int64_t i = 0; i < S_v; ++i) {
            r_out[i] += dj * k_d[i];
        }
        attn_data[j] = (sq + dj * kq_dot) * scale;
    }
}

static void gdn_decode_step_f16_state(
        const float *       q_d,
        const float *       k_d,
        const float *       v_d,
        float               g_exp,
        float               beta_val,
        float               scale,
        const ggml_fp16_t * s_in,
        ggml_fp16_t *       s_out,
        float *             attn_data,
        int64_t             S_v,
        float *             tile_buf) {
    const float kq_dot = orion_dot_f32(k_d, q_d, S_v);

#if WUKONG_GDN_ORION_AVX2
    if (S_v % 8 == 0) {
        const __m256 vg256   = _mm256_set1_ps(g_exp);
        const __m128 vg      = _mm_set1_ps(g_exp);
        const __m128 vbeta   = _mm_set1_ps(beta_val);
        const __m128 vscale  = _mm_set1_ps(scale);
        const __m128 vkq_dot = _mm_set1_ps(kq_dot);

        for (int64_t j0 = 0; j0 < S_v; j0 += ORION_L1D_TILE_ROWS) {
            const int64_t n_tile = std::min((int64_t) ORION_L1D_TILE_ROWS, S_v - j0);
            alignas(32) float d_tile[ORION_L1D_TILE_ROWS];

            // Pass 1: widen 4 rows from FP16 (F16C 8-wide) into L1D tile_buf while computing sk & sq
            int64_t jj = 0;
            for (; jj + 3 < n_tile; jj += 4) {
                const ggml_fp16_t * r0_in = s_in + (j0 + jj + 0) * S_v;
                const ggml_fp16_t * r1_in = s_in + (j0 + jj + 1) * S_v;
                const ggml_fp16_t * r2_in = s_in + (j0 + jj + 2) * S_v;
                const ggml_fp16_t * r3_in = s_in + (j0 + jj + 3) * S_v;
                float * t0 = tile_buf + (jj + 0) * S_v;
                float * t1 = tile_buf + (jj + 1) * S_v;
                float * t2 = tile_buf + (jj + 2) * S_v;
                float * t3 = tile_buf + (jj + 3) * S_v;

                __m256 vsk0 = _mm256_setzero_ps(), vsk1 = _mm256_setzero_ps(), vsk2 = _mm256_setzero_ps(), vsk3 = _mm256_setzero_ps();
                __m256 vsq0 = _mm256_setzero_ps(), vsq1 = _mm256_setzero_ps(), vsq2 = _mm256_setzero_ps(), vsq3 = _mm256_setzero_ps();

                for (int64_t i = 0; i < S_v; i += 8) {
                    const __m256 vk = _mm256_loadu_ps(k_d + i);
                    const __m256 vq = _mm256_loadu_ps(q_d + i);
                    const __m256 s0 = orion_load_f16x8(r0_in + i);
                    const __m256 s1 = orion_load_f16x8(r1_in + i);
                    const __m256 s2 = orion_load_f16x8(r2_in + i);
                    const __m256 s3 = orion_load_f16x8(r3_in + i);
                    _mm256_storeu_ps(t0 + i, s0);
                    _mm256_storeu_ps(t1 + i, s1);
                    _mm256_storeu_ps(t2 + i, s2);
                    _mm256_storeu_ps(t3 + i, s3);
                    vsk0 = _mm256_fmadd_ps(s0, vk, vsk0); vsq0 = _mm256_fmadd_ps(s0, vq, vsq0);
                    vsk1 = _mm256_fmadd_ps(s1, vk, vsk1); vsq1 = _mm256_fmadd_ps(s1, vq, vsq1);
                    vsk2 = _mm256_fmadd_ps(s2, vk, vsk2); vsq2 = _mm256_fmadd_ps(s2, vq, vsq2);
                    vsk3 = _mm256_fmadd_ps(s3, vk, vsk3); vsq3 = _mm256_fmadd_ps(s3, vq, vsq3);
                }

                const __m128 sk_vec = orion_hsum4_256_ps(vsk0, vsk1, vsk2, vsk3);
                const __m128 sq_vec = orion_hsum4_256_ps(vsq0, vsq1, vsq2, vsq3);
                const __m128 vv     = _mm_loadu_ps(v_d + j0 + jj);
                const __m128 dj_vec = _mm_mul_ps(vbeta, orion_fnmadd_ps(vg, sk_vec, vv));
                _mm_store_ps(d_tile + jj, dj_vec);
                const __m128 aq_vec = _mm_mul_ps(
                    vscale,
                    orion_fmadd_ps(dj_vec, vkq_dot, _mm_mul_ps(vg, sq_vec)));
                _mm_storeu_ps(attn_data + j0 + jj, aq_vec);
            }
            for (; jj < n_tile; ++jj) {
                const ggml_fp16_t * r0_in = s_in + (j0 + jj) * S_v;
                float * t0 = tile_buf + jj * S_v;
                __m256 vsk0 = _mm256_setzero_ps(), vsq0 = _mm256_setzero_ps();
                for (int64_t i = 0; i < S_v; i += 8) {
                    const __m256 s0 = orion_load_f16x8(r0_in + i);
                    _mm256_storeu_ps(t0 + i, s0);
                    vsk0 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(k_d + i), vsk0);
                    vsq0 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(q_d + i), vsq0);
                }
                const float dj = (v_d[j0 + jj] - g_exp * orion_hsum256_ps(vsk0)) * beta_val;
                d_tile[jj] = dj;
                attn_data[j0 + jj] = (g_exp * orion_hsum256_ps(vsq0) + dj * kq_dot) * scale;
            }

            // Pass 2: update FP32 L1D tile_buf and narrow back to FP16 via 8-wide F16C
            jj = 0;
            for (; jj + 3 < n_tile; jj += 4) {
                const float * t0 = tile_buf + (jj + 0) * S_v;
                const float * t1 = tile_buf + (jj + 1) * S_v;
                const float * t2 = tile_buf + (jj + 2) * S_v;
                const float * t3 = tile_buf + (jj + 3) * S_v;
                ggml_fp16_t * r0_out = s_out + (j0 + jj + 0) * S_v;
                ggml_fp16_t * r1_out = s_out + (j0 + jj + 1) * S_v;
                ggml_fp16_t * r2_out = s_out + (j0 + jj + 2) * S_v;
                ggml_fp16_t * r3_out = s_out + (j0 + jj + 3) * S_v;

                const __m256 vd0 = _mm256_set1_ps(d_tile[jj + 0]);
                const __m256 vd1 = _mm256_set1_ps(d_tile[jj + 1]);
                const __m256 vd2 = _mm256_set1_ps(d_tile[jj + 2]);
                const __m256 vd3 = _mm256_set1_ps(d_tile[jj + 3]);

                for (int64_t i = 0; i < S_v; i += 8) {
                    const __m256 vk = _mm256_loadu_ps(k_d + i);
                    const __m256 s0 = _mm256_fmadd_ps(vd0, vk, _mm256_mul_ps(vg256, _mm256_loadu_ps(t0 + i)));
                    const __m256 s1 = _mm256_fmadd_ps(vd1, vk, _mm256_mul_ps(vg256, _mm256_loadu_ps(t1 + i)));
                    const __m256 s2 = _mm256_fmadd_ps(vd2, vk, _mm256_mul_ps(vg256, _mm256_loadu_ps(t2 + i)));
                    const __m256 s3 = _mm256_fmadd_ps(vd3, vk, _mm256_mul_ps(vg256, _mm256_loadu_ps(t3 + i)));
                    orion_store_f16x8(r0_out + i, s0);
                    orion_store_f16x8(r1_out + i, s1);
                    orion_store_f16x8(r2_out + i, s2);
                    orion_store_f16x8(r3_out + i, s3);
                }
            }
            for (; jj < n_tile; ++jj) {
                const float * t0 = tile_buf + jj * S_v;
                ggml_fp16_t * r0_out = s_out + (j0 + jj) * S_v;
                const __m256 vd0 = _mm256_set1_ps(d_tile[jj]);
                for (int64_t i = 0; i < S_v; i += 8) {
                    const __m256 vk = _mm256_loadu_ps(k_d + i);
                    const __m256 s0 = _mm256_fmadd_ps(vd0, vk, _mm256_mul_ps(vg256, _mm256_loadu_ps(t0 + i)));
                    orion_store_f16x8(r0_out + i, s0);
                }
            }
        }
        return;
    }
#elif WUKONG_GDN_ORION_SSE2
    if (S_v % 4 == 0) {
        const __m128 vg      = _mm_set1_ps(g_exp);
        const __m128 vbeta   = _mm_set1_ps(beta_val);
        const __m128 vscale  = _mm_set1_ps(scale);
        const __m128 vkq_dot = _mm_set1_ps(kq_dot);

        for (int64_t j0 = 0; j0 < S_v; j0 += ORION_L1D_TILE_ROWS) {
            const int64_t n_tile = std::min((int64_t) ORION_L1D_TILE_ROWS, S_v - j0);
            alignas(16) float d_tile[ORION_L1D_TILE_ROWS];

            // Pass 1: widen 4 rows from FP16 into L1D tile_buf while computing sk & sq
            int64_t jj = 0;
            for (; jj + 3 < n_tile; jj += 4) {
                const ggml_fp16_t * r0_in = s_in + (j0 + jj + 0) * S_v;
                const ggml_fp16_t * r1_in = s_in + (j0 + jj + 1) * S_v;
                const ggml_fp16_t * r2_in = s_in + (j0 + jj + 2) * S_v;
                const ggml_fp16_t * r3_in = s_in + (j0 + jj + 3) * S_v;
                float * t0 = tile_buf + (jj + 0) * S_v;
                float * t1 = tile_buf + (jj + 1) * S_v;
                float * t2 = tile_buf + (jj + 2) * S_v;
                float * t3 = tile_buf + (jj + 3) * S_v;

                __m128 sk0 = _mm_setzero_ps(), sk1 = _mm_setzero_ps(), sk2 = _mm_setzero_ps(), sk3 = _mm_setzero_ps();
                __m128 sq0 = _mm_setzero_ps(), sq1 = _mm_setzero_ps(), sq2 = _mm_setzero_ps(), sq3 = _mm_setzero_ps();

                for (int64_t i = 0; i < S_v; i += 4) {
                    const __m128 vk = _mm_loadu_ps(k_d + i);
                    const __m128 vq = _mm_loadu_ps(q_d + i);
                    const __m128 s0 = orion_load_f16x4(r0_in + i);
                    const __m128 s1 = orion_load_f16x4(r1_in + i);
                    const __m128 s2 = orion_load_f16x4(r2_in + i);
                    const __m128 s3 = orion_load_f16x4(r3_in + i);
                    _mm_storeu_ps(t0 + i, s0);
                    _mm_storeu_ps(t1 + i, s1);
                    _mm_storeu_ps(t2 + i, s2);
                    _mm_storeu_ps(t3 + i, s3);
                    sk0 = orion_fmadd_ps(s0, vk, sk0); sq0 = orion_fmadd_ps(s0, vq, sq0);
                    sk1 = orion_fmadd_ps(s1, vk, sk1); sq1 = orion_fmadd_ps(s1, vq, sq1);
                    sk2 = orion_fmadd_ps(s2, vk, sk2); sq2 = orion_fmadd_ps(s2, vq, sq2);
                    sk3 = orion_fmadd_ps(s3, vk, sk3); sq3 = orion_fmadd_ps(s3, vq, sq3);
                }

                const __m128 sk_vec = orion_hsum4_ps(sk0, sk1, sk2, sk3);
                const __m128 sq_vec = orion_hsum4_ps(sq0, sq1, sq2, sq3);
                const __m128 vv     = _mm_loadu_ps(v_d + j0 + jj);
                const __m128 dj_vec = _mm_mul_ps(vbeta, orion_fnmadd_ps(vg, sk_vec, vv));
                _mm_store_ps(d_tile + jj, dj_vec);
                const __m128 aq_vec = _mm_mul_ps(
                    vscale,
                    orion_fmadd_ps(dj_vec, vkq_dot, _mm_mul_ps(vg, sq_vec)));
                _mm_storeu_ps(attn_data + j0 + jj, aq_vec);
            }
            for (; jj < n_tile; ++jj) {
                const ggml_fp16_t * r0_in = s_in + (j0 + jj) * S_v;
                float * t0 = tile_buf + jj * S_v;
                __m128 sk0 = _mm_setzero_ps(), sq0 = _mm_setzero_ps();
                for (int64_t i = 0; i < S_v; i += 4) {
                    const __m128 s0 = orion_load_f16x4(r0_in + i);
                    _mm_storeu_ps(t0 + i, s0);
                    sk0 = orion_fmadd_ps(s0, _mm_loadu_ps(k_d + i), sk0);
                    sq0 = orion_fmadd_ps(s0, _mm_loadu_ps(q_d + i), sq0);
                }
                const float dj = (v_d[j0 + jj] - g_exp * orion_hsum_ps(sk0)) * beta_val;
                d_tile[jj] = dj;
                attn_data[j0 + jj] = (g_exp * orion_hsum_ps(sq0) + dj * kq_dot) * scale;
            }

            // Pass 2: update FP32 L1D tile_buf and narrow back to FP16 via F16C
            jj = 0;
            for (; jj + 3 < n_tile; jj += 4) {
                const float * t0 = tile_buf + (jj + 0) * S_v;
                const float * t1 = tile_buf + (jj + 1) * S_v;
                const float * t2 = tile_buf + (jj + 2) * S_v;
                const float * t3 = tile_buf + (jj + 3) * S_v;
                ggml_fp16_t * r0_out = s_out + (j0 + jj + 0) * S_v;
                ggml_fp16_t * r1_out = s_out + (j0 + jj + 1) * S_v;
                ggml_fp16_t * r2_out = s_out + (j0 + jj + 2) * S_v;
                ggml_fp16_t * r3_out = s_out + (j0 + jj + 3) * S_v;

                const __m128 vd0 = _mm_set1_ps(d_tile[jj + 0]);
                const __m128 vd1 = _mm_set1_ps(d_tile[jj + 1]);
                const __m128 vd2 = _mm_set1_ps(d_tile[jj + 2]);
                const __m128 vd3 = _mm_set1_ps(d_tile[jj + 3]);

                for (int64_t i = 0; i < S_v; i += 4) {
                    const __m128 vk = _mm_loadu_ps(k_d + i);
                    const __m128 s0 = orion_fmadd_ps(vd0, vk, _mm_mul_ps(vg, _mm_loadu_ps(t0 + i)));
                    const __m128 s1 = orion_fmadd_ps(vd1, vk, _mm_mul_ps(vg, _mm_loadu_ps(t1 + i)));
                    const __m128 s2 = orion_fmadd_ps(vd2, vk, _mm_mul_ps(vg, _mm_loadu_ps(t2 + i)));
                    const __m128 s3 = orion_fmadd_ps(vd3, vk, _mm_mul_ps(vg, _mm_loadu_ps(t3 + i)));
                    orion_store_f16x4(r0_out + i, s0);
                    orion_store_f16x4(r1_out + i, s1);
                    orion_store_f16x4(r2_out + i, s2);
                    orion_store_f16x4(r3_out + i, s3);
                }
            }
            for (; jj < n_tile; ++jj) {
                const float * t0 = tile_buf + jj * S_v;
                ggml_fp16_t * r0_out = s_out + (j0 + jj) * S_v;
                const __m128 vd0 = _mm_set1_ps(d_tile[jj]);
                for (int64_t i = 0; i < S_v; i += 4) {
                    const __m128 vk = _mm_loadu_ps(k_d + i);
                    const __m128 s0 = orion_fmadd_ps(vd0, vk, _mm_mul_ps(vg, _mm_loadu_ps(t0 + i)));
                    orion_store_f16x4(r0_out + i, s0);
                }
            }
        }
        return;
    }
#endif

    for (int64_t j = 0; j < S_v; ++j) {
        const ggml_fp16_t * r_in  = s_in  + j * S_v;
        ggml_fp16_t *       r_out = s_out + j * S_v;
        float sk = 0.0f;
        float sq = 0.0f;
        for (int64_t i = 0; i < S_v; ++i) {
            const float s_val = GGML_FP16_TO_FP32(r_in[i]) * g_exp;
            tile_buf[i] = s_val;
            sk += s_val * k_d[i];
            sq += s_val * q_d[i];
        }
        const float dj = (v_d[j] - sk) * beta_val;
        for (int64_t i = 0; i < S_v; ++i) {
            r_out[i] = GGML_FP32_TO_FP16(tile_buf[i] + dj * k_d[i]);
        }
        attn_data[j] = (sq + dj * kq_dot) * scale;
    }
}

// ----------------------------------------------------------------------------
// Chunkwise WY Prefill Core (templated on StateIsF16 so FP32 and FP16 share
// exact WY algebra, L1D 16-row tiling, and FMA3/FMA4 accumulator scheduling)
// ----------------------------------------------------------------------------

template <bool StateIsF16>
static void gdn_chunkwise_wy_head(
        int64_t       S_v,
        int64_t       H_v,
        int64_t       n_tokens,
        int           chunk_size,
        bool          use_raw_gates,
        float         dt_b,
        float         a_v,
        float         scale,
        const float * q_base,  size_t nbq2_f,
        const float * k_base,  size_t nbk2_f,
        const float * v_base,  size_t nbv2_f,
        const float * g_base,  size_t nbg2_f,
        const float * b_base,  size_t nbb2_f,
        const void *  s_in_v,
        void *        s_out_v,
        float *       attn_out_head, // stride between tokens is S_v * H_v
        float *       scratch_raw) {
    using StateT = typename std::conditional<StateIsF16, ggml_fp16_t, float>::type;
    const StateT * s_in_init = (const StateT *) s_in_v;
    StateT *       s_out_ptr = (StateT *) s_out_v;

    const int C = chunk_size;
    float * ws = align64_ptr(scratch_raw);

#if WUKONG_GDN_ORION_AVX2
    const int64_t S_pad = ((S_v + 7) / 8) * 8;
#else
    const int64_t S_pad = ((S_v + 3) / 4) * 4;
#endif
    float * K_blk      = ws;                             ws += (size_t) C * S_v;
    float * Q_blk      = ws;                             ws += (size_t) C * S_v;
    float * K_tile     = ws;                             ws += (size_t) S_pad * C;
    float * A_mat      = ws;                             ws += (size_t) C * C;
    float * G_qk       = ws;                             ws += (size_t) C * C;
    float * M_tile     = StateIsF16 ? ws : nullptr;      if (StateIsF16) ws += (size_t) ORION_L1D_TILE_ROWS * S_v;
    float * Pk_tile    = ws;                             ws += (size_t) C * ORION_L1D_TILE_ROWS;
    float * Pq_tile    = ws;                             ws += (size_t) C * ORION_L1D_TILE_ROWS;
    float * Delta_tile = ws;                             // C * ORION_L1D_TILE_ROWS

    const int64_t attn_tok_stride = S_v * H_v;

    for (int64_t t0 = 0; t0 < n_tokens; t0 += C) {
        const int L = (int) std::min((int64_t) C, n_tokens - t0);
        const StateT * chunk_s_in  = (t0 == 0) ? s_in_init : s_out_ptr;
        StateT *       chunk_s_out = s_out_ptr;

        // 1. Gates and cumulative log-decay for the chunk [0 .. L-1]
        float  beta_c[ORION_MAX_CHUNK];
        double G_log[ORION_MAX_CHUNK];
        float  gamma_start[ORION_MAX_CHUNK];
        float  gamma_to_end[ORION_MAX_CHUNK];

        double g_acc = 0.0;
        for (int t = 0; t < L; ++t) {
            const float rb = b_base[(t0 + t) * nbb2_f];
            const float rg = g_base[(t0 + t) * nbg2_f];
            beta_c[t] = use_raw_gates ? orion_sigmoid_f32(rb) : rb;
            const float g_t = use_raw_gates ? (orion_softplus_f32(rg + dt_b) * a_v) : rg;
            g_acc += (double) g_t;
            G_log[t] = g_acc;
            gamma_start[t] = (float) exp(g_acc);
        }
        const double G_last = G_log[L - 1];
        const float gamma_last = (float) exp(G_last);
        for (int t = 0; t < L; ++t) {
            gamma_to_end[t] = (float) exp(G_last - G_log[t]);
        }

        // 2. Pack Q_blk[L][S_v], K_blk[L][S_v], and K_tile ([S_v/8][L][8] on AVX2, [S_v/4][L][4] on SSE2)
        for (int t = 0; t < L; ++t) {
            const float * kt = k_base + (t0 + t) * nbk2_f;
            const float * qt = q_base + (t0 + t) * nbq2_f;
            std::memcpy(K_blk + (size_t) t * S_v, kt, (size_t) S_v * sizeof(float));
            std::memcpy(Q_blk + (size_t) t * S_v, qt, (size_t) S_v * sizeof(float));
        }
#if WUKONG_GDN_ORION_AVX2
        for (int64_t i = 0; i + 7 < S_v; i += 8) {
            float * kt_dst = K_tile + (size_t) (i / 8) * (size_t) L * 8;
            for (int t = 0; t < L; ++t) {
                _mm256_storeu_ps(kt_dst + t * 8, _mm256_loadu_ps(K_blk + (size_t) t * S_v + i));
            }
        }
#else
        for (int64_t i = 0; i + 3 < S_v; i += 4) {
            float * kt_dst = K_tile + (size_t) (i / 4) * (size_t) L * 4;
            for (int t = 0; t < L; ++t) {
                const float * src = K_blk + (size_t) t * S_v + i;
                kt_dst[t * 4 + 0] = src[0];
                kt_dst[t * 4 + 1] = src[1];
                kt_dst[t * 4 + 2] = src[2];
                kt_dst[t * 4 + 3] = src[3];
            }
        }
#endif

        // 3. Intra-chunk Gram matrices:
        //    A_mat[t][r] = beta_c[t] * exp(G[t] - G[r]) * dot(k_t, k_r)  (r < t)
        //    G_qk[t][r]  =             exp(G[t] - G[r]) * dot(q_t, k_r)  (r <= t)
        for (int t = 0; t < L; ++t) {
            const float * kt = K_blk + (size_t) t * S_v;
            const float * qt = Q_blk + (size_t) t * S_v;
            const float   bt = beta_c[t];
            const double  Gt = G_log[t];

            int r = 0;
#if WUKONG_GDN_ORION_AVX2
            for (; r + 7 < t; r += 8) {
                float kk8[8], qk8[8];
                orion_dot_1x4_f32(
                    kt,
                    K_blk + (size_t) (r + 0) * S_v,
                    K_blk + (size_t) (r + 1) * S_v,
                    K_blk + (size_t) (r + 2) * S_v,
                    K_blk + (size_t) (r + 3) * S_v,
                    S_v, kk8 + 0);
                orion_dot_1x4_f32(
                    kt,
                    K_blk + (size_t) (r + 4) * S_v,
                    K_blk + (size_t) (r + 5) * S_v,
                    K_blk + (size_t) (r + 6) * S_v,
                    K_blk + (size_t) (r + 7) * S_v,
                    S_v, kk8 + 4);
                orion_dot_1x4_f32(
                    qt,
                    K_blk + (size_t) (r + 0) * S_v,
                    K_blk + (size_t) (r + 1) * S_v,
                    K_blk + (size_t) (r + 2) * S_v,
                    K_blk + (size_t) (r + 3) * S_v,
                    S_v, qk8 + 0);
                orion_dot_1x4_f32(
                    qt,
                    K_blk + (size_t) (r + 4) * S_v,
                    K_blk + (size_t) (r + 5) * S_v,
                    K_blk + (size_t) (r + 6) * S_v,
                    K_blk + (size_t) (r + 7) * S_v,
                    S_v, qk8 + 4);

                const __m256 dg = _mm256_set_ps(
                    (float) (Gt - G_log[r + 7]),
                    (float) (Gt - G_log[r + 6]),
                    (float) (Gt - G_log[r + 5]),
                    (float) (Gt - G_log[r + 4]),
                    (float) (Gt - G_log[r + 3]),
                    (float) (Gt - G_log[r + 2]),
                    (float) (Gt - G_log[r + 1]),
                    (float) (Gt - G_log[r + 0]));
                const __m256 dec = orion_expf256_ps(dg);
                const __m256 vkk = _mm256_loadu_ps(kk8);
                const __m256 vqk = _mm256_loadu_ps(qk8);
                const __m256 va  = _mm256_mul_ps(_mm256_set1_ps(bt), _mm256_mul_ps(dec, vkk));
                const __m256 vg  = _mm256_mul_ps(dec, vqk);
                _mm256_storeu_ps(A_mat + (size_t) t * C + r, va);
                _mm256_storeu_ps(G_qk  + (size_t) t * C + r, vg);
            }
#endif
            for (; r + 3 < t; r += 4) {
                const float * kr0 = K_blk + (size_t) (r + 0) * S_v;
                const float * kr1 = K_blk + (size_t) (r + 1) * S_v;
                const float * kr2 = K_blk + (size_t) (r + 2) * S_v;
                const float * kr3 = K_blk + (size_t) (r + 3) * S_v;

                float kk4[4], qk4[4];
                orion_dot_1x4_f32(kt, kr0, kr1, kr2, kr3, S_v, kk4);
                orion_dot_1x4_f32(qt, kr0, kr1, kr2, kr3, S_v, qk4);

#if WUKONG_GDN_ORION_SSE2
                const __m128 dg = _mm_set_ps(
                    (float) (Gt - G_log[r + 3]),
                    (float) (Gt - G_log[r + 2]),
                    (float) (Gt - G_log[r + 1]),
                    (float) (Gt - G_log[r + 0]));
                const __m128 dec = orion_expf_ps(dg);
                const __m128 vkk = _mm_loadu_ps(kk4);
                const __m128 vqk = _mm_loadu_ps(qk4);
                const __m128 va  = _mm_mul_ps(_mm_set1_ps(bt), _mm_mul_ps(dec, vkk));
                const __m128 vg  = _mm_mul_ps(dec, vqk);
                _mm_storeu_ps(A_mat + (size_t) t * C + r, va);
                _mm_storeu_ps(G_qk  + (size_t) t * C + r, vg);
#else
                for (int u = 0; u < 4; ++u) {
                    const float dec = (float) exp(Gt - G_log[r + u]);
                    A_mat[(size_t) t * C + r + u] = bt * dec * kk4[u];
                    G_qk [(size_t) t * C + r + u] = dec * qk4[u];
                }
#endif
            }
            for (; r < t; ++r) {
                const float * kr  = K_blk + (size_t) r * S_v;
                const float   dec = (float) exp(Gt - G_log[r]);
                A_mat[(size_t) t * C + r] = bt * dec * orion_dot_f32(kt, kr, S_v);
                G_qk [(size_t) t * C + r] = dec * orion_dot_f32(qt, kr, S_v);
            }
            // Diagonal r == t: exp(0) = 1.0
            G_qk[(size_t) t * C + t] = orion_dot_f32(qt, kt, S_v);
        }

        // 4. L1D-aware 16-row state tiling (16 * 128 floats = 8 KiB < 16 KiB Piledriver L1D)
        for (int64_t j0 = 0; j0 < S_v; j0 += ORION_L1D_TILE_ROWS) {
            const int64_t nt = std::min((int64_t) ORION_L1D_TILE_ROWS, S_v - j0);

            // 4a. Prefetch next tile (or widen FP16 state into L1D M_tile)
            if constexpr (StateIsF16) {
                for (int64_t jj = 0; jj < nt; ++jj) {
                    const ggml_fp16_t * src_row = chunk_s_in + (j0 + jj) * S_v;
                    float *             dst_row = M_tile + jj * S_v;
                    int64_t i = 0;
#if WUKONG_GDN_ORION_AVX2
                    for (; i + 7 < S_v; i += 8) {
                        _mm256_storeu_ps(dst_row + i, orion_load_f16x8(src_row + i));
                    }
#endif
#if WUKONG_GDN_ORION_SSE2
                    for (; i + 3 < S_v; i += 4) {
                        _mm_storeu_ps(dst_row + i, orion_load_f16x4(src_row + i));
                    }
#endif
                    for (; i < S_v; ++i) {
                        dst_row[i] = GGML_FP16_TO_FP32(src_row[i]);
                    }
                }
            } else {
                if (j0 + ORION_L1D_TILE_ROWS < S_v) {
                    _mm_prefetch((const char *) (chunk_s_in + (j0 + ORION_L1D_TILE_ROWS + 0) * S_v), _MM_HINT_T0);
                    _mm_prefetch((const char *) (chunk_s_in + (j0 + ORION_L1D_TILE_ROWS + 4) * S_v), _MM_HINT_T0);
#if WUKONG_GDN_ORION_AVX2
                    _mm_prefetch((const char *) (chunk_s_in + (j0 + ORION_L1D_TILE_ROWS +  8) * S_v), _MM_HINT_T0);
                    _mm_prefetch((const char *) (chunk_s_in + (j0 + ORION_L1D_TILE_ROWS + 16) * S_v), _MM_HINT_T0);
                    _mm_prefetch((const char *) (chunk_s_in + (j0 + ORION_L1D_TILE_ROWS + 24) * S_v), _MM_HINT_T0);
#endif
                }
            }

            // Pointer helper to the FP32 state row for this tile
            auto tile_row_in = [&](int64_t jj) -> const float * {
                if constexpr (StateIsF16) {
                    return M_tile + jj * S_v;
                } else {
                    return chunk_s_in + (j0 + jj) * S_v;
                }
            };

            // 4b. Compute Pk_tile[t][jj] = dot(M[j0+jj], k_t) and Pq_tile[t][jj] = dot(M[j0+jj], q_t)
#if WUKONG_GDN_ORION_AVX2
            if (S_v % 8 == 0) {
                int64_t jj = 0;
                for (; jj + 3 < nt; jj += 4) {
                    const float * r0 = tile_row_in(jj + 0);
                    const float * r1 = tile_row_in(jj + 1);
                    const float * r2 = tile_row_in(jj + 2);
                    const float * r3 = tile_row_in(jj + 3);

                    for (int t = 0; t < L; ++t) {
                        const float * kt = K_blk + (size_t) t * S_v;
                        const float * qt = Q_blk + (size_t) t * S_v;

                        __m256 sk0 = _mm256_setzero_ps(), sk1 = _mm256_setzero_ps(), sk2 = _mm256_setzero_ps(), sk3 = _mm256_setzero_ps();
                        __m256 sq0 = _mm256_setzero_ps(), sq1 = _mm256_setzero_ps(), sq2 = _mm256_setzero_ps(), sq3 = _mm256_setzero_ps();

                        for (int64_t i = 0; i < S_v; i += 8) {
                            const __m256 vk = _mm256_loadu_ps(kt + i);
                            const __m256 vq = _mm256_loadu_ps(qt + i);
                            const __m256 s0 = _mm256_loadu_ps(r0 + i);
                            const __m256 s1 = _mm256_loadu_ps(r1 + i);
                            const __m256 s2 = _mm256_loadu_ps(r2 + i);
                            const __m256 s3 = _mm256_loadu_ps(r3 + i);
                            sk0 = _mm256_fmadd_ps(s0, vk, sk0); sq0 = _mm256_fmadd_ps(s0, vq, sq0);
                            sk1 = _mm256_fmadd_ps(s1, vk, sk1); sq1 = _mm256_fmadd_ps(s1, vq, sq1);
                            sk2 = _mm256_fmadd_ps(s2, vk, sk2); sq2 = _mm256_fmadd_ps(s2, vq, sq2);
                            sk3 = _mm256_fmadd_ps(s3, vk, sk3); sq3 = _mm256_fmadd_ps(s3, vq, sq3);
                        }
                        _mm_storeu_ps(Pk_tile + (size_t) t * ORION_L1D_TILE_ROWS + jj, orion_hsum4_256_ps(sk0, sk1, sk2, sk3));
                        _mm_storeu_ps(Pq_tile + (size_t) t * ORION_L1D_TILE_ROWS + jj, orion_hsum4_256_ps(sq0, sq1, sq2, sq3));
                    }
                }
                for (; jj < nt; ++jj) {
                    const float * r0 = tile_row_in(jj);
                    for (int t = 0; t < L; ++t) {
                        Pk_tile[(size_t) t * ORION_L1D_TILE_ROWS + jj] = orion_dot_f32(r0, K_blk + (size_t) t * S_v, S_v);
                        Pq_tile[(size_t) t * ORION_L1D_TILE_ROWS + jj] = orion_dot_f32(r0, Q_blk + (size_t) t * S_v, S_v);
                    }
                }
            } else
#elif WUKONG_GDN_ORION_SSE2
            if (S_v % 4 == 0) {
                const bool stagger = (S_v >= 64) && ((S_v & (S_v - 1)) == 0);
                const int64_t sv_mask = S_v - 1;

                int64_t jj = 0;
                for (; jj + 3 < nt; jj += 4) {
                    const float * r0 = tile_row_in(jj + 0);
                    const float * r1 = tile_row_in(jj + 1);
                    const float * r2 = tile_row_in(jj + 2);
                    const float * r3 = tile_row_in(jj + 3);

                    for (int t = 0; t < L; ++t) {
                        const float * kt = K_blk + (size_t) t * S_v;
                        const float * qt = Q_blk + (size_t) t * S_v;

                        __m128 sk0 = _mm_setzero_ps(), sk1 = _mm_setzero_ps(), sk2 = _mm_setzero_ps(), sk3 = _mm_setzero_ps();
                        __m128 sq0 = _mm_setzero_ps(), sq1 = _mm_setzero_ps(), sq2 = _mm_setzero_ps(), sq3 = _mm_setzero_ps();

                        if (stagger) {
                            for (int64_t i = 0; i < S_v; i += 4) {
                                const int64_t i0 = i;
                                const int64_t i1 = (i + 16) & sv_mask;
                                const int64_t i2 = (i + 32) & sv_mask;
                                const int64_t i3 = (i + 48) & sv_mask;
                                const __m128 s0 = _mm_loadu_ps(r0 + i0);
                                const __m128 s1 = _mm_loadu_ps(r1 + i1);
                                const __m128 s2 = _mm_loadu_ps(r2 + i2);
                                const __m128 s3 = _mm_loadu_ps(r3 + i3);
                                sk0 = orion_fmadd_ps(s0, _mm_loadu_ps(kt + i0), sk0);
                                sq0 = orion_fmadd_ps(s0, _mm_loadu_ps(qt + i0), sq0);
                                sk1 = orion_fmadd_ps(s1, _mm_loadu_ps(kt + i1), sk1);
                                sq1 = orion_fmadd_ps(s1, _mm_loadu_ps(qt + i1), sq1);
                                sk2 = orion_fmadd_ps(s2, _mm_loadu_ps(kt + i2), sk2);
                                sq2 = orion_fmadd_ps(s2, _mm_loadu_ps(qt + i2), sq2);
                                sk3 = orion_fmadd_ps(s3, _mm_loadu_ps(kt + i3), sk3);
                                sq3 = orion_fmadd_ps(s3, _mm_loadu_ps(qt + i3), sq3);
                            }
                        } else {
                            for (int64_t i = 0; i < S_v; i += 4) {
                                const __m128 vk = _mm_loadu_ps(kt + i);
                                const __m128 vq = _mm_loadu_ps(qt + i);
                                const __m128 s0 = _mm_loadu_ps(r0 + i);
                                const __m128 s1 = _mm_loadu_ps(r1 + i);
                                const __m128 s2 = _mm_loadu_ps(r2 + i);
                                const __m128 s3 = _mm_loadu_ps(r3 + i);
                                sk0 = orion_fmadd_ps(s0, vk, sk0); sq0 = orion_fmadd_ps(s0, vq, sq0);
                                sk1 = orion_fmadd_ps(s1, vk, sk1); sq1 = orion_fmadd_ps(s1, vq, sq1);
                                sk2 = orion_fmadd_ps(s2, vk, sk2); sq2 = orion_fmadd_ps(s2, vq, sq2);
                                sk3 = orion_fmadd_ps(s3, vk, sk3); sq3 = orion_fmadd_ps(s3, vq, sq3);
                            }
                        }
                        _mm_storeu_ps(Pk_tile + (size_t) t * ORION_L1D_TILE_ROWS + jj, orion_hsum4_ps(sk0, sk1, sk2, sk3));
                        _mm_storeu_ps(Pq_tile + (size_t) t * ORION_L1D_TILE_ROWS + jj, orion_hsum4_ps(sq0, sq1, sq2, sq3));
                    }
                }
                for (; jj < nt; ++jj) {
                    const float * r0 = tile_row_in(jj);
                    for (int t = 0; t < L; ++t) {
                        Pk_tile[(size_t) t * ORION_L1D_TILE_ROWS + jj] = orion_dot_f32(r0, K_blk + (size_t) t * S_v, S_v);
                        Pq_tile[(size_t) t * ORION_L1D_TILE_ROWS + jj] = orion_dot_f32(r0, Q_blk + (size_t) t * S_v, S_v);
                    }
                }
            } else
#endif
            {
                for (int64_t jj = 0; jj < nt; ++jj) {
                    const float * r0 = tile_row_in(jj);
                    for (int t = 0; t < L; ++t) {
                        Pk_tile[(size_t) t * ORION_L1D_TILE_ROWS + jj] = orion_dot_f32(r0, K_blk + (size_t) t * S_v, S_v);
                        Pq_tile[(size_t) t * ORION_L1D_TILE_ROWS + jj] = orion_dot_f32(r0, Q_blk + (size_t) t * S_v, S_v);
                    }
                }
            }

            // 4c. In-L1D WY triangular solve: (I + A) * Delta_tile = beta * (V - gamma_start * Pk_tile)
            //     32 channels = 4 __m256 vectors on AVX2 (16 channels = 4 __m128 vectors on SSE2)
#if WUKONG_GDN_ORION_AVX2
            if (nt == ORION_L1D_TILE_ROWS) {
                for (int t = 0; t < L; ++t) {
                    const float * vt   = v_base + (t0 + t) * nbv2_f + j0;
                    const float * pkt  = Pk_tile + (size_t) t * ORION_L1D_TILE_ROWS;
                    const __m256 vbt   = _mm256_set1_ps(beta_c[t]);
                    const __m256 vgs   = _mm256_set1_ps(gamma_start[t]);

                    __m256 d0 = _mm256_mul_ps(vbt, _mm256_fnmadd_ps(vgs, _mm256_loadu_ps(pkt +  0), _mm256_loadu_ps(vt +  0)));
                    __m256 d1 = _mm256_mul_ps(vbt, _mm256_fnmadd_ps(vgs, _mm256_loadu_ps(pkt +  8), _mm256_loadu_ps(vt +  8)));
                    __m256 d2 = _mm256_mul_ps(vbt, _mm256_fnmadd_ps(vgs, _mm256_loadu_ps(pkt + 16), _mm256_loadu_ps(vt + 16)));
                    __m256 d3 = _mm256_mul_ps(vbt, _mm256_fnmadd_ps(vgs, _mm256_loadu_ps(pkt + 24), _mm256_loadu_ps(vt + 24)));

                    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
                    const float * a_row = A_mat + (size_t) t * C;
                    int r = 0;
                    for (; r + 1 < t; r += 2) {
                        const __m256 a0 = _mm256_set1_ps(a_row[r + 0]);
                        const __m256 a1 = _mm256_set1_ps(a_row[r + 1]);
                        const float * dr0 = Delta_tile + (size_t) (r + 0) * ORION_L1D_TILE_ROWS;
                        const float * dr1 = Delta_tile + (size_t) (r + 1) * ORION_L1D_TILE_ROWS;
                        s0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(dr0 +  0), s0);
                        s1 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(dr0 +  8), s1);
                        s2 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(dr0 + 16), s2);
                        s3 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(dr0 + 24), s3);
                        s0 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(dr1 +  0), s0);
                        s1 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(dr1 +  8), s1);
                        s2 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(dr1 + 16), s2);
                        s3 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(dr1 + 24), s3);
                    }
                    for (; r < t; ++r) {
                        const __m256 a0 = _mm256_set1_ps(a_row[r]);
                        const float * dr0 = Delta_tile + (size_t) r * ORION_L1D_TILE_ROWS;
                        s0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(dr0 +  0), s0);
                        s1 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(dr0 +  8), s1);
                        s2 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(dr0 + 16), s2);
                        s3 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(dr0 + 24), s3);
                    }
                    float * dt_dst = Delta_tile + (size_t) t * ORION_L1D_TILE_ROWS;
                    _mm256_storeu_ps(dt_dst +  0, _mm256_sub_ps(d0, s0));
                    _mm256_storeu_ps(dt_dst +  8, _mm256_sub_ps(d1, s1));
                    _mm256_storeu_ps(dt_dst + 16, _mm256_sub_ps(d2, s2));
                    _mm256_storeu_ps(dt_dst + 24, _mm256_sub_ps(d3, s3));
                }

                // 4d. Output O[t, j0..j0+31] = scale * (gamma_start[t]*Pq[t] + sum_{r<=t} G_qk[t,r]*Delta[r])
                const __m256 vscale = _mm256_set1_ps(scale);
                for (int t = 0; t < L; ++t) {
                    const float * pqt = Pq_tile + (size_t) t * ORION_L1D_TILE_ROWS;
                    const __m256  vgs = _mm256_set1_ps(gamma_start[t]);
                    __m256 o0 = _mm256_mul_ps(vgs, _mm256_loadu_ps(pqt +  0));
                    __m256 o1 = _mm256_mul_ps(vgs, _mm256_loadu_ps(pqt +  8));
                    __m256 o2 = _mm256_mul_ps(vgs, _mm256_loadu_ps(pqt + 16));
                    __m256 o3 = _mm256_mul_ps(vgs, _mm256_loadu_ps(pqt + 24));

                    const float * g_row = G_qk + (size_t) t * C;
                    int r = 0;
                    for (; r + 1 <= t; r += 2) {
                        const __m256 g0 = _mm256_set1_ps(g_row[r + 0]);
                        const __m256 g1 = _mm256_set1_ps(g_row[r + 1]);
                        const float * dr0 = Delta_tile + (size_t) (r + 0) * ORION_L1D_TILE_ROWS;
                        const float * dr1 = Delta_tile + (size_t) (r + 1) * ORION_L1D_TILE_ROWS;
                        o0 = _mm256_fmadd_ps(g0, _mm256_loadu_ps(dr0 +  0), o0);
                        o1 = _mm256_fmadd_ps(g0, _mm256_loadu_ps(dr0 +  8), o1);
                        o2 = _mm256_fmadd_ps(g0, _mm256_loadu_ps(dr0 + 16), o2);
                        o3 = _mm256_fmadd_ps(g0, _mm256_loadu_ps(dr0 + 24), o3);
                        o0 = _mm256_fmadd_ps(g1, _mm256_loadu_ps(dr1 +  0), o0);
                        o1 = _mm256_fmadd_ps(g1, _mm256_loadu_ps(dr1 +  8), o1);
                        o2 = _mm256_fmadd_ps(g1, _mm256_loadu_ps(dr1 + 16), o2);
                        o3 = _mm256_fmadd_ps(g1, _mm256_loadu_ps(dr1 + 24), o3);
                    }
                    for (; r <= t; ++r) {
                        const __m256 g0 = _mm256_set1_ps(g_row[r]);
                        const float * dr0 = Delta_tile + (size_t) r * ORION_L1D_TILE_ROWS;
                        o0 = _mm256_fmadd_ps(g0, _mm256_loadu_ps(dr0 +  0), o0);
                        o1 = _mm256_fmadd_ps(g0, _mm256_loadu_ps(dr0 +  8), o1);
                        o2 = _mm256_fmadd_ps(g0, _mm256_loadu_ps(dr0 + 16), o2);
                        o3 = _mm256_fmadd_ps(g0, _mm256_loadu_ps(dr0 + 24), o3);
                    }

                    float * dst_o = attn_out_head + (t0 + t) * attn_tok_stride + j0;
                    _mm256_storeu_ps(dst_o +  0, _mm256_mul_ps(vscale, o0));
                    _mm256_storeu_ps(dst_o +  8, _mm256_mul_ps(vscale, o1));
                    _mm256_storeu_ps(dst_o + 16, _mm256_mul_ps(vscale, o2));
                    _mm256_storeu_ps(dst_o + 24, _mm256_mul_ps(vscale, o3));
                }

                // Scale Delta_tile in-place by gamma_to_end[t] for state update
                for (int t = 0; t < L; ++t) {
                    const __m256 vg_end = _mm256_set1_ps(gamma_to_end[t]);
                    float * dt_p = Delta_tile + (size_t) t * ORION_L1D_TILE_ROWS;
                    _mm256_storeu_ps(dt_p +  0, _mm256_mul_ps(vg_end, _mm256_loadu_ps(dt_p +  0)));
                    _mm256_storeu_ps(dt_p +  8, _mm256_mul_ps(vg_end, _mm256_loadu_ps(dt_p +  8)));
                    _mm256_storeu_ps(dt_p + 16, _mm256_mul_ps(vg_end, _mm256_loadu_ps(dt_p + 16)));
                    _mm256_storeu_ps(dt_p + 24, _mm256_mul_ps(vg_end, _mm256_loadu_ps(dt_p + 24)));
                }
            } else
#elif WUKONG_GDN_ORION_SSE2
            if (nt == ORION_L1D_TILE_ROWS) {
                for (int t = 0; t < L; ++t) {
                    const float * vt   = v_base + (t0 + t) * nbv2_f + j0;
                    const float * pkt  = Pk_tile + (size_t) t * ORION_L1D_TILE_ROWS;
                    const __m128 vbt   = _mm_set1_ps(beta_c[t]);
                    const __m128 vgs   = _mm_set1_ps(gamma_start[t]);

                    __m128 d0 = _mm_mul_ps(vbt, orion_fnmadd_ps(vgs, _mm_loadu_ps(pkt +  0), _mm_loadu_ps(vt +  0)));
                    __m128 d1 = _mm_mul_ps(vbt, orion_fnmadd_ps(vgs, _mm_loadu_ps(pkt +  4), _mm_loadu_ps(vt +  4)));
                    __m128 d2 = _mm_mul_ps(vbt, orion_fnmadd_ps(vgs, _mm_loadu_ps(pkt +  8), _mm_loadu_ps(vt +  8)));
                    __m128 d3 = _mm_mul_ps(vbt, orion_fnmadd_ps(vgs, _mm_loadu_ps(pkt + 12), _mm_loadu_ps(vt + 12)));

                    __m128 s0 = _mm_setzero_ps(), s1 = _mm_setzero_ps(), s2 = _mm_setzero_ps(), s3 = _mm_setzero_ps();
                    const float * a_row = A_mat + (size_t) t * C;
                    int r = 0;
                    for (; r + 1 < t; r += 2) {
                        const __m128 a0 = _mm_set1_ps(a_row[r + 0]);
                        const __m128 a1 = _mm_set1_ps(a_row[r + 1]);
                        const float * dr0 = Delta_tile + (size_t) (r + 0) * ORION_L1D_TILE_ROWS;
                        const float * dr1 = Delta_tile + (size_t) (r + 1) * ORION_L1D_TILE_ROWS;
                        s0 = orion_fmadd_ps(a0, _mm_loadu_ps(dr0 +  0), s0);
                        s1 = orion_fmadd_ps(a0, _mm_loadu_ps(dr0 +  4), s1);
                        s2 = orion_fmadd_ps(a0, _mm_loadu_ps(dr0 +  8), s2);
                        s3 = orion_fmadd_ps(a0, _mm_loadu_ps(dr0 + 12), s3);
                        s0 = orion_fmadd_ps(a1, _mm_loadu_ps(dr1 +  0), s0);
                        s1 = orion_fmadd_ps(a1, _mm_loadu_ps(dr1 +  4), s1);
                        s2 = orion_fmadd_ps(a1, _mm_loadu_ps(dr1 +  8), s2);
                        s3 = orion_fmadd_ps(a1, _mm_loadu_ps(dr1 + 12), s3);
                    }
                    for (; r < t; ++r) {
                        const __m128 a0 = _mm_set1_ps(a_row[r]);
                        const float * dr0 = Delta_tile + (size_t) r * ORION_L1D_TILE_ROWS;
                        s0 = orion_fmadd_ps(a0, _mm_loadu_ps(dr0 +  0), s0);
                        s1 = orion_fmadd_ps(a0, _mm_loadu_ps(dr0 +  4), s1);
                        s2 = orion_fmadd_ps(a0, _mm_loadu_ps(dr0 +  8), s2);
                        s3 = orion_fmadd_ps(a0, _mm_loadu_ps(dr0 + 12), s3);
                    }
                    float * dt_dst = Delta_tile + (size_t) t * ORION_L1D_TILE_ROWS;
                    _mm_storeu_ps(dt_dst +  0, _mm_sub_ps(d0, s0));
                    _mm_storeu_ps(dt_dst +  4, _mm_sub_ps(d1, s1));
                    _mm_storeu_ps(dt_dst +  8, _mm_sub_ps(d2, s2));
                    _mm_storeu_ps(dt_dst + 12, _mm_sub_ps(d3, s3));
                }

                // 4d. Output O[t, j0..j0+15] = scale * (gamma_start[t]*Pq[t] + sum_{r<=t} G_qk[t,r]*Delta[r])
                const __m128 vscale = _mm_set1_ps(scale);
                for (int t = 0; t < L; ++t) {
                    const float * pqt = Pq_tile + (size_t) t * ORION_L1D_TILE_ROWS;
                    const __m128  vgs = _mm_set1_ps(gamma_start[t]);
                    __m128 o0 = _mm_mul_ps(vgs, _mm_loadu_ps(pqt +  0));
                    __m128 o1 = _mm_mul_ps(vgs, _mm_loadu_ps(pqt +  4));
                    __m128 o2 = _mm_mul_ps(vgs, _mm_loadu_ps(pqt +  8));
                    __m128 o3 = _mm_mul_ps(vgs, _mm_loadu_ps(pqt + 12));

                    const float * g_row = G_qk + (size_t) t * C;
                    int r = 0;
                    for (; r + 1 <= t; r += 2) {
                        const __m128 g0 = _mm_set1_ps(g_row[r + 0]);
                        const __m128 g1 = _mm_set1_ps(g_row[r + 1]);
                        const float * dr0 = Delta_tile + (size_t) (r + 0) * ORION_L1D_TILE_ROWS;
                        const float * dr1 = Delta_tile + (size_t) (r + 1) * ORION_L1D_TILE_ROWS;
                        o0 = orion_fmadd_ps(g0, _mm_loadu_ps(dr0 +  0), o0);
                        o1 = orion_fmadd_ps(g0, _mm_loadu_ps(dr0 +  4), o1);
                        o2 = orion_fmadd_ps(g0, _mm_loadu_ps(dr0 +  8), o2);
                        o3 = orion_fmadd_ps(g0, _mm_loadu_ps(dr0 + 12), o3);
                        o0 = orion_fmadd_ps(g1, _mm_loadu_ps(dr1 +  0), o0);
                        o1 = orion_fmadd_ps(g1, _mm_loadu_ps(dr1 +  4), o1);
                        o2 = orion_fmadd_ps(g1, _mm_loadu_ps(dr1 +  8), o2);
                        o3 = orion_fmadd_ps(g1, _mm_loadu_ps(dr1 + 12), o3);
                    }
                    for (; r <= t; ++r) {
                        const __m128 g0 = _mm_set1_ps(g_row[r]);
                        const float * dr0 = Delta_tile + (size_t) r * ORION_L1D_TILE_ROWS;
                        o0 = orion_fmadd_ps(g0, _mm_loadu_ps(dr0 +  0), o0);
                        o1 = orion_fmadd_ps(g0, _mm_loadu_ps(dr0 +  4), o1);
                        o2 = orion_fmadd_ps(g0, _mm_loadu_ps(dr0 +  8), o2);
                        o3 = orion_fmadd_ps(g0, _mm_loadu_ps(dr0 + 12), o3);
                    }

                    float * dst_o = attn_out_head + (t0 + t) * attn_tok_stride + j0;
                    _mm_storeu_ps(dst_o +  0, _mm_mul_ps(vscale, o0));
                    _mm_storeu_ps(dst_o +  4, _mm_mul_ps(vscale, o1));
                    _mm_storeu_ps(dst_o +  8, _mm_mul_ps(vscale, o2));
                    _mm_storeu_ps(dst_o + 12, _mm_mul_ps(vscale, o3));
                }

                // Scale Delta_tile in-place by gamma_to_end[t] for state update
                for (int t = 0; t < L; ++t) {
                    const __m128 vg_end = _mm_set1_ps(gamma_to_end[t]);
                    float * dt_p = Delta_tile + (size_t) t * ORION_L1D_TILE_ROWS;
                    _mm_storeu_ps(dt_p +  0, _mm_mul_ps(vg_end, _mm_loadu_ps(dt_p +  0)));
                    _mm_storeu_ps(dt_p +  4, _mm_mul_ps(vg_end, _mm_loadu_ps(dt_p +  4)));
                    _mm_storeu_ps(dt_p +  8, _mm_mul_ps(vg_end, _mm_loadu_ps(dt_p +  8)));
                    _mm_storeu_ps(dt_p + 12, _mm_mul_ps(vg_end, _mm_loadu_ps(dt_p + 12)));
                }
            } else
#endif
            {
                for (int t = 0; t < L; ++t) {
                    const float * vt  = v_base + (t0 + t) * nbv2_f + j0;
                    const float * pkt = Pk_tile + (size_t) t * ORION_L1D_TILE_ROWS;
                    const float * a_row = A_mat + (size_t) t * C;
                    for (int64_t jj = 0; jj < nt; ++jj) {
                        float rhs = beta_c[t] * (vt[jj] - gamma_start[t] * pkt[jj]);
                        float sum = 0.0f;
                        for (int r = 0; r < t; ++r) {
                            sum += a_row[r] * Delta_tile[(size_t) r * ORION_L1D_TILE_ROWS + jj];
                        }
                        Delta_tile[(size_t) t * ORION_L1D_TILE_ROWS + jj] = rhs - sum;
                    }
                }
                for (int t = 0; t < L; ++t) {
                    const float * pqt = Pq_tile + (size_t) t * ORION_L1D_TILE_ROWS;
                    const float * g_row = G_qk + (size_t) t * C;
                    float * dst_o = attn_out_head + (t0 + t) * attn_tok_stride + j0;
                    for (int64_t jj = 0; jj < nt; ++jj) {
                        float sum = gamma_start[t] * pqt[jj];
                        for (int r = 0; r <= t; ++r) {
                            sum += g_row[r] * Delta_tile[(size_t) r * ORION_L1D_TILE_ROWS + jj];
                        }
                        dst_o[jj] = sum * scale;
                    }
                }
                for (int t = 0; t < L; ++t) {
                    float * dt_p = Delta_tile + (size_t) t * ORION_L1D_TILE_ROWS;
                    const float ge = gamma_to_end[t];
                    for (int64_t jj = 0; jj < nt; ++jj) {
                        dt_p[jj] *= ge;
                    }
                }
            }

            // 4e. L1D-hot state update: M[tile] = gamma_last * M[tile] + Delta_tilde[tile]^T * K
            //     Unrolled 4 rows x 16 cols (8 YMM accumulators) on AVX2, 4 rows x 8 cols on SSE2
#if WUKONG_GDN_ORION_AVX2
            if (S_v % 8 == 0) {
                const __m256 vgl = _mm256_set1_ps(gamma_last);
                int64_t jj = 0;
                for (; jj + 3 < nt; jj += 4) {
                    const float * r0_in = tile_row_in(jj + 0);
                    const float * r1_in = tile_row_in(jj + 1);
                    const float * r2_in = tile_row_in(jj + 2);
                    const float * r3_in = tile_row_in(jj + 3);
                    StateT * r0_out = chunk_s_out + (j0 + jj + 0) * S_v;
                    StateT * r1_out = chunk_s_out + (j0 + jj + 1) * S_v;
                    StateT * r2_out = chunk_s_out + (j0 + jj + 2) * S_v;
                    StateT * r3_out = chunk_s_out + (j0 + jj + 3) * S_v;

                    int64_t i = 0;
                    for (; i + 15 < S_v; i += 16) {
                        __m256 m0a = _mm256_mul_ps(vgl, _mm256_loadu_ps(r0_in + i + 0));
                        __m256 m0b = _mm256_mul_ps(vgl, _mm256_loadu_ps(r0_in + i + 8));
                        __m256 m1a = _mm256_mul_ps(vgl, _mm256_loadu_ps(r1_in + i + 0));
                        __m256 m1b = _mm256_mul_ps(vgl, _mm256_loadu_ps(r1_in + i + 8));
                        __m256 m2a = _mm256_mul_ps(vgl, _mm256_loadu_ps(r2_in + i + 0));
                        __m256 m2b = _mm256_mul_ps(vgl, _mm256_loadu_ps(r2_in + i + 8));
                        __m256 m3a = _mm256_mul_ps(vgl, _mm256_loadu_ps(r3_in + i + 0));
                        __m256 m3b = _mm256_mul_ps(vgl, _mm256_loadu_ps(r3_in + i + 8));

                        const float * kt_a = K_tile + (size_t) (i / 8)     * (size_t) L * 8;
                        const float * kt_b = K_tile + (size_t) (i / 8 + 1) * (size_t) L * 8;

                        for (int t = 0; t < L; ++t) {
                            const float * dt_p = Delta_tile + (size_t) t * ORION_L1D_TILE_ROWS + jj;
                            const __m256 ka = _mm256_loadu_ps(kt_a + t * 8);
                            const __m256 kb = _mm256_loadu_ps(kt_b + t * 8);
                            const __m256 d0 = _mm256_broadcast_ss(dt_p + 0);
                            const __m256 d1 = _mm256_broadcast_ss(dt_p + 1);
                            const __m256 d2 = _mm256_broadcast_ss(dt_p + 2);
                            const __m256 d3 = _mm256_broadcast_ss(dt_p + 3);
                            m0a = _mm256_fmadd_ps(d0, ka, m0a); m0b = _mm256_fmadd_ps(d0, kb, m0b);
                            m1a = _mm256_fmadd_ps(d1, ka, m1a); m1b = _mm256_fmadd_ps(d1, kb, m1b);
                            m2a = _mm256_fmadd_ps(d2, ka, m2a); m2b = _mm256_fmadd_ps(d2, kb, m2b);
                            m3a = _mm256_fmadd_ps(d3, ka, m3a); m3b = _mm256_fmadd_ps(d3, kb, m3b);
                        }

                        if constexpr (StateIsF16) {
                            orion_store_f16x8(r0_out + i + 0, m0a); orion_store_f16x8(r0_out + i + 8, m0b);
                            orion_store_f16x8(r1_out + i + 0, m1a); orion_store_f16x8(r1_out + i + 8, m1b);
                            orion_store_f16x8(r2_out + i + 0, m2a); orion_store_f16x8(r2_out + i + 8, m2b);
                            orion_store_f16x8(r3_out + i + 0, m3a); orion_store_f16x8(r3_out + i + 8, m3b);
                        } else {
                            _mm256_storeu_ps(r0_out + i + 0, m0a); _mm256_storeu_ps(r0_out + i + 8, m0b);
                            _mm256_storeu_ps(r1_out + i + 0, m1a); _mm256_storeu_ps(r1_out + i + 8, m1b);
                            _mm256_storeu_ps(r2_out + i + 0, m2a); _mm256_storeu_ps(r2_out + i + 8, m2b);
                            _mm256_storeu_ps(r3_out + i + 0, m3a); _mm256_storeu_ps(r3_out + i + 8, m3b);
                        }
                    }
                    for (; i < S_v; i += 8) {
                        __m256 m0 = _mm256_mul_ps(vgl, _mm256_loadu_ps(r0_in + i));
                        __m256 m1 = _mm256_mul_ps(vgl, _mm256_loadu_ps(r1_in + i));
                        __m256 m2 = _mm256_mul_ps(vgl, _mm256_loadu_ps(r2_in + i));
                        __m256 m3 = _mm256_mul_ps(vgl, _mm256_loadu_ps(r3_in + i));
                        const float * kt_a = K_tile + (size_t) (i / 8) * (size_t) L * 8;
                        for (int t = 0; t < L; ++t) {
                            const float * dt_p = Delta_tile + (size_t) t * ORION_L1D_TILE_ROWS + jj;
                            const __m256 ka = _mm256_loadu_ps(kt_a + t * 8);
                            m0 = _mm256_fmadd_ps(_mm256_broadcast_ss(dt_p + 0), ka, m0);
                            m1 = _mm256_fmadd_ps(_mm256_broadcast_ss(dt_p + 1), ka, m1);
                            m2 = _mm256_fmadd_ps(_mm256_broadcast_ss(dt_p + 2), ka, m2);
                            m3 = _mm256_fmadd_ps(_mm256_broadcast_ss(dt_p + 3), ka, m3);
                        }
                        if constexpr (StateIsF16) {
                            orion_store_f16x8(r0_out + i, m0);
                            orion_store_f16x8(r1_out + i, m1);
                            orion_store_f16x8(r2_out + i, m2);
                            orion_store_f16x8(r3_out + i, m3);
                        } else {
                            _mm256_storeu_ps(r0_out + i, m0);
                            _mm256_storeu_ps(r1_out + i, m1);
                            _mm256_storeu_ps(r2_out + i, m2);
                            _mm256_storeu_ps(r3_out + i, m3);
                        }
                    }
                }
                for (; jj < nt; ++jj) {
                    const float * r0_in  = tile_row_in(jj);
                    StateT *      r0_out = chunk_s_out + (j0 + jj) * S_v;
                    for (int64_t i = 0; i < S_v; i += 8) {
                        __m256 m0 = _mm256_mul_ps(vgl, _mm256_loadu_ps(r0_in + i));
                        const float * kt_a = K_tile + (size_t) (i / 8) * (size_t) L * 8;
                        for (int t = 0; t < L; ++t) {
                            const __m256 dt = _mm256_set1_ps(Delta_tile[(size_t) t * ORION_L1D_TILE_ROWS + jj]);
                            m0 = _mm256_fmadd_ps(dt, _mm256_loadu_ps(kt_a + t * 8), m0);
                        }
                        if constexpr (StateIsF16) {
                            orion_store_f16x8(r0_out + i, m0);
                        } else {
                            _mm256_storeu_ps(r0_out + i, m0);
                        }
                    }
                }
            } else
#elif WUKONG_GDN_ORION_SSE2
            if (S_v % 4 == 0) {
                const __m128 vgl = _mm_set1_ps(gamma_last);
                int64_t jj = 0;
                for (; jj + 3 < nt; jj += 4) {
                    const float * r0_in = tile_row_in(jj + 0);
                    const float * r1_in = tile_row_in(jj + 1);
                    const float * r2_in = tile_row_in(jj + 2);
                    const float * r3_in = tile_row_in(jj + 3);
                    StateT * r0_out = chunk_s_out + (j0 + jj + 0) * S_v;
                    StateT * r1_out = chunk_s_out + (j0 + jj + 1) * S_v;
                    StateT * r2_out = chunk_s_out + (j0 + jj + 2) * S_v;
                    StateT * r3_out = chunk_s_out + (j0 + jj + 3) * S_v;

                    int64_t i = 0;
                    for (; i + 7 < S_v; i += 8) {
                        __m128 m0a = _mm_mul_ps(vgl, _mm_loadu_ps(r0_in + i + 0));
                        __m128 m0b = _mm_mul_ps(vgl, _mm_loadu_ps(r0_in + i + 4));
                        __m128 m1a = _mm_mul_ps(vgl, _mm_loadu_ps(r1_in + i + 0));
                        __m128 m1b = _mm_mul_ps(vgl, _mm_loadu_ps(r1_in + i + 4));
                        __m128 m2a = _mm_mul_ps(vgl, _mm_loadu_ps(r2_in + i + 0));
                        __m128 m2b = _mm_mul_ps(vgl, _mm_loadu_ps(r2_in + i + 4));
                        __m128 m3a = _mm_mul_ps(vgl, _mm_loadu_ps(r3_in + i + 0));
                        __m128 m3b = _mm_mul_ps(vgl, _mm_loadu_ps(r3_in + i + 4));

                        const float * kt_a = K_tile + (size_t) (i / 4)     * (size_t) L * 4;
                        const float * kt_b = K_tile + (size_t) (i / 4 + 1) * (size_t) L * 4;

                        for (int t = 0; t < L; ++t) {
                            const __m128 dt  = _mm_loadu_ps(Delta_tile + (size_t) t * ORION_L1D_TILE_ROWS + jj);
                            const __m128 ka  = _mm_loadu_ps(kt_a + t * 4);
                            const __m128 kb  = _mm_loadu_ps(kt_b + t * 4);
                            const __m128 d0  = _mm_shuffle_ps(dt, dt, _MM_SHUFFLE(0, 0, 0, 0));
                            const __m128 d1  = _mm_shuffle_ps(dt, dt, _MM_SHUFFLE(1, 1, 1, 1));
                            const __m128 d2  = _mm_shuffle_ps(dt, dt, _MM_SHUFFLE(2, 2, 2, 2));
                            const __m128 d3  = _mm_shuffle_ps(dt, dt, _MM_SHUFFLE(3, 3, 3, 3));
                            m0a = orion_fmadd_ps(d0, ka, m0a); m0b = orion_fmadd_ps(d0, kb, m0b);
                            m1a = orion_fmadd_ps(d1, ka, m1a); m1b = orion_fmadd_ps(d1, kb, m1b);
                            m2a = orion_fmadd_ps(d2, ka, m2a); m2b = orion_fmadd_ps(d2, kb, m2b);
                            m3a = orion_fmadd_ps(d3, ka, m3a); m3b = orion_fmadd_ps(d3, kb, m3b);
                        }

                        if constexpr (StateIsF16) {
                            orion_store_f16x4(r0_out + i + 0, m0a); orion_store_f16x4(r0_out + i + 4, m0b);
                            orion_store_f16x4(r1_out + i + 0, m1a); orion_store_f16x4(r1_out + i + 4, m1b);
                            orion_store_f16x4(r2_out + i + 0, m2a); orion_store_f16x4(r2_out + i + 4, m2b);
                            orion_store_f16x4(r3_out + i + 0, m3a); orion_store_f16x4(r3_out + i + 4, m3b);
                        } else {
                            _mm_storeu_ps(r0_out + i + 0, m0a); _mm_storeu_ps(r0_out + i + 4, m0b);
                            _mm_storeu_ps(r1_out + i + 0, m1a); _mm_storeu_ps(r1_out + i + 4, m1b);
                            _mm_storeu_ps(r2_out + i + 0, m2a); _mm_storeu_ps(r2_out + i + 4, m2b);
                            _mm_storeu_ps(r3_out + i + 0, m3a); _mm_storeu_ps(r3_out + i + 4, m3b);
                        }
                    }
                    for (; i < S_v; i += 4) {
                        __m128 m0 = _mm_mul_ps(vgl, _mm_loadu_ps(r0_in + i));
                        __m128 m1 = _mm_mul_ps(vgl, _mm_loadu_ps(r1_in + i));
                        __m128 m2 = _mm_mul_ps(vgl, _mm_loadu_ps(r2_in + i));
                        __m128 m3 = _mm_mul_ps(vgl, _mm_loadu_ps(r3_in + i));
                        const float * kt_a = K_tile + (size_t) (i / 4) * (size_t) L * 4;
                        for (int t = 0; t < L; ++t) {
                            const __m128 dt = _mm_loadu_ps(Delta_tile + (size_t) t * ORION_L1D_TILE_ROWS + jj);
                            const __m128 ka = _mm_loadu_ps(kt_a + t * 4);
                            m0 = orion_fmadd_ps(_mm_shuffle_ps(dt, dt, _MM_SHUFFLE(0, 0, 0, 0)), ka, m0);
                            m1 = orion_fmadd_ps(_mm_shuffle_ps(dt, dt, _MM_SHUFFLE(1, 1, 1, 1)), ka, m1);
                            m2 = orion_fmadd_ps(_mm_shuffle_ps(dt, dt, _MM_SHUFFLE(2, 2, 2, 2)), ka, m2);
                            m3 = orion_fmadd_ps(_mm_shuffle_ps(dt, dt, _MM_SHUFFLE(3, 3, 3, 3)), ka, m3);
                        }
                        if constexpr (StateIsF16) {
                            orion_store_f16x4(r0_out + i, m0);
                            orion_store_f16x4(r1_out + i, m1);
                            orion_store_f16x4(r2_out + i, m2);
                            orion_store_f16x4(r3_out + i, m3);
                        } else {
                            _mm_storeu_ps(r0_out + i, m0);
                            _mm_storeu_ps(r1_out + i, m1);
                            _mm_storeu_ps(r2_out + i, m2);
                            _mm_storeu_ps(r3_out + i, m3);
                        }
                    }
                }
                for (; jj < nt; ++jj) {
                    const float * r0_in  = tile_row_in(jj);
                    StateT *      r0_out = chunk_s_out + (j0 + jj) * S_v;
                    for (int64_t i = 0; i < S_v; i += 4) {
                        __m128 m0 = _mm_mul_ps(vgl, _mm_loadu_ps(r0_in + i));
                        const float * kt_a = K_tile + (size_t) (i / 4) * (size_t) L * 4;
                        for (int t = 0; t < L; ++t) {
                            const __m128 dt = _mm_set1_ps(Delta_tile[(size_t) t * ORION_L1D_TILE_ROWS + jj]);
                            m0 = orion_fmadd_ps(dt, _mm_loadu_ps(kt_a + t * 4), m0);
                        }
                        if constexpr (StateIsF16) {
                            orion_store_f16x4(r0_out + i, m0);
                        } else {
                            _mm_storeu_ps(r0_out + i, m0);
                        }
                    }
                }
            } else
#endif
            {
                for (int64_t jj = 0; jj < nt; ++jj) {
                    const float * r0_in  = tile_row_in(jj);
                    StateT *      r0_out = chunk_s_out + (j0 + jj) * S_v;
                    for (int64_t i = 0; i < S_v; ++i) {
                        float m = gamma_last * r0_in[i];
                        for (int t = 0; t < L; ++t) {
                            m += Delta_tile[(size_t) t * ORION_L1D_TILE_ROWS + jj] * K_blk[(size_t) t * S_v + i];
                        }
                        if constexpr (StateIsF16) {
                            r0_out[i] = GGML_FP32_TO_FP16(m);
                        } else {
                            r0_out[i] = m;
                        }
                    }
                }
            }
        }
    }
}

} // namespace

// ============================================================================
// Public C API Implementation
// ============================================================================

extern "C" {

size_t wukong_gdn_orion_scratch_floats(int64_t S_v, int chunk_size) {
    const int C = resolve_chunk_size(chunk_size, chunk_size > 0 ? chunk_size : 32);
#if WUKONG_GDN_ORION_AVX2
    const int64_t S_pad = ((S_v + 7) / 8) * 8;
#else
    const int64_t S_pad = ((S_v + 3) / 4) * 4;
#endif
    // K_blk + Q_blk + K_tile + A_mat + G_qk + M_tile + Pk_tile + Pq_tile + Delta_tile + alignment pad
    return (size_t) C * S_v * 2
         + (size_t) S_pad * C
         + (size_t) C * C * 2
         + (size_t) ORION_L1D_TILE_ROWS * S_v
         + (size_t) C * ORION_L1D_TILE_ROWS * 3
         + 16;
}

void wukong_gdn_cumdecay_f32(
        const float * a,
        float *       decay,
        size_t        seq,
        size_t        channels) {
    size_t c = 0;
#if WUKONG_GDN_ORION_AVX2
    for (; c + 16 <= channels; c += 16) {
        __m256 run0 = _mm256_set1_ps(1.0f);
        __m256 run1 = _mm256_set1_ps(1.0f);
        for (size_t t = 0; t < seq; ++t) {
            const float * ap = a + t * channels + c;
            float *       dp = decay + t * channels + c;
            run0 = _mm256_mul_ps(run0, _mm256_loadu_ps(ap + 0));
            run1 = _mm256_mul_ps(run1, _mm256_loadu_ps(ap + 8));
            _mm256_storeu_ps(dp + 0, run0);
            _mm256_storeu_ps(dp + 8, run1);
        }
    }
    for (; c + 8 <= channels; c += 8) {
        __m256 run = _mm256_set1_ps(1.0f);
        for (size_t t = 0; t < seq; ++t) {
            run = _mm256_mul_ps(run, _mm256_loadu_ps(a + t * channels + c));
            _mm256_storeu_ps(decay + t * channels + c, run);
        }
    }
#endif
#if WUKONG_GDN_ORION_SSE2
    // Double-width unroll: 8 channels/iter (2 independent 128-bit lanes)
    for (; c + 8 <= channels; c += 8) {
        __m128 run0 = _mm_set1_ps(1.0f);
        __m128 run1 = _mm_set1_ps(1.0f);
        for (size_t t = 0; t < seq; ++t) {
            const float * ap = a + t * channels + c;
            float *       dp = decay + t * channels + c;
            run0 = _mm_mul_ps(run0, _mm_loadu_ps(ap + 0));
            run1 = _mm_mul_ps(run1, _mm_loadu_ps(ap + 4));
            _mm_storeu_ps(dp + 0, run0);
            _mm_storeu_ps(dp + 4, run1);
        }
    }
    for (; c + 4 <= channels; c += 4) {
        __m128 run = _mm_set1_ps(1.0f);
        for (size_t t = 0; t < seq; ++t) {
            run = _mm_mul_ps(run, _mm_loadu_ps(a + t * channels + c));
            _mm_storeu_ps(decay + t * channels + c, run);
        }
    }
#endif
    for (; c < channels; ++c) {
        float run = 1.0f;
        for (size_t t = 0; t < seq; ++t) {
            run *= a[t * channels + c];
            decay[t * channels + c] = run;
        }
    }
}

void wukong_gdn_gated_scan_f32(
        const float * g,
        const float * x,
        float *       s,
        float *       state,
        size_t        seq,
        size_t        channels) {
    size_t c = 0;
#if WUKONG_GDN_ORION_AVX2
    for (; c + 16 <= channels; c += 16) {
        __m256 acc0 = _mm256_loadu_ps(state + c + 0);
        __m256 acc1 = _mm256_loadu_ps(state + c + 8);
        for (size_t t = 0; t < seq; ++t) {
            const size_t off = t * channels + c;
            acc0 = _mm256_fmadd_ps(acc0, _mm256_loadu_ps(g + off + 0), _mm256_loadu_ps(x + off + 0));
            acc1 = _mm256_fmadd_ps(acc1, _mm256_loadu_ps(g + off + 8), _mm256_loadu_ps(x + off + 8));
            _mm256_storeu_ps(s + off + 0, acc0);
            _mm256_storeu_ps(s + off + 8, acc1);
        }
        _mm256_storeu_ps(state + c + 0, acc0);
        _mm256_storeu_ps(state + c + 8, acc1);
    }
    for (; c + 8 <= channels; c += 8) {
        __m256 acc = _mm256_loadu_ps(state + c);
        for (size_t t = 0; t < seq; ++t) {
            const size_t off = t * channels + c;
            acc = _mm256_fmadd_ps(acc, _mm256_loadu_ps(g + off), _mm256_loadu_ps(x + off));
            _mm256_storeu_ps(s + off, acc);
        }
        _mm256_storeu_ps(state + c, acc);
    }
#endif
#if WUKONG_GDN_ORION_SSE2
    for (; c + 8 <= channels; c += 8) {
        __m128 acc0 = _mm_loadu_ps(state + c + 0);
        __m128 acc1 = _mm_loadu_ps(state + c + 4);
        for (size_t t = 0; t < seq; ++t) {
            const size_t off = t * channels + c;
            acc0 = orion_fmadd_ps(acc0, _mm_loadu_ps(g + off + 0), _mm_loadu_ps(x + off + 0));
            acc1 = orion_fmadd_ps(acc1, _mm_loadu_ps(g + off + 4), _mm_loadu_ps(x + off + 4));
            _mm_storeu_ps(s + off + 0, acc0);
            _mm_storeu_ps(s + off + 4, acc1);
        }
        _mm_storeu_ps(state + c + 0, acc0);
        _mm_storeu_ps(state + c + 4, acc1);
    }
    for (; c + 4 <= channels; c += 4) {
        __m128 acc = _mm_loadu_ps(state + c);
        for (size_t t = 0; t < seq; ++t) {
            const size_t off = t * channels + c;
            acc = orion_fmadd_ps(acc, _mm_loadu_ps(g + off), _mm_loadu_ps(x + off));
            _mm_storeu_ps(s + off, acc);
        }
        _mm_storeu_ps(state + c, acc);
    }
#endif
    for (; c < channels; ++c) {
        float acc = state[c];
        for (size_t t = 0; t < seq; ++t) {
            const size_t off = t * channels + c;
            acc = x[off] + acc * g[off];
            s[off] = acc;
        }
        state[c] = acc;
    }
}

void wukong_gdn_gated_scan_f16(
        const float *  g,
        const float *  x,
        float *        s,
        ggml_fp16_t *  state,
        size_t         seq,
        size_t         channels) {
    size_t c = 0;
#if WUKONG_GDN_ORION_AVX2
    for (; c + 16 <= channels; c += 16) {
        __m256 acc0 = orion_load_f16x8(state + c + 0);
        __m256 acc1 = orion_load_f16x8(state + c + 8);
        for (size_t t = 0; t < seq; ++t) {
            const size_t off = t * channels + c;
            acc0 = _mm256_fmadd_ps(acc0, _mm256_loadu_ps(g + off + 0), _mm256_loadu_ps(x + off + 0));
            acc1 = _mm256_fmadd_ps(acc1, _mm256_loadu_ps(g + off + 8), _mm256_loadu_ps(x + off + 8));
            _mm256_storeu_ps(s + off + 0, acc0);
            _mm256_storeu_ps(s + off + 8, acc1);
        }
        orion_store_f16x8(state + c + 0, acc0);
        orion_store_f16x8(state + c + 8, acc1);
    }
    for (; c + 8 <= channels; c += 8) {
        __m256 acc = orion_load_f16x8(state + c);
        for (size_t t = 0; t < seq; ++t) {
            const size_t off = t * channels + c;
            acc = _mm256_fmadd_ps(acc, _mm256_loadu_ps(g + off), _mm256_loadu_ps(x + off));
            _mm256_storeu_ps(s + off, acc);
        }
        orion_store_f16x8(state + c, acc);
    }
#endif
#if WUKONG_GDN_ORION_SSE2
    for (; c + 8 <= channels; c += 8) {
        __m128 acc0 = orion_load_f16x4(state + c + 0);
        __m128 acc1 = orion_load_f16x4(state + c + 4);
        for (size_t t = 0; t < seq; ++t) {
            const size_t off = t * channels + c;
            acc0 = orion_fmadd_ps(acc0, _mm_loadu_ps(g + off + 0), _mm_loadu_ps(x + off + 0));
            acc1 = orion_fmadd_ps(acc1, _mm_loadu_ps(g + off + 4), _mm_loadu_ps(x + off + 4));
            _mm_storeu_ps(s + off + 0, acc0);
            _mm_storeu_ps(s + off + 4, acc1);
        }
        orion_store_f16x4(state + c + 0, acc0);
        orion_store_f16x4(state + c + 4, acc1);
    }
    for (; c + 4 <= channels; c += 4) {
        __m128 acc = orion_load_f16x4(state + c);
        for (size_t t = 0; t < seq; ++t) {
            const size_t off = t * channels + c;
            acc = orion_fmadd_ps(acc, _mm_loadu_ps(g + off), _mm_loadu_ps(x + off));
            _mm_storeu_ps(s + off, acc);
        }
        orion_store_f16x4(state + c, acc);
    }
#endif
    for (; c < channels; ++c) {
        float acc = GGML_FP16_TO_FP32(state[c]);
        for (size_t t = 0; t < seq; ++t) {
            const size_t off = t * channels + c;
            acc = x[off] + acc * g[off];
            s[off] = acc;
        }
        state[c] = GGML_FP32_TO_FP16(acc);
    }
}

void wukong_dwconv1d_orion_f32(
        const float * in,
        const float * w,
        float *       out,
        float *       hist,
        size_t        seq,
        size_t        channels,
        bool          fuse_silu) {
    size_t c = 0;
#if WUKONG_GDN_ORION_AVX2
    // 16 channels/iter: 2 independent 8-channel 256-bit FMA chains
    for (; c + 16 <= channels; c += 16) {
        __m256 h0_0 = _mm256_loadu_ps(hist + 0 * channels + c + 0);
        __m256 h0_1 = _mm256_loadu_ps(hist + 0 * channels + c + 8);
        __m256 h1_0 = _mm256_loadu_ps(hist + 1 * channels + c + 0);
        __m256 h1_1 = _mm256_loadu_ps(hist + 1 * channels + c + 8);
        __m256 h2_0 = _mm256_loadu_ps(hist + 2 * channels + c + 0);
        __m256 h2_1 = _mm256_loadu_ps(hist + 2 * channels + c + 8);

        const __m256 w0_0 = _mm256_loadu_ps(w + 0 * channels + c + 0);
        const __m256 w0_1 = _mm256_loadu_ps(w + 0 * channels + c + 8);
        const __m256 w1_0 = _mm256_loadu_ps(w + 1 * channels + c + 0);
        const __m256 w1_1 = _mm256_loadu_ps(w + 1 * channels + c + 8);
        const __m256 w2_0 = _mm256_loadu_ps(w + 2 * channels + c + 0);
        const __m256 w2_1 = _mm256_loadu_ps(w + 2 * channels + c + 8);
        const __m256 w3_0 = _mm256_loadu_ps(w + 3 * channels + c + 0);
        const __m256 w3_1 = _mm256_loadu_ps(w + 3 * channels + c + 8);

        for (size_t t = 0; t < seq; ++t) {
            const __m256 cur0 = _mm256_loadu_ps(in + t * channels + c + 0);
            const __m256 cur1 = _mm256_loadu_ps(in + t * channels + c + 8);
            __m256 acc0 = _mm256_mul_ps(h0_0, w0_0);
            __m256 acc1 = _mm256_mul_ps(h0_1, w0_1);
            acc0 = _mm256_fmadd_ps(h1_0, w1_0, acc0);
            acc1 = _mm256_fmadd_ps(h1_1, w1_1, acc1);
            acc0 = _mm256_fmadd_ps(h2_0, w2_0, acc0);
            acc1 = _mm256_fmadd_ps(h2_1, w2_1, acc1);
            acc0 = _mm256_fmadd_ps(cur0, w3_0, acc0);
            acc1 = _mm256_fmadd_ps(cur1, w3_1, acc1);
            if (fuse_silu) {
                acc0 = orion_silu256_ps(acc0);
                acc1 = orion_silu256_ps(acc1);
            }
            _mm256_storeu_ps(out + t * channels + c + 0, acc0);
            _mm256_storeu_ps(out + t * channels + c + 8, acc1);
            h0_0 = h1_0; h1_0 = h2_0; h2_0 = cur0;
            h0_1 = h1_1; h1_1 = h2_1; h2_1 = cur1;
        }
        _mm256_storeu_ps(hist + 0 * channels + c + 0, h0_0);
        _mm256_storeu_ps(hist + 0 * channels + c + 8, h0_1);
        _mm256_storeu_ps(hist + 1 * channels + c + 0, h1_0);
        _mm256_storeu_ps(hist + 1 * channels + c + 8, h1_1);
        _mm256_storeu_ps(hist + 2 * channels + c + 0, h2_0);
        _mm256_storeu_ps(hist + 2 * channels + c + 8, h2_1);
    }
    for (; c + 8 <= channels; c += 8) {
        __m256 h0 = _mm256_loadu_ps(hist + 0 * channels + c);
        __m256 h1 = _mm256_loadu_ps(hist + 1 * channels + c);
        __m256 h2 = _mm256_loadu_ps(hist + 2 * channels + c);
        const __m256 w0 = _mm256_loadu_ps(w + 0 * channels + c);
        const __m256 w1 = _mm256_loadu_ps(w + 1 * channels + c);
        const __m256 w2 = _mm256_loadu_ps(w + 2 * channels + c);
        const __m256 w3 = _mm256_loadu_ps(w + 3 * channels + c);
        for (size_t t = 0; t < seq; ++t) {
            const __m256 cur = _mm256_loadu_ps(in + t * channels + c);
            __m256 acc = _mm256_mul_ps(h0, w0);
            acc = _mm256_fmadd_ps(h1, w1, acc);
            acc = _mm256_fmadd_ps(h2, w2, acc);
            acc = _mm256_fmadd_ps(cur, w3, acc);
            if (fuse_silu) {
                acc = orion_silu256_ps(acc);
            }
            _mm256_storeu_ps(out + t * channels + c, acc);
            h0 = h1; h1 = h2; h2 = cur;
        }
        _mm256_storeu_ps(hist + 0 * channels + c, h0);
        _mm256_storeu_ps(hist + 1 * channels + c, h1);
        _mm256_storeu_ps(hist + 2 * channels + c, h2);
    }
#endif
#if WUKONG_GDN_ORION_SSE2
    // 8 channels/iter: 2 independent 4-tap FMA chains hide 5-6c FMA latency
    for (; c + 8 <= channels; c += 8) {
        __m128 h0_0 = _mm_loadu_ps(hist + 0 * channels + c + 0);
        __m128 h0_1 = _mm_loadu_ps(hist + 0 * channels + c + 4);
        __m128 h1_0 = _mm_loadu_ps(hist + 1 * channels + c + 0);
        __m128 h1_1 = _mm_loadu_ps(hist + 1 * channels + c + 4);
        __m128 h2_0 = _mm_loadu_ps(hist + 2 * channels + c + 0);
        __m128 h2_1 = _mm_loadu_ps(hist + 2 * channels + c + 4);

        const __m128 w0_0 = _mm_loadu_ps(w + 0 * channels + c + 0);
        const __m128 w0_1 = _mm_loadu_ps(w + 0 * channels + c + 4);
        const __m128 w1_0 = _mm_loadu_ps(w + 1 * channels + c + 0);
        const __m128 w1_1 = _mm_loadu_ps(w + 1 * channels + c + 4);
        const __m128 w2_0 = _mm_loadu_ps(w + 2 * channels + c + 0);
        const __m128 w2_1 = _mm_loadu_ps(w + 2 * channels + c + 4);
        const __m128 w3_0 = _mm_loadu_ps(w + 3 * channels + c + 0);
        const __m128 w3_1 = _mm_loadu_ps(w + 3 * channels + c + 4);

        for (size_t t = 0; t < seq; ++t) {
            const __m128 cur0 = _mm_loadu_ps(in + t * channels + c + 0);
            const __m128 cur1 = _mm_loadu_ps(in + t * channels + c + 4);
            __m128 acc0 = _mm_mul_ps(h0_0, w0_0);
            __m128 acc1 = _mm_mul_ps(h0_1, w0_1);
            acc0 = orion_fmadd_ps(h1_0, w1_0, acc0);
            acc1 = orion_fmadd_ps(h1_1, w1_1, acc1);
            acc0 = orion_fmadd_ps(h2_0, w2_0, acc0);
            acc1 = orion_fmadd_ps(h2_1, w2_1, acc1);
            acc0 = orion_fmadd_ps(cur0, w3_0, acc0);
            acc1 = orion_fmadd_ps(cur1, w3_1, acc1);
            if (fuse_silu) {
                acc0 = orion_silu_ps(acc0);
                acc1 = orion_silu_ps(acc1);
            }
            _mm_storeu_ps(out + t * channels + c + 0, acc0);
            _mm_storeu_ps(out + t * channels + c + 4, acc1);
            h0_0 = h1_0; h1_0 = h2_0; h2_0 = cur0;
            h0_1 = h1_1; h1_1 = h2_1; h2_1 = cur1;
        }
        _mm_storeu_ps(hist + 0 * channels + c + 0, h0_0);
        _mm_storeu_ps(hist + 0 * channels + c + 4, h0_1);
        _mm_storeu_ps(hist + 1 * channels + c + 0, h1_0);
        _mm_storeu_ps(hist + 1 * channels + c + 4, h1_1);
        _mm_storeu_ps(hist + 2 * channels + c + 0, h2_0);
        _mm_storeu_ps(hist + 2 * channels + c + 4, h2_1);
    }
    for (; c + 4 <= channels; c += 4) {
        __m128 h0 = _mm_loadu_ps(hist + 0 * channels + c);
        __m128 h1 = _mm_loadu_ps(hist + 1 * channels + c);
        __m128 h2 = _mm_loadu_ps(hist + 2 * channels + c);
        const __m128 w0 = _mm_loadu_ps(w + 0 * channels + c);
        const __m128 w1 = _mm_loadu_ps(w + 1 * channels + c);
        const __m128 w2 = _mm_loadu_ps(w + 2 * channels + c);
        const __m128 w3 = _mm_loadu_ps(w + 3 * channels + c);
        for (size_t t = 0; t < seq; ++t) {
            const __m128 cur = _mm_loadu_ps(in + t * channels + c);
            __m128 acc = _mm_mul_ps(h0, w0);
            acc = orion_fmadd_ps(h1, w1, acc);
            acc = orion_fmadd_ps(h2, w2, acc);
            acc = orion_fmadd_ps(cur, w3, acc);
            if (fuse_silu) {
                acc = orion_silu_ps(acc);
            }
            _mm_storeu_ps(out + t * channels + c, acc);
            h0 = h1; h1 = h2; h2 = cur;
        }
        _mm_storeu_ps(hist + 0 * channels + c, h0);
        _mm_storeu_ps(hist + 1 * channels + c, h1);
        _mm_storeu_ps(hist + 2 * channels + c, h2);
    }
#endif
    for (; c < channels; ++c) {
        float h0 = hist[0 * channels + c];
        float h1 = hist[1 * channels + c];
        float h2 = hist[2 * channels + c];
        const float w0 = w[0 * channels + c];
        const float w1 = w[1 * channels + c];
        const float w2 = w[2 * channels + c];
        const float w3 = w[3 * channels + c];
        for (size_t t = 0; t < seq; ++t) {
            const float cur = in[t * channels + c];
            float acc = h0 * w0 + h1 * w1 + h2 * w2 + cur * w3;
            if (fuse_silu) {
                acc = orion_silu_f32(acc);
            }
            out[t * channels + c] = acc;
            h0 = h1; h1 = h2; h2 = cur;
        }
        hist[0 * channels + c] = h0;
        hist[1 * channels + c] = h1;
        hist[2 * channels + c] = h2;
    }
}

void wukong_ssm_conv_orion_f32(
        const float * src0,
        size_t        nb00,
        size_t        nb01,
        size_t        nb02,
        const float * src1,
        size_t        nb11,
        float *       dst,
        size_t        nb0,
        size_t        nb1,
        size_t        nb2,
        int64_t       ncs,
        int64_t       nr,
        int64_t       n_t,
        int64_t       n_s,
        int64_t       ir0,
        int64_t       ir1,
        bool          fuse_silu) {
    (void) nr;
    if (n_t <= 0 || ir0 >= ir1) {
        return;
    }
    const int64_t ir = ir1 - ir0;
    const size_t s_stride_f = nb01 / sizeof(float);
    const size_t c_stride_f = nb11 / sizeof(float);
    const size_t d_stride_f = nb1  / sizeof(float);
    const bool fast_layout = (nb00 == sizeof(float) && nb0 == sizeof(float) && nb11 == 4 * sizeof(float));

    for (int64_t i3 = 0; i3 < n_s; ++i3) {
        const float * s_seq = (const float *) ((const char *) src0 + (size_t) ir0 * nb01 + (size_t) i3 * nb02);
        const float * c_seq = (const float *) ((const char *) src1 + (size_t) ir0 * nb11);
        float *       x_seq = (float *)       ((char *)       dst  + (size_t) ir0 * nb0  + (size_t) i3 * nb2);

#if WUKONG_GDN_ORION_AVX2
        if (fast_layout) {
            int64_t i1 = 0;
            if (n_t == 1) {
                // Decode fast path: 16 channels/iter (2 independent 8-channel 256-bit AVX2+FMA chains)
                for (; i1 + 15 < ir; i1 += 16) {
                    const float * sa0 = s_seq + (i1 + 0) * s_stride_f;
                    const float * sa1 = s_seq + (i1 + 8) * s_stride_f;
                    const float * ca0 = c_seq + (i1 + 0) * 4;
                    const float * ca1 = c_seq + (i1 + 8) * 4;

                    __m256 s0 = orion_load_2x128_ps(sa0 + 0 * s_stride_f, sa0 + 4 * s_stride_f);
                    __m256 s1 = orion_load_2x128_ps(sa0 + 1 * s_stride_f, sa0 + 5 * s_stride_f);
                    __m256 s2 = orion_load_2x128_ps(sa0 + 2 * s_stride_f, sa0 + 6 * s_stride_f);
                    __m256 s3 = orion_load_2x128_ps(sa0 + 3 * s_stride_f, sa0 + 7 * s_stride_f);
                    __m256 c0 = orion_load_2x128_ps(ca0 +  0, ca0 + 16);
                    __m256 c1 = orion_load_2x128_ps(ca0 +  4, ca0 + 20);
                    __m256 c2 = orion_load_2x128_ps(ca0 +  8, ca0 + 24);
                    __m256 c3 = orion_load_2x128_ps(ca0 + 12, ca0 + 28);
                    orion_transpose4x4_256_ps(s0, s1, s2, s3);
                    orion_transpose4x4_256_ps(c0, c1, c2, c3);

                    __m256 s4 = orion_load_2x128_ps(sa1 + 0 * s_stride_f, sa1 + 4 * s_stride_f);
                    __m256 s5 = orion_load_2x128_ps(sa1 + 1 * s_stride_f, sa1 + 5 * s_stride_f);
                    __m256 s6 = orion_load_2x128_ps(sa1 + 2 * s_stride_f, sa1 + 6 * s_stride_f);
                    __m256 s7 = orion_load_2x128_ps(sa1 + 3 * s_stride_f, sa1 + 7 * s_stride_f);
                    __m256 c4 = orion_load_2x128_ps(ca1 +  0, ca1 + 16);
                    __m256 c5 = orion_load_2x128_ps(ca1 +  4, ca1 + 20);
                    __m256 c6 = orion_load_2x128_ps(ca1 +  8, ca1 + 24);
                    __m256 c7 = orion_load_2x128_ps(ca1 + 12, ca1 + 28);
                    orion_transpose4x4_256_ps(s4, s5, s6, s7);
                    orion_transpose4x4_256_ps(c4, c5, c6, c7);

                    __m256 acc0 = _mm256_mul_ps(s0, c0);
                    __m256 acc1 = _mm256_mul_ps(s4, c4);
                    acc0 = _mm256_fmadd_ps(s1, c1, acc0); acc1 = _mm256_fmadd_ps(s5, c5, acc1);
                    acc0 = _mm256_fmadd_ps(s2, c2, acc0); acc1 = _mm256_fmadd_ps(s6, c6, acc1);
                    acc0 = _mm256_fmadd_ps(s3, c3, acc0); acc1 = _mm256_fmadd_ps(s7, c7, acc1);
                    if (fuse_silu) {
                        acc0 = orion_silu256_ps(acc0);
                        acc1 = orion_silu256_ps(acc1);
                    }
                    _mm256_storeu_ps(x_seq + i1 + 0, acc0);
                    _mm256_storeu_ps(x_seq + i1 + 8, acc1);
                }
                for (; i1 + 7 < ir; i1 += 8) {
                    const float * sa = s_seq + i1 * s_stride_f;
                    const float * ca = c_seq + i1 * 4;
                    __m256 s0 = orion_load_2x128_ps(sa + 0 * s_stride_f, sa + 4 * s_stride_f);
                    __m256 s1 = orion_load_2x128_ps(sa + 1 * s_stride_f, sa + 5 * s_stride_f);
                    __m256 s2 = orion_load_2x128_ps(sa + 2 * s_stride_f, sa + 6 * s_stride_f);
                    __m256 s3 = orion_load_2x128_ps(sa + 3 * s_stride_f, sa + 7 * s_stride_f);
                    __m256 c0 = orion_load_2x128_ps(ca +  0, ca + 16);
                    __m256 c1 = orion_load_2x128_ps(ca +  4, ca + 20);
                    __m256 c2 = orion_load_2x128_ps(ca +  8, ca + 24);
                    __m256 c3 = orion_load_2x128_ps(ca + 12, ca + 28);
                    orion_transpose4x4_256_ps(s0, s1, s2, s3);
                    orion_transpose4x4_256_ps(c0, c1, c2, c3);
                    __m256 acc = _mm256_mul_ps(s0, c0);
                    acc = _mm256_fmadd_ps(s1, c1, acc);
                    acc = _mm256_fmadd_ps(s2, c2, acc);
                    acc = _mm256_fmadd_ps(s3, c3, acc);
                    if (fuse_silu) {
                        acc = orion_silu256_ps(acc);
                    }
                    _mm256_storeu_ps(x_seq + i1, acc);
                }
                for (; i1 + 3 < ir; i1 += 4) {
                    const float * sa = s_seq + i1 * s_stride_f;
                    const float * ca = c_seq + i1 * 4;
                    __m128 s0 = _mm_loadu_ps(sa + 0 * s_stride_f), s1 = _mm_loadu_ps(sa + 1 * s_stride_f);
                    __m128 s2 = _mm_loadu_ps(sa + 2 * s_stride_f), s3 = _mm_loadu_ps(sa + 3 * s_stride_f);
                    __m128 c0 = _mm_loadu_ps(ca + 0 * 4),          c1 = _mm_loadu_ps(ca + 1 * 4);
                    __m128 c2 = _mm_loadu_ps(ca + 2 * 4),          c3 = _mm_loadu_ps(ca + 3 * 4);
                    _MM_TRANSPOSE4_PS(s0, s1, s2, s3);
                    _MM_TRANSPOSE4_PS(c0, c1, c2, c3);
                    __m128 acc = _mm_mul_ps(s0, c0);
                    acc = orion_fmadd_ps(s1, c1, acc);
                    acc = orion_fmadd_ps(s2, c2, acc);
                    acc = orion_fmadd_ps(s3, c3, acc);
                    if (fuse_silu) {
                        acc = orion_silu_ps(acc);
                    }
                    _mm_storeu_ps(x_seq + i1, acc);
                }
            } else {
                // AVX2 prefill sliding-window path: 8 groups x 8 channels (CONV_BC=64 x CONV_BT=32 = 8 KiB tile in 48 KiB L1D)
                static constexpr int64_t CONV_BC = 64;
                static constexpr int64_t CONV_BT = 32;
                for (; i1 + CONV_BC <= ir; i1 += CONV_BC) {
                    alignas(32) float wg_buf[8][4][8];
                    alignas(32) float hg_buf[8][3][8];
                    for (int g = 0; g < 8; ++g) {
                        const int64_t ch = i1 + g * 8;
                        const float * sr0 = s_seq + (ch + 0) * s_stride_f;
                        const float * sr1 = s_seq + (ch + 1) * s_stride_f;
                        const float * sr2 = s_seq + (ch + 2) * s_stride_f;
                        const float * sr3 = s_seq + (ch + 3) * s_stride_f;
                        const float * sr4 = s_seq + (ch + 4) * s_stride_f;
                        const float * sr5 = s_seq + (ch + 5) * s_stride_f;
                        const float * sr6 = s_seq + (ch + 6) * s_stride_f;
                        const float * sr7 = s_seq + (ch + 7) * s_stride_f;
                        const float * ca  = c_seq + ch * 4;
                        __m256 w0 = orion_load_2x128_ps(ca +  0, ca + 16);
                        __m256 w1 = orion_load_2x128_ps(ca +  4, ca + 20);
                        __m256 w2 = orion_load_2x128_ps(ca +  8, ca + 24);
                        __m256 w3 = orion_load_2x128_ps(ca + 12, ca + 28);
                        orion_transpose4x4_256_ps(w0, w1, w2, w3);
                        _mm256_store_ps(wg_buf[g][0], w0);
                        _mm256_store_ps(wg_buf[g][1], w1);
                        _mm256_store_ps(wg_buf[g][2], w2);
                        _mm256_store_ps(wg_buf[g][3], w3);

                        __m256 h0 = orion_load_2x128_ps(sr0, sr4);
                        __m256 h1 = orion_load_2x128_ps(sr1, sr5);
                        __m256 h2 = orion_load_2x128_ps(sr2, sr6);
                        __m256 h3_u = orion_load_2x128_ps(sr3, sr7);
                        orion_transpose4x4_256_ps(h0, h1, h2, h3_u);
                        _mm256_store_ps(hg_buf[g][0], h0);
                        _mm256_store_ps(hg_buf[g][1], h1);
                        _mm256_store_ps(hg_buf[g][2], h2);
                    }
                    alignas(64) float tile[CONV_BT][CONV_BC];
                    for (int64_t t0 = 0; t0 < n_t; t0 += CONV_BT) {
                        const int64_t nt_blk = std::min(CONV_BT, n_t - t0);
                        for (int g = 0; g < 8; ++g) {
                            const int64_t ch = i1 + g * 8;
                            const float * sr0 = s_seq + (ch + 0) * s_stride_f + 3 + t0;
                            const float * sr1 = s_seq + (ch + 1) * s_stride_f + 3 + t0;
                            const float * sr2 = s_seq + (ch + 2) * s_stride_f + 3 + t0;
                            const float * sr3 = s_seq + (ch + 3) * s_stride_f + 3 + t0;
                            const float * sr4 = s_seq + (ch + 4) * s_stride_f + 3 + t0;
                            const float * sr5 = s_seq + (ch + 5) * s_stride_f + 3 + t0;
                            const float * sr6 = s_seq + (ch + 6) * s_stride_f + 3 + t0;
                            const float * sr7 = s_seq + (ch + 7) * s_stride_f + 3 + t0;
                            const __m256 w0 = _mm256_load_ps(wg_buf[g][0]);
                            const __m256 w1 = _mm256_load_ps(wg_buf[g][1]);
                            const __m256 w2 = _mm256_load_ps(wg_buf[g][2]);
                            const __m256 w3 = _mm256_load_ps(wg_buf[g][3]);
                            __m256 h0 = _mm256_load_ps(hg_buf[g][0]);
                            __m256 h1 = _mm256_load_ps(hg_buf[g][1]);
                            __m256 h2 = _mm256_load_ps(hg_buf[g][2]);
                            int64_t tt = 0;
                            for (; tt + 3 < nt_blk; tt += 4) {
                                __m256 x0 = orion_load_2x128_ps(sr0 + tt, sr4 + tt);
                                __m256 x1 = orion_load_2x128_ps(sr1 + tt, sr5 + tt);
                                __m256 x2 = orion_load_2x128_ps(sr2 + tt, sr6 + tt);
                                __m256 x3 = orion_load_2x128_ps(sr3 + tt, sr7 + tt);
                                orion_transpose4x4_256_ps(x0, x1, x2, x3);
                                __m256 a0 = _mm256_mul_ps(h0, w0), a1 = _mm256_mul_ps(h1, w0);
                                __m256 a2 = _mm256_mul_ps(h2, w0), a3 = _mm256_mul_ps(x0, w0);
                                a0 = _mm256_fmadd_ps(h1, w1, a0); a1 = _mm256_fmadd_ps(h2, w1, a1);
                                a2 = _mm256_fmadd_ps(x0, w1, a2); a3 = _mm256_fmadd_ps(x1, w1, a3);
                                a0 = _mm256_fmadd_ps(h2, w2, a0); a1 = _mm256_fmadd_ps(x0, w2, a1);
                                a2 = _mm256_fmadd_ps(x1, w2, a2); a3 = _mm256_fmadd_ps(x2, w2, a3);
                                a0 = _mm256_fmadd_ps(x0, w3, a0); a1 = _mm256_fmadd_ps(x1, w3, a1);
                                a2 = _mm256_fmadd_ps(x2, w3, a2); a3 = _mm256_fmadd_ps(x3, w3, a3);
                                if (fuse_silu) {
                                    a0 = orion_silu256_ps(a0); a1 = orion_silu256_ps(a1);
                                    a2 = orion_silu256_ps(a2); a3 = orion_silu256_ps(a3);
                                }
                                _mm256_store_ps(&tile[tt + 0][g * 8], a0);
                                _mm256_store_ps(&tile[tt + 1][g * 8], a1);
                                _mm256_store_ps(&tile[tt + 2][g * 8], a2);
                                _mm256_store_ps(&tile[tt + 3][g * 8], a3);
                                h0 = x1; h1 = x2; h2 = x3;
                            }
                            for (; tt < nt_blk; ++tt) {
                                const __m256 xt = _mm256_set_ps(
                                    sr7[tt], sr6[tt], sr5[tt], sr4[tt],
                                    sr3[tt], sr2[tt], sr1[tt], sr0[tt]);
                                __m256 acc = _mm256_mul_ps(h0, w0);
                                acc = _mm256_fmadd_ps(h1, w1, acc);
                                acc = _mm256_fmadd_ps(h2, w2, acc);
                                acc = _mm256_fmadd_ps(xt, w3, acc);
                                if (fuse_silu) acc = orion_silu256_ps(acc);
                                _mm256_store_ps(&tile[tt][g * 8], acc);
                                h0 = h1; h1 = h2; h2 = xt;
                            }
                            _mm256_store_ps(hg_buf[g][0], h0);
                            _mm256_store_ps(hg_buf[g][1], h1);
                            _mm256_store_ps(hg_buf[g][2], h2);
                        }
                        for (int64_t tt = 0; tt < nt_blk; ++tt) {
                            std::memcpy(x_seq + (size_t) (t0 + tt) * d_stride_f + i1,
                                        tile[tt], CONV_BC * sizeof(float));
                        }
                    }
                }
                for (; i1 + 7 < ir; i1 += 8) {
                    const float * sr0 = s_seq + (i1 + 0) * s_stride_f;
                    const float * sr1 = s_seq + (i1 + 1) * s_stride_f;
                    const float * sr2 = s_seq + (i1 + 2) * s_stride_f;
                    const float * sr3 = s_seq + (i1 + 3) * s_stride_f;
                    const float * sr4 = s_seq + (i1 + 4) * s_stride_f;
                    const float * sr5 = s_seq + (i1 + 5) * s_stride_f;
                    const float * sr6 = s_seq + (i1 + 6) * s_stride_f;
                    const float * sr7 = s_seq + (i1 + 7) * s_stride_f;
                    const float * ca  = c_seq + i1 * 4;

                    __m256 w0 = orion_load_2x128_ps(ca +  0, ca + 16);
                    __m256 w1 = orion_load_2x128_ps(ca +  4, ca + 20);
                    __m256 w2 = orion_load_2x128_ps(ca +  8, ca + 24);
                    __m256 w3 = orion_load_2x128_ps(ca + 12, ca + 28);
                    orion_transpose4x4_256_ps(w0, w1, w2, w3);

                    __m256 h0 = orion_load_2x128_ps(sr0, sr4);
                    __m256 h1 = orion_load_2x128_ps(sr1, sr5);
                    __m256 h2 = orion_load_2x128_ps(sr2, sr6);
                    __m256 h3_unused = orion_load_2x128_ps(sr3, sr7);
                    orion_transpose4x4_256_ps(h0, h1, h2, h3_unused);

                    int64_t t = 0;
                    for (; t + 3 < n_t; t += 4) {
                        __m256 x0 = orion_load_2x128_ps(sr0 + 3 + t, sr4 + 3 + t);
                        __m256 x1 = orion_load_2x128_ps(sr1 + 3 + t, sr5 + 3 + t);
                        __m256 x2 = orion_load_2x128_ps(sr2 + 3 + t, sr6 + 3 + t);
                        __m256 x3 = orion_load_2x128_ps(sr3 + 3 + t, sr7 + 3 + t);
                        orion_transpose4x4_256_ps(x0, x1, x2, x3);

                        __m256 a0 = _mm256_mul_ps(h0, w0);
                        __m256 a1 = _mm256_mul_ps(h1, w0);
                        __m256 a2 = _mm256_mul_ps(h2, w0);
                        __m256 a3 = _mm256_mul_ps(x0, w0);

                        a0 = _mm256_fmadd_ps(h1, w1, a0); a1 = _mm256_fmadd_ps(h2, w1, a1);
                        a2 = _mm256_fmadd_ps(x0, w1, a2); a3 = _mm256_fmadd_ps(x1, w1, a3);

                        a0 = _mm256_fmadd_ps(h2, w2, a0); a1 = _mm256_fmadd_ps(x0, w2, a1);
                        a2 = _mm256_fmadd_ps(x1, w2, a2); a3 = _mm256_fmadd_ps(x2, w2, a3);

                        a0 = _mm256_fmadd_ps(x0, w3, a0); a1 = _mm256_fmadd_ps(x1, w3, a1);
                        a2 = _mm256_fmadd_ps(x2, w3, a2); a3 = _mm256_fmadd_ps(x3, w3, a3);

                        if (fuse_silu) {
                            a0 = orion_silu256_ps(a0);
                            a1 = orion_silu256_ps(a1);
                            a2 = orion_silu256_ps(a2);
                            a3 = orion_silu256_ps(a3);
                        }
                        _mm256_storeu_ps(x_seq + (size_t) (t + 0) * d_stride_f + i1, a0);
                        _mm256_storeu_ps(x_seq + (size_t) (t + 1) * d_stride_f + i1, a1);
                        _mm256_storeu_ps(x_seq + (size_t) (t + 2) * d_stride_f + i1, a2);
                        _mm256_storeu_ps(x_seq + (size_t) (t + 3) * d_stride_f + i1, a3);

                        h0 = x1;
                        h1 = x2;
                        h2 = x3;
                    }
                    for (; t < n_t; ++t) {
                        const __m256 xt = _mm256_set_ps(
                            sr7[3 + t], sr6[3 + t], sr5[3 + t], sr4[3 + t],
                            sr3[3 + t], sr2[3 + t], sr1[3 + t], sr0[3 + t]);
                        __m256 acc = _mm256_mul_ps(h0, w0);
                        acc = _mm256_fmadd_ps(h1, w1, acc);
                        acc = _mm256_fmadd_ps(h2, w2, acc);
                        acc = _mm256_fmadd_ps(xt, w3, acc);
                        if (fuse_silu) {
                            acc = orion_silu256_ps(acc);
                        }
                        _mm256_storeu_ps(x_seq + (size_t) t * d_stride_f + i1, acc);
                        h0 = h1; h1 = h2; h2 = xt;
                    }
                }
                for (; i1 + 3 < ir; i1 += 4) {
                    const float * sr0 = s_seq + (i1 + 0) * s_stride_f;
                    const float * sr1 = s_seq + (i1 + 1) * s_stride_f;
                    const float * sr2 = s_seq + (i1 + 2) * s_stride_f;
                    const float * sr3 = s_seq + (i1 + 3) * s_stride_f;
                    const float * ca  = c_seq + i1 * 4;

                    __m128 w0 = _mm_loadu_ps(ca + 0 * 4), w1 = _mm_loadu_ps(ca + 1 * 4);
                    __m128 w2 = _mm_loadu_ps(ca + 2 * 4), w3 = _mm_loadu_ps(ca + 3 * 4);
                    _MM_TRANSPOSE4_PS(w0, w1, w2, w3);

                    __m128 h0 = _mm_loadu_ps(sr0), h1 = _mm_loadu_ps(sr1);
                    __m128 h2 = _mm_loadu_ps(sr2), h3_unused = _mm_loadu_ps(sr3);
                    _MM_TRANSPOSE4_PS(h0, h1, h2, h3_unused);

                    int64_t t = 0;
                    for (; t + 3 < n_t; t += 4) {
                        __m128 x0 = _mm_loadu_ps(sr0 + 3 + t);
                        __m128 x1 = _mm_loadu_ps(sr1 + 3 + t);
                        __m128 x2 = _mm_loadu_ps(sr2 + 3 + t);
                        __m128 x3 = _mm_loadu_ps(sr3 + 3 + t);
                        _MM_TRANSPOSE4_PS(x0, x1, x2, x3);

                        __m128 a0 = _mm_mul_ps(h0, w0);
                        __m128 a1 = _mm_mul_ps(h1, w0);
                        __m128 a2 = _mm_mul_ps(h2, w0);
                        __m128 a3 = _mm_mul_ps(x0, w0);

                        a0 = orion_fmadd_ps(h1, w1, a0); a1 = orion_fmadd_ps(h2, w1, a1);
                        a2 = orion_fmadd_ps(x0, w1, a2); a3 = orion_fmadd_ps(x1, w1, a3);

                        a0 = orion_fmadd_ps(h2, w2, a0); a1 = orion_fmadd_ps(x0, w2, a1);
                        a2 = orion_fmadd_ps(x1, w2, a2); a3 = orion_fmadd_ps(x2, w2, a3);

                        a0 = orion_fmadd_ps(x0, w3, a0); a1 = orion_fmadd_ps(x1, w3, a1);
                        a2 = orion_fmadd_ps(x2, w3, a2); a3 = orion_fmadd_ps(x3, w3, a3);

                        if (fuse_silu) {
                            a0 = orion_silu_ps(a0);
                            a1 = orion_silu_ps(a1);
                            a2 = orion_silu_ps(a2);
                            a3 = orion_silu_ps(a3);
                        }
                        _mm_storeu_ps(x_seq + (size_t) (t + 0) * d_stride_f + i1, a0);
                        _mm_storeu_ps(x_seq + (size_t) (t + 1) * d_stride_f + i1, a1);
                        _mm_storeu_ps(x_seq + (size_t) (t + 2) * d_stride_f + i1, a2);
                        _mm_storeu_ps(x_seq + (size_t) (t + 3) * d_stride_f + i1, a3);

                        h0 = x1;
                        h1 = x2;
                        h2 = x3;
                    }
                    for (; t < n_t; ++t) {
                        const __m128 xt = _mm_set_ps(sr3[3 + t], sr2[3 + t], sr1[3 + t], sr0[3 + t]);
                        __m128 acc = _mm_mul_ps(h0, w0);
                        acc = orion_fmadd_ps(h1, w1, acc);
                        acc = orion_fmadd_ps(h2, w2, acc);
                        acc = orion_fmadd_ps(xt, w3, acc);
                        if (fuse_silu) {
                            acc = orion_silu_ps(acc);
                        }
                        _mm_storeu_ps(x_seq + (size_t) t * d_stride_f + i1, acc);
                        h0 = h1; h1 = h2; h2 = xt;
                    }
                }
            }
            for (; i1 < ir; ++i1) {
                const float * sr = s_seq + i1 * s_stride_f;
                const float * cr = c_seq + i1 * c_stride_f;
                const float w0 = cr[0], w1 = cr[1], w2 = cr[2], w3 = cr[3];
                float h0 = sr[0], h1 = sr[1], h2 = sr[2];
                for (int64_t t = 0; t < n_t; ++t) {
                    const float cur = sr[3 + t];
                    float sumf = h0 * w0 + h1 * w1 + h2 * w2 + cur * w3;
                    if (fuse_silu) {
                        sumf = orion_silu_f32(sumf);
                    }
                    x_seq[(size_t) t * d_stride_f + i1] = sumf;
                    h0 = h1; h1 = h2; h2 = cur;
                }
            }
            continue;
        }
#elif WUKONG_GDN_ORION_SSE2
        if (fast_layout) {
            int64_t i1 = 0;
            if (n_t == 1) {
                // Decode fast path: 8 channels/iter (2 independent 4x4 transposes + FMA chains)
                for (; i1 + 7 < ir; i1 += 8) {
                    const float * sa = s_seq + i1 * s_stride_f;
                    const float * ca = c_seq + i1 * 4;
                    __m128 s0 = _mm_loadu_ps(sa + 0 * s_stride_f), s1 = _mm_loadu_ps(sa + 1 * s_stride_f);
                    __m128 s2 = _mm_loadu_ps(sa + 2 * s_stride_f), s3 = _mm_loadu_ps(sa + 3 * s_stride_f);
                    __m128 c0 = _mm_loadu_ps(ca + 0 * 4),          c1 = _mm_loadu_ps(ca + 1 * 4);
                    __m128 c2 = _mm_loadu_ps(ca + 2 * 4),          c3 = _mm_loadu_ps(ca + 3 * 4);
                    _MM_TRANSPOSE4_PS(s0, s1, s2, s3);
                    _MM_TRANSPOSE4_PS(c0, c1, c2, c3);

                    const float * sb = sa + 4 * s_stride_f;
                    const float * cb = ca + 4 * 4;
                    __m128 s4 = _mm_loadu_ps(sb + 0 * s_stride_f), s5 = _mm_loadu_ps(sb + 1 * s_stride_f);
                    __m128 s6 = _mm_loadu_ps(sb + 2 * s_stride_f), s7 = _mm_loadu_ps(sb + 3 * s_stride_f);
                    __m128 c4 = _mm_loadu_ps(cb + 0 * 4),          c5 = _mm_loadu_ps(cb + 1 * 4);
                    __m128 c6 = _mm_loadu_ps(cb + 2 * 4),          c7 = _mm_loadu_ps(cb + 3 * 4);
                    _MM_TRANSPOSE4_PS(s4, s5, s6, s7);
                    _MM_TRANSPOSE4_PS(c4, c5, c6, c7);

                    __m128 acc0 = _mm_mul_ps(s0, c0);
                    __m128 acc1 = _mm_mul_ps(s4, c4);
                    acc0 = orion_fmadd_ps(s1, c1, acc0); acc1 = orion_fmadd_ps(s5, c5, acc1);
                    acc0 = orion_fmadd_ps(s2, c2, acc0); acc1 = orion_fmadd_ps(s6, c6, acc1);
                    acc0 = orion_fmadd_ps(s3, c3, acc0); acc1 = orion_fmadd_ps(s7, c7, acc1);
                    if (fuse_silu) {
                        acc0 = orion_silu_ps(acc0);
                        acc1 = orion_silu_ps(acc1);
                    }
                    _mm_storeu_ps(x_seq + i1 + 0, acc0);
                    _mm_storeu_ps(x_seq + i1 + 4, acc1);
                }
                for (; i1 + 3 < ir; i1 += 4) {
                    const float * sa = s_seq + i1 * s_stride_f;
                    const float * ca = c_seq + i1 * 4;
                    __m128 s0 = _mm_loadu_ps(sa + 0 * s_stride_f), s1 = _mm_loadu_ps(sa + 1 * s_stride_f);
                    __m128 s2 = _mm_loadu_ps(sa + 2 * s_stride_f), s3 = _mm_loadu_ps(sa + 3 * s_stride_f);
                    __m128 c0 = _mm_loadu_ps(ca + 0 * 4),          c1 = _mm_loadu_ps(ca + 1 * 4);
                    __m128 c2 = _mm_loadu_ps(ca + 2 * 4),          c3 = _mm_loadu_ps(ca + 3 * 4);
                    _MM_TRANSPOSE4_PS(s0, s1, s2, s3);
                    _MM_TRANSPOSE4_PS(c0, c1, c2, c3);
                    __m128 acc = _mm_mul_ps(s0, c0);
                    acc = orion_fmadd_ps(s1, c1, acc);
                    acc = orion_fmadd_ps(s2, c2, acc);
                    acc = orion_fmadd_ps(s3, c3, acc);
                    if (fuse_silu) {
                        acc = orion_silu_ps(acc);
                    }
                    _mm_storeu_ps(x_seq + i1, acc);
                }
            } else {
                // Prefill sliding-window path with L1D 64-channel x 8-timestep burst staging
                // so strided power-of-2 dst writes (e.g. nr=8192 = 32 KiB) never thrash L1D sets.
                static constexpr int64_t CONV_BC = 64;
                static constexpr int64_t CONV_BT = 8;
                for (; i1 + CONV_BC <= ir; i1 += CONV_BC) {
                    __m128 wg[16][4];
                    __m128 hg[16][3];
                    for (int g = 0; g < 16; ++g) {
                        const int64_t ch = i1 + g * 4;
                        const float * sr0 = s_seq + (ch + 0) * s_stride_f;
                        const float * sr1 = s_seq + (ch + 1) * s_stride_f;
                        const float * sr2 = s_seq + (ch + 2) * s_stride_f;
                        const float * sr3 = s_seq + (ch + 3) * s_stride_f;
                        const float * ca  = c_seq + ch * 4;
                        __m128 w0 = _mm_loadu_ps(ca + 0 * 4), w1 = _mm_loadu_ps(ca + 1 * 4);
                        __m128 w2 = _mm_loadu_ps(ca + 2 * 4), w3 = _mm_loadu_ps(ca + 3 * 4);
                        _MM_TRANSPOSE4_PS(w0, w1, w2, w3);
                        wg[g][0] = w0; wg[g][1] = w1; wg[g][2] = w2; wg[g][3] = w3;

                        __m128 h0 = _mm_loadu_ps(sr0), h1 = _mm_loadu_ps(sr1);
                        __m128 h2 = _mm_loadu_ps(sr2), h3_u = _mm_loadu_ps(sr3);
                        _MM_TRANSPOSE4_PS(h0, h1, h2, h3_u);
                        hg[g][0] = h0; hg[g][1] = h1; hg[g][2] = h2;
                    }
                    alignas(64) float tile[CONV_BT][CONV_BC];
                    for (int64_t t0 = 0; t0 < n_t; t0 += CONV_BT) {
                        const int64_t nt_blk = std::min(CONV_BT, n_t - t0);
                        for (int g = 0; g < 16; ++g) {
                            const int64_t ch = i1 + g * 4;
                            const float * sr0 = s_seq + (ch + 0) * s_stride_f + 3 + t0;
                            const float * sr1 = s_seq + (ch + 1) * s_stride_f + 3 + t0;
                            const float * sr2 = s_seq + (ch + 2) * s_stride_f + 3 + t0;
                            const float * sr3 = s_seq + (ch + 3) * s_stride_f + 3 + t0;
                            const __m128 w0 = wg[g][0], w1 = wg[g][1], w2 = wg[g][2], w3 = wg[g][3];
                            __m128 h0 = hg[g][0], h1 = hg[g][1], h2 = hg[g][2];
                            int64_t tt = 0;
                            for (; tt + 3 < nt_blk; tt += 4) {
                                __m128 x0 = _mm_loadu_ps(sr0 + tt), x1 = _mm_loadu_ps(sr1 + tt);
                                __m128 x2 = _mm_loadu_ps(sr2 + tt), x3 = _mm_loadu_ps(sr3 + tt);
                                _MM_TRANSPOSE4_PS(x0, x1, x2, x3);
                                __m128 a0 = _mm_mul_ps(h0, w0), a1 = _mm_mul_ps(h1, w0);
                                __m128 a2 = _mm_mul_ps(h2, w0), a3 = _mm_mul_ps(x0, w0);
                                a0 = orion_fmadd_ps(h1, w1, a0); a1 = orion_fmadd_ps(h2, w1, a1);
                                a2 = orion_fmadd_ps(x0, w1, a2); a3 = orion_fmadd_ps(x1, w1, a3);
                                a0 = orion_fmadd_ps(h2, w2, a0); a1 = orion_fmadd_ps(x0, w2, a1);
                                a2 = orion_fmadd_ps(x1, w2, a2); a3 = orion_fmadd_ps(x2, w2, a3);
                                a0 = orion_fmadd_ps(x0, w3, a0); a1 = orion_fmadd_ps(x1, w3, a1);
                                a2 = orion_fmadd_ps(x2, w3, a2); a3 = orion_fmadd_ps(x3, w3, a3);
                                if (fuse_silu) {
                                    a0 = orion_silu_ps(a0); a1 = orion_silu_ps(a1);
                                    a2 = orion_silu_ps(a2); a3 = orion_silu_ps(a3);
                                }
                                _mm_store_ps(&tile[tt + 0][g * 4], a0);
                                _mm_store_ps(&tile[tt + 1][g * 4], a1);
                                _mm_store_ps(&tile[tt + 2][g * 4], a2);
                                _mm_store_ps(&tile[tt + 3][g * 4], a3);
                                h0 = x1; h1 = x2; h2 = x3;
                            }
                            for (; tt < nt_blk; ++tt) {
                                const __m128 xt = _mm_set_ps(sr3[tt], sr2[tt], sr1[tt], sr0[tt]);
                                __m128 acc = _mm_mul_ps(h0, w0);
                                acc = orion_fmadd_ps(h1, w1, acc);
                                acc = orion_fmadd_ps(h2, w2, acc);
                                acc = orion_fmadd_ps(xt, w3, acc);
                                if (fuse_silu) acc = orion_silu_ps(acc);
                                _mm_store_ps(&tile[tt][g * 4], acc);
                                h0 = h1; h1 = h2; h2 = xt;
                            }
                            hg[g][0] = h0; hg[g][1] = h1; hg[g][2] = h2;
                        }
                        for (int64_t tt = 0; tt < nt_blk; ++tt) {
                            std::memcpy(x_seq + (size_t) (t0 + tt) * d_stride_f + i1,
                                        tile[tt], CONV_BC * sizeof(float));
                        }
                    }
                }
                for (; i1 + 3 < ir; i1 += 4) {
                    const float * sr0 = s_seq + (i1 + 0) * s_stride_f;
                    const float * sr1 = s_seq + (i1 + 1) * s_stride_f;
                    const float * sr2 = s_seq + (i1 + 2) * s_stride_f;
                    const float * sr3 = s_seq + (i1 + 3) * s_stride_f;
                    const float * ca  = c_seq + i1 * 4;

                    __m128 w0 = _mm_loadu_ps(ca + 0 * 4), w1 = _mm_loadu_ps(ca + 1 * 4);
                    __m128 w2 = _mm_loadu_ps(ca + 2 * 4), w3 = _mm_loadu_ps(ca + 3 * 4);
                    _MM_TRANSPOSE4_PS(w0, w1, w2, w3);

                    // Load initial 3-step history from columns [0, 1, 2] (ncs = 3 + n_t >= 4)
                    __m128 h0 = _mm_loadu_ps(sr0), h1 = _mm_loadu_ps(sr1);
                    __m128 h2 = _mm_loadu_ps(sr2), h3_unused = _mm_loadu_ps(sr3);
                    _MM_TRANSPOSE4_PS(h0, h1, h2, h3_unused);

                    int64_t t = 0;
                    for (; t + 3 < n_t; t += 4) {
                        __m128 x0 = _mm_loadu_ps(sr0 + 3 + t);
                        __m128 x1 = _mm_loadu_ps(sr1 + 3 + t);
                        __m128 x2 = _mm_loadu_ps(sr2 + 3 + t);
                        __m128 x3 = _mm_loadu_ps(sr3 + 3 + t);
                        _MM_TRANSPOSE4_PS(x0, x1, x2, x3);

                        __m128 a0 = _mm_mul_ps(h0, w0);
                        __m128 a1 = _mm_mul_ps(h1, w0);
                        __m128 a2 = _mm_mul_ps(h2, w0);
                        __m128 a3 = _mm_mul_ps(x0, w0);

                        a0 = orion_fmadd_ps(h1, w1, a0); a1 = orion_fmadd_ps(h2, w1, a1);
                        a2 = orion_fmadd_ps(x0, w1, a2); a3 = orion_fmadd_ps(x1, w1, a3);

                        a0 = orion_fmadd_ps(h2, w2, a0); a1 = orion_fmadd_ps(x0, w2, a1);
                        a2 = orion_fmadd_ps(x1, w2, a2); a3 = orion_fmadd_ps(x2, w2, a3);

                        a0 = orion_fmadd_ps(x0, w3, a0); a1 = orion_fmadd_ps(x1, w3, a1);
                        a2 = orion_fmadd_ps(x2, w3, a2); a3 = orion_fmadd_ps(x3, w3, a3);

                        if (fuse_silu) {
                            a0 = orion_silu_ps(a0);
                            a1 = orion_silu_ps(a1);
                            a2 = orion_silu_ps(a2);
                            a3 = orion_silu_ps(a3);
                        }
                        _mm_storeu_ps(x_seq + (size_t) (t + 0) * d_stride_f + i1, a0);
                        _mm_storeu_ps(x_seq + (size_t) (t + 1) * d_stride_f + i1, a1);
                        _mm_storeu_ps(x_seq + (size_t) (t + 2) * d_stride_f + i1, a2);
                        _mm_storeu_ps(x_seq + (size_t) (t + 3) * d_stride_f + i1, a3);

                        h0 = x1;
                        h1 = x2;
                        h2 = x3;
                    }
                    for (; t < n_t; ++t) {
                        const __m128 xt = _mm_set_ps(sr3[3 + t], sr2[3 + t], sr1[3 + t], sr0[3 + t]);
                        __m128 acc = _mm_mul_ps(h0, w0);
                        acc = orion_fmadd_ps(h1, w1, acc);
                        acc = orion_fmadd_ps(h2, w2, acc);
                        acc = orion_fmadd_ps(xt, w3, acc);
                        if (fuse_silu) {
                            acc = orion_silu_ps(acc);
                        }
                        _mm_storeu_ps(x_seq + (size_t) t * d_stride_f + i1, acc);
                        h0 = h1; h1 = h2; h2 = xt;
                    }
                }
            }
            for (; i1 < ir; ++i1) {
                const float * sr = s_seq + i1 * s_stride_f;
                const float * cr = c_seq + i1 * c_stride_f;
                const float w0 = cr[0], w1 = cr[1], w2 = cr[2], w3 = cr[3];
                float h0 = sr[0], h1 = sr[1], h2 = sr[2];
                for (int64_t t = 0; t < n_t; ++t) {
                    const float cur = sr[3 + t];
                    float sumf = h0 * w0 + h1 * w1 + h2 * w2 + cur * w3;
                    if (fuse_silu) {
                        sumf = orion_silu_f32(sumf);
                    }
                    x_seq[(size_t) t * d_stride_f + i1] = sumf;
                    h0 = h1; h1 = h2; h2 = cur;
                }
            }
            continue;
        }
#endif
        // Generic stride fallback
        (void) ncs;
        for (int64_t i2 = 0; i2 < n_t; ++i2) {
            const float * s = s_seq + (size_t) i2 * (nb00 / sizeof(float));
            float *       x = (float *) ((char *) x_seq + (size_t) i2 * nb1);
            for (int64_t i1 = 0; i1 < ir; ++i1) {
                const float * sr = (const float *) ((const char *) s     + (size_t) i1 * nb01);
                const float * cr = (const float *) ((const char *) c_seq + (size_t) i1 * nb11);
                float sumf = 0.0f;
                for (int64_t i0 = 0; i0 < 4; ++i0) {
                    sumf += sr[i0] * cr[i0];
                }
                if (fuse_silu) {
                    sumf = orion_silu_f32(sumf);
                }
                *(float *) ((char *) x + (size_t) i1 * nb0) = sumf;
            }
        }
    }
}

void wukong_ssm_conv_orion_tensor(
        const struct ggml_compute_params * params,
        struct ggml_tensor *               dst,
        bool                               fuse_silu) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nc  = src1->ne[0];
    const int64_t ncs = src0->ne[0];
    const int64_t nr  = src0->ne[1];
    const int64_t n_t = dst->ne[1];
    const int64_t n_s = dst->ne[2];

    GGML_ASSERT(nc == 4);
    GGML_ASSERT(dst->ne[0] == nr);

    const int64_t dr  = (nr + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = std::min(ir0 + dr, nr);

    wukong_ssm_conv_orion_f32(
        (const float *) src0->data, src0->nb[0], src0->nb[1], src0->nb[2],
        (const float *) src1->data, src1->nb[1],
        (float *) dst->data, dst->nb[0], dst->nb[1], dst->nb[2],
        ncs, nr, n_t, n_s, ir0, ir1, fuse_silu);
}

void wukong_gdn_orion_f32_strided(
        const struct wukong_gdn_orion_params * p,
        const float *                          q,
        size_t                                 nbq1,
        size_t                                 nbq2,
        size_t                                 nbq3,
        const float *                          k,
        size_t                                 nbk1,
        size_t                                 nbk2,
        size_t                                 nbk3,
        const float *                          v,
        size_t                                 nbv1,
        size_t                                 nbv2,
        size_t                                 nbv3,
        const float *                          g,
        size_t                                 nbg1,
        size_t                                 nbg2,
        size_t                                 nbg3,
        const float *                          beta,
        size_t                                 nbb1,
        size_t                                 nbb2,
        size_t                                 nbb3,
        const float *                          dt_bias,
        const float *                          ssm_a,
        float *                                state_in,
        int64_t                                state_seq_stride_elems,
        float *                                state_out,
        const int32_t *                        rows,
        float *                                attn_out,
        int64_t                                ir0,
        int64_t                                ir1,
        float *                                scratch) {
    const int64_t S_v      = p->S_v;
    const int64_t H_k      = p->H_k;
    const int64_t H_v      = p->H_v;
    const int64_t n_tokens = p->n_tokens;
    const float   scale    = (p->scale > 0.0f) ? p->scale : (1.0f / sqrtf((float) S_v));

    const size_t nbq1_f = nbq1 / sizeof(float), nbq2_f = nbq2 / sizeof(float), nbq3_f = nbq3 / sizeof(float);
    const size_t nbk1_f = nbk1 / sizeof(float), nbk2_f = nbk2 / sizeof(float), nbk3_f = nbk3 / sizeof(float);
    const size_t nbv1_f = nbv1 / sizeof(float), nbv2_f = nbv2 / sizeof(float), nbv3_f = nbv3 / sizeof(float);
    const size_t nbg1_f = nbg1 / sizeof(float), nbg2_f = nbg2 / sizeof(float), nbg3_f = nbg3 / sizeof(float);
    const size_t nbb1_f = nbb1 / sizeof(float), nbb2_f = nbb2 / sizeof(float), nbb3_f = nbb3 / sizeof(float);

    const bool use_decode_only = (n_tokens == 1 || p->chunk_size < 0);
    const int  C = use_decode_only ? 1 : resolve_chunk_size(p->chunk_size, n_tokens);
    float * ws = use_decode_only
        ? nullptr
        : get_orion_scratch(scratch, wukong_gdn_orion_scratch_floats(S_v, C));

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t iv1 = ir % H_v;
        const int64_t iv3 = ir / H_v;

        const int64_t iq1 = iv1 % H_k;
        const int64_t ik1 = iv1 % H_k;
        const int64_t state_row = rows ? (int64_t) rows[iv3] : iv3;

        float *       s_in_mut = state_in + state_row * state_seq_stride_elems + iv1 * S_v * S_v;
        float *       s_dst    = p->inplace ? s_in_mut : (state_out + (iv3 * H_v + iv1) * S_v * S_v);

        const float * q_head = q    + iv3 * nbq3_f + iq1 * nbq1_f;
        const float * k_head = k    + iv3 * nbk3_f + ik1 * nbk1_f;
        const float * v_head = v    + iv3 * nbv3_f + iv1 * nbv1_f;
        const float * g_head = g    + iv3 * nbg3_f + iv1 * nbg1_f;
        const float * b_head = beta + iv3 * nbb3_f + iv1 * nbb1_f;

        float * attn_head = attn_out + (iv3 * n_tokens * H_v + iv1) * S_v;
        const float dt_b = p->use_raw_gates ? dt_bias[iv1] : 0.0f;
        const float a_v  = p->use_raw_gates ? ssm_a[iv1]   : 1.0f;

        if (use_decode_only) {
            for (int64_t t = 0; t < n_tokens; ++t) {
                const float rb = b_head[t * nbb2_f];
                const float rg = g_head[t * nbg2_f];
                const float beta_val = p->use_raw_gates ? orion_sigmoid_f32(rb) : rb;
                const float g_val    = p->use_raw_gates ? (orion_softplus_f32(rg + dt_b) * a_v) : rg;
                const float g_exp    = expf(g_val);
                const float * step_s_in = (t == 0) ? s_in_mut : s_dst;

                gdn_decode_step_f32(
                    q_head + t * nbq2_f,
                    k_head + t * nbk2_f,
                    v_head + t * nbv2_f,
                    g_exp,
                    beta_val,
                    scale,
                    step_s_in,
                    s_dst,
                    attn_head + t * (S_v * H_v),
                    S_v);
            }
        } else {
            gdn_chunkwise_wy_head<false>(
                S_v, H_v, n_tokens, C,
                p->use_raw_gates, dt_b, a_v, scale,
                q_head, nbq2_f,
                k_head, nbk2_f,
                v_head, nbv2_f,
                g_head, nbg2_f,
                b_head, nbb2_f,
                s_in_mut, s_dst,
                attn_head, ws);
        }
    }
}

void wukong_gdn_orion_f32(
        const struct wukong_gdn_orion_params * p,
        const float *                          q,
        const float *                          k,
        const float *                          v,
        const float *                          g,
        const float *                          beta,
        const float *                          dt_bias,
        const float *                          ssm_a,
        float *                                state_in,
        float *                                state_out,
        const int32_t *                        rows,
        float *                                attn_out,
        float *                                scratch) {
    const int64_t S_v      = p->S_v;
    const int64_t H_k      = p->H_k;
    const int64_t H_v      = p->H_v;
    const int64_t n_tokens = p->n_tokens;
    const int64_t n_seqs   = p->n_seqs;

    const size_t nbq1 = (size_t) S_v * sizeof(float);
    const size_t nbq2 = nbq1 * (size_t) H_k;
    const size_t nbq3 = nbq2 * (size_t) n_tokens;

    const size_t nbv1 = (size_t) S_v * sizeof(float);
    const size_t nbv2 = nbv1 * (size_t) H_v;
    const size_t nbv3 = nbv2 * (size_t) n_tokens;

    const size_t nbg1 = sizeof(float);
    const size_t nbg2 = nbg1 * (size_t) H_v;
    const size_t nbg3 = nbg2 * (size_t) n_tokens;

    wukong_gdn_orion_f32_strided(
        p,
        q, nbq1, nbq2, nbq3,
        k, nbq1, nbq2, nbq3,
        v, nbv1, nbv2, nbv3,
        g, nbg1, nbg2, nbg3,
        beta, nbg1, nbg2, nbg3,
        dt_bias, ssm_a,
        state_in, S_v * S_v * H_v, state_out,
        rows, attn_out,
        0, H_v * n_seqs, scratch);
}

void wukong_gdn_orion_f16_state(
        const struct wukong_gdn_orion_params * p,
        const float *                          q,
        const float *                          k,
        const float *                          v,
        const float *                          g,
        const float *                          beta,
        const float *                          dt_bias,
        const float *                          ssm_a,
        ggml_fp16_t *                          state_in,
        ggml_fp16_t *                          state_out,
        const int32_t *                        rows,
        float *                                attn_out,
        int64_t                                ir0,
        int64_t                                ir1,
        float *                                scratch) {
    const int64_t S_v      = p->S_v;
    const int64_t H_k      = p->H_k;
    const int64_t H_v      = p->H_v;
    const int64_t n_tokens = p->n_tokens;
    const float   scale    = (p->scale > 0.0f) ? p->scale : (1.0f / sqrtf((float) S_v));

    const size_t nbq1_f = (size_t) S_v, nbq2_f = nbq1_f * (size_t) H_k, nbq3_f = nbq2_f * (size_t) n_tokens;
    const size_t nbv1_f = (size_t) S_v, nbv2_f = nbv1_f * (size_t) H_v, nbv3_f = nbv2_f * (size_t) n_tokens;
    const size_t nbg1_f = 1,            nbg2_f = (size_t) H_v,           nbg3_f = nbg2_f * (size_t) n_tokens;

    const bool use_decode_only = (n_tokens == 1 || p->chunk_size < 0);
    const int  C = use_decode_only ? 1 : resolve_chunk_size(p->chunk_size, n_tokens);
    const size_t need = use_decode_only
        ? (size_t) ORION_L1D_TILE_ROWS * (size_t) S_v
        : wukong_gdn_orion_scratch_floats(S_v, C);
    float * ws = get_orion_scratch(scratch, need);

    const int64_t state_seq_stride_elems = S_v * S_v * H_v;

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t iv1 = ir % H_v;
        const int64_t iv3 = ir / H_v;
        const int64_t iq1 = iv1 % H_k;
        const int64_t ik1 = iv1 % H_k;
        const int64_t state_row = rows ? (int64_t) rows[iv3] : iv3;

        ggml_fp16_t * s_in_mut = state_in + state_row * state_seq_stride_elems + iv1 * S_v * S_v;
        ggml_fp16_t * s_dst    = p->inplace ? s_in_mut : (state_out + (iv3 * H_v + iv1) * S_v * S_v);

        const float * q_head = q    + iv3 * nbq3_f + iq1 * nbq1_f;
        const float * k_head = k    + iv3 * nbq3_f + ik1 * nbq1_f;
        const float * v_head = v    + iv3 * nbv3_f + iv1 * nbv1_f;
        const float * g_head = g    + iv3 * nbg3_f + iv1 * nbg1_f;
        const float * b_head = beta + iv3 * nbg3_f + iv1 * nbg1_f;

        float * attn_head = attn_out + (iv3 * n_tokens * H_v + iv1) * S_v;
        const float dt_b = p->use_raw_gates ? dt_bias[iv1] : 0.0f;
        const float a_v  = p->use_raw_gates ? ssm_a[iv1]   : 1.0f;

        if (use_decode_only) {
            for (int64_t t = 0; t < n_tokens; ++t) {
                const float rb = b_head[t * nbg2_f];
                const float rg = g_head[t * nbg2_f];
                const float beta_val = p->use_raw_gates ? orion_sigmoid_f32(rb) : rb;
                const float g_val    = p->use_raw_gates ? (orion_softplus_f32(rg + dt_b) * a_v) : rg;
                const float g_exp    = expf(g_val);
                const ggml_fp16_t * step_s_in = (t == 0) ? s_in_mut : s_dst;

                gdn_decode_step_f16_state(
                    q_head + t * nbq2_f,
                    k_head + t * nbq2_f,
                    v_head + t * nbv2_f,
                    g_exp,
                    beta_val,
                    scale,
                    step_s_in,
                    s_dst,
                    attn_head + t * (S_v * H_v),
                    S_v,
                    ws);
            }
        } else {
            gdn_chunkwise_wy_head<true>(
                S_v, H_v, n_tokens, C,
                p->use_raw_gates, dt_b, a_v, scale,
                q_head, nbq2_f,
                k_head, nbq2_f,
                v_head, nbv2_f,
                g_head, nbg2_f,
                b_head, nbg2_f,
                s_in_mut, s_dst,
                attn_head, ws);
        }
    }
}

bool wukong_gdn_orion_compute_one_chunk(
        const struct ggml_compute_params * params,
        struct ggml_tensor *               dst,
        int64_t                            ir0,
        int64_t                            ir1,
        int                                chunk_size_override) {
    const struct ggml_tensor * src_q     = dst->src[0];
    const struct ggml_tensor * src_k     = dst->src[1];
    const struct ggml_tensor * src_v     = dst->src[2];
    const struct ggml_tensor * src_g     = dst->src[3];
    const struct ggml_tensor * src_beta  = dst->src[4];
    const struct ggml_tensor * src_state = dst->src[5];

    if (!src_q || !src_k || !src_v || !src_g || !src_beta || !src_state) {
        return false;
    }

    const int64_t S_v      = src_v->ne[0];
    const int64_t H_v      = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];
    const int64_t H_k      = src_k->ne[1];
    const bool    kda      = (src_g->ne[0] == S_v);

    const int32_t K      = ggml_get_op_params_i32(dst, 0);
    const int32_t n_pend = ggml_get_op_params_i32(dst, 1);
    const int32_t flags  = ggml_get_op_params_i32(dst, 3);
    const bool    replay = (n_pend > 0 && dst->src[6] != nullptr);

    if (params->use_ref || kda || K != 1 || replay) {
        return false;
    }
    if (src_q->ne[1] != H_k || src_q->ne[3] != n_seqs || src_k->ne[3] != n_seqs) {
        return false;
    }

    const bool use_rows      = (flags & GGML_GDN_FLAG_ROWS) != 0 && dst->src[6] != nullptr;
    const bool use_raw_gates = (flags & GGML_GDN_FLAG_RAW_GATES) != 0 && dst->src[10] != nullptr && dst->src[11] != nullptr;
    const bool use_inplace   = (flags & GGML_GDN_FLAG_INPLACE) != 0;

    const int32_t * rows_ptr = use_rows      ? (const int32_t *) dst->src[6]->data  : nullptr;
    const float *   dt_bias  = use_raw_gates ? (const float *)   dst->src[10]->data : nullptr;
    const float *   ssm_a    = use_raw_gates ? (const float *)   dst->src[11]->data : nullptr;

    const int64_t attn_score_elems = S_v * H_v * n_tokens * n_seqs;
    float * attn_out_base  = (float *) dst->data;
    float * state_out_base = use_inplace ? nullptr : (attn_out_base + attn_score_elems);
    const int64_t state_seq_stride = (int64_t) (src_state->nb[3] / sizeof(float));

    struct wukong_gdn_orion_params op_p = {};
    op_p.S_v           = S_v;
    op_p.H_k           = H_k;
    op_p.H_v           = H_v;
    op_p.n_tokens      = n_tokens;
    op_p.n_seqs        = n_seqs;
    op_p.chunk_size    = chunk_size_override;
    op_p.use_raw_gates = use_raw_gates;
    op_p.inplace       = use_inplace;
    op_p.scale         = 0.0f;

    wukong_gdn_orion_f32_strided(
        &op_p,
        (const float *) src_q->data,    src_q->nb[1],    src_q->nb[2],    src_q->nb[3],
        (const float *) src_k->data,    src_k->nb[1],    src_k->nb[2],    src_k->nb[3],
        (const float *) src_v->data,    src_v->nb[1],    src_v->nb[2],    src_v->nb[3],
        (const float *) src_g->data,    src_g->nb[1],    src_g->nb[2],    src_g->nb[3],
        (const float *) src_beta->data, src_beta->nb[1], src_beta->nb[2], src_beta->nb[3],
        dt_bias, ssm_a,
        (float *) src_state->data, state_seq_stride, state_out_base,
        rows_ptr, attn_out_base,
        ir0, ir1, nullptr);

    return true;
}

} // extern "C"
