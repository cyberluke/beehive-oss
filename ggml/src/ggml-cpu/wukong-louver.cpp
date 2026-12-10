#include "wukong-louver.h"

#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "ggml-topology.h"

#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#    define _CRT_SECURE_NO_WARNINGS 1
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <unordered_map>

#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64) || defined(__i386__) || defined(_M_IX86)
#    if defined(__clang__) || !defined(_MSC_VER)
#        include <x86intrin.h>
#    else
#        include <intrin.h>
#    endif
#    define WUKONG_LOUVER_X86 1
#else
#    define WUKONG_LOUVER_X86 0
#endif

// ============================================================================
// Pure 128-bit SIMD Primitives (SSE2/SSE4.1/AVX1/F16C/FMA3/FMA4 ONLY)
// Zero AVX2 / BMI2 / AVX-512 / VNNI instructions!
// + 256-bit AVX2 + FMA3 + F16C path when __AVX2__ is active.
// MSVC x64 defines _M_AMD64 / _M_X64 without __SSE2__.
// ============================================================================

#if WUKONG_LOUVER_X86 && (defined(__SSE2__) || defined(_M_AMD64) || defined(_M_X64))
#    define WUKONG_LOUVER_SSE2 1
#else
#    define WUKONG_LOUVER_SSE2 0
#endif

#if WUKONG_LOUVER_X86 && defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#    define WUKONG_LOUVER_AVX2 1
#else
#    define WUKONG_LOUVER_AVX2 0
#endif

#if WUKONG_LOUVER_AVX2
#    define WL_ALIGN 32
#else
#    define WL_ALIGN 16
#endif

static inline float wl_fp16_to_fp32(ggml_fp16_t h) {
#if WUKONG_LOUVER_X86 && defined(__F16C__)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(uint16_t(h)))));
#else
    return GGML_FP16_TO_FP32(h);
#endif
}

#if WUKONG_LOUVER_SSE2
static inline __m128 wl_fmadd_ps(__m128 a, __m128 b, __m128 c) {
#if defined(__FMA4__)
    return _mm_macc_ps(a, b, c);
#elif defined(__FMA__)
    return _mm_fmadd_ps(a, b, c);
#else
    return _mm_add_ps(_mm_mul_ps(a, b), c);
#endif
}

static inline __m128 wl_fnmadd_ps(__m128 a, __m128 b, __m128 c) {
#if defined(__FMA4__)
    return _mm_nmacc_ps(a, b, c);
#elif defined(__FMA__)
    return _mm_fnmadd_ps(a, b, c);
#else
    return _mm_sub_ps(c, _mm_mul_ps(a, b));
#endif
}

static inline float wl_hsum_ps(__m128 v) {
    __m128 shuf = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1));
    __m128 sums = _mm_add_ps(v, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

static inline __m128 wl_load_fp16x4(const ggml_fp16_t * p) {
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
#endif // WUKONG_LOUVER_SSE2

#if WUKONG_LOUVER_AVX2
static inline float wl_hsum_ps_256(__m256 v) {
    const __m128 lo  = _mm256_castps256_ps128(v);
    const __m128 hi  = _mm256_extractf128_ps(v, 1);
    return wl_hsum_ps(_mm_add_ps(lo, hi));
}

static inline __m256 wl_load_fp16x8(const ggml_fp16_t * p) {
#if defined(__F16C__) || defined(_MSC_VER)
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) p));
#else
    return _mm256_set_ps(
        GGML_FP16_TO_FP32(p[7]), GGML_FP16_TO_FP32(p[6]),
        GGML_FP16_TO_FP32(p[5]), GGML_FP16_TO_FP32(p[4]),
        GGML_FP16_TO_FP32(p[3]), GGML_FP16_TO_FP32(p[2]),
        GGML_FP16_TO_FP32(p[1]), GGML_FP16_TO_FP32(p[0]));
#endif
}
#endif // WUKONG_LOUVER_AVX2

float wukong_louver_dot_f32(const float * a, const float * b, int dim) {
#if WUKONG_LOUVER_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 31 < dim; d += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d),      _mm256_loadu_ps(b + d),      acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8),  _mm256_loadu_ps(b + d + 8),  acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 16), _mm256_loadu_ps(b + d + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 24), _mm256_loadu_ps(b + d + 24), acc3);
    }
    for (; d + 7 < dim; d += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), acc0);
    }
    float sum = wl_hsum_ps_256(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
    for (; d < dim; ++d) {
        sum += a[d] * b[d];
    }
    return sum;
#elif WUKONG_LOUVER_SSE2
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    int d = 0;
    for (; d + 7 < dim; d += 8) {
        acc0 = wl_fmadd_ps(_mm_loadu_ps(a + d),     _mm_loadu_ps(b + d),     acc0);
        acc1 = wl_fmadd_ps(_mm_loadu_ps(a + d + 4), _mm_loadu_ps(b + d + 4), acc1);
    }
    for (; d + 3 < dim; d += 4) {
        acc0 = wl_fmadd_ps(_mm_loadu_ps(a + d), _mm_loadu_ps(b + d), acc0);
    }
    float sum = wl_hsum_ps(_mm_add_ps(acc0, acc1));
    for (; d < dim; ++d) {
        sum += a[d] * b[d];
    }
    return sum;
#else
    float sum = 0.0f;
    for (int d = 0; d < dim; ++d) {
        sum += a[d] * b[d];
    }
    return sum;
#endif
}

float wukong_louver_norm2_f32(const float * a, int dim) {
    return std::sqrt(std::max(0.0f, wukong_louver_dot_f32(a, a, dim)));
}

void wukong_louver_abs_f32(float * dst, const float * src, int dim) {
#if WUKONG_LOUVER_AVX2
    const __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    int d = 0;
    for (; d + 7 < dim; d += 8) {
        _mm256_storeu_ps(dst + d, _mm256_and_ps(_mm256_loadu_ps(src + d), sign_mask));
    }
    for (; d < dim; ++d) {
        dst[d] = std::fabs(src[d]);
    }
#elif WUKONG_LOUVER_SSE2
    const __m128 sign_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff));
    int d = 0;
    for (; d + 3 < dim; d += 4) {
        _mm_storeu_ps(dst + d, _mm_and_ps(_mm_loadu_ps(src + d), sign_mask));
    }
    for (; d < dim; ++d) {
        dst[d] = std::fabs(src[d]);
    }
#else
    for (int d = 0; d < dim; ++d) {
        dst[d] = std::fabs(src[d]);
    }
#endif
}

// Compute both <q, m> and <|q|, h> in a single pass over D elements.
static inline float wl_box_bound_f32(
        const float * q,
        const float * q_abs,
        const float * mid,
        const float * half,
        int dim) {
#if WUKONG_LOUVER_AVX2
    __m256 acc_m0 = _mm256_setzero_ps();
    __m256 acc_m1 = _mm256_setzero_ps();
    __m256 acc_h0 = _mm256_setzero_ps();
    __m256 acc_h1 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 15 < dim; d += 16) {
        acc_m0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d),          _mm256_loadu_ps(mid + d),      acc_m0);
        acc_h0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_abs + d),      _mm256_loadu_ps(half + d),     acc_h0);
        acc_m1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 8),      _mm256_loadu_ps(mid + d + 8),  acc_m1);
        acc_h1 = _mm256_fmadd_ps(_mm256_loadu_ps(q_abs + d + 8),  _mm256_loadu_ps(half + d + 8), acc_h1);
    }
    for (; d + 7 < dim; d += 8) {
        acc_m0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d),     _mm256_loadu_ps(mid + d),  acc_m0);
        acc_h0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_abs + d), _mm256_loadu_ps(half + d), acc_h0);
    }
    float sum = wl_hsum_ps_256(_mm256_add_ps(_mm256_add_ps(acc_m0, acc_m1), _mm256_add_ps(acc_h0, acc_h1)));
    for (; d < dim; ++d) {
        sum += q[d] * mid[d] + q_abs[d] * half[d];
    }
    return sum;
#elif WUKONG_LOUVER_SSE2
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    int d = 0;
    for (; d + 7 < dim; d += 8) {
        const __m128 q0  = _mm_loadu_ps(q + d);
        const __m128 qa0 = _mm_loadu_ps(q_abs + d);
        const __m128 m0  = _mm_loadu_ps(mid + d);
        const __m128 h0  = _mm_loadu_ps(half + d);
        acc0 = wl_fmadd_ps(q0,  m0, acc0);
        acc1 = wl_fmadd_ps(qa0, h0, acc1);

        const __m128 q1  = _mm_loadu_ps(q + d + 4);
        const __m128 qa1 = _mm_loadu_ps(q_abs + d + 4);
        const __m128 m1  = _mm_loadu_ps(mid + d + 4);
        const __m128 h1  = _mm_loadu_ps(half + d + 4);
        acc0 = wl_fmadd_ps(q1,  m1, acc0);
        acc1 = wl_fmadd_ps(qa1, h1, acc1);
    }
    for (; d + 3 < dim; d += 4) {
        acc0 = wl_fmadd_ps(_mm_loadu_ps(q + d),     _mm_loadu_ps(mid + d),  acc0);
        acc1 = wl_fmadd_ps(_mm_loadu_ps(q_abs + d), _mm_loadu_ps(half + d), acc1);
    }
    float sum = wl_hsum_ps(_mm_add_ps(acc0, acc1));
    for (; d < dim; ++d) {
        sum += q[d] * mid[d] + q_abs[d] * half[d];
    }
    return sum;
#else
    float sum = 0.0f;
    for (int d = 0; d < dim; ++d) {
        sum += q[d] * mid[d] + q_abs[d] * half[d];
    }
    return sum;
#endif
}

// Compute dot(a, b) for F16 keys
static inline float wl_dot_f32_f16(const float * q, const ggml_fp16_t * k, int dim) {
#if WUKONG_LOUVER_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 31 < dim; d += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d),      wl_load_fp16x8(k + d),      acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 8),  wl_load_fp16x8(k + d + 8),  acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 16), wl_load_fp16x8(k + d + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 24), wl_load_fp16x8(k + d + 24), acc3);
    }
    for (; d + 7 < dim; d += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d), wl_load_fp16x8(k + d), acc0);
    }
    float sum = wl_hsum_ps_256(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
    for (; d < dim; ++d) {
        sum += q[d] * wl_fp16_to_fp32(k[d]);
    }
    return sum;
#elif WUKONG_LOUVER_SSE2
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    int d = 0;
    for (; d + 7 < dim; d += 8) {
        acc0 = wl_fmadd_ps(_mm_loadu_ps(q + d),     wl_load_fp16x4(k + d),     acc0);
        acc1 = wl_fmadd_ps(_mm_loadu_ps(q + d + 4), wl_load_fp16x4(k + d + 4), acc1);
    }
    for (; d + 3 < dim; d += 4) {
        acc0 = wl_fmadd_ps(_mm_loadu_ps(q + d), wl_load_fp16x4(k + d), acc0);
    }
    float sum = wl_hsum_ps(_mm_add_ps(acc0, acc1));
    for (; d < dim; ++d) {
        sum += q[d] * wl_fp16_to_fp32(k[d]);
    }
    return sum;
#else
    float sum = 0.0f;
    for (int d = 0; d < dim; ++d) {
        sum += q[d] * GGML_FP16_TO_FP32(k[d]);
    }
    return sum;
#endif
}

static inline void wl_accum_v_f32(float * acc, const float * v, float w, int dim) {
#if WUKONG_LOUVER_AVX2
    const __m256 vw = _mm256_set1_ps(w);
    int d = 0;
    for (; d + 15 < dim; d += 16) {
        _mm256_storeu_ps(acc + d,     _mm256_fmadd_ps(vw, _mm256_loadu_ps(v + d),     _mm256_loadu_ps(acc + d)));
        _mm256_storeu_ps(acc + d + 8, _mm256_fmadd_ps(vw, _mm256_loadu_ps(v + d + 8), _mm256_loadu_ps(acc + d + 8)));
    }
    for (; d + 7 < dim; d += 8) {
        _mm256_storeu_ps(acc + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(v + d), _mm256_loadu_ps(acc + d)));
    }
    for (; d < dim; ++d) {
        acc[d] += w * v[d];
    }
#elif WUKONG_LOUVER_SSE2
    const __m128 vw = _mm_set1_ps(w);
    int d = 0;
    for (; d + 7 < dim; d += 8) {
        _mm_storeu_ps(acc + d,     wl_fmadd_ps(vw, _mm_loadu_ps(v + d),     _mm_loadu_ps(acc + d)));
        _mm_storeu_ps(acc + d + 4, wl_fmadd_ps(vw, _mm_loadu_ps(v + d + 4), _mm_loadu_ps(acc + d + 4)));
    }
    for (; d + 3 < dim; d += 4) {
        _mm_storeu_ps(acc + d, wl_fmadd_ps(vw, _mm_loadu_ps(v + d), _mm_loadu_ps(acc + d)));
    }
    for (; d < dim; ++d) {
        acc[d] += w * v[d];
    }
#else
    for (int d = 0; d < dim; ++d) {
        acc[d] += w * v[d];
    }
#endif
}

static inline void wl_accum_v_f16(float * acc, const ggml_fp16_t * v, float w, int dim) {
#if WUKONG_LOUVER_AVX2
    const __m256 vw = _mm256_set1_ps(w);
    int d = 0;
    for (; d + 15 < dim; d += 16) {
        _mm256_storeu_ps(acc + d,     _mm256_fmadd_ps(vw, wl_load_fp16x8(v + d),     _mm256_loadu_ps(acc + d)));
        _mm256_storeu_ps(acc + d + 8, _mm256_fmadd_ps(vw, wl_load_fp16x8(v + d + 8), _mm256_loadu_ps(acc + d + 8)));
    }
    for (; d + 7 < dim; d += 8) {
        _mm256_storeu_ps(acc + d, _mm256_fmadd_ps(vw, wl_load_fp16x8(v + d), _mm256_loadu_ps(acc + d)));
    }
    for (; d < dim; ++d) {
        acc[d] += w * wl_fp16_to_fp32(v[d]);
    }
#elif WUKONG_LOUVER_SSE2
    const __m128 vw = _mm_set1_ps(w);
    int d = 0;
    for (; d + 7 < dim; d += 8) {
        _mm_storeu_ps(acc + d,     wl_fmadd_ps(vw, wl_load_fp16x4(v + d),     _mm_loadu_ps(acc + d)));
        _mm_storeu_ps(acc + d + 4, wl_fmadd_ps(vw, wl_load_fp16x4(v + d + 4), _mm_loadu_ps(acc + d + 4)));
    }
    for (; d + 3 < dim; d += 4) {
        _mm_storeu_ps(acc + d, wl_fmadd_ps(vw, wl_load_fp16x4(v + d), _mm_loadu_ps(acc + d)));
    }
    for (; d < dim; ++d) {
        acc[d] += w * wl_fp16_to_fp32(v[d]);
    }
#else
    for (int d = 0; d < dim; ++d) {
        acc[d] += w * GGML_FP16_TO_FP32(v[d]);
    }
#endif
}

static inline void wl_rescale_acc_f32(float * acc, float scale, int dim) {
#if WUKONG_LOUVER_AVX2
    const __m256 vs = _mm256_set1_ps(scale);
    int d = 0;
    for (; d + 15 < dim; d += 16) {
        _mm256_storeu_ps(acc + d,     _mm256_mul_ps(_mm256_loadu_ps(acc + d),     vs));
        _mm256_storeu_ps(acc + d + 8, _mm256_mul_ps(_mm256_loadu_ps(acc + d + 8), vs));
    }
    for (; d + 7 < dim; d += 8) {
        _mm256_storeu_ps(acc + d, _mm256_mul_ps(_mm256_loadu_ps(acc + d), vs));
    }
    for (; d < dim; ++d) {
        acc[d] *= scale;
    }
#elif WUKONG_LOUVER_SSE2
    const __m128 vs = _mm_set1_ps(scale);
    int d = 0;
    for (; d + 7 < dim; d += 8) {
        _mm_storeu_ps(acc + d,     _mm_mul_ps(_mm_loadu_ps(acc + d),     vs));
        _mm_storeu_ps(acc + d + 4, _mm_mul_ps(_mm_loadu_ps(acc + d + 4), vs));
    }
    for (; d + 3 < dim; d += 4) {
        _mm_storeu_ps(acc + d, _mm_mul_ps(_mm_loadu_ps(acc + d), vs));
    }
    for (; d < dim; ++d) {
        acc[d] *= scale;
    }
#else
    for (int d = 0; d < dim; ++d) {
        acc[d] *= scale;
    }
#endif
}

// ============================================================================
// Hadamard Transform (D = 64, 128, 256, 512)
// Matches llama_kvarn_hadamard_* / kvarn_cpu_hadamard_head orthogonally.
// ============================================================================

void wukong_louver_hadamard_f32(float * dst, const float * src, int head_dim) {
    GGML_ASSERT(head_dim == 64 || head_dim == 128 || head_dim == 256 || head_dim == 512);
    alignas(WL_ALIGN) float buf[WUKONG_LOUVER_MAX_DIM];
    if (src != buf) {
        std::memcpy(buf, src, size_t(head_dim) * sizeof(float));
    }

#if WUKONG_LOUVER_AVX2
    const __m256 sign1 = _mm256_set_ps(-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f);
    const __m256 sign2 = _mm256_set_ps(-1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f);
    const __m256 sign4 = _mm256_set_ps(-1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f);

    // Stage 1 (stride 1), Stage 2 (stride 2), Stage 3 (stride 4) in 256-bit YMM registers
    for (int i = 0; i < head_dim; i += 8) {
        __m256 v = _mm256_load_ps(buf + i);
        // Stride 1 butterfly
        const __m256 even1 = _mm256_shuffle_ps(v, v, _MM_SHUFFLE(2, 2, 0, 0));
        const __m256 odd1  = _mm256_shuffle_ps(v, v, _MM_SHUFFLE(3, 3, 1, 1));
        v = _mm256_fmadd_ps(odd1, sign1, even1);
        // Stride 2 butterfly
        const __m256 lo2 = _mm256_shuffle_ps(v, v, _MM_SHUFFLE(1, 0, 1, 0));
        const __m256 hi2 = _mm256_shuffle_ps(v, v, _MM_SHUFFLE(3, 2, 3, 2));
        v = _mm256_fmadd_ps(hi2, sign2, lo2);
        // Stride 4 butterfly (cross 128-bit lanes)
        const __m256 lo4 = _mm256_permute2f128_ps(v, v, 0x00);
        const __m256 hi4 = _mm256_permute2f128_ps(v, v, 0x11);
        v = _mm256_fmadd_ps(hi4, sign4, lo4);
        _mm256_store_ps(buf + i, v);
    }

    const float inv_sqrt_d = 1.0f / std::sqrt(float(head_dim));
    const __m256 vs = _mm256_set1_ps(inv_sqrt_d);
    for (int stride = 8; stride < head_dim; stride <<= 1) {
        const int step = stride << 1;
        if (step == head_dim) {
            for (int k = 0; k < stride; k += 8) {
                const __m256 a = _mm256_load_ps(buf + k);
                const __m256 b = _mm256_load_ps(buf + stride + k);
                _mm256_storeu_ps(dst + k,          _mm256_mul_ps(_mm256_add_ps(a, b), vs));
                _mm256_storeu_ps(dst + stride + k, _mm256_mul_ps(_mm256_sub_ps(a, b), vs));
            }
        } else {
            for (int base = 0; base < head_dim; base += step) {
                for (int k = 0; k < stride; k += 8) {
                    const __m256 a = _mm256_load_ps(buf + base + k);
                    const __m256 b = _mm256_load_ps(buf + base + stride + k);
                    _mm256_store_ps(buf + base + k,          _mm256_add_ps(a, b));
                    _mm256_store_ps(buf + base + stride + k, _mm256_sub_ps(a, b));
                }
            }
        }
    }
#elif WUKONG_LOUVER_SSE2
    // Stage 1 (stride 1) and Stage 2 (stride 2) inside 128-bit XMM registers
    for (int i = 0; i < head_dim; i += 4) {
        __m128 v = _mm_load_ps(buf + i);
        // Stride 1 butterfly: (v0+v1, v0-v1, v2+v3, v2-v3)
        __m128 even1 = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 2, 0, 0));
        __m128 odd1  = _mm_shuffle_ps(v, v, _MM_SHUFFLE(3, 3, 1, 1));
        const __m128 sign1 = _mm_set_ps(-1.0f, 1.0f, -1.0f, 1.0f);
        v = wl_fmadd_ps(odd1, sign1, even1);
        // Stride 2 butterfly: (v0+v2, v1+v3, v0-v2, v1-v3)
        __m128 lo2 = _mm_movelh_ps(v, v);
        __m128 hi2 = _mm_movehl_ps(v, v);
        const __m128 sign2 = _mm_set_ps(-1.0f, -1.0f, 1.0f, 1.0f);
        v = wl_fmadd_ps(hi2, sign2, lo2);
        _mm_store_ps(buf + i, v);
    }

    // Remaining stages stride >= 4 use clean 128-bit vector butterflies
    for (int stride = 4; stride < head_dim; stride <<= 1) {
        const int step = stride << 1;
        for (int base = 0; base < head_dim; base += step) {
            for (int k = 0; k < stride; k += 4) {
                const __m128 a = _mm_load_ps(buf + base + k);
                const __m128 b = _mm_load_ps(buf + base + stride + k);
                _mm_store_ps(buf + base + k,          _mm_add_ps(a, b));
                _mm_store_ps(buf + base + stride + k, _mm_sub_ps(a, b));
            }
        }
    }

    const float inv_sqrt_d = 1.0f / std::sqrt(float(head_dim));
    const __m128 vs = _mm_set1_ps(inv_sqrt_d);
    for (int i = 0; i < head_dim; i += 4) {
        _mm_storeu_ps(dst + i, _mm_mul_ps(_mm_load_ps(buf + i), vs));
    }
#else
    for (int stride = 1; stride < head_dim; stride <<= 1) {
        const int step = stride << 1;
        for (int base = 0; base < head_dim; base += step) {
            for (int k = 0; k < stride; ++k) {
                const float a = buf[base + k];
                const float b = buf[base + stride + k];
                buf[base + k]          = a + b;
                buf[base + stride + k] = a - b;
            }
        }
    }
    const float inv_sqrt_d = 1.0f / std::sqrt(float(head_dim));
    for (int i = 0; i < head_dim; ++i) {
        dst[i] = buf[i] * inv_sqrt_d;
    }
#endif
}

// ============================================================================
// Quantization Format Decoders & Analytical Error Bounds (Q8_0, Q4_0, KVarN4)
// ============================================================================

struct wl_block_q8_0 {
    ggml_fp16_t d;
    int8_t      qs[32];
};
static_assert(sizeof(wl_block_q8_0) == 34, "wl_block_q8_0 size");

struct wl_block_q4_0 {
    ggml_fp16_t d;
    uint8_t     qs[16];
};
static_assert(sizeof(wl_block_q4_0) == 18, "wl_block_q4_0 size");

static void wl_dequant_q8_0_row(const void * src, float * dst, int dim) {
    const wl_block_q8_0 * blocks = (const wl_block_q8_0 *) src;
    const int nb = dim / 32;
    for (int b = 0; b < nb; ++b) {
        const float d = wl_fp16_to_fp32(blocks[b].d);
        const int8_t * qs = blocks[b].qs;
#if WUKONG_LOUVER_AVX2
        const __m256 vd = _mm256_set1_ps(d);
        const __m128i q01 = _mm_loadu_si128((const __m128i *) (qs));
        const __m128i q23 = _mm_loadu_si128((const __m128i *) (qs + 16));
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q01));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q01, 8)));
        const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q23));
        const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q23, 8)));
        _mm256_storeu_ps(dst + b * 32 + 0,  _mm256_mul_ps(f0, vd));
        _mm256_storeu_ps(dst + b * 32 + 8,  _mm256_mul_ps(f1, vd));
        _mm256_storeu_ps(dst + b * 32 + 16, _mm256_mul_ps(f2, vd));
        _mm256_storeu_ps(dst + b * 32 + 24, _mm256_mul_ps(f3, vd));
#elif WUKONG_LOUVER_SSE2
        const __m128 vd = _mm_set1_ps(d);
        for (int i = 0; i < 32; i += 8) {
            // Pure SSE2 signed 8->32 bit expansion (no SSE4.1 required if absent)
            const __m128i raw8 = _mm_loadl_epi64((const __m128i *) (qs + i));
            const __m128i sign8 = _mm_cmpgt_epi8(_mm_setzero_si128(), raw8);
            const __m128i lo16 = _mm_unpacklo_epi8(raw8, sign8);
            const __m128i s16  = _mm_cmpgt_epi16(_mm_setzero_si128(), lo16);
            const __m128i i0   = _mm_unpacklo_epi16(lo16, s16);
            const __m128i i1   = _mm_unpackhi_epi16(lo16, s16);
            _mm_storeu_ps(dst + b * 32 + i,     _mm_mul_ps(_mm_cvtepi32_ps(i0), vd));
            _mm_storeu_ps(dst + b * 32 + i + 4, _mm_mul_ps(_mm_cvtepi32_ps(i1), vd));
        }
#else
        for (int i = 0; i < 32; ++i) {
            dst[b * 32 + i] = d * float(qs[i]);
        }
#endif
    }
}

static float wl_dot_f32_q8_0(const float * q, const void * k_q8, int dim) {
    const wl_block_q8_0 * blocks = (const wl_block_q8_0 *) k_q8;
    const int nb = dim / 32;
#if WUKONG_LOUVER_AVX2
    __m256 total = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const float d = wl_fp16_to_fp32(blocks[b].d);
        const int8_t * qs = blocks[b].qs;
        const float * qb = q + b * 32;
        const __m128i q01 = _mm_loadu_si128((const __m128i *) (qs));
        const __m128i q23 = _mm_loadu_si128((const __m128i *) (qs + 16));
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q01));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q01, 8)));
        const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q23));
        const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q23, 8)));
        __m256 bsum0 = _mm256_mul_ps(_mm256_loadu_ps(qb + 0),  f0);
        __m256 bsum1 = _mm256_mul_ps(_mm256_loadu_ps(qb + 8),  f1);
        bsum0 = _mm256_fmadd_ps(_mm256_loadu_ps(qb + 16), f2, bsum0);
        bsum1 = _mm256_fmadd_ps(_mm256_loadu_ps(qb + 24), f3, bsum1);
        total = _mm256_fmadd_ps(_mm256_add_ps(bsum0, bsum1), _mm256_set1_ps(d), total);
    }
    return wl_hsum_ps_256(total);
#elif WUKONG_LOUVER_SSE2
    __m128 total = _mm_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const float d = wl_fp16_to_fp32(blocks[b].d);
        const int8_t * qs = blocks[b].qs;
        const float * qb = q + b * 32;
        __m128 bsum = _mm_setzero_ps();
        for (int i = 0; i < 32; i += 8) {
            const __m128i raw8  = _mm_loadl_epi64((const __m128i *) (qs + i));
            const __m128i sign8 = _mm_cmpgt_epi8(_mm_setzero_si128(), raw8);
            const __m128i lo16  = _mm_unpacklo_epi8(raw8, sign8);
            const __m128i s16   = _mm_cmpgt_epi16(_mm_setzero_si128(), lo16);
            const __m128i i0    = _mm_unpacklo_epi16(lo16, s16);
            const __m128i i1    = _mm_unpackhi_epi16(lo16, s16);
            bsum = wl_fmadd_ps(_mm_loadu_ps(qb + i),     _mm_cvtepi32_ps(i0), bsum);
            bsum = wl_fmadd_ps(_mm_loadu_ps(qb + i + 4), _mm_cvtepi32_ps(i1), bsum);
        }
        total = wl_fmadd_ps(bsum, _mm_set1_ps(d), total);
    }
    return wl_hsum_ps(total);
#else
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float d = GGML_FP16_TO_FP32(blocks[b].d);
        float bsum = 0.0f;
        for (int i = 0; i < 32; ++i) {
            bsum += q[b * 32 + i] * float(blocks[b].qs[i]);
        }
        total += d * bsum;
    }
    return total;
#endif
}

static void wl_accum_v_q8_0(float * acc, const void * v_q8, float w, int dim) {
    const wl_block_q8_0 * blocks = (const wl_block_q8_0 *) v_q8;
    const int nb = dim / 32;
    for (int b = 0; b < nb; ++b) {
        const float wd = w * wl_fp16_to_fp32(blocks[b].d);
        const int8_t * qs = blocks[b].qs;
#if WUKONG_LOUVER_AVX2
        const __m256 vwd = _mm256_set1_ps(wd);
        const __m128i q01 = _mm_loadu_si128((const __m128i *) (qs));
        const __m128i q23 = _mm_loadu_si128((const __m128i *) (qs + 16));
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q01));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q01, 8)));
        const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q23));
        const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q23, 8)));
        _mm256_storeu_ps(acc + b * 32 + 0,  _mm256_fmadd_ps(f0, vwd, _mm256_loadu_ps(acc + b * 32 + 0)));
        _mm256_storeu_ps(acc + b * 32 + 8,  _mm256_fmadd_ps(f1, vwd, _mm256_loadu_ps(acc + b * 32 + 8)));
        _mm256_storeu_ps(acc + b * 32 + 16, _mm256_fmadd_ps(f2, vwd, _mm256_loadu_ps(acc + b * 32 + 16)));
        _mm256_storeu_ps(acc + b * 32 + 24, _mm256_fmadd_ps(f3, vwd, _mm256_loadu_ps(acc + b * 32 + 24)));
#elif WUKONG_LOUVER_SSE2
        const __m128 vwd = _mm_set1_ps(wd);
        for (int i = 0; i < 32; i += 8) {
            const __m128i raw8  = _mm_loadl_epi64((const __m128i *) (qs + i));
            const __m128i sign8 = _mm_cmpgt_epi8(_mm_setzero_si128(), raw8);
            const __m128i lo16  = _mm_unpacklo_epi8(raw8, sign8);
            const __m128i s16   = _mm_cmpgt_epi16(_mm_setzero_si128(), lo16);
            const __m128i i0    = _mm_unpacklo_epi16(lo16, s16);
            const __m128i i1    = _mm_unpackhi_epi16(lo16, s16);
            _mm_storeu_ps(acc + b * 32 + i,     wl_fmadd_ps(_mm_cvtepi32_ps(i0), vwd, _mm_loadu_ps(acc + b * 32 + i)));
            _mm_storeu_ps(acc + b * 32 + i + 4, wl_fmadd_ps(_mm_cvtepi32_ps(i1), vwd, _mm_loadu_ps(acc + b * 32 + i + 4)));
        }
#else
        for (int i = 0; i < 32; ++i) {
            acc[b * 32 + i] += wd * float(qs[i]);
        }
#endif
    }
}

static void wl_dequant_q4_0_row(const void * src, float * dst, int dim) {
    const wl_block_q4_0 * blocks = (const wl_block_q4_0 *) src;
    const int nb = dim / 32;
    for (int b = 0; b < nb; ++b) {
        const float d = wl_fp16_to_fp32(blocks[b].d);
        const uint8_t * qs = blocks[b].qs;
#if WUKONG_LOUVER_AVX2
        const __m256 vd    = _mm256_set1_ps(d);
        const __m128i mask = _mm_set1_epi8(0x0F);
        const __m128i bias = _mm_set1_epi8(8);
        const __m128i raw  = _mm_loadu_si128((const __m128i *) qs);
        const __m128i lo_s = _mm_sub_epi8(_mm_and_si128(raw, mask), bias);
        const __m128i hi_s = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), bias);
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_s));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_s, 8)));
        const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_s));
        const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_s, 8)));
        _mm256_storeu_ps(dst + b * 32 + 0,  _mm256_mul_ps(f0, vd));
        _mm256_storeu_ps(dst + b * 32 + 8,  _mm256_mul_ps(f1, vd));
        _mm256_storeu_ps(dst + b * 32 + 16, _mm256_mul_ps(f2, vd));
        _mm256_storeu_ps(dst + b * 32 + 24, _mm256_mul_ps(f3, vd));
#elif WUKONG_LOUVER_SSE2
        const __m128 vd    = _mm_set1_ps(d);
        const __m128i mask = _mm_set1_epi32(0x0F);
        const __m128i bias = _mm_set1_epi32(-8);
        for (int i = 0; i < 16; i += 4) {
            const uint32_t raw = *(const uint32_t *) (qs + i);
            const __m128i bytes = _mm_set_epi32(
                int((raw >> 24) & 0xFFu), int((raw >> 16) & 0xFFu),
                int((raw >>  8) & 0xFFu), int(raw & 0xFFu));
            const __m128i lo = _mm_add_epi32(_mm_and_si128(bytes, mask), bias);
            const __m128i hi = _mm_add_epi32(_mm_srli_epi32(bytes, 4), bias);
            _mm_storeu_ps(dst + b * 32 + i,      _mm_mul_ps(_mm_cvtepi32_ps(lo), vd));
            _mm_storeu_ps(dst + b * 32 + i + 16, _mm_mul_ps(_mm_cvtepi32_ps(hi), vd));
        }
#else
        for (int i = 0; i < 16; ++i) {
            const int x0 = int(qs[i] & 0x0F) - 8;
            const int x1 = int(qs[i] >> 4) - 8;
            dst[b * 32 + i]      = d * float(x0);
            dst[b * 32 + i + 16] = d * float(x1);
        }
#endif
    }
}

static float wl_dot_f32_q4_0(const float * q, const void * k_q4, int dim) {
    const wl_block_q4_0 * blocks = (const wl_block_q4_0 *) k_q4;
    const int nb = dim / 32;
#if WUKONG_LOUVER_AVX2
    __m256 total = _mm256_setzero_ps();
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i bias = _mm_set1_epi8(8);
    for (int b = 0; b < nb; ++b) {
        const float d = wl_fp16_to_fp32(blocks[b].d);
        const uint8_t * qs = blocks[b].qs;
        const float * qb = q + b * 32;
        const __m128i raw  = _mm_loadu_si128((const __m128i *) qs);
        const __m128i lo_s = _mm_sub_epi8(_mm_and_si128(raw, mask), bias);
        const __m128i hi_s = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), bias);
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_s));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_s, 8)));
        const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_s));
        const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_s, 8)));
        __m256 bsum0 = _mm256_mul_ps(_mm256_loadu_ps(qb + 0),  f0);
        __m256 bsum1 = _mm256_mul_ps(_mm256_loadu_ps(qb + 8),  f1);
        bsum0 = _mm256_fmadd_ps(_mm256_loadu_ps(qb + 16), f2, bsum0);
        bsum1 = _mm256_fmadd_ps(_mm256_loadu_ps(qb + 24), f3, bsum1);
        total = _mm256_fmadd_ps(_mm256_add_ps(bsum0, bsum1), _mm256_set1_ps(d), total);
    }
    return wl_hsum_ps_256(total);
#elif WUKONG_LOUVER_SSE2
    __m128 total = _mm_setzero_ps();
    const __m128i mask = _mm_set1_epi32(0x0F);
    const __m128i bias = _mm_set1_epi32(-8);
    for (int b = 0; b < nb; ++b) {
        const float d = wl_fp16_to_fp32(blocks[b].d);
        const uint8_t * qs = blocks[b].qs;
        const float * qb = q + b * 32;
        __m128 bsum = _mm_setzero_ps();
        for (int i = 0; i < 16; i += 4) {
            const uint32_t raw = *(const uint32_t *) (qs + i);
            const __m128i bytes = _mm_set_epi32(
                int((raw >> 24) & 0xFFu), int((raw >> 16) & 0xFFu),
                int((raw >>  8) & 0xFFu), int(raw & 0xFFu));
            const __m128i lo = _mm_add_epi32(_mm_and_si128(bytes, mask), bias);
            const __m128i hi = _mm_add_epi32(_mm_srli_epi32(bytes, 4), bias);
            bsum = wl_fmadd_ps(_mm_loadu_ps(qb + i),      _mm_cvtepi32_ps(lo), bsum);
            bsum = wl_fmadd_ps(_mm_loadu_ps(qb + i + 16), _mm_cvtepi32_ps(hi), bsum);
        }
        total = wl_fmadd_ps(bsum, _mm_set1_ps(d), total);
    }
    return wl_hsum_ps(total);
#else
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float d = GGML_FP16_TO_FP32(blocks[b].d);
        float bsum = 0.0f;
        for (int i = 0; i < 16; ++i) {
            bsum += q[b * 32 + i]      * float(int(blocks[b].qs[i] & 0x0F) - 8);
            bsum += q[b * 32 + i + 16] * float(int(blocks[b].qs[i] >> 4) - 8);
        }
        total += d * bsum;
    }
    return total;
#endif
}

static void wl_accum_v_q4_0(float * acc, const void * v_q4, float w, int dim) {
    const wl_block_q4_0 * blocks = (const wl_block_q4_0 *) v_q4;
    const int nb = dim / 32;
    for (int b = 0; b < nb; ++b) {
        const float wd = w * wl_fp16_to_fp32(blocks[b].d);
        const uint8_t * qs = blocks[b].qs;
#if WUKONG_LOUVER_AVX2
        const __m256 vwd   = _mm256_set1_ps(wd);
        const __m128i mask = _mm_set1_epi8(0x0F);
        const __m128i bias = _mm_set1_epi8(8);
        const __m128i raw  = _mm_loadu_si128((const __m128i *) qs);
        const __m128i lo_s = _mm_sub_epi8(_mm_and_si128(raw, mask), bias);
        const __m128i hi_s = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), bias);
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_s));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_s, 8)));
        const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_s));
        const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_s, 8)));
        _mm256_storeu_ps(acc + b * 32 + 0,  _mm256_fmadd_ps(f0, vwd, _mm256_loadu_ps(acc + b * 32 + 0)));
        _mm256_storeu_ps(acc + b * 32 + 8,  _mm256_fmadd_ps(f1, vwd, _mm256_loadu_ps(acc + b * 32 + 8)));
        _mm256_storeu_ps(acc + b * 32 + 16, _mm256_fmadd_ps(f2, vwd, _mm256_loadu_ps(acc + b * 32 + 16)));
        _mm256_storeu_ps(acc + b * 32 + 24, _mm256_fmadd_ps(f3, vwd, _mm256_loadu_ps(acc + b * 32 + 24)));
#elif WUKONG_LOUVER_SSE2
        const __m128 vwd = _mm_set1_ps(wd);
        const __m128i mask = _mm_set1_epi32(0x0F);
        const __m128i bias = _mm_set1_epi32(-8);
        for (int i = 0; i < 16; i += 4) {
            const uint32_t raw = *(const uint32_t *) (qs + i);
            const __m128i bytes = _mm_set_epi32(
                int((raw >> 24) & 0xFFu), int((raw >> 16) & 0xFFu),
                int((raw >>  8) & 0xFFu), int(raw & 0xFFu));
            const __m128i lo = _mm_add_epi32(_mm_and_si128(bytes, mask), bias);
            const __m128i hi = _mm_add_epi32(_mm_srli_epi32(bytes, 4), bias);
            _mm_storeu_ps(acc + b * 32 + i,      wl_fmadd_ps(_mm_cvtepi32_ps(lo), vwd, _mm_loadu_ps(acc + b * 32 + i)));
            _mm_storeu_ps(acc + b * 32 + i + 16, wl_fmadd_ps(_mm_cvtepi32_ps(hi), vwd, _mm_loadu_ps(acc + b * 32 + i + 16)));
        }
#else
        for (int i = 0; i < 16; ++i) {
            acc[b * 32 + i]      += wd * float(int(qs[i] & 0x0F) - 8);
            acc[b * 32 + i + 16] += wd * float(int(qs[i] >> 4) - 8);
        }
#endif
    }
}

// KVarN record layout matching src/llama-kvarn.cpp & ops.cpp
struct wl_kvarn_layout {
    int rows;
    int cols;
    size_t payload_bytes;
    size_t scale_off;
    size_t zp_off;
    size_t other_off;
    size_t record_bytes;
};

static inline wl_kvarn_layout wl_make_kvarn_layout(int record_dim, int bits, bool value) {
    const int rows = value ? 128 : record_dim;
    const int cols = value ? record_dim : 128;
    const size_t payload_bytes = (size_t(rows) * cols * bits + 7) / 8;
    const size_t scale_off = payload_bytes;
    const size_t zp_off    = scale_off + size_t(rows) * sizeof(ggml_fp16_t);
    const size_t other_off = zp_off    + size_t(rows) * sizeof(ggml_fp16_t);
    return { rows, cols, payload_bytes, scale_off, zp_off, other_off,
             other_off + size_t(cols) * sizeof(ggml_fp16_t) };
}

static inline uint8_t wl_kvarn_unpack_bit(const uint8_t * payload, size_t idx, int bits) {
    if (bits == 4) {
        const uint8_t byte = payload[idx >> 1];
        return (idx & 1u) ? (byte >> 4) : (byte & 0x0Fu);
    }
    uint8_t val = 0;
    const size_t bit_off = idx * size_t(bits);
    for (int b = 0; b < bits; ++b) {
        const size_t sb = bit_off + size_t(b);
        val |= uint8_t(((payload[sb >> 3] >> (sb & 7u)) & 1u) << b);
    }
    return val;
}

static void wl_kvarn_dequant_k_slice_8(
        const uint8_t * record,
        int record_dim,
        int bits,
        int tok_base,
        int count, // 1..8
        float * out_8xD) { // [count * record_dim]
    const wl_kvarn_layout ly = wl_make_kvarn_layout(record_dim, bits, false);
    const ggml_fp16_t * scales = (const ggml_fp16_t *) (record + ly.scale_off);
    const ggml_fp16_t * zps    = (const ggml_fp16_t *) (record + ly.zp_off);
    const ggml_fp16_t * others = (const ggml_fp16_t *) (record + ly.other_off);

    float o[8] = {};
    for (int t = 0; t < count; ++t) {
        o[t] = wl_fp16_to_fp32(others[tok_base + t]);
    }
    if (bits == 4 && count == 8 && (tok_base & 1) == 0) {
        for (int d = 0; d < record_dim; ++d) {
            const float sc = wl_fp16_to_fp32(scales[d]);
            const float zp = wl_fp16_to_fp32(zps[d]);
            const uint8_t * p = record + size_t(d) * 64 + (tok_base >> 1);
            for (int t = 0; t < 4; ++t) {
                const uint8_t b = p[t];
                out_8xD[(2 * t)     * record_dim + d] = (float(b & 0x0Fu) * sc + zp) * o[2 * t];
                out_8xD[(2 * t + 1) * record_dim + d] = (float(b >> 4)    * sc + zp) * o[2 * t + 1];
            }
        }
        return;
    }
    for (int d = 0; d < record_dim; ++d) {
        const float sc = wl_fp16_to_fp32(scales[d]);
        const float zp = wl_fp16_to_fp32(zps[d]);
        for (int t = 0; t < count; ++t) {
            const uint8_t q = wl_kvarn_unpack_bit(record, size_t(d) * 128 + tok_base + t, bits);
            out_8xD[t * record_dim + d] = (float(q) * sc + zp) * o[t];
        }
    }
}

// Fast 8-token KVarN dot product for one slice of record_dim
static void wl_kvarn_dot_k_slice_8(
        const float * q_slice,
        const uint8_t * record,
        int record_dim,
        int bits,
        int tok_base,
        int count,
        float * out_scores) {
    const wl_kvarn_layout ly = wl_make_kvarn_layout(record_dim, bits, false);
    const ggml_fp16_t * scales = (const ggml_fp16_t *) (record + ly.scale_off);
    const ggml_fp16_t * zps    = (const ggml_fp16_t *) (record + ly.zp_off);
    const ggml_fp16_t * others = (const ggml_fp16_t *) (record + ly.other_off);

    float o[8] = {};
    for (int t = 0; t < count; ++t) {
        o[t] = wl_fp16_to_fp32(others[tok_base + t]);
    }
    if (bits == 4 && count == 8 && (tok_base & 1) == 0) {
#if WUKONG_LOUVER_AVX2
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        float sum_qz = 0.0f;
        const __m128i mask4 = _mm_set1_epi8(0x0F);
        int d = 0;
        for (; d + 1 < record_dim; d += 2) {
            const float qs0 = q_slice[d]     * wl_fp16_to_fp32(scales[d]);
            const float qs1 = q_slice[d + 1] * wl_fp16_to_fp32(scales[d + 1]);
            sum_qz += q_slice[d]     * wl_fp16_to_fp32(zps[d]) +
                      q_slice[d + 1] * wl_fp16_to_fp32(zps[d + 1]);
            const uint32_t packed0 = *(const uint32_t *) (record + size_t(d)     * 64 + (tok_base >> 1));
            const uint32_t packed1 = *(const uint32_t *) (record + size_t(d + 1) * 64 + (tok_base >> 1));
            const __m128i p0 = _mm_cvtsi32_si128(int(packed0));
            const __m128i p1 = _mm_cvtsi32_si128(int(packed1));
            const __m128i b0 = _mm_unpacklo_epi8(_mm_and_si128(p0, mask4), _mm_and_si128(_mm_srli_epi16(p0, 4), mask4));
            const __m128i b1 = _mm_unpacklo_epi8(_mm_and_si128(p1, mask4), _mm_and_si128(_mm_srli_epi16(p1, 4), mask4));
            const __m256 qf0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b0));
            const __m256 qf1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b1));
            acc0 = _mm256_fmadd_ps(qf0, _mm256_set1_ps(qs0), acc0);
            acc1 = _mm256_fmadd_ps(qf1, _mm256_set1_ps(qs1), acc1);
        }
        for (; d < record_dim; ++d) {
            const float qs = q_slice[d] * wl_fp16_to_fp32(scales[d]);
            sum_qz += q_slice[d] * wl_fp16_to_fp32(zps[d]);
            const uint32_t packed = *(const uint32_t *) (record + size_t(d) * 64 + (tok_base >> 1));
            const __m128i p = _mm_cvtsi32_si128(int(packed));
            const __m128i b = _mm_unpacklo_epi8(_mm_and_si128(p, mask4), _mm_and_si128(_mm_srli_epi16(p, 4), mask4));
            const __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b));
            acc0 = _mm256_fmadd_ps(qf, _mm256_set1_ps(qs), acc0);
        }
        const __m256 acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_set1_ps(sum_qz));
        const __m256 vo  = _mm256_loadu_ps(o);
        const __m256 cur = _mm256_loadu_ps(out_scores);
        _mm256_storeu_ps(out_scores, _mm256_fmadd_ps(acc, vo, cur));
        return;
#elif WUKONG_LOUVER_SSE2
        __m128 acc_lo = _mm_setzero_ps();
        __m128 acc_hi = _mm_setzero_ps();
        for (int d = 0; d < record_dim; ++d) {
            const float qs = q_slice[d] * wl_fp16_to_fp32(scales[d]);
            const float qz = q_slice[d] * wl_fp16_to_fp32(zps[d]);
            const uint32_t packed = *(const uint32_t *) (record + size_t(d) * 64 + (tok_base >> 1));
            const __m128i qlo_i = _mm_set_epi32(
                int((packed >> 24) & 0x0Fu), int((packed >> 16) & 0x0Fu),
                int((packed >>  8) & 0x0Fu), int(packed & 0x0Fu));
            const __m128i qhi_i = _mm_set_epi32(
                int((packed >> 28) & 0x0Fu), int((packed >> 20) & 0x0Fu),
                int((packed >> 12) & 0x0Fu), int((packed >>  4) & 0x0Fu));
            const __m128 vqs = _mm_set1_ps(qs);
            const __m128 vqz = _mm_set1_ps(qz);
            acc_lo = _mm_add_ps(acc_lo, wl_fmadd_ps(_mm_cvtepi32_ps(qlo_i), vqs, vqz));
            acc_hi = _mm_add_ps(acc_hi, wl_fmadd_ps(_mm_cvtepi32_ps(qhi_i), vqs, vqz));
        }
        // Interleave (0,2,4,6) and (1,3,5,7) with other[0..7]
        alignas(16) float slo[4], shi[4];
        _mm_store_ps(slo, acc_lo);
        _mm_store_ps(shi, acc_hi);
        for (int t = 0; t < 4; ++t) {
            out_scores[2 * t]     += slo[t] * o[2 * t];
            out_scores[2 * t + 1] += shi[t] * o[2 * t + 1];
        }
        return;
#endif
    }
    for (int t = 0; t < count; ++t) {
        float acc = 0.0f;
        for (int d = 0; d < record_dim; ++d) {
            const float sc = wl_fp16_to_fp32(scales[d]);
            const float zp = wl_fp16_to_fp32(zps[d]);
            const uint8_t qv = wl_kvarn_unpack_bit(record, size_t(d) * 128 + tok_base + t, bits);
            acc += q_slice[d] * (float(qv) * sc + zp);
        }
        out_scores[t] += acc * o[t];
    }
}

static void wl_kvarn_accum_v_slice(
        float * acc_slice,
        const uint8_t * record,
        int record_dim,
        int bits,
        int tok_in_grp,
        float w) {
    const wl_kvarn_layout ly = wl_make_kvarn_layout(record_dim, bits, true);
    const ggml_fp16_t * scales = (const ggml_fp16_t *) (record + ly.scale_off);
    const ggml_fp16_t * zps    = (const ggml_fp16_t *) (record + ly.zp_off);
    const ggml_fp16_t * others = (const ggml_fp16_t *) (record + ly.other_off);
    const float wsc = w * wl_fp16_to_fp32(scales[tok_in_grp]);
    const float wzp = w * wl_fp16_to_fp32(zps[tok_in_grp]);

    if (bits == 4) {
        const uint8_t * p = record + (size_t(tok_in_grp) * record_dim) / 2;
#if WUKONG_LOUVER_AVX2
        const __m256 vwsc  = _mm256_set1_ps(wsc);
        const __m256 vwzp  = _mm256_set1_ps(wzp);
        const __m128i mask4 = _mm_set1_epi8(0x0F);
        int d = 0;
        for (; d + 15 < record_dim; d += 16) {
            const __m128i packed = _mm_loadl_epi64((const __m128i *) (p + (d >> 1)));
            const __m128i q_even = _mm_and_si128(packed, mask4);
            const __m128i q_odd  = _mm_and_si128(_mm_srli_epi16(packed, 4), mask4);
            const __m128i qb01   = _mm_unpacklo_epi8(q_even, q_odd);
            const __m256 qf0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qb01));
            const __m256 qf1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(qb01, 8)));
            const __m256 o0  = wl_load_fp16x8(others + d);
            const __m256 o1  = wl_load_fp16x8(others + d + 8);
            const __m256 v0  = _mm256_fmadd_ps(qf0, vwsc, vwzp);
            const __m256 v1  = _mm256_fmadd_ps(qf1, vwsc, vwzp);
            _mm256_storeu_ps(acc_slice + d,     _mm256_fmadd_ps(v0, o0, _mm256_loadu_ps(acc_slice + d)));
            _mm256_storeu_ps(acc_slice + d + 8, _mm256_fmadd_ps(v1, o1, _mm256_loadu_ps(acc_slice + d + 8)));
        }
        for (; d + 7 < record_dim; d += 8) {
            const uint32_t packed = *(const uint32_t *) (p + (d >> 1));
            const __m128i p32    = _mm_cvtsi32_si128(int(packed));
            const __m128i q_even = _mm_and_si128(p32, mask4);
            const __m128i q_odd  = _mm_and_si128(_mm_srli_epi16(p32, 4), mask4);
            const __m128i qb     = _mm_unpacklo_epi8(q_even, q_odd);
            const __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qb));
            const __m256 vo = wl_load_fp16x8(others + d);
            const __m256 v0 = _mm256_fmadd_ps(qf, vwsc, vwzp);
            _mm256_storeu_ps(acc_slice + d, _mm256_fmadd_ps(v0, vo, _mm256_loadu_ps(acc_slice + d)));
        }
        for (; d < record_dim; ++d) {
            const float o = wl_fp16_to_fp32(others[d]);
            const uint8_t qv = wl_kvarn_unpack_bit(record, size_t(tok_in_grp) * record_dim + d, bits);
            acc_slice[d] += (float(qv) * wsc + wzp) * o;
        }
        return;
#elif WUKONG_LOUVER_SSE2
        const __m128 vwsc = _mm_set1_ps(wsc);
        const __m128 vwzp = _mm_set1_ps(wzp);
        const __m128i mask = _mm_set1_epi32(0x0F);
        for (int d = 0; d < record_dim; d += 8) {
            const uint32_t packed = *(const uint32_t *) (p + (d >> 1));
            const __m128i bytes = _mm_set_epi32(
                int((packed >> 24) & 0xFFu), int((packed >> 16) & 0xFFu),
                int((packed >>  8) & 0xFFu), int(packed & 0xFFu));
            const __m128i q_even = _mm_and_si128(bytes, mask);
            const __m128i q_odd  = _mm_srli_epi32(bytes, 4);
            const __m128i q0 = _mm_unpacklo_epi32(q_even, q_odd); // d+0, d+1, d+2, d+3
            const __m128i q1 = _mm_unpackhi_epi32(q_even, q_odd); // d+4, d+5, d+6, d+7
            const __m128 o0 = wl_load_fp16x4(others + d);
            const __m128 o1 = wl_load_fp16x4(others + d + 4);
            const __m128 v0 = _mm_mul_ps(wl_fmadd_ps(_mm_cvtepi32_ps(q0), vwsc, vwzp), o0);
            const __m128 v1 = _mm_mul_ps(wl_fmadd_ps(_mm_cvtepi32_ps(q1), vwsc, vwzp), o1);
            _mm_storeu_ps(acc_slice + d,     _mm_add_ps(_mm_loadu_ps(acc_slice + d),     v0));
            _mm_storeu_ps(acc_slice + d + 4, _mm_add_ps(_mm_loadu_ps(acc_slice + d + 4), v1));
        }
        return;
#endif
    }
    for (int d = 0; d < record_dim; ++d) {
        const float o = wl_fp16_to_fp32(others[d]);
        const uint8_t qv = wl_kvarn_unpack_bit(record, size_t(tok_in_grp) * record_dim + d, bits);
        acc_slice[d] += (float(qv) * wsc + wzp) * o;
    }
}

float wukong_louver_quant_eps_f16(const ggml_fp16_t * k_f16, int dim) {
    float norm_sq = 0.0f;
#if WUKONG_LOUVER_AVX2
    __m256 acc = _mm256_setzero_ps();
    int d = 0;
    for (; d + 7 < dim; d += 8) {
        const __m256 v = wl_load_fp16x8(k_f16 + d);
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    norm_sq = wl_hsum_ps_256(acc);
    for (; d < dim; ++d) {
        const float v = wl_fp16_to_fp32(k_f16[d]);
        norm_sq += v * v;
    }
#else
    for (int d = 0; d < dim; ++d) {
        const float v = wl_fp16_to_fp32(k_f16[d]);
        norm_sq += v * v;
    }
#endif
    // Half-ulp of IEEE FP16 (10 mantissa bits) = 2^-11 ~= 4.8828e-4
    return 5.5e-4f * std::sqrt(norm_sq) + 1e-5f;
}

float wukong_louver_quant_eps_q8_0(const void * k_q8_0, int dim) {
    const wl_block_q8_0 * blocks = (const wl_block_q8_0 *) k_q8_0;
    const int nb = dim / 32;
    double sum_d2 = 0.0;
    for (int b = 0; b < nb; ++b) {
        const double d = double(wl_fp16_to_fp32(blocks[b].d));
        // Add small FP16 rounding margin on d
        const double err_step = 0.5 * std::fabs(d) * 1.002 + 1e-6;
        sum_d2 += 32.0 * err_step * err_step;
    }
    return float(std::sqrt(sum_d2) * 1.005 + 1e-5);
}

float wukong_louver_quant_eps_q4_0(const void * k_q4_0, int dim) {
    const wl_block_q4_0 * blocks = (const wl_block_q4_0 *) k_q4_0;
    const int nb = dim / 32;
    double sum_d2 = 0.0;
    for (int b = 0; b < nb; ++b) {
        const double d = double(wl_fp16_to_fp32(blocks[b].d));
        const double err_step = 0.5 * std::fabs(d) * 1.002 + 1e-6;
        sum_d2 += 32.0 * err_step * err_step;
    }
    return float(std::sqrt(sum_d2) * 1.005 + 1e-5);
}

static double wl_kvarn_record_eps_base(
        const uint8_t * record,
        int record_dim,
        int bits,
        const ggml_fp16_t ** out_others) {
    const wl_kvarn_layout ly = wl_make_kvarn_layout(record_dim, bits, false);
    const ggml_fp16_t * scales = (const ggml_fp16_t *) (record + ly.scale_off);
    const ggml_fp16_t * zps    = (const ggml_fp16_t *) (record + ly.zp_off);
    const ggml_fp16_t * others = (const ggml_fp16_t *) (record + ly.other_off);
    const int qmax = (1 << bits) - 1;
    double sum_sq = 0.0;
    for (int d = 0; d < record_dim; ++d) {
        const double sc = std::fabs(double(wl_fp16_to_fp32(scales[d])));
        const double zp = std::fabs(double(wl_fp16_to_fp32(zps[d])));
        const double e_d = 0.5 * sc * 1.002 + 6e-4 * (zp + double(qmax) * sc) + 1e-5;
        sum_sq += e_d * e_d;
    }
    if (out_others) {
        *out_others = others;
    }
    return std::sqrt(sum_sq);
}

float wukong_louver_quant_eps_kvarn_record(
        const uint8_t * record,
        int record_dim,
        int bits,
        int n_slices) {
    const ggml_fp16_t * others = nullptr;
    const double base_norm = wl_kvarn_record_eps_base(record, record_dim, bits, &others);
    double max_other = 0.0;
    for (int t = 0; t < 128; ++t) {
        max_other = std::max(max_other, std::fabs(double(wl_fp16_to_fp32(others[t]))));
    }
    const double per_slice = (max_other * 1.002) * base_norm;
    return float(per_slice * std::sqrt(double(std::max(1, n_slices))) * 1.01 + 1e-4);
}

// ============================================================================
// Aligned Storage & Index Lifecycle
// ============================================================================

void wukong_louver_aligned_f32::resize_zero(size_t count) {
    logical_size = count;
    if (count == 0) {
        storage.clear();
        offset = 0;
        return;
    }
#if WUKONG_LOUVER_AVX2
    storage.assign(count + 8, 0.0f);
    const uintptr_t addr = uintptr_t(storage.data());
    const uintptr_t mis  = addr & 31u;
    offset = mis == 0 ? 0 : (32u - mis) / sizeof(float);
#else
    storage.assign(count + 4, 0.0f);
    const uintptr_t addr = uintptr_t(storage.data());
    const uintptr_t mis  = addr & 15u;
    offset = mis == 0 ? 0 : (16u - mis) / sizeof(float);
#endif
}

void wukong_louver_aligned_f32::clear() {
    storage.clear();
    offset = 0;
    logical_size = 0;
}

void wukong_louver_head_index::clear() {
    n_tokens   = 0;
    n_clusters = 0;
    n_super    = 0;
    leaf_centroids.clear();
    leaf_radii.clear();
    leaf_sub_radii.clear();
    leaf_eps_q.clear();
    leaf_box_mid.clear();
    leaf_box_half.clear();
    leaf_start.clear();
    leaf_count.clear();
    leaf_min_pos.clear();
    leaf_max_pos.clear();
    leaf_dirty.clear();
    super_centroids.clear();
    super_radii.clear();
    super_sub_radii.clear();
    super_eps_q.clear();
    super_box_mid.clear();
    super_box_half.clear();
    super_valid.clear();
    super_dirty.clear();
    token_pos.clear();
    token_valid.clear();
}

size_t wukong_louver_head_index::memory_bytes() const {
    return (leaf_centroids.size() + leaf_radii.size() + leaf_sub_radii.size() + leaf_eps_q.size() +
            leaf_box_mid.size() + leaf_box_half.size() +
            super_centroids.size() + super_radii.size() + super_sub_radii.size() + super_eps_q.size() +
            super_box_mid.size() + super_box_half.size()) * sizeof(float) +
           leaf_start.size() * sizeof(uint32_t) +
           (leaf_count.size() + super_valid.size()) * sizeof(uint16_t) +
           (leaf_min_pos.size() + leaf_max_pos.size() + token_pos.size()) * sizeof(int32_t) +
           (leaf_dirty.size() + super_dirty.size() + token_valid.size());
}

void wukong_louver_index::init(const wukong_louver_config & cfg) {
    config = cfg;
    if (config.block_size == 0) {
        config.block_size = 32;
    }
    if (config.super_fanout == 0) {
        config.super_fanout = 4;
    }
    heads.clear();
    heads.resize(std::max<uint32_t>(1, config.n_head_kv));
    adaptive_logit_drop.assign(heads.size(), 9.21f);
}

void wukong_louver_index::clear() {
    for (auto & h : heads) {
        h.clear();
    }
    std::fill(adaptive_logit_drop.begin(), adaptive_logit_drop.end(), 9.21f);
}

size_t wukong_louver_index::memory_bytes() const {
    size_t total = 0;
    for (const auto & h : heads) {
        total += h.memory_bytes();
    }
    return total;
}

bool wukong_louver_index::valid() const {
    return config.head_dim > 0 && (config.head_dim % 4) == 0 &&
           config.head_dim <= WUKONG_LOUVER_MAX_DIM &&
           !heads.empty();
}

// ============================================================================
// Cluster Summary Helpers (Leaf & Level-1 Super-clusters)
// ============================================================================

// Compute centroid, enclosing ball radius, AABB [mid, half], and max eps_q
// for a single leaf cluster c covering live tokens in [start, end).
static void wl_summarize_leaf_from_f32(
        wukong_louver_head_index & hd,
        uint32_t c,
        uint32_t dim,
        bool store_box,
        const float * keys_f32,
        const float * eps_per_tok,
        float uniform_eps_fallback) {
    const uint32_t tok_begin = hd.leaf_start[c];
    const uint16_t count     = hd.leaf_count[c];
    float * cent = hd.leaf_centroids.data() + size_t(c) * dim;
    float * mid  = store_box ? (hd.leaf_box_mid.data()  + size_t(c) * dim) : nullptr;
    float * half = store_box ? (hd.leaf_box_half.data() + size_t(c) * dim) : nullptr;

    std::memset(cent, 0, size_t(dim) * sizeof(float));
    if (count == 0) {
        hd.leaf_radii[c] = 0.0f;
        hd.leaf_eps_q[c] = 0.0f;
        if (store_box) {
            std::memset(mid,  0, size_t(dim) * sizeof(float));
            std::memset(half, 0, size_t(dim) * sizeof(float));
        }
        hd.leaf_dirty[c] = 0;
        return;
    }

    alignas(WL_ALIGN) float bmin[WUKONG_LOUVER_MAX_DIM];
    alignas(WL_ALIGN) float bmax[WUKONG_LOUVER_MAX_DIM];
    uint32_t live = 0;
    int32_t min_p = std::numeric_limits<int32_t>::max();
    int32_t max_p = std::numeric_limits<int32_t>::min();
    float max_eps = 0.0f;

    for (uint32_t off = 0; off < count; ++off) {
        const uint32_t tid = tok_begin + off;
        if (tid < hd.token_valid.size() && !hd.token_valid[tid]) {
            continue;
        }
        const float * k = keys_f32 + size_t(tid) * dim;
#if WUKONG_LOUVER_AVX2
        if (live == 0) {
            std::memcpy(bmin, k, size_t(dim) * sizeof(float));
            std::memcpy(bmax, k, size_t(dim) * sizeof(float));
            std::memcpy(cent, k, size_t(dim) * sizeof(float));
        } else {
            uint32_t d = 0;
            for (; d + 7 < dim; d += 8) {
                const __m256 vk = _mm256_loadu_ps(k + d);
                _mm256_store_ps(bmin + d, _mm256_min_ps(_mm256_load_ps(bmin + d), vk));
                _mm256_store_ps(bmax + d, _mm256_max_ps(_mm256_load_ps(bmax + d), vk));
                _mm256_storeu_ps(cent + d, _mm256_add_ps(_mm256_loadu_ps(cent + d), vk));
            }
            for (; d < dim; ++d) {
                bmin[d] = std::min(bmin[d], k[d]);
                bmax[d] = std::max(bmax[d], k[d]);
                cent[d] += k[d];
            }
        }
#else
        if (live == 0) {
            std::memcpy(bmin, k, size_t(dim) * sizeof(float));
            std::memcpy(bmax, k, size_t(dim) * sizeof(float));
        } else {
            for (uint32_t d = 0; d < dim; ++d) {
                bmin[d] = std::min(bmin[d], k[d]);
                bmax[d] = std::max(bmax[d], k[d]);
            }
        }
        for (uint32_t d = 0; d < dim; ++d) {
            cent[d] += k[d];
        }
#endif
        if (tid < hd.token_pos.size()) {
            min_p = std::min(min_p, hd.token_pos[tid]);
            max_p = std::max(max_p, hd.token_pos[tid]);
        }
        const float eq = eps_per_tok ? eps_per_tok[tid] : uniform_eps_fallback;
        max_eps = std::max(max_eps, eq);
        ++live;
    }

    if (live == 0) {
        hd.leaf_count[c] = 0;
        hd.leaf_radii[c] = 0.0f;
        hd.leaf_eps_q[c] = 0.0f;
        if (store_box) {
            std::memset(mid,  0, size_t(dim) * sizeof(float));
            std::memset(half, 0, size_t(dim) * sizeof(float));
        }
        hd.leaf_dirty[c] = 0;
        return;
    }

    const float inv_live = 1.0f / float(live);
#if WUKONG_LOUVER_AVX2
    {
        const __m256 vinv = _mm256_set1_ps(inv_live);
        uint32_t d = 0;
        for (; d + 7 < dim; d += 8) {
            _mm256_storeu_ps(cent + d, _mm256_mul_ps(_mm256_loadu_ps(cent + d), vinv));
        }
        for (; d < dim; ++d) {
            cent[d] *= inv_live;
        }
    }
#else
    for (uint32_t d = 0; d < dim; ++d) {
        cent[d] *= inv_live;
    }
#endif

    float max_r2 = 0.0f;
    float max_k2 = 0.0f;
    float max_sub_r2[WUKONG_LOUVER_N_SUB] = {};
    float max_sub_k2[WUKONG_LOUVER_N_SUB] = {};
    const uint32_t sub_dim = dim / WUKONG_LOUVER_N_SUB;
    for (uint32_t off = 0; off < count; ++off) {
        const uint32_t tid = tok_begin + off;
        if (tid < hd.token_valid.size() && !hd.token_valid[tid]) {
            continue;
        }
        const float * k = keys_f32 + size_t(tid) * dim;
        float dist2 = 0.0f;
        float k2    = 0.0f;
        for (uint32_t sb = 0; sb < WUKONG_LOUVER_N_SUB; ++sb) {
            const uint32_t d0 = sb * sub_dim;
            const uint32_t d1 = (sb + 1u == WUKONG_LOUVER_N_SUB) ? dim : (d0 + sub_dim);
            float sd2 = 0.0f, sk2 = 0.0f;
#if WUKONG_LOUVER_AVX2
            __m256 vd2 = _mm256_setzero_ps();
            __m256 vk2 = _mm256_setzero_ps();
            uint32_t d = d0;
            for (; d + 7 < d1; d += 8) {
                const __m256 vk = _mm256_loadu_ps(k + d);
                const __m256 df = _mm256_sub_ps(vk, _mm256_loadu_ps(cent + d));
                vd2 = _mm256_fmadd_ps(df, df, vd2);
                vk2 = _mm256_fmadd_ps(vk, vk, vk2);
            }
            sd2 = wl_hsum_ps_256(vd2);
            sk2 = wl_hsum_ps_256(vk2);
            for (; d < d1; ++d) {
                const float diff = k[d] - cent[d];
                sd2 += diff * diff;
                sk2 += k[d] * k[d];
            }
#else
            for (uint32_t d = d0; d < d1; ++d) {
                const float diff = k[d] - cent[d];
                sd2 += diff * diff;
                sk2 += k[d] * k[d];
            }
#endif
            max_sub_r2[sb] = std::max(max_sub_r2[sb], sd2);
            max_sub_k2[sb] = std::max(max_sub_k2[sb], sk2);
            dist2 += sd2;
            k2    += sk2;
        }
        max_r2 = std::max(max_r2, dist2);
        max_k2 = std::max(max_k2, k2);
    }

    // Conservative IEEE-754 FP32 summation & rounding guard so <q, k> <= U(q, C) always holds
    const float r_raw = std::sqrt(max_r2);
    const float fp_guard = 1e-4f * std::sqrt(max_k2) + 1e-6f;
    hd.leaf_radii[c] = r_raw * (1.0f + 1e-5f) + fp_guard;
    float * lsr = hd.leaf_sub_radii.data() + size_t(c) * WUKONG_LOUVER_N_SUB;
    for (uint32_t sb = 0; sb < WUKONG_LOUVER_N_SUB; ++sb) {
        lsr[sb] = std::sqrt(max_sub_r2[sb]) * (1.0f + 1e-5f) + 1e-4f * std::sqrt(max_sub_k2[sb]) + 1e-6f;
    }
    hd.leaf_eps_q[c] = max_eps;
    hd.leaf_min_pos[c] = min_p;
    hd.leaf_max_pos[c] = max_p;
    hd.leaf_dirty[c]   = 0;

    if (store_box) {
#if WUKONG_LOUVER_AVX2
        const __m256 vhalf_s = _mm256_set1_ps(0.5f);
        const __m256 vh_mul  = _mm256_set1_ps(1.0f + 1e-5f);
        const __m256 vma_mul = _mm256_set1_ps(2e-5f);
        const __m256 veps    = _mm256_set1_ps(1e-6f);
        const __m256 vsign   = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
        uint32_t d = 0;
        for (; d + 7 < dim; d += 8) {
            const __m256 vlo = _mm256_load_ps(bmin + d);
            const __m256 vhi = _mm256_load_ps(bmax + d);
            const __m256 vm  = _mm256_mul_ps(_mm256_add_ps(vlo, vhi), vhalf_s);
            const __m256 vh  = _mm256_mul_ps(_mm256_sub_ps(vhi, vlo), vhalf_s);
            const __m256 vma = _mm256_max_ps(_mm256_and_ps(vlo, vsign), _mm256_and_ps(vhi, vsign));
            _mm256_storeu_ps(mid  + d, vm);
            _mm256_storeu_ps(half + d, _mm256_fmadd_ps(vh, vh_mul, _mm256_fmadd_ps(vma, vma_mul, veps)));
        }
        for (; d < dim; ++d) {
            const float m = 0.5f * (bmin[d] + bmax[d]);
            const float h = 0.5f * (bmax[d] - bmin[d]);
            const float max_abs = std::max(std::fabs(bmin[d]), std::fabs(bmax[d]));
            mid[d]  = m;
            half[d] = h * (1.0f + 1e-5f) + 2e-5f * max_abs + 1e-6f;
        }
#else
        for (uint32_t d = 0; d < dim; ++d) {
            const float m = 0.5f * (bmin[d] + bmax[d]);
            const float h = 0.5f * (bmax[d] - bmin[d]);
            const float max_abs = std::max(std::fabs(bmin[d]), std::fabs(bmax[d]));
            mid[d]  = m;
            half[d] = h * (1.0f + 1e-5f) + 2e-5f * max_abs + 1e-6f;
        }
#endif
    }
}

void wukong_louver_rebuild_super(wukong_louver_index & index, uint32_t kv_head) {
    GGML_ASSERT(kv_head < index.heads.size());
    auto & hd = index.heads[kv_head];
    const uint32_t dim      = index.config.head_dim;
    const uint32_t fanout   = index.config.super_fanout;
    const bool     has_box  = index.config.store_box_bounds;

    hd.n_super = hd.n_clusters == 0 ? 0 : (hd.n_clusters + fanout - 1) / fanout;
    hd.super_centroids.resize_zero(size_t(hd.n_super) * dim);
    hd.super_radii.resize_zero(hd.n_super);
    hd.super_sub_radii.resize_zero(size_t(hd.n_super) * WUKONG_LOUVER_N_SUB);
    hd.super_eps_q.resize_zero(hd.n_super);
    if (has_box) {
        hd.super_box_mid.resize_zero(size_t(hd.n_super) * dim);
        hd.super_box_half.resize_zero(size_t(hd.n_super) * dim);
    } else {
        hd.super_box_mid.clear();
        hd.super_box_half.clear();
    }
    hd.super_valid.assign(hd.n_super, 0);
    hd.super_dirty.assign(hd.n_super, 0);

    alignas(WL_ALIGN) float bmin[WUKONG_LOUVER_MAX_DIM];
    alignas(WL_ALIGN) float bmax[WUKONG_LOUVER_MAX_DIM];

    for (uint32_t s = 0; s < hd.n_super; ++s) {
        const uint32_t c_begin = s * fanout;
        const uint32_t c_end   = std::min(hd.n_clusters, c_begin + fanout);
        float * scent = hd.super_centroids.data() + size_t(s) * dim;

        uint32_t total_tok = 0;
        uint16_t valid_c   = 0;
        float max_eps = 0.0f;

        for (uint32_t c = c_begin; c < c_end; ++c) {
            const uint16_t cnt = hd.leaf_count[c];
            if (cnt == 0) {
                continue;
            }
            const float * lc = hd.leaf_centroids.data() + size_t(c) * dim;
#if WUKONG_LOUVER_AVX2
            {
                const __m256 vcnt = _mm256_set1_ps(float(cnt));
                uint32_t d = 0;
                for (; d + 7 < dim; d += 8) {
                    _mm256_storeu_ps(scent + d, _mm256_fmadd_ps(_mm256_loadu_ps(lc + d), vcnt, _mm256_loadu_ps(scent + d)));
                }
                for (; d < dim; ++d) {
                    scent[d] += lc[d] * float(cnt);
                }
            }
            if (has_box) {
                const float * lm = hd.leaf_box_mid.data()  + size_t(c) * dim;
                const float * lh = hd.leaf_box_half.data() + size_t(c) * dim;
                uint32_t d = 0;
                if (valid_c == 0) {
                    for (; d + 7 < dim; d += 8) {
                        const __m256 vlm = _mm256_loadu_ps(lm + d);
                        const __m256 vlh = _mm256_loadu_ps(lh + d);
                        _mm256_store_ps(bmin + d, _mm256_sub_ps(vlm, vlh));
                        _mm256_store_ps(bmax + d, _mm256_add_ps(vlm, vlh));
                    }
                    for (; d < dim; ++d) {
                        bmin[d] = lm[d] - lh[d];
                        bmax[d] = lm[d] + lh[d];
                    }
                } else {
                    for (; d + 7 < dim; d += 8) {
                        const __m256 vlm = _mm256_loadu_ps(lm + d);
                        const __m256 vlh = _mm256_loadu_ps(lh + d);
                        _mm256_store_ps(bmin + d, _mm256_min_ps(_mm256_load_ps(bmin + d), _mm256_sub_ps(vlm, vlh)));
                        _mm256_store_ps(bmax + d, _mm256_max_ps(_mm256_load_ps(bmax + d), _mm256_add_ps(vlm, vlh)));
                    }
                    for (; d < dim; ++d) {
                        bmin[d] = std::min(bmin[d], lm[d] - lh[d]);
                        bmax[d] = std::max(bmax[d], lm[d] + lh[d]);
                    }
                }
            }
#else
            for (uint32_t d = 0; d < dim; ++d) {
                scent[d] += lc[d] * float(cnt);
            }
            if (has_box) {
                const float * lm = hd.leaf_box_mid.data()  + size_t(c) * dim;
                const float * lh = hd.leaf_box_half.data() + size_t(c) * dim;
                if (valid_c == 0) {
                    for (uint32_t d = 0; d < dim; ++d) {
                        bmin[d] = lm[d] - lh[d];
                        bmax[d] = lm[d] + lh[d];
                    }
                } else {
                    for (uint32_t d = 0; d < dim; ++d) {
                        bmin[d] = std::min(bmin[d], lm[d] - lh[d]);
                        bmax[d] = std::max(bmax[d], lm[d] + lh[d]);
                    }
                }
            }
#endif
            max_eps = std::max(max_eps, hd.leaf_eps_q[c]);
            total_tok += cnt;
            ++valid_c;
        }

        hd.super_valid[s] = valid_c;
        hd.super_eps_q[s] = max_eps;
        if (valid_c == 0 || total_tok == 0) {
            hd.super_radii[s] = 0.0f;
            continue;
        }

        const float inv_tok = 1.0f / float(total_tok);
#if WUKONG_LOUVER_AVX2
        {
            const __m256 vinv = _mm256_set1_ps(inv_tok);
            uint32_t d = 0;
            for (; d + 7 < dim; d += 8) {
                _mm256_storeu_ps(scent + d, _mm256_mul_ps(_mm256_loadu_ps(scent + d), vinv));
            }
            for (; d < dim; ++d) {
                scent[d] *= inv_tok;
            }
        }
#else
        for (uint32_t d = 0; d < dim; ++d) {
            scent[d] *= inv_tok;
        }
#endif

        // Triangle inequality enclosing ball over child balls (full & 4-subspace)
        float r_sup = 0.0f;
        float r_sub_sup[WUKONG_LOUVER_N_SUB] = {};
        const uint32_t sub_dim = dim / WUKONG_LOUVER_N_SUB;
        for (uint32_t c = c_begin; c < c_end; ++c) {
            if (hd.leaf_count[c] == 0) {
                continue;
            }
            const float * lc  = hd.leaf_centroids.data() + size_t(c) * dim;
            const float * lsr = hd.leaf_sub_radii.data() + size_t(c) * WUKONG_LOUVER_N_SUB;
            float dist2 = 0.0f;
            for (uint32_t sb = 0; sb < WUKONG_LOUVER_N_SUB; ++sb) {
                const uint32_t d0 = sb * sub_dim;
                const uint32_t d1 = (sb + 1u == WUKONG_LOUVER_N_SUB) ? dim : (d0 + sub_dim);
                float sd2 = 0.0f;
#if WUKONG_LOUVER_AVX2
                __m256 vd2 = _mm256_setzero_ps();
                uint32_t d = d0;
                for (; d + 7 < d1; d += 8) {
                    const __m256 df = _mm256_sub_ps(_mm256_loadu_ps(lc + d), _mm256_loadu_ps(scent + d));
                    vd2 = _mm256_fmadd_ps(df, df, vd2);
                }
                sd2 = wl_hsum_ps_256(vd2);
                for (; d < d1; ++d) {
                    const float diff = lc[d] - scent[d];
                    sd2 += diff * diff;
                }
#else
                for (uint32_t d = d0; d < d1; ++d) {
                    const float diff = lc[d] - scent[d];
                    sd2 += diff * diff;
                }
#endif
                r_sub_sup[sb] = std::max(r_sub_sup[sb], std::sqrt(sd2) + lsr[sb]);
                dist2 += sd2;
            }
            r_sup = std::max(r_sup, std::sqrt(dist2) + hd.leaf_radii[c]);
        }
        const float sc_norm = wukong_louver_norm2_f32(scent, int(dim));
        hd.super_radii[s] = r_sup * (1.0f + 1e-5f) + 5e-5f * (sc_norm + r_sup) + 1e-6f;
        float * ssr = hd.super_sub_radii.data() + size_t(s) * WUKONG_LOUVER_N_SUB;
        for (uint32_t sb = 0; sb < WUKONG_LOUVER_N_SUB; ++sb) {
            ssr[sb] = r_sub_sup[sb] * (1.0f + 1e-5f) + 5e-5f * (sc_norm + r_sub_sup[sb]) + 1e-6f;
        }

        if (has_box) {
            float * smid  = hd.super_box_mid.data()  + size_t(s) * dim;
            float * shalf = hd.super_box_half.data() + size_t(s) * dim;
#if WUKONG_LOUVER_AVX2
            const __m256 vhalf_s = _mm256_set1_ps(0.5f);
            const __m256 vh_mul  = _mm256_set1_ps(1.0f + 1e-5f);
            const __m256 vma_mul = _mm256_set1_ps(2e-5f);
            const __m256 veps    = _mm256_set1_ps(1e-6f);
            const __m256 vsign   = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
            uint32_t d = 0;
            for (; d + 7 < dim; d += 8) {
                const __m256 vlo = _mm256_load_ps(bmin + d);
                const __m256 vhi = _mm256_load_ps(bmax + d);
                const __m256 vm  = _mm256_mul_ps(_mm256_add_ps(vlo, vhi), vhalf_s);
                const __m256 vh  = _mm256_mul_ps(_mm256_sub_ps(vhi, vlo), vhalf_s);
                const __m256 vma = _mm256_max_ps(_mm256_and_ps(vlo, vsign), _mm256_and_ps(vhi, vsign));
                _mm256_storeu_ps(smid  + d, vm);
                _mm256_storeu_ps(shalf + d, _mm256_fmadd_ps(vh, vh_mul, _mm256_fmadd_ps(vma, vma_mul, veps)));
            }
            for (; d < dim; ++d) {
                const float m = 0.5f * (bmin[d] + bmax[d]);
                const float h = 0.5f * (bmax[d] - bmin[d]);
                const float max_abs = std::max(std::fabs(bmin[d]), std::fabs(bmax[d]));
                smid[d]  = m;
                shalf[d] = h * (1.0f + 1e-5f) + 2e-5f * max_abs + 1e-6f;
            }
#else
            for (uint32_t d = 0; d < dim; ++d) {
                const float m = 0.5f * (bmin[d] + bmax[d]);
                const float h = 0.5f * (bmax[d] - bmin[d]);
                const float max_abs = std::max(std::fabs(bmin[d]), std::fabs(bmax[d]));
                smid[d]  = m;
                shalf[d] = h * (1.0f + 1e-5f) + 2e-5f * max_abs + 1e-6f;
            }
#endif
        }
    }
}

static void wl_alloc_leaf_buffers(wukong_louver_head_index & hd, uint32_t n_clusters, uint32_t dim, bool store_box) {
    hd.n_clusters = n_clusters;
    hd.leaf_centroids.resize_zero(size_t(n_clusters) * dim);
    hd.leaf_radii.resize_zero(n_clusters);
    hd.leaf_sub_radii.resize_zero(size_t(n_clusters) * WUKONG_LOUVER_N_SUB);
    hd.leaf_eps_q.resize_zero(n_clusters);
    if (store_box) {
        hd.leaf_box_mid.resize_zero(size_t(n_clusters) * dim);
        hd.leaf_box_half.resize_zero(size_t(n_clusters) * dim);
    } else {
        hd.leaf_box_mid.clear();
        hd.leaf_box_half.clear();
    }
    hd.leaf_start.resize(n_clusters);
    hd.leaf_count.resize(n_clusters);
    hd.leaf_min_pos.resize(n_clusters);
    hd.leaf_max_pos.resize(n_clusters);
    hd.leaf_dirty.assign(n_clusters, 0);
}

// ============================================================================
// Index Construction & Incremental Append / Rollback / Eviction
// ============================================================================

void wukong_louver_build_head_f32(
        wukong_louver_index & index,
        uint32_t kv_head,
        const float * keys,
        uint32_t n_tokens,
        const int32_t * positions,
        const float * eps_q_per_token) {
    GGML_ASSERT(kv_head < index.heads.size());
    auto & hd = index.heads[kv_head];
    hd.clear();
    hd.n_tokens = n_tokens;
    if (n_tokens == 0) {
        return;
    }

    const uint32_t B   = index.config.block_size;
    const uint32_t dim = index.config.head_dim;
    const uint32_t n_c = (n_tokens + B - 1) / B;

    hd.token_pos.resize(n_tokens);
    hd.token_valid.assign(n_tokens, 1);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        hd.token_pos[i] = positions ? positions[i] : int32_t(i);
    }

    wl_alloc_leaf_buffers(hd, n_c, dim, index.config.store_box_bounds);
    for (uint32_t c = 0; c < n_c; ++c) {
        const uint32_t beg = c * B;
        const uint32_t cnt = std::min(B, n_tokens - beg);
        hd.leaf_start[c] = beg;
        hd.leaf_count[c] = uint16_t(cnt);
        wl_summarize_leaf_from_f32(
            hd, c, dim, index.config.store_box_bounds,
            keys, eps_q_per_token, 0.0f);
    }
    wukong_louver_rebuild_super(index, kv_head);
}

void wukong_louver_build_head_f16(
        wukong_louver_index & index,
        uint32_t kv_head,
        const ggml_fp16_t * keys,
        uint32_t n_tokens,
        const int32_t * positions,
        const float * exact_f32_keys) {
    const uint32_t dim = index.config.head_dim;
    std::vector<float> deq(size_t(n_tokens) * dim);
    std::vector<float> eps(n_tokens);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const ggml_fp16_t * src = keys + size_t(t) * dim;
        float * dst = deq.data() + size_t(t) * dim;
#if WUKONG_LOUVER_AVX2
        uint32_t d = 0;
        for (; d + 7 < dim; d += 8) {
            _mm256_storeu_ps(dst + d, wl_load_fp16x8(src + d));
        }
        for (; d < dim; ++d) {
            dst[d] = wl_fp16_to_fp32(src[d]);
        }
#else
        for (uint32_t d = 0; d < dim; ++d) {
            dst[d] = wl_fp16_to_fp32(src[d]);
        }
#endif
        if (exact_f32_keys) {
            const float * ex = exact_f32_keys + size_t(t) * dim;
            double e2 = 0.0;
            for (uint32_t d = 0; d < dim; ++d) {
                const double diff = double(ex[d]) - double(dst[d]);
                e2 += diff * diff;
            }
            eps[t] = float(std::sqrt(e2) * 1.001 + 1e-6);
        } else {
            eps[t] = wukong_louver_quant_eps_f16(src, int(dim));
        }
    }
    wukong_louver_build_head_f32(index, kv_head, deq.data(), n_tokens, positions, eps.data());
}

void wukong_louver_build_head_q8_0(
        wukong_louver_index & index,
        uint32_t kv_head,
        const void * keys_q8_0,
        size_t row_stride_bytes,
        uint32_t n_tokens,
        const int32_t * positions,
        const float * exact_f32_keys) {
    const uint32_t dim = index.config.head_dim;
    std::vector<float> deq(size_t(n_tokens) * dim);
    std::vector<float> eps(n_tokens);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const uint8_t * row = (const uint8_t *) keys_q8_0 + size_t(t) * row_stride_bytes;
        float * dst = deq.data() + size_t(t) * dim;
        wl_dequant_q8_0_row(row, dst, int(dim));
        if (exact_f32_keys) {
            const float * ex = exact_f32_keys + size_t(t) * dim;
            double e2 = 0.0;
            for (uint32_t d = 0; d < dim; ++d) {
                const double diff = double(ex[d]) - double(dst[d]);
                e2 += diff * diff;
            }
            eps[t] = float(std::sqrt(e2) * 1.001 + 1e-6);
        } else {
            eps[t] = wukong_louver_quant_eps_q8_0(row, int(dim));
        }
    }
    wukong_louver_build_head_f32(index, kv_head, deq.data(), n_tokens, positions, eps.data());
}

void wukong_louver_build_head_q4_0(
        wukong_louver_index & index,
        uint32_t kv_head,
        const void * keys_q4_0,
        size_t row_stride_bytes,
        uint32_t n_tokens,
        const int32_t * positions,
        const float * exact_f32_keys) {
    const uint32_t dim = index.config.head_dim;
    std::vector<float> deq(size_t(n_tokens) * dim);
    std::vector<float> eps(n_tokens);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const uint8_t * row = (const uint8_t *) keys_q4_0 + size_t(t) * row_stride_bytes;
        float * dst = deq.data() + size_t(t) * dim;
        wl_dequant_q4_0_row(row, dst, int(dim));
        if (exact_f32_keys) {
            const float * ex = exact_f32_keys + size_t(t) * dim;
            double e2 = 0.0;
            for (uint32_t d = 0; d < dim; ++d) {
                const double diff = double(ex[d]) - double(dst[d]);
                e2 += diff * diff;
            }
            eps[t] = float(std::sqrt(e2) * 1.001 + 1e-6);
        } else {
            eps[t] = wukong_louver_quant_eps_q4_0(row, int(dim));
        }
    }
    wukong_louver_build_head_f32(index, kv_head, deq.data(), n_tokens, positions, eps.data());
}

void wukong_louver_build_head_kvarn(
        wukong_louver_index & index,
        uint32_t kv_head,
        const uint8_t * const * slice_records,
        size_t group_stride_bytes,
        int record_dim,
        int bits,
        int n_slices,
        uint32_t n_tokens,
        const ggml_fp16_t * tail_f16_rot,
        uint32_t n_tail_tokens,
        const int32_t * positions,
        const float * exact_rot_f32_keys) {
    const uint32_t dim = uint32_t(record_dim * n_slices);
    GGML_ASSERT(dim == index.config.head_dim);
    const uint32_t total = n_tokens + n_tail_tokens;
    std::vector<float> deq(size_t(total) * dim);
    std::vector<float> eps(total, 0.0f);

    const uint32_t n_groups = (n_tokens + 127u) / 128u;
    std::vector<double> slice_base(size_t(n_slices), 0.0);
    std::vector<const ggml_fp16_t *> slice_others(size_t(n_slices), nullptr);
    for (uint32_t g = 0; g < n_groups; ++g) {
        const uint32_t g_toks = std::min<uint32_t>(128, n_tokens - g * 128u);
        for (int s = 0; s < n_slices; ++s) {
            const uint8_t * rec = slice_records[s] + size_t(g) * group_stride_bytes;
            slice_base[s] = wl_kvarn_record_eps_base(rec, record_dim, bits, &slice_others[s]);
            for (uint32_t tb = 0; tb < g_toks; tb += 8) {
                const int cnt = int(std::min<uint32_t>(8, g_toks - tb));
                float tmp[8 * 128];
                wl_kvarn_dequant_k_slice_8(rec, record_dim, bits, int(tb), cnt, tmp);
                for (int t = 0; t < cnt; ++t) {
                    std::memcpy(
                        deq.data() + size_t(g * 128u + tb + t) * dim + size_t(s) * record_dim,
                        tmp + size_t(t) * record_dim,
                        size_t(record_dim) * sizeof(float));
                }
            }
        }
        for (uint32_t t = 0; t < g_toks; ++t) {
            const uint32_t tid = g * 128u + t;
            if (exact_rot_f32_keys) {
                const float * ex = exact_rot_f32_keys + size_t(tid) * dim;
                const float * dq = deq.data() + size_t(tid) * dim;
                double e2 = 0.0;
                for (uint32_t d = 0; d < dim; ++d) {
                    const double diff = double(ex[d]) - double(dq[d]);
                    e2 += diff * diff;
                }
                eps[tid] = float(std::sqrt(e2) * 1.001 + 1e-6);
            } else {
                double tok_eps_sq = 0.0;
                for (int s = 0; s < n_slices; ++s) {
                    const double oth = std::fabs(double(wl_fp16_to_fp32(slice_others[s][t])));
                    const double es  = (oth * 1.002) * slice_base[s];
                    tok_eps_sq += es * es;
                }
                eps[tid] = float(std::sqrt(tok_eps_sq) * 1.01 + 1e-4);
            }
        }
    }

    for (uint32_t t = 0; t < n_tail_tokens; ++t) {
        const uint32_t tid = n_tokens + t;
        const ggml_fp16_t * src = tail_f16_rot + size_t(t) * dim;
        float * dst = deq.data() + size_t(tid) * dim;
        for (uint32_t d = 0; d < dim; ++d) {
            dst[d] = wl_fp16_to_fp32(src[d]);
        }
        if (exact_rot_f32_keys) {
            const float * ex = exact_rot_f32_keys + size_t(tid) * dim;
            double e2 = 0.0;
            for (uint32_t d = 0; d < dim; ++d) {
                const double diff = double(ex[d]) - double(dst[d]);
                e2 += diff * diff;
            }
            eps[tid] = float(std::sqrt(e2) * 1.001 + 1e-6);
        } else {
            eps[tid] = wukong_louver_quant_eps_f16(src, int(dim));
        }
    }

    wukong_louver_build_head_f32(index, kv_head, deq.data(), total, positions, eps.data());
}

void wukong_louver_append_head_f32(
        wukong_louver_index & index,
        uint32_t kv_head,
        const float * new_keys,
        uint32_t m_tokens,
        const int32_t * new_positions,
        const float * eps_q_per_token) {
    GGML_ASSERT(kv_head < index.heads.size());
    if (m_tokens == 0) {
        return;
    }
    auto & hd = index.heads[kv_head];
    const uint32_t B       = index.config.block_size;
    const uint32_t dim     = index.config.head_dim;
    const bool     has_box = index.config.store_box_bounds;
    const uint32_t old_n   = hd.n_tokens;
    const uint32_t new_n   = old_n + m_tokens;
    const uint32_t old_c   = hd.n_clusters;
    const uint32_t new_c   = (new_n + B - 1) / B;

    hd.token_pos.resize(new_n);
    hd.token_valid.resize(new_n, 1);
    for (uint32_t i = 0; i < m_tokens; ++i) {
        hd.token_pos[old_n + i]   = new_positions ? new_positions[i] : int32_t(old_n + i);
        hd.token_valid[old_n + i] = 1;
    }

    if (new_c > old_c) {
        auto grow_aligned = [&](wukong_louver_aligned_f32 & buf, size_t new_elems) {
            wukong_louver_aligned_f32 tmp;
            tmp.resize_zero(new_elems);
            if (!buf.empty()) {
                std::memcpy(tmp.data(), buf.data(), buf.size() * sizeof(float));
            }
            buf = std::move(tmp);
        };
        grow_aligned(hd.leaf_centroids, size_t(new_c) * dim);
        grow_aligned(hd.leaf_radii,     new_c);
        grow_aligned(hd.leaf_sub_radii, size_t(new_c) * WUKONG_LOUVER_N_SUB);
        grow_aligned(hd.leaf_eps_q,     new_c);
        if (has_box) {
            grow_aligned(hd.leaf_box_mid,  size_t(new_c) * dim);
            grow_aligned(hd.leaf_box_half, size_t(new_c) * dim);
        }
        hd.leaf_start.resize(new_c, 0);
        hd.leaf_count.resize(new_c, 0);
        hd.leaf_min_pos.resize(new_c, std::numeric_limits<int32_t>::max());
        hd.leaf_max_pos.resize(new_c, std::numeric_limits<int32_t>::min());
        hd.leaf_dirty.resize(new_c, 0);
    }

    hd.n_tokens   = new_n;
    hd.n_clusters = new_c;

    // Incrementally update partial trailing cluster (if any) and newly added clusters
    uint32_t cursor = old_n;
    while (cursor < new_n) {
        const uint32_t c         = cursor / B;
        const uint32_t c_start   = c * B;
        const uint32_t c_new_end = std::min(new_n, c_start + B);
        const uint32_t prev_cnt  = hd.leaf_count[c];
        const uint32_t add_cnt   = c_new_end - cursor;

        hd.leaf_start[c] = c_start;
        hd.leaf_count[c] = uint16_t(c_new_end - c_start);

        if (prev_cnt == 0) {
            // Fresh cluster wholly inside new_keys
            const uint32_t local_off = cursor - old_n;
            // Temporarily summarize relative to local_off
            float * cent = hd.leaf_centroids.data() + size_t(c) * dim;
            std::memset(cent, 0, size_t(dim) * sizeof(float));
            alignas(WL_ALIGN) float bmin[WUKONG_LOUVER_MAX_DIM];
            alignas(WL_ALIGN) float bmax[WUKONG_LOUVER_MAX_DIM];
            int32_t min_p = std::numeric_limits<int32_t>::max();
            int32_t max_p = std::numeric_limits<int32_t>::min();
            float max_eps = 0.0f;

            for (uint32_t i = 0; i < add_cnt; ++i) {
                const float * k = new_keys + size_t(local_off + i) * dim;
                if (i == 0) {
                    std::memcpy(bmin, k, size_t(dim) * sizeof(float));
                    std::memcpy(bmax, k, size_t(dim) * sizeof(float));
                } else {
                    for (uint32_t d = 0; d < dim; ++d) {
                        bmin[d] = std::min(bmin[d], k[d]);
                        bmax[d] = std::max(bmax[d], k[d]);
                    }
                }
                for (uint32_t d = 0; d < dim; ++d) {
                    cent[d] += k[d];
                }
                const int32_t p = hd.token_pos[cursor + i];
                min_p = std::min(min_p, p);
                max_p = std::max(max_p, p);
                if (eps_q_per_token) {
                    max_eps = std::max(max_eps, eps_q_per_token[local_off + i]);
                }
            }
            const float inv = 1.0f / float(add_cnt);
            for (uint32_t d = 0; d < dim; ++d) {
                cent[d] *= inv;
            }
            float max_r2 = 0.0f, max_k2 = 0.0f;
            float max_sub_r2[WUKONG_LOUVER_N_SUB] = {};
            float max_sub_k2[WUKONG_LOUVER_N_SUB] = {};
            const uint32_t sub_dim = dim / WUKONG_LOUVER_N_SUB;
            for (uint32_t i = 0; i < add_cnt; ++i) {
                const float * k = new_keys + size_t(local_off + i) * dim;
                float r2 = 0.0f, k2 = 0.0f;
                for (uint32_t sb = 0; sb < WUKONG_LOUVER_N_SUB; ++sb) {
                    const uint32_t d0 = sb * sub_dim;
                    const uint32_t d1 = (sb + 1u == WUKONG_LOUVER_N_SUB) ? dim : (d0 + sub_dim);
                    float sr2 = 0.0f, sk2 = 0.0f;
                    for (uint32_t d = d0; d < d1; ++d) {
                        const float df = k[d] - cent[d];
                        sr2 += df * df;
                        sk2 += k[d] * k[d];
                    }
                    max_sub_r2[sb] = std::max(max_sub_r2[sb], sr2);
                    max_sub_k2[sb] = std::max(max_sub_k2[sb], sk2);
                    r2 += sr2;
                    k2 += sk2;
                }
                max_r2 = std::max(max_r2, r2);
                max_k2 = std::max(max_k2, k2);
            }
            hd.leaf_radii[c]   = std::sqrt(max_r2) * (1.0f + 1e-5f) + 1e-4f * std::sqrt(max_k2) + 1e-6f;
            float * lsr = hd.leaf_sub_radii.data() + size_t(c) * WUKONG_LOUVER_N_SUB;
            for (uint32_t sb = 0; sb < WUKONG_LOUVER_N_SUB; ++sb) {
                lsr[sb] = std::sqrt(max_sub_r2[sb]) * (1.0f + 1e-5f) + 1e-4f * std::sqrt(max_sub_k2[sb]) + 1e-6f;
            }
            hd.leaf_eps_q[c]   = max_eps;
            hd.leaf_min_pos[c] = min_p;
            hd.leaf_max_pos[c] = max_p;
            hd.leaf_dirty[c]   = 0;
            if (has_box) {
                float * mid  = hd.leaf_box_mid.data()  + size_t(c) * dim;
                float * half = hd.leaf_box_half.data() + size_t(c) * dim;
                for (uint32_t d = 0; d < dim; ++d) {
                    const float m = 0.5f * (bmin[d] + bmax[d]);
                    const float h = 0.5f * (bmax[d] - bmin[d]);
                    const float ma = std::max(std::fabs(bmin[d]), std::fabs(bmax[d]));
                    mid[d]  = m;
                    half[d] = h * (1.0f + 1e-5f) + 2e-5f * ma + 1e-6f;
                }
            }
        } else {
            // Merge new tokens into an existing partial boundary cluster via triangle inequality + AABB union!
            float * old_cent = hd.leaf_centroids.data() + size_t(c) * dim;
            alignas(WL_ALIGN) float merged_cent[WUKONG_LOUVER_MAX_DIM];
            const float tot = float(prev_cnt + add_cnt);
            for (uint32_t d = 0; d < dim; ++d) {
                merged_cent[d] = old_cent[d] * float(prev_cnt);
            }
            const uint32_t local_off = cursor - old_n;
            int32_t min_p = hd.leaf_min_pos[c];
            int32_t max_p = hd.leaf_max_pos[c];
            float max_eps = hd.leaf_eps_q[c];

            for (uint32_t i = 0; i < add_cnt; ++i) {
                const float * k = new_keys + size_t(local_off + i) * dim;
                for (uint32_t d = 0; d < dim; ++d) {
                    merged_cent[d] += k[d];
                }
                const int32_t p = hd.token_pos[cursor + i];
                min_p = std::min(min_p, p);
                max_p = std::max(max_p, p);
                if (eps_q_per_token) {
                    max_eps = std::max(max_eps, eps_q_per_token[local_off + i]);
                }
            }
            for (uint32_t d = 0; d < dim; ++d) {
                merged_cent[d] /= tot;
            }
            // Conservative radius around merged_cent via triangle inequality on old_cent
            const uint32_t sub_dim = dim / WUKONG_LOUVER_N_SUB;
            float * lsr = hd.leaf_sub_radii.data() + size_t(c) * WUKONG_LOUVER_N_SUB;
            float new_sub_r[WUKONG_LOUVER_N_SUB] = {};
            float shift2 = 0.0f;
            for (uint32_t sb = 0; sb < WUKONG_LOUVER_N_SUB; ++sb) {
                const uint32_t d0 = sb * sub_dim;
                const uint32_t d1 = (sb + 1u == WUKONG_LOUVER_N_SUB) ? dim : (d0 + sub_dim);
                float ssh2 = 0.0f;
                for (uint32_t d = d0; d < d1; ++d) {
                    const float df = merged_cent[d] - old_cent[d];
                    ssh2 += df * df;
                }
                new_sub_r[sb] = std::sqrt(ssh2) + lsr[sb];
                shift2 += ssh2;
            }
            float new_r = std::sqrt(shift2) + hd.leaf_radii[c];
            float max_k2 = 0.0f;
            float max_sub_k2[WUKONG_LOUVER_N_SUB] = {};
            for (uint32_t i = 0; i < add_cnt; ++i) {
                const float * k = new_keys + size_t(local_off + i) * dim;
                float r2 = 0.0f, k2 = 0.0f;
                for (uint32_t sb = 0; sb < WUKONG_LOUVER_N_SUB; ++sb) {
                    const uint32_t d0 = sb * sub_dim;
                    const uint32_t d1 = (sb + 1u == WUKONG_LOUVER_N_SUB) ? dim : (d0 + sub_dim);
                    float sr2 = 0.0f, sk2 = 0.0f;
                    for (uint32_t d = d0; d < d1; ++d) {
                        const float df = k[d] - merged_cent[d];
                        sr2 += df * df;
                        sk2 += k[d] * k[d];
                    }
                    new_sub_r[sb]  = std::max(new_sub_r[sb], std::sqrt(sr2));
                    max_sub_k2[sb] = std::max(max_sub_k2[sb], sk2);
                    r2 += sr2;
                    k2 += sk2;
                }
                new_r  = std::max(new_r, std::sqrt(r2));
                max_k2 = std::max(max_k2, k2);
            }
            std::memcpy(old_cent, merged_cent, size_t(dim) * sizeof(float));
            hd.leaf_radii[c]   = new_r * (1.0f + 1e-5f) + 1e-4f * std::sqrt(max_k2) + 1e-6f;
            for (uint32_t sb = 0; sb < WUKONG_LOUVER_N_SUB; ++sb) {
                lsr[sb] = new_sub_r[sb] * (1.0f + 1e-5f) + 1e-4f * std::sqrt(max_sub_k2[sb]) + 1e-6f;
            }
            hd.leaf_eps_q[c]   = max_eps;
            hd.leaf_min_pos[c] = min_p;
            hd.leaf_max_pos[c] = max_p;
            hd.leaf_dirty[c]   = 0;

            if (has_box) {
                float * mid  = hd.leaf_box_mid.data()  + size_t(c) * dim;
                float * half = hd.leaf_box_half.data() + size_t(c) * dim;
                for (uint32_t d = 0; d < dim; ++d) {
                    float bmin = mid[d] - half[d];
                    float bmax = mid[d] + half[d];
                    for (uint32_t i = 0; i < add_cnt; ++i) {
                        const float v = new_keys[size_t(local_off + i) * dim + d];
                        bmin = std::min(bmin, v);
                        bmax = std::max(bmax, v);
                    }
                    const float ma = std::max(std::fabs(bmin), std::fabs(bmax));
                    mid[d]  = 0.5f * (bmin + bmax);
                    half[d] = 0.5f * (bmax - bmin) * (1.0f + 1e-5f) + 2e-5f * ma + 1e-6f;
                }
            }
        }
        cursor = c_new_end;
    }

    wukong_louver_rebuild_super(index, kv_head);
}

void wukong_louver_append_head_kvarn_group(
        wukong_louver_index & index,
        uint32_t kv_head,
        const uint8_t * const * slice_group_records,
        int record_dim,
        int bits,
        int n_slices,
        uint32_t valid_tokens_in_group,
        const int32_t * positions,
        const float * exact_rot_f32_group) {
    const uint32_t dim = uint32_t(record_dim * n_slices);
    GGML_ASSERT(dim == index.config.head_dim);
    std::vector<float> deq(size_t(valid_tokens_in_group) * dim);
    std::vector<float> eps(valid_tokens_in_group);
    std::vector<double> slice_base(size_t(n_slices), 0.0);
    std::vector<const ggml_fp16_t *> slice_others(size_t(n_slices), nullptr);
    for (int s = 0; s < n_slices; ++s) {
        slice_base[s] = wl_kvarn_record_eps_base(slice_group_records[s], record_dim, bits, &slice_others[s]);
        for (uint32_t tb = 0; tb < valid_tokens_in_group; tb += 8) {
            const int cnt = int(std::min<uint32_t>(8, valid_tokens_in_group - tb));
            float tmp[8 * 128];
            wl_kvarn_dequant_k_slice_8(slice_group_records[s], record_dim, bits, int(tb), cnt, tmp);
            for (int t = 0; t < cnt; ++t) {
                std::memcpy(
                    deq.data() + size_t(tb + t) * dim + size_t(s) * record_dim,
                    tmp + size_t(t) * record_dim,
                    size_t(record_dim) * sizeof(float));
            }
        }
    }
    for (uint32_t t = 0; t < valid_tokens_in_group; ++t) {
        if (exact_rot_f32_group) {
            const float * ex = exact_rot_f32_group + size_t(t) * dim;
            const float * dq = deq.data() + size_t(t) * dim;
            double e2 = 0.0;
            for (uint32_t d = 0; d < dim; ++d) {
                const double diff = double(ex[d]) - double(dq[d]);
                e2 += diff * diff;
            }
            eps[t] = float(std::sqrt(e2) * 1.001 + 1e-6);
        } else {
            double tok_eps_sq = 0.0;
            for (int s = 0; s < n_slices; ++s) {
                const double oth = std::fabs(double(wl_fp16_to_fp32(slice_others[s][t])));
                const double es  = (oth * 1.002) * slice_base[s];
                tok_eps_sq += es * es;
            }
            eps[t] = float(std::sqrt(tok_eps_sq) * 1.01 + 1e-4);
        }
    }
    wukong_louver_append_head_f32(index, kv_head, deq.data(), valid_tokens_in_group, positions, eps.data());
}

void wukong_louver_rollback_head_f32(
        wukong_louver_index & index,
        uint32_t kv_head,
        uint32_t new_n_tokens,
        const float * surviving_keys_f32) {
    GGML_ASSERT(kv_head < index.heads.size());
    auto & hd = index.heads[kv_head];
    if (new_n_tokens >= hd.n_tokens) {
        return;
    }
    if (new_n_tokens == 0) {
        hd.clear();
        return;
    }
    const uint32_t B     = index.config.block_size;
    const uint32_t dim   = index.config.head_dim;
    const uint32_t new_c = (new_n_tokens + B - 1) / B;

    hd.n_tokens = new_n_tokens;
    hd.token_pos.resize(new_n_tokens);
    hd.token_valid.resize(new_n_tokens);
    hd.n_clusters = new_c;
    hd.leaf_start.resize(new_c);
    hd.leaf_count.resize(new_c);
    hd.leaf_min_pos.resize(new_c);
    hd.leaf_max_pos.resize(new_c);
    hd.leaf_dirty.resize(new_c);

    // Shrink logical cluster vector sizes cleanly
    auto shrink = [&](wukong_louver_aligned_f32 & buf, size_t keep) {
        if (!buf.empty() && keep < buf.size()) {
            wukong_louver_aligned_f32 tmp;
            tmp.resize_zero(keep);
            std::memcpy(tmp.data(), buf.data(), keep * sizeof(float));
            buf = std::move(tmp);
        }
    };
    shrink(hd.leaf_centroids, size_t(new_c) * dim);
    shrink(hd.leaf_radii,     new_c);
    shrink(hd.leaf_sub_radii, size_t(new_c) * WUKONG_LOUVER_N_SUB);
    shrink(hd.leaf_eps_q,     new_c);
    if (index.config.store_box_bounds) {
        shrink(hd.leaf_box_mid,  size_t(new_c) * dim);
        shrink(hd.leaf_box_half, size_t(new_c) * dim);
    }

    const uint32_t last_c   = new_c - 1;
    const uint32_t last_cnt = new_n_tokens - last_c * B;
    if (last_cnt < B) {
        hd.leaf_count[last_c] = uint16_t(last_cnt);
        if (surviving_keys_f32) {
            wl_summarize_leaf_from_f32(
                hd, last_c, dim, index.config.store_box_bounds,
                surviving_keys_f32, nullptr, hd.leaf_eps_q[last_c]);
        } else {
            // Note: existing enclosing ball/box already contains the subset of surviving keys!
            // Keep existing conservative summary valid and update max_pos.
            int32_t min_p = std::numeric_limits<int32_t>::max();
            int32_t max_p = std::numeric_limits<int32_t>::min();
            for (uint32_t t = last_c * B; t < new_n_tokens; ++t) {
                if (hd.token_valid[t]) {
                    min_p = std::min(min_p, hd.token_pos[t]);
                    max_p = std::max(max_p, hd.token_pos[t]);
                }
            }
            hd.leaf_min_pos[last_c] = min_p;
            hd.leaf_max_pos[last_c] = max_p;
            hd.leaf_dirty[last_c]   = 1;
        }
    }
    wukong_louver_rebuild_super(index, kv_head);
}

void wukong_louver_evict_pos_range(
        wukong_louver_index & index,
        uint32_t kv_head,
        int32_t p0,
        int32_t p1) {
    GGML_ASSERT(kv_head < index.heads.size());
    auto & hd = index.heads[kv_head];
    const int32_t hi = p1 < 0 ? std::numeric_limits<int32_t>::max() : p1;
    bool changed = false;

    for (uint32_t c = 0; c < hd.n_clusters; ++c) {
        if (hd.leaf_count[c] == 0) {
            continue;
        }
        if (hd.leaf_max_pos[c] < p0 || hd.leaf_min_pos[c] >= hi) {
            continue;
        }
        const uint32_t beg = hd.leaf_start[c];
        const uint32_t end = std::min<uint32_t>(hd.n_tokens, beg + hd.leaf_count[c]);
        uint16_t live = 0;
        int32_t min_p = std::numeric_limits<int32_t>::max();
        int32_t max_p = std::numeric_limits<int32_t>::min();
        bool cluster_hit = false;
        for (uint32_t t = beg; t < end; ++t) {
            if (!hd.token_valid[t]) {
                continue;
            }
            if (hd.token_pos[t] >= p0 && hd.token_pos[t] < hi) {
                hd.token_valid[t] = 0;
                hd.token_pos[t]   = -1;
                cluster_hit = true;
            } else {
                ++live;
                min_p = std::min(min_p, hd.token_pos[t]);
                max_p = std::max(max_p, hd.token_pos[t]);
            }
        }
        if (cluster_hit) {
            changed = true;
            if (live == 0) {
                hd.leaf_count[c] = 0;
                hd.leaf_radii[c] = 0.0f;
                hd.leaf_dirty[c] = 0;
            } else {
                // Keep leaf_count spanning the cluster slot window; mark dirty so tighter bounds can be rebuilt lazily
                hd.leaf_min_pos[c] = min_p;
                hd.leaf_max_pos[c] = max_p;
                hd.leaf_dirty[c]   = 1;
            }
        }
    }
    if (changed) {
        wukong_louver_rebuild_super(index, kv_head);
    }
}

void wukong_louver_mark_pos_dirty(
        wukong_louver_index & index,
        uint32_t kv_head,
        int32_t p0,
        int32_t p1) {
    GGML_ASSERT(kv_head < index.heads.size());
    auto & hd = index.heads[kv_head];
    const int32_t hi = p1 < 0 ? std::numeric_limits<int32_t>::max() : p1;
    for (uint32_t c = 0; c < hd.n_clusters; ++c) {
        if (hd.leaf_count[c] == 0) {
            continue;
        }
        if (hd.leaf_max_pos[c] >= p0 && hd.leaf_min_pos[c] < hi) {
            hd.leaf_dirty[c] = 1;
            const uint32_t s = c / index.config.super_fanout;
            if (s < hd.super_dirty.size()) {
                hd.super_dirty[s] = 1;
            }
        }
    }
}

void wukong_louver_recompute_dirty_f32(
        wukong_louver_index & index,
        uint32_t kv_head,
        const float * keys_f32) {
    GGML_ASSERT(kv_head < index.heads.size());
    auto & hd = index.heads[kv_head];
    bool any = false;
    for (uint32_t c = 0; c < hd.n_clusters; ++c) {
        if (hd.leaf_dirty[c]) {
            wl_summarize_leaf_from_f32(
                hd, c, index.config.head_dim, index.config.store_box_bounds,
                keys_f32, nullptr, hd.leaf_eps_q[c]);
            any = true;
        }
    }
    if (any) {
        wukong_louver_rebuild_super(index, kv_head);
    }
}

// ============================================================================
// Threshold Calibration & Hierarchical Range Search
// ============================================================================

static inline void wl_compute_q_sub_norms(const float * q, int dim, float out_sub[WUKONG_LOUVER_N_SUB]) {
    const int sub_dim = dim / int(WUKONG_LOUVER_N_SUB);
    for (int sb = 0; sb < int(WUKONG_LOUVER_N_SUB); ++sb) {
        const int d0  = sb * sub_dim;
        const int len = (sb + 1 == int(WUKONG_LOUVER_N_SUB)) ? (dim - d0) : sub_dim;
        out_sub[sb] = wukong_louver_norm2_f32(q + d0, len);
    }
}

static inline bool wl_cluster_passes(
        const wukong_louver_config & cfg,
        const float * q,
        const float * q_abs,
        float q_norm,
        const float * q_sub_norms,
        const float * cent,
        float radius,
        const float * sub_radii,
        float eps_q,
        const float * box_mid,
        const float * box_half,
        float tau,
        bool inflate_eps_q) {
    const float eps_term = inflate_eps_q ? (q_norm * eps_q) : 0.0f;
    if (cfg.bound_mode == WUKONG_LOUVER_BOUND_BALL || cfg.bound_mode == WUKONG_LOUVER_BOUND_BALL_BOX || !cfg.store_box_bounds) {
        const float dot_c = wukong_louver_dot_f32(q, cent, int(cfg.head_dim));
        float u_ball = dot_c + q_norm * radius + eps_term;
        if (q_sub_norms && sub_radii) {
#if WUKONG_LOUVER_AVX2 || WUKONG_LOUVER_SSE2
            const float sub_r_dot = wl_hsum_ps(_mm_mul_ps(_mm_loadu_ps(q_sub_norms), _mm_loadu_ps(sub_radii)));
#else
            float sub_r_dot = 0.0f;
            for (uint32_t sb = 0; sb < WUKONG_LOUVER_N_SUB; ++sb) {
                sub_r_dot += q_sub_norms[sb] * sub_radii[sb];
            }
#endif
            u_ball = std::min(u_ball, dot_c + sub_r_dot + eps_term);
        }
        if (u_ball < tau) {
            return false;
        }
        if (cfg.bound_mode == WUKONG_LOUVER_BOUND_BALL || !cfg.store_box_bounds) {
            return true;
        }
    }
    const float u_box = wl_box_bound_f32(q, q_abs, box_mid, box_half, int(cfg.head_dim)) + eps_term;
    return u_box >= tau;
}

float wukong_louver_calibrate_threshold(
        const wukong_louver_index & index,
        uint32_t kv_head,
        const float * q,
        float scale,
        const wukong_louver_thresh_config & tcfg,
        const float * sample_keys_f32,
        uint32_t n_sample_stride_keys) {
    if (tcfg.mode == WUKONG_LOUVER_THRESH_EXPLICIT) {
        return tcfg.explicit_tau;
    }
    const auto & hd = index.heads[kv_head];
    const uint32_t dim = index.config.head_dim;

    // Proven theorem: for every non-empty cluster, <q, c_g> = mean_{k in C_g} <q, k> <= max_{k in C_g} <q, k>!
    // So m_lb = max_g <q, c_g> is ALWAYS a free, valid lower bound on max_k <q, k>!
    float m_lb = -std::numeric_limits<float>::infinity();
    for (uint32_t c = 0; c < hd.n_clusters; ++c) {
        if (hd.leaf_count[c] == 0) {
            continue;
        }
        const float d = wukong_louver_dot_f32(q, hd.leaf_centroids.data() + size_t(c) * dim, int(dim));
        m_lb = std::max(m_lb, d);
    }

    if ((tcfg.mode == WUKONG_LOUVER_THRESH_SAMPLE_MAX || tcfg.mode == WUKONG_LOUVER_THRESH_RUNNING_MAX) &&
        sample_keys_f32 != nullptr && n_sample_stride_keys > 0) {
        const uint32_t stride = std::max<uint32_t>(1, tcfg.sample_stride);
        for (uint32_t t = 0; t < n_sample_stride_keys; t += stride) {
            if (t < hd.token_valid.size() && !hd.token_valid[t]) {
                continue;
            }
            const float d = wukong_louver_dot_f32(q, sample_keys_f32 + size_t(t) * dim, int(dim));
            m_lb = std::max(m_lb, d);
        }
    }

    if (!std::isfinite(m_lb)) {
        return -std::numeric_limits<float>::infinity();
    }

    float drop = tcfg.logit_drop;
    if (tcfg.mode == WUKONG_LOUVER_THRESH_TOP_P_BUDGET && kv_head < index.adaptive_logit_drop.size()) {
        drop = std::clamp(index.adaptive_logit_drop[kv_head], tcfg.min_logit_drop, tcfg.max_logit_drop);
    }
    const float inv_scale = scale > 0.0f ? (1.0f / scale) : 1.0f;
    return m_lb - drop * inv_scale;
}

void wukong_louver_search_candidates(
        const wukong_louver_index & index,
        uint32_t kv_head,
        const float * q,
        float tau,
        bool inflate_eps_q,
        std::vector<uint32_t> & out_candidates,
        wukong_louver_search_stats * out_stats) {
    GGML_ASSERT(kv_head < index.heads.size());
    out_candidates.clear();
    const auto & hd = index.heads[kv_head];
    const uint32_t dim    = index.config.head_dim;
    const uint32_t fanout = index.config.super_fanout;

    wukong_louver_search_stats st;
    st.total_tokens = hd.n_tokens;
    st.tau_used     = tau;
    st.leaf_total   = hd.n_clusters;
    st.super_total  = hd.n_super;

    if (hd.n_tokens == 0) {
        if (out_stats) {
            *out_stats = st;
        }
        return;
    }

    // Dynamic dense fallback when n_kv < crossover
    if (hd.n_tokens < index.config.crossover_n_kv) {
        st.used_dense_fallback = true;
        st.super_passed        = hd.n_super;
        st.leaf_passed         = hd.n_clusters;
        out_candidates.reserve(hd.n_tokens);
        for (uint32_t t = 0; t < hd.n_tokens; ++t) {
            if (hd.token_valid[t]) {
                out_candidates.push_back(t);
            }
        }
        st.candidates_scanned = uint32_t(out_candidates.size());
        if (out_stats) {
            *out_stats = st;
        }
        return;
    }

    alignas(WL_ALIGN) float q_abs[WUKONG_LOUVER_MAX_DIM];
    wukong_louver_abs_f32(q_abs, q, int(dim));
    const float q_norm = wukong_louver_norm2_f32(q, int(dim));
    float q_sub_norms[WUKONG_LOUVER_N_SUB];
    wl_compute_q_sub_norms(q, int(dim), q_sub_norms);
    st.q_norm = q_norm;

    const bool use_super = hd.n_super >= 2;
    for (uint32_t s = 0; s < (use_super ? hd.n_super : 1u); ++s) {
        const uint32_t c_begin = use_super ? (s * fanout) : 0u;
        const uint32_t c_end   = use_super ? std::min(hd.n_clusters, c_begin + fanout) : hd.n_clusters;

        if (use_super) {
            if (hd.super_valid[s] == 0) {
                continue;
            }
            const bool super_pinned = index.config.pin_sink_block &&
                (hd.leaf_start[c_begin] < index.config.sink_tokens);
            const bool ok = super_pinned || wl_cluster_passes(
                index.config, q, q_abs, q_norm, q_sub_norms,
                hd.super_centroids.data() + size_t(s) * dim,
                hd.super_radii[s],
                hd.super_sub_radii.data() + size_t(s) * WUKONG_LOUVER_N_SUB,
                hd.super_eps_q[s],
                index.config.store_box_bounds ? (hd.super_box_mid.data()  + size_t(s) * dim) : nullptr,
                index.config.store_box_bounds ? (hd.super_box_half.data() + size_t(s) * dim) : nullptr,
                tau, inflate_eps_q);
            if (!ok) {
                continue;
            }
            ++st.super_passed;
        }

        for (uint32_t c = c_begin; c < c_end; ++c) {
            if (hd.leaf_count[c] == 0) {
                continue;
            }
            const bool leaf_pinned = index.config.pin_sink_block &&
                (hd.leaf_start[c] < index.config.sink_tokens);
            const bool ok = leaf_pinned || wl_cluster_passes(
                index.config, q, q_abs, q_norm, q_sub_norms,
                hd.leaf_centroids.data() + size_t(c) * dim,
                hd.leaf_radii[c],
                hd.leaf_sub_radii.data() + size_t(c) * WUKONG_LOUVER_N_SUB,
                hd.leaf_eps_q[c],
                index.config.store_box_bounds ? (hd.leaf_box_mid.data()  + size_t(c) * dim) : nullptr,
                index.config.store_box_bounds ? (hd.leaf_box_half.data() + size_t(c) * dim) : nullptr,
                tau, inflate_eps_q);
            if (!ok) {
                continue;
            }
            ++st.leaf_passed;
            const uint32_t beg = hd.leaf_start[c];
            const uint32_t end = std::min<uint32_t>(hd.n_tokens, beg + hd.leaf_count[c]);
            for (uint32_t t = beg; t < end; ++t) {
                if (hd.token_valid[t]) {
                    out_candidates.push_back(t);
                }
            }
        }
    }

    st.candidates_scanned = uint32_t(out_candidates.size());
    if (out_stats) {
        *out_stats = st;
    }
}

// ============================================================================
// Online Softmax Helper & Sparse / Dense Attention Implementations
// ============================================================================

struct wl_online_softmax_state {
    float m = -std::numeric_limits<float>::infinity();
    float l = 0.0f;
    alignas(WL_ALIGN) float acc[WUKONG_LOUVER_MAX_DIM] = {};

    inline void update_f32(float logit, const float * v, int dim) {
        if (logit > m) {
            const float rescale = std::isfinite(m) ? std::exp(m - logit) : 0.0f;
#if WUKONG_LOUVER_AVX2
            if (rescale != 0.0f) {
                const __m256 vres = _mm256_set1_ps(rescale);
                int d = 0;
                for (; d + 15 < dim; d += 16) {
                    _mm256_store_ps(acc + d,     _mm256_fmadd_ps(_mm256_load_ps(acc + d),     vres, _mm256_loadu_ps(v + d)));
                    _mm256_store_ps(acc + d + 8, _mm256_fmadd_ps(_mm256_load_ps(acc + d + 8), vres, _mm256_loadu_ps(v + d + 8)));
                }
                for (; d + 7 < dim; d += 8) {
                    _mm256_store_ps(acc + d, _mm256_fmadd_ps(_mm256_load_ps(acc + d), vres, _mm256_loadu_ps(v + d)));
                }
                for (; d < dim; ++d) {
                    acc[d] = acc[d] * rescale + v[d];
                }
            } else {
                std::memcpy(acc, v, size_t(dim) * sizeof(float));
            }
#else
            if (rescale != 0.0f) {
                wl_rescale_acc_f32(acc, rescale, dim);
            }
            wl_accum_v_f32(acc, v, 1.0f, dim);
#endif
            l = l * rescale + 1.0f;
            m = logit;
        } else {
            const float w = std::exp(logit - m);
            l += w;
            wl_accum_v_f32(acc, v, w, dim);
        }
    }

    inline void update_f16(float logit, const ggml_fp16_t * v, int dim) {
        if (logit > m) {
            const float rescale = std::isfinite(m) ? std::exp(m - logit) : 0.0f;
#if WUKONG_LOUVER_AVX2
            if (rescale != 0.0f) {
                const __m256 vres = _mm256_set1_ps(rescale);
                int d = 0;
                for (; d + 15 < dim; d += 16) {
                    _mm256_store_ps(acc + d,     _mm256_fmadd_ps(_mm256_load_ps(acc + d),     vres, wl_load_fp16x8(v + d)));
                    _mm256_store_ps(acc + d + 8, _mm256_fmadd_ps(_mm256_load_ps(acc + d + 8), vres, wl_load_fp16x8(v + d + 8)));
                }
                for (; d + 7 < dim; d += 8) {
                    _mm256_store_ps(acc + d, _mm256_fmadd_ps(_mm256_load_ps(acc + d), vres, wl_load_fp16x8(v + d)));
                }
                for (; d < dim; ++d) {
                    acc[d] = acc[d] * rescale + wl_fp16_to_fp32(v[d]);
                }
            } else {
                int d = 0;
                for (; d + 15 < dim; d += 16) {
                    _mm256_store_ps(acc + d,     wl_load_fp16x8(v + d));
                    _mm256_store_ps(acc + d + 8, wl_load_fp16x8(v + d + 8));
                }
                for (; d + 7 < dim; d += 8) {
                    _mm256_store_ps(acc + d, wl_load_fp16x8(v + d));
                }
                for (; d < dim; ++d) {
                    acc[d] = wl_fp16_to_fp32(v[d]);
                }
            }
#else
            if (rescale != 0.0f) {
                wl_rescale_acc_f32(acc, rescale, dim);
            }
            wl_accum_v_f16(acc, v, 1.0f, dim);
#endif
            l = l * rescale + 1.0f;
            m = logit;
        } else {
            const float w = std::exp(logit - m);
            l += w;
            wl_accum_v_f16(acc, v, w, dim);
        }
    }

    inline void update_q8_0(float logit, const void * v_q8, int dim) {
        if (logit > m) {
            const float rescale = std::isfinite(m) ? std::exp(m - logit) : 0.0f;
            if (rescale != 0.0f) {
                wl_rescale_acc_f32(acc, rescale, dim);
            }
            l = l * rescale + 1.0f;
            m = logit;
            wl_accum_v_q8_0(acc, v_q8, 1.0f, dim);
        } else {
            const float w = std::exp(logit - m);
            l += w;
            wl_accum_v_q8_0(acc, v_q8, w, dim);
        }
    }

    inline void update_q4_0(float logit, const void * v_q4, int dim) {
        if (logit > m) {
            const float rescale = std::isfinite(m) ? std::exp(m - logit) : 0.0f;
            if (rescale != 0.0f) {
                wl_rescale_acc_f32(acc, rescale, dim);
            }
            l = l * rescale + 1.0f;
            m = logit;
            wl_accum_v_q4_0(acc, v_q4, 1.0f, dim);
        } else {
            const float w = std::exp(logit - m);
            l += w;
            wl_accum_v_q4_0(acc, v_q4, w, dim);
        }
    }

    inline void finalize(float * out, int dim) const {
        if (l > 0.0f) {
            const float inv_l = 1.0f / l;
#if WUKONG_LOUVER_AVX2
            const __m256 vinv = _mm256_set1_ps(inv_l);
            int d = 0;
            for (; d + 15 < dim; d += 16) {
                _mm256_storeu_ps(out + d,     _mm256_mul_ps(_mm256_load_ps(acc + d),     vinv));
                _mm256_storeu_ps(out + d + 8, _mm256_mul_ps(_mm256_load_ps(acc + d + 8), vinv));
            }
            for (; d + 7 < dim; d += 8) {
                _mm256_storeu_ps(out + d, _mm256_mul_ps(_mm256_load_ps(acc + d), vinv));
            }
            for (; d < dim; ++d) {
                out[d] = acc[d] * inv_l;
            }
#else
            for (int d = 0; d < dim; ++d) {
                out[d] = acc[d] * inv_l;
            }
#endif
        } else {
            std::memset(out, 0, size_t(dim) * sizeof(float));
        }
    }
};

// Update adaptive TOP_P_BUDGET logit_drop controller after observing scan fraction
static void wl_update_adaptive_budget(
        wukong_louver_index & index,
        uint32_t kv_head,
        const wukong_louver_thresh_config & tcfg,
        double scan_frac) {
    if (tcfg.mode != WUKONG_LOUVER_THRESH_TOP_P_BUDGET || kv_head >= index.adaptive_logit_drop.size()) {
        return;
    }
    const float err = float(scan_frac - double(tcfg.target_scan_frac));
    // If scanning too much (err > 0), shrink logit_drop to raise tau; if under budget, widen logit_drop
    float next = index.adaptive_logit_drop[kv_head] - 1.5f * err;
    index.adaptive_logit_drop[kv_head] = std::clamp(next, tcfg.min_logit_drop, tcfg.max_logit_drop);
}

// GQA shared-cluster scan helper: evaluates cluster summary ONCE across g <= WUKONG_LOUVER_MAX_GQA
// query heads and builds a bitmask of which query heads need this cluster!
static inline uint32_t wl_gqa_cluster_mask(
        const wukong_louver_config & cfg,
        const float * q_gqa,
        const float * q_abs_gqa,
        const float * q_norm_gqa,
        const float (*q_sub_norms_gqa)[WUKONG_LOUVER_N_SUB],
        uint32_t gqa,
        const float * cent,
        float radius,
        const float * sub_radii,
        float eps_q,
        const float * box_mid,
        const float * box_half,
        const float * tau_gqa,
        bool inflate_eps_q) {
    uint32_t mask = 0;
    for (uint32_t h = 0; h < gqa; ++h) {
        if (wl_cluster_passes(
                cfg,
                q_gqa + size_t(h) * cfg.head_dim,
                q_abs_gqa + size_t(h) * cfg.head_dim,
                q_norm_gqa[h],
                q_sub_norms_gqa ? q_sub_norms_gqa[h] : nullptr,
                cent, radius, sub_radii, eps_q, box_mid, box_half,
                tau_gqa[h], inflate_eps_q)) {
            mask |= (1u << h);
        }
    }
    return mask;
}

template <typename DotFn, typename UpdateVFn>
static void wl_attend_generic(
        wukong_louver_index & index,
        uint32_t kv_head,
        const float * q,
        uint32_t gqa,
        float scale,
        const wukong_louver_thresh_config & tcfg,
        const uint8_t * token_active_mask,
        wukong_louver_search_stats * out_stats,
        DotFn && dot_fn,
        UpdateVFn && update_v_fn,
        float * out_f32) {
    GGML_ASSERT(kv_head < index.heads.size());
    GGML_ASSERT(gqa > 0 && gqa <= WUKONG_LOUVER_MAX_GQA);
    const auto & hd = index.heads[kv_head];
    const uint32_t dim = index.config.head_dim;

    if (hd.n_tokens == 0) {
        std::memset(out_f32, 0, size_t(gqa) * dim * sizeof(float));
        if (out_stats) {
            *out_stats = {};
        }
        return;
    }

    wl_online_softmax_state sm[WUKONG_LOUVER_MAX_GQA];
    wukong_louver_search_stats st;
    st.total_tokens = hd.n_tokens;
    st.leaf_total   = hd.n_clusters;
    st.super_total  = hd.n_super;

    const bool below_crossover = (hd.n_tokens < index.config.crossover_n_kv);
    if (below_crossover) {
        st.used_dense_fallback = true;
        st.super_passed        = hd.n_super;
        st.leaf_passed         = hd.n_clusters;
        for (uint32_t t = 0; t < hd.n_tokens; ++t) {
            if (!hd.token_valid[t] || (token_active_mask && !token_active_mask[t])) {
                continue;
            }
            ++st.candidates_scanned;
            ++st.survivors_passed;
            for (uint32_t h = 0; h < gqa; ++h) {
                const float s = dot_fn(q + size_t(h) * dim, t) * scale;
                update_v_fn(sm[h], s, t);
            }
        }
        for (uint32_t h = 0; h < gqa; ++h) {
            sm[h].finalize(out_f32 + size_t(h) * dim, int(dim));
        }
        if (out_stats) {
            *out_stats = st;
        }
        return;
    }

    alignas(WL_ALIGN) float q_abs[WUKONG_LOUVER_MAX_GQA * WUKONG_LOUVER_MAX_DIM];
    float q_norm[WUKONG_LOUVER_MAX_GQA];
    float q_sub_norms[WUKONG_LOUVER_MAX_GQA][WUKONG_LOUVER_N_SUB];
    float tau[WUKONG_LOUVER_MAX_GQA];
    for (uint32_t h = 0; h < gqa; ++h) {
        const float * qh = q + size_t(h) * dim;
        wukong_louver_abs_f32(q_abs + size_t(h) * dim, qh, int(dim));
        q_norm[h] = wukong_louver_norm2_f32(qh, int(dim));
        wl_compute_q_sub_norms(qh, int(dim), q_sub_norms[h]);
        tau[h]    = wukong_louver_calibrate_threshold(index, kv_head, qh, scale, tcfg);
    }
    st.tau_used = tau[0];
    st.q_norm   = q_norm[0];

    const bool use_super = hd.n_super >= 2;
    const uint32_t fanout = index.config.super_fanout;
    const float inv_scale = scale > 0.0f ? (1.0f / scale) : 1.0f;
    const bool dynamic_tau = (tcfg.mode == WUKONG_LOUVER_THRESH_RUNNING_MAX);

    for (uint32_t s = 0; s < (use_super ? hd.n_super : 1u); ++s) {
        const uint32_t c_begin = use_super ? (s * fanout) : 0u;
        const uint32_t c_end   = use_super ? std::min(hd.n_clusters, c_begin + fanout) : hd.n_clusters;
        uint32_t super_mask = (1u << gqa) - 1u;
        if (use_super) {
            if (hd.super_valid[s] == 0) {
                continue;
            }
            const bool super_pinned = index.config.pin_sink_block &&
                (hd.leaf_start[c_begin] < index.config.sink_tokens);
            if (!super_pinned) {
                super_mask = wl_gqa_cluster_mask(
                    index.config, q, q_abs, q_norm, q_sub_norms, gqa,
                    hd.super_centroids.data() + size_t(s) * dim,
                    hd.super_radii[s],
                    hd.super_sub_radii.data() + size_t(s) * WUKONG_LOUVER_N_SUB,
                    hd.super_eps_q[s],
                    index.config.store_box_bounds ? (hd.super_box_mid.data()  + size_t(s) * dim) : nullptr,
                    index.config.store_box_bounds ? (hd.super_box_half.data() + size_t(s) * dim) : nullptr,
                    tau, true);
            }
            if (super_mask == 0) {
                continue;
            }
            ++st.super_passed;
        }

        for (uint32_t c = c_begin; c < c_end; ++c) {
            if (hd.leaf_count[c] == 0) {
                continue;
            }
            const bool leaf_pinned = index.config.pin_sink_block &&
                (hd.leaf_start[c] < index.config.sink_tokens);
            uint32_t leaf_mask = super_mask;
            if (!leaf_pinned) {
                leaf_mask = 0;
                for (uint32_t h = 0; h < gqa; ++h) {
                    if (!(super_mask & (1u << h))) {
                        continue;
                    }
                    if (wl_cluster_passes(
                            index.config,
                            q + size_t(h) * dim,
                            q_abs + size_t(h) * dim,
                            q_norm[h], q_sub_norms[h],
                            hd.leaf_centroids.data() + size_t(c) * dim,
                            hd.leaf_radii[c],
                            hd.leaf_sub_radii.data() + size_t(c) * WUKONG_LOUVER_N_SUB,
                            hd.leaf_eps_q[c],
                            index.config.store_box_bounds ? (hd.leaf_box_mid.data()  + size_t(c) * dim) : nullptr,
                            index.config.store_box_bounds ? (hd.leaf_box_half.data() + size_t(c) * dim) : nullptr,
                            tau[h], true)) {
                        leaf_mask |= (1u << h);
                    }
                }
            }
            if (leaf_mask == 0) {
                continue;
            }
            ++st.leaf_passed;

            const uint32_t beg = hd.leaf_start[c];
            const uint32_t end = std::min<uint32_t>(hd.n_tokens, beg + hd.leaf_count[c]);
            for (uint32_t t = beg; t < end; ++t) {
                if (!hd.token_valid[t] || (token_active_mask && !token_active_mask[t])) {
                    continue;
                }
                ++st.candidates_scanned;
                bool any_passed = false;
                for (uint32_t h = 0; h < gqa; ++h) {
                    if (!(leaf_mask & (1u << h))) {
                        continue;
                    }
                    const float score = dot_fn(q + size_t(h) * dim, t);
                    const float eff_tau = tau[h] - q_norm[h] * hd.leaf_eps_q[c];
                    if (leaf_pinned || score >= eff_tau) {
                        update_v_fn(sm[h], score * scale, t);
                        any_passed = true;
                        if (dynamic_tau) {
                            tau[h] = std::max(tau[h], score - tcfg.logit_drop * inv_scale);
                        }
                    }
                }
                if (any_passed) {
                    ++st.survivors_passed;
                }
            }
        }
    }

    for (uint32_t h = 0; h < gqa; ++h) {
        sm[h].finalize(out_f32 + size_t(h) * dim, int(dim));
    }
    wl_update_adaptive_budget(index, kv_head, tcfg, st.scan_fraction());
    if (out_stats) {
        st.tau_used = tau[0];
        *out_stats  = st;
    }
}

void wukong_louver_attend_f32(
        wukong_louver_index & index,
        uint32_t kv_head,
        const float * q,
        uint32_t gqa,
        float scale,
        const wukong_louver_thresh_config & tcfg,
        const float * keys_f32,
        const float * values_f32,
        float * out_f32,
        const uint8_t * token_active_mask,
        wukong_louver_search_stats * out_stats) {
    const auto & hd = index.heads[kv_head];
    const uint32_t dim = index.config.head_dim;
    if (hd.n_tokens < index.config.crossover_n_kv && !token_active_mask) {
        wukong_louver_dense_attend_f32(q, gqa, int(dim), scale, keys_f32, values_f32, hd.n_tokens, out_f32);
        if (out_stats) {
            *out_stats = { hd.n_super, hd.n_super, hd.n_clusters, hd.n_clusters, hd.n_tokens, hd.n_tokens, hd.n_tokens, 0.0f, 0.0f, true };
        }
        return;
    }
    wl_attend_generic(
        index, kv_head, q, gqa, scale, tcfg, token_active_mask, out_stats,
        [&](const float * qh, uint32_t t) {
            return wukong_louver_dot_f32(qh, keys_f32 + size_t(t) * dim, int(dim));
        },
        [&](wl_online_softmax_state & s, float logit, uint32_t t) {
            s.update_f32(logit, values_f32 + size_t(t) * dim, int(dim));
        },
        out_f32);
}

void wukong_louver_attend_f16(
        wukong_louver_index & index,
        uint32_t kv_head,
        const float * q,
        uint32_t gqa,
        float scale,
        const wukong_louver_thresh_config & tcfg,
        const ggml_fp16_t * keys_f16,
        const ggml_fp16_t * values_f16,
        float * out_f32,
        const uint8_t * token_active_mask,
        wukong_louver_search_stats * out_stats) {
    const auto & hd = index.heads[kv_head];
    const uint32_t dim = index.config.head_dim;
    if (hd.n_tokens < index.config.crossover_n_kv && !token_active_mask) {
        wukong_louver_dense_attend_f16(q, gqa, int(dim), scale, keys_f16, values_f16, hd.n_tokens, out_f32);
        if (out_stats) {
            *out_stats = { hd.n_super, hd.n_super, hd.n_clusters, hd.n_clusters, hd.n_tokens, hd.n_tokens, hd.n_tokens, 0.0f, 0.0f, true };
        }
        return;
    }
    wl_attend_generic(
        index, kv_head, q, gqa, scale, tcfg, token_active_mask, out_stats,
        [&](const float * qh, uint32_t t) {
            return wl_dot_f32_f16(qh, keys_f16 + size_t(t) * dim, int(dim));
        },
        [&](wl_online_softmax_state & s, float logit, uint32_t t) {
            s.update_f16(logit, values_f16 + size_t(t) * dim, int(dim));
        },
        out_f32);
}

void wukong_louver_attend_q8_0(
        wukong_louver_index & index,
        uint32_t kv_head,
        const float * q,
        uint32_t gqa,
        float scale,
        const wukong_louver_thresh_config & tcfg,
        const void * keys_q8_0,
        const void * values_q8_0,
        size_t k_stride_bytes,
        size_t v_stride_bytes,
        float * out_f32,
        const uint8_t * token_active_mask,
        wukong_louver_search_stats * out_stats) {
    const auto & hd = index.heads[kv_head];
    const uint32_t dim = index.config.head_dim;
    if (hd.n_tokens < index.config.crossover_n_kv && !token_active_mask) {
        wukong_louver_dense_attend_q8_0(q, gqa, int(dim), scale, keys_q8_0, values_q8_0, k_stride_bytes, v_stride_bytes, hd.n_tokens, out_f32);
        if (out_stats) {
            *out_stats = { hd.n_super, hd.n_super, hd.n_clusters, hd.n_clusters, hd.n_tokens, hd.n_tokens, hd.n_tokens, 0.0f, 0.0f, true };
        }
        return;
    }
    wl_attend_generic(
        index, kv_head, q, gqa, scale, tcfg, token_active_mask, out_stats,
        [&](const float * qh, uint32_t t) {
            return wl_dot_f32_q8_0(qh, (const uint8_t *) keys_q8_0 + size_t(t) * k_stride_bytes, int(dim));
        },
        [&](wl_online_softmax_state & s, float logit, uint32_t t) {
            s.update_q8_0(logit, (const uint8_t *) values_q8_0 + size_t(t) * v_stride_bytes, int(dim));
        },
        out_f32);
}

void wukong_louver_attend_q4_0(
        wukong_louver_index & index,
        uint32_t kv_head,
        const float * q,
        uint32_t gqa,
        float scale,
        const wukong_louver_thresh_config & tcfg,
        const void * keys_q4_0,
        const void * values_q4_0,
        size_t k_stride_bytes,
        size_t v_stride_bytes,
        float * out_f32,
        const uint8_t * token_active_mask,
        wukong_louver_search_stats * out_stats) {
    const auto & hd = index.heads[kv_head];
    const uint32_t dim = index.config.head_dim;
    if (hd.n_tokens < index.config.crossover_n_kv && !token_active_mask) {
        wukong_louver_dense_attend_q4_0(q, gqa, int(dim), scale, keys_q4_0, values_q4_0, k_stride_bytes, v_stride_bytes, hd.n_tokens, out_f32);
        if (out_stats) {
            *out_stats = { hd.n_super, hd.n_super, hd.n_clusters, hd.n_clusters, hd.n_tokens, hd.n_tokens, hd.n_tokens, 0.0f, 0.0f, true };
        }
        return;
    }
    wl_attend_generic(
        index, kv_head, q, gqa, scale, tcfg, token_active_mask, out_stats,
        [&](const float * qh, uint32_t t) {
            return wl_dot_f32_q4_0(qh, (const uint8_t *) keys_q4_0 + size_t(t) * k_stride_bytes, int(dim));
        },
        [&](wl_online_softmax_state & s, float logit, uint32_t t) {
            s.update_q4_0(logit, (const uint8_t *) values_q4_0 + size_t(t) * v_stride_bytes, int(dim));
        },
        out_f32);
}

// KVarN4 composed sparse attention:
//   - Rotates q ONCE via 128-bit Hadamard transform
//   - Prunes 128-token KVarN4 records (Level 1) & B-token clusters (Level 0) in rotated domain
//   - Evaluates 8-token record-blocked KVarN dot products ONLY for surviving leaf clusters
//   - Accumulates rotated V ONLY for tokens passing exact threshold, inverse-rotates output ONCE!
void wukong_louver_attend_kvarn(
        wukong_louver_index & index,
        uint32_t kv_head,
        const float * q_unrot,
        uint32_t gqa,
        float scale,
        const wukong_louver_thresh_config & tcfg,
        const uint8_t * const * k_slice_records,
        const uint8_t * const * v_slice_records,
        size_t k_group_stride_bytes,
        size_t v_group_stride_bytes,
        int record_dim,
        int k_bits,
        int v_bits,
        int n_slices,
        uint32_t n_record_tokens,
        const ggml_fp16_t * k_tail_f16_rot,
        const ggml_fp16_t * v_tail_f16_rot,
        uint32_t n_tail_tokens,
        float * out_unrot,
        const uint8_t * token_active_mask,
        wukong_louver_search_stats * out_stats) {
    GGML_ASSERT(kv_head < index.heads.size());
    GGML_ASSERT(gqa > 0 && gqa <= WUKONG_LOUVER_MAX_GQA);
    const int dim = record_dim * n_slices;
    GGML_ASSERT(uint32_t(dim) == index.config.head_dim);

    const auto & hd = index.heads[kv_head];
    const uint32_t total_tokens = n_record_tokens + n_tail_tokens;
    if (total_tokens == 0) {
        std::memset(out_unrot, 0, size_t(gqa) * dim * sizeof(float));
        if (out_stats) {
            *out_stats = {};
        }
        return;
    }

    if (total_tokens < index.config.crossover_n_kv && !token_active_mask) {
        wukong_louver_dense_attend_kvarn(
            q_unrot, gqa, dim, scale,
            k_slice_records, v_slice_records,
            k_group_stride_bytes, v_group_stride_bytes,
            record_dim, k_bits, v_bits, n_slices,
            n_record_tokens, k_tail_f16_rot, v_tail_f16_rot, n_tail_tokens,
            out_unrot);
        if (out_stats) {
            *out_stats = { hd.n_super, hd.n_super, hd.n_clusters, hd.n_clusters, total_tokens, total_tokens, total_tokens, 0.0f, 0.0f, true };
        }
        return;
    }

    alignas(WL_ALIGN) float q_rot[WUKONG_LOUVER_MAX_GQA * WUKONG_LOUVER_MAX_DIM];
    alignas(WL_ALIGN) float q_abs[WUKONG_LOUVER_MAX_GQA * WUKONG_LOUVER_MAX_DIM];
    float q_norm[WUKONG_LOUVER_MAX_GQA];
    float q_sub_norms[WUKONG_LOUVER_MAX_GQA][WUKONG_LOUVER_N_SUB];
    float tau[WUKONG_LOUVER_MAX_GQA];

    const bool below_crossover = (total_tokens < index.config.crossover_n_kv);
    for (uint32_t h = 0; h < gqa; ++h) {
        float * qrh = q_rot + size_t(h) * dim;
        wukong_louver_hadamard_f32(qrh, q_unrot + size_t(h) * dim, dim);
        wukong_louver_abs_f32(q_abs + size_t(h) * dim, qrh, dim);
        q_norm[h] = wukong_louver_norm2_f32(qrh, dim);
        wl_compute_q_sub_norms(qrh, dim, q_sub_norms[h]);
        tau[h]    = below_crossover ? -std::numeric_limits<float>::infinity()
                                    : wukong_louver_calibrate_threshold(index, kv_head, qrh, scale, tcfg);
    }

    wl_online_softmax_state sm[WUKONG_LOUVER_MAX_GQA];
    wukong_louver_search_stats st;
    st.total_tokens = hd.n_tokens;
    st.leaf_total   = hd.n_clusters;
    st.super_total  = hd.n_super;
    st.q_norm       = q_norm[0];
    st.tau_used     = tau[0];

    const bool use_super    = hd.n_super >= 2;
    const uint32_t fanout   = index.config.super_fanout;
    const float inv_scale   = scale > 0.0f ? (1.0f / scale) : 1.0f;
    const bool dynamic_tau  = (tcfg.mode == WUKONG_LOUVER_THRESH_RUNNING_MAX);

    auto accum_v_kvarn_rot = [&](wl_online_softmax_state & s, float logit, uint32_t t) {
        if (logit > s.m) {
            const float rescale = std::isfinite(s.m) ? std::exp(s.m - logit) : 0.0f;
            if (rescale != 0.0f) {
                wl_rescale_acc_f32(s.acc, rescale, dim);
            }
            s.l = s.l * rescale + 1.0f;
            s.m = logit;
            if (t < n_record_tokens) {
                const uint32_t grp = t / 128u;
                const int tok_in_g = int(t % 128u);
                for (int sl = 0; sl < n_slices; ++sl) {
                    const uint8_t * vrec = v_slice_records[sl] + size_t(grp) * v_group_stride_bytes;
                    wl_kvarn_accum_v_slice(s.acc + size_t(sl) * record_dim, vrec, record_dim, v_bits, tok_in_g, 1.0f);
                }
            } else {
                wl_accum_v_f16(s.acc, v_tail_f16_rot + size_t(t - n_record_tokens) * dim, 1.0f, dim);
            }
        } else {
            const float w = std::exp(logit - s.m);
            s.l += w;
            if (t < n_record_tokens) {
                const uint32_t grp = t / 128u;
                const int tok_in_g = int(t % 128u);
                for (int sl = 0; sl < n_slices; ++sl) {
                    const uint8_t * vrec = v_slice_records[sl] + size_t(grp) * v_group_stride_bytes;
                    wl_kvarn_accum_v_slice(s.acc + size_t(sl) * record_dim, vrec, record_dim, v_bits, tok_in_g, w);
                }
            } else {
                wl_accum_v_f16(s.acc, v_tail_f16_rot + size_t(t - n_record_tokens) * dim, w, dim);
            }
        }
    };

    for (uint32_t s = 0; s < (use_super ? hd.n_super : 1u); ++s) {
        const uint32_t c_begin = use_super ? (s * fanout) : 0u;
        const uint32_t c_end   = use_super ? std::min(hd.n_clusters, c_begin + fanout) : hd.n_clusters;
        uint32_t super_mask = (1u << gqa) - 1u;
        if (use_super) {
            if (hd.super_valid[s] == 0) {
                continue;
            }
            const bool super_pinned = below_crossover || (index.config.pin_sink_block &&
                (hd.leaf_start[c_begin] < index.config.sink_tokens));
            if (!super_pinned) {
                super_mask = wl_gqa_cluster_mask(
                    index.config, q_rot, q_abs, q_norm, q_sub_norms, gqa,
                    hd.super_centroids.data() + size_t(s) * dim,
                    hd.super_radii[s],
                    hd.super_sub_radii.data() + size_t(s) * WUKONG_LOUVER_N_SUB,
                    hd.super_eps_q[s],
                    index.config.store_box_bounds ? (hd.super_box_mid.data()  + size_t(s) * dim) : nullptr,
                    index.config.store_box_bounds ? (hd.super_box_half.data() + size_t(s) * dim) : nullptr,
                    tau, true);
            }
            if (super_mask == 0) {
                continue;
            }
            ++st.super_passed;
        }

        for (uint32_t c = c_begin; c < c_end; ++c) {
            if (hd.leaf_count[c] == 0) {
                continue;
            }
            const bool leaf_pinned = below_crossover || (index.config.pin_sink_block &&
                (hd.leaf_start[c] < index.config.sink_tokens));
            uint32_t leaf_mask = super_mask;
            if (!leaf_pinned) {
                leaf_mask = 0;
                for (uint32_t h = 0; h < gqa; ++h) {
                    if (!(super_mask & (1u << h))) {
                        continue;
                    }
                    if (wl_cluster_passes(
                            index.config,
                            q_rot + size_t(h) * dim,
                            q_abs + size_t(h) * dim,
                            q_norm[h], q_sub_norms[h],
                            hd.leaf_centroids.data() + size_t(c) * dim,
                            hd.leaf_radii[c],
                            hd.leaf_sub_radii.data() + size_t(c) * WUKONG_LOUVER_N_SUB,
                            hd.leaf_eps_q[c],
                            index.config.store_box_bounds ? (hd.leaf_box_mid.data()  + size_t(c) * dim) : nullptr,
                            index.config.store_box_bounds ? (hd.leaf_box_half.data() + size_t(c) * dim) : nullptr,
                            tau[h], true)) {
                        leaf_mask |= (1u << h);
                    }
                }
            }
            if (leaf_mask == 0) {
                continue;
            }
            ++st.leaf_passed;

            const uint32_t beg = hd.leaf_start[c];
            const uint32_t end = std::min<uint32_t>(hd.n_tokens, beg + hd.leaf_count[c]);

            // Evaluate 8-token record-blocked KVarN QK scores when inside quantized record region
            uint32_t t = beg;
            while (t < end) {
                if (t < n_record_tokens) {
                    const uint32_t grp      = t / 128u;
                    const uint32_t tok_in_g = t % 128u;
                    const uint32_t grp_end  = std::min<uint32_t>(end, (grp + 1u) * 128u);
                    const uint32_t chunk    = std::min<uint32_t>(8u, std::min(grp_end, n_record_tokens) - t);

                    float scores[WUKONG_LOUVER_MAX_GQA][8] = {};
                    for (uint32_t h = 0; h < gqa; ++h) {
                        if (!(leaf_mask & (1u << h))) {
                            continue;
                        }
                        const float * qrh = q_rot + size_t(h) * dim;
                        for (int sl = 0; sl < n_slices; ++sl) {
                            const uint8_t * krec = k_slice_records[sl] + size_t(grp) * k_group_stride_bytes;
                            wl_kvarn_dot_k_slice_8(
                                qrh + size_t(sl) * record_dim,
                                krec, record_dim, k_bits, int(tok_in_g), int(chunk),
                                scores[h]);
                        }
                    }

                    for (uint32_t j = 0; j < chunk; ++j) {
                        const uint32_t tid = t + j;
                        if (!hd.token_valid[tid] || (token_active_mask && !token_active_mask[tid])) {
                            continue;
                        }
                        ++st.candidates_scanned;
                        bool any_passed = false;
                        for (uint32_t h = 0; h < gqa; ++h) {
                            if (!(leaf_mask & (1u << h))) {
                                continue;
                            }
                            const float sc = scores[h][j];
                            const float eff_tau = tau[h] - q_norm[h] * hd.leaf_eps_q[c];
                            if (leaf_pinned || sc >= eff_tau) {
                                accum_v_kvarn_rot(sm[h], sc * scale, tid);
                                any_passed = true;
                                if (dynamic_tau) {
                                    tau[h] = std::max(tau[h], sc - tcfg.logit_drop * inv_scale);
                                }
                            }
                        }
                        if (any_passed) {
                            ++st.survivors_passed;
                        }
                    }
                    t += chunk;
                } else {
                    if (hd.token_valid[t] && (!token_active_mask || token_active_mask[t])) {
                        ++st.candidates_scanned;
                        bool any_passed = false;
                        const ggml_fp16_t * kt = k_tail_f16_rot + size_t(t - n_record_tokens) * dim;
                        for (uint32_t h = 0; h < gqa; ++h) {
                            if (!(leaf_mask & (1u << h))) {
                                continue;
                            }
                            const float sc = wl_dot_f32_f16(q_rot + size_t(h) * dim, kt, dim);
                            const float eff_tau = tau[h] - q_norm[h] * hd.leaf_eps_q[c];
                            if (leaf_pinned || sc >= eff_tau) {
                                accum_v_kvarn_rot(sm[h], sc * scale, t);
                                any_passed = true;
                                if (dynamic_tau) {
                                    tau[h] = std::max(tau[h], sc - tcfg.logit_drop * inv_scale);
                                }
                            }
                        }
                        if (any_passed) {
                            ++st.survivors_passed;
                        }
                    }
                    ++t;
                }
            }
        }
    }

    for (uint32_t h = 0; h < gqa; ++h) {
        alignas(WL_ALIGN) float out_rot[WUKONG_LOUVER_MAX_DIM];
        sm[h].finalize(out_rot, dim);
        wukong_louver_hadamard_f32(out_unrot + size_t(h) * dim, out_rot, dim);
    }
    wl_update_adaptive_budget(index, kv_head, tcfg, st.scan_fraction());
    if (out_stats) {
        st.tau_used = tau[0];
        *out_stats  = st;
    }
}

// ============================================================================
// Dense 128-bit Baseline Kernels (for Crossover Benchmarks & Parity Checks)
// ============================================================================

void wukong_louver_dense_attend_f32(
        const float * q, uint32_t gqa, int dim, float scale,
        const float * keys_f32, const float * values_f32, uint32_t n_tokens,
        float * out_f32) {
    wl_online_softmax_state sm[WUKONG_LOUVER_MAX_GQA];
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const float * kt = keys_f32   + size_t(t) * dim;
        const float * vt = values_f32 + size_t(t) * dim;
        for (uint32_t h = 0; h < gqa; ++h) {
            const float logit = wukong_louver_dot_f32(q + size_t(h) * dim, kt, dim) * scale;
            sm[h].update_f32(logit, vt, dim);
        }
    }
    for (uint32_t h = 0; h < gqa; ++h) {
        sm[h].finalize(out_f32 + size_t(h) * dim, dim);
    }
}

void wukong_louver_dense_attend_f16(
        const float * q, uint32_t gqa, int dim, float scale,
        const ggml_fp16_t * keys_f16, const ggml_fp16_t * values_f16, uint32_t n_tokens,
        float * out_f32) {
    wl_online_softmax_state sm[WUKONG_LOUVER_MAX_GQA];
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const ggml_fp16_t * kt = keys_f16   + size_t(t) * dim;
        const ggml_fp16_t * vt = values_f16 + size_t(t) * dim;
        for (uint32_t h = 0; h < gqa; ++h) {
            const float logit = wl_dot_f32_f16(q + size_t(h) * dim, kt, dim) * scale;
            sm[h].update_f16(logit, vt, dim);
        }
    }
    for (uint32_t h = 0; h < gqa; ++h) {
        sm[h].finalize(out_f32 + size_t(h) * dim, dim);
    }
}

void wukong_louver_dense_attend_q8_0(
        const float * q, uint32_t gqa, int dim, float scale,
        const void * keys_q8_0, const void * values_q8_0,
        size_t k_stride_bytes, size_t v_stride_bytes, uint32_t n_tokens,
        float * out_f32) {
    wl_online_softmax_state sm[WUKONG_LOUVER_MAX_GQA];
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const void * kt = (const uint8_t *) keys_q8_0   + size_t(t) * k_stride_bytes;
        const void * vt = (const uint8_t *) values_q8_0 + size_t(t) * v_stride_bytes;
        for (uint32_t h = 0; h < gqa; ++h) {
            const float logit = wl_dot_f32_q8_0(q + size_t(h) * dim, kt, dim) * scale;
            sm[h].update_q8_0(logit, vt, dim);
        }
    }
    for (uint32_t h = 0; h < gqa; ++h) {
        sm[h].finalize(out_f32 + size_t(h) * dim, dim);
    }
}

void wukong_louver_dense_attend_q4_0(
        const float * q, uint32_t gqa, int dim, float scale,
        const void * keys_q4_0, const void * values_q4_0,
        size_t k_stride_bytes, size_t v_stride_bytes, uint32_t n_tokens,
        float * out_f32) {
    wl_online_softmax_state sm[WUKONG_LOUVER_MAX_GQA];
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const void * kt = (const uint8_t *) keys_q4_0   + size_t(t) * k_stride_bytes;
        const void * vt = (const uint8_t *) values_q4_0 + size_t(t) * v_stride_bytes;
        for (uint32_t h = 0; h < gqa; ++h) {
            const float logit = wl_dot_f32_q4_0(q + size_t(h) * dim, kt, dim) * scale;
            sm[h].update_q4_0(logit, vt, dim);
        }
    }
    for (uint32_t h = 0; h < gqa; ++h) {
        sm[h].finalize(out_f32 + size_t(h) * dim, dim);
    }
}

void wukong_louver_dense_attend_kvarn(
        const float * q_unrot, uint32_t gqa, int head_dim, float scale,
        const uint8_t * const * k_slice_records,
        const uint8_t * const * v_slice_records,
        size_t k_group_stride_bytes, size_t v_group_stride_bytes,
        int record_dim, int k_bits, int v_bits, int n_slices,
        uint32_t n_record_tokens,
        const ggml_fp16_t * k_tail_f16_rot,
        const ggml_fp16_t * v_tail_f16_rot,
        uint32_t n_tail_tokens,
        float * out_unrot) {
    alignas(WL_ALIGN) float q_rot[WUKONG_LOUVER_MAX_GQA * WUKONG_LOUVER_MAX_DIM];
    for (uint32_t h = 0; h < gqa; ++h) {
        wukong_louver_hadamard_f32(q_rot + size_t(h) * head_dim, q_unrot + size_t(h) * head_dim, head_dim);
    }
    wl_online_softmax_state sm[WUKONG_LOUVER_MAX_GQA];
    const uint32_t n_groups = (n_record_tokens + 127u) / 128u;

    for (uint32_t g = 0; g < n_groups; ++g) {
        const uint32_t g_toks = std::min<uint32_t>(128u, n_record_tokens - g * 128u);
        for (uint32_t tb = 0; tb < g_toks; tb += 8) {
            const uint32_t chunk = std::min<uint32_t>(8u, g_toks - tb);
            float scores[WUKONG_LOUVER_MAX_GQA][8] = {};
            for (uint32_t h = 0; h < gqa; ++h) {
                const float * qrh = q_rot + size_t(h) * head_dim;
                for (int sl = 0; sl < n_slices; ++sl) {
                    const uint8_t * krec = k_slice_records[sl] + size_t(g) * k_group_stride_bytes;
                    wl_kvarn_dot_k_slice_8(
                        qrh + size_t(sl) * record_dim,
                        krec, record_dim, k_bits, int(tb), int(chunk),
                        scores[h]);
                }
            }
            for (uint32_t j = 0; j < chunk; ++j) {
                const uint32_t tok_in_g = tb + j;
                for (uint32_t h = 0; h < gqa; ++h) {
                    const float logit = scores[h][j] * scale;
                    auto & s = sm[h];
                    if (logit > s.m) {
                        const float rescale = std::isfinite(s.m) ? std::exp(s.m - logit) : 0.0f;
                        if (rescale != 0.0f) {
                            wl_rescale_acc_f32(s.acc, rescale, head_dim);
                        }
                        s.l = s.l * rescale + 1.0f;
                        s.m = logit;
                        for (int sl = 0; sl < n_slices; ++sl) {
                            const uint8_t * vrec = v_slice_records[sl] + size_t(g) * v_group_stride_bytes;
                            wl_kvarn_accum_v_slice(s.acc + size_t(sl) * record_dim, vrec, record_dim, v_bits, int(tok_in_g), 1.0f);
                        }
                    } else {
                        const float w = std::exp(logit - s.m);
                        s.l += w;
                        for (int sl = 0; sl < n_slices; ++sl) {
                            const uint8_t * vrec = v_slice_records[sl] + size_t(g) * v_group_stride_bytes;
                            wl_kvarn_accum_v_slice(s.acc + size_t(sl) * record_dim, vrec, record_dim, v_bits, int(tok_in_g), w);
                        }
                    }
                }
            }
        }
    }

    for (uint32_t t = 0; t < n_tail_tokens; ++t) {
        const ggml_fp16_t * kt = k_tail_f16_rot + size_t(t) * head_dim;
        const ggml_fp16_t * vt = v_tail_f16_rot + size_t(t) * head_dim;
        for (uint32_t h = 0; h < gqa; ++h) {
            const float logit = wl_dot_f32_f16(q_rot + size_t(h) * head_dim, kt, head_dim) * scale;
            sm[h].update_f16(logit, vt, head_dim);
        }
    }

    for (uint32_t h = 0; h < gqa; ++h) {
        alignas(WL_ALIGN) float out_rot[WUKONG_LOUVER_MAX_DIM];
        sm[h].finalize(out_rot, head_dim);
        wukong_louver_hadamard_f32(out_unrot + size_t(h) * head_dim, out_rot, head_dim);
    }
}

// ============================================================================
// Separate 3-Part Error Accounting & Serialization
// ============================================================================

static void wl_compare_vecs(const float * a, const float * b, int dim, double & out_l1, double & out_max, double & out_cos) {
    double l1 = 0.0, mx = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (int d = 0; d < dim; ++d) {
        const double df = std::fabs(double(a[d]) - double(b[d]));
        l1  += df;
        mx   = std::max(mx, df);
        dot += double(a[d]) * double(b[d]);
        na  += double(a[d]) * double(a[d]);
        nb  += double(b[d]) * double(b[d]);
    }
    out_l1  = l1 / double(dim);
    out_max = mx;
    out_cos = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
}

wukong_louver_eval_metrics wukong_louver_audit_errors(
        const wukong_louver_index & index,
        uint32_t kv_head,
        const float * q,
        float scale,
        float tau,
        bool inflate_eps_q,
        const float * keys_quant_f32,
        const float * values_quant_f32,
        const float * keys_true_f32,
        const float * values_true_f32) {
    wukong_louver_eval_metrics m;
    const auto & hd = index.heads[kv_head];
    const uint32_t n   = hd.n_tokens;
    const uint32_t dim = index.config.head_dim;
    const uint32_t B   = index.config.block_size;
    if (n == 0) {
        return m;
    }

    std::vector<uint32_t> candidates;
    wukong_louver_search_stats st;
    wukong_louver_search_candidates(index, kv_head, q, tau, inflate_eps_q, candidates, &st);
    m.scan_fraction = st.scan_fraction();

    std::vector<uint8_t> is_cand(n, 0);
    for (uint32_t tid : candidates) {
        if (tid < n) {
            is_cand[tid] = 1;
        }
    }

    const float q_norm = wukong_louver_norm2_f32(q, int(dim));
    std::vector<uint8_t> is_survivor(n, 0);
    std::vector<float> scores_quant(n);
    std::vector<float> scores_true(n);

    for (uint32_t t = 0; t < n; ++t) {
        if (!hd.token_valid[t]) {
            continue;
        }
        const float sq = wukong_louver_dot_f32(q, keys_quant_f32 + size_t(t) * dim, int(dim));
        const float st_v = keys_true_f32 ? wukong_louver_dot_f32(q, keys_true_f32 + size_t(t) * dim, int(dim)) : sq;
        scores_quant[t] = sq;
        scores_true[t]  = st_v;

        const uint32_t c = t / B;
        const float eq = (inflate_eps_q && c < hd.leaf_eps_q.size()) ? hd.leaf_eps_q[c] : 0.0f;
        const float eff_tau = tau - q_norm * eq;
        const bool pass = is_cand[t] && (sq >= eff_tau);
        if (pass) {
            is_survivor[t] = 1;
        }
        if (sq >= tau) {
            ++m.gt_above_tau_quant;
            if (!pass) {
                ++m.fn_vs_quant;
            }
        }
        if (st_v >= tau) {
            ++m.gt_above_tau_true;
            if (!pass) {
                ++m.fn_vs_true;
            }
        }
    }

    m.recall_vs_quant = m.gt_above_tau_quant > 0
        ? double(m.gt_above_tau_quant - m.fn_vs_quant) / double(m.gt_above_tau_quant)
        : 1.0;
    m.recall_vs_true  = m.gt_above_tau_true > 0
        ? double(m.gt_above_tau_true - m.fn_vs_true) / double(m.gt_above_tau_true)
        : 1.0;

    // Dense quantized attention, sparse quantized attention, and dense true oracle
    wl_online_softmax_state sm_sparse_q, sm_dense_q, sm_dense_true;
    float max_q_logit = -std::numeric_limits<float>::infinity();
    for (uint32_t t = 0; t < n; ++t) {
        if (!hd.token_valid[t]) {
            continue;
        }
        max_q_logit = std::max(max_q_logit, scores_quant[t] * scale);
        sm_dense_q.update_f32(scores_quant[t] * scale, values_quant_f32 + size_t(t) * dim, int(dim));
        if (is_survivor[t]) {
            sm_sparse_q.update_f32(scores_quant[t] * scale, values_quant_f32 + size_t(t) * dim, int(dim));
        }
        if (keys_true_f32 && values_true_f32) {
            sm_dense_true.update_f32(scores_true[t] * scale, values_true_f32 + size_t(t) * dim, int(dim));
        }
    }

    double kept_w = 0.0, total_w = 0.0;
    for (uint32_t t = 0; t < n; ++t) {
        if (!hd.token_valid[t]) {
            continue;
        }
        const double w = std::exp(double(scores_quant[t] * scale - max_q_logit));
        total_w += w;
        if (is_survivor[t]) {
            kept_w += w;
        }
    }
    m.prune_attn_mass_kept = total_w > 0.0 ? (kept_w / total_w) : 1.0;

    alignas(WL_ALIGN) float out_sparse_q[WUKONG_LOUVER_MAX_DIM];
    alignas(WL_ALIGN) float out_dense_q[WUKONG_LOUVER_MAX_DIM];
    alignas(WL_ALIGN) float out_dense_t[WUKONG_LOUVER_MAX_DIM];
    sm_sparse_q.finalize(out_sparse_q, int(dim));
    sm_dense_q.finalize(out_dense_q, int(dim));
    if (keys_true_f32 && values_true_f32) {
        sm_dense_true.finalize(out_dense_t, int(dim));
    } else {
        std::memcpy(out_dense_t, out_dense_q, size_t(dim) * sizeof(float));
    }

    wl_compare_vecs(out_sparse_q, out_dense_q, int(dim), m.prune_l1_err, m.prune_max_abs_err, m.prune_cosine_sim);
    wl_compare_vecs(out_dense_q,  out_dense_t, int(dim), m.quant_l1_err, m.quant_max_abs_err, m.quant_cosine_sim);
    wl_compare_vecs(out_sparse_q, out_dense_t, int(dim), m.e2e_l1_err,   m.e2e_max_abs_err,   m.e2e_cosine_sim);

    return m;
}

static void wl_write_pod(std::vector<uint8_t> & buf, const void * ptr, size_t n) {
    const uint8_t * p = (const uint8_t *) ptr;
    buf.insert(buf.end(), p, p + n);
}

template <typename T>
static void wl_write_val(std::vector<uint8_t> & buf, const T & v) {
    wl_write_pod(buf, &v, sizeof(T));
}

template <typename T>
static bool wl_read_val(const uint8_t * & cur, const uint8_t * end, T & out) {
    if (size_t(end - cur) < sizeof(T)) {
        return false;
    }
    std::memcpy(&out, cur, sizeof(T));
    cur += sizeof(T);
    return true;
}

static bool wl_read_pod(const uint8_t * & cur, const uint8_t * end, void * dst, size_t n) {
    if (size_t(end - cur) < n) {
        return false;
    }
    if (n > 0) {
        std::memcpy(dst, cur, n);
        cur += n;
    }
    return true;
}

static constexpr uint32_t WL_SERIAL_MAGIC   = 0x5256554Cu; // "LUVR"
static constexpr uint32_t WL_SERIAL_VERSION = 2u;

bool wukong_louver_serialize_index(const wukong_louver_index & index, std::vector<uint8_t> & out_bytes) {
    if (!index.valid()) {
        return false;
    }
    out_bytes.clear();
    wl_write_val(out_bytes, WL_SERIAL_MAGIC);
    wl_write_val(out_bytes, WL_SERIAL_VERSION);
    wl_write_val(out_bytes, index.config);
    const uint32_t n_heads = uint32_t(index.heads.size());
    wl_write_val(out_bytes, n_heads);
    wl_write_pod(out_bytes, index.adaptive_logit_drop.data(), n_heads * sizeof(float));

    for (const auto & hd : index.heads) {
        wl_write_val(out_bytes, hd.n_tokens);
        wl_write_val(out_bytes, hd.n_clusters);
        wl_write_val(out_bytes, hd.n_super);
        const uint32_t dim = index.config.head_dim;

        if (hd.n_clusters > 0) {
            wl_write_pod(out_bytes, hd.leaf_centroids.data(), size_t(hd.n_clusters) * dim * sizeof(float));
            wl_write_pod(out_bytes, hd.leaf_radii.data(),     size_t(hd.n_clusters) * sizeof(float));
            wl_write_pod(out_bytes, hd.leaf_sub_radii.data(), size_t(hd.n_clusters) * WUKONG_LOUVER_N_SUB * sizeof(float));
            wl_write_pod(out_bytes, hd.leaf_eps_q.data(),     size_t(hd.n_clusters) * sizeof(float));
            if (index.config.store_box_bounds) {
                wl_write_pod(out_bytes, hd.leaf_box_mid.data(),  size_t(hd.n_clusters) * dim * sizeof(float));
                wl_write_pod(out_bytes, hd.leaf_box_half.data(), size_t(hd.n_clusters) * dim * sizeof(float));
            }
            wl_write_pod(out_bytes, hd.leaf_start.data(),   size_t(hd.n_clusters) * sizeof(uint32_t));
            wl_write_pod(out_bytes, hd.leaf_count.data(),   size_t(hd.n_clusters) * sizeof(uint16_t));
            wl_write_pod(out_bytes, hd.leaf_min_pos.data(), size_t(hd.n_clusters) * sizeof(int32_t));
            wl_write_pod(out_bytes, hd.leaf_max_pos.data(), size_t(hd.n_clusters) * sizeof(int32_t));
            wl_write_pod(out_bytes, hd.leaf_dirty.data(),   size_t(hd.n_clusters));
        }
        if (hd.n_super > 0) {
            wl_write_pod(out_bytes, hd.super_centroids.data(), size_t(hd.n_super) * dim * sizeof(float));
            wl_write_pod(out_bytes, hd.super_radii.data(),     size_t(hd.n_super) * sizeof(float));
            wl_write_pod(out_bytes, hd.super_sub_radii.data(), size_t(hd.n_super) * WUKONG_LOUVER_N_SUB * sizeof(float));
            wl_write_pod(out_bytes, hd.super_eps_q.data(),     size_t(hd.n_super) * sizeof(float));
            if (index.config.store_box_bounds) {
                wl_write_pod(out_bytes, hd.super_box_mid.data(),  size_t(hd.n_super) * dim * sizeof(float));
                wl_write_pod(out_bytes, hd.super_box_half.data(), size_t(hd.n_super) * dim * sizeof(float));
            }
            wl_write_pod(out_bytes, hd.super_valid.data(), size_t(hd.n_super) * sizeof(uint16_t));
            wl_write_pod(out_bytes, hd.super_dirty.data(), size_t(hd.n_super));
        }
        if (hd.n_tokens > 0) {
            wl_write_pod(out_bytes, hd.token_pos.data(),   size_t(hd.n_tokens) * sizeof(int32_t));
            wl_write_pod(out_bytes, hd.token_valid.data(), size_t(hd.n_tokens));
        }
    }
    return true;
}

bool wukong_louver_deserialize_index(const uint8_t * data, size_t size, wukong_louver_index & out_index) {
    const uint8_t * cur = data;
    const uint8_t * end = data + size;
    uint32_t magic = 0, ver = 0, n_heads = 0;
    wukong_louver_config cfg;
    if (!wl_read_val(cur, end, magic) || magic != WL_SERIAL_MAGIC ||
        !wl_read_val(cur, end, ver)   || ver != WL_SERIAL_VERSION ||
        !wl_read_val(cur, end, cfg)   ||
        !wl_read_val(cur, end, n_heads) || n_heads == 0 || n_heads != cfg.n_head_kv) {
        return false;
    }

    wukong_louver_index tmp;
    tmp.init(cfg);
    if (!wl_read_pod(cur, end, tmp.adaptive_logit_drop.data(), size_t(n_heads) * sizeof(float))) {
        return false;
    }
    const uint32_t dim = cfg.head_dim;
    for (uint32_t h = 0; h < n_heads; ++h) {
        auto & hd = tmp.heads[h];
        if (!wl_read_val(cur, end, hd.n_tokens) ||
            !wl_read_val(cur, end, hd.n_clusters) ||
            !wl_read_val(cur, end, hd.n_super)) {
            return false;
        }
        if (hd.n_clusters > 0) {
            wl_alloc_leaf_buffers(hd, hd.n_clusters, dim, cfg.store_box_bounds);
            if (!wl_read_pod(cur, end, hd.leaf_centroids.data(), size_t(hd.n_clusters) * dim * sizeof(float)) ||
                !wl_read_pod(cur, end, hd.leaf_radii.data(),     size_t(hd.n_clusters) * sizeof(float)) ||
                !wl_read_pod(cur, end, hd.leaf_sub_radii.data(), size_t(hd.n_clusters) * WUKONG_LOUVER_N_SUB * sizeof(float)) ||
                !wl_read_pod(cur, end, hd.leaf_eps_q.data(),     size_t(hd.n_clusters) * sizeof(float))) {
                return false;
            }
            if (cfg.store_box_bounds) {
                if (!wl_read_pod(cur, end, hd.leaf_box_mid.data(),  size_t(hd.n_clusters) * dim * sizeof(float)) ||
                    !wl_read_pod(cur, end, hd.leaf_box_half.data(), size_t(hd.n_clusters) * dim * sizeof(float))) {
                    return false;
                }
            }
            if (!wl_read_pod(cur, end, hd.leaf_start.data(),   size_t(hd.n_clusters) * sizeof(uint32_t)) ||
                !wl_read_pod(cur, end, hd.leaf_count.data(),   size_t(hd.n_clusters) * sizeof(uint16_t)) ||
                !wl_read_pod(cur, end, hd.leaf_min_pos.data(), size_t(hd.n_clusters) * sizeof(int32_t)) ||
                !wl_read_pod(cur, end, hd.leaf_max_pos.data(), size_t(hd.n_clusters) * sizeof(int32_t)) ||
                !wl_read_pod(cur, end, hd.leaf_dirty.data(),   size_t(hd.n_clusters))) {
                return false;
            }
        }
        if (hd.n_super > 0) {
            hd.super_centroids.resize_zero(size_t(hd.n_super) * dim);
            hd.super_radii.resize_zero(hd.n_super);
            hd.super_sub_radii.resize_zero(size_t(hd.n_super) * WUKONG_LOUVER_N_SUB);
            hd.super_eps_q.resize_zero(hd.n_super);
            if (cfg.store_box_bounds) {
                hd.super_box_mid.resize_zero(size_t(hd.n_super) * dim);
                hd.super_box_half.resize_zero(size_t(hd.n_super) * dim);
            }
            hd.super_valid.resize(hd.n_super);
            hd.super_dirty.resize(hd.n_super);
            if (!wl_read_pod(cur, end, hd.super_centroids.data(), size_t(hd.n_super) * dim * sizeof(float)) ||
                !wl_read_pod(cur, end, hd.super_radii.data(),     size_t(hd.n_super) * sizeof(float)) ||
                !wl_read_pod(cur, end, hd.super_sub_radii.data(), size_t(hd.n_super) * WUKONG_LOUVER_N_SUB * sizeof(float)) ||
                !wl_read_pod(cur, end, hd.super_eps_q.data(),     size_t(hd.n_super) * sizeof(float))) {
                return false;
            }
            if (cfg.store_box_bounds) {
                if (!wl_read_pod(cur, end, hd.super_box_mid.data(),  size_t(hd.n_super) * dim * sizeof(float)) ||
                    !wl_read_pod(cur, end, hd.super_box_half.data(), size_t(hd.n_super) * dim * sizeof(float))) {
                    return false;
                }
            }
            if (!wl_read_pod(cur, end, hd.super_valid.data(), size_t(hd.n_super) * sizeof(uint16_t)) ||
                !wl_read_pod(cur, end, hd.super_dirty.data(), size_t(hd.n_super))) {
                return false;
            }
        }
        if (hd.n_tokens > 0) {
            hd.token_pos.resize(hd.n_tokens);
            hd.token_valid.resize(hd.n_tokens);
            if (!wl_read_pod(cur, end, hd.token_pos.data(),   size_t(hd.n_tokens) * sizeof(int32_t)) ||
                !wl_read_pod(cur, end, hd.token_valid.data(), size_t(hd.n_tokens))) {
                return false;
            }
        }
    }
    out_index = std::move(tmp);
    return cur == end;
}

// ============================================================================
// Opt-in Runtime Louver Dispatch for ggml_compute_forward_flash_attn_ext_f16
// ============================================================================

// Return 0 = off, 1 = auto (>= 16384 active tokens), 2 = forced (>= 1024 active tokens).
static int wukong_louver_env_mode() {
    const char * env = std::getenv("BEEHIVE_LOUVER");
    if (env == nullptr || *env == '\0' || std::strcmp(env, "auto") == 0) {
        return 1;
    }
    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0) {
        return 0;
    }
    return 2;
}

bool wukong_louver_env_enabled() {
    return wukong_louver_env_mode() != 0;
}

struct wl_ops_cached_entry {
    wukong_louver_index  index;
    enum ggml_type       k_type    = GGML_TYPE_COUNT;
    uint32_t             n_indexed = 0;
    uint64_t             epoch     = 0;
    std::vector<uint8_t> active_mask;
    std::vector<float>   scratch_deq;
    std::vector<float>   scratch_eps;
};

static std::mutex & wl_ops_cache_mutex() {
    static std::mutex mu;
    return mu;
}

static std::unordered_map<uintptr_t, std::unique_ptr<wl_ops_cached_entry>> & wl_ops_cache_map() {
    static std::unordered_map<uintptr_t, std::unique_ptr<wl_ops_cached_entry>> m;
    return m;
}

static void wl_dequant_k_row_strided(enum ggml_type kt, const uint8_t * row, int dim, float * out, float * out_eps) {
    if (kt == GGML_TYPE_F32) {
        std::memcpy(out, row, size_t(dim) * sizeof(float));
        *out_eps = 0.0f;
    } else if (kt == GGML_TYPE_F16) {
        const ggml_fp16_t * src = (const ggml_fp16_t *) row;
        for (int d = 0; d < dim; ++d) out[d] = wl_fp16_to_fp32(src[d]);
        *out_eps = wukong_louver_quant_eps_f16(src, dim);
    } else if (kt == GGML_TYPE_Q8_0) {
        wl_dequant_q8_0_row(row, out, dim);
        *out_eps = wukong_louver_quant_eps_q8_0(row, dim);
    } else {
        wl_dequant_q4_0_row(row, out, dim);
        *out_eps = wukong_louver_quant_eps_q4_0(row, dim);
    }
}

bool wukong_louver_ops_try_attend_f16(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const int louver_mode = wukong_louver_env_mode();
    if (!params || !dst || params->use_ref || louver_mode == 0) {
        return false;
    }
    const int64_t min_active_kv = (louver_mode == 1) ? 16384 : 1024;
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    if (!q || !k || !v || dst->src[5] != nullptr || dst->src[6] != nullptr || sinks != nullptr) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (q->ne[1] != 1 || q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1) {
        return false;
    }
    const int64_t DK = k->ne[0];
    const int64_t DV = v->ne[0];
    const int64_t n_kv = k->ne[1];
    const int64_t n_head_q = q->ne[2];
    const int64_t n_head_kv = k->ne[2];
    if (DK != DV || DK <= 0 || DK > WUKONG_LOUVER_MAX_DIM || n_kv < min_active_kv || n_head_kv <= 0) {
        return false;
    }
    if (n_head_q % n_head_kv != 0 || n_head_kv != v->ne[2] || n_kv != v->ne[1]) {
        return false;
    }
    const uint32_t gqa = uint32_t(n_head_q / n_head_kv);
    if (gqa == 0 || gqa > WUKONG_LOUVER_MAX_GQA) {
        return false;
    }
    auto supported_kv = [](enum ggml_type t) {
        return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_0;
    };
    if (!supported_kv(k->type) || !supported_kv(v->type)) {
        return false;
    }
    if (mask != nullptr) {
        if (mask->type != GGML_TYPE_F16 || mask->ne[0] < n_kv || mask->ne[2] != 1 || mask->ne[3] != 1) {
            return false;
        }
        // Skip SWA / short active-window layers where dense SIMD FA is always cheaper.
        int64_t n_active = 0;
        const ggml_fp16_t * mp16 = (const ggml_fp16_t *) mask->data;
        for (int64_t t = 0; t < n_kv; ++t) {
            if (wl_fp16_to_fp32(mp16[t]) > -1e4f) {
                ++n_active;
            }
        }
        if (n_active < min_active_kv) {
            return false;
        }
    }
    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    std::memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    std::memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    std::memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    const ggml_tensor * base_k = k;
    while (base_k->view_src) base_k = base_k->view_src;
    const uintptr_t cache_key = reinterpret_cast<uintptr_t>(base_k->data);
    const uint64_t cur_epoch  = ggml_topology_get_kv_epoch(base_k->data);

    wl_ops_cached_entry * entry = nullptr;
    {
        std::lock_guard<std::mutex> lk(wl_ops_cache_mutex());
        auto & mp = wl_ops_cache_map();
        auto & ptr = mp[cache_key];
        if (!ptr) {
            ptr = std::make_unique<wl_ops_cached_entry>();
        }
        entry = ptr.get();
    }

    if (params->ith == 0) {
        const bool need_reset =
            entry->epoch != cur_epoch ||
            entry->k_type != k->type ||
            entry->index.config.head_dim != uint32_t(DK) ||
            entry->index.config.n_head_kv != uint32_t(n_head_kv) ||
            uint32_t(n_kv) < entry->n_indexed;

        if (need_reset) {
            wukong_louver_config cfg{};
            cfg.head_dim       = uint32_t(DK);
            cfg.n_head_kv      = uint32_t(n_head_kv);
            cfg.block_size     = 32;
            cfg.super_fanout   = 4;
            cfg.crossover_n_kv = 1024;
            cfg.bound_mode     = WUKONG_LOUVER_BOUND_BALL_BOX;
            cfg.rotated_domain = false;
            cfg.pin_sink_block = true;
            cfg.sink_tokens    = 128;
            entry->index.init(cfg);
            entry->k_type    = k->type;
            entry->n_indexed = 0;
            entry->epoch     = cur_epoch;
        }

        if (uint32_t(n_kv) > entry->n_indexed) {
            const uint32_t add_n = uint32_t(n_kv) - entry->n_indexed;
            entry->scratch_deq.resize(size_t(add_n) * size_t(DK));
            entry->scratch_eps.resize(add_n);
            for (uint32_t kh = 0; kh < uint32_t(n_head_kv); ++kh) {
                const uint8_t * kh_base = (const uint8_t *) k->data + size_t(kh) * k->nb[2];
                for (uint32_t i = 0; i < add_n; ++i) {
                    const uint32_t t = entry->n_indexed + i;
                    wl_dequant_k_row_strided(
                        k->type, kh_base + size_t(t) * k->nb[1], int(DK),
                        entry->scratch_deq.data() + size_t(i) * size_t(DK),
                        &entry->scratch_eps[i]);
                }
                wukong_louver_append_head_f32(
                    entry->index, kh, entry->scratch_deq.data(), add_n, nullptr, entry->scratch_eps.data());
            }
            entry->n_indexed = uint32_t(n_kv);
        }

        if (mask != nullptr) {
            entry->active_mask.resize(size_t(n_kv));
            const ggml_fp16_t * mp16 = (const ggml_fp16_t *) mask->data;
            for (int64_t t = 0; t < n_kv; ++t) {
                const float mv = wl_fp16_to_fp32(mp16[t]);
                entry->active_mask[t] = (mv > -1e4f) ? 1u : 0u;
            }
        } else {
            entry->active_mask.clear();
        }
    }

    ggml_barrier(params->threadpool);

    wukong_louver_thresh_config tcfg{};
    tcfg.mode       = WUKONG_LOUVER_THRESH_RUNNING_MAX;
    tcfg.logit_drop = 9.21f;
    if (const char * drop_env = std::getenv("BEEHIVE_LOUVER_LOGIT_DROP")) {
        const float dv = float(std::atof(drop_env));
        if (dv > 1.0f) tcfg.logit_drop = dv;
    }

    const uint8_t * act_mask = entry->active_mask.empty() ? nullptr : entry->active_mask.data();
    alignas(WL_ALIGN) float q_local[WUKONG_LOUVER_MAX_GQA * WUKONG_LOUVER_MAX_DIM];
    alignas(WL_ALIGN) float out_local[WUKONG_LOUVER_MAX_GQA * WUKONG_LOUVER_MAX_DIM];

    for (uint32_t kh = uint32_t(params->ith); kh < uint32_t(n_head_kv); kh += uint32_t(params->nth)) {
        for (uint32_t h = 0; h < gqa; ++h) {
            const float * qh = (const float *) ((const char *) q->data + size_t(kh * gqa + h) * q->nb[2]);
            std::memcpy(q_local + size_t(h) * size_t(DK), qh, size_t(DK) * sizeof(float));
        }
        const uint8_t * k_head = (const uint8_t *) k->data + size_t(kh) * k->nb[2];
        const uint8_t * v_head = (const uint8_t *) v->data + size_t(kh) * v->nb[2];
        const size_t ks = k->nb[1];
        const size_t vs = v->nb[1];

        wl_attend_generic(
            entry->index, kh, q_local, gqa, scale, tcfg, act_mask, nullptr,
            [&](const float * qh, uint32_t t) -> float {
                const uint8_t * kp = k_head + size_t(t) * ks;
                if (k->type == GGML_TYPE_F16)  return wl_dot_f32_f16 (qh, (const ggml_fp16_t *) kp, int(DK));
                if (k->type == GGML_TYPE_Q8_0) return wl_dot_f32_q8_0(qh, kp, int(DK));
                if (k->type == GGML_TYPE_Q4_0) return wl_dot_f32_q4_0(qh, kp, int(DK));
                return wukong_louver_dot_f32(qh, (const float *) kp, int(DK));
            },
            [&](wl_online_softmax_state & s, float logit, uint32_t t) {
                const uint8_t * vp = v_head + size_t(t) * vs;
                if (v->type == GGML_TYPE_F16)       s.update_f16 (logit, (const ggml_fp16_t *) vp, int(DV));
                else if (v->type == GGML_TYPE_Q8_0) s.update_q8_0(logit, vp, int(DV));
                else if (v->type == GGML_TYPE_Q4_0) s.update_q4_0(logit, vp, int(DV));
                else                                s.update_f32 (logit, (const float *) vp, int(DV));
            },
            out_local);

        for (uint32_t h = 0; h < gqa; ++h) {
            float * dh = (float *) ((char *) dst->data + size_t(kh * gqa + h) * dst->nb[1]);
            std::memcpy(dh, out_local + size_t(h) * size_t(DV), size_t(DV) * sizeof(float));
        }
    }
    return true;
}
