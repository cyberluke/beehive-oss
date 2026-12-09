#include "win_vnni_race_abi.h"

#include <immintrin.h>

#ifndef RACE_PREFIX
#  define RACE_PREFIX msvc_arl_
#endif

#ifndef RACE_PROVIDER_NAME
#  define RACE_PROVIDER_NAME "msvc"
#endif

#ifndef RACE_COMPILER_NAME
#  if defined(__clang__)
#    define RACE_COMPILER_NAME "LLVM clang-cl"
#  elif defined(__GNUC__)
#    define RACE_COMPILER_NAME "MSYS2 UCRT64 gcc"
#  elif defined(_MSC_VER)
#    define RACE_COMPILER_NAME "MSVC cl.exe"
#  else
#    define RACE_COMPILER_NAME "unknown"
#  endif
#endif

#define RACE_CAT2(a, b) a##b
#define RACE_CAT(a, b)  RACE_CAT2(a, b)
#define RACE_SYM(name)  RACE_CAT(RACE_PREFIX, name)

#if defined(_MSC_VER) && !defined(__clang__)
#  define RACE_ALIGN(n)         __declspec(align(n))
#  define RACE_TARGET_AVX2
#  define RACE_TARGET_VNNI
#  define RACE_TARGET_VNNI_INT8
#else
#  define RACE_ALIGN(n)         __attribute__((aligned(n)))
#  define RACE_TARGET_AVX2
#  define RACE_TARGET_VNNI
#  define RACE_TARGET_VNNI_INT8
#endif

/* --------------------------------------------------------------------------
 * Shared pure-AVX2/F16C/FMA3 macro helpers
 * -------------------------------------------------------------------------- */

#define ARL_LOAD_F16X4(ptr) \
    _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) (const void *) (ptr)))

#define ARL_FP16_TO_FP32(h) \
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) (uint16_t) (h))))

#define ARL_FOLD_256_TO_128_I32(v256) \
    _mm_add_epi32(_mm256_castsi256_si128(v256), _mm256_extracti128_si256((v256), 1))

#define ARL_HSUM4_EPI32_AVX2(v0, v1, v2, v3, out128) do { \
    const __m256i _t0 = _mm256_unpacklo_epi32((v0), (v1)); \
    const __m256i _t1 = _mm256_unpackhi_epi32((v0), (v1)); \
    const __m256i _t2 = _mm256_unpacklo_epi32((v2), (v3)); \
    const __m256i _t3 = _mm256_unpackhi_epi32((v2), (v3)); \
    const __m256i _s0 = _mm256_add_epi32(_t0, _t1); \
    const __m256i _s1 = _mm256_add_epi32(_t2, _t3); \
    const __m256i _u0 = _mm256_unpacklo_epi64(_s0, _s1); \
    const __m256i _u1 = _mm256_unpackhi_epi64(_s0, _s1); \
    const __m256i _sum8 = _mm256_add_epi32(_u0, _u1); \
    (out128) = _mm_add_epi32(_mm256_castsi256_si128(_sum8), _mm256_extracti128_si256(_sum8, 1)); \
} while (0)

#define ARL_HSUM4_256_PS(v0, v1, v2, v3, out128) do { \
    const __m128 _s0 = _mm_add_ps(_mm256_castps256_ps128(v0), _mm256_extractf128_ps((v0), 1)); \
    const __m128 _s1 = _mm_add_ps(_mm256_castps256_ps128(v1), _mm256_extractf128_ps((v1), 1)); \
    const __m128 _s2 = _mm_add_ps(_mm256_castps256_ps128(v2), _mm256_extractf128_ps((v2), 1)); \
    const __m128 _s3 = _mm_add_ps(_mm256_castps256_ps128(v3), _mm256_extractf128_ps((v3), 1)); \
    const __m128 _t0 = _mm_unpacklo_ps(_s0, _s1); \
    const __m128 _t1 = _mm_unpackhi_ps(_s0, _s1); \
    const __m128 _t2 = _mm_unpacklo_ps(_s2, _s3); \
    const __m128 _t3 = _mm_unpackhi_ps(_s2, _s3); \
    const __m128 _a0 = _mm_add_ps(_t0, _t1); \
    const __m128 _a1 = _mm_add_ps(_t2, _t3); \
    (out128) = _mm_add_ps(_mm_movelh_ps(_a0, _a1), _mm_movehl_ps(_a1, _a0)); \
} while (0)

#define ARL_Q8_ACT_PLAIN_4(qs_ptr, qload, out256) do { \
    int32_t _g0 = 0, _g1 = 0; \
    memcpy(&_g0, (qs_ptr) + (qload) * 8 + 0, sizeof(_g0)); \
    memcpy(&_g1, (qs_ptr) + (qload) * 8 + 4, sizeof(_g1)); \
    (out256) = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi32(_g0)), _mm_set1_epi32(_g1), 1); \
} while (0)

#define ARL_Q2_UNPACK_ROW(w01, sh_u32, m03, out256) do { \
    __m256i _v = _mm256_shuffle_epi8((w01), (sh_u32)); \
    _v = _mm256_or_si256(_v, _mm256_slli_epi32(_v, 12)); \
    _v = _mm256_or_si256(_v, _mm256_slli_epi32(_v,  6)); \
    (out256) = _mm256_and_si256(_v, (m03)); \
} while (0)

/* ==========================================================================
 * 1. Q8_0 4x4 GEMV: AVX2 (VPMADDUBSW+VPSIGNB) vs AVX-VNNI (VPDPBUSD+VPSIGNB)
 *                   vs AVX-VNNI-INT8 (VPDPBSSD, zero sign fixups)
 * ========================================================================== */

RACE_NOINLINE RACE_TARGET_AVX2
void RACE_SYM(q8_0_4x4_avx2)(
    int n, float * s, const race_block_q8_0x4 * vx,
    const race_block_q8_0 * vy, int nc) {
    const int nb = n / RACE_QK8_0;
    const __m256i ones16 = _mm256_set1_epi16(1);
    int x;

    for (x = 0; x < nc / 4; ++x) {
        const race_block_q8_0x4 * b = vx + (size_t) x * (size_t) nb;
        __m128 sum0 = _mm_setzero_ps();
        __m128 sum1 = _mm_setzero_ps();
        int l = 0;

        if (x + 1 < nc / 4) {
            _mm_prefetch((const char *) (b + nb), _MM_HINT_T0);
        }

        for (; l + 1 < nb; l += 2) {
            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();
            int q;
            if (l + 3 < nb) {
                _mm_prefetch((const char *) (b + l + 3), _MM_HINT_T0);
            }
            for (q = 0; q < 4; ++q) {
                const __m256i w0 = _mm256_loadu_si256((const __m256i *) (const void *) (b[l + 0].qs + q * 32));
                const __m256i w1 = _mm256_loadu_si256((const __m256i *) (const void *) (b[l + 1].qs + q * 32));
                __m256i av0, av1;
                ARL_Q8_ACT_PLAIN_4(vy[l + 0].qs, q, av0);
                ARL_Q8_ACT_PLAIN_4(vy[l + 1].qs, q, av1);
                {
                    const __m256i ax0 = _mm256_sign_epi8(w0, w0);
                    const __m256i sy0 = _mm256_sign_epi8(av0, w0);
                    const __m256i d0  = _mm256_maddubs_epi16(ax0, sy0);
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(ones16, d0));
                }
                {
                    const __m256i ax1 = _mm256_sign_epi8(w1, w1);
                    const __m256i sy1 = _mm256_sign_epi8(av1, w1);
                    const __m256i d1  = _mm256_maddubs_epi16(ax1, sy1);
                    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(ones16, d1));
                }
            }
            {
                const __m128i r0 = ARL_FOLD_256_TO_128_I32(acc0);
                const __m128i r1 = ARL_FOLD_256_TO_128_I32(acc1);
                const __m128 sc0 = _mm_mul_ps(ARL_LOAD_F16X4(b[l + 0].d), _mm_set1_ps(ARL_FP16_TO_FP32(vy[l + 0].d)));
                const __m128 sc1 = _mm_mul_ps(ARL_LOAD_F16X4(b[l + 1].d), _mm_set1_ps(ARL_FP16_TO_FP32(vy[l + 1].d)));
                sum0 = _mm_fmadd_ps(_mm_cvtepi32_ps(r0), sc0, sum0);
                sum1 = _mm_fmadd_ps(_mm_cvtepi32_ps(r1), sc1, sum1);
            }
        }
        if (l < nb) {
            __m256i acc0 = _mm256_setzero_si256();
            int q;
            for (q = 0; q < 4; ++q) {
                const __m256i w0 = _mm256_loadu_si256((const __m256i *) (const void *) (b[l].qs + q * 32));
                __m256i av0;
                ARL_Q8_ACT_PLAIN_4(vy[l].qs, q, av0);
                {
                    const __m256i ax0 = _mm256_sign_epi8(w0, w0);
                    const __m256i sy0 = _mm256_sign_epi8(av0, w0);
                    const __m256i d0  = _mm256_maddubs_epi16(ax0, sy0);
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(ones16, d0));
                }
            }
            {
                const __m128i r0 = ARL_FOLD_256_TO_128_I32(acc0);
                const __m128 sc0 = _mm_mul_ps(ARL_LOAD_F16X4(b[l].d), _mm_set1_ps(ARL_FP16_TO_FP32(vy[l].d)));
                sum0 = _mm_fmadd_ps(_mm_cvtepi32_ps(r0), sc0, sum0);
            }
        }
        _mm_storeu_ps(s + (size_t) x * 4, _mm_add_ps(sum0, sum1));
    }
}

RACE_NOINLINE RACE_TARGET_VNNI
void RACE_SYM(q8_0_4x4_vnni)(
    int n, float * s, const race_block_q8_0x4 * vx,
    const race_block_q8_0 * vy, int nc) {
    const int nb = n / RACE_QK8_0;
    int x;

    for (x = 0; x < nc / 4; ++x) {
        const race_block_q8_0x4 * b = vx + (size_t) x * (size_t) nb;
        __m128 sum0 = _mm_setzero_ps();
        __m128 sum1 = _mm_setzero_ps();
        int l = 0;

        if (x + 1 < nc / 4) {
            _mm_prefetch((const char *) (b + nb), _MM_HINT_T0);
        }

        for (; l + 1 < nb; l += 2) {
            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();
            int q;
            if (l + 3 < nb) {
                _mm_prefetch((const char *) (b + l + 3), _MM_HINT_T0);
            }
            for (q = 0; q < 4; ++q) {
                const __m256i w0 = _mm256_loadu_si256((const __m256i *) (const void *) (b[l + 0].qs + q * 32));
                const __m256i w1 = _mm256_loadu_si256((const __m256i *) (const void *) (b[l + 1].qs + q * 32));
                __m256i av0, av1;
                ARL_Q8_ACT_PLAIN_4(vy[l + 0].qs, q, av0);
                ARL_Q8_ACT_PLAIN_4(vy[l + 1].qs, q, av1);
                {
                    const __m256i ax0 = _mm256_sign_epi8(w0, w0);
                    const __m256i sy0 = _mm256_sign_epi8(av0, w0);
                    acc0 = _mm256_dpbusd_avx_epi32(acc0, ax0, sy0);
                }
                {
                    const __m256i ax1 = _mm256_sign_epi8(w1, w1);
                    const __m256i sy1 = _mm256_sign_epi8(av1, w1);
                    acc1 = _mm256_dpbusd_avx_epi32(acc1, ax1, sy1);
                }
            }
            {
                const __m128i r0 = ARL_FOLD_256_TO_128_I32(acc0);
                const __m128i r1 = ARL_FOLD_256_TO_128_I32(acc1);
                const __m128 sc0 = _mm_mul_ps(ARL_LOAD_F16X4(b[l + 0].d), _mm_set1_ps(ARL_FP16_TO_FP32(vy[l + 0].d)));
                const __m128 sc1 = _mm_mul_ps(ARL_LOAD_F16X4(b[l + 1].d), _mm_set1_ps(ARL_FP16_TO_FP32(vy[l + 1].d)));
                sum0 = _mm_fmadd_ps(_mm_cvtepi32_ps(r0), sc0, sum0);
                sum1 = _mm_fmadd_ps(_mm_cvtepi32_ps(r1), sc1, sum1);
            }
        }
        if (l < nb) {
            __m256i acc0 = _mm256_setzero_si256();
            int q;
            for (q = 0; q < 4; ++q) {
                const __m256i w0 = _mm256_loadu_si256((const __m256i *) (const void *) (b[l].qs + q * 32));
                __m256i av0;
                ARL_Q8_ACT_PLAIN_4(vy[l].qs, q, av0);
                {
                    const __m256i ax0 = _mm256_sign_epi8(w0, w0);
                    const __m256i sy0 = _mm256_sign_epi8(av0, w0);
                    acc0 = _mm256_dpbusd_avx_epi32(acc0, ax0, sy0);
                }
            }
            {
                const __m128i r0 = ARL_FOLD_256_TO_128_I32(acc0);
                const __m128 sc0 = _mm_mul_ps(ARL_LOAD_F16X4(b[l].d), _mm_set1_ps(ARL_FP16_TO_FP32(vy[l].d)));
                sum0 = _mm_fmadd_ps(_mm_cvtepi32_ps(r0), sc0, sum0);
            }
        }
        _mm_storeu_ps(s + (size_t) x * 4, _mm_add_ps(sum0, sum1));
    }
}

RACE_NOINLINE RACE_TARGET_VNNI_INT8
void RACE_SYM(q8_0_4x4_vnni_int8)(
    int n, float * s, const race_block_q8_0x4 * vx,
    const race_block_q8_0 * vy, int nc) {
    const int nb = n / RACE_QK8_0;
    int x;

    for (x = 0; x < nc / 4; ++x) {
        const race_block_q8_0x4 * b = vx + (size_t) x * (size_t) nb;
        __m128 sum0 = _mm_setzero_ps();
        __m128 sum1 = _mm_setzero_ps();
        int l = 0;

        if (x + 1 < nc / 4) {
            _mm_prefetch((const char *) (b + nb), _MM_HINT_T0);
        }

        for (; l + 1 < nb; l += 2) {
            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();
            int q;
            if (l + 3 < nb) {
                _mm_prefetch((const char *) (b + l + 3), _MM_HINT_T0);
            }
            for (q = 0; q < 4; ++q) {
                const __m256i w0 = _mm256_loadu_si256((const __m256i *) (const void *) (b[l + 0].qs + q * 32));
                const __m256i w1 = _mm256_loadu_si256((const __m256i *) (const void *) (b[l + 1].qs + q * 32));
                __m256i av0, av1;
                ARL_Q8_ACT_PLAIN_4(vy[l + 0].qs, q, av0);
                ARL_Q8_ACT_PLAIN_4(vy[l + 1].qs, q, av1);
                acc0 = _mm256_dpbssd_epi32(acc0, w0, av0);
                acc1 = _mm256_dpbssd_epi32(acc1, w1, av1);
            }
            {
                const __m128i r0 = ARL_FOLD_256_TO_128_I32(acc0);
                const __m128i r1 = ARL_FOLD_256_TO_128_I32(acc1);
                const __m128 sc0 = _mm_mul_ps(ARL_LOAD_F16X4(b[l + 0].d), _mm_set1_ps(ARL_FP16_TO_FP32(vy[l + 0].d)));
                const __m128 sc1 = _mm_mul_ps(ARL_LOAD_F16X4(b[l + 1].d), _mm_set1_ps(ARL_FP16_TO_FP32(vy[l + 1].d)));
                sum0 = _mm_fmadd_ps(_mm_cvtepi32_ps(r0), sc0, sum0);
                sum1 = _mm_fmadd_ps(_mm_cvtepi32_ps(r1), sc1, sum1);
            }
        }
        if (l < nb) {
            __m256i acc0 = _mm256_setzero_si256();
            int q;
            for (q = 0; q < 4; ++q) {
                const __m256i w0 = _mm256_loadu_si256((const __m256i *) (const void *) (b[l].qs + q * 32));
                __m256i av0;
                ARL_Q8_ACT_PLAIN_4(vy[l].qs, q, av0);
                acc0 = _mm256_dpbssd_epi32(acc0, w0, av0);
            }
            {
                const __m128i r0 = ARL_FOLD_256_TO_128_I32(acc0);
                const __m128 sc0 = _mm_mul_ps(ARL_LOAD_F16X4(b[l].d), _mm_set1_ps(ARL_FP16_TO_FP32(vy[l].d)));
                sum0 = _mm_fmadd_ps(_mm_cvtepi32_ps(r0), sc0, sum0);
            }
        }
        _mm_storeu_ps(s + (size_t) x * 4, _mm_add_ps(sum0, sum1));
    }
}

/* ==========================================================================
 * 2. PQ2_0 4x4 GEMV: AVX2 vs AVX-VNNI (VPDPBUSD+sy32) vs AVX-VNNI-INT8 (VPDPBSSD)
 * ========================================================================== */

RACE_NOINLINE RACE_TARGET_AVX2
void RACE_SYM(pq2_0_4x4_avx2)(
    int n, float * s, const race_block_pq2_0x4 * vx,
    const race_block_q8_0 * vy, int nc) {
    const int nb = n / RACE_QK_PQ2_0;
    const __m256i m03    = _mm256_set1_epi32(0x03030303);
    const __m256i ones8  = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i sh_u32[4] = {
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 0,-1,-1,-1,  1,-1,-1,-1,  2,-1,-1,-1,  3,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 4,-1,-1,-1,  5,-1,-1,-1,  6,-1,-1,-1,  7,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 8,-1,-1,-1,  9,-1,-1,-1, 10,-1,-1,-1, 11,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8(12,-1,-1,-1, 13,-1,-1,-1, 14,-1,-1,-1, 15,-1,-1,-1))
    };
    int col;

    for (col = 0; col < nc; col += 4) {
        const race_block_pq2_0x4 * bx = vx + (size_t) (col / 4) * (size_t) nb;
        __m128 sumf0 = _mm_setzero_ps();
        __m128 sumf1 = _mm_setzero_ps();
        int b = 0;

        for (; b + 1 < nb; b += 2) {
            int p_it;
            if (b + 2 < nb) {
                _mm_prefetch((const char *) (bx + b + 2), _MM_HINT_NTA);
            }
            for (p_it = 0; p_it < 2; ++p_it) {
                const race_block_pq2_0x4 * bp = &bx[b + p_it];
                const race_block_q8_0 * yp = &vy[(b + p_it) * 4];
                const __m128 d0 = ARL_LOAD_F16X4(bp->d);
                __m128 subf = _mm_setzero_ps();
                int sb;
                for (sb = 0; sb < 4; ++sb) {
                    const __m128  d1   = _mm_set1_ps(ARL_FP16_TO_FP32(yp[sb].d));
                    const __m256i qy   = _mm256_loadu_si256((const __m256i *) (const void *) yp[sb].qs);
                    const __m256i w01  = _mm256_loadu_si256((const __m256i *) (const void *) (bp->qs + sb * 32));
                    const __m256i sy16 = _mm256_maddubs_epi16(ones8, qy);
                    __m256i i32_r[4];
                    int r;
                    for (r = 0; r < 4; ++r) {
                        __m256i c_r;
                        ARL_Q2_UNPACK_ROW(w01, sh_u32[r], m03, c_r);
                        {
                            const __m256i p   = _mm256_maddubs_epi16(c_r, qy);
                            const __m256i net = _mm256_sub_epi16(p, sy16);
                            i32_r[r] = _mm256_madd_epi16(net, ones16);
                        }
                    }
                    {
                        __m128i h4;
                        ARL_HSUM4_EPI32_AVX2(i32_r[0], i32_r[1], i32_r[2], i32_r[3], h4);
                        subf = _mm_fmadd_ps(_mm_cvtepi32_ps(h4), d1, subf);
                    }
                }
                if (p_it == 0) {
                    sumf0 = _mm_fmadd_ps(subf, d0, sumf0);
                } else {
                    sumf1 = _mm_fmadd_ps(subf, d0, sumf1);
                }
            }
        }
        if (b < nb) {
            const race_block_pq2_0x4 * bp = &bx[b];
            const race_block_q8_0 * yp = &vy[b * 4];
            const __m128 d0 = ARL_LOAD_F16X4(bp->d);
            __m128 subf = _mm_setzero_ps();
            int sb;
            for (sb = 0; sb < 4; ++sb) {
                const __m128  d1   = _mm_set1_ps(ARL_FP16_TO_FP32(yp[sb].d));
                const __m256i qy   = _mm256_loadu_si256((const __m256i *) (const void *) yp[sb].qs);
                const __m256i w01  = _mm256_loadu_si256((const __m256i *) (const void *) (bp->qs + sb * 32));
                const __m256i sy16 = _mm256_maddubs_epi16(ones8, qy);
                __m256i i32_r[4];
                int r;
                for (r = 0; r < 4; ++r) {
                    __m256i c_r;
                    ARL_Q2_UNPACK_ROW(w01, sh_u32[r], m03, c_r);
                    {
                        const __m256i p   = _mm256_maddubs_epi16(c_r, qy);
                        const __m256i net = _mm256_sub_epi16(p, sy16);
                        i32_r[r] = _mm256_madd_epi16(net, ones16);
                    }
                }
                {
                    __m128i h4;
                    ARL_HSUM4_EPI32_AVX2(i32_r[0], i32_r[1], i32_r[2], i32_r[3], h4);
                    subf = _mm_fmadd_ps(_mm_cvtepi32_ps(h4), d1, subf);
                }
            }
            sumf0 = _mm_fmadd_ps(subf, d0, sumf0);
        }
        _mm_storeu_ps(s + col, _mm_add_ps(sumf0, sumf1));
    }
}

RACE_NOINLINE RACE_TARGET_VNNI
void RACE_SYM(pq2_0_4x4_vnni)(
    int n, float * s, const race_block_pq2_0x4 * vx,
    const race_block_q8_0 * vy, int nc) {
    const int nb = n / RACE_QK_PQ2_0;
    const __m256i m03   = _mm256_set1_epi32(0x03030303);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i sh_u32[4] = {
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 0,-1,-1,-1,  1,-1,-1,-1,  2,-1,-1,-1,  3,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 4,-1,-1,-1,  5,-1,-1,-1,  6,-1,-1,-1,  7,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 8,-1,-1,-1,  9,-1,-1,-1, 10,-1,-1,-1, 11,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8(12,-1,-1,-1, 13,-1,-1,-1, 14,-1,-1,-1, 15,-1,-1,-1))
    };
    int col;

    for (col = 0; col < nc; col += 4) {
        const race_block_pq2_0x4 * bx = vx + (size_t) (col / 4) * (size_t) nb;
        __m128 sumf0 = _mm_setzero_ps();
        __m128 sumf1 = _mm_setzero_ps();
        int b = 0;

        for (; b + 1 < nb; b += 2) {
            int p_it;
            if (b + 2 < nb) {
                _mm_prefetch((const char *) (bx + b + 2), _MM_HINT_NTA);
            }
            for (p_it = 0; p_it < 2; ++p_it) {
                const race_block_pq2_0x4 * bp = &bx[b + p_it];
                const race_block_q8_0 * yp = &vy[(b + p_it) * 4];
                const __m128 d0 = ARL_LOAD_F16X4(bp->d);
                __m128 subf = _mm_setzero_ps();
                int sb;
                for (sb = 0; sb < 4; ++sb) {
                    const __m128  d1       = _mm_set1_ps(ARL_FP16_TO_FP32(yp[sb].d));
                    const __m256i qy       = _mm256_loadu_si256((const __m256i *) (const void *) yp[sb].qs);
                    const __m256i w01      = _mm256_loadu_si256((const __m256i *) (const void *) (bp->qs + sb * 32));
                    const __m256i sy32     = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ones8, qy);
                    const __m256i neg_sy32 = _mm256_sub_epi32(_mm256_setzero_si256(), sy32);
                    __m256i i32_r[4];
                    int r;
                    for (r = 0; r < 4; ++r) {
                        __m256i c_r;
                        ARL_Q2_UNPACK_ROW(w01, sh_u32[r], m03, c_r);
                        i32_r[r] = _mm256_dpbusd_avx_epi32(neg_sy32, c_r, qy);
                    }
                    {
                        __m128i h4;
                        ARL_HSUM4_EPI32_AVX2(i32_r[0], i32_r[1], i32_r[2], i32_r[3], h4);
                        subf = _mm_fmadd_ps(_mm_cvtepi32_ps(h4), d1, subf);
                    }
                }
                if (p_it == 0) {
                    sumf0 = _mm_fmadd_ps(subf, d0, sumf0);
                } else {
                    sumf1 = _mm_fmadd_ps(subf, d0, sumf1);
                }
            }
        }
        if (b < nb) {
            const race_block_pq2_0x4 * bp = &bx[b];
            const race_block_q8_0 * yp = &vy[b * 4];
            const __m128 d0 = ARL_LOAD_F16X4(bp->d);
            __m128 subf = _mm_setzero_ps();
            int sb;
            for (sb = 0; sb < 4; ++sb) {
                const __m128  d1       = _mm_set1_ps(ARL_FP16_TO_FP32(yp[sb].d));
                const __m256i qy       = _mm256_loadu_si256((const __m256i *) (const void *) yp[sb].qs);
                const __m256i w01      = _mm256_loadu_si256((const __m256i *) (const void *) (bp->qs + sb * 32));
                const __m256i sy32     = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ones8, qy);
                const __m256i neg_sy32 = _mm256_sub_epi32(_mm256_setzero_si256(), sy32);
                __m256i i32_r[4];
                int r;
                for (r = 0; r < 4; ++r) {
                    __m256i c_r;
                    ARL_Q2_UNPACK_ROW(w01, sh_u32[r], m03, c_r);
                    i32_r[r] = _mm256_dpbusd_avx_epi32(neg_sy32, c_r, qy);
                }
                {
                    __m128i h4;
                    ARL_HSUM4_EPI32_AVX2(i32_r[0], i32_r[1], i32_r[2], i32_r[3], h4);
                    subf = _mm_fmadd_ps(_mm_cvtepi32_ps(h4), d1, subf);
                }
            }
            sumf0 = _mm_fmadd_ps(subf, d0, sumf0);
        }
        _mm_storeu_ps(s + col, _mm_add_ps(sumf0, sumf1));
    }
}

RACE_NOINLINE RACE_TARGET_VNNI_INT8
void RACE_SYM(pq2_0_4x4_vnni_int8)(
    int n, float * s, const race_block_pq2_0x4 * vx,
    const race_block_q8_0 * vy, int nc) {
    const int nb = n / RACE_QK_PQ2_0;
    const __m256i m03  = _mm256_set1_epi32(0x03030303);
    const __m256i neg1 = _mm256_set1_epi8((char) -1);
    const __m256i sh_u32[4] = {
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 0,-1,-1,-1,  1,-1,-1,-1,  2,-1,-1,-1,  3,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 4,-1,-1,-1,  5,-1,-1,-1,  6,-1,-1,-1,  7,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 8,-1,-1,-1,  9,-1,-1,-1, 10,-1,-1,-1, 11,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8(12,-1,-1,-1, 13,-1,-1,-1, 14,-1,-1,-1, 15,-1,-1,-1))
    };
    int col;

    /*
     * Signed-weight VPDPBSSD path: maps {0,1,2,3} -> {-1,0,+1,+2} in int8 via
     * vpaddb(c_r, -1) and feeds directly into _mm256_dpbssd_epi32(0, w_s8, qy).
     * Eliminates the activation-sum VPDPBUSD(ones8, qy) and neg_sy32 / vpsubd
     * bias fixup completely!
     */
    for (col = 0; col < nc; col += 4) {
        const race_block_pq2_0x4 * bx = vx + (size_t) (col / 4) * (size_t) nb;
        __m128 sumf0 = _mm_setzero_ps();
        __m128 sumf1 = _mm_setzero_ps();
        int b = 0;

        for (; b + 1 < nb; b += 2) {
            int p_it;
            if (b + 2 < nb) {
                _mm_prefetch((const char *) (bx + b + 2), _MM_HINT_NTA);
            }
            for (p_it = 0; p_it < 2; ++p_it) {
                const race_block_pq2_0x4 * bp = &bx[b + p_it];
                const race_block_q8_0 * yp = &vy[(b + p_it) * 4];
                const __m128 d0 = ARL_LOAD_F16X4(bp->d);
                __m128 subf = _mm_setzero_ps();
                int sb;
                for (sb = 0; sb < 4; ++sb) {
                    const __m128  d1  = _mm_set1_ps(ARL_FP16_TO_FP32(yp[sb].d));
                    const __m256i qy  = _mm256_loadu_si256((const __m256i *) (const void *) yp[sb].qs);
                    const __m256i w01 = _mm256_loadu_si256((const __m256i *) (const void *) (bp->qs + sb * 32));
                    __m256i i32_r[4];
                    int r;
                    for (r = 0; r < 4; ++r) {
                        __m256i c_r;
                        ARL_Q2_UNPACK_ROW(w01, sh_u32[r], m03, c_r);
                        {
                            const __m256i w_s8 = _mm256_add_epi8(c_r, neg1);
                            i32_r[r] = _mm256_dpbssd_epi32(_mm256_setzero_si256(), w_s8, qy);
                        }
                    }
                    {
                        __m128i h4;
                        ARL_HSUM4_EPI32_AVX2(i32_r[0], i32_r[1], i32_r[2], i32_r[3], h4);
                        subf = _mm_fmadd_ps(_mm_cvtepi32_ps(h4), d1, subf);
                    }
                }
                if (p_it == 0) {
                    sumf0 = _mm_fmadd_ps(subf, d0, sumf0);
                } else {
                    sumf1 = _mm_fmadd_ps(subf, d0, sumf1);
                }
            }
        }
        if (b < nb) {
            const race_block_pq2_0x4 * bp = &bx[b];
            const race_block_q8_0 * yp = &vy[b * 4];
            const __m128 d0 = ARL_LOAD_F16X4(bp->d);
            __m128 subf = _mm_setzero_ps();
            int sb;
            for (sb = 0; sb < 4; ++sb) {
                const __m128  d1  = _mm_set1_ps(ARL_FP16_TO_FP32(yp[sb].d));
                const __m256i qy  = _mm256_loadu_si256((const __m256i *) (const void *) yp[sb].qs);
                const __m256i w01 = _mm256_loadu_si256((const __m256i *) (const void *) (bp->qs + sb * 32));
                __m256i i32_r[4];
                int r;
                for (r = 0; r < 4; ++r) {
                    __m256i c_r;
                    ARL_Q2_UNPACK_ROW(w01, sh_u32[r], m03, c_r);
                    {
                        const __m256i w_s8 = _mm256_add_epi8(c_r, neg1);
                        i32_r[r] = _mm256_dpbssd_epi32(_mm256_setzero_si256(), w_s8, qy);
                    }
                }
                {
                    __m128i h4;
                    ARL_HSUM4_EPI32_AVX2(i32_r[0], i32_r[1], i32_r[2], i32_r[3], h4);
                    subf = _mm_fmadd_ps(_mm_cvtepi32_ps(h4), d1, subf);
                }
            }
            sumf0 = _mm_fmadd_ps(subf, d0, sumf0);
        }
        _mm_storeu_ps(s + col, _mm_add_ps(sumf0, sumf1));
    }
}

/* ==========================================================================
 * 3. Q4_K 4x4 GEMV: AVX2 vs AVX-VNNI (VPDPBUSD) vs AVX-VNNI-INT8 (VPDPBSSD)
 * ========================================================================== */

#define ARL_Q4K_LOAD_ACT_PAIR(ap128, sh_pair, out256) do { \
    const __m256i _b = _mm256_broadcastsi128_si256(ap128); \
    (out256) = _mm256_shuffle_epi8(_b, (sh_pair)); \
} while (0)

#define ARL_Q4K_UNPACK_SCALES(bptr, s03, s47, m03, m47) do { \
    const __m128i _m63 = _mm_set1_epi8(0x3F); \
    const __m128i _m48 = _mm_set1_epi8(0x30); \
    const __m128i _m15 = _mm_set1_epi8(0x0F); \
    const __m128i _sca = _mm_loadu_si128((const __m128i *) (const void *) ((bptr).scales +  0)); \
    const __m128i _scb = _mm_loadu_si128((const __m128i *) (const void *) ((bptr).scales + 16)); \
    const __m128i _scc = _mm_loadu_si128((const __m128i *) (const void *) ((bptr).scales + 32)); \
    (s03) = _mm_and_si128(_sca, _m63); \
    (m03) = _mm_and_si128(_scb, _m63); \
    (s47) = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(_sca, 2), _m48), _mm_and_si128(_scc, _m15)); \
    (m47) = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(_scb, 2), _m48), _mm_and_si128(_mm_srli_epi16(_scc, 4), _m15)); \
} while (0)

RACE_NOINLINE RACE_TARGET_AVX2
void RACE_SYM(q4_k_4x4_avx2)(
    int n, float * s, const race_block_q4_Kx4 * vx,
    const race_block_q8_K * vy, int nc) {
    const int nb = n / RACE_QK_K;
    const __m256i m0F = _mm256_set1_epi8(0x0F);
    const __m256i sh_pair01 = _mm256_set_epi8(
         7, 6, 5, 4,  7, 6, 5, 4,  7, 6, 5, 4,  7, 6, 5, 4,
         3, 2, 1, 0,  3, 2, 1, 0,  3, 2, 1, 0,  3, 2, 1, 0);
    const __m256i sh_pair23 = _mm256_set_epi8(
        15,14,13,12, 15,14,13,12, 15,14,13,12, 15,14,13,12,
        11,10, 9, 8, 11,10, 9, 8, 11,10, 9, 8, 11,10, 9, 8);
    const __m128i shuf_sc[4] = {
        _mm_set_epi8(-1,  3, -1,  3, -1,  2, -1,  2, -1,  1, -1,  1, -1,  0, -1,  0),
        _mm_set_epi8(-1,  7, -1,  7, -1,  6, -1,  6, -1,  5, -1,  5, -1,  4, -1,  4),
        _mm_set_epi8(-1, 11, -1, 11, -1, 10, -1, 10, -1,  9, -1,  9, -1,  8, -1,  8),
        _mm_set_epi8(-1, 15, -1, 15, -1, 14, -1, 14, -1, 13, -1, 13, -1, 12, -1, 12)
    };
    const __m128i shuf_mn_pair[2] = {
        _mm_set_epi8(-1,  7, -1,  3, -1,  6, -1,  2, -1,  5, -1,  1, -1,  4, -1,  0),
        _mm_set_epi8(-1, 15, -1, 11, -1, 14, -1, 10, -1, 13, -1,  9, -1, 12, -1,  8)
    };
    int x;

    for (x = 0; x < nc / 4; ++x) {
        const race_block_q4_Kx4 * b_ptr = vx + (size_t) x * (size_t) nb;
        __m128 acc = _mm_setzero_ps();
        __m128 min = _mm_setzero_ps();
        int l;

        if (x + 1 < nc / 4) {
            _mm_prefetch((const char *) (b_ptr + nb), _MM_HINT_NTA);
        }

        for (l = 0; l < nb; ++l) {
            const race_block_q4_Kx4 * bp = &b_ptr[l];
            const race_block_q8_K * ap = &vy[l];
            __m128i s03, s47, m03, m47;
            __m128i iacc = _mm_setzero_si128();
            __m128i imin = _mm_setzero_si128();
            __m128i bs_pairs;
            int sb;

            if (l + 2 < nb) {
                _mm_prefetch((const char *) (b_ptr + l + 2) + 0, _MM_HINT_NTA);
                _mm_prefetch((const char *) (b_ptr + l + 2) + 256, _MM_HINT_NTA);
            }

            ARL_Q4K_UNPACK_SCALES(*bp, s03, s47, m03, m47);
            bs_pairs = _mm_hadd_epi16(
                _mm_loadu_si128((const __m128i *) (const void *) (ap->bsums + 0)),
                _mm_loadu_si128((const __m128i *) (const void *) (ap->bsums + 8)));

            for (sb = 0; sb < 4; ++sb) {
                const uint8_t * qp = bp->qs + sb * 128;
                const int8_t  * aqp = ap->qs + sb * 64;
                const __m128i alo0 = _mm_loadu_si128((const __m128i *) (const void *) (aqp + 0));
                const __m128i alo1 = _mm_loadu_si128((const __m128i *) (const void *) (aqp + 16));
                const __m128i ahi0 = _mm_loadu_si128((const __m128i *) (const void *) (aqp + 32));
                const __m128i ahi1 = _mm_loadu_si128((const __m128i *) (const void *) (aqp + 48));
                __m256i p16_0 = _mm256_setzero_si256();
                __m256i p16_1 = _mm256_setzero_si256();
                int k;

                for (k = 0; k < 4; ++k) {
                    const __m256i qr = _mm256_loadu_si256((const __m256i *) (const void *) (qp + k * 32));
                    const __m256i u0 = _mm256_and_si256(qr, m0F);
                    const __m256i u1 = _mm256_and_si256(_mm256_srli_epi16(qr, 4), m0F);
                    const __m128i src_lo = (k < 2) ? alo0 : alo1;
                    const __m128i src_hi = (k < 2) ? ahi0 : ahi1;
                    const __m256i sh_p   = (k & 1) ? sh_pair23 : sh_pair01;
                    __m256i av0, av1;
                    ARL_Q4K_LOAD_ACT_PAIR(src_lo, sh_p, av0);
                    ARL_Q4K_LOAD_ACT_PAIR(src_hi, sh_p, av1);
                    p16_0 = _mm256_add_epi16(p16_0, _mm256_maddubs_epi16(u0, av0));
                    p16_1 = _mm256_add_epi16(p16_1, _mm256_maddubs_epi16(u1, av1));
                }

                {
                    const __m128i s_vec  = (sb < 2) ? s03 : s47;
                    const __m128i m_vec  = (sb < 2) ? m03 : m47;
                    const int     sb_off = (sb & 1) * 2;
                    const __m128i sc_ev  = _mm_shuffle_epi8(s_vec, shuf_sc[sb_off + 0]);
                    const __m128i sc_od  = _mm_shuffle_epi8(s_vec, shuf_sc[sb_off + 1]);
                    const __m128i s16_0  = _mm_add_epi16(_mm256_castsi256_si128(p16_0), _mm256_extracti128_si256(p16_0, 1));
                    const __m128i s16_1  = _mm_add_epi16(_mm256_castsi256_si128(p16_1), _mm256_extracti128_si256(p16_1, 1));
                    const __m128i mn_pr  = _mm_shuffle_epi8(m_vec, shuf_mn_pair[sb & 1]);
                    const __m128i bpair  =
                        (sb == 0) ? _mm_shuffle_epi32(bs_pairs, 0x00) :
                        (sb == 1) ? _mm_shuffle_epi32(bs_pairs, 0x55) :
                        (sb == 2) ? _mm_shuffle_epi32(bs_pairs, 0xAA) :
                                    _mm_shuffle_epi32(bs_pairs, 0xFF);
                    iacc = _mm_add_epi32(iacc, _mm_madd_epi16(s16_0, sc_ev));
                    iacc = _mm_add_epi32(iacc, _mm_madd_epi16(s16_1, sc_od));
                    imin = _mm_add_epi32(imin, _mm_madd_epi16(mn_pr, bpair));
                }
            }

            {
                const __m128 da   = _mm_set1_ps(ap->d);
                const __m128 d03  = _mm_mul_ps(ARL_LOAD_F16X4(bp->d), da);
                const __m128 dm03 = _mm_mul_ps(ARL_LOAD_F16X4(bp->dmin), da);
                acc = _mm_fmadd_ps(_mm_cvtepi32_ps(iacc), d03, acc);
                min = _mm_fmadd_ps(_mm_cvtepi32_ps(imin), dm03, min);
            }
        }
        _mm_storeu_ps(s + (size_t) x * 4, _mm_sub_ps(acc, min));
    }
}

RACE_NOINLINE RACE_TARGET_VNNI
void RACE_SYM(q4_k_4x4_vnni)(
    int n, float * s, const race_block_q4_Kx4 * vx,
    const race_block_q8_K * vy, int nc) {
    const int nb = n / RACE_QK_K;
    const __m256i m0F = _mm256_set1_epi8(0x0F);
    const __m256i sh_pair01 = _mm256_set_epi8(
         7, 6, 5, 4,  7, 6, 5, 4,  7, 6, 5, 4,  7, 6, 5, 4,
         3, 2, 1, 0,  3, 2, 1, 0,  3, 2, 1, 0,  3, 2, 1, 0);
    const __m256i sh_pair23 = _mm256_set_epi8(
        15,14,13,12, 15,14,13,12, 15,14,13,12, 15,14,13,12,
        11,10, 9, 8, 11,10, 9, 8, 11,10, 9, 8, 11,10, 9, 8);
    const __m128i shuf_mn_pair[2] = {
        _mm_set_epi8(-1,  7, -1,  3, -1,  6, -1,  2, -1,  5, -1,  1, -1,  4, -1,  0),
        _mm_set_epi8(-1, 15, -1, 11, -1, 14, -1, 10, -1, 13, -1,  9, -1, 12, -1,  8)
    };
    int x;

    for (x = 0; x < nc / 4; ++x) {
        const race_block_q4_Kx4 * b_ptr = vx + (size_t) x * (size_t) nb;
        __m128 acc = _mm_setzero_ps();
        __m128 min = _mm_setzero_ps();
        int l;

        if (x + 1 < nc / 4) {
            _mm_prefetch((const char *) (b_ptr + nb), _MM_HINT_NTA);
        }

        for (l = 0; l < nb; ++l) {
            const race_block_q4_Kx4 * bp = &b_ptr[l];
            const race_block_q8_K * ap = &vy[l];
            __m128i s03, s47, m03, m47;
            __m128i iacc = _mm_setzero_si128();
            __m128i imin = _mm_setzero_si128();
            __m128i bs_pairs;
            int sb;

            if (l + 2 < nb) {
                _mm_prefetch((const char *) (b_ptr + l + 2) + 0, _MM_HINT_NTA);
                _mm_prefetch((const char *) (b_ptr + l + 2) + 256, _MM_HINT_NTA);
            }

            ARL_Q4K_UNPACK_SCALES(*bp, s03, s47, m03, m47);
            bs_pairs = _mm_hadd_epi16(
                _mm_loadu_si128((const __m128i *) (const void *) (ap->bsums + 0)),
                _mm_loadu_si128((const __m128i *) (const void *) (ap->bsums + 8)));

            for (sb = 0; sb < 4; ++sb) {
                const uint8_t * qp = bp->qs + sb * 128;
                const int8_t  * aqp = ap->qs + sb * 64;
                const __m128i alo0 = _mm_loadu_si128((const __m128i *) (const void *) (aqp + 0));
                const __m128i alo1 = _mm_loadu_si128((const __m128i *) (const void *) (aqp + 16));
                const __m128i ahi0 = _mm_loadu_si128((const __m128i *) (const void *) (aqp + 32));
                const __m128i ahi1 = _mm_loadu_si128((const __m128i *) (const void *) (aqp + 48));
                __m256i p32_0 = _mm256_setzero_si256();
                __m256i p32_1 = _mm256_setzero_si256();
                int k;

                for (k = 0; k < 4; ++k) {
                    const __m256i qr = _mm256_loadu_si256((const __m256i *) (const void *) (qp + k * 32));
                    const __m256i u0 = _mm256_and_si256(qr, m0F);
                    const __m256i u1 = _mm256_and_si256(_mm256_srli_epi16(qr, 4), m0F);
                    const __m128i src_lo = (k < 2) ? alo0 : alo1;
                    const __m128i src_hi = (k < 2) ? ahi0 : ahi1;
                    const __m256i sh_p   = (k & 1) ? sh_pair23 : sh_pair01;
                    __m256i av0, av1;
                    ARL_Q4K_LOAD_ACT_PAIR(src_lo, sh_p, av0);
                    ARL_Q4K_LOAD_ACT_PAIR(src_hi, sh_p, av1);
                    p32_0 = _mm256_dpbusd_avx_epi32(p32_0, u0, av0);
                    p32_1 = _mm256_dpbusd_avx_epi32(p32_1, u1, av1);
                }

                {
                    const __m128i s_vec  = (sb < 2) ? s03 : s47;
                    const __m128i m_vec  = (sb < 2) ? m03 : m47;
                    const __m128i s_sh   = (sb & 1) ? _mm_srli_si128(s_vec, 8) : s_vec;
                    const __m128i sc_ev  = _mm_cvtepu8_epi32(s_sh);
                    const __m128i sc_od  = _mm_cvtepu8_epi32(_mm_srli_si128(s_sh, 4));
                    const __m128i s32_0  = ARL_FOLD_256_TO_128_I32(p32_0);
                    const __m128i s32_1  = ARL_FOLD_256_TO_128_I32(p32_1);
                    const __m128i mn_pr  = _mm_shuffle_epi8(m_vec, shuf_mn_pair[sb & 1]);
                    const __m128i bpair  =
                        (sb == 0) ? _mm_shuffle_epi32(bs_pairs, 0x00) :
                        (sb == 1) ? _mm_shuffle_epi32(bs_pairs, 0x55) :
                        (sb == 2) ? _mm_shuffle_epi32(bs_pairs, 0xAA) :
                                    _mm_shuffle_epi32(bs_pairs, 0xFF);
                    iacc = _mm_add_epi32(iacc, _mm_mullo_epi32(s32_0, sc_ev));
                    iacc = _mm_add_epi32(iacc, _mm_mullo_epi32(s32_1, sc_od));
                    imin = _mm_add_epi32(imin, _mm_madd_epi16(mn_pr, bpair));
                }
            }

            {
                const __m128 da   = _mm_set1_ps(ap->d);
                const __m128 d03  = _mm_mul_ps(ARL_LOAD_F16X4(bp->d), da);
                const __m128 dm03 = _mm_mul_ps(ARL_LOAD_F16X4(bp->dmin), da);
                acc = _mm_fmadd_ps(_mm_cvtepi32_ps(iacc), d03, acc);
                min = _mm_fmadd_ps(_mm_cvtepi32_ps(imin), dm03, min);
            }
        }
        _mm_storeu_ps(s + (size_t) x * 4, _mm_sub_ps(acc, min));
    }
}

RACE_NOINLINE RACE_TARGET_VNNI_INT8
void RACE_SYM(q4_k_4x4_vnni_int8)(
    int n, float * s, const race_block_q4_Kx4 * vx,
    const race_block_q8_K * vy, int nc) {
    const int nb = n / RACE_QK_K;
    const __m256i m0F = _mm256_set1_epi8(0x0F);
    const __m256i sh_pair01 = _mm256_set_epi8(
         7, 6, 5, 4,  7, 6, 5, 4,  7, 6, 5, 4,  7, 6, 5, 4,
         3, 2, 1, 0,  3, 2, 1, 0,  3, 2, 1, 0,  3, 2, 1, 0);
    const __m256i sh_pair23 = _mm256_set_epi8(
        15,14,13,12, 15,14,13,12, 15,14,13,12, 15,14,13,12,
        11,10, 9, 8, 11,10, 9, 8, 11,10, 9, 8, 11,10, 9, 8);
    const __m128i shuf_mn_pair[2] = {
        _mm_set_epi8(-1,  7, -1,  3, -1,  6, -1,  2, -1,  5, -1,  1, -1,  4, -1,  0),
        _mm_set_epi8(-1, 15, -1, 11, -1, 14, -1, 10, -1, 13, -1,  9, -1, 12, -1,  8)
    };
    int x;

    /* u0, u1 in [0..15] are valid positive int8; VPDPBSSD accumulates straight to int32 */
    for (x = 0; x < nc / 4; ++x) {
        const race_block_q4_Kx4 * b_ptr = vx + (size_t) x * (size_t) nb;
        __m128 acc = _mm_setzero_ps();
        __m128 min = _mm_setzero_ps();
        int l;

        if (x + 1 < nc / 4) {
            _mm_prefetch((const char *) (b_ptr + nb), _MM_HINT_NTA);
        }

        for (l = 0; l < nb; ++l) {
            const race_block_q4_Kx4 * bp = &b_ptr[l];
            const race_block_q8_K * ap = &vy[l];
            __m128i s03, s47, m03, m47;
            __m128i iacc = _mm_setzero_si128();
            __m128i imin = _mm_setzero_si128();
            __m128i bs_pairs;
            int sb;

            if (l + 2 < nb) {
                _mm_prefetch((const char *) (b_ptr + l + 2) + 0, _MM_HINT_NTA);
                _mm_prefetch((const char *) (b_ptr + l + 2) + 256, _MM_HINT_NTA);
            }

            ARL_Q4K_UNPACK_SCALES(*bp, s03, s47, m03, m47);
            bs_pairs = _mm_hadd_epi16(
                _mm_loadu_si128((const __m128i *) (const void *) (ap->bsums + 0)),
                _mm_loadu_si128((const __m128i *) (const void *) (ap->bsums + 8)));

            for (sb = 0; sb < 4; ++sb) {
                const uint8_t * qp = bp->qs + sb * 128;
                const int8_t  * aqp = ap->qs + sb * 64;
                const __m128i alo0 = _mm_loadu_si128((const __m128i *) (const void *) (aqp + 0));
                const __m128i alo1 = _mm_loadu_si128((const __m128i *) (const void *) (aqp + 16));
                const __m128i ahi0 = _mm_loadu_si128((const __m128i *) (const void *) (aqp + 32));
                const __m128i ahi1 = _mm_loadu_si128((const __m128i *) (const void *) (aqp + 48));
                __m256i p32_0 = _mm256_setzero_si256();
                __m256i p32_1 = _mm256_setzero_si256();
                int k;

                for (k = 0; k < 4; ++k) {
                    const __m256i qr = _mm256_loadu_si256((const __m256i *) (const void *) (qp + k * 32));
                    const __m256i u0 = _mm256_and_si256(qr, m0F);
                    const __m256i u1 = _mm256_and_si256(_mm256_srli_epi16(qr, 4), m0F);
                    const __m128i src_lo = (k < 2) ? alo0 : alo1;
                    const __m128i src_hi = (k < 2) ? ahi0 : ahi1;
                    const __m256i sh_p   = (k & 1) ? sh_pair23 : sh_pair01;
                    __m256i av0, av1;
                    ARL_Q4K_LOAD_ACT_PAIR(src_lo, sh_p, av0);
                    ARL_Q4K_LOAD_ACT_PAIR(src_hi, sh_p, av1);
                    p32_0 = _mm256_dpbssd_epi32(p32_0, u0, av0);
                    p32_1 = _mm256_dpbssd_epi32(p32_1, u1, av1);
                }

                {
                    const __m128i s_vec  = (sb < 2) ? s03 : s47;
                    const __m128i m_vec  = (sb < 2) ? m03 : m47;
                    const __m128i s_sh   = (sb & 1) ? _mm_srli_si128(s_vec, 8) : s_vec;
                    const __m128i sc_ev  = _mm_cvtepu8_epi32(s_sh);
                    const __m128i sc_od  = _mm_cvtepu8_epi32(_mm_srli_si128(s_sh, 4));
                    const __m128i s32_0  = ARL_FOLD_256_TO_128_I32(p32_0);
                    const __m128i s32_1  = ARL_FOLD_256_TO_128_I32(p32_1);
                    const __m128i mn_pr  = _mm_shuffle_epi8(m_vec, shuf_mn_pair[sb & 1]);
                    const __m128i bpair  =
                        (sb == 0) ? _mm_shuffle_epi32(bs_pairs, 0x00) :
                        (sb == 1) ? _mm_shuffle_epi32(bs_pairs, 0x55) :
                        (sb == 2) ? _mm_shuffle_epi32(bs_pairs, 0xAA) :
                                    _mm_shuffle_epi32(bs_pairs, 0xFF);
                    iacc = _mm_add_epi32(iacc, _mm_mullo_epi32(s32_0, sc_ev));
                    iacc = _mm_add_epi32(iacc, _mm_mullo_epi32(s32_1, sc_od));
                    imin = _mm_add_epi32(imin, _mm_madd_epi16(mn_pr, bpair));
                }
            }

            {
                const __m128 da   = _mm_set1_ps(ap->d);
                const __m128 d03  = _mm_mul_ps(ARL_LOAD_F16X4(bp->d), da);
                const __m128 dm03 = _mm_mul_ps(ARL_LOAD_F16X4(bp->dmin), da);
                acc = _mm_fmadd_ps(_mm_cvtepi32_ps(iacc), d03, acc);
                min = _mm_fmadd_ps(_mm_cvtepi32_ps(imin), dm03, min);
            }
        }
        _mm_storeu_ps(s + (size_t) x * 4, _mm_sub_ps(acc, min));
    }
}

/* ==========================================================================
 * 4. PTQ1_0 C-14 x16 GEMV (256-bit 2-panel _mm256_shuffle_epi8 + _mm256_sign_epi16)
 * ========================================================================== */

#define ARL_LOAD_2P_128(p0, p1) \
    _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *) (const void *) (p0))), _mm_loadu_si128((const __m128i *) (const void *) (p1)), 1)

#define ARL_C14_LOOKUP_2P(idx256, sg256, bit_k, aux256, lut_ptr, sub_ev, sub_od) do { \
    const __m256i _lo256  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (const void *) (lut_ptr)->lo)); \
    const __m256i _hi256  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (const void *) (lut_ptr)->hi)); \
    const __m256i _vlo    = _mm256_shuffle_epi8(_lo256, (idx256)); \
    const __m256i _vhi    = _mm256_shuffle_epi8(_hi256, (idx256)); \
    const __m256i _val_ev = _mm256_unpacklo_epi8(_vlo, _vhi); \
    const __m256i _val_od = _mm256_unpackhi_epi8(_vlo, _vhi); \
    const __m256i _t_sh   = ((bit_k) == 7) ? (sg256) : _mm256_slli_epi16((sg256), 7 - (bit_k)); \
    const __m256i _t_nz   = _mm256_or_si256(_t_sh, (aux256)); \
    const __m256i _sm_ev  = _mm256_unpacklo_epi8(_t_nz, _t_nz); \
    const __m256i _sm_od  = _mm256_unpackhi_epi8(_t_nz, _t_nz); \
    (sub_ev) = _mm256_add_epi16((sub_ev), _mm256_sign_epi16(_val_ev, _sm_ev)); \
    (sub_od) = _mm256_add_epi16((sub_od), _mm256_sign_epi16(_val_od, _sm_od)); \
} while (0)

#define ARL_C14_FLUSH_2P(sub_ev, sub_od, vd1_256, accf_p0, accf_p1) do { \
    const __m256i _i0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(sub_ev)); \
    const __m256i _i1 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(sub_od)); \
    const __m256i _i2 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256((sub_ev), 1)); \
    const __m256i _i3 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256((sub_od), 1)); \
    (accf_p0)[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_i0), (vd1_256), (accf_p0)[0]); \
    (accf_p0)[1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_i1), (vd1_256), (accf_p0)[1]); \
    (accf_p1)[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_i2), (vd1_256), (accf_p1)[0]); \
    (accf_p1)[1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_i3), (vd1_256), (accf_p1)[1]); \
} while (0)

#define ARL_C14_LOOKUP_1P(idx128, sg128, bit_k, aux128, lut_ptr, ev128, od128) do { \
    const __m128i _vlo    = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *) (const void *) (lut_ptr)->lo), (idx128)); \
    const __m128i _vhi    = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *) (const void *) (lut_ptr)->hi), (idx128)); \
    const __m128i _val_ev = _mm_unpacklo_epi8(_vlo, _vhi); \
    const __m128i _val_od = _mm_unpackhi_epi8(_vlo, _vhi); \
    const __m128i _t_sh   = ((bit_k) == 7) ? (sg128) : _mm_slli_epi16((sg128), 7 - (bit_k)); \
    const __m128i _t_nz   = _mm_or_si128(_t_sh, (aux128)); \
    const __m128i _sm_ev  = _mm_unpacklo_epi8(_t_nz, _t_nz); \
    const __m128i _sm_od  = _mm_unpackhi_epi8(_t_nz, _t_nz); \
    (ev128) = _mm_add_epi16((ev128), _mm_sign_epi16(_val_ev, _sm_ev)); \
    (od128) = _mm_add_epi16((od128), _mm_sign_epi16(_val_od, _sm_od)); \
} while (0)

RACE_NOINLINE RACE_TARGET_AVX2
void RACE_SYM(ptq1_0_c14_x16)(
    int n, float * s, const race_block_ptq1_0_c14x16 * vx,
    const race_block_q8_0 * vy, const race_c14_triplet_lut * lut, int nc) {
    const int nb = n / RACE_QK_PTQ1_0;
    const __m256i m0F256 = _mm256_set1_epi8(0x0F);
    const __m256i aux256 = _mm256_set1_epi8(1);
    int col = 0;

    for (; col + 32 <= nc; col += 32) {
        const race_block_ptq1_0_c14x16 * p0 = vx + (size_t) (col / 16 + 0) * (size_t) nb;
        const race_block_ptq1_0_c14x16 * p1 = vx + (size_t) (col / 16 + 1) * (size_t) nb;
        __m256 sumf_p0[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
        __m256 sumf_p1[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
        int b;

        for (b = 0; b < nb; ++b) {
            const race_block_ptq1_0_c14x16 * bx0 = &p0[b];
            const race_block_ptq1_0_c14x16 * bx1 = &p1[b];
            const race_c14_triplet_lut * blut = lut + (size_t) b * 44;
            const race_block_q8_0 * by = vy + (size_t) b * 4;
            __m256 subf_p0[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
            __m256 subf_p1[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
            __m256 vd1_256[4];
            __m256i sub_ev, sub_od, sg0, sg1, sg2, sg3, sg4, sgt, w, w11, w40;

            if (b + 1 < nb) {
                _mm_prefetch((const char *) (bx0 + 1), _MM_HINT_T0);
                _mm_prefetch((const char *) (bx1 + 1), _MM_HINT_T0);
            }

            vd1_256[0] = _mm256_set1_ps(ARL_FP16_TO_FP32(by[0].d));
            vd1_256[1] = _mm256_set1_ps(ARL_FP16_TO_FP32(by[1].d));
            vd1_256[2] = _mm256_set1_ps(ARL_FP16_TO_FP32(by[2].d));
            vd1_256[3] = _mm256_set1_ps(ARL_FP16_TO_FP32(by[3].d));

            /* sb = 0 (triplets 0..10) */
            sub_ev = _mm256_setzero_si256();
            sub_od = _mm256_setzero_si256();
            sg0 = ARL_LOAD_2P_128(bx0->octs[0].sgn, bx1->octs[0].sgn);
            w = ARL_LOAD_2P_128(bx0->octs[0].nib[0], bx1->octs[0].nib[0]);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(w, m0F256), sg0, 0, aux256, &blut[0], sub_ev, sub_od);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg0, 1, aux256, &blut[1], sub_ev, sub_od);
            w = ARL_LOAD_2P_128(bx0->octs[0].nib[1], bx1->octs[0].nib[1]);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(w, m0F256), sg0, 2, aux256, &blut[2], sub_ev, sub_od);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg0, 3, aux256, &blut[3], sub_ev, sub_od);
            w = ARL_LOAD_2P_128(bx0->octs[0].nib[2], bx1->octs[0].nib[2]);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(w, m0F256), sg0, 4, aux256, &blut[4], sub_ev, sub_od);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg0, 5, aux256, &blut[5], sub_ev, sub_od);
            w = ARL_LOAD_2P_128(bx0->octs[0].nib[3], bx1->octs[0].nib[3]);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(w, m0F256), sg0, 6, aux256, &blut[6], sub_ev, sub_od);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg0, 7, aux256, &blut[7], sub_ev, sub_od);
            sg1 = ARL_LOAD_2P_128(bx0->octs[1].sgn, bx1->octs[1].sgn);
            w = ARL_LOAD_2P_128(bx0->octs[1].nib[0], bx1->octs[1].nib[0]);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(w, m0F256), sg1, 0, aux256, &blut[8], sub_ev, sub_od);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg1, 1, aux256, &blut[9], sub_ev, sub_od);
            w11 = ARL_LOAD_2P_128(bx0->octs[1].nib[1], bx1->octs[1].nib[1]);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(w11, m0F256), sg1, 2, aux256, &blut[10], sub_ev, sub_od);
            ARL_C14_FLUSH_2P(sub_ev, sub_od, vd1_256[0], subf_p0, subf_p1);

            /* sb = 1 (triplets 11..21) */
            sub_ev = _mm256_setzero_si256();
            sub_od = _mm256_setzero_si256();
            ARL_C14_LOOKUP_2P(_mm256_and_si256(_mm256_srli_epi16(w11, 4), m0F256), sg1, 3, aux256, &blut[11], sub_ev, sub_od);
            w = ARL_LOAD_2P_128(bx0->octs[1].nib[2], bx1->octs[1].nib[2]);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(w, m0F256), sg1, 4, aux256, &blut[12], sub_ev, sub_od);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg1, 5, aux256, &blut[13], sub_ev, sub_od);
            w = ARL_LOAD_2P_128(bx0->octs[1].nib[3], bx1->octs[1].nib[3]);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(w, m0F256), sg1, 6, aux256, &blut[14], sub_ev, sub_od);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg1, 7, aux256, &blut[15], sub_ev, sub_od);
            sg2 = ARL_LOAD_2P_128(bx0->octs[2].sgn, bx1->octs[2].sgn);
            w = ARL_LOAD_2P_128(bx0->octs[2].nib[0], bx1->octs[2].nib[0]);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(w, m0F256), sg2, 0, aux256, &blut[16], sub_ev, sub_od);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg2, 1, aux256, &blut[17], sub_ev, sub_od);
            w = ARL_LOAD_2P_128(bx0->octs[2].nib[1], bx1->octs[2].nib[1]);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(w, m0F256), sg2, 2, aux256, &blut[18], sub_ev, sub_od);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg2, 3, aux256, &blut[19], sub_ev, sub_od);
            w = ARL_LOAD_2P_128(bx0->octs[2].nib[2], bx1->octs[2].nib[2]);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(w, m0F256), sg2, 4, aux256, &blut[20], sub_ev, sub_od);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg2, 5, aux256, &blut[21], sub_ev, sub_od);
            ARL_C14_FLUSH_2P(sub_ev, sub_od, vd1_256[1], subf_p0, subf_p1);

            /* sb = 2 (triplets 22..32) */
            sub_ev = _mm256_setzero_si256();
            sub_od = _mm256_setzero_si256();
            w = ARL_LOAD_2P_128(bx0->octs[2].nib[3], bx1->octs[2].nib[3]);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(w, m0F256), sg2, 6, aux256, &blut[22], sub_ev, sub_od);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg2, 7, aux256, &blut[23], sub_ev, sub_od);
            sg3 = ARL_LOAD_2P_128(bx0->octs[3].sgn, bx1->octs[3].sgn);
            w = ARL_LOAD_2P_128(bx0->octs[3].nib[0], bx1->octs[3].nib[0]);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(w, m0F256), sg3, 0, aux256, &blut[24], sub_ev, sub_od);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg3, 1, aux256, &blut[25], sub_ev, sub_od);
            w = ARL_LOAD_2P_128(bx0->octs[3].nib[1], bx1->octs[3].nib[1]);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(w, m0F256), sg3, 2, aux256, &blut[26], sub_ev, sub_od);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg3, 3, aux256, &blut[27], sub_ev, sub_od);
            w = ARL_LOAD_2P_128(bx0->octs[3].nib[2], bx1->octs[3].nib[2]);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(w, m0F256), sg3, 4, aux256, &blut[28], sub_ev, sub_od);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg3, 5, aux256, &blut[29], sub_ev, sub_od);
            w = ARL_LOAD_2P_128(bx0->octs[3].nib[3], bx1->octs[3].nib[3]);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(w, m0F256), sg3, 6, aux256, &blut[30], sub_ev, sub_od);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg3, 7, aux256, &blut[31], sub_ev, sub_od);
            sg4 = ARL_LOAD_2P_128(bx0->octs[4].sgn, bx1->octs[4].sgn);
            w40 = ARL_LOAD_2P_128(bx0->octs[4].nib[0], bx1->octs[4].nib[0]);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(w40, m0F256), sg4, 0, aux256, &blut[32], sub_ev, sub_od);
            ARL_C14_FLUSH_2P(sub_ev, sub_od, vd1_256[2], subf_p0, subf_p1);

            /* sb = 3 (triplets 33..43) */
            sub_ev = _mm256_setzero_si256();
            sub_od = _mm256_setzero_si256();
            ARL_C14_LOOKUP_2P(_mm256_and_si256(_mm256_srli_epi16(w40, 4), m0F256), sg4, 1, aux256, &blut[33], sub_ev, sub_od);
            w = ARL_LOAD_2P_128(bx0->octs[4].nib[1], bx1->octs[4].nib[1]);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(w, m0F256), sg4, 2, aux256, &blut[34], sub_ev, sub_od);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg4, 3, aux256, &blut[35], sub_ev, sub_od);
            w = ARL_LOAD_2P_128(bx0->octs[4].nib[2], bx1->octs[4].nib[2]);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(w, m0F256), sg4, 4, aux256, &blut[36], sub_ev, sub_od);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg4, 5, aux256, &blut[37], sub_ev, sub_od);
            w = ARL_LOAD_2P_128(bx0->octs[4].nib[3], bx1->octs[4].nib[3]);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(w, m0F256), sg4, 6, aux256, &blut[38], sub_ev, sub_od);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg4, 7, aux256, &blut[39], sub_ev, sub_od);
            sgt = ARL_LOAD_2P_128(bx0->tail4.sgn, bx1->tail4.sgn);
            w = ARL_LOAD_2P_128(bx0->tail4.nib[0], bx1->tail4.nib[0]);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(w, m0F256), sgt, 0, aux256, &blut[40], sub_ev, sub_od);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sgt, 1, aux256, &blut[41], sub_ev, sub_od);
            w = ARL_LOAD_2P_128(bx0->tail4.nib[1], bx1->tail4.nib[1]);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(w, m0F256), sgt, 2, aux256, &blut[42], sub_ev, sub_od);
            ARL_C14_LOOKUP_2P(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sgt, 3, aux256, &blut[43], sub_ev, sub_od);
            ARL_C14_FLUSH_2P(sub_ev, sub_od, vd1_256[3], subf_p0, subf_p1);

            {
                const __m256 d0_ev = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (const void *) bx0->d));
                const __m256 d0_od = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (const void *) (bx0->d + 8)));
                const __m256 d1_ev = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (const void *) bx1->d));
                const __m256 d1_od = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (const void *) (bx1->d + 8)));
                sumf_p0[0] = _mm256_fmadd_ps(subf_p0[0], d0_ev, sumf_p0[0]);
                sumf_p0[1] = _mm256_fmadd_ps(subf_p0[1], d0_od, sumf_p0[1]);
                sumf_p1[0] = _mm256_fmadd_ps(subf_p1[0], d1_ev, sumf_p1[0]);
                sumf_p1[1] = _mm256_fmadd_ps(subf_p1[1], d1_od, sumf_p1[1]);
            }
        }
        _mm256_storeu_ps(s + col +  0, sumf_p0[0]);
        _mm256_storeu_ps(s + col +  8, sumf_p0[1]);
        _mm256_storeu_ps(s + col + 16, sumf_p1[0]);
        _mm256_storeu_ps(s + col + 24, sumf_p1[1]);
    }

    for (; col + 16 <= nc; col += 16) {
        const race_block_ptq1_0_c14x16 * p0 = vx + (size_t) (col / 16) * (size_t) nb;
        const __m128i m0F = _mm_set1_epi8(0x0F);
        const __m128i aux = _mm_set1_epi8(1);
        __m256 sumf0 = _mm256_setzero_ps();
        __m256 sumf1 = _mm256_setzero_ps();
        int b;
        for (b = 0; b < nb; ++b) {
            const race_block_ptq1_0_c14x16 * bx = &p0[b];
            const race_c14_triplet_lut * blut = lut + (size_t) b * 44;
            const race_block_q8_0 * by = vy + (size_t) b * 4;
            __m256 subf0 = _mm256_setzero_ps(), subf1 = _mm256_setzero_ps();
            __m128i ev128, od128, sg0, sg1, sg2, sg3, sg4, sgt, w, w11, w40;

            /* sb = 0 */
            ev128 = _mm_setzero_si128(); od128 = _mm_setzero_si128();
            sg0 = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[0].sgn);
            w = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[0].nib[0]);
            ARL_C14_LOOKUP_1P(_mm_and_si128(w, m0F), sg0, 0, aux, &blut[0], ev128, od128);
            ARL_C14_LOOKUP_1P(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg0, 1, aux, &blut[1], ev128, od128);
            w = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[0].nib[1]);
            ARL_C14_LOOKUP_1P(_mm_and_si128(w, m0F), sg0, 2, aux, &blut[2], ev128, od128);
            ARL_C14_LOOKUP_1P(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg0, 3, aux, &blut[3], ev128, od128);
            w = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[0].nib[2]);
            ARL_C14_LOOKUP_1P(_mm_and_si128(w, m0F), sg0, 4, aux, &blut[4], ev128, od128);
            ARL_C14_LOOKUP_1P(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg0, 5, aux, &blut[5], ev128, od128);
            w = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[0].nib[3]);
            ARL_C14_LOOKUP_1P(_mm_and_si128(w, m0F), sg0, 6, aux, &blut[6], ev128, od128);
            ARL_C14_LOOKUP_1P(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg0, 7, aux, &blut[7], ev128, od128);
            sg1 = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[1].sgn);
            w = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[1].nib[0]);
            ARL_C14_LOOKUP_1P(_mm_and_si128(w, m0F), sg1, 0, aux, &blut[8], ev128, od128);
            ARL_C14_LOOKUP_1P(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg1, 1, aux, &blut[9], ev128, od128);
            w11 = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[1].nib[1]);
            ARL_C14_LOOKUP_1P(_mm_and_si128(w11, m0F), sg1, 2, aux, &blut[10], ev128, od128);
            {
                const __m256 vd1 = _mm256_set1_ps(ARL_FP16_TO_FP32(by[0].d));
                subf0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(ev128)), vd1, subf0);
                subf1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(od128)), vd1, subf1);
            }
            /* sb = 1 */
            ev128 = _mm_setzero_si128(); od128 = _mm_setzero_si128();
            ARL_C14_LOOKUP_1P(_mm_and_si128(_mm_srli_epi16(w11, 4), m0F), sg1, 3, aux, &blut[11], ev128, od128);
            w = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[1].nib[2]);
            ARL_C14_LOOKUP_1P(_mm_and_si128(w, m0F), sg1, 4, aux, &blut[12], ev128, od128);
            ARL_C14_LOOKUP_1P(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg1, 5, aux, &blut[13], ev128, od128);
            w = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[1].nib[3]);
            ARL_C14_LOOKUP_1P(_mm_and_si128(w, m0F), sg1, 6, aux, &blut[14], ev128, od128);
            ARL_C14_LOOKUP_1P(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg1, 7, aux, &blut[15], ev128, od128);
            sg2 = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[2].sgn);
            w = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[2].nib[0]);
            ARL_C14_LOOKUP_1P(_mm_and_si128(w, m0F), sg2, 0, aux, &blut[16], ev128, od128);
            ARL_C14_LOOKUP_1P(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg2, 1, aux, &blut[17], ev128, od128);
            w = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[2].nib[1]);
            ARL_C14_LOOKUP_1P(_mm_and_si128(w, m0F), sg2, 2, aux, &blut[18], ev128, od128);
            ARL_C14_LOOKUP_1P(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg2, 3, aux, &blut[19], ev128, od128);
            w = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[2].nib[2]);
            ARL_C14_LOOKUP_1P(_mm_and_si128(w, m0F), sg2, 4, aux, &blut[20], ev128, od128);
            ARL_C14_LOOKUP_1P(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg2, 5, aux, &blut[21], ev128, od128);
            {
                const __m256 vd1 = _mm256_set1_ps(ARL_FP16_TO_FP32(by[1].d));
                subf0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(ev128)), vd1, subf0);
                subf1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(od128)), vd1, subf1);
            }
            /* sb = 2 */
            ev128 = _mm_setzero_si128(); od128 = _mm_setzero_si128();
            w = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[2].nib[3]);
            ARL_C14_LOOKUP_1P(_mm_and_si128(w, m0F), sg2, 6, aux, &blut[22], ev128, od128);
            ARL_C14_LOOKUP_1P(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg2, 7, aux, &blut[23], ev128, od128);
            sg3 = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[3].sgn);
            w = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[3].nib[0]);
            ARL_C14_LOOKUP_1P(_mm_and_si128(w, m0F), sg3, 0, aux, &blut[24], ev128, od128);
            ARL_C14_LOOKUP_1P(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg3, 1, aux, &blut[25], ev128, od128);
            w = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[3].nib[1]);
            ARL_C14_LOOKUP_1P(_mm_and_si128(w, m0F), sg3, 2, aux, &blut[26], ev128, od128);
            ARL_C14_LOOKUP_1P(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg3, 3, aux, &blut[27], ev128, od128);
            w = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[3].nib[2]);
            ARL_C14_LOOKUP_1P(_mm_and_si128(w, m0F), sg3, 4, aux, &blut[28], ev128, od128);
            ARL_C14_LOOKUP_1P(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg3, 5, aux, &blut[29], ev128, od128);
            w = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[3].nib[3]);
            ARL_C14_LOOKUP_1P(_mm_and_si128(w, m0F), sg3, 6, aux, &blut[30], ev128, od128);
            ARL_C14_LOOKUP_1P(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg3, 7, aux, &blut[31], ev128, od128);
            sg4 = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[4].sgn);
            w40 = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[4].nib[0]);
            ARL_C14_LOOKUP_1P(_mm_and_si128(w40, m0F), sg4, 0, aux, &blut[32], ev128, od128);
            {
                const __m256 vd1 = _mm256_set1_ps(ARL_FP16_TO_FP32(by[2].d));
                subf0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(ev128)), vd1, subf0);
                subf1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(od128)), vd1, subf1);
            }
            /* sb = 3 */
            ev128 = _mm_setzero_si128(); od128 = _mm_setzero_si128();
            ARL_C14_LOOKUP_1P(_mm_and_si128(_mm_srli_epi16(w40, 4), m0F), sg4, 1, aux, &blut[33], ev128, od128);
            w = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[4].nib[1]);
            ARL_C14_LOOKUP_1P(_mm_and_si128(w, m0F), sg4, 2, aux, &blut[34], ev128, od128);
            ARL_C14_LOOKUP_1P(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg4, 3, aux, &blut[35], ev128, od128);
            w = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[4].nib[2]);
            ARL_C14_LOOKUP_1P(_mm_and_si128(w, m0F), sg4, 4, aux, &blut[36], ev128, od128);
            ARL_C14_LOOKUP_1P(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg4, 5, aux, &blut[37], ev128, od128);
            w = _mm_loadu_si128((const __m128i *) (const void *) bx->octs[4].nib[3]);
            ARL_C14_LOOKUP_1P(_mm_and_si128(w, m0F), sg4, 6, aux, &blut[38], ev128, od128);
            ARL_C14_LOOKUP_1P(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg4, 7, aux, &blut[39], ev128, od128);
            sgt = _mm_loadu_si128((const __m128i *) (const void *) bx->tail4.sgn);
            w = _mm_loadu_si128((const __m128i *) (const void *) bx->tail4.nib[0]);
            ARL_C14_LOOKUP_1P(_mm_and_si128(w, m0F), sgt, 0, aux, &blut[40], ev128, od128);
            ARL_C14_LOOKUP_1P(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sgt, 1, aux, &blut[41], ev128, od128);
            w = _mm_loadu_si128((const __m128i *) (const void *) bx->tail4.nib[1]);
            ARL_C14_LOOKUP_1P(_mm_and_si128(w, m0F), sgt, 2, aux, &blut[42], ev128, od128);
            ARL_C14_LOOKUP_1P(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sgt, 3, aux, &blut[43], ev128, od128);
            {
                const __m256 vd1 = _mm256_set1_ps(ARL_FP16_TO_FP32(by[3].d));
                subf0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(ev128)), vd1, subf0);
                subf1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(od128)), vd1, subf1);
            }
            {
                const __m256 d0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (const void *) bx->d));
                const __m256 d1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (const void *) (bx->d + 8)));
                sumf0 = _mm256_fmadd_ps(subf0, d0, sumf0);
                sumf1 = _mm256_fmadd_ps(subf1, d1, sumf1);
            }
        }
        _mm256_storeu_ps(s + col + 0, sumf0);
        _mm256_storeu_ps(s + col + 8, sumf1);
    }
}

/* ==========================================================================
 * 5. FWHT-512 -> Q8_0 (256-bit AVX2+FMA3)
 * ========================================================================== */

#define ARL_QUANT_Q8_BLOCK_AVX2(buf32, vmax256, inv_scale_d, dst_blk) do { \
    const __m128 _m4a = _mm_max_ps(_mm256_castps256_ps128(vmax256), _mm256_extractf128_ps((vmax256), 1)); \
    const __m128 _m4b = _mm_max_ps(_m4a, _mm_movehl_ps(_m4a, _m4a)); \
    const __m128 _m4c = _mm_max_ss(_m4b, _mm_shuffle_ps(_m4b, _m4b, 0x55)); \
    const float _amax = _mm_cvtss_f32(_m4c); \
    const float _d    = (_amax * (inv_scale_d)) / 127.0f; \
    const float _id   = (_amax != 0.0f) ? (127.0f / _amax) : 0.0f; \
    const __m256 _vid = _mm256_set1_ps(_id); \
    const __m256i _i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps((buf32) +  0), _vid)); \
    const __m256i _i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps((buf32) +  8), _vid)); \
    const __m256i _i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps((buf32) + 16), _vid)); \
    const __m256i _i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps((buf32) + 24), _vid)); \
    const __m128i _p0 = _mm_packs_epi32(_mm256_castsi256_si128(_i0), _mm256_extracti128_si256(_i0, 1)); \
    const __m128i _p1 = _mm_packs_epi32(_mm256_castsi256_si128(_i1), _mm256_extracti128_si256(_i1, 1)); \
    const __m128i _p2 = _mm_packs_epi32(_mm256_castsi256_si128(_i2), _mm256_extracti128_si256(_i2, 1)); \
    const __m128i _p3 = _mm_packs_epi32(_mm256_castsi256_si128(_i3), _mm256_extracti128_si256(_i3, 1)); \
    (dst_blk)->d = race_fp32_to_fp16(_d); \
    _mm_storeu_si128((__m128i *) (void *) ((dst_blk)->qs +  0), _mm_packs_epi16(_p0, _p1)); \
    _mm_storeu_si128((__m128i *) (void *) ((dst_blk)->qs + 16), _mm_packs_epi16(_p2, _p3)); \
} while (0)

RACE_NOINLINE RACE_TARGET_AVX2
void RACE_SYM(fwht_512_q8_0)(
    int n_elems, race_block_q8_0 * dst, const float * src, const float * signs) {
    const float kInvSqrt512 = 0.044194173824159216f;
    const __m256 signbit = _mm256_castsi256_ps(_mm256_set1_epi32((int) 0x80000000u));
    const __m256 m13 = _mm256_castsi256_ps(_mm256_set_epi32(
        (int) 0x80000000u, 0, (int) 0x80000000u, 0,
        (int) 0x80000000u, 0, (int) 0x80000000u, 0));
    const __m256 m23 = _mm256_castsi256_ps(_mm256_set_epi32(
        (int) 0x80000000u, (int) 0x80000000u, 0, 0,
        (int) 0x80000000u, (int) 0x80000000u, 0, 0));
    const __m256 m47 = _mm256_castsi256_ps(_mm256_set_epi32(
        (int) 0x80000000u, (int) 0x80000000u, (int) 0x80000000u, (int) 0x80000000u,
        0, 0, 0, 0));
    int off;

    for (off = 0; off < n_elems; off += RACE_FWHT_BLK) {
        RACE_ALIGN(32) float tmp[RACE_FWHT_BLK];
        RACE_ALIGN(32) float qbuf[8][32];
        race_block_q8_0 * out_blks = dst + (off / RACE_QK8_0);
        int c, half, g, k;

        /* Stage 1: H_64 on 8 chunks of 64 floats (8 ymm registers) */
        for (c = 0; c < 8; ++c) {
            const float * sptr = src + off + c * 64;
            const float * sgptr = signs ? (signs + off + c * 64) : NULL;
            __m256 v[8];

            for (k = 0; k < 8; ++k) {
                __m256 x = _mm256_loadu_ps(sptr + k * 8);
                if (sgptr) {
                    x = _mm256_mul_ps(x, _mm256_loadu_ps(sgptr + k * 8));
                }
                /* len = 1 */
                x = _mm256_add_ps(_mm256_xor_ps(x, m13), _mm256_permute_ps(x, 0xB1));
                /* len = 2 */
                x = _mm256_add_ps(_mm256_xor_ps(x, m23), _mm256_permute_ps(x, 0x4E));
                /* len = 4 */
                x = _mm256_add_ps(_mm256_xor_ps(x, m47), _mm256_permute2f128_ps(x, x, 0x01));
                v[k] = x;
            }
            /* len = 8 */
            for (k = 0; k < 8; k += 2) {
                const __m256 a = v[k], b = v[k + 1];
                v[k]     = _mm256_add_ps(a, b);
                v[k + 1] = _mm256_sub_ps(a, b);
            }
            /* len = 16 */
            for (k = 0; k < 8; k += 4) {
                const __m256 a0 = v[k + 0], b0 = v[k + 2];
                const __m256 a1 = v[k + 1], b1 = v[k + 3];
                v[k + 0] = _mm256_add_ps(a0, b0);
                v[k + 2] = _mm256_sub_ps(a0, b0);
                v[k + 1] = _mm256_add_ps(a1, b1);
                v[k + 3] = _mm256_sub_ps(a1, b1);
            }
            /* len = 32 */
            for (k = 0; k < 4; ++k) {
                const __m256 a = v[k], b = v[k + 4];
                _mm256_store_ps(tmp + c * 64 + (k + 0) * 8, _mm256_add_ps(a, b));
                _mm256_store_ps(tmp + c * 64 + (k + 4) * 8, _mm256_sub_ps(a, b));
            }
        }

        /* Stage 2: H_8 (len = 64, 128, 256) fused with Q8_0 quantization */
        for (half = 0; half < 2; ++half) {
            __m256 vmax[8];
            for (c = 0; c < 8; ++c) {
                vmax[c] = _mm256_setzero_ps();
            }
            for (g = 0; g < 4; ++g) {
                const int goff = half * 32 + g * 8;
                const __m256 a0 = _mm256_load_ps(tmp + 0 * 64 + goff);
                const __m256 a1 = _mm256_load_ps(tmp + 1 * 64 + goff);
                const __m256 a2 = _mm256_load_ps(tmp + 2 * 64 + goff);
                const __m256 a3 = _mm256_load_ps(tmp + 3 * 64 + goff);
                const __m256 a4 = _mm256_load_ps(tmp + 4 * 64 + goff);
                const __m256 a5 = _mm256_load_ps(tmp + 5 * 64 + goff);
                const __m256 a6 = _mm256_load_ps(tmp + 6 * 64 + goff);
                const __m256 a7 = _mm256_load_ps(tmp + 7 * 64 + goff);

                /* len = 64 */
                const __m256 u0 = _mm256_add_ps(a0, a1);
                const __m256 u1 = _mm256_sub_ps(a0, a1);
                const __m256 u2 = _mm256_add_ps(a2, a3);
                const __m256 u3 = _mm256_sub_ps(a2, a3);
                const __m256 u4 = _mm256_add_ps(a4, a5);
                const __m256 u5 = _mm256_sub_ps(a4, a5);
                const __m256 u6 = _mm256_add_ps(a6, a7);
                const __m256 u7 = _mm256_sub_ps(a6, a7);

                /* len = 128 */
                const __m256 w0 = _mm256_add_ps(u0, u2);
                const __m256 w1 = _mm256_add_ps(u1, u3);
                const __m256 w2 = _mm256_sub_ps(u0, u2);
                const __m256 w3 = _mm256_sub_ps(u1, u3);
                const __m256 w4 = _mm256_add_ps(u4, u6);
                const __m256 w5 = _mm256_add_ps(u5, u7);
                const __m256 w6 = _mm256_sub_ps(u4, u6);
                const __m256 w7 = _mm256_sub_ps(u5, u7);

                /* len = 256 */
                const __m256 y0 = _mm256_add_ps(w0, w4);
                const __m256 y1 = _mm256_add_ps(w1, w5);
                const __m256 y2 = _mm256_add_ps(w2, w6);
                const __m256 y3 = _mm256_add_ps(w3, w7);
                const __m256 y4 = _mm256_sub_ps(w0, w4);
                const __m256 y5 = _mm256_sub_ps(w1, w5);
                const __m256 y6 = _mm256_sub_ps(w2, w6);
                const __m256 y7 = _mm256_sub_ps(w3, w7);

                vmax[0] = _mm256_max_ps(vmax[0], _mm256_andnot_ps(signbit, y0));
                vmax[1] = _mm256_max_ps(vmax[1], _mm256_andnot_ps(signbit, y1));
                vmax[2] = _mm256_max_ps(vmax[2], _mm256_andnot_ps(signbit, y2));
                vmax[3] = _mm256_max_ps(vmax[3], _mm256_andnot_ps(signbit, y3));
                vmax[4] = _mm256_max_ps(vmax[4], _mm256_andnot_ps(signbit, y4));
                vmax[5] = _mm256_max_ps(vmax[5], _mm256_andnot_ps(signbit, y5));
                vmax[6] = _mm256_max_ps(vmax[6], _mm256_andnot_ps(signbit, y6));
                vmax[7] = _mm256_max_ps(vmax[7], _mm256_andnot_ps(signbit, y7));

                _mm256_store_ps(qbuf[0] + g * 8, y0);
                _mm256_store_ps(qbuf[1] + g * 8, y1);
                _mm256_store_ps(qbuf[2] + g * 8, y2);
                _mm256_store_ps(qbuf[3] + g * 8, y3);
                _mm256_store_ps(qbuf[4] + g * 8, y4);
                _mm256_store_ps(qbuf[5] + g * 8, y5);
                _mm256_store_ps(qbuf[6] + g * 8, y6);
                _mm256_store_ps(qbuf[7] + g * 8, y7);
            }
            for (c = 0; c < 8; ++c) {
                ARL_QUANT_Q8_BLOCK_AVX2(qbuf[c], vmax[c], kInvSqrt512, &out_blks[c * 2 + half]);
            }
        }
    }
}

/* ==========================================================================
 * 6. OrionsBelt GDN State Update (head_size=128, 256-bit AVX2+FMA3, L1D-tiled)
 * ========================================================================== */

RACE_NOINLINE RACE_TARGET_AVX2
void RACE_SYM(gdn_state_128)(
    int head_size, float * S, float * attn_out,
    const float * k, const float * v, const float * q,
    float g_exp, float beta, float scale) {
    const int tile_rows = 32;
    const __m256 vg256   = _mm256_set1_ps(g_exp);
    const __m128 vg      = _mm_set1_ps(g_exp);
    const __m128 vbeta   = _mm_set1_ps(beta);
    const __m128 vscale  = _mm_set1_ps(scale);
    __m256 vkq_acc = _mm256_setzero_ps();
    float kq_dot;
    __m128 vkq_dot;
    int i, j0, jj;

    for (i = 0; i < head_size; i += 8) {
        vkq_acc = _mm256_fmadd_ps(_mm256_loadu_ps(k + i), _mm256_loadu_ps(q + i), vkq_acc);
    }
    {
        const __m128 lo = _mm256_castps256_ps128(vkq_acc);
        const __m128 hi = _mm256_extractf128_ps(vkq_acc, 1);
        __m128 s4 = _mm_add_ps(lo, hi);
        s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 0x55));
        kq_dot = _mm_cvtss_f32(s4);
    }
    vkq_dot = _mm_set1_ps(kq_dot);

    for (j0 = 0; j0 < head_size; j0 += tile_rows) {
        const int n_tile = (head_size - j0 < tile_rows) ? (head_size - j0) : tile_rows;
        RACE_ALIGN(32) float d_tile[32];

        if (j0 + tile_rows < head_size) {
            _mm_prefetch((const char *) (S + (size_t) (j0 + tile_rows +  0) * (size_t) head_size), _MM_HINT_T0);
            _mm_prefetch((const char *) (S + (size_t) (j0 + tile_rows +  8) * (size_t) head_size), _MM_HINT_T0);
            _mm_prefetch((const char *) (S + (size_t) (j0 + tile_rows + 16) * (size_t) head_size), _MM_HINT_T0);
            _mm_prefetch((const char *) (S + (size_t) (j0 + tile_rows + 24) * (size_t) head_size), _MM_HINT_T0);
        }

        /* Pass 1: 4-row unrolled 8-float AVX2+FMA3 sk & sq */
        for (jj = 0; jj + 3 < n_tile; jj += 4) {
            const float * r0 = S + (size_t) (j0 + jj + 0) * (size_t) head_size;
            const float * r1 = S + (size_t) (j0 + jj + 1) * (size_t) head_size;
            const float * r2 = S + (size_t) (j0 + jj + 2) * (size_t) head_size;
            const float * r3 = S + (size_t) (j0 + jj + 3) * (size_t) head_size;
            __m256 vsk0 = _mm256_setzero_ps(), vsk1 = _mm256_setzero_ps(), vsk2 = _mm256_setzero_ps(), vsk3 = _mm256_setzero_ps();
            __m256 vsq0 = _mm256_setzero_ps(), vsq1 = _mm256_setzero_ps(), vsq2 = _mm256_setzero_ps(), vsq3 = _mm256_setzero_ps();

            for (i = 0; i < head_size; i += 8) {
                const __m256 vk = _mm256_loadu_ps(k + i);
                const __m256 vq = _mm256_loadu_ps(q + i);
                const __m256 s0 = _mm256_loadu_ps(r0 + i);
                const __m256 s1 = _mm256_loadu_ps(r1 + i);
                const __m256 s2 = _mm256_loadu_ps(r2 + i);
                const __m256 s3 = _mm256_loadu_ps(r3 + i);
                vsk0 = _mm256_fmadd_ps(s0, vk, vsk0); vsq0 = _mm256_fmadd_ps(s0, vq, vsq0);
                vsk1 = _mm256_fmadd_ps(s1, vk, vsk1); vsq1 = _mm256_fmadd_ps(s1, vq, vsq1);
                vsk2 = _mm256_fmadd_ps(s2, vk, vsk2); vsq2 = _mm256_fmadd_ps(s2, vq, vsq2);
                vsk3 = _mm256_fmadd_ps(s3, vk, vsk3); vsq3 = _mm256_fmadd_ps(s3, vq, vsq3);
            }
            {
                __m128 sk_vec, sq_vec, vv, dj_vec, aq_vec;
                ARL_HSUM4_256_PS(vsk0, vsk1, vsk2, vsk3, sk_vec);
                ARL_HSUM4_256_PS(vsq0, vsq1, vsq2, vsq3, sq_vec);
                vv = _mm_loadu_ps(v + j0 + jj);
                dj_vec = _mm_mul_ps(vbeta, _mm_fnmadd_ps(vg, sk_vec, vv));
                _mm_store_ps(d_tile + jj, dj_vec);
                aq_vec = _mm_mul_ps(vscale, _mm_fmadd_ps(dj_vec, vkq_dot, _mm_mul_ps(vg, sq_vec)));
                _mm_storeu_ps(attn_out + j0 + jj, aq_vec);
            }
        }

        /* Pass 2: L1D-hot state update S[j,i] = g_exp * S[j,i] + delta[j] * k[i] */
        for (jj = 0; jj + 3 < n_tile; jj += 4) {
            float * r0 = S + (size_t) (j0 + jj + 0) * (size_t) head_size;
            float * r1 = S + (size_t) (j0 + jj + 1) * (size_t) head_size;
            float * r2 = S + (size_t) (j0 + jj + 2) * (size_t) head_size;
            float * r3 = S + (size_t) (j0 + jj + 3) * (size_t) head_size;
            const __m256 vd0 = _mm256_set1_ps(d_tile[jj + 0]);
            const __m256 vd1 = _mm256_set1_ps(d_tile[jj + 1]);
            const __m256 vd2 = _mm256_set1_ps(d_tile[jj + 2]);
            const __m256 vd3 = _mm256_set1_ps(d_tile[jj + 3]);

            for (i = 0; i < head_size; i += 8) {
                const __m256 vk = _mm256_loadu_ps(k + i);
                const __m256 s0 = _mm256_mul_ps(vg256, _mm256_loadu_ps(r0 + i));
                const __m256 s1 = _mm256_mul_ps(vg256, _mm256_loadu_ps(r1 + i));
                const __m256 s2 = _mm256_mul_ps(vg256, _mm256_loadu_ps(r2 + i));
                const __m256 s3 = _mm256_mul_ps(vg256, _mm256_loadu_ps(r3 + i));
                _mm256_storeu_ps(r0 + i, _mm256_fmadd_ps(vd0, vk, s0));
                _mm256_storeu_ps(r1 + i, _mm256_fmadd_ps(vd1, vk, s1));
                _mm256_storeu_ps(r2 + i, _mm256_fmadd_ps(vd2, vk, s2));
                _mm256_storeu_ps(r3 + i, _mm256_fmadd_ps(vd3, vk, s3));
            }
        }
    }
}

static const beehive_win_vnni_race_v1 g_arl_kernels = {
    BEEHIVE_WIN_VNNI_RACE_ABI_VERSION,
    RACE_PROVIDER_NAME,
    RACE_COMPILER_NAME,
    RACE_SYM(q8_0_4x4_avx2),
    RACE_SYM(q8_0_4x4_vnni),
    RACE_SYM(q8_0_4x4_vnni_int8),
    RACE_SYM(pq2_0_4x4_avx2),
    RACE_SYM(pq2_0_4x4_vnni),
    RACE_SYM(pq2_0_4x4_vnni_int8),
    RACE_SYM(q4_k_4x4_avx2),
    RACE_SYM(q4_k_4x4_vnni),
    RACE_SYM(q4_k_4x4_vnni_int8),
    RACE_SYM(ptq1_0_c14_x16),
    RACE_SYM(fwht_512_q8_0),
    RACE_SYM(gdn_state_128),
};

const beehive_win_vnni_race_v1 * RACE_SYM(get_kernels)(void) {
    return &g_arl_kernels;
}
