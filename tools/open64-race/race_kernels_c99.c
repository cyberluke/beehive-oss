#include "open64_race_abi.h"

#if defined(__OPEN64__)
extern float expf(float);
#else
#include <math.h>
#endif
#include <string.h>

/*
 * Competing C99/x86/Open64-compatible kernel suite for BEEHIVE: RW2.
 *
 * Supports symbol-prefixing via -DRACE_ENTRYPOINT=<symbol_name> and
 * -DRACE_PROVIDER_NAME="\"<name>\"" so competing compilers (opencc -march=bdver2,
 * clang -march=bdver2, gcc -march=bdver2, MSVC/clang-cl) can each emit an
 * isolated .o/.obj and link simultaneously into open64_race_bench.
 */

#ifndef RACE_ENTRYPOINT
#define RACE_ENTRYPOINT beehive_race_get_kernels_c99
#endif

#ifndef RACE_PROVIDER_NAME
#if defined(__OPEN64__)
#define RACE_PROVIDER_NAME "open64-bdver2"
#elif defined(__clang__)
#define RACE_PROVIDER_NAME "clang"
#elif defined(__GNUC__)
#define RACE_PROVIDER_NAME "gcc"
#elif defined(_MSC_VER)
#define RACE_PROVIDER_NAME "msvc"
#else
#define RACE_PROVIDER_NAME "c99"
#endif
#endif

#ifndef RACE_COMPILER_INFO
#if defined(__OPEN64__)
#define RACE_COMPILER_INFO "Open64 5.0 (-march=bdver2)"
#elif defined(__clang__)
#define RACE_COMPILER_INFO "Clang " __clang_version__
#elif defined(__GNUC__)
#define RACE_COMPILER_INFO "GCC " __VERSION__
#elif defined(_MSC_VER)
#define RACE_COMPILER_INFO "MSVC"
#else
#define RACE_COMPILER_INFO "C99"
#endif
#endif

#if defined(_MSC_VER)
#define RACE_RESTRICT
#elif defined(__cplusplus)
#define RACE_RESTRICT __restrict__
#else
#define RACE_RESTRICT restrict
#endif

#if (defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)) && \
    (defined(__AVX__) || defined(__SSSE3__) || defined(__XOP__) || defined(_MSC_VER))
#define RACE_X86_SIMD 1
#if defined(__OPEN64__)
/* Open64 bundled GCC 4.2.0 headers include emmintrin.h (SSE2); SSSE3/XOP/FMA4 use GNU builtins */
#include <emmintrin.h>
typedef int8_t  race_v16qi __attribute__((vector_size(16)));
typedef int16_t race_v8hi  __attribute__((vector_size(16)));
typedef int32_t race_v4si  __attribute__((vector_size(16)));
typedef float   race_v4sf  __attribute__((vector_size(16)));
#else
#include <immintrin.h>
#if defined(__XOP__) && !defined(_MSC_VER)
#include <x86intrin.h>
#endif
#endif
#else
#define RACE_X86_SIMD 0
#endif

/* ============================================================================
 * Portable SIMD helpers (Open64 + Clang + GCC + MSVC)
 * ============================================================================ */

#if RACE_X86_SIMD

#if defined(__OPEN64__)
RACE_INLINE __m128i race_m128i_from_v16qi(race_v16qi v) {
    __m128i out;
    memcpy(&out, &v, sizeof(out));
    return out;
}
RACE_INLINE race_v16qi race_v16qi_from_m128i(__m128i v) {
    race_v16qi out;
    memcpy(&out, &v, sizeof(out));
    return out;
}
RACE_INLINE race_v8hi race_v8hi_from_m128i(__m128i v) {
    race_v8hi out;
    memcpy(&out, &v, sizeof(out));
    return out;
}
RACE_INLINE __m128i race_m128i_from_v4si(race_v4si v) {
    __m128i out;
    memcpy(&out, &v, sizeof(out));
    return out;
}
RACE_INLINE __m128i race_m128i_from_v8hi(race_v8hi v) {
    __m128i out;
    memcpy(&out, &v, sizeof(out));
    return out;
}
RACE_INLINE __m128i _mm_maddubs_epi16(__m128i a, __m128i b) {
    return race_m128i_from_v8hi(
        __builtin_ia32_pmaddubsw128(race_v16qi_from_m128i(a), race_v16qi_from_m128i(b)));
}
RACE_INLINE __m128i _mm_shuffle_epi8(__m128i a, __m128i mask) {
    return race_m128i_from_v16qi(
        __builtin_ia32_pshufb128(race_v16qi_from_m128i(a), race_v16qi_from_m128i(mask)));
}
RACE_INLINE __m128i _mm_hadd_epi32(__m128i a, __m128i b) {
    race_v4si va, vb;
    memcpy(&va, &a, sizeof(va));
    memcpy(&vb, &b, sizeof(vb));
    return race_m128i_from_v4si(__builtin_ia32_phaddd128(va, vb));
}
RACE_INLINE __m128i _mm_abs_epi8(__m128i a) {
    return race_m128i_from_v16qi(__builtin_ia32_pabsb128(race_v16qi_from_m128i(a)));
}
RACE_INLINE __m128i _mm_sign_epi8(__m128i a, __m128i b) {
    return race_m128i_from_v16qi(__builtin_ia32_psignb128(race_v16qi_from_m128i(a), race_v16qi_from_m128i(b)));
}
RACE_INLINE __m128i race_vpperm(__m128i src1, __m128i src2, __m128i sel) {
    return race_m128i_from_v16qi(
        __builtin_ia32_vpperm(
            race_v16qi_from_m128i(src1),
            race_v16qi_from_m128i(src2),
            race_v16qi_from_m128i(sel)));
}
RACE_INLINE __m128i race_vphaddwd(__m128i v) {
    return race_m128i_from_v4si(__builtin_ia32_vphaddwd(race_v8hi_from_m128i(v)));
}
RACE_INLINE __m128 race_fmadd_ps128(__m128 a, __m128 b, __m128 c) {
    race_v4sf va, vb, vc, vr;
    __m128 out;
    memcpy(&va, &a, sizeof(va));
    memcpy(&vb, &b, sizeof(vb));
    memcpy(&vc, &c, sizeof(vc));
    vr = __builtin_ia32_vfmaddps(va, vb, vc);
    memcpy(&out, &vr, sizeof(out));
    return out;
}
#elif defined(__XOP__)
RACE_INLINE __m128i race_vpperm(__m128i src1, __m128i src2, __m128i sel) {
#if defined(__clang__) || defined(__GNUC__)
    return (__m128i) __builtin_ia32_vpperm((__v16qi) src1, (__v16qi) src2, (__v16qi) sel);
#else
    return _mm_perm_epi8(src1, src2, sel);
#endif
}
RACE_INLINE __m128i race_vphaddwd(__m128i v) {
#if defined(__clang__) || defined(__GNUC__)
    return (__m128i) __builtin_ia32_vphaddwd((__v8hi) v);
#else
    return _mm_haddd_epi16(v);
#endif
}
RACE_INLINE __m128 race_fmadd_ps128(__m128 a, __m128 b, __m128 c) {
#if defined(__FMA__)
    return _mm_fmadd_ps(a, b, c);
#elif defined(__FMA4__)
    return _mm_macc_ps(a, b, c);
#else
    return _mm_add_ps(_mm_mul_ps(a, b), c);
#endif
}
#else
RACE_INLINE __m128 race_fmadd_ps128(__m128 a, __m128 b, __m128 c) {
#if defined(__FMA__)
    return _mm_fmadd_ps(a, b, c);
#else
    return _mm_add_ps(_mm_mul_ps(a, b), c);
#endif
}
#endif

RACE_INLINE float race_hsum_ps128(__m128 v) {
    __m128 sh = _mm_movehl_ps(v, v);
    __m128 s2 = _mm_add_ps(v, sh);
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    return _mm_cvtss_f32(s1);
}

RACE_INLINE float race_cvt_f16_f32(race_fp16_t h) {
#if defined(__OPEN64__)
    __m128i in = _mm_cvtsi32_si128((int) h);
    race_v4sf out;
    __asm__("vcvtph2ps %1, %0" : "=x"(out) : "x"(in));
    __m128 m;
    memcpy(&m, &out, sizeof(m));
    return _mm_cvtss_f32(m);
#elif defined(__F16C__)
    return _cvtsh_ss(h);
#else
    return race_fp16_to_fp32(h);
#endif
}

RACE_INLINE int32_t race_hsum_epi32_128(__m128i v) {
    __m128i hi = _mm_unpackhi_epi64(v, v);
    __m128i s2 = _mm_add_epi32(v, hi);
    __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(1, 0, 3, 2)));
    return _mm_cvtsi128_si32(s1);
}

RACE_INLINE __m128i race_hsum4_epi32(__m128i a0, __m128i a1, __m128i a2, __m128i a3) {
    return _mm_hadd_epi32(_mm_hadd_epi32(a0, a1), _mm_hadd_epi32(a2, a3));
}

RACE_INLINE __m128 race_load_f16x4_128(const race_fp16_t * p) {
#if defined(__OPEN64__)
    uint64_t h4;
    __m128i in;
    race_v4sf out;
    __m128 m;
    memcpy(&h4, p, sizeof(h4));
    in = _mm_cvtsi64_si128((long long) h4);
    __asm__("vcvtph2ps %1, %0" : "=x"(out) : "x"(in));
    memcpy(&m, &out, sizeof(m));
    return m;
#elif defined(__F16C__)
    uint64_t h4;
    memcpy(&h4, p, sizeof(h4));
    return _mm_cvtph_ps(_mm_cvtsi64_si128((long long) h4));
#else
    float tmp[4];
    tmp[0] = race_fp16_to_fp32(p[0]);
    tmp[1] = race_fp16_to_fp32(p[1]);
    tmp[2] = race_fp16_to_fp32(p[2]);
    tmp[3] = race_fp16_to_fp32(p[3]);
    return _mm_loadu_ps(tmp);
#endif
}

#define race_fp16_to_fp32 race_cvt_f16_f32

RACE_INLINE __m128i race_reduce8_i16_to_i32(__m128i v, __m128i ones16) {
#if defined(__XOP__)
    (void) ones16;
    return race_vphaddwd(v);
#else
    return _mm_madd_epi16(v, ones16);
#endif
}

RACE_INLINE __m128i race_cvtepu8_lo4_epi32(__m128i v) {
    const __m128i z = _mm_setzero_si128();
    return _mm_unpacklo_epi16(_mm_unpacklo_epi8(v, z), z);
}

RACE_INLINE __m128i race_cvtepi8_lo4_epi32(__m128i v) {
    const __m128i x = _mm_unpacklo_epi8(v, v);
    return _mm_srai_epi32(_mm_unpacklo_epi16(x, x), 24);
}

RACE_INLINE __m128i race_blendv_epi8(__m128i a, __m128i b, __m128i mask_msb) {
    /* mask_msb has 0xFF or 0x00 per byte (e.g. cmpgt) */
    return _mm_or_si128(_mm_and_si128(mask_msb, b), _mm_andnot_si128(mask_msb, a));
}

#endif /* RACE_X86_SIMD */

/* ============================================================================
 * 1. C-27 VPPERM PTQ1_0 x16 GEMV
 * ============================================================================ */

static void c27_unpack_oct_scalar(const uint8_t oct[5][16], int r, uint8_t out8[8]) {
    uint8_t p0 = oct[0][r], p1 = oct[1][r], p2 = oct[2][r], p3 = oct[3][r], p4 = oct[4][r];
    out8[0] = (uint8_t) (p0 & 0x1Fu);
    out8[1] = (uint8_t) (((p0 >> 5) | (p1 << 3)) & 0x1Fu);
    out8[2] = (uint8_t) ((p1 >> 2) & 0x1Fu);
    out8[3] = (uint8_t) (((p1 >> 7) | (p2 << 1)) & 0x1Fu);
    out8[4] = (uint8_t) (((p2 >> 4) | (p3 << 4)) & 0x1Fu);
    out8[5] = (uint8_t) ((p3 >> 1) & 0x1Fu);
    out8[6] = (uint8_t) (((p3 >> 6) | (p4 << 2)) & 0x1Fu);
    out8[7] = (uint8_t) ((p4 >> 3) & 0x1Fu);
}

static void c27_unpack_tail4_scalar(const uint8_t tail4[3][16], int r, uint8_t out4[4]) {
    uint8_t p0 = tail4[0][r], p1 = tail4[1][r], p2 = tail4[2][r];
    out4[0] = (uint8_t) (p0 & 0x1Fu);
    out4[1] = (uint8_t) (((p0 >> 5) | (p1 << 3)) & 0x1Fu);
    out4[2] = (uint8_t) ((p1 >> 2) & 0x1Fu);
    out4[3] = (uint8_t) (((p1 >> 7) | (p2 << 1)) & 0x1Fu);
}

#if RACE_X86_SIMD
RACE_INLINE void c27_lookup_add_16(
    __m128i idx16, const race_c27_triplet_lut * L,
    __m128i * sub_ev, __m128i * sub_od) {
    const __m128i lut_lo0 = _mm_loadu_si128((const __m128i *) L->lo);
    const __m128i lut_lo1 = _mm_loadu_si128((const __m128i *) (L->lo + 16));
    const __m128i lut_hi0 = _mm_loadu_si128((const __m128i *) L->hi);
    const __m128i lut_hi1 = _mm_loadu_si128((const __m128i *) (L->hi + 16));
#if defined(__XOP__)
    const __m128i lo_b = race_vpperm(lut_lo0, lut_lo1, idx16);
    const __m128i hi_b = race_vpperm(lut_hi0, lut_hi1, idx16);
#else
    const __m128i m16  = _mm_cmpgt_epi8(idx16, _mm_set1_epi8(15));
    const __m128i lo_b = race_blendv_epi8(
        _mm_shuffle_epi8(lut_lo0, idx16),
        _mm_shuffle_epi8(lut_lo1, _mm_sub_epi8(idx16, _mm_set1_epi8(16))), m16);
    const __m128i hi_b = race_blendv_epi8(
        _mm_shuffle_epi8(lut_hi0, idx16),
        _mm_shuffle_epi8(lut_hi1, _mm_sub_epi8(idx16, _mm_set1_epi8(16))), m16);
#endif
    *sub_ev = _mm_add_epi16(*sub_ev, _mm_unpacklo_epi8(lo_b, hi_b));
    *sub_od = _mm_add_epi16(*sub_od, _mm_unpackhi_epi8(lo_b, hi_b));
}

RACE_INLINE __m128i c27_shr_u8(__m128i v, int s) {
    return _mm_and_si128(_mm_srli_epi16(v, s), _mm_set1_epi8((char) (0xFFu >> s)));
}
RACE_INLINE __m128i c27_shl_u8(__m128i v, int s) {
    return _mm_and_si128(_mm_slli_epi16(v, s), _mm_set1_epi8((char) ((0xFFu << s) & 0xFFu)));
}

RACE_INLINE void c27_flush_i16(__m128i sub_ev, __m128i sub_od, __m128 vd1, __m128 subf[4]) {
    const __m128i i0 = _mm_srai_epi32(_mm_unpacklo_epi16(sub_ev, sub_ev), 16);
    const __m128i i1 = _mm_srai_epi32(_mm_unpackhi_epi16(sub_ev, sub_ev), 16);
    const __m128i i2 = _mm_srai_epi32(_mm_unpacklo_epi16(sub_od, sub_od), 16);
    const __m128i i3 = _mm_srai_epi32(_mm_unpackhi_epi16(sub_od, sub_od), 16);
    subf[0] = race_fmadd_ps128(_mm_cvtepi32_ps(i0), vd1, subf[0]);
    subf[1] = race_fmadd_ps128(_mm_cvtepi32_ps(i1), vd1, subf[1]);
    subf[2] = race_fmadd_ps128(_mm_cvtepi32_ps(i2), vd1, subf[2]);
    subf[3] = race_fmadd_ps128(_mm_cvtepi32_ps(i3), vd1, subf[3]);
}
#endif

static void c99_gemv_ptq1_0_c27x16(
    int n, float * RACE_RESTRICT s, const race_block_ptq1_0_c27x16 * RACE_RESTRICT vx,
    const race_block_q8_0 * RACE_RESTRICT vy, const race_c27_triplet_lut * RACE_RESTRICT lut, int nc) {
    const int nb = n / RACE_QK_PTQ1_0;
#if RACE_X86_SIMD
    const int nc_tile = 256;
    const __m128i m1F = _mm_set1_epi8(0x1F);
    int col_base;
    for (col_base = 0; col_base < nc; col_base += nc_tile) {
        const int col_end = (nc < col_base + nc_tile) ? nc : (col_base + nc_tile);
        int b;
        for (b = 0; b < nb; ++b) {
            const race_c27_triplet_lut * blut = lut + (size_t) b * 44;
            const race_block_q8_0 * by = vy + (size_t) b * 4;
            const __m128 vd1_0 = _mm_set1_ps(race_fp16_to_fp32(by[0].d));
            const __m128 vd1_1 = _mm_set1_ps(race_fp16_to_fp32(by[1].d));
            const __m128 vd1_2 = _mm_set1_ps(race_fp16_to_fp32(by[2].d));
            const __m128 vd1_3 = _mm_set1_ps(race_fp16_to_fp32(by[3].d));
            int col;
            for (col = col_base; col < col_end; col += 16) {
                const race_block_ptq1_0_c27x16 * bx = vx + (size_t) (col / 16) * (size_t) nb + b;
                __m128 subf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                __m128i p0, p1, p2, p3, p4, sub_ev, sub_od;
                int g;

                /* sb 0: oct 0 + oct 1[0..2] */
                sub_ev = _mm_setzero_si128(); sub_od = _mm_setzero_si128();
                p0 = _mm_loadu_si128((const __m128i *) bx->octs[0][0]);
                c27_lookup_add_16(_mm_and_si128(p0, m1F), &blut[0], &sub_ev, &sub_od);
                p1 = _mm_loadu_si128((const __m128i *) bx->octs[0][1]);
                c27_lookup_add_16(_mm_and_si128(_mm_or_si128(c27_shr_u8(p0, 5), c27_shl_u8(p1, 3)), m1F), &blut[1], &sub_ev, &sub_od);
                c27_lookup_add_16(_mm_and_si128(c27_shr_u8(p1, 2), m1F), &blut[2], &sub_ev, &sub_od);
                p2 = _mm_loadu_si128((const __m128i *) bx->octs[0][2]);
                c27_lookup_add_16(_mm_and_si128(_mm_or_si128(c27_shr_u8(p1, 7), c27_shl_u8(p2, 1)), m1F), &blut[3], &sub_ev, &sub_od);
                p3 = _mm_loadu_si128((const __m128i *) bx->octs[0][3]);
                c27_lookup_add_16(_mm_and_si128(_mm_or_si128(c27_shr_u8(p2, 4), c27_shl_u8(p3, 4)), m1F), &blut[4], &sub_ev, &sub_od);
                c27_lookup_add_16(_mm_and_si128(c27_shr_u8(p3, 1), m1F), &blut[5], &sub_ev, &sub_od);
                p4 = _mm_loadu_si128((const __m128i *) bx->octs[0][4]);
                c27_lookup_add_16(_mm_and_si128(_mm_or_si128(c27_shr_u8(p3, 6), c27_shl_u8(p4, 2)), m1F), &blut[6], &sub_ev, &sub_od);
                c27_lookup_add_16(_mm_and_si128(c27_shr_u8(p4, 3), m1F), &blut[7], &sub_ev, &sub_od);
                p0 = _mm_loadu_si128((const __m128i *) bx->octs[1][0]);
                c27_lookup_add_16(_mm_and_si128(p0, m1F), &blut[8], &sub_ev, &sub_od);
                p1 = _mm_loadu_si128((const __m128i *) bx->octs[1][1]);
                c27_lookup_add_16(_mm_and_si128(_mm_or_si128(c27_shr_u8(p0, 5), c27_shl_u8(p1, 3)), m1F), &blut[9], &sub_ev, &sub_od);
                c27_lookup_add_16(_mm_and_si128(c27_shr_u8(p1, 2), m1F), &blut[10], &sub_ev, &sub_od);
                c27_flush_i16(sub_ev, sub_od, vd1_0, subf);

                /* sb 1: oct 1[3..7] + oct 2[0..5] */
                sub_ev = _mm_setzero_si128(); sub_od = _mm_setzero_si128();
                p2 = _mm_loadu_si128((const __m128i *) bx->octs[1][2]);
                c27_lookup_add_16(_mm_and_si128(_mm_or_si128(c27_shr_u8(p1, 7), c27_shl_u8(p2, 1)), m1F), &blut[11], &sub_ev, &sub_od);
                p3 = _mm_loadu_si128((const __m128i *) bx->octs[1][3]);
                c27_lookup_add_16(_mm_and_si128(_mm_or_si128(c27_shr_u8(p2, 4), c27_shl_u8(p3, 4)), m1F), &blut[12], &sub_ev, &sub_od);
                c27_lookup_add_16(_mm_and_si128(c27_shr_u8(p3, 1), m1F), &blut[13], &sub_ev, &sub_od);
                p4 = _mm_loadu_si128((const __m128i *) bx->octs[1][4]);
                c27_lookup_add_16(_mm_and_si128(_mm_or_si128(c27_shr_u8(p3, 6), c27_shl_u8(p4, 2)), m1F), &blut[14], &sub_ev, &sub_od);
                c27_lookup_add_16(_mm_and_si128(c27_shr_u8(p4, 3), m1F), &blut[15], &sub_ev, &sub_od);
                p0 = _mm_loadu_si128((const __m128i *) bx->octs[2][0]);
                c27_lookup_add_16(_mm_and_si128(p0, m1F), &blut[16], &sub_ev, &sub_od);
                p1 = _mm_loadu_si128((const __m128i *) bx->octs[2][1]);
                c27_lookup_add_16(_mm_and_si128(_mm_or_si128(c27_shr_u8(p0, 5), c27_shl_u8(p1, 3)), m1F), &blut[17], &sub_ev, &sub_od);
                c27_lookup_add_16(_mm_and_si128(c27_shr_u8(p1, 2), m1F), &blut[18], &sub_ev, &sub_od);
                p2 = _mm_loadu_si128((const __m128i *) bx->octs[2][2]);
                c27_lookup_add_16(_mm_and_si128(_mm_or_si128(c27_shr_u8(p1, 7), c27_shl_u8(p2, 1)), m1F), &blut[19], &sub_ev, &sub_od);
                p3 = _mm_loadu_si128((const __m128i *) bx->octs[2][3]);
                c27_lookup_add_16(_mm_and_si128(_mm_or_si128(c27_shr_u8(p2, 4), c27_shl_u8(p3, 4)), m1F), &blut[20], &sub_ev, &sub_od);
                c27_lookup_add_16(_mm_and_si128(c27_shr_u8(p3, 1), m1F), &blut[21], &sub_ev, &sub_od);
                c27_flush_i16(sub_ev, sub_od, vd1_1, subf);

                /* sb 2: oct 2[6..7] + oct 3[0..7] + oct 4[0] */
                sub_ev = _mm_setzero_si128(); sub_od = _mm_setzero_si128();
                p4 = _mm_loadu_si128((const __m128i *) bx->octs[2][4]);
                c27_lookup_add_16(_mm_and_si128(_mm_or_si128(c27_shr_u8(p3, 6), c27_shl_u8(p4, 2)), m1F), &blut[22], &sub_ev, &sub_od);
                c27_lookup_add_16(_mm_and_si128(c27_shr_u8(p4, 3), m1F), &blut[23], &sub_ev, &sub_od);
                p0 = _mm_loadu_si128((const __m128i *) bx->octs[3][0]);
                c27_lookup_add_16(_mm_and_si128(p0, m1F), &blut[24], &sub_ev, &sub_od);
                p1 = _mm_loadu_si128((const __m128i *) bx->octs[3][1]);
                c27_lookup_add_16(_mm_and_si128(_mm_or_si128(c27_shr_u8(p0, 5), c27_shl_u8(p1, 3)), m1F), &blut[25], &sub_ev, &sub_od);
                c27_lookup_add_16(_mm_and_si128(c27_shr_u8(p1, 2), m1F), &blut[26], &sub_ev, &sub_od);
                p2 = _mm_loadu_si128((const __m128i *) bx->octs[3][2]);
                c27_lookup_add_16(_mm_and_si128(_mm_or_si128(c27_shr_u8(p1, 7), c27_shl_u8(p2, 1)), m1F), &blut[27], &sub_ev, &sub_od);
                p3 = _mm_loadu_si128((const __m128i *) bx->octs[3][3]);
                c27_lookup_add_16(_mm_and_si128(_mm_or_si128(c27_shr_u8(p2, 4), c27_shl_u8(p3, 4)), m1F), &blut[28], &sub_ev, &sub_od);
                c27_lookup_add_16(_mm_and_si128(c27_shr_u8(p3, 1), m1F), &blut[29], &sub_ev, &sub_od);
                p4 = _mm_loadu_si128((const __m128i *) bx->octs[3][4]);
                c27_lookup_add_16(_mm_and_si128(_mm_or_si128(c27_shr_u8(p3, 6), c27_shl_u8(p4, 2)), m1F), &blut[30], &sub_ev, &sub_od);
                c27_lookup_add_16(_mm_and_si128(c27_shr_u8(p4, 3), m1F), &blut[31], &sub_ev, &sub_od);
                p0 = _mm_loadu_si128((const __m128i *) bx->octs[4][0]);
                c27_lookup_add_16(_mm_and_si128(p0, m1F), &blut[32], &sub_ev, &sub_od);
                c27_flush_i16(sub_ev, sub_od, vd1_2, subf);

                /* sb 3: oct 4[1..7] + tail4 */
                sub_ev = _mm_setzero_si128(); sub_od = _mm_setzero_si128();
                p1 = _mm_loadu_si128((const __m128i *) bx->octs[4][1]);
                c27_lookup_add_16(_mm_and_si128(_mm_or_si128(c27_shr_u8(p0, 5), c27_shl_u8(p1, 3)), m1F), &blut[33], &sub_ev, &sub_od);
                c27_lookup_add_16(_mm_and_si128(c27_shr_u8(p1, 2), m1F), &blut[34], &sub_ev, &sub_od);
                p2 = _mm_loadu_si128((const __m128i *) bx->octs[4][2]);
                c27_lookup_add_16(_mm_and_si128(_mm_or_si128(c27_shr_u8(p1, 7), c27_shl_u8(p2, 1)), m1F), &blut[35], &sub_ev, &sub_od);
                p3 = _mm_loadu_si128((const __m128i *) bx->octs[4][3]);
                c27_lookup_add_16(_mm_and_si128(_mm_or_si128(c27_shr_u8(p2, 4), c27_shl_u8(p3, 4)), m1F), &blut[36], &sub_ev, &sub_od);
                c27_lookup_add_16(_mm_and_si128(c27_shr_u8(p3, 1), m1F), &blut[37], &sub_ev, &sub_od);
                p4 = _mm_loadu_si128((const __m128i *) bx->octs[4][4]);
                c27_lookup_add_16(_mm_and_si128(_mm_or_si128(c27_shr_u8(p3, 6), c27_shl_u8(p4, 2)), m1F), &blut[38], &sub_ev, &sub_od);
                c27_lookup_add_16(_mm_and_si128(c27_shr_u8(p4, 3), m1F), &blut[39], &sub_ev, &sub_od);
                p0 = _mm_loadu_si128((const __m128i *) bx->tail4[0]);
                p1 = _mm_loadu_si128((const __m128i *) bx->tail4[1]);
                p2 = _mm_loadu_si128((const __m128i *) bx->tail4[2]);
                c27_lookup_add_16(_mm_and_si128(p0, m1F), &blut[40], &sub_ev, &sub_od);
                c27_lookup_add_16(_mm_and_si128(_mm_or_si128(c27_shr_u8(p0, 5), c27_shl_u8(p1, 3)), m1F), &blut[41], &sub_ev, &sub_od);
                c27_lookup_add_16(_mm_and_si128(c27_shr_u8(p1, 2), m1F), &blut[42], &sub_ev, &sub_od);
                c27_lookup_add_16(_mm_and_si128(_mm_or_si128(c27_shr_u8(p1, 7), c27_shl_u8(p2, 1)), m1F), &blut[43], &sub_ev, &sub_od);
                c27_flush_i16(sub_ev, sub_od, vd1_3, subf);

                for (g = 0; g < 4; ++g) {
                    const __m128 vd0  = race_load_f16x4_128(&bx->d[g * 4]);
                    const __m128 prev = (b == 0) ? _mm_setzero_ps() : _mm_loadu_ps(s + col + g * 4);
                    _mm_storeu_ps(s + col + g * 4, race_fmadd_ps128(subf[g], vd0, prev));
                }
            }
        }
    }
#else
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
                for (o = 0; o < 5; ++o) c27_unpack_oct_scalar(bx[b].octs[o], r, &idx[r][o * 8]);
                c27_unpack_tail4_scalar(bx[b].tail4, r, &idx[r][40]);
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
#endif
}

/* ============================================================================
 * 2. Packed ternary dot PQ2_0 4x4 GEMV (Strategy A SSSE3/XOP)
 * ============================================================================ */

static void c99_gemv_pq2_0_4x4(
    int n, float * RACE_RESTRICT s, const race_block_pq2_0x4 * RACE_RESTRICT vx,
    const race_block_q8_0 * RACE_RESTRICT vy, int nc) {
    const int nb = n / RACE_QK_PQ2_0;
#if RACE_X86_SIMD
    const __m128i m03    = _mm_set1_epi8(0x03);
    const __m128i ones8  = _mm_set1_epi8(1);
    const __m128i ones16 = _mm_set1_epi16(1);
    const __m128i sh0 = _mm_setr_epi8(0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3);
    const __m128i sh1 = _mm_setr_epi8(4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7);
    const __m128i sh2 = _mm_setr_epi8(8,9,10,11, 8,9,10,11, 8,9,10,11, 8,9,10,11);
    const __m128i sh3 = _mm_setr_epi8(12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15);
    const __m128i m_k0 = _mm_set_epi32(0, 0, 0, -1);
    const __m128i m_k1 = _mm_set_epi32(0, 0, -1, 0);
    const __m128i m_k2 = _mm_set_epi32(0, -1, 0, 0);
    const __m128i m_k3 = _mm_set_epi32(-1, 0, 0, 0);
    int col;
    for (col = 0; col < nc; col += 4) {
        const race_block_pq2_0x4 * bx = vx + (size_t) (col / 4) * (size_t) nb;
        __m128 sumf = _mm_setzero_ps();
        int b;
        for (b = 0; b < nb; ++b) {
            const __m128 d0 = race_load_f16x4_128(bx[b].d);
            __m128 subf = _mm_setzero_ps();
            int sb;
            for (sb = 0; sb < 4; ++sb) {
                const race_block_q8_0 * yb = &vy[b * 4 + sb];
                const __m128 d1   = _mm_set1_ps(race_fp16_to_fp32(yb->d));
                const __m128i qy0 = _mm_loadu_si128((const __m128i *) yb->qs);
                const __m128i qy1 = _mm_loadu_si128((const __m128i *) (yb->qs + 16));
                const __m128i sy  = _mm_add_epi16(_mm_maddubs_epi16(ones8, qy0), _mm_maddubs_epi16(ones8, qy1));
                const __m128i w0  = _mm_loadu_si128((const __m128i *) (bx[b].qs + sb * 32 +  0));
                const __m128i w1  = _mm_loadu_si128((const __m128i *) (bx[b].qs + sb * 32 + 16));
                const __m128i sh[4] = { sh0, sh1, sh2, sh3 };
                __m128i i32_r[4];
                int r;
                for (r = 0; r < 4; ++r) {
                    const __m128i r0 = _mm_shuffle_epi8(w0, sh[r]);
                    const __m128i r1 = _mm_shuffle_epi8(w1, sh[r]);
                    const __m128i c0 = _mm_and_si128(
                        _mm_or_si128(
                            _mm_or_si128(_mm_and_si128(r0, m_k0), _mm_and_si128(_mm_srli_epi16(r0, 2), m_k1)),
                            _mm_or_si128(_mm_and_si128(_mm_srli_epi16(r0, 4), m_k2), _mm_and_si128(_mm_srli_epi16(r0, 6), m_k3))),
                        m03);
                    const __m128i c1 = _mm_and_si128(
                        _mm_or_si128(
                            _mm_or_si128(_mm_and_si128(r1, m_k0), _mm_and_si128(_mm_srli_epi16(r1, 2), m_k1)),
                            _mm_or_si128(_mm_and_si128(_mm_srli_epi16(r1, 4), m_k2), _mm_and_si128(_mm_srli_epi16(r1, 6), m_k3))),
                        m03);
                    const __m128i p   = _mm_add_epi16(_mm_maddubs_epi16(c0, qy0), _mm_maddubs_epi16(c1, qy1));
                    const __m128i net = _mm_sub_epi16(p, sy);
                    i32_r[r] = race_reduce8_i16_to_i32(net, ones16);
                }
                subf = race_fmadd_ps128(_mm_cvtepi32_ps(race_hsum4_epi32(i32_r[0], i32_r[1], i32_r[2], i32_r[3])), d1, subf);
            }
            sumf = race_fmadd_ps128(subf, d0, sumf);
        }
        _mm_storeu_ps(s + col, sumf);
    }
#else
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
                            isum += ((int) ((qs[0] >> (2 * k)) & 3u) - 1) * (int) yb->qs[j * 16 + k * 4 + 0]
                                  + ((int) ((qs[1] >> (2 * k)) & 3u) - 1) * (int) yb->qs[j * 16 + k * 4 + 1]
                                  + ((int) ((qs[2] >> (2 * k)) & 3u) - 1) * (int) yb->qs[j * 16 + k * 4 + 2]
                                  + ((int) ((qs[3] >> (2 * k)) & 3u) - 1) * (int) yb->qs[j * 16 + k * 4 + 3];
                        }
                    }
                    sumf[r] += race_fp16_to_fp32(bx[b].d[r]) * d1 * (float) isum;
                }
            }
        }
        for (r = 0; r < 4; ++r) s[col + r] = sumf[r];
    }
#endif
}

/* ============================================================================
 * 3. Q4_K 4x4 GEMV
 * ============================================================================ */

static void c99_gemv_q4_k_4x4(
    int n, float * RACE_RESTRICT s, const race_block_q4_Kx4 * RACE_RESTRICT vx,
    const race_block_q8_K * RACE_RESTRICT vy, int nc) {
    const int nb = n / RACE_QK_K;
#if RACE_X86_SIMD
    const __m128i m15 = _mm_set1_epi8(0x0F);
    const __m128i m63 = _mm_set1_epi8(0x3F);
    const __m128i m48 = _mm_set1_epi8(0x30);
    const __m128i sh_lo = _mm_set_epi8(15,14,13,12, 7,6,5,4, 15,14,13,12, 7,6,5,4);
    const __m128i sh_c0 = _mm_set_epi8(-1,3,-1,3,-1,2,-1,2,-1,1,-1,1,-1,0,-1,0);
    const __m128i sh_c1 = _mm_set_epi8(-1,7,-1,7,-1,6,-1,6,-1,5,-1,5,-1,4,-1,4);
    const __m128i sh_c2 = _mm_set_epi8(-1,11,-1,11,-1,10,-1,10,-1,9,-1,9,-1,8,-1,8);
    const __m128i sh_c3 = _mm_set_epi8(-1,15,-1,15,-1,14,-1,14,-1,13,-1,13,-1,12,-1,12);
    int x;
    (void) sh_lo; (void) sh_c0; (void) sh_c1; (void) sh_c2; (void) sh_c3;
    (void) m63; (void) m48;
    for (x = 0; x < nc / 4; ++x) {
        const race_block_q4_Kx4 * b_ptr = vx + (size_t) x * (size_t) nb;
        __m128 acc = _mm_setzero_ps();
        int l;
        for (l = 0; l < nb; ++l) {
            const __m128 da   = _mm_set1_ps(vy[l].d);
            const __m128 db   = _mm_mul_ps(da, race_load_f16x4_128(b_ptr[l].d));
            const __m128 dm   = _mm_mul_ps(da, race_load_f16x4_128(b_ptr[l].dmin));
            const uint8_t * s0 = b_ptr[l].scales;
            __m128i acc_s = _mm_setzero_si128();
            __m128i acc_m = _mm_setzero_si128();
            int sb, col, j;
            uint8_t sc[8][4], mn[8][4];
            for (col = 0; col < 4; ++col) {
                for (j = 0; j < 4; ++j) {
                    sc[j][col] = s0[j * 4 + col] & 63u;
                    mn[j][col] = s0[(j + 4) * 4 + col] & 63u;
                    sc[j + 4][col] = (uint8_t) ((s0[(j + 8) * 4 + col] & 15u) | ((s0[j * 4 + col] >> 6) << 4));
                    mn[j + 4][col] = (uint8_t) ((s0[(j + 8) * 4 + col] >> 4)  | ((s0[(j + 4) * 4 + col] >> 6) << 4));
                }
            }
            for (sb = 0; sb < 4; ++sb) {
                const uint8_t * qp = b_ptr[l].qs + sb * 128;
                const int8_t  * ap = vy[l].qs + sb * 64;
                __m128i sum_lo[4] = { _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128() };
                __m128i sum_hi[4] = { _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128() };
                const __m128i shuf_0 = _mm_setr_epi8(0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3);
                const __m128i shuf_1 = _mm_setr_epi8(4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7);
                const __m128i shuf_2 = _mm_setr_epi8(8,9,10,11, 8,9,10,11, 8,9,10,11, 8,9,10,11);
                const __m128i shuf_3 = _mm_setr_epi8(12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15);
                int k;
                for (k = 0; k < 8; k += 4) {
                    const __m128i a_lo = _mm_loadu_si128((const __m128i *) (ap + k * 4));
                    const __m128i a_hi = _mm_loadu_si128((const __m128i *) (ap + 32 + k * 4));
                    const __m128i w0 = _mm_loadu_si128((const __m128i *) (qp + (k + 0) * 16));
                    const __m128i w1 = _mm_loadu_si128((const __m128i *) (qp + (k + 1) * 16));
                    const __m128i w2 = _mm_loadu_si128((const __m128i *) (qp + (k + 2) * 16));
                    const __m128i w3 = _mm_loadu_si128((const __m128i *) (qp + (k + 3) * 16));
                    const __m128i t0 = _mm_unpacklo_epi32(w0, w1);
                    const __m128i t1 = _mm_unpackhi_epi32(w0, w1);
                    const __m128i t2 = _mm_unpacklo_epi32(w2, w3);
                    const __m128i t3 = _mm_unpackhi_epi32(w2, w3);
                    const __m128i c[4] = {
                        _mm_unpacklo_epi64(t0, t2),
                        _mm_unpackhi_epi64(t0, t2),
                        _mm_unpacklo_epi64(t1, t3),
                        _mm_unpackhi_epi64(t1, t3)
                    };
                    for (col = 0; col < 4; ++col) {
                        const __m128i q_lo = _mm_and_si128(c[col], m15);
                        const __m128i q_hi = _mm_and_si128(_mm_srli_epi16(c[col], 4), m15);
                        sum_lo[col] = _mm_add_epi16(sum_lo[col], _mm_maddubs_epi16(q_lo, a_lo));
                        sum_hi[col] = _mm_add_epi16(sum_hi[col], _mm_maddubs_epi16(q_hi, a_hi));
                    }
                }
                (void) shuf_0; (void) shuf_1; (void) shuf_2; (void) shuf_3;
                {
                    const __m128i ones16 = _mm_set1_epi16(1);
                    const __m128i sl = race_hsum4_epi32(
                        _mm_madd_epi16(sum_lo[0], ones16), _mm_madd_epi16(sum_lo[1], ones16),
                        _mm_madd_epi16(sum_lo[2], ones16), _mm_madd_epi16(sum_lo[3], ones16));
                    const __m128i sh = race_hsum4_epi32(
                        _mm_madd_epi16(sum_hi[0], ones16), _mm_madd_epi16(sum_hi[1], ones16),
                        _mm_madd_epi16(sum_hi[2], ones16), _mm_madd_epi16(sum_hi[3], ones16));
                    const __m128i sc_lo4 = race_cvtepu8_lo4_epi32(_mm_cvtsi32_si128(
                        (int) ((uint32_t) sc[sb * 2 + 0][0] | ((uint32_t) sc[sb * 2 + 0][1] << 8) |
                               ((uint32_t) sc[sb * 2 + 0][2] << 16) | ((uint32_t) sc[sb * 2 + 0][3] << 24))));
                    const __m128i sc_hi4 = race_cvtepu8_lo4_epi32(_mm_cvtsi32_si128(
                        (int) ((uint32_t) sc[sb * 2 + 1][0] | ((uint32_t) sc[sb * 2 + 1][1] << 8) |
                               ((uint32_t) sc[sb * 2 + 1][2] << 16) | ((uint32_t) sc[sb * 2 + 1][3] << 24))));
                    const __m128i mn_lo4 = race_cvtepu8_lo4_epi32(_mm_cvtsi32_si128(
                        (int) ((uint32_t) mn[sb * 2 + 0][0] | ((uint32_t) mn[sb * 2 + 0][1] << 8) |
                               ((uint32_t) mn[sb * 2 + 0][2] << 16) | ((uint32_t) mn[sb * 2 + 0][3] << 24))));
                    const __m128i mn_hi4 = race_cvtepu8_lo4_epi32(_mm_cvtsi32_si128(
                        (int) ((uint32_t) mn[sb * 2 + 1][0] | ((uint32_t) mn[sb * 2 + 1][1] << 8) |
                               ((uint32_t) mn[sb * 2 + 1][2] << 16) | ((uint32_t) mn[sb * 2 + 1][3] << 24))));
                    const __m128i bs0 = _mm_set1_epi32((int32_t) vy[l].bsums[sb * 4 + 0] + (int32_t) vy[l].bsums[sb * 4 + 1]);
                    const __m128i bs1 = _mm_set1_epi32((int32_t) vy[l].bsums[sb * 4 + 2] + (int32_t) vy[l].bsums[sb * 4 + 3]);
                    /* Note: _mm_mullo_epi32 is SSE4.1; use SSE2 _mm_mul_epu32 or scalar 4-lane mul for Open64 compat */
                    int32_t sl_a[4], sh_a[4], scl_a[4], sch_a[4], mnl_a[4], mnh_a[4];
                    int32_t bs0_s = _mm_cvtsi128_si32(bs0), bs1_s = _mm_cvtsi128_si32(bs1);
                    _mm_storeu_si128((__m128i *) sl_a, sl);
                    _mm_storeu_si128((__m128i *) sh_a, sh);
                    _mm_storeu_si128((__m128i *) scl_a, sc_lo4);
                    _mm_storeu_si128((__m128i *) sch_a, sc_hi4);
                    _mm_storeu_si128((__m128i *) mnl_a, mn_lo4);
                    _mm_storeu_si128((__m128i *) mnh_a, mn_hi4);
                    {
                        int32_t as[4], am[4];
                        for (col = 0; col < 4; ++col) {
                            as[col] = sl_a[col] * scl_a[col] + sh_a[col] * sch_a[col];
                            am[col] = bs0_s * mnl_a[col] + bs1_s * mnh_a[col];
                        }
                        acc_s = _mm_add_epi32(acc_s, _mm_loadu_si128((const __m128i *) as));
                        acc_m = _mm_add_epi32(acc_m, _mm_loadu_si128((const __m128i *) am));
                    }
                }
            }
            acc = race_fmadd_ps128(_mm_cvtepi32_ps(acc_s), db, acc);
            acc = _mm_sub_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(acc_m), dm));
        }
        _mm_storeu_ps(s + x * 4, acc);
    }
#else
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
                    sc[col][j + 4] = (uint8_t) ((s0[(j + 8) * 4 + col] & 15u) | ((s0[j * 4 + col] >> 6) << 4));
                    mn[col][j + 4] = (uint8_t) ((s0[(j + 8) * 4 + col] >> 4)  | ((s0[(j + 4) * 4 + col] >> 6) << 4));
                }
            }
            for (col = 0; col < 4; ++col) {
                const float d  = da * race_fp16_to_fp32(b_ptr[l].d[col]);
                const float dm = da * race_fp16_to_fp32(b_ptr[l].dmin[col]);
                int32_t acc_s = 0, acc_m = 0;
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
#endif
}

/* ============================================================================
 * 4. Q6_K 4x4 GEMV
 * ============================================================================ */

static void c99_gemv_q6_k_4x4(
    int n, float * RACE_RESTRICT s, const race_block_q6_Kx4 * RACE_RESTRICT vx,
    const race_block_q8_K * RACE_RESTRICT vy, int nc) {
    const int nb = n / RACE_QK_K;
#if RACE_X86_SIMD
    const __m128i m15 = _mm_set1_epi8(0x0F);
    const __m128i m03 = _mm_set1_epi8(0x03);
    const __m128i c32 = _mm_set1_epi8(32);
    const __m128i ones16 = _mm_set1_epi16(1);
    int x;
    for (x = 0; x < nc / 4; ++x) {
        const race_block_q6_Kx4 * b_ptr = vx + (size_t) x * (size_t) nb;
        __m128 sumf = _mm_setzero_ps();
        int l;
        for (l = 0; l < nb; ++l) {
            const __m128 db = _mm_mul_ps(_mm_set1_ps(vy[l].d), race_load_f16x4_128(b_ptr[l].d));
            int32_t iacc[4] = { 0, 0, 0, 0 };
            int half, g;
            for (half = 0; half < 2; ++half) {
                const uint8_t * ql = b_ptr[l].ql + half * 256;
                const uint8_t * qh = b_ptr[l].qh + half * 128;
                const int8_t  * sc = b_ptr[l].scales + half * 32;
                const int8_t  * aq = vy[l].qs + half * 128;
                for (g = 0; g < 8; g += 4) {
                    const __m128i a0 = _mm_loadu_si128((const __m128i *) (aq + 0  + g * 4));
                    const __m128i a1 = _mm_loadu_si128((const __m128i *) (aq + 32 + g * 4));
                    const __m128i a2 = _mm_loadu_si128((const __m128i *) (aq + 64 + g * 4));
                    const __m128i a3 = _mm_loadu_si128((const __m128i *) (aq + 96 + g * 4));
                    int col;
                    for (col = 0; col < 4; ++col) {
                        const __m128i ql0 = _mm_setr_epi32(
                            *(const int32_t *) (ql + (0 + g + 0) * 16 + col * 4),
                            *(const int32_t *) (ql + (0 + g + 1) * 16 + col * 4),
                            *(const int32_t *) (ql + (0 + g + 2) * 16 + col * 4),
                            *(const int32_t *) (ql + (0 + g + 3) * 16 + col * 4));
                        const __m128i ql1 = _mm_setr_epi32(
                            *(const int32_t *) (ql + (8 + g + 0) * 16 + col * 4),
                            *(const int32_t *) (ql + (8 + g + 1) * 16 + col * 4),
                            *(const int32_t *) (ql + (8 + g + 2) * 16 + col * 4),
                            *(const int32_t *) (ql + (8 + g + 3) * 16 + col * 4));
                        const __m128i qhv = _mm_setr_epi32(
                            *(const int32_t *) (qh + (g + 0) * 16 + col * 4),
                            *(const int32_t *) (qh + (g + 1) * 16 + col * 4),
                            *(const int32_t *) (qh + (g + 2) * 16 + col * 4),
                            *(const int32_t *) (qh + (g + 3) * 16 + col * 4));
                        const __m128i u0 = _mm_or_si128(_mm_and_si128(ql0, m15), _mm_slli_epi16(_mm_and_si128(qhv, m03), 4));
                        const __m128i u1 = _mm_or_si128(_mm_and_si128(ql1, m15), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 2), m03), 4));
                        const __m128i u2 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), m15), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 4), m03), 4));
                        const __m128i u3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), m15), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 6), m03), 4));
                        const __m128i sc0 = race_cvtepi8_lo4_epi32(_mm_cvtsi32_si128(*(const int32_t *) (sc + 0  + g)));
                        const __m128i sc1 = race_cvtepi8_lo4_epi32(_mm_cvtsi32_si128(*(const int32_t *) (sc + 8  + g)));
                        const __m128i sc2 = race_cvtepi8_lo4_epi32(_mm_cvtsi32_si128(*(const int32_t *) (sc + 16 + g)));
                        const __m128i sc3 = race_cvtepi8_lo4_epi32(_mm_cvtsi32_si128(*(const int32_t *) (sc + 24 + g)));
                        const __m128i d0 = _mm_madd_epi16(_mm_sub_epi16(_mm_maddubs_epi16(u0, a0), _mm_maddubs_epi16(c32, a0)), ones16);
                        const __m128i d1 = _mm_madd_epi16(_mm_sub_epi16(_mm_maddubs_epi16(u1, a1), _mm_maddubs_epi16(c32, a1)), ones16);
                        const __m128i d2 = _mm_madd_epi16(_mm_sub_epi16(_mm_maddubs_epi16(u2, a2), _mm_maddubs_epi16(c32, a2)), ones16);
                        const __m128i d3 = _mm_madd_epi16(_mm_sub_epi16(_mm_maddubs_epi16(u3, a3), _mm_maddubs_epi16(c32, a3)), ones16);
                        int32_t d0a[4], d1a[4], d2a[4], d3a[4], s0a[4], s1a[4], s2a[4], s3a[4];
                        int k;
                        _mm_storeu_si128((__m128i *) d0a, d0); _mm_storeu_si128((__m128i *) d1a, d1);
                        _mm_storeu_si128((__m128i *) d2a, d2); _mm_storeu_si128((__m128i *) d3a, d3);
                        _mm_storeu_si128((__m128i *) s0a, sc0); _mm_storeu_si128((__m128i *) s1a, sc1);
                        _mm_storeu_si128((__m128i *) s2a, sc2); _mm_storeu_si128((__m128i *) s3a, sc3);
                        for (k = 0; k < 4; ++k) {
                            iacc[col] += d0a[k] * s0a[k] + d1a[k] * s1a[k] + d2a[k] * s2a[k] + d3a[k] * s3a[k];
                        }
                    }
                }
            }
            sumf = race_fmadd_ps128(_mm_cvtepi32_ps(_mm_loadu_si128((const __m128i *) iacc)), db, sumf);
        }
        _mm_storeu_ps(s + x * 4, sumf);
    }
#else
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
                        const uint8_t * ql0 = ql + (0 + g) * 16 + col * 4;
                        const uint8_t * ql1 = ql + (8 + g) * 16 + col * 4;
                        const uint8_t * qhp = qh + g * 16 + col * 4;
                        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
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
                        iacc += d0 * sc[0 + g] + d1 * sc[8 + g] + d2 * sc[16 + g] + d3 * sc[24 + g];
                    }
                }
                sumf[col] += da * race_fp16_to_fp32(b_ptr[l].d[col]) * (float) iacc;
            }
        }
        for (col = 0; col < 4; ++col) s[x * 4 + col] = sumf[col];
    }
#endif
}

/* ============================================================================
 * 5. Q8_0 4x4 GEMV
 * ============================================================================ */

static void c99_gemv_q8_0_4x4(
    int n, float * RACE_RESTRICT s, const race_block_q8_0x4 * RACE_RESTRICT vx,
    const race_block_q8_0 * RACE_RESTRICT vy, int nc) {
    const int nb = n / RACE_QK8_0;
#if RACE_X86_SIMD
    const __m128i ones16 = _mm_set1_epi16(1);
    int x;
    for (x = 0; x < nc / 4; ++x) {
        const race_block_q8_0x4 * b_ptr = vx + (size_t) x * (size_t) nb;
        __m128 acc = _mm_setzero_ps();
        int l;
        for (l = 0; l < nb; ++l) {
            const __m128 db = _mm_mul_ps(_mm_set1_ps(race_fp16_to_fp32(vy[l].d)), race_load_f16x4_128(b_ptr[l].d));
            const __m128i y0 = _mm_loadu_si128((const __m128i *) (vy[l].qs +  0));
            const __m128i y1 = _mm_loadu_si128((const __m128i *) (vy[l].qs + 16));
            __m128i i32_r[4] = { _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128() };
            int half;
            for (half = 0; half < 2; ++half) {
                const __m128i a  = half == 0 ? y0 : y1;
                const __m128i a_lo = _mm_srai_epi16(_mm_unpacklo_epi8(a, a), 8);
                const __m128i a_hi = _mm_srai_epi16(_mm_unpackhi_epi8(a, a), 8);
                const int8_t * qp = b_ptr[l].qs + half * 64;
                const __m128i w0 = _mm_loadu_si128((const __m128i *) (qp +  0));
                const __m128i w1 = _mm_loadu_si128((const __m128i *) (qp + 16));
                const __m128i w2 = _mm_loadu_si128((const __m128i *) (qp + 32));
                const __m128i w3 = _mm_loadu_si128((const __m128i *) (qp + 48));
                const __m128i t0 = _mm_unpacklo_epi32(w0, w1);
                const __m128i t1 = _mm_unpackhi_epi32(w0, w1);
                const __m128i t2 = _mm_unpacklo_epi32(w2, w3);
                const __m128i t3 = _mm_unpackhi_epi32(w2, w3);
                const __m128i c0 = _mm_unpacklo_epi64(t0, t2);
                const __m128i c1 = _mm_unpackhi_epi64(t0, t2);
                const __m128i c2 = _mm_unpacklo_epi64(t1, t3);
                const __m128i c3 = _mm_unpackhi_epi64(t1, t3);
                i32_r[0] = _mm_add_epi32(i32_r[0], _mm_add_epi32(
                    _mm_madd_epi16(_mm_srai_epi16(_mm_unpacklo_epi8(c0, c0), 8), a_lo),
                    _mm_madd_epi16(_mm_srai_epi16(_mm_unpackhi_epi8(c0, c0), 8), a_hi)));
                i32_r[1] = _mm_add_epi32(i32_r[1], _mm_add_epi32(
                    _mm_madd_epi16(_mm_srai_epi16(_mm_unpacklo_epi8(c1, c1), 8), a_lo),
                    _mm_madd_epi16(_mm_srai_epi16(_mm_unpackhi_epi8(c1, c1), 8), a_hi)));
                i32_r[2] = _mm_add_epi32(i32_r[2], _mm_add_epi32(
                    _mm_madd_epi16(_mm_srai_epi16(_mm_unpacklo_epi8(c2, c2), 8), a_lo),
                    _mm_madd_epi16(_mm_srai_epi16(_mm_unpackhi_epi8(c2, c2), 8), a_hi)));
                i32_r[3] = _mm_add_epi32(i32_r[3], _mm_add_epi32(
                    _mm_madd_epi16(_mm_srai_epi16(_mm_unpacklo_epi8(c3, c3), 8), a_lo),
                    _mm_madd_epi16(_mm_srai_epi16(_mm_unpackhi_epi8(c3, c3), 8), a_hi)));
            }
            (void) ones16;
            acc = race_fmadd_ps128(_mm_cvtepi32_ps(race_hsum4_epi32(i32_r[0], i32_r[1], i32_r[2], i32_r[3])), db, acc);
        }
        _mm_storeu_ps(s + x * 4, acc);
    }
#else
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
#endif
}

/* ============================================================================
 * 6. FWHT-512 (F32 & Fused Sign + FWHT-512 -> Q8_0)
 * ============================================================================ */

RACE_INLINE void c99_fwht_512_inplace(float * buf) {
#if RACE_X86_SIMD
    int i, j, len;
    /* Stage 1, 2 (len=1, 2) via shuffle within 4-float XMM vectors */
    for (i = 0; i < RACE_FWHT_BLK; i += 4) {
        const __m128 v  = _mm_loadu_ps(buf + i);
        const __m128 ev = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 0, 2, 0)); /* x0, x2, x0, x2 */
        const __m128 od = _mm_shuffle_ps(v, v, _MM_SHUFFLE(3, 1, 3, 1)); /* x1, x3, x1, x3 */
        const __m128 a1 = _mm_add_ps(ev, od); /* x0+x1, x2+x3, ... */
        const __m128 d1 = _mm_sub_ps(ev, od); /* x0-x1, x2-x3, ... */
        const __m128 p1 = _mm_unpacklo_ps(a1, d1); /* x0+x1, x0-x1, x2+x3, x2-x3 */
        const __m128 lo = _mm_movelh_ps(p1, p1);
        const __m128 hi = _mm_movehl_ps(p1, p1);
        const __m128 a2 = _mm_add_ps(lo, hi);
        const __m128 d2 = _mm_sub_ps(lo, hi);
        _mm_storeu_ps(buf + i, _mm_movelh_ps(a2, d2));
    }
    /* Stages 3..9 (len=4..256) */
    for (len = 4; len < RACE_FWHT_BLK; len <<= 1) {
        for (i = 0; i < RACE_FWHT_BLK; i += (len << 1)) {
            for (j = 0; j < len; j += 4) {
                const __m128 u = _mm_loadu_ps(buf + i + j);
                const __m128 v = _mm_loadu_ps(buf + i + j + len);
                _mm_storeu_ps(buf + i + j,       _mm_add_ps(u, v));
                _mm_storeu_ps(buf + i + j + len, _mm_sub_ps(u, v));
            }
        }
    }
#else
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
#endif
}

static void c99_fwht_512_f32(int n_elems, float * RACE_RESTRICT dst, const float * RACE_RESTRICT src, const float * RACE_RESTRICT signs) {
    const float inv_sqrt_512 = 1.0f / 22.62741699796952f;
    int off, i;
    for (off = 0; off < n_elems; off += RACE_FWHT_BLK) {
        float tmp[RACE_FWHT_BLK];
        if (signs) {
            for (i = 0; i < RACE_FWHT_BLK; ++i) tmp[i] = src[off + i] * signs[off + i];
        } else {
            for (i = 0; i < RACE_FWHT_BLK; ++i) tmp[i] = src[off + i];
        }
        c99_fwht_512_inplace(tmp);
        for (i = 0; i < RACE_FWHT_BLK; ++i) dst[off + i] = tmp[i] * inv_sqrt_512;
    }
}

static void c99_fwht_512_q8_0(int n_elems, race_block_q8_0 * RACE_RESTRICT dst, const float * RACE_RESTRICT src, const float * RACE_RESTRICT signs) {
    const float inv_sqrt_512 = 1.0f / 22.62741699796952f;
    int off, i, g;
#if RACE_X86_SIMD
    const __m128 v_abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    const __m128 v_127 = _mm_set1_ps(127.0f);
    const __m128 v_n127 = _mm_set1_ps(-127.0f);
    for (off = 0; off < n_elems; off += RACE_FWHT_BLK) {
        float tmp[RACE_FWHT_BLK];
        race_block_q8_0 * out_blks = dst + (off / RACE_QK8_0);
        if (signs) {
            for (i = 0; i < RACE_FWHT_BLK; i += 4) {
                _mm_storeu_ps(tmp + i, _mm_mul_ps(_mm_loadu_ps(src + off + i), _mm_loadu_ps(signs + off + i)));
            }
        } else {
            for (i = 0; i < RACE_FWHT_BLK; i += 4) {
                _mm_storeu_ps(tmp + i, _mm_loadu_ps(src + off + i));
            }
        }
        c99_fwht_512_inplace(tmp);
        for (g = 0; g < 16; ++g) {
            const float * blk = tmp + g * 32;
            __m128 vmax = _mm_setzero_ps();
            float amax, d, id;
            __m128 vid;
            for (i = 0; i < 32; i += 4) {
                __m128 vx = _mm_and_ps(_mm_loadu_ps(blk + i), v_abs_mask);
                vmax = _mm_max_ps(vmax, vx);
            }
            vmax = _mm_max_ps(vmax, _mm_movehl_ps(vmax, vmax));
            vmax = _mm_max_ss(vmax, _mm_shuffle_ps(vmax, vmax, 1));
            amax = _mm_cvtss_f32(vmax);
            d  = (amax * inv_sqrt_512) / 127.0f;
            id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            out_blks[g].d = race_fp32_to_fp16(d);
            vid = _mm_set1_ps(id);
            for (i = 0; i < 32; i += 16) {
                __m128i i0 = _mm_cvtps_epi32(_mm_max_ps(v_n127, _mm_min_ps(v_127, _mm_mul_ps(_mm_loadu_ps(blk + i +  0), vid))));
                __m128i i1 = _mm_cvtps_epi32(_mm_max_ps(v_n127, _mm_min_ps(v_127, _mm_mul_ps(_mm_loadu_ps(blk + i +  4), vid))));
                __m128i i2 = _mm_cvtps_epi32(_mm_max_ps(v_n127, _mm_min_ps(v_127, _mm_mul_ps(_mm_loadu_ps(blk + i +  8), vid))));
                __m128i i3 = _mm_cvtps_epi32(_mm_max_ps(v_n127, _mm_min_ps(v_127, _mm_mul_ps(_mm_loadu_ps(blk + i + 12), vid))));
                __m128i s01 = _mm_packs_epi32(i0, i1);
                __m128i s23 = _mm_packs_epi32(i2, i3);
                _mm_storeu_si128((__m128i *) (out_blks[g].qs + i), _mm_packs_epi16(s01, s23));
            }
        }
    }
#else
    for (off = 0; off < n_elems; off += RACE_FWHT_BLK) {
        float tmp[RACE_FWHT_BLK];
        race_block_q8_0 * out_blks = dst + (off / RACE_QK8_0);
        if (signs) {
            for (i = 0; i < RACE_FWHT_BLK; ++i) tmp[i] = src[off + i] * signs[off + i];
        } else {
            for (i = 0; i < RACE_FWHT_BLK; ++i) tmp[i] = src[off + i];
        }
        c99_fwht_512_inplace(tmp);
        for (g = 0; g < 16; ++g) {
            const float * blk = tmp + g * 32;
            float amax = 0.0f;
            float d, id;
            for (i = 0; i < 32; ++i) {
                float ax = blk[i] < 0.0f ? -blk[i] : blk[i];
                if (ax > amax) amax = ax;
            }
            d  = (amax * inv_sqrt_512) / 127.0f;
            id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            out_blks[g].d = race_fp32_to_fp16(d);
            for (i = 0; i < 32; ++i) {
                float scaled = blk[i] * id;
                int q = (int) (scaled >= 0.0f ? scaled + 0.5f : scaled - 0.5f);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                out_blks[g].qs[i] = (int8_t) q;
            }
        }
    }
#endif
}

/* ============================================================================
 * 7. KVarN4 8-token record-blocked QK + PV step
 * ============================================================================ */

static void c99_kvarn4_rb_qk_pv(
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
#if RACE_X86_SIMD
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i z   = _mm_setzero_si128();
    const __m128 vkoth_lo = _mm_loadu_ps(k_other + pos8 + 0);
    const __m128 vkoth_hi = _mm_loadu_ps(k_other + pos8 + 4);
    const __m128 vvsc_lo  = _mm_loadu_ps(v_scale + pos8 + 0);
    const __m128 vvsc_hi  = _mm_loadu_ps(v_scale + pos8 + 4);
    const __m128 vvzp_lo  = _mm_loadu_ps(v_zp + pos8 + 0);
    const __m128 vvzp_hi  = _mm_loadu_ps(v_zp + pos8 + 4);
    const int k_byte_off = pos8 >> 1;
    int g, d, b;

    for (g = 0; g < gqa; ++g) {
        const float * qg = Q_scaled + g * RACE_KVARN_GROUP;
        __m128 dot_lo = _mm_setzero_ps();
        __m128 dot_hi = _mm_setzero_ps();
        for (d = 0; d < RACE_KVARN_GROUP; ++d) {
            /* 4 bytes = 8 4-bit nibbles for pos8..pos8+7 */
            uint32_t raw4;
            __m128i bytes, nibs, u_lo, u_hi;
            __m128 vq;
            memcpy(&raw4, k_rec->payload + d * 64 + k_byte_off, sizeof(raw4));
            bytes = _mm_cvtsi32_si128((int) raw4);
            nibs  = _mm_unpacklo_epi8(_mm_and_si128(bytes, m0f), _mm_and_si128(_mm_srli_epi16(bytes, 4), m0f));
            u_lo  = _mm_unpacklo_epi16(_mm_unpacklo_epi8(nibs, z), z);
            u_hi  = _mm_unpackhi_epi16(_mm_unpacklo_epi8(nibs, z), z);
            vq    = _mm_set1_ps(qg[d]);
            dot_lo = race_fmadd_ps128(_mm_cvtepi32_ps(u_lo), vq, dot_lo);
            dot_hi = race_fmadd_ps128(_mm_cvtepi32_ps(u_hi), vq, dot_hi);
        }
        {
            const __m128 vkb = _mm_set1_ps(k_bias[g]);
            const __m128 sc_lo = _mm_mul_ps(_mm_add_ps(dot_lo, vkb), vkoth_lo);
            const __m128 sc_hi = _mm_mul_ps(_mm_add_ps(dot_hi, vkb), vkoth_hi);
            float scores[8], w[8], w_sc[8];
            float m_blk = -1e30f;
            float prev_m, next_m, old_s, sw = 0.0f;
            _mm_storeu_ps(scores + 0, sc_lo);
            _mm_storeu_ps(scores + 4, sc_hi);
            for (b = 0; b < 8; ++b) {
                if (scores[b] > m_blk) m_blk = scores[b];
            }
            prev_m = M_rec[g];
            next_m = (prev_m > m_blk) ? prev_m : m_blk;
            old_s  = (prev_m <= -1e29f) ? 0.0f : expf(prev_m - next_m);
            if (prev_m > -1e29f && old_s != 1.0f) {
                const __m128 vos = _mm_set1_ps(old_s);
                float * ag = acc_rec + g * RACE_KVARN_GROUP;
                for (d = 0; d < RACE_KVARN_GROUP; d += 4) {
                    _mm_storeu_ps(ag + d, _mm_mul_ps(_mm_loadu_ps(ag + d), vos));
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
            {
                const __m128 vw_lo = _mm_loadu_ps(w + 0);
                const __m128 vw_hi = _mm_loadu_ps(w + 4);
                zp_sum[g] += race_hsum_ps128(_mm_add_ps(_mm_mul_ps(vw_lo, vvzp_lo), _mm_mul_ps(vw_hi, vvzp_hi)));
                _mm_storeu_ps(w_sc + 0, _mm_mul_ps(vw_lo, vvsc_lo));
                _mm_storeu_ps(w_sc + 4, _mm_mul_ps(vw_hi, vvsc_hi));
            }
            {
                float * ag = acc_rec + g * RACE_KVARN_GROUP;
                for (b = 0; b < 8; ++b) {
                    const uint8_t * vrow = v_rec->payload + (pos8 + b) * 64;
                    const __m128 vw = _mm_set1_ps(w_sc[b]);
                    for (d = 0; d < RACE_KVARN_GROUP; d += 8) {
                        uint32_t rawv;
                        __m128i bv, nv, v0, v1;
                        memcpy(&rawv, vrow + (d >> 1), sizeof(rawv));
                        bv = _mm_cvtsi32_si128((int) rawv);
                        nv = _mm_unpacklo_epi8(_mm_and_si128(bv, m0f), _mm_and_si128(_mm_srli_epi16(bv, 4), m0f));
                        v0 = _mm_unpacklo_epi16(_mm_unpacklo_epi8(nv, z), z);
                        v1 = _mm_unpackhi_epi16(_mm_unpacklo_epi8(nv, z), z);
                        _mm_storeu_ps(ag + d + 0, race_fmadd_ps128(_mm_cvtepi32_ps(v0), vw, _mm_loadu_ps(ag + d + 0)));
                        _mm_storeu_ps(ag + d + 4, race_fmadd_ps128(_mm_cvtepi32_ps(v1), vw, _mm_loadu_ps(ag + d + 4)));
                    }
                }
            }
        }
    }
#else
    int g, b, d;
    for (g = 0; g < gqa; ++g) {
        const float * qg = Q_scaled + g * RACE_KVARN_GROUP;
        float scores[8], m_blk = -1e30f;
        for (b = 0; b < 8; ++b) {
            const int p = pos8 + b, byte_off = p >> 1, shift = (p & 1) * 4;
            float dot = 0.0f;
            for (d = 0; d < RACE_KVARN_GROUP; ++d) {
                dot += qg[d] * (float) ((k_rec->payload[d * 64 + byte_off] >> shift) & 0x0Fu);
            }
            scores[b] = (dot + k_bias[g]) * k_other[p];
            if (scores[b] > m_blk) m_blk = scores[b];
        }
        {
            const float prev_m = M_rec[g], next_m = (prev_m > m_blk) ? prev_m : m_blk;
            const float old_s  = (prev_m <= -1e29f) ? 0.0f : expf(prev_m - next_m);
            float w[8], sw = 0.0f;
            if (prev_m > -1e29f && old_s != 1.0f) {
                for (d = 0; d < RACE_KVARN_GROUP; ++d) acc_rec[g * RACE_KVARN_GROUP + d] *= old_s;
                zp_sum[g] *= old_s; S_rec[g] *= old_s;
            }
            M_rec[g] = next_m;
            for (b = 0; b < 8; ++b) { w[b] = expf(scores[b] - next_m); sw += w[b]; }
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
#endif
}

/* ============================================================================
 * 8. KVarN4 16-token integer QK dot product
 * ============================================================================ */

static void c99_kvarn4_int_qk(
    const race_kvarn4_record_128 * k_rec,
    int pos16,
    int gqa,
    const int8_t * q_i8,
    const float * q_scale,
    const float * k_bias,
    const float * k_other,
    float * raw_dot_out) {
#if RACE_X86_SIMD
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i ones16 = _mm_set1_epi16(1);
    const int byte_off = pos16 >> 1;
    int g, d, b;
    for (g = 0; g < gqa; ++g) {
        const int8_t * qg = q_i8 + g * RACE_KVARN_GROUP;
        __m128i acc[4] = { _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128() };
        for (d = 0; d < RACE_KVARN_GROUP; d += 2) {
            const uint8_t * bp0 = k_rec->payload + (d + 0) * 64 + byte_off;
            const uint8_t * bp1 = k_rec->payload + (d + 1) * 64 + byte_off;
            const __m128i raw0 = _mm_loadl_epi64((const __m128i *) bp0);
            const __m128i raw1 = _mm_loadl_epi64((const __m128i *) bp1);
            const __m128i ev0 = _mm_and_si128(raw0, m0f);
            const __m128i od0 = _mm_and_si128(_mm_srli_epi16(raw0, 4), m0f);
            const __m128i ev1 = _mm_and_si128(raw1, m0f);
            const __m128i od1 = _mm_and_si128(_mm_srli_epi16(raw1, 4), m0f);
            const __m128i k0_7  = _mm_unpacklo_epi8(ev0, od0); /* tokens 0..15 for d */
            const __m128i k8_15 = _mm_unpacklo_epi8(ev1, od1); /* tokens 0..15 for d+1 */
            const __m128i k_lo  = _mm_unpacklo_epi8(k0_7, k8_15); /* (d,d+1) pairs for tokens 0..7 */
            const __m128i k_hi  = _mm_unpackhi_epi8(k0_7, k8_15); /* (d,d+1) pairs for tokens 8..15 */
            const uint16_t qp16 = (uint16_t) ((uint8_t) qg[d]) | ((uint16_t) (uint8_t) qg[d + 1] << 8);
            const __m128i qpair = _mm_set1_epi16((int16_t) qp16);
            const __m128i p_lo  = _mm_maddubs_epi16(k_lo, qpair);
            const __m128i p_hi  = _mm_maddubs_epi16(k_hi, qpair);
            acc[0] = _mm_add_epi32(acc[0], _mm_madd_epi16(_mm_unpacklo_epi16(p_lo, p_lo), _mm_setr_epi16(1,0,1,0,1,0,1,0)));
            acc[1] = _mm_add_epi32(acc[1], _mm_madd_epi16(_mm_unpackhi_epi16(p_lo, p_lo), _mm_setr_epi16(1,0,1,0,1,0,1,0)));
            acc[2] = _mm_add_epi32(acc[2], _mm_madd_epi16(_mm_unpacklo_epi16(p_hi, p_hi), _mm_setr_epi16(1,0,1,0,1,0,1,0)));
            acc[3] = _mm_add_epi32(acc[3], _mm_madd_epi16(_mm_unpackhi_epi16(p_hi, p_hi), _mm_setr_epi16(1,0,1,0,1,0,1,0)));
        }
        (void) ones16;
        {
            const __m128 vqsc = _mm_set1_ps(q_scale[g]);
            const __m128 vkb  = _mm_set1_ps(k_bias[g]);
            for (b = 0; b < 4; ++b) {
                const __m128 vkoth = _mm_loadu_ps(k_other + pos16 + b * 4);
                const __m128 vdot  = race_fmadd_ps128(_mm_cvtepi32_ps(acc[b]), vqsc, vkb);
                _mm_storeu_ps(raw_dot_out + g * 16 + b * 4, _mm_mul_ps(vdot, vkoth));
            }
        }
    }
#else
    int g, b, d;
    for (g = 0; g < gqa; ++g) {
        const int8_t * qg = q_i8 + g * RACE_KVARN_GROUP;
        const float qsc = q_scale[g], kb = k_bias[g];
        for (b = 0; b < 16; ++b) {
            const int p = pos16 + b, byte_off = p >> 1, shift = (p & 1) * 4;
            int32_t idot = 0;
            for (d = 0; d < RACE_KVARN_GROUP; ++d) {
                idot += (int32_t) qg[d] * (int32_t) ((k_rec->payload[d * 64 + byte_off] >> shift) & 0x0Fu);
            }
            raw_dot_out[g * 16 + b] = ((float) idot * qsc + kb) * k_other[p];
        }
    }
#endif
}

/* ============================================================================
 * 9. Gated DeltaNet single-head single-step L1D-tiled state update
 * ============================================================================ */

static void c99_gdn_state_update(
    int head_size,
    float * RACE_RESTRICT S,
    float * RACE_RESTRICT attn_out,
    const float * RACE_RESTRICT k,
    const float * RACE_RESTRICT v,
    const float * RACE_RESTRICT q,
    float g_exp,
    float beta,
    float scale) {
#if RACE_X86_SIMD
    __m128 vkq = _mm_setzero_ps();
    const __m128 vg  = _mm_set1_ps(g_exp);
    float kq_dot;
    int i, j;
    for (i = 0; i < head_size; i += 4) {
        vkq = race_fmadd_ps128(_mm_loadu_ps(k + i), _mm_loadu_ps(q + i), vkq);
    }
    kq_dot = race_hsum_ps128(vkq);

    for (j = 0; j + 1 < head_size; j += 2) {
        float * row0 = S + (size_t) j * (size_t) head_size;
        float * row1 = S + (size_t) (j + 1) * (size_t) head_size;
        __m128 vsk0 = _mm_setzero_ps(), vsq0 = _mm_setzero_ps();
        __m128 vsk1 = _mm_setzero_ps(), vsq1 = _mm_setzero_ps();
        float sk0, sq0, delta0, sk1, sq1, delta1;
        __m128 vdelta0, vdelta1;
        for (i = 0; i < head_size; i += 4) {
            const __m128 vk = _mm_loadu_ps(k + i);
            const __m128 vq = _mm_loadu_ps(q + i);
            const __m128 s0 = _mm_loadu_ps(row0 + i);
            const __m128 s1 = _mm_loadu_ps(row1 + i);
            vsk0 = race_fmadd_ps128(s0, vk, vsk0);
            vsq0 = race_fmadd_ps128(s0, vq, vsq0);
            vsk1 = race_fmadd_ps128(s1, vk, vsk1);
            vsq1 = race_fmadd_ps128(s1, vq, vsq1);
        }
        sk0 = race_hsum_ps128(vsk0);
        sq0 = race_hsum_ps128(vsq0);
        sk1 = race_hsum_ps128(vsk1);
        sq1 = race_hsum_ps128(vsq1);
        delta0 = (v[j]     - g_exp * sk0) * beta;
        delta1 = (v[j + 1] - g_exp * sk1) * beta;
        attn_out[j]     = (g_exp * sq0 + delta0 * kq_dot) * scale;
        attn_out[j + 1] = (g_exp * sq1 + delta1 * kq_dot) * scale;
        vdelta0 = _mm_set1_ps(delta0);
        vdelta1 = _mm_set1_ps(delta1);
        for (i = 0; i < head_size; i += 4) {
            const __m128 vk = _mm_loadu_ps(k + i);
            _mm_storeu_ps(row0 + i, race_fmadd_ps128(vdelta0, vk, _mm_mul_ps(vg, _mm_loadu_ps(row0 + i))));
            _mm_storeu_ps(row1 + i, race_fmadd_ps128(vdelta1, vk, _mm_mul_ps(vg, _mm_loadu_ps(row1 + i))));
        }
    }
    for (; j < head_size; ++j) {
        float * row = S + (size_t) j * (size_t) head_size;
        __m128 vsk = _mm_setzero_ps();
        __m128 vsq = _mm_setzero_ps();
        float sk, sq, delta;
        __m128 vdelta;
        for (i = 0; i < head_size; i += 4) {
            const __m128 vsij = _mm_loadu_ps(row + i);
            vsk = race_fmadd_ps128(vsij, _mm_loadu_ps(k + i), vsk);
            vsq = race_fmadd_ps128(vsij, _mm_loadu_ps(q + i), vsq);
        }
        sk = race_hsum_ps128(vsk);
        sq = race_hsum_ps128(vsq);
        delta = (v[j] - g_exp * sk) * beta;
        attn_out[j] = (g_exp * sq + delta * kq_dot) * scale;
        vdelta = _mm_set1_ps(delta);
        for (i = 0; i < head_size; i += 4) {
            const __m128 vsij = _mm_loadu_ps(row + i);
            const __m128 vnew = race_fmadd_ps128(vdelta, _mm_loadu_ps(k + i), _mm_mul_ps(vg, vsij));
            _mm_storeu_ps(row + i, vnew);
        }
    }
#else
    float kq_dot = 0.0f;
    int i, j;
    for (i = 0; i < head_size; ++i) kq_dot += k[i] * q[i];
    for (j = 0; j < head_size; ++j) {
        float * row = S + (size_t) j * (size_t) head_size;
        float sk = 0.0f, sq = 0.0f, delta;
        for (i = 0; i < head_size; ++i) {
            const float sij = row[i];
            sk += sij * k[i];
            sq += sij * q[i];
        }
        delta = (v[j] - g_exp * sk) * beta;
        attn_out[j] = (g_exp * sq + delta * kq_dot) * scale;
        for (i = 0; i < head_size; ++i) row[i] = g_exp * row[i] + delta * k[i];
    }
#endif
}

static const beehive_race_kernels_v1 g_c99_kernels = {
    BEEHIVE_RACE_ABI_VERSION,
    RACE_PROVIDER_NAME,
    RACE_COMPILER_INFO,
    c99_gemv_ptq1_0_c27x16,
    c99_gemv_pq2_0_4x4,
    c99_gemv_q4_k_4x4,
    c99_gemv_q6_k_4x4,
    c99_gemv_q8_0_4x4,
    c99_fwht_512_f32,
    c99_fwht_512_q8_0,
    c99_kvarn4_rb_qk_pv,
    c99_kvarn4_int_qk,
    c99_gdn_state_update
};

const beehive_race_kernels_v1 * RACE_ENTRYPOINT(void) {
    return &g_c99_kernels;
}
