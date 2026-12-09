#include "wukong-ternary.h"

#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "quants.h"
#include "repack.h"

#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#    define _CRT_SECURE_NO_WARNINGS 1
#endif

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#    if defined(__clang__) || !defined(_MSC_VER)
#        include <x86intrin.h>
#    else
#        include <intrin.h>
#    endif
#    define WUKONG_TERNARY_X86 1
#else
#    define WUKONG_TERNARY_X86 0
#endif

// ============================================================================
// Policy Selectors
// ============================================================================

static bool wukong_iequals(const char * a, const char * b) {
    if (!a || !b) {
        return false;
    }
    while (*a && *b) {
        if (std::tolower((unsigned char) *a) != std::tolower((unsigned char) *b)) {
            return false;
        }
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

enum ggml_beehive_ternary_mode ggml_beehive_get_ternary_mode_raw(void) {
    const char * env = std::getenv("BEEHIVE_TERNARY_MODE");
    if (!env || !env[0] || wukong_iequals(env, "auto")) {
        return ggml_cpu_has_xop() ? BEEHIVE_TERNARY_C : BEEHIVE_TERNARY_A;
    }
    if (wukong_iequals(env, "generic") || wukong_iequals(env, "off") || wukong_iequals(env, "0")) {
        return BEEHIVE_TERNARY_GENERIC;
    }
    if (wukong_iequals(env, "a")) {
        return BEEHIVE_TERNARY_A;
    }
    if (wukong_iequals(env, "b")) {
        return BEEHIVE_TERNARY_B;
    }
    if (wukong_iequals(env, "c") || wukong_iequals(env, "c27") || wukong_iequals(env, "c16")) {
        return BEEHIVE_TERNARY_C;
    }
    if (wukong_iequals(env, "c14") || wukong_iequals(env, "c14_psignw")) {
        return BEEHIVE_TERNARY_C14;
    }
    if (wukong_iequals(env, "c14_xor") || wukong_iequals(env, "c14_xor_sub")) {
        return BEEHIVE_TERNARY_C14_XOR;
    }
    if (wukong_iequals(env, "c14_vpcmov")) {
        return BEEHIVE_TERNARY_C14_VPCMOV;
    }
    if (wukong_iequals(env, "c14_geo")) {
        return BEEHIVE_TERNARY_C14_GEO;
    }
    if (wukong_iequals(env, "hybrid")) {
        return BEEHIVE_TERNARY_HYBRID;
    }
    if (ggml_cpu_has_avx2()) {
        return BEEHIVE_TERNARY_C14;
    }
    return ggml_cpu_has_xop() ? BEEHIVE_TERNARY_C : BEEHIVE_TERNARY_A;
}

enum ggml_beehive_ternary_mode ggml_beehive_get_ternary_mode_for_type(enum ggml_type type) {
    const char * env = std::getenv("BEEHIVE_TERNARY_MODE");
    const bool is_base3        = (type == GGML_TYPE_PTQ1_0 || type == GGML_TYPE_TQ1_0);
    const bool is_ternary_only = (type == GGML_TYPE_PTQ1_0 || type == GGML_TYPE_TQ1_0 || type == GGML_TYPE_TQ2_0);
    const bool is_2bit         = (type == GGML_TYPE_Q2_0 || type == GGML_TYPE_PQ2_0 || type == GGML_TYPE_TQ2_0);
    if (!is_base3 && !is_2bit) {
        return BEEHIVE_TERNARY_GENERIC;
    }

    if (!env || !env[0] || wukong_iequals(env, "auto")) {
        if (is_base3) {
            if (ggml_cpu_has_avx2()) {
                return BEEHIVE_TERNARY_C14;
            }
            return ggml_cpu_has_xop() ? BEEHIVE_TERNARY_C : BEEHIVE_TERNARY_B;
        }
        return BEEHIVE_TERNARY_A;
    }
    if (wukong_iequals(env, "generic") || wukong_iequals(env, "off") || wukong_iequals(env, "0")) {
        return BEEHIVE_TERNARY_GENERIC;
    }
    if (wukong_iequals(env, "a")) {
        return is_2bit ? BEEHIVE_TERNARY_A : BEEHIVE_TERNARY_GENERIC;
    }
    if (wukong_iequals(env, "b")) {
        return is_base3 ? BEEHIVE_TERNARY_B : BEEHIVE_TERNARY_GENERIC;
    }
    if (wukong_iequals(env, "c") || wukong_iequals(env, "c27") || wukong_iequals(env, "c16")) {
        return BEEHIVE_TERNARY_C;
    }
    // Geometric C-14 antipodal symmetry is STRICTLY for PTQ1_0, TQ1_0, TQ2_0 (w in {-1, 0, +1}^3 ONLY).
    // NEVER apply antipodal symmetry to PQ2_0 or Q2_0 (which contain +2).
    if (wukong_iequals(env, "c14") || wukong_iequals(env, "c14_psignw")) {
        return is_ternary_only ? BEEHIVE_TERNARY_C14 : BEEHIVE_TERNARY_A;
    }
    if (wukong_iequals(env, "c14_xor") || wukong_iequals(env, "c14_xor_sub")) {
        return is_ternary_only ? BEEHIVE_TERNARY_C14_XOR : BEEHIVE_TERNARY_A;
    }
    if (wukong_iequals(env, "c14_vpcmov")) {
        return is_ternary_only ? BEEHIVE_TERNARY_C14_VPCMOV : BEEHIVE_TERNARY_A;
    }
    if (wukong_iequals(env, "c14_geo")) {
        return is_ternary_only ? BEEHIVE_TERNARY_C14_GEO : BEEHIVE_TERNARY_A;
    }
    if (wukong_iequals(env, "hybrid")) {
        return is_base3 ? BEEHIVE_TERNARY_HYBRID : (is_ternary_only ? BEEHIVE_TERNARY_C14 : BEEHIVE_TERNARY_A);
    }
    if (is_base3) {
        if (ggml_cpu_has_avx2()) {
            return BEEHIVE_TERNARY_C14;
        }
        return ggml_cpu_has_xop() ? BEEHIVE_TERNARY_C : BEEHIVE_TERNARY_B;
    }
    return BEEHIVE_TERNARY_A;
}

enum ggml_beehive_ternary_workload ggml_beehive_get_ternary_workload(void) {
    const char * wl = std::getenv("BEEHIVE_TERNARY_WORKLOAD");
    if (wl && wl[0]) {
        if (wukong_iequals(wl, "decode"))  return BEEHIVE_TERNARY_WL_DECODE;
        if (wukong_iequals(wl, "prefill")) return BEEHIVE_TERNARY_WL_PREFILL;
        if (wukong_iequals(wl, "hybrid"))  return BEEHIVE_TERNARY_WL_HYBRID;
        if (wukong_iequals(wl, "auto"))    return BEEHIVE_TERNARY_WL_AUTO;
    }
    const char * mode = std::getenv("BEEHIVE_TERNARY_MODE");
    if (mode && wukong_iequals(mode, "hybrid")) {
        return BEEHIVE_TERNARY_WL_HYBRID;
    }
    return BEEHIVE_TERNARY_WL_AUTO;
}

size_t ggml_beehive_get_ternary_dual_budget_bytes(void) {
    const char * mb = std::getenv("BEEHIVE_TERNARY_DUAL_MB");
    if (mb && mb[0]) {
        const long long v = std::atoll(mb);
        if (v <= 0) return 0;
        return (size_t) v * 1024u * 1024u;
    }
    if (ggml_beehive_get_ternary_workload() == BEEHIVE_TERNARY_WL_HYBRID) {
        return (size_t) 128u * 1024u * 1024u;
    }
    return 0;
}

enum ggml_wukong_ternary_repack ggml_wukong_get_ternary_repack_policy(void) {
    const char * env = std::getenv("GGML_WUKONG_TERNARY");
    if (!env || !env[0] || wukong_iequals(env, "auto") || wukong_iequals(env, "on") || wukong_iequals(env, "1")) {
        return WUKONG_TERNARY_REPACK_AUTO;
    }
    if (wukong_iequals(env, "off") || wukong_iequals(env, "0") || wukong_iequals(env, "native")) {
        return WUKONG_TERNARY_REPACK_OFF;
    }
    if (wukong_iequals(env, "4x4") || wukong_iequals(env, "repack4x4")) {
        return WUKONG_TERNARY_REPACK_4X4;
    }
    if (wukong_iequals(env, "4x8") || wukong_iequals(env, "repack4x8")) {
        return WUKONG_TERNARY_REPACK_4X8;
    }
    if (wukong_iequals(env, "x16") || wukong_iequals(env, "repackx16")) {
        return WUKONG_TERNARY_REPACK_X16;
    }
    return WUKONG_TERNARY_REPACK_AUTO;
}

int ggml_wukong_ternary_use_vphaddwd(void) {
    const char * env = std::getenv("BEEHIVE_WUKONG_VPHADDWD");
    if (env && (env[0] == '1' || wukong_iequals(env, "true") || wukong_iequals(env, "on"))) {
        return 1;
    }
    return 0;
}

// ============================================================================
// Portable x86 SIMD Helpers (SSE/SSSE3/AVX/AVX2/AVX-VNNI/F16C/FMA3/FMA4/XOP)
// ============================================================================

#if WUKONG_TERNARY_X86 && defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#    define WUKONG_TERNARY_AVX2 1
#    if defined(__AVX512VNNI__) && defined(__AVX512VL__)
#        define WT_HAVE_VNNI_256 1
#        define WT_DPBUSD_256(acc, u8, s8) _mm256_dpbusd_epi32((acc), (u8), (s8))
#    elif defined(__AVXVNNI__)
#        define WT_HAVE_VNNI_256 1
#        define WT_DPBUSD_256(acc, u8, s8) _mm256_dpbusd_avx_epi32((acc), (u8), (s8))
#    else
#        define WT_HAVE_VNNI_256 0
#    endif
#    if defined(__AVXVNNIINT8__)
#        define WT_HAVE_VNNI_INT8_256 1
#        define WT_DPBSSD_256(acc, s8a, s8b) _mm256_dpbssd_epi32((acc), (s8a), (s8b))
#    else
#        define WT_HAVE_VNNI_INT8_256 0
#    endif
#else
#    define WUKONG_TERNARY_AVX2 0
#    define WT_HAVE_VNNI_256 0
#    define WT_HAVE_VNNI_INT8_256 0
#endif

static inline float wt_fp16_to_fp32(ggml_half h) {
#if WUKONG_TERNARY_X86 && (defined(__F16C__) || WUKONG_TERNARY_AVX2)
    const __m128i hv = _mm_cvtsi32_si128((int) (uint16_t) h);
    return _mm_cvtss_f32(_mm_cvtph_ps(hv));
#else
    return GGML_FP16_TO_FP32(h);
#endif
}

#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))

static inline __m128 wt_fp16x4_to_fp32(const ggml_half * h) {
#if defined(__F16C__) || WUKONG_TERNARY_AVX2
    return _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) h));
#else
    return _mm_set_ps(
        GGML_FP16_TO_FP32(h[3]),
        GGML_FP16_TO_FP32(h[2]),
        GGML_FP16_TO_FP32(h[1]),
        GGML_FP16_TO_FP32(h[0]));
#endif
}

static inline __m128 wt_fmadd_ps(__m128 a, __m128 b, __m128 c) {
#if defined(__FMA4__)
    return _mm_macc_ps(a, b, c);
#elif defined(__FMA__) || WUKONG_TERNARY_AVX2
    return _mm_fmadd_ps(a, b, c);
#else
    return _mm_add_ps(_mm_mul_ps(a, b), c);
#endif
}

static inline int32_t wt_hsum_epi32(__m128i v) {
    v = _mm_add_epi32(v, _mm_srli_si128(v, 8));
    v = _mm_add_epi32(v, _mm_srli_si128(v, 4));
    return _mm_cvtsi128_si32(v);
}

// Pure-XMM 4-row horizontal sum: reduces 4 vectors of 4x int32 -> [sum(v0), sum(v1), sum(v2), sum(v3)]
// with zero MOVD r32<->xmm crossings and zero stack store-to-load forwarding stalls.
static inline __m128i wt_hsum4_epi32(__m128i v0, __m128i v1, __m128i v2, __m128i v3) {
    const __m128i t0 = _mm_unpacklo_epi32(v0, v1);
    const __m128i t1 = _mm_unpackhi_epi32(v0, v1);
    const __m128i t2 = _mm_unpacklo_epi32(v2, v3);
    const __m128i t3 = _mm_unpackhi_epi32(v2, v3);
    const __m128i s0 = _mm_add_epi32(t0, t1);
    const __m128i s1 = _mm_add_epi32(t2, t3);
    return _mm_add_epi32(_mm_unpacklo_epi64(s0, s1), _mm_unpackhi_epi64(s0, s1));
}

static inline void wt_broadcast_ps4(__m128 v, __m128 out[4]) {
    out[0] = _mm_shuffle_ps(v, v, _MM_SHUFFLE(0, 0, 0, 0));
    out[1] = _mm_shuffle_ps(v, v, _MM_SHUFFLE(1, 1, 1, 1));
    out[2] = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 2, 2, 2));
    out[3] = _mm_shuffle_ps(v, v, _MM_SHUFFLE(3, 3, 3, 3));
}

static inline __m128i wt_haddd_epi16(__m128i v) {
#if defined(__XOP__)
    return _mm_haddd_epi16(v);
#else
    return _mm_madd_epi16(v, _mm_set1_epi16(1));
#endif
}

static inline __m128i wt_reduce8_i16_to_i32(__m128i v, __m128i ones16, int use_vphaddwd) {
#if defined(__XOP__)
    return use_vphaddwd ? _mm_haddd_epi16(v) : _mm_maddd_epi16(v, ones16, _mm_setzero_si128());
#else
    GGML_UNUSED(use_vphaddwd);
    return _mm_madd_epi16(v, ones16);
#endif
}

static inline __m128i wt_shr_u8_const(__m128i v, int shift) {
#if defined(__XOP__)
    return _mm_shl_epi8(v, _mm_set1_epi8((char) (-shift)));
#else
    const uint8_t mask = (uint8_t) (0xFFu >> shift);
    return _mm_and_si128(_mm_srli_epi16(v, shift), _mm_set1_epi8((char) mask));
#endif
}

static inline __m128i wt_shl_u8_const(__m128i v, int shift) {
#if defined(__XOP__)
    return _mm_shl_epi8(v, _mm_set1_epi8((char) shift));
#else
    const uint8_t mask = (uint8_t) (0xFFu << shift);
    return _mm_and_si128(_mm_slli_epi16(v, shift), _mm_set1_epi8((char) mask));
#endif
}

static inline __m128i wt_vpperm_32(__m128i srcA, __m128i srcB, __m128i ctrl) {
#if defined(__XOP__)
    return _mm_perm_epi8(srcA, srcB, ctrl);
#elif defined(__SSE4_1__)
    const __m128i a   = _mm_shuffle_epi8(srcA, ctrl);
    const __m128i b   = _mm_shuffle_epi8(srcB, ctrl);
    const __m128i sel = _mm_slli_epi16(ctrl, 3); // moves bit 4 -> bit 7
    return _mm_blendv_epi8(a, b, sel);
#else
    const __m128i a    = _mm_shuffle_epi8(srcA, ctrl);
    const __m128i b    = _mm_shuffle_epi8(srcB, ctrl);
    const __m128i mask = _mm_cmpgt_epi8(ctrl, _mm_set1_epi8(15));
    return _mm_or_si128(_mm_andnot_si128(mask, a), _mm_and_si128(mask, b));
#endif
}

static inline __m128i wt_vpperm_16(__m128i srcA, __m128i ctrl) {
#if defined(__XOP__)
    return _mm_perm_epi8(srcA, srcA, ctrl);
#else
    return _mm_shuffle_epi8(srcA, ctrl);
#endif
}

// Sign-extend 8x int16 -> two 4x int32 vectors (P1 + P23, zero P0 ops).
static inline void wt_cvtepi16_epi32_pair(__m128i v16, __m128i * lo32, __m128i * hi32) {
#if defined(__SSE4_1__) || WUKONG_TERNARY_AVX2
    *lo32 = _mm_cvtepi16_epi32(v16);
    *hi32 = _mm_cvtepi16_epi32(_mm_srli_si128(v16, 8));
#else
    const __m128i sign = _mm_srai_epi16(v16, 15);
    *lo32 = _mm_unpacklo_epi16(v16, sign);
    *hi32 = _mm_unpackhi_epi16(v16, sign);
#endif
}

#if WUKONG_TERNARY_AVX2

static inline __m256 wt_fp16x8_to_fp32(const ggml_half * h) {
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) h));
}

static inline void wt_broadcast_ps4_256(__m128 v, __m256 out[4]) {
    const __m256 vv = _mm256_insertf128_ps(_mm256_castps128_ps256(v), v, 1);
    out[0] = _mm256_permute_ps(vv, _MM_SHUFFLE(0, 0, 0, 0));
    out[1] = _mm256_permute_ps(vv, _MM_SHUFFLE(1, 1, 1, 1));
    out[2] = _mm256_permute_ps(vv, _MM_SHUFFLE(2, 2, 2, 2));
    out[3] = _mm256_permute_ps(vv, _MM_SHUFFLE(3, 3, 3, 3));
}

static inline __m128i wt_hsum4_epi32_avx2(__m256i v0, __m256i v1, __m256i v2, __m256i v3) {
    const __m256i t0   = _mm256_unpacklo_epi32(v0, v1);
    const __m256i t1   = _mm256_unpackhi_epi32(v0, v1);
    const __m256i t2   = _mm256_unpacklo_epi32(v2, v3);
    const __m256i t3   = _mm256_unpackhi_epi32(v2, v3);
    const __m256i s0   = _mm256_add_epi32(t0, t1);
    const __m256i s1   = _mm256_add_epi32(t2, t3);
    const __m256i u0   = _mm256_unpacklo_epi64(s0, s1);
    const __m256i u1   = _mm256_unpackhi_epi64(s0, s1);
    const __m256i sum8 = _mm256_add_epi32(u0, u1);
    return _mm_add_epi32(_mm256_castsi256_si128(sum8), _mm256_extracti128_si256(sum8, 1));
}

// Transpose 8 consecutive 4x4-byte chunks of block_q8_0x4 -> 4 activation rows x 32 bytes
static inline void wt_load_q8x4_full_avx2(const uint8_t * qs, __m256i out[4]) {
    const __m256i r0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *) (qs +  0))), _mm_loadu_si128((const __m128i *) (qs +  64)), 1);
    const __m256i r1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *) (qs + 16))), _mm_loadu_si128((const __m128i *) (qs +  80)), 1);
    const __m256i r2 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *) (qs + 32))), _mm_loadu_si128((const __m128i *) (qs +  96)), 1);
    const __m256i r3 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *) (qs + 48))), _mm_loadu_si128((const __m128i *) (qs + 112)), 1);
    const __m256i t0 = _mm256_unpacklo_epi32(r0, r1);
    const __m256i t1 = _mm256_unpackhi_epi32(r0, r1);
    const __m256i t2 = _mm256_unpacklo_epi32(r2, r3);
    const __m256i t3 = _mm256_unpackhi_epi32(r2, r3);
    out[0] = _mm256_unpacklo_epi64(t0, t2);
    out[1] = _mm256_unpackhi_epi64(t0, t2);
    out[2] = _mm256_unpacklo_epi64(t1, t3);
    out[3] = _mm256_unpackhi_epi64(t1, t3);
}

static inline __m256i wt_q2_unpack_row_avx2(__m256i w01, __m256i sh_u32, __m256i m03) {
    __m256i v = _mm256_shuffle_epi8(w01, sh_u32);
    v = _mm256_or_si256(v, _mm256_slli_epi32(v, 12));
    v = _mm256_or_si256(v, _mm256_slli_epi32(v,  6));
    return _mm256_and_si256(v, m03);
}

// Transpose 4x8-byte block_q8_0x4 chunks (128 bytes) -> 4 activation rows x 32 bytes
static inline void wt_load_q8x8_full_avx2(const uint8_t * qs, __m256i out[4]) {
    const __m256i r0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *) (qs +  0))), _mm_loadu_si128((const __m128i *) (qs +  64)), 1);
    const __m256i r1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *) (qs + 16))), _mm_loadu_si128((const __m128i *) (qs +  80)), 1);
    const __m256i r2 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *) (qs + 32))), _mm_loadu_si128((const __m128i *) (qs +  96)), 1);
    const __m256i r3 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *) (qs + 48))), _mm_loadu_si128((const __m128i *) (qs + 112)), 1);
    out[0] = _mm256_unpacklo_epi64(r0, r2);
    out[1] = _mm256_unpackhi_epi64(r0, r2);
    out[2] = _mm256_unpacklo_epi64(r1, r3);
    out[3] = _mm256_unpackhi_epi64(r1, r3);
}

#endif // WUKONG_TERNARY_AVX2

#endif // WUKONG_TERNARY_X86 && (__SSSE3__ || __AVX__ || __XOP__)

// ============================================================================
// Base-3 Canonical Codec Helpers (PTQ1_0 & TQ1_0)
// ============================================================================

static void ptq1_0_decode_trits(const block_ptq1_0 * blk, uint8_t trits[128]) {
    static const uint8_t pow3[6]   = { 1, 3, 9, 27, 81, 243 };
    static const size_t  stages[3] = { 32, 16, 8 };

    size_t out = 0;
    size_t j   = 0;
    for (size_t s = 0; s < 3; ++s) {
        const size_t c = stages[s];
        for (; j + c <= sizeof(blk->qs); j += c) {
            for (size_t n = 0; n < 5; ++n) {
                for (size_t m = 0; m < c; ++m) {
                    const uint8_t q  = (uint8_t) (blk->qs[j + m] * pow3[n]);
                    const uint8_t xi = (uint8_t) (((uint16_t) q * 3u) >> 8);
                    trits[out++]     = xi; // {0, 1, 2}
                }
            }
        }
    }
    for (size_t n = 0; n < 4; ++n) {
        for (size_t h = 0; h < sizeof(blk->qh); ++h) {
            const uint8_t q  = (uint8_t) (blk->qh[h] * pow3[n]);
            const uint8_t xi = (uint8_t) (((uint16_t) q * 3u) >> 8);
            trits[out++]     = xi;
        }
    }
}

static void ptq1_0_encode_trits(const uint8_t trits[128], ggml_half d, block_ptq1_0 * dst) {
    static const size_t stages[3] = { 32, 16, 8 };

    dst->d = d;
    size_t in = 0;
    size_t j  = 0;
    for (size_t s = 0; s < 3; ++s) {
        const size_t c = stages[s];
        for (; j + c <= sizeof(dst->qs); j += c) {
            for (size_t m = 0; m < c; ++m) {
                uint8_t q = 0;
                for (size_t n = 0; n < 5; ++n) {
                    q = (uint8_t) (q * 3u + trits[in + m + n * c]);
                }
                dst->qs[j + m] = (uint8_t) (((uint16_t) q * 256u + 242u) / 243u);
            }
            in += 5 * c;
        }
    }
    for (size_t h = 0; h < sizeof(dst->qh); ++h) {
        uint8_t q = 0;
        for (size_t m = 0; m < 4; ++m) {
            q = (uint8_t) (q * 3u + trits[in + h + m * sizeof(dst->qh)]);
        }
        q = (uint8_t) (q * 3u);
        dst->qh[h] = (uint8_t) (((uint16_t) q * 256u + 242u) / 243u);
    }
}

static void tq1_0_decode_trits(const block_tq1_0 * blk, uint8_t trits[256]) {
    static const uint8_t pow3[6] = { 1, 3, 9, 27, 81, 243 };

    size_t out = 0;
    for (size_t j = 0; j < sizeof(blk->qs) - sizeof(blk->qs) % 32; j += 32) {
        for (size_t n = 0; n < 5; ++n) {
            for (size_t m = 0; m < 32; ++m) {
                const uint8_t q  = (uint8_t) (blk->qs[j + m] * pow3[n]);
                trits[out++]     = (uint8_t) (((uint16_t) q * 3u) >> 8);
            }
        }
    }
    for (size_t j = sizeof(blk->qs) - sizeof(blk->qs) % 32; j < sizeof(blk->qs); j += 16) {
        for (size_t n = 0; n < 5; ++n) {
            for (size_t m = 0; m < 16; ++m) {
                const uint8_t q  = (uint8_t) (blk->qs[j + m] * pow3[n]);
                trits[out++]     = (uint8_t) (((uint16_t) q * 3u) >> 8);
            }
        }
    }
    for (size_t n = 0; n < 4; ++n) {
        for (size_t h = 0; h < sizeof(blk->qh); ++h) {
            const uint8_t q  = (uint8_t) (blk->qh[h] * pow3[n]);
            trits[out++]     = (uint8_t) (((uint16_t) q * 3u) >> 8);
        }
    }
}

static void tq1_0_encode_trits(const uint8_t trits[256], ggml_half d, block_tq1_0 * dst) {
    dst->d = d;
    size_t in = 0;
    for (size_t j = 0; j < sizeof(dst->qs) - sizeof(dst->qs) % 32; j += 32) {
        for (size_t m = 0; m < 32; ++m) {
            uint8_t q = 0;
            for (size_t n = 0; n < 5; ++n) {
                q = (uint8_t) (q * 3u + trits[in + m + n * 32]);
            }
            dst->qs[j + m] = (uint8_t) (((uint16_t) q * 256u + 242u) / 243u);
        }
        in += 5 * 32;
    }
    for (size_t j = sizeof(dst->qs) - sizeof(dst->qs) % 32; j < sizeof(dst->qs); j += 16) {
        for (size_t m = 0; m < 16; ++m) {
            uint8_t q = 0;
            for (size_t n = 0; n < 5; ++n) {
                q = (uint8_t) (q * 3u + trits[in + m + n * 16]);
            }
            dst->qs[j + m] = (uint8_t) (((uint16_t) q * 256u + 242u) / 243u);
        }
        in += 5 * 16;
    }
    for (size_t h = 0; h < sizeof(dst->qh); ++h) {
        uint8_t q = 0;
        for (size_t m = 0; m < 4; ++m) {
            q = (uint8_t) (q * 3u + trits[in + h + m * sizeof(dst->qh)]);
        }
        q = (uint8_t) (q * 3u);
        dst->qh[h] = (uint8_t) (((uint16_t) q * 256u + 242u) / 243u);
    }
}

// ============================================================================
// Pack / Unpack (Lossless to_native) Implementations
// ============================================================================

void wukong_pack_q2_0x4(const block_q2_0 * src_4_rows, int64_t nb, struct block_q2_0x4 * dst) {
    for (int m = 0; m < 4; ++m) {
        dst->d[m] = src_4_rows[(size_t) m * nb].d;
    }
    for (int c = 0; c < 4; ++c) {
        for (int m = 0; m < 4; ++m) {
            std::memcpy(&dst->qs[c * 16 + m * 4], &src_4_rows[(size_t) m * nb].qs[c * 4], 4);
        }
    }
}

void wukong_unpack_q2_0x4(const struct block_q2_0x4 * src, block_q2_0 * dst_4_rows, int64_t nb) {
    for (int m = 0; m < 4; ++m) {
        dst_4_rows[(size_t) m * nb].d = src->d[m];
    }
    for (int c = 0; c < 4; ++c) {
        for (int m = 0; m < 4; ++m) {
            std::memcpy(&dst_4_rows[(size_t) m * nb].qs[c * 4], &src->qs[c * 16 + m * 4], 4);
        }
    }
}

void wukong_pack_q2_0x8(const block_q2_0 * src_4_rows, int64_t nb, struct block_q2_0x8 * dst) {
    for (int m = 0; m < 4; ++m) {
        dst->d[m] = src_4_rows[(size_t) m * nb].d;
    }
    for (int c = 0; c < 2; ++c) {
        for (int m = 0; m < 4; ++m) {
            std::memcpy(&dst->qs[c * 32 + m * 8], &src_4_rows[(size_t) m * nb].qs[c * 8], 8);
        }
    }
}

void wukong_unpack_q2_0x8(const struct block_q2_0x8 * src, block_q2_0 * dst_4_rows, int64_t nb) {
    for (int m = 0; m < 4; ++m) {
        dst_4_rows[(size_t) m * nb].d = src->d[m];
    }
    for (int c = 0; c < 2; ++c) {
        for (int m = 0; m < 4; ++m) {
            std::memcpy(&dst_4_rows[(size_t) m * nb].qs[c * 8], &src->qs[c * 32 + m * 8], 8);
        }
    }
}

void wukong_pack_pq2_0x8(const block_pq2_0 * src_4_rows, int64_t nb, struct block_pq2_0x8 * dst) {
    for (int m = 0; m < 4; ++m) {
        dst->d[m] = src_4_rows[(size_t) m * nb].d;
    }
    for (int c = 0; c < 4; ++c) {
        for (int m = 0; m < 4; ++m) {
            std::memcpy(&dst->qs[c * 32 + m * 8], &src_4_rows[(size_t) m * nb].qs[c * 8], 8);
        }
    }
}

void wukong_unpack_pq2_0x8(const struct block_pq2_0x8 * src, block_pq2_0 * dst_4_rows, int64_t nb) {
    for (int m = 0; m < 4; ++m) {
        dst_4_rows[(size_t) m * nb].d = src->d[m];
    }
    for (int c = 0; c < 4; ++c) {
        for (int m = 0; m < 4; ++m) {
            std::memcpy(&dst_4_rows[(size_t) m * nb].qs[c * 8], &src->qs[c * 32 + m * 8], 8);
        }
    }
}

void wukong_pack_pq2_0x4(const block_pq2_0 * src_4_rows, int64_t nb, struct block_pq2_0x4 * dst) {
    for (int m = 0; m < 4; ++m) {
        dst->d[m] = src_4_rows[(size_t) m * nb].d;
    }
    for (int c = 0; c < 8; ++c) {
        for (int m = 0; m < 4; ++m) {
            std::memcpy(&dst->qs[c * 16 + m * 4], &src_4_rows[(size_t) m * nb].qs[c * 4], 4);
        }
    }
}

void wukong_unpack_pq2_0x4(const struct block_pq2_0x4 * src, block_pq2_0 * dst_4_rows, int64_t nb) {
    for (int m = 0; m < 4; ++m) {
        dst_4_rows[(size_t) m * nb].d = src->d[m];
    }
    for (int c = 0; c < 8; ++c) {
        for (int m = 0; m < 4; ++m) {
            std::memcpy(&dst_4_rows[(size_t) m * nb].qs[c * 4], &src->qs[c * 16 + m * 4], 4);
        }
    }
}

void wukong_pack_tq2_0x4(const block_tq2_0 * src_4_rows, int64_t nb, struct block_tq2_0x4 * dst) {
    for (int m = 0; m < 4; ++m) {
        dst->d[m] = src_4_rows[(size_t) m * nb].d;
    }
    for (int c = 0; c < 4; ++c) {
        for (int m = 0; m < 4; ++m) {
            std::memcpy(&dst->qs[c * 64 + m * 16], &src_4_rows[(size_t) m * nb].qs[c * 16], 16);
        }
    }
}

void wukong_unpack_tq2_0x4(const struct block_tq2_0x4 * src, block_tq2_0 * dst_4_rows, int64_t nb) {
    for (int m = 0; m < 4; ++m) {
        dst_4_rows[(size_t) m * nb].d = src->d[m];
    }
    for (int c = 0; c < 4; ++c) {
        for (int m = 0; m < 4; ++m) {
            std::memcpy(&dst_4_rows[(size_t) m * nb].qs[c * 16], &src->qs[c * 64 + m * 16], 16);
        }
    }
}

void wukong_pack_ptq1_0x4(const block_ptq1_0 * src_4_rows, int64_t nb, struct block_ptq1_0x4 * dst) {
    for (int m = 0; m < 4; ++m) {
        const block_ptq1_0 & s = src_4_rows[(size_t) m * nb];
        dst->d[m] = s.d;
        std::memcpy(&dst->qs0[m * 16], s.qs, 16);
        std::memcpy(&dst->qs1[m * 8],  s.qs + 16, 8);
        std::memcpy(&dst->qh[m * 2],   s.qh, 2);
    }
}

void wukong_unpack_ptq1_0x4(const struct block_ptq1_0x4 * src, block_ptq1_0 * dst_4_rows, int64_t nb) {
    for (int m = 0; m < 4; ++m) {
        block_ptq1_0 & d = dst_4_rows[(size_t) m * nb];
        d.d = src->d[m];
        std::memcpy(d.qs,      &src->qs0[m * 16], 16);
        std::memcpy(d.qs + 16, &src->qs1[m * 8],  8);
        std::memcpy(d.qh,      &src->qh[m * 2],   2);
    }
}

void wukong_pack_tq1_0x4(const block_tq1_0 * src_4_rows, int64_t nb, struct block_tq1_0x4 * dst) {
    for (int m = 0; m < 4; ++m) {
        const block_tq1_0 & s = src_4_rows[(size_t) m * nb];
        dst->d[m] = s.d;
        std::memcpy(&dst->qs0[m * 16], s.qs,      16);
        std::memcpy(&dst->qs1[m * 16], s.qs + 16, 16);
        std::memcpy(&dst->qs2[m * 16], s.qs + 32, 16);
        std::memcpy(&dst->qh[m * 4],   s.qh,       4);
    }
}

void wukong_unpack_tq1_0x4(const struct block_tq1_0x4 * src, block_tq1_0 * dst_4_rows, int64_t nb) {
    for (int m = 0; m < 4; ++m) {
        block_tq1_0 & d = dst_4_rows[(size_t) m * nb];
        d.d = src->d[m];
        std::memcpy(d.qs,      &src->qs0[m * 16], 16);
        std::memcpy(d.qs + 16, &src->qs1[m * 16], 16);
        std::memcpy(d.qs + 32, &src->qs2[m * 16], 16);
        std::memcpy(d.qh,      &src->qh[m * 4],    4);
    }
}

// Pack 8 triplets [0..7] for row r into 5 planes [0..4] (exact 5-bit/triplet)
static inline void c27_pack_oct_row(const uint8_t idx[8], uint8_t planes[5][16], int r) {
    planes[0][r] = (uint8_t) ((idx[0] & 0x1Fu) | ((idx[1] & 0x07u) << 5));
    planes[1][r] = (uint8_t) (((idx[1] >> 3) & 0x03u) | ((idx[2] & 0x1Fu) << 2) | ((idx[3] & 0x01u) << 7));
    planes[2][r] = (uint8_t) (((idx[3] >> 1) & 0x0Fu) | ((idx[4] & 0x0Fu) << 4));
    planes[3][r] = (uint8_t) (((idx[4] >> 4) & 0x01u) | ((idx[5] & 0x1Fu) << 1) | ((idx[6] & 0x03u) << 6));
    planes[4][r] = (uint8_t) (((idx[6] >> 2) & 0x07u) | ((idx[7] & 0x1Fu) << 3));
}

static inline void c27_unpack_oct_row(const uint8_t planes[5][16], int r, uint8_t idx[8]) {
    const uint8_t p0 = planes[0][r];
    const uint8_t p1 = planes[1][r];
    const uint8_t p2 = planes[2][r];
    const uint8_t p3 = planes[3][r];
    const uint8_t p4 = planes[4][r];
    idx[0] = (uint8_t) (p0 & 0x1Fu);
    idx[1] = (uint8_t) (((p0 >> 5) | (p1 << 3)) & 0x1Fu);
    idx[2] = (uint8_t) ((p1 >> 2) & 0x1Fu);
    idx[3] = (uint8_t) (((p1 >> 7) | (p2 << 1)) & 0x1Fu);
    idx[4] = (uint8_t) (((p2 >> 4) | (p3 << 4)) & 0x1Fu);
    idx[5] = (uint8_t) ((p3 >> 1) & 0x1Fu);
    idx[6] = (uint8_t) (((p3 >> 6) | (p4 << 2)) & 0x1Fu);
    idx[7] = (uint8_t) ((p4 >> 3) & 0x1Fu);
}

static inline void c27_pack_tail4_row(const uint8_t idx[4], uint8_t planes[3][16], int r) {
    planes[0][r] = (uint8_t) ((idx[0] & 0x1Fu) | ((idx[1] & 0x07u) << 5));
    planes[1][r] = (uint8_t) (((idx[1] >> 3) & 0x03u) | ((idx[2] & 0x1Fu) << 2) | ((idx[3] & 0x01u) << 7));
    planes[2][r] = (uint8_t) ((idx[3] >> 1) & 0x0Fu);
}

static inline void c27_unpack_tail4_row(const uint8_t planes[3][16], int r, uint8_t idx[4]) {
    const uint8_t p0 = planes[0][r];
    const uint8_t p1 = planes[1][r];
    const uint8_t p2 = planes[2][r];
    idx[0] = (uint8_t) (p0 & 0x1Fu);
    idx[1] = (uint8_t) (((p0 >> 5) | (p1 << 3)) & 0x1Fu);
    idx[2] = (uint8_t) ((p1 >> 2) & 0x1Fu);
    idx[3] = (uint8_t) (((p1 >> 7) | (p2 << 1)) & 0x1Fu);
}

static inline void c27_pack_tail6_row(const uint8_t idx[6], uint8_t planes[4][16], int r) {
    planes[0][r] = (uint8_t) ((idx[0] & 0x1Fu) | ((idx[1] & 0x07u) << 5));
    planes[1][r] = (uint8_t) (((idx[1] >> 3) & 0x03u) | ((idx[2] & 0x1Fu) << 2) | ((idx[3] & 0x01u) << 7));
    planes[2][r] = (uint8_t) (((idx[3] >> 1) & 0x0Fu) | ((idx[4] & 0x0Fu) << 4));
    planes[3][r] = (uint8_t) (((idx[4] >> 4) & 0x01u) | ((idx[5] & 0x1Fu) << 1));
}

static inline void c27_unpack_tail6_row(const uint8_t planes[4][16], int r, uint8_t idx[6]) {
    const uint8_t p0 = planes[0][r];
    const uint8_t p1 = planes[1][r];
    const uint8_t p2 = planes[2][r];
    const uint8_t p3 = planes[3][r];
    idx[0] = (uint8_t) (p0 & 0x1Fu);
    idx[1] = (uint8_t) (((p0 >> 5) | (p1 << 3)) & 0x1Fu);
    idx[2] = (uint8_t) ((p1 >> 2) & 0x1Fu);
    idx[3] = (uint8_t) (((p1 >> 7) | (p2 << 1)) & 0x1Fu);
    idx[4] = (uint8_t) (((p2 >> 4) | (p3 << 4)) & 0x1Fu);
    idx[5] = (uint8_t) ((p3 >> 1) & 0x1Fu);
}

void wukong_pack_ptq1_0_c27x16(const block_ptq1_0 * src_16_rows, int64_t nb, struct block_ptq1_0_c27x16 * dst) {
    for (int r = 0; r < 16; ++r) {
        const block_ptq1_0 & s = src_16_rows[(size_t) r * nb];
        dst->d[r] = s.d;
        uint8_t trits[128];
        ptq1_0_decode_trits(&s, trits);

        // 4 sub-blocks * 11 triplets = 44 triplets (10 full + 1 padded (t30, t31, 1) per 32w sub-block)
        uint8_t idx[44];
        int tp = 0;
        for (int sb = 0; sb < 4; ++sb) {
            const uint8_t * tw = trits + sb * 32;
            for (int k = 0; k < 10; ++k) {
                idx[tp++] = (uint8_t) (tw[k * 3] + 3u * tw[k * 3 + 1] + 9u * tw[k * 3 + 2]);
            }
            // Padded 11th triplet: w[30], w[31], 0 (code 1)
            idx[tp++] = (uint8_t) (tw[30] + 3u * tw[31] + 9u * 1u);
        }
        for (int o = 0; o < 5; ++o) {
            c27_pack_oct_row(idx + o * 8, dst->octs[o], r);
        }
        c27_pack_tail4_row(idx + 40, dst->tail4, r);
    }
}

void wukong_unpack_ptq1_0_c27x16(const struct block_ptq1_0_c27x16 * src, block_ptq1_0 * dst_16_rows, int64_t nb) {
    for (int r = 0; r < 16; ++r) {
        uint8_t idx[44];
        for (int o = 0; o < 5; ++o) {
            c27_unpack_oct_row(src->octs[o], r, idx + o * 8);
        }
        c27_unpack_tail4_row(src->tail4, r, idx + 40);

        uint8_t trits[128];
        int tp = 0;
        for (int sb = 0; sb < 4; ++sb) {
            uint8_t * tw = trits + sb * 32;
            for (int k = 0; k < 10; ++k) {
                const uint8_t v = idx[tp++];
                tw[k * 3 + 0] = (uint8_t) (v % 3u);
                tw[k * 3 + 1] = (uint8_t) ((v / 3u) % 3u);
                tw[k * 3 + 2] = (uint8_t) (v / 9u);
            }
            const uint8_t v = idx[tp++];
            tw[30] = (uint8_t) (v % 3u);
            tw[31] = (uint8_t) ((v / 3u) % 3u);
        }
        ptq1_0_encode_trits(trits, src->d[r], &dst_16_rows[(size_t) r * nb]);
    }
}

void wukong_pack_tq1_0_c27x16(const block_tq1_0 * src_16_rows, int64_t nb, struct block_tq1_0_c27x16 * dst) {
    for (int r = 0; r < 16; ++r) {
        const block_tq1_0 & s = src_16_rows[(size_t) r * nb];
        dst->d[r] = s.d;
        uint8_t trits[256];
        tq1_0_decode_trits(&s, trits);

        uint8_t idx[86];
        for (int k = 0; k < 85; ++k) {
            idx[k] = (uint8_t) (trits[k * 3] + 3u * trits[k * 3 + 1] + 9u * trits[k * 3 + 2]);
        }
        idx[85] = (uint8_t) (trits[255] + 3u * 1u + 9u * 1u); // (w255, 0, 0)

        for (int o = 0; o < 10; ++o) {
            c27_pack_oct_row(idx + o * 8, dst->octs[o], r);
        }
        c27_pack_tail6_row(idx + 80, dst->tail6, r);
    }
}

void wukong_unpack_tq1_0_c27x16(const struct block_tq1_0_c27x16 * src, block_tq1_0 * dst_16_rows, int64_t nb) {
    for (int r = 0; r < 16; ++r) {
        uint8_t idx[86];
        for (int o = 0; o < 10; ++o) {
            c27_unpack_oct_row(src->octs[o], r, idx + o * 8);
        }
        c27_unpack_tail6_row(src->tail6, r, idx + 80);

        uint8_t trits[256];
        for (int k = 0; k < 85; ++k) {
            const uint8_t v = idx[k];
            trits[k * 3 + 0] = (uint8_t) (v % 3u);
            trits[k * 3 + 1] = (uint8_t) ((v / 3u) % 3u);
            trits[k * 3 + 2] = (uint8_t) (v / 9u);
        }
        trits[255] = (uint8_t) (idx[85] % 3u);
        tq1_0_encode_trits(trits, src->d[r], &dst_16_rows[(size_t) r * nb]);
    }
}

void wukong_pack_q2_0_c16x16(const block_q2_0 * src_16_rows, int64_t nb, struct block_q2_0_c16x16 * dst) {
    for (int r = 0; r < 16; ++r) {
        const block_q2_0 & s = src_16_rows[(size_t) r * nb];
        dst->d[r] = s.d;
        for (int b = 0; b < 16; ++b) {
            dst->qs[b][r] = s.qs[b];
        }
    }
}

void wukong_unpack_q2_0_c16x16(const struct block_q2_0_c16x16 * src, block_q2_0 * dst_16_rows, int64_t nb) {
    for (int r = 0; r < 16; ++r) {
        block_q2_0 & d = dst_16_rows[(size_t) r * nb];
        d.d = src->d[r];
        for (int b = 0; b < 16; ++b) {
            d.qs[b] = src->qs[b][r];
        }
    }
}

void wukong_pack_pq2_0_c16x16(const block_pq2_0 * src_16_rows, int64_t nb, struct block_pq2_0_c16x16 * dst) {
    for (int r = 0; r < 16; ++r) {
        const block_pq2_0 & s = src_16_rows[(size_t) r * nb];
        dst->d[r] = s.d;
        for (int b = 0; b < 32; ++b) {
            dst->qs[b][r] = s.qs[b];
        }
    }
}

void wukong_unpack_pq2_0_c16x16(const struct block_pq2_0_c16x16 * src, block_pq2_0 * dst_16_rows, int64_t nb) {
    for (int r = 0; r < 16; ++r) {
        block_pq2_0 & d = dst_16_rows[(size_t) r * nb];
        d.d = src->d[r];
        for (int b = 0; b < 32; ++b) {
            d.qs[b] = src->qs[b][r];
        }
    }
}

void wukong_pack_tq2_0_c16x16(const block_tq2_0 * src_16_rows, int64_t nb, struct block_tq2_0_c16x16 * dst) {
    for (int r = 0; r < 16; ++r) {
        const block_tq2_0 & s = src_16_rows[(size_t) r * nb];
        dst->d[r] = s.d;
        // Convert planar qs[64] (j=0,32; l=0..3; m=0..31) -> sequential 4-weights/byte [b=0..63]
        uint8_t q[256];
        int p = 0;
        for (size_t j = 0; j < 64; j += 32) {
            for (size_t l = 0; l < 4; ++l) {
                for (size_t m = 0; m < 32; ++m) {
                    q[p++] = (uint8_t) ((s.qs[j + m] >> (2 * l)) & 3u);
                }
            }
        }
        for (int b = 0; b < 64; ++b) {
            dst->qs[b][r] = (uint8_t) (q[4 * b + 0] | (q[4 * b + 1] << 2) | (q[4 * b + 2] << 4) | (q[4 * b + 3] << 6));
        }
    }
}

void wukong_unpack_tq2_0_c16x16(const struct block_tq2_0_c16x16 * src, block_tq2_0 * dst_16_rows, int64_t nb) {
    for (int r = 0; r < 16; ++r) {
        block_tq2_0 & d = dst_16_rows[(size_t) r * nb];
        d.d = src->d[r];
        uint8_t q[256];
        for (int b = 0; b < 64; ++b) {
            const uint8_t v = src->qs[b][r];
            q[4 * b + 0] = (uint8_t) ((v >> 0) & 3u);
            q[4 * b + 1] = (uint8_t) ((v >> 2) & 3u);
            q[4 * b + 2] = (uint8_t) ((v >> 4) & 3u);
            q[4 * b + 3] = (uint8_t) ((v >> 6) & 3u);
        }
        int p = 0;
        std::memset(d.qs, 0, sizeof(d.qs));
        for (size_t j = 0; j < 64; j += 32) {
            for (size_t l = 0; l < 4; ++l) {
                for (size_t m = 0; m < 32; ++m) {
                    d.qs[j + m] |= (uint8_t) (q[p++] << (2 * l));
                }
            }
        }
    }
}

// ============================================================================
// Strategy A: 4x4 Packed 2-Bit GEMV / GEMM (Q2_0, PQ2_0, TQ2_0)
// ============================================================================

void ggml_gemv_q2_0_4x4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    GGML_UNUSED(nr);
    GGML_UNUSED(bs);
    const int nb = n / QK2_0;
    const struct block_q2_0x4 * x = (const struct block_q2_0x4 *) vx;
    const block_q8_0 * y = (const block_q8_0 *) vy;

#if WUKONG_TERNARY_AVX2
    const __m256i m03    = _mm256_set1_epi32(0x03030303);
    const __m256i ones8  = _mm256_set1_epi8(1);
#if !WT_HAVE_VNNI_INT8_256 && !WT_HAVE_VNNI_256
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    const __m256i sh_u32[4] = {
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 0,-1,-1,-1,  1,-1,-1,-1,  2,-1,-1,-1,  3,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 4,-1,-1,-1,  5,-1,-1,-1,  6,-1,-1,-1,  7,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 8,-1,-1,-1,  9,-1,-1,-1, 10,-1,-1,-1, 11,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8(12,-1,-1,-1, 13,-1,-1,-1, 14,-1,-1,-1, 15,-1,-1,-1))
    };

    auto eval_q2_blk = [&](const struct block_q2_0x4 & bx_b, const block_q8_0 * yb_pair) -> __m128 {
        const __m128 d0 = wt_fp16x4_to_fp32(bx_b.d);
        __m128 subf = _mm_setzero_ps();
        for (int sb = 0; sb < 2; ++sb) {
            const block_q8_0 & yb = yb_pair[sb];
            const __m128  d1  = _mm_set1_ps(wt_fp16_to_fp32(yb.d));
            const __m256i qy  = _mm256_loadu_si256((const __m256i *) yb.qs);
            const __m256i w01 = _mm256_loadu_si256((const __m256i *) (bx_b.qs + sb * 32));
#if WT_HAVE_VNNI_256
            const __m256i sy32     = WT_DPBUSD_256(_mm256_setzero_si256(), ones8, qy);
            const __m256i neg_sy32 = _mm256_sub_epi32(_mm256_setzero_si256(), sy32);
            __m256i i32_r[4];
            for (int r = 0; r < 4; ++r) {
                const __m256i c_r = wt_q2_unpack_row_avx2(w01, sh_u32[r], m03);
                i32_r[r] = WT_DPBUSD_256(neg_sy32, c_r, qy);
            }
#elif WT_HAVE_VNNI_INT8_256
            __m256i i32_r[4];
            for (int r = 0; r < 4; ++r) {
                const __m256i w_r = _mm256_sub_epi8(wt_q2_unpack_row_avx2(w01, sh_u32[r], m03), ones8);
                i32_r[r] = WT_DPBSSD_256(_mm256_setzero_si256(), w_r, qy);
            }
#else
            const __m256i sy16     = _mm256_maddubs_epi16(ones8, qy);
            __m256i i32_r[4];
            for (int r = 0; r < 4; ++r) {
                const __m256i c_r = wt_q2_unpack_row_avx2(w01, sh_u32[r], m03);
                const __m256i p   = _mm256_maddubs_epi16(c_r, qy);
                const __m256i net = _mm256_sub_epi16(p, sy16);
                i32_r[r] = _mm256_madd_epi16(net, ones16);
            }
#endif
            const __m128 vf = _mm_cvtepi32_ps(wt_hsum4_epi32_avx2(i32_r[0], i32_r[1], i32_r[2], i32_r[3]));
            subf = _mm_fmadd_ps(vf, d1, subf);
        }
        return _mm_mul_ps(subf, d0);
    };

    for (int col = 0; col < nc; col += 4) {
        const struct block_q2_0x4 * bx = x + (size_t) (col / 4) * nb;
        __m128 sumf0 = _mm_setzero_ps();
        __m128 sumf1 = _mm_setzero_ps();
        int b = 0;
        for (; b + 1 < nb; b += 2) {
            if (b + 4 < nb) {
                _mm_prefetch((const char *) (bx + b + 4), _MM_HINT_NTA);
            }
            sumf0 = _mm_add_ps(sumf0, eval_q2_blk(bx[b + 0], y + (b + 0) * 2));
            sumf1 = _mm_add_ps(sumf1, eval_q2_blk(bx[b + 1], y + (b + 1) * 2));
        }
        if (b < nb) {
            sumf0 = _mm_add_ps(sumf0, eval_q2_blk(bx[b], y + b * 2));
        }
        _mm_storeu_ps(s + col, _mm_add_ps(sumf0, sumf1));
    }
#elif WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const int use_vphaddwd = ggml_wukong_ternary_use_vphaddwd();
    const __m128i m03    = _mm_set1_epi8(0x03);
    const __m128i ones8  = _mm_set1_epi8(1);
    const __m128i ones16 = _mm_set1_epi16(1);
    const __m128i sh0    = _mm_setr_epi8(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m128i sh1    = _mm_setr_epi8(4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7);
    const __m128i sh2    = _mm_setr_epi8(8,8,8,8, 9,9,9,9, 10,10,10,10, 11,11,11,11);
    const __m128i sh3    = _mm_setr_epi8(12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15);
    const __m128i sh[4]  = { sh0, sh1, sh2, sh3 };
#if defined(__XOP__)
    const __m128i rotcnt = _mm_setr_epi8(0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6);
    #define UNPACK_2B_X4(rep) _mm_and_si128(_mm_shl_epi8((rep), rotcnt), m03)
#else
    #define UNPACK_2B_X4(rep) \
        _mm_and_si128( \
            _mm_or_si128( \
                _mm_and_si128((rep), _mm_set1_epi32(0x00000003)), \
                _mm_or_si128( \
                    _mm_and_si128(_mm_srli_epi32((rep), 2), _mm_set1_epi32(0x00000300)), \
                    _mm_or_si128( \
                        _mm_and_si128(_mm_srli_epi32((rep), 4), _mm_set1_epi32(0x00030000)), \
                        _mm_and_si128(_mm_srli_epi32((rep), 6), _mm_set1_epi32(0x03000000))))), \
            m03)
#endif

    auto eval_q2_blk = [&](const struct block_q2_0x4 & bx_b, const block_q8_0 * yb_pair) -> __m128 {
        const __m128 d0 = wt_fp16x4_to_fp32(bx_b.d);
        __m128 subf = _mm_setzero_ps();
        for (int sb = 0; sb < 2; ++sb) {
            const block_q8_0 & yb = yb_pair[sb];
            const __m128 d1   = _mm_set1_ps(wt_fp16_to_fp32(yb.d));
            const __m128i qy0 = _mm_loadu_si128((const __m128i *) yb.qs);
            const __m128i qy1 = _mm_loadu_si128((const __m128i *) (yb.qs + 16));
            const __m128i sy  = _mm_add_epi16(_mm_maddubs_epi16(ones8, qy0), _mm_maddubs_epi16(ones8, qy1));
            const __m128i w0  = _mm_loadu_si128((const __m128i *) (bx_b.qs + (sb * 2 + 0) * 16));
            const __m128i w1  = _mm_loadu_si128((const __m128i *) (bx_b.qs + (sb * 2 + 1) * 16));
            __m128i i32_r[4];
            for (int r = 0; r < 4; ++r) {
                const __m128i c0  = UNPACK_2B_X4(_mm_shuffle_epi8(w0, sh[r]));
                const __m128i c1  = UNPACK_2B_X4(_mm_shuffle_epi8(w1, sh[r]));
                const __m128i p   = _mm_add_epi16(_mm_maddubs_epi16(c0, qy0), _mm_maddubs_epi16(c1, qy1));
                const __m128i net = _mm_sub_epi16(p, sy);
                i32_r[r] = wt_reduce8_i16_to_i32(net, ones16, use_vphaddwd);
            }
            const __m128 vf = _mm_cvtepi32_ps(wt_hsum4_epi32(i32_r[0], i32_r[1], i32_r[2], i32_r[3]));
            subf = wt_fmadd_ps(vf, d1, subf);
        }
        return _mm_mul_ps(subf, d0);
    };

    for (int col = 0; col < nc; col += 4) {
        const struct block_q2_0x4 * bx = x + (size_t) (col / 4) * nb;
        __m128 sumf0 = _mm_setzero_ps();
        __m128 sumf1 = _mm_setzero_ps();
        int b = 0;
        for (; b + 1 < nb; b += 2) {
            if (b + 4 < nb) {
                _mm_prefetch((const char *) (bx + b + 4), _MM_HINT_NTA);
            }
            sumf0 = _mm_add_ps(sumf0, eval_q2_blk(bx[b + 0], y + (b + 0) * 2));
            sumf1 = _mm_add_ps(sumf1, eval_q2_blk(bx[b + 1], y + (b + 1) * 2));
        }
        if (b < nb) {
            sumf0 = _mm_add_ps(sumf0, eval_q2_blk(bx[b], y + b * 2));
        }
        _mm_storeu_ps(s + col, _mm_add_ps(sumf0, sumf1));
    }
    #undef UNPACK_2B_X4
#else
    for (int col = 0; col < nc; col += 4) {
        const struct block_q2_0x4 * bx = x + (size_t) (col / 4) * nb;
        float sumf[4] = {};
        for (int b = 0; b < nb; ++b) {
            for (int sb = 0; sb < 2; ++sb) {
                const block_q8_0 & yb = y[b * 2 + sb];
                const float d1 = wt_fp16_to_fp32(yb.d);
                for (int r = 0; r < 4; ++r) {
                    int32_t isum = 0;
                    for (int c = 0; c < 2; ++c) {
                        const uint8_t * qs = &bx[b].qs[(sb * 2 + c) * 16 + r * 4];
                        for (int j = 0; j < 4; ++j) {
                            const uint8_t byte = qs[j];
                            for (int k = 0; k < 4; ++k) {
                                const int w = (int) ((byte >> (2 * k)) & 3u) - 1;
                                isum += w * (int) yb.qs[c * 16 + j * 4 + k];
                            }
                        }
                    }
                    sumf[r] += wt_fp16_to_fp32(bx[b].d[r]) * d1 * (float) isum;
                }
            }
        }
        for (int r = 0; r < 4; ++r) s[col + r] = sumf[r];
    }
#endif
}

void ggml_gemm_q2_0_4x4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int nb = n / QK2_0;
    const struct block_q2_0x4 * x = (const struct block_q2_0x4 *) vx;
    const block_q8_0x4 * y = (const block_q8_0x4 *) vy;

#if WUKONG_TERNARY_AVX2
    const __m256i m03    = _mm256_set1_epi32(0x03030303);
    const __m256i ones8  = _mm256_set1_epi8(1);
#if !WT_HAVE_VNNI_INT8_256 && !WT_HAVE_VNNI_256
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    const __m256i sh_u32[4] = {
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 0,-1,-1,-1,  1,-1,-1,-1,  2,-1,-1,-1,  3,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 4,-1,-1,-1,  5,-1,-1,-1,  6,-1,-1,-1,  7,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 8,-1,-1,-1,  9,-1,-1,-1, 10,-1,-1,-1, 11,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8(12,-1,-1,-1, 13,-1,-1,-1, 14,-1,-1,-1, 15,-1,-1,-1))
    };

    for (int r0 = 0; r0 < nr; r0 += 4) {
        const block_q8_0x4 * ya = y + (size_t) (r0 / 4) * (nb * 2);
        for (int col = 0; col < nc; col += 4) {
            const struct block_q2_0x4 * bx = x + (size_t) (col / 4) * nb;
            __m128 sumf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };

            for (int b = 0; b < nb; ++b) {
                const __m128 d0 = wt_fp16x4_to_fp32(bx[b].d);
                __m128 subf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };

                for (int sb = 0; sb < 2; ++sb) {
                    const block_q8_0x4 & yb = ya[b * 2 + sb];
                    __m256i qy[4];
                    wt_load_q8x4_full_avx2((const uint8_t *) yb.qs, qy);
#if !WT_HAVE_VNNI_INT8_256
                    __m256i sy[4];
                    for (int t = 0; t < 4; ++t) {
#if WT_HAVE_VNNI_256
                        const __m256i sy32 = WT_DPBUSD_256(_mm256_setzero_si256(), ones8, qy[t]);
                        sy[t] = _mm256_sub_epi32(_mm256_setzero_si256(), sy32);
#else
                        sy[t] = _mm256_maddubs_epi16(ones8, qy[t]);
#endif
                    }
#endif

                    const __m256i w01 = _mm256_loadu_si256((const __m256i *) (bx[b].qs + sb * 32));
                    __m256i i32_tr[4][4];
                    for (int r = 0; r < 4; ++r) {
#if WT_HAVE_VNNI_INT8_256
                        const __m256i w_r = _mm256_sub_epi8(wt_q2_unpack_row_avx2(w01, sh_u32[r], m03), ones8);
                        for (int t = 0; t < 4; ++t) {
                            i32_tr[t][r] = WT_DPBSSD_256(_mm256_setzero_si256(), w_r, qy[t]);
                        }
#else
                        const __m256i c_r = wt_q2_unpack_row_avx2(w01, sh_u32[r], m03);
                        for (int t = 0; t < 4; ++t) {
#if WT_HAVE_VNNI_256
                            i32_tr[t][r] = WT_DPBUSD_256(sy[t], c_r, qy[t]);
#else
                            const __m256i p   = _mm256_maddubs_epi16(c_r, qy[t]);
                            const __m256i net = _mm256_sub_epi16(p, sy[t]);
                            i32_tr[t][r] = _mm256_madd_epi16(net, ones16);
#endif
                        }
#endif
                    }
                    __m128 dt_lanes[4];
                    wt_broadcast_ps4(wt_fp16x4_to_fp32(yb.d), dt_lanes);
                    for (int t = 0; t < 4; ++t) {
                        const __m128 vf = _mm_cvtepi32_ps(wt_hsum4_epi32_avx2(i32_tr[t][0], i32_tr[t][1], i32_tr[t][2], i32_tr[t][3]));
                        subf[t] = _mm_fmadd_ps(vf, dt_lanes[t], subf[t]);
                    }
                }
                for (int t = 0; t < 4; ++t) {
                    sumf[t] = _mm_fmadd_ps(subf[t], d0, sumf[t]);
                }
            }
            for (int t = 0; t < 4; ++t) {
                _mm_storeu_ps(s + (size_t) (r0 + t) * bs + col, sumf[t]);
            }
        }
    }
#elif WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const __m128i m03   = _mm_set1_epi8(0x03);
    const __m128i ones8 = _mm_set1_epi8(1);
    const __m128i sh[4] = {
        _mm_setr_epi8(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3),
        _mm_setr_epi8(4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7),
        _mm_setr_epi8(8,8,8,8, 9,9,9,9, 10,10,10,10, 11,11,11,11),
        _mm_setr_epi8(12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15)
    };
#if defined(__XOP__)
    const __m128i rotcnt = _mm_setr_epi8(0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6);
    #define UNPACK_2B_X4_GEMM(rep) _mm_and_si128(_mm_shl_epi8((rep), rotcnt), m03)
#else
    #define UNPACK_2B_X4_GEMM(rep) \
        _mm_and_si128( \
            _mm_or_si128( \
                _mm_and_si128((rep), _mm_set1_epi32(0x00000003)), \
                _mm_or_si128( \
                    _mm_and_si128(_mm_srli_epi32((rep), 2), _mm_set1_epi32(0x00000300)), \
                    _mm_or_si128( \
                        _mm_and_si128(_mm_srli_epi32((rep), 4), _mm_set1_epi32(0x00030000)), \
                        _mm_and_si128(_mm_srli_epi32((rep), 6), _mm_set1_epi32(0x03000000))))), \
            m03)
#endif

    // Transpose 4 consecutive 4-byte chunks of block_q8_0x4 -> 4 activation rows x 16 bytes
    auto load_q8x4_half = [](const uint8_t * qs, __m128i out[4]) {
        const __m128i r0 = _mm_loadu_si128((const __m128i *) (qs +  0));
        const __m128i r1 = _mm_loadu_si128((const __m128i *) (qs + 16));
        const __m128i r2 = _mm_loadu_si128((const __m128i *) (qs + 32));
        const __m128i r3 = _mm_loadu_si128((const __m128i *) (qs + 48));
        const __m128i t0 = _mm_unpacklo_epi32(r0, r1);
        const __m128i t1 = _mm_unpackhi_epi32(r0, r1);
        const __m128i t2 = _mm_unpacklo_epi32(r2, r3);
        const __m128i t3 = _mm_unpackhi_epi32(r2, r3);
        out[0] = _mm_unpacklo_epi64(t0, t2);
        out[1] = _mm_unpackhi_epi64(t0, t2);
        out[2] = _mm_unpacklo_epi64(t1, t3);
        out[3] = _mm_unpackhi_epi64(t1, t3);
    };

    for (int r0 = 0; r0 < nr; r0 += 4) {
        const block_q8_0x4 * ya = y + (size_t) (r0 / 4) * (nb * 2);
        for (int col = 0; col < nc; col += 4) {
            const struct block_q2_0x4 * bx = x + (size_t) (col / 4) * nb;
            __m128 sumf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };

            for (int b = 0; b < nb; ++b) {
                const __m128 d0 = wt_fp16x4_to_fp32(bx[b].d);
                __m128 subf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };

                for (int sb = 0; sb < 2; ++sb) {
                    const block_q8_0x4 & yb = ya[b * 2 + sb];
                    __m128i qy0[4], qy1[4], sy[4];
                    load_q8x4_half((const uint8_t *) yb.qs, qy0);
                    load_q8x4_half((const uint8_t *) yb.qs + 64, qy1);
                    for (int t = 0; t < 4; ++t) {
                        sy[t] = _mm_add_epi16(_mm_maddubs_epi16(ones8, qy0[t]), _mm_maddubs_epi16(ones8, qy1[t]));
                    }

                    const __m128i w0 = _mm_loadu_si128((const __m128i *) (bx[b].qs + (sb * 2 + 0) * 16));
                    const __m128i w1 = _mm_loadu_si128((const __m128i *) (bx[b].qs + (sb * 2 + 1) * 16));

                    __m128i i32_tr[4][4];
                    for (int r = 0; r < 4; ++r) {
                        const __m128i c0 = UNPACK_2B_X4_GEMM(_mm_shuffle_epi8(w0, sh[r]));
                        const __m128i c1 = UNPACK_2B_X4_GEMM(_mm_shuffle_epi8(w1, sh[r]));
                        for (int t = 0; t < 4; ++t) {
                            const __m128i p   = _mm_add_epi16(_mm_maddubs_epi16(c0, qy0[t]), _mm_maddubs_epi16(c1, qy1[t]));
                            const __m128i net = _mm_sub_epi16(p, sy[t]);
                            i32_tr[t][r] = wt_haddd_epi16(net);
                        }
                    }
                    __m128 dt_lanes[4];
                    wt_broadcast_ps4(wt_fp16x4_to_fp32(yb.d), dt_lanes);
                    for (int t = 0; t < 4; ++t) {
                        const __m128 vf = _mm_cvtepi32_ps(wt_hsum4_epi32(i32_tr[t][0], i32_tr[t][1], i32_tr[t][2], i32_tr[t][3]));
                        subf[t] = wt_fmadd_ps(vf, dt_lanes[t], subf[t]);
                    }
                }
                for (int t = 0; t < 4; ++t) {
                    sumf[t] = wt_fmadd_ps(subf[t], d0, sumf[t]);
                }
            }
            for (int t = 0; t < 4; ++t) {
                _mm_storeu_ps(s + (size_t) (r0 + t) * bs + col, sumf[t]);
            }
        }
    }
    #undef UNPACK_2B_X4_GEMM
#else
    for (int r0 = 0; r0 < nr; r0 += 4) {
        const block_q8_0x4 * ya = y + (size_t) (r0 / 4) * (nb * 2);
        for (int col = 0; col < nc; col += 4) {
            const struct block_q2_0x4 * bx = x + (size_t) (col / 4) * nb;
            float sumf[4][4] = {};
            for (int b = 0; b < nb; ++b) {
                for (int sb = 0; sb < 2; ++sb) {
                    const block_q8_0x4 & yb = ya[b * 2 + sb];
                    for (int t = 0; t < 4; ++t) {
                        const float d1 = wt_fp16_to_fp32(yb.d[t]);
                        for (int r = 0; r < 4; ++r) {
                            int32_t isum = 0;
                            for (int c = 0; c < 2; ++c) {
                                const uint8_t * qs = &bx[b].qs[(sb * 2 + c) * 16 + r * 4];
                                for (int j = 0; j < 4; ++j) {
                                    const uint8_t byte = qs[j];
                                    const int qoff = (c * 4 + j) * 16 + t * 4;
                                    for (int k = 0; k < 4; ++k) {
                                        const int w = (int) ((byte >> (2 * k)) & 3u) - 1;
                                        isum += w * (int) yb.qs[qoff + k];
                                    }
                                }
                            }
                            sumf[t][r] += wt_fp16_to_fp32(bx[b].d[r]) * d1 * (float) isum;
                        }
                    }
                }
            }
            for (int t = 0; t < 4; ++t) {
                for (int r = 0; r < 4; ++r) {
                    s[(size_t) (r0 + t) * bs + col + r] = sumf[t][r];
                }
            }
        }
    }
#endif
}

void ggml_gemv_pq2_0_4x4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    GGML_UNUSED(nr);
    GGML_UNUSED(bs);
    const int nb = n / QK_PQ2_0;
    const struct block_pq2_0x4 * x = (const struct block_pq2_0x4 *) vx;
    const block_q8_0 * y = (const block_q8_0 *) vy;

#if WUKONG_TERNARY_AVX2
    const __m256i m03    = _mm256_set1_epi32(0x03030303);
    const __m256i ones8  = _mm256_set1_epi8(1);
#if !WT_HAVE_VNNI_INT8_256 && !WT_HAVE_VNNI_256
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    const __m256i sh_u32[4] = {
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 0,-1,-1,-1,  1,-1,-1,-1,  2,-1,-1,-1,  3,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 4,-1,-1,-1,  5,-1,-1,-1,  6,-1,-1,-1,  7,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 8,-1,-1,-1,  9,-1,-1,-1, 10,-1,-1,-1, 11,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8(12,-1,-1,-1, 13,-1,-1,-1, 14,-1,-1,-1, 15,-1,-1,-1))
    };

    auto eval_pq2_blk = [&](const struct block_pq2_0x4 & bx_b, const block_q8_0 * yb_quad) -> __m128 {
        const __m128 d0 = wt_fp16x4_to_fp32(bx_b.d);
        __m128 subf = _mm_setzero_ps();
        for (int sb = 0; sb < 4; ++sb) {
            const block_q8_0 & yb = yb_quad[sb];
            const __m128  d1  = _mm_set1_ps(wt_fp16_to_fp32(yb.d));
            const __m256i qy  = _mm256_loadu_si256((const __m256i *) yb.qs);
            const __m256i w01 = _mm256_loadu_si256((const __m256i *) (bx_b.qs + sb * 32));
#if WT_HAVE_VNNI_256
            const __m256i sy32     = WT_DPBUSD_256(_mm256_setzero_si256(), ones8, qy);
            const __m256i neg_sy32 = _mm256_sub_epi32(_mm256_setzero_si256(), sy32);
            __m256i i32_r[4];
            for (int r = 0; r < 4; ++r) {
                const __m256i c_r = wt_q2_unpack_row_avx2(w01, sh_u32[r], m03);
                i32_r[r] = WT_DPBUSD_256(neg_sy32, c_r, qy);
            }
#elif WT_HAVE_VNNI_INT8_256
            __m256i i32_r[4];
            for (int r = 0; r < 4; ++r) {
                const __m256i w_r = _mm256_sub_epi8(wt_q2_unpack_row_avx2(w01, sh_u32[r], m03), ones8);
                i32_r[r] = WT_DPBSSD_256(_mm256_setzero_si256(), w_r, qy);
            }
#else
            const __m256i sy16     = _mm256_maddubs_epi16(ones8, qy);
            __m256i i32_r[4];
            for (int r = 0; r < 4; ++r) {
                const __m256i c_r = wt_q2_unpack_row_avx2(w01, sh_u32[r], m03);
                const __m256i p   = _mm256_maddubs_epi16(c_r, qy);
                const __m256i net = _mm256_sub_epi16(p, sy16);
                i32_r[r] = _mm256_madd_epi16(net, ones16);
            }
#endif
            const __m128 vf = _mm_cvtepi32_ps(wt_hsum4_epi32_avx2(i32_r[0], i32_r[1], i32_r[2], i32_r[3]));
            subf = _mm_fmadd_ps(vf, d1, subf);
        }
        return _mm_mul_ps(subf, d0);
    };

    for (int col = 0; col < nc; col += 4) {
        const struct block_pq2_0x4 * bx = x + (size_t) (col / 4) * nb;
        __m128 sumf0 = _mm_setzero_ps();
        __m128 sumf1 = _mm_setzero_ps();
        int b = 0;
        for (; b + 1 < nb; b += 2) {
            if (b + 2 < nb) {
                _mm_prefetch((const char *) (bx + b + 2), _MM_HINT_NTA);
            }
            sumf0 = _mm_add_ps(sumf0, eval_pq2_blk(bx[b + 0], y + (b + 0) * 4));
            sumf1 = _mm_add_ps(sumf1, eval_pq2_blk(bx[b + 1], y + (b + 1) * 4));
        }
        if (b < nb) {
            sumf0 = _mm_add_ps(sumf0, eval_pq2_blk(bx[b], y + b * 4));
        }
        _mm_storeu_ps(s + col, _mm_add_ps(sumf0, sumf1));
    }
#elif WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const int use_vphaddwd = ggml_wukong_ternary_use_vphaddwd();
    const __m128i m03    = _mm_set1_epi8(0x03);
    const __m128i ones8  = _mm_set1_epi8(1);
    const __m128i ones16 = _mm_set1_epi16(1);
    const __m128i sh[4] = {
        _mm_setr_epi8(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3),
        _mm_setr_epi8(4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7),
        _mm_setr_epi8(8,8,8,8, 9,9,9,9, 10,10,10,10, 11,11,11,11),
        _mm_setr_epi8(12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15)
    };
#if defined(__XOP__)
    const __m128i rotcnt = _mm_setr_epi8(0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6);
    #define UNPACK_PQ2_X4(rep) _mm_and_si128(_mm_shl_epi8((rep), rotcnt), m03)
#else
    #define UNPACK_PQ2_X4(rep) \
        _mm_and_si128( \
            _mm_or_si128( \
                _mm_and_si128((rep), _mm_set1_epi32(0x00000003)), \
                _mm_or_si128( \
                    _mm_and_si128(_mm_srli_epi32((rep), 2), _mm_set1_epi32(0x00000300)), \
                    _mm_or_si128( \
                        _mm_and_si128(_mm_srli_epi32((rep), 4), _mm_set1_epi32(0x00030000)), \
                        _mm_and_si128(_mm_srli_epi32((rep), 6), _mm_set1_epi32(0x03000000))))), \
            m03)
#endif

    auto eval_pq2_blk = [&](const struct block_pq2_0x4 & bx_b, const block_q8_0 * yb_quad) -> __m128 {
        const __m128 d0 = wt_fp16x4_to_fp32(bx_b.d);
        __m128 subf = _mm_setzero_ps();
        for (int sb = 0; sb < 4; ++sb) {
            const block_q8_0 & yb = yb_quad[sb];
            const __m128 d1   = _mm_set1_ps(wt_fp16_to_fp32(yb.d));
            const __m128i qy0 = _mm_loadu_si128((const __m128i *) yb.qs);
            const __m128i qy1 = _mm_loadu_si128((const __m128i *) (yb.qs + 16));
            const __m128i sy  = _mm_add_epi16(_mm_maddubs_epi16(ones8, qy0), _mm_maddubs_epi16(ones8, qy1));
            const __m128i w0  = _mm_loadu_si128((const __m128i *) (bx_b.qs + (sb * 2 + 0) * 16));
            const __m128i w1  = _mm_loadu_si128((const __m128i *) (bx_b.qs + (sb * 2 + 1) * 16));
            __m128i i32_r[4];
            for (int r = 0; r < 4; ++r) {
                const __m128i c0  = UNPACK_PQ2_X4(_mm_shuffle_epi8(w0, sh[r]));
                const __m128i c1  = UNPACK_PQ2_X4(_mm_shuffle_epi8(w1, sh[r]));
                const __m128i p   = _mm_add_epi16(_mm_maddubs_epi16(c0, qy0), _mm_maddubs_epi16(c1, qy1));
                const __m128i net = _mm_sub_epi16(p, sy);
                i32_r[r] = wt_reduce8_i16_to_i32(net, ones16, use_vphaddwd);
            }
            const __m128 vf = _mm_cvtepi32_ps(wt_hsum4_epi32(i32_r[0], i32_r[1], i32_r[2], i32_r[3]));
            subf = wt_fmadd_ps(vf, d1, subf);
        }
        return _mm_mul_ps(subf, d0);
    };

    for (int col = 0; col < nc; col += 4) {
        const struct block_pq2_0x4 * bx = x + (size_t) (col / 4) * nb;
        __m128 sumf0 = _mm_setzero_ps();
        __m128 sumf1 = _mm_setzero_ps();
        int b = 0;
        for (; b + 1 < nb; b += 2) {
            if (b + 2 < nb) {
                _mm_prefetch((const char *) (bx + b + 2), _MM_HINT_NTA);
            }
            sumf0 = _mm_add_ps(sumf0, eval_pq2_blk(bx[b + 0], y + (b + 0) * 4));
            sumf1 = _mm_add_ps(sumf1, eval_pq2_blk(bx[b + 1], y + (b + 1) * 4));
        }
        if (b < nb) {
            sumf0 = _mm_add_ps(sumf0, eval_pq2_blk(bx[b], y + b * 4));
        }
        _mm_storeu_ps(s + col, _mm_add_ps(sumf0, sumf1));
    }
    #undef UNPACK_PQ2_X4
#else
    for (int col = 0; col < nc; col += 4) {
        const struct block_pq2_0x4 * bx = x + (size_t) (col / 4) * nb;
        float sumf[4] = {};
        for (int b = 0; b < nb; ++b) {
            for (int sb = 0; sb < 4; ++sb) {
                const block_q8_0 & yb = y[b * 4 + sb];
                const float d1 = wt_fp16_to_fp32(yb.d);
                for (int r = 0; r < 4; ++r) {
                    int32_t isum = 0;
                    for (int c = 0; c < 2; ++c) {
                        const uint8_t * qs = &bx[b].qs[(sb * 2 + c) * 16 + r * 4];
                        for (int j = 0; j < 4; ++j) {
                            const uint8_t byte = qs[j];
                            for (int k = 0; k < 4; ++k) {
                                const int w = (int) ((byte >> (2 * k)) & 3u) - 1;
                                isum += w * (int) yb.qs[c * 16 + j * 4 + k];
                            }
                        }
                    }
                    sumf[r] += wt_fp16_to_fp32(bx[b].d[r]) * d1 * (float) isum;
                }
            }
        }
        for (int r = 0; r < 4; ++r) s[col + r] = sumf[r];
    }
#endif
}

void ggml_gemm_pq2_0_4x4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int nb = n / QK_PQ2_0;
    const struct block_pq2_0x4 * x = (const struct block_pq2_0x4 *) vx;
    const block_q8_0x4 * y = (const block_q8_0x4 *) vy;

#if WUKONG_TERNARY_AVX2
    const __m256i m03    = _mm256_set1_epi32(0x03030303);
    const __m256i ones8  = _mm256_set1_epi8(1);
#if !WT_HAVE_VNNI_INT8_256 && !WT_HAVE_VNNI_256
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    const __m256i sh_u32[4] = {
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 0,-1,-1,-1,  1,-1,-1,-1,  2,-1,-1,-1,  3,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 4,-1,-1,-1,  5,-1,-1,-1,  6,-1,-1,-1,  7,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 8,-1,-1,-1,  9,-1,-1,-1, 10,-1,-1,-1, 11,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8(12,-1,-1,-1, 13,-1,-1,-1, 14,-1,-1,-1, 15,-1,-1,-1))
    };

    for (int r0 = 0; r0 < nr; r0 += 4) {
        const block_q8_0x4 * ya = y + (size_t) (r0 / 4) * (nb * 4);
        for (int col = 0; col < nc; col += 4) {
            const struct block_pq2_0x4 * bx = x + (size_t) (col / 4) * nb;
            __m128 sumf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };

            for (int b = 0; b < nb; ++b) {
                const __m128 d0 = wt_fp16x4_to_fp32(bx[b].d);
                __m128 subf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };

                for (int sb = 0; sb < 4; ++sb) {
                    const block_q8_0x4 & yb = ya[b * 4 + sb];
                    __m256i qy[4];
                    wt_load_q8x4_full_avx2((const uint8_t *) yb.qs, qy);
#if !WT_HAVE_VNNI_INT8_256
                    __m256i sy[4];
                    for (int t = 0; t < 4; ++t) {
#if WT_HAVE_VNNI_256
                        const __m256i sy32 = WT_DPBUSD_256(_mm256_setzero_si256(), ones8, qy[t]);
                        sy[t] = _mm256_sub_epi32(_mm256_setzero_si256(), sy32);
#else
                        sy[t] = _mm256_maddubs_epi16(ones8, qy[t]);
#endif
                    }
#endif

                    const __m256i w01 = _mm256_loadu_si256((const __m256i *) (bx[b].qs + sb * 32));
                    __m256i i32_tr[4][4];
                    for (int r = 0; r < 4; ++r) {
#if WT_HAVE_VNNI_INT8_256
                        const __m256i w_r = _mm256_sub_epi8(wt_q2_unpack_row_avx2(w01, sh_u32[r], m03), ones8);
                        for (int t = 0; t < 4; ++t) {
                            i32_tr[t][r] = WT_DPBSSD_256(_mm256_setzero_si256(), w_r, qy[t]);
                        }
#else
                        const __m256i c_r = wt_q2_unpack_row_avx2(w01, sh_u32[r], m03);
                        for (int t = 0; t < 4; ++t) {
#if WT_HAVE_VNNI_256
                            i32_tr[t][r] = WT_DPBUSD_256(sy[t], c_r, qy[t]);
#else
                            const __m256i p   = _mm256_maddubs_epi16(c_r, qy[t]);
                            const __m256i net = _mm256_sub_epi16(p, sy[t]);
                            i32_tr[t][r] = _mm256_madd_epi16(net, ones16);
#endif
                        }
#endif
                    }
                    __m128 dt_lanes[4];
                    wt_broadcast_ps4(wt_fp16x4_to_fp32(yb.d), dt_lanes);
                    for (int t = 0; t < 4; ++t) {
                        const __m128 vf = _mm_cvtepi32_ps(wt_hsum4_epi32_avx2(i32_tr[t][0], i32_tr[t][1], i32_tr[t][2], i32_tr[t][3]));
                        subf[t] = _mm_fmadd_ps(vf, dt_lanes[t], subf[t]);
                    }
                }
                for (int t = 0; t < 4; ++t) {
                    sumf[t] = _mm_fmadd_ps(subf[t], d0, sumf[t]);
                }
            }
            for (int t = 0; t < 4; ++t) {
                _mm_storeu_ps(s + (size_t) (r0 + t) * bs + col, sumf[t]);
            }
        }
    }
#elif WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const __m128i m03   = _mm_set1_epi8(0x03);
    const __m128i ones8 = _mm_set1_epi8(1);
    const __m128i sh[4] = {
        _mm_setr_epi8(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3),
        _mm_setr_epi8(4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7),
        _mm_setr_epi8(8,8,8,8, 9,9,9,9, 10,10,10,10, 11,11,11,11),
        _mm_setr_epi8(12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15)
    };
#if defined(__XOP__)
    const __m128i rotcnt = _mm_setr_epi8(0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6);
    #define UNPACK_PQ2_X4_GEMM(rep) _mm_and_si128(_mm_shl_epi8((rep), rotcnt), m03)
#else
    #define UNPACK_PQ2_X4_GEMM(rep) \
        _mm_and_si128( \
            _mm_or_si128( \
                _mm_and_si128((rep), _mm_set1_epi32(0x00000003)), \
                _mm_or_si128( \
                    _mm_and_si128(_mm_srli_epi32((rep), 2), _mm_set1_epi32(0x00000300)), \
                    _mm_or_si128( \
                        _mm_and_si128(_mm_srli_epi32((rep), 4), _mm_set1_epi32(0x00030000)), \
                        _mm_and_si128(_mm_srli_epi32((rep), 6), _mm_set1_epi32(0x03000000))))), \
            m03)
#endif

    auto load_q8x4_half = [](const uint8_t * qs, __m128i out[4]) {
        const __m128i r0 = _mm_loadu_si128((const __m128i *) (qs +  0));
        const __m128i r1 = _mm_loadu_si128((const __m128i *) (qs + 16));
        const __m128i r2 = _mm_loadu_si128((const __m128i *) (qs + 32));
        const __m128i r3 = _mm_loadu_si128((const __m128i *) (qs + 48));
        const __m128i t0 = _mm_unpacklo_epi32(r0, r1);
        const __m128i t1 = _mm_unpackhi_epi32(r0, r1);
        const __m128i t2 = _mm_unpacklo_epi32(r2, r3);
        const __m128i t3 = _mm_unpackhi_epi32(r2, r3);
        out[0] = _mm_unpacklo_epi64(t0, t2);
        out[1] = _mm_unpackhi_epi64(t0, t2);
        out[2] = _mm_unpacklo_epi64(t1, t3);
        out[3] = _mm_unpackhi_epi64(t1, t3);
    };

    for (int r0 = 0; r0 < nr; r0 += 4) {
        const block_q8_0x4 * ya = y + (size_t) (r0 / 4) * (nb * 4);
        for (int col = 0; col < nc; col += 4) {
            const struct block_pq2_0x4 * bx = x + (size_t) (col / 4) * nb;
            __m128 sumf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };

            for (int b = 0; b < nb; ++b) {
                const __m128 d0 = wt_fp16x4_to_fp32(bx[b].d);
                __m128 subf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };

                for (int sb = 0; sb < 4; ++sb) {
                    const block_q8_0x4 & yb = ya[b * 4 + sb];
                    __m128i qy0[4], qy1[4], sy[4];
                    load_q8x4_half((const uint8_t *) yb.qs, qy0);
                    load_q8x4_half((const uint8_t *) yb.qs + 64, qy1);
                    for (int t = 0; t < 4; ++t) {
                        sy[t] = _mm_add_epi16(_mm_maddubs_epi16(ones8, qy0[t]), _mm_maddubs_epi16(ones8, qy1[t]));
                    }

                    const __m128i w0 = _mm_loadu_si128((const __m128i *) (bx[b].qs + (sb * 2 + 0) * 16));
                    const __m128i w1 = _mm_loadu_si128((const __m128i *) (bx[b].qs + (sb * 2 + 1) * 16));

                    __m128i i32_tr[4][4];
                    for (int r = 0; r < 4; ++r) {
                        const __m128i c0 = UNPACK_PQ2_X4_GEMM(_mm_shuffle_epi8(w0, sh[r]));
                        const __m128i c1 = UNPACK_PQ2_X4_GEMM(_mm_shuffle_epi8(w1, sh[r]));
                        for (int t = 0; t < 4; ++t) {
                            const __m128i p   = _mm_add_epi16(_mm_maddubs_epi16(c0, qy0[t]), _mm_maddubs_epi16(c1, qy1[t]));
                            const __m128i net = _mm_sub_epi16(p, sy[t]);
                            i32_tr[t][r] = wt_haddd_epi16(net);
                        }
                    }
                    __m128 dt_lanes[4];
                    wt_broadcast_ps4(wt_fp16x4_to_fp32(yb.d), dt_lanes);
                    for (int t = 0; t < 4; ++t) {
                        const __m128 vf = _mm_cvtepi32_ps(wt_hsum4_epi32(i32_tr[t][0], i32_tr[t][1], i32_tr[t][2], i32_tr[t][3]));
                        subf[t] = wt_fmadd_ps(vf, dt_lanes[t], subf[t]);
                    }
                }
                for (int t = 0; t < 4; ++t) {
                    sumf[t] = wt_fmadd_ps(subf[t], d0, sumf[t]);
                }
            }
            for (int t = 0; t < 4; ++t) {
                _mm_storeu_ps(s + (size_t) (r0 + t) * bs + col, sumf[t]);
            }
        }
    }
    #undef UNPACK_PQ2_X4_GEMM
#else
    for (int r0 = 0; r0 < nr; r0 += 4) {
        const block_q8_0x4 * ya = y + (size_t) (r0 / 4) * (nb * 4);
        for (int col = 0; col < nc; col += 4) {
            const struct block_pq2_0x4 * bx = x + (size_t) (col / 4) * nb;
            float sumf[4][4] = {};
            for (int b = 0; b < nb; ++b) {
                for (int sb = 0; sb < 4; ++sb) {
                    const block_q8_0x4 & yb = ya[b * 4 + sb];
                    for (int t = 0; t < 4; ++t) {
                        const float d1 = wt_fp16_to_fp32(yb.d[t]);
                        for (int r = 0; r < 4; ++r) {
                            int32_t isum = 0;
                            for (int c = 0; c < 2; ++c) {
                                const uint8_t * qs = &bx[b].qs[(sb * 2 + c) * 16 + r * 4];
                                for (int j = 0; j < 4; ++j) {
                                    const uint8_t byte = qs[j];
                                    const int qoff = (c * 4 + j) * 16 + t * 4;
                                    for (int k = 0; k < 4; ++k) {
                                        const int w = (int) ((byte >> (2 * k)) & 3u) - 1;
                                        isum += w * (int) yb.qs[qoff + k];
                                    }
                                }
                            }
                            sumf[t][r] += wt_fp16_to_fp32(bx[b].d[r]) * d1 * (float) isum;
                        }
                    }
                }
            }
            for (int t = 0; t < 4; ++t) {
                for (int r = 0; r < 4; ++r) {
                    s[(size_t) (r0 + t) * bs + col + r] = sumf[t][r];
                }
            }
        }
    }
#endif
}

// Strategy A 4x8 (INTER_SIZE=8, NB_COLS=4) A/B ablation kernels for Q2_0 & PQ2_0
#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
static inline __m128i wt_unpack_2b_x4_bytes(__m128i rep, __m128i m03, __m128i rotcnt) {
#if defined(__XOP__)
    return _mm_and_si128(_mm_shl_epi8(rep, rotcnt), m03);
#else
    GGML_UNUSED(rotcnt);
    return _mm_and_si128(
        _mm_or_si128(
            _mm_and_si128(rep, _mm_set1_epi32(0x00000003)),
            _mm_or_si128(
                _mm_and_si128(_mm_srli_epi32(rep, 2), _mm_set1_epi32(0x00000300)),
                _mm_or_si128(
                    _mm_and_si128(_mm_srli_epi32(rep, 4), _mm_set1_epi32(0x00030000)),
                    _mm_and_si128(_mm_srli_epi32(rep, 6), _mm_set1_epi32(0x03000000))))),
        m03);
#endif
}
#endif

void ggml_gemv_q2_0_4x8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    GGML_UNUSED(nr);
    GGML_UNUSED(bs);
    const int nb = n / QK2_0;
    const struct block_q2_0x8 * x = (const struct block_q2_0x8 *) vx;
    const block_q8_0 * y = (const block_q8_0 *) vy;

#if WUKONG_TERNARY_AVX2
    const __m256i m03    = _mm256_set1_epi32(0x03030303);
    const __m256i ones8  = _mm256_set1_epi8(1);
#if !WT_HAVE_VNNI_INT8_256 && !WT_HAVE_VNNI_256
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    const __m256i sh_u32_8 = _mm256_setr_epi8(
        0,-1,-1,-1, 1,-1,-1,-1, 2,-1,-1,-1, 3,-1,-1,-1,
        4,-1,-1,-1, 5,-1,-1,-1, 6,-1,-1,-1, 7,-1,-1,-1);

    auto eval_blk = [&](const struct block_q2_0x8 & bx_b, const block_q8_0 * yb_pair) -> __m128 {
        const __m128 d0 = wt_fp16x4_to_fp32(bx_b.d);
        __m128 subf = _mm_setzero_ps();
        for (int sb = 0; sb < 2; ++sb) {
            const block_q8_0 & yb = yb_pair[sb];
            const __m128  d1 = _mm_set1_ps(wt_fp16_to_fp32(yb.d));
            const __m256i qy = _mm256_loadu_si256((const __m256i *) yb.qs);
#if WT_HAVE_VNNI_256
            const __m256i sy32     = WT_DPBUSD_256(_mm256_setzero_si256(), ones8, qy);
            const __m256i neg_sy32 = _mm256_sub_epi32(_mm256_setzero_si256(), sy32);
#elif !WT_HAVE_VNNI_INT8_256
            const __m256i sy16     = _mm256_maddubs_epi16(ones8, qy);
#endif
            __m256i i32_r[4];
            for (int r = 0; r < 4; ++r) {
                int64_t raw_r = 0;
                std::memcpy(&raw_r, bx_b.qs + sb * 32 + r * 8, 8);
                const __m256i c_r = wt_q2_unpack_row_avx2(_mm256_set1_epi64x(raw_r), sh_u32_8, m03);
#if WT_HAVE_VNNI_256
                i32_r[r] = WT_DPBUSD_256(neg_sy32, c_r, qy);
#elif WT_HAVE_VNNI_INT8_256
                const __m256i w_r = _mm256_sub_epi8(c_r, ones8);
                i32_r[r] = WT_DPBSSD_256(_mm256_setzero_si256(), w_r, qy);
#else
                const __m256i p   = _mm256_maddubs_epi16(c_r, qy);
                const __m256i net = _mm256_sub_epi16(p, sy16);
                i32_r[r] = _mm256_madd_epi16(net, ones16);
#endif
            }
            const __m128 vf = _mm_cvtepi32_ps(wt_hsum4_epi32_avx2(i32_r[0], i32_r[1], i32_r[2], i32_r[3]));
            subf = _mm_fmadd_ps(vf, d1, subf);
        }
        return _mm_mul_ps(subf, d0);
    };

    for (int col = 0; col < nc; col += 4) {
        const struct block_q2_0x8 * bx = x + (size_t) (col / 4) * nb;
        __m128 sumf0 = _mm_setzero_ps();
        __m128 sumf1 = _mm_setzero_ps();
        int b = 0;
        for (; b + 1 < nb; b += 2) {
            if (b + 4 < nb) _mm_prefetch((const char *) (bx + b + 4), _MM_HINT_NTA);
            sumf0 = _mm_add_ps(sumf0, eval_blk(bx[b + 0], y + (b + 0) * 2));
            sumf1 = _mm_add_ps(sumf1, eval_blk(bx[b + 1], y + (b + 1) * 2));
        }
        if (b < nb) sumf0 = _mm_add_ps(sumf0, eval_blk(bx[b], y + b * 2));
        _mm_storeu_ps(s + col, _mm_add_ps(sumf0, sumf1));
    }
#elif WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const int use_vphaddwd = ggml_wukong_ternary_use_vphaddwd();
    const __m128i m03    = _mm_set1_epi8(0x03);
    const __m128i ones8  = _mm_set1_epi8(1);
    const __m128i ones16 = _mm_set1_epi16(1);
    const __m128i sh0    = _mm_setr_epi8(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m128i sh1    = _mm_setr_epi8(4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7);
    const __m128i sh2    = _mm_setr_epi8(8,8,8,8, 9,9,9,9, 10,10,10,10, 11,11,11,11);
    const __m128i sh3    = _mm_setr_epi8(12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15);
    const __m128i rotcnt = _mm_setr_epi8(0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6);

    auto eval_blk = [&](const struct block_q2_0x8 & bx_b, const block_q8_0 * yb_pair) -> __m128 {
        const __m128 d0 = wt_fp16x4_to_fp32(bx_b.d);
        __m128 subf = _mm_setzero_ps();
        for (int sb = 0; sb < 2; ++sb) {
            const block_q8_0 & yb = yb_pair[sb];
            const __m128 d1   = _mm_set1_ps(wt_fp16_to_fp32(yb.d));
            const __m128i qy0 = _mm_loadu_si128((const __m128i *) yb.qs);
            const __m128i qy1 = _mm_loadu_si128((const __m128i *) (yb.qs + 16));
            const __m128i sy  = _mm_add_epi16(_mm_maddubs_epi16(ones8, qy0), _mm_maddubs_epi16(ones8, qy1));
            const __m128i w01 = _mm_loadu_si128((const __m128i *) (bx_b.qs + sb * 32 +  0));
            const __m128i w23 = _mm_loadu_si128((const __m128i *) (bx_b.qs + sb * 32 + 16));
            const __m128i sh_lo[4] = { sh0, sh2, sh0, sh2 };
            const __m128i sh_hi[4] = { sh1, sh3, sh1, sh3 };
            const __m128i ws[4]    = { w01, w01, w23, w23 };
            __m128i i32_r[4];
            for (int r = 0; r < 4; ++r) {
                const __m128i c0  = wt_unpack_2b_x4_bytes(_mm_shuffle_epi8(ws[r], sh_lo[r]), m03, rotcnt);
                const __m128i c1  = wt_unpack_2b_x4_bytes(_mm_shuffle_epi8(ws[r], sh_hi[r]), m03, rotcnt);
                const __m128i p   = _mm_add_epi16(_mm_maddubs_epi16(c0, qy0), _mm_maddubs_epi16(c1, qy1));
                const __m128i net = _mm_sub_epi16(p, sy);
                i32_r[r] = wt_reduce8_i16_to_i32(net, ones16, use_vphaddwd);
            }
            const __m128 vf = _mm_cvtepi32_ps(wt_hsum4_epi32(i32_r[0], i32_r[1], i32_r[2], i32_r[3]));
            subf = wt_fmadd_ps(vf, d1, subf);
        }
        return _mm_mul_ps(subf, d0);
    };

    for (int col = 0; col < nc; col += 4) {
        const struct block_q2_0x8 * bx = x + (size_t) (col / 4) * nb;
        __m128 sumf0 = _mm_setzero_ps();
        __m128 sumf1 = _mm_setzero_ps();
        int b = 0;
        for (; b + 1 < nb; b += 2) {
            if (b + 4 < nb) _mm_prefetch((const char *) (bx + b + 4), _MM_HINT_NTA);
            sumf0 = _mm_add_ps(sumf0, eval_blk(bx[b + 0], y + (b + 0) * 2));
            sumf1 = _mm_add_ps(sumf1, eval_blk(bx[b + 1], y + (b + 1) * 2));
        }
        if (b < nb) sumf0 = _mm_add_ps(sumf0, eval_blk(bx[b], y + b * 2));
        _mm_storeu_ps(s + col, _mm_add_ps(sumf0, sumf1));
    }
#else
    for (int col = 0; col < nc; col += 4) {
        const struct block_q2_0x8 * bx = x + (size_t) (col / 4) * nb;
        float sumf[4] = {};
        for (int b = 0; b < nb; ++b) {
            for (int sb = 0; sb < 2; ++sb) {
                const block_q8_0 & yb = y[b * 2 + sb];
                const float d1 = wt_fp16_to_fp32(yb.d);
                for (int r = 0; r < 4; ++r) {
                    int32_t isum = 0;
                    const uint8_t * qs = &bx[b].qs[sb * 32 + r * 8];
                    for (int j = 0; j < 8; ++j) {
                        for (int k = 0; k < 4; ++k) {
                            isum += ((int) ((qs[j] >> (2 * k)) & 3u) - 1) * (int) yb.qs[j * 4 + k];
                        }
                    }
                    sumf[r] += wt_fp16_to_fp32(bx[b].d[r]) * d1 * (float) isum;
                }
            }
        }
        for (int r = 0; r < 4; ++r) s[col + r] = sumf[r];
    }
#endif
}

void ggml_gemm_q2_0_4x8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int nb = n / QK2_0;
    const struct block_q2_0x8 * x = (const struct block_q2_0x8 *) vx;
    const block_q8_0x4 * y = (const block_q8_0x4 *) vy;

#if WUKONG_TERNARY_AVX2
    const __m256i m03    = _mm256_set1_epi32(0x03030303);
    const __m256i ones8  = _mm256_set1_epi8(1);
#if !WT_HAVE_VNNI_INT8_256 && !WT_HAVE_VNNI_256
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    const __m256i sh_u32_8 = _mm256_setr_epi8(
        0,-1,-1,-1, 1,-1,-1,-1, 2,-1,-1,-1, 3,-1,-1,-1,
        4,-1,-1,-1, 5,-1,-1,-1, 6,-1,-1,-1, 7,-1,-1,-1);

    for (int r0 = 0; r0 < nr; r0 += 4) {
        const block_q8_0x4 * ya = y + (size_t) (r0 / 4) * (nb * 2);
        for (int col = 0; col < nc; col += 4) {
            const struct block_q2_0x8 * bx = x + (size_t) (col / 4) * nb;
            __m128 sumf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
            for (int b = 0; b < nb; ++b) {
                const __m128 d0 = wt_fp16x4_to_fp32(bx[b].d);
                __m128 subf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                for (int sb = 0; sb < 2; ++sb) {
                    const block_q8_0x4 & yb = ya[b * 2 + sb];
                    __m256i qy[4];
                    wt_load_q8x8_full_avx2((const uint8_t *) yb.qs, qy);
#if !WT_HAVE_VNNI_INT8_256
                    __m256i sy[4];
                    for (int t = 0; t < 4; ++t) {
#if WT_HAVE_VNNI_256
                        const __m256i sy32 = WT_DPBUSD_256(_mm256_setzero_si256(), ones8, qy[t]);
                        sy[t] = _mm256_sub_epi32(_mm256_setzero_si256(), sy32);
#else
                        sy[t] = _mm256_maddubs_epi16(ones8, qy[t]);
#endif
                    }
#endif
                    __m256i i32_tr[4][4];
                    for (int r = 0; r < 4; ++r) {
                        int64_t raw_r = 0;
                        std::memcpy(&raw_r, bx[b].qs + sb * 32 + r * 8, 8);
                        const __m256i c_r = wt_q2_unpack_row_avx2(_mm256_set1_epi64x(raw_r), sh_u32_8, m03);
#if WT_HAVE_VNNI_INT8_256
                        const __m256i w_r = _mm256_sub_epi8(c_r, ones8);
                        for (int t = 0; t < 4; ++t) {
                            i32_tr[t][r] = WT_DPBSSD_256(_mm256_setzero_si256(), w_r, qy[t]);
                        }
#else
                        for (int t = 0; t < 4; ++t) {
#if WT_HAVE_VNNI_256
                            i32_tr[t][r] = WT_DPBUSD_256(sy[t], c_r, qy[t]);
#else
                            const __m256i p   = _mm256_maddubs_epi16(c_r, qy[t]);
                            const __m256i net = _mm256_sub_epi16(p, sy[t]);
                            i32_tr[t][r] = _mm256_madd_epi16(net, ones16);
#endif
                        }
#endif
                    }
                    __m128 dt_lanes[4];
                    wt_broadcast_ps4(wt_fp16x4_to_fp32(yb.d), dt_lanes);
                    for (int t = 0; t < 4; ++t) {
                        const __m128 vf = _mm_cvtepi32_ps(wt_hsum4_epi32_avx2(i32_tr[t][0], i32_tr[t][1], i32_tr[t][2], i32_tr[t][3]));
                        subf[t] = _mm_fmadd_ps(vf, dt_lanes[t], subf[t]);
                    }
                }
                for (int t = 0; t < 4; ++t) sumf[t] = _mm_fmadd_ps(subf[t], d0, sumf[t]);
            }
            for (int t = 0; t < 4; ++t) _mm_storeu_ps(s + (size_t) (r0 + t) * bs + col, sumf[t]);
        }
    }
#elif WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const int use_vphaddwd = ggml_wukong_ternary_use_vphaddwd();
    const __m128i m03    = _mm_set1_epi8(0x03);
    const __m128i ones8  = _mm_set1_epi8(1);
    const __m128i ones16 = _mm_set1_epi16(1);
    const __m128i sh0    = _mm_setr_epi8(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m128i sh1    = _mm_setr_epi8(4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7);
    const __m128i sh2    = _mm_setr_epi8(8,8,8,8, 9,9,9,9, 10,10,10,10, 11,11,11,11);
    const __m128i sh3    = _mm_setr_epi8(12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15);
    const __m128i rotcnt = _mm_setr_epi8(0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6);

    auto load_q8x8_half = [](const uint8_t * qs, __m128i out[4]) {
        const __m128i r0 = _mm_loadu_si128((const __m128i *) (qs +  0));
        const __m128i r1 = _mm_loadu_si128((const __m128i *) (qs + 16));
        const __m128i r2 = _mm_loadu_si128((const __m128i *) (qs + 32));
        const __m128i r3 = _mm_loadu_si128((const __m128i *) (qs + 48));
        out[0] = _mm_unpacklo_epi64(r0, r2);
        out[1] = _mm_unpackhi_epi64(r0, r2);
        out[2] = _mm_unpacklo_epi64(r1, r3);
        out[3] = _mm_unpackhi_epi64(r1, r3);
    };

    for (int r0 = 0; r0 < nr; r0 += 4) {
        const block_q8_0x4 * ya = y + (size_t) (r0 / 4) * (nb * 2);
        for (int col = 0; col < nc; col += 4) {
            const struct block_q2_0x8 * bx = x + (size_t) (col / 4) * nb;
            __m128 sumf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
            for (int b = 0; b < nb; ++b) {
                const __m128 d0 = wt_fp16x4_to_fp32(bx[b].d);
                __m128 subf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                for (int sb = 0; sb < 2; ++sb) {
                    const block_q8_0x4 & yb = ya[b * 2 + sb];
                    __m128i qy0[4], qy1[4], sy[4];
                    load_q8x8_half((const uint8_t *) yb.qs, qy0);
                    load_q8x8_half((const uint8_t *) yb.qs + 64, qy1);
                    for (int t = 0; t < 4; ++t) {
                        sy[t] = _mm_add_epi16(_mm_maddubs_epi16(ones8, qy0[t]), _mm_maddubs_epi16(ones8, qy1[t]));
                    }
                    const __m128i w01 = _mm_loadu_si128((const __m128i *) (bx[b].qs + sb * 32 +  0));
                    const __m128i w23 = _mm_loadu_si128((const __m128i *) (bx[b].qs + sb * 32 + 16));
                    const __m128i sh_lo[4] = { sh0, sh2, sh0, sh2 };
                    const __m128i sh_hi[4] = { sh1, sh3, sh1, sh3 };
                    const __m128i ws[4]    = { w01, w01, w23, w23 };
                    __m128i i32_tr[4][4];
                    for (int r = 0; r < 4; ++r) {
                        const __m128i c0 = wt_unpack_2b_x4_bytes(_mm_shuffle_epi8(ws[r], sh_lo[r]), m03, rotcnt);
                        const __m128i c1 = wt_unpack_2b_x4_bytes(_mm_shuffle_epi8(ws[r], sh_hi[r]), m03, rotcnt);
                        for (int t = 0; t < 4; ++t) {
                            const __m128i p   = _mm_add_epi16(_mm_maddubs_epi16(c0, qy0[t]), _mm_maddubs_epi16(c1, qy1[t]));
                            const __m128i net = _mm_sub_epi16(p, sy[t]);
                            i32_tr[t][r] = wt_reduce8_i16_to_i32(net, ones16, use_vphaddwd);
                        }
                    }
                    __m128 dt_lanes[4];
                    wt_broadcast_ps4(wt_fp16x4_to_fp32(yb.d), dt_lanes);
                    for (int t = 0; t < 4; ++t) {
                        const __m128 vf = _mm_cvtepi32_ps(wt_hsum4_epi32(i32_tr[t][0], i32_tr[t][1], i32_tr[t][2], i32_tr[t][3]));
                        subf[t] = wt_fmadd_ps(vf, dt_lanes[t], subf[t]);
                    }
                }
                for (int t = 0; t < 4; ++t) sumf[t] = wt_fmadd_ps(subf[t], d0, sumf[t]);
            }
            for (int t = 0; t < 4; ++t) _mm_storeu_ps(s + (size_t) (r0 + t) * bs + col, sumf[t]);
        }
    }
#else
    for (int r0 = 0; r0 < nr; r0 += 4) {
        const block_q8_0x4 * ya = y + (size_t) (r0 / 4) * (nb * 2);
        for (int col = 0; col < nc; col += 4) {
            const struct block_q2_0x8 * bx = x + (size_t) (col / 4) * nb;
            float sumf[4][4] = {};
            for (int b = 0; b < nb; ++b) {
                for (int sb = 0; sb < 2; ++sb) {
                    const block_q8_0x4 & yb = ya[b * 2 + sb];
                    for (int t = 0; t < 4; ++t) {
                        const float d1 = wt_fp16_to_fp32(yb.d[t]);
                        for (int r = 0; r < 4; ++r) {
                            int32_t isum = 0;
                            const uint8_t * qs = &bx[b].qs[sb * 32 + r * 8];
                            for (int j = 0; j < 8; ++j) {
                                const int qoff = (j / 2) * 32 + t * 8 + (j % 2) * 4;
                                for (int k = 0; k < 4; ++k) {
                                    isum += ((int) ((qs[j] >> (2 * k)) & 3u) - 1) * (int) yb.qs[qoff + k];
                                }
                            }
                            sumf[t][r] += wt_fp16_to_fp32(bx[b].d[r]) * d1 * (float) isum;
                        }
                    }
                }
            }
            for (int t = 0; t < 4; ++t)
                for (int r = 0; r < 4; ++r)
                    s[(size_t) (r0 + t) * bs + col + r] = sumf[t][r];
        }
    }
#endif
}

void ggml_gemv_pq2_0_4x8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    GGML_UNUSED(nr);
    GGML_UNUSED(bs);
    const int nb = n / QK_PQ2_0;
    const struct block_pq2_0x8 * x = (const struct block_pq2_0x8 *) vx;
    const block_q8_0 * y = (const block_q8_0 *) vy;

#if WUKONG_TERNARY_AVX2
    const __m256i m03    = _mm256_set1_epi32(0x03030303);
    const __m256i ones8  = _mm256_set1_epi8(1);
#if !WT_HAVE_VNNI_INT8_256 && !WT_HAVE_VNNI_256
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    const __m256i sh_u32_8 = _mm256_setr_epi8(
        0,-1,-1,-1, 1,-1,-1,-1, 2,-1,-1,-1, 3,-1,-1,-1,
        4,-1,-1,-1, 5,-1,-1,-1, 6,-1,-1,-1, 7,-1,-1,-1);

    auto eval_blk = [&](const struct block_pq2_0x8 & bx_b, const block_q8_0 * yb_quad) -> __m128 {
        const __m128 d0 = wt_fp16x4_to_fp32(bx_b.d);
        __m128 subf = _mm_setzero_ps();
        for (int sb = 0; sb < 4; ++sb) {
            const block_q8_0 & yb = yb_quad[sb];
            const __m128  d1 = _mm_set1_ps(wt_fp16_to_fp32(yb.d));
            const __m256i qy = _mm256_loadu_si256((const __m256i *) yb.qs);
#if WT_HAVE_VNNI_256
            const __m256i sy32     = WT_DPBUSD_256(_mm256_setzero_si256(), ones8, qy);
            const __m256i neg_sy32 = _mm256_sub_epi32(_mm256_setzero_si256(), sy32);
#elif !WT_HAVE_VNNI_INT8_256
            const __m256i sy16     = _mm256_maddubs_epi16(ones8, qy);
#endif
            __m256i i32_r[4];
            for (int r = 0; r < 4; ++r) {
                int64_t raw_r = 0;
                std::memcpy(&raw_r, bx_b.qs + sb * 32 + r * 8, 8);
                const __m256i c_r = wt_q2_unpack_row_avx2(_mm256_set1_epi64x(raw_r), sh_u32_8, m03);
#if WT_HAVE_VNNI_256
                i32_r[r] = WT_DPBUSD_256(neg_sy32, c_r, qy);
#elif WT_HAVE_VNNI_INT8_256
                const __m256i w_r = _mm256_sub_epi8(c_r, ones8);
                i32_r[r] = WT_DPBSSD_256(_mm256_setzero_si256(), w_r, qy);
#else
                const __m256i p   = _mm256_maddubs_epi16(c_r, qy);
                const __m256i net = _mm256_sub_epi16(p, sy16);
                i32_r[r] = _mm256_madd_epi16(net, ones16);
#endif
            }
            const __m128 vf = _mm_cvtepi32_ps(wt_hsum4_epi32_avx2(i32_r[0], i32_r[1], i32_r[2], i32_r[3]));
            subf = _mm_fmadd_ps(vf, d1, subf);
        }
        return _mm_mul_ps(subf, d0);
    };

    for (int col = 0; col < nc; col += 4) {
        const struct block_pq2_0x8 * bx = x + (size_t) (col / 4) * nb;
        __m128 sumf0 = _mm_setzero_ps();
        __m128 sumf1 = _mm_setzero_ps();
        int b = 0;
        for (; b + 1 < nb; b += 2) {
            if (b + 2 < nb) _mm_prefetch((const char *) (bx + b + 2), _MM_HINT_NTA);
            sumf0 = _mm_add_ps(sumf0, eval_blk(bx[b + 0], y + (b + 0) * 4));
            sumf1 = _mm_add_ps(sumf1, eval_blk(bx[b + 1], y + (b + 1) * 4));
        }
        if (b < nb) sumf0 = _mm_add_ps(sumf0, eval_blk(bx[b], y + b * 4));
        _mm_storeu_ps(s + col, _mm_add_ps(sumf0, sumf1));
    }
#elif WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const int use_vphaddwd = ggml_wukong_ternary_use_vphaddwd();
    const __m128i m03    = _mm_set1_epi8(0x03);
    const __m128i ones8  = _mm_set1_epi8(1);
    const __m128i ones16 = _mm_set1_epi16(1);
    const __m128i sh0    = _mm_setr_epi8(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m128i sh1    = _mm_setr_epi8(4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7);
    const __m128i sh2    = _mm_setr_epi8(8,8,8,8, 9,9,9,9, 10,10,10,10, 11,11,11,11);
    const __m128i sh3    = _mm_setr_epi8(12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15);
    const __m128i rotcnt = _mm_setr_epi8(0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6);

    auto eval_blk = [&](const struct block_pq2_0x8 & bx_b, const block_q8_0 * yb_quad) -> __m128 {
        const __m128 d0 = wt_fp16x4_to_fp32(bx_b.d);
        __m128 subf = _mm_setzero_ps();
        for (int sb = 0; sb < 4; ++sb) {
            const block_q8_0 & yb = yb_quad[sb];
            const __m128 d1   = _mm_set1_ps(wt_fp16_to_fp32(yb.d));
            const __m128i qy0 = _mm_loadu_si128((const __m128i *) yb.qs);
            const __m128i qy1 = _mm_loadu_si128((const __m128i *) (yb.qs + 16));
            const __m128i sy  = _mm_add_epi16(_mm_maddubs_epi16(ones8, qy0), _mm_maddubs_epi16(ones8, qy1));
            const __m128i w01 = _mm_loadu_si128((const __m128i *) (bx_b.qs + sb * 32 +  0));
            const __m128i w23 = _mm_loadu_si128((const __m128i *) (bx_b.qs + sb * 32 + 16));
            const __m128i sh_lo[4] = { sh0, sh2, sh0, sh2 };
            const __m128i sh_hi[4] = { sh1, sh3, sh1, sh3 };
            const __m128i ws[4]    = { w01, w01, w23, w23 };
            __m128i i32_r[4];
            for (int r = 0; r < 4; ++r) {
                const __m128i c0  = wt_unpack_2b_x4_bytes(_mm_shuffle_epi8(ws[r], sh_lo[r]), m03, rotcnt);
                const __m128i c1  = wt_unpack_2b_x4_bytes(_mm_shuffle_epi8(ws[r], sh_hi[r]), m03, rotcnt);
                const __m128i p   = _mm_add_epi16(_mm_maddubs_epi16(c0, qy0), _mm_maddubs_epi16(c1, qy1));
                const __m128i net = _mm_sub_epi16(p, sy);
                i32_r[r] = wt_reduce8_i16_to_i32(net, ones16, use_vphaddwd);
            }
            const __m128 vf = _mm_cvtepi32_ps(wt_hsum4_epi32(i32_r[0], i32_r[1], i32_r[2], i32_r[3]));
            subf = wt_fmadd_ps(vf, d1, subf);
        }
        return _mm_mul_ps(subf, d0);
    };

    for (int col = 0; col < nc; col += 4) {
        const struct block_pq2_0x8 * bx = x + (size_t) (col / 4) * nb;
        __m128 sumf0 = _mm_setzero_ps();
        __m128 sumf1 = _mm_setzero_ps();
        int b = 0;
        for (; b + 1 < nb; b += 2) {
            if (b + 2 < nb) _mm_prefetch((const char *) (bx + b + 2), _MM_HINT_NTA);
            sumf0 = _mm_add_ps(sumf0, eval_blk(bx[b + 0], y + (b + 0) * 4));
            sumf1 = _mm_add_ps(sumf1, eval_blk(bx[b + 1], y + (b + 1) * 4));
        }
        if (b < nb) sumf0 = _mm_add_ps(sumf0, eval_blk(bx[b], y + b * 4));
        _mm_storeu_ps(s + col, _mm_add_ps(sumf0, sumf1));
    }
#else
    for (int col = 0; col < nc; col += 4) {
        const struct block_pq2_0x8 * bx = x + (size_t) (col / 4) * nb;
        float sumf[4] = {};
        for (int b = 0; b < nb; ++b) {
            for (int sb = 0; sb < 4; ++sb) {
                const block_q8_0 & yb = y[b * 4 + sb];
                const float d1 = wt_fp16_to_fp32(yb.d);
                for (int r = 0; r < 4; ++r) {
                    int32_t isum = 0;
                    const uint8_t * qs = &bx[b].qs[sb * 32 + r * 8];
                    for (int j = 0; j < 8; ++j) {
                        for (int k = 0; k < 4; ++k) {
                            isum += ((int) ((qs[j] >> (2 * k)) & 3u) - 1) * (int) yb.qs[j * 4 + k];
                        }
                    }
                    sumf[r] += wt_fp16_to_fp32(bx[b].d[r]) * d1 * (float) isum;
                }
            }
        }
        for (int r = 0; r < 4; ++r) s[col + r] = sumf[r];
    }
#endif
}

void ggml_gemm_pq2_0_4x8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int nb = n / QK_PQ2_0;
    const struct block_pq2_0x8 * x = (const struct block_pq2_0x8 *) vx;
    const block_q8_0x4 * y = (const block_q8_0x4 *) vy;

#if WUKONG_TERNARY_AVX2
    const __m256i m03    = _mm256_set1_epi32(0x03030303);
    const __m256i ones8  = _mm256_set1_epi8(1);
#if !WT_HAVE_VNNI_INT8_256 && !WT_HAVE_VNNI_256
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    const __m256i sh_u32_8 = _mm256_setr_epi8(
        0,-1,-1,-1, 1,-1,-1,-1, 2,-1,-1,-1, 3,-1,-1,-1,
        4,-1,-1,-1, 5,-1,-1,-1, 6,-1,-1,-1, 7,-1,-1,-1);

    for (int r0 = 0; r0 < nr; r0 += 4) {
        const block_q8_0x4 * ya = y + (size_t) (r0 / 4) * (nb * 4);
        for (int col = 0; col < nc; col += 4) {
            const struct block_pq2_0x8 * bx = x + (size_t) (col / 4) * nb;
            __m128 sumf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
            for (int b = 0; b < nb; ++b) {
                const __m128 d0 = wt_fp16x4_to_fp32(bx[b].d);
                __m128 subf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                for (int sb = 0; sb < 4; ++sb) {
                    const block_q8_0x4 & yb = ya[b * 4 + sb];
                    __m256i qy[4];
                    wt_load_q8x8_full_avx2((const uint8_t *) yb.qs, qy);
#if !WT_HAVE_VNNI_INT8_256
                    __m256i sy[4];
                    for (int t = 0; t < 4; ++t) {
#if WT_HAVE_VNNI_256
                        const __m256i sy32 = WT_DPBUSD_256(_mm256_setzero_si256(), ones8, qy[t]);
                        sy[t] = _mm256_sub_epi32(_mm256_setzero_si256(), sy32);
#else
                        sy[t] = _mm256_maddubs_epi16(ones8, qy[t]);
#endif
                    }
#endif
                    __m256i i32_tr[4][4];
                    for (int r = 0; r < 4; ++r) {
                        int64_t raw_r = 0;
                        std::memcpy(&raw_r, bx[b].qs + sb * 32 + r * 8, 8);
                        const __m256i c_r = wt_q2_unpack_row_avx2(_mm256_set1_epi64x(raw_r), sh_u32_8, m03);
#if WT_HAVE_VNNI_INT8_256
                        const __m256i w_r = _mm256_sub_epi8(c_r, ones8);
                        for (int t = 0; t < 4; ++t) {
                            i32_tr[t][r] = WT_DPBSSD_256(_mm256_setzero_si256(), w_r, qy[t]);
                        }
#else
                        for (int t = 0; t < 4; ++t) {
#if WT_HAVE_VNNI_256
                            i32_tr[t][r] = WT_DPBUSD_256(sy[t], c_r, qy[t]);
#else
                            const __m256i p   = _mm256_maddubs_epi16(c_r, qy[t]);
                            const __m256i net = _mm256_sub_epi16(p, sy[t]);
                            i32_tr[t][r] = _mm256_madd_epi16(net, ones16);
#endif
                        }
#endif
                    }
                    __m128 dt_lanes[4];
                    wt_broadcast_ps4(wt_fp16x4_to_fp32(yb.d), dt_lanes);
                    for (int t = 0; t < 4; ++t) {
                        const __m128 vf = _mm_cvtepi32_ps(wt_hsum4_epi32_avx2(i32_tr[t][0], i32_tr[t][1], i32_tr[t][2], i32_tr[t][3]));
                        subf[t] = _mm_fmadd_ps(vf, dt_lanes[t], subf[t]);
                    }
                }
                for (int t = 0; t < 4; ++t) sumf[t] = _mm_fmadd_ps(subf[t], d0, sumf[t]);
            }
            for (int t = 0; t < 4; ++t) _mm_storeu_ps(s + (size_t) (r0 + t) * bs + col, sumf[t]);
        }
    }
#elif WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const int use_vphaddwd = ggml_wukong_ternary_use_vphaddwd();
    const __m128i m03    = _mm_set1_epi8(0x03);
    const __m128i ones8  = _mm_set1_epi8(1);
    const __m128i ones16 = _mm_set1_epi16(1);
    const __m128i sh0    = _mm_setr_epi8(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m128i sh1    = _mm_setr_epi8(4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7);
    const __m128i sh2    = _mm_setr_epi8(8,8,8,8, 9,9,9,9, 10,10,10,10, 11,11,11,11);
    const __m128i sh3    = _mm_setr_epi8(12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15);
    const __m128i rotcnt = _mm_setr_epi8(0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6);

    auto load_q8x8_half = [](const uint8_t * qs, __m128i out[4]) {
        const __m128i r0 = _mm_loadu_si128((const __m128i *) (qs +  0));
        const __m128i r1 = _mm_loadu_si128((const __m128i *) (qs + 16));
        const __m128i r2 = _mm_loadu_si128((const __m128i *) (qs + 32));
        const __m128i r3 = _mm_loadu_si128((const __m128i *) (qs + 48));
        out[0] = _mm_unpacklo_epi64(r0, r2);
        out[1] = _mm_unpackhi_epi64(r0, r2);
        out[2] = _mm_unpacklo_epi64(r1, r3);
        out[3] = _mm_unpackhi_epi64(r1, r3);
    };

    for (int r0 = 0; r0 < nr; r0 += 4) {
        const block_q8_0x4 * ya = y + (size_t) (r0 / 4) * (nb * 4);
        for (int col = 0; col < nc; col += 4) {
            const struct block_pq2_0x8 * bx = x + (size_t) (col / 4) * nb;
            __m128 sumf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
            for (int b = 0; b < nb; ++b) {
                const __m128 d0 = wt_fp16x4_to_fp32(bx[b].d);
                __m128 subf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                for (int sb = 0; sb < 4; ++sb) {
                    const block_q8_0x4 & yb = ya[b * 4 + sb];
                    __m128i qy0[4], qy1[4], sy[4];
                    load_q8x8_half((const uint8_t *) yb.qs, qy0);
                    load_q8x8_half((const uint8_t *) yb.qs + 64, qy1);
                    for (int t = 0; t < 4; ++t) {
                        sy[t] = _mm_add_epi16(_mm_maddubs_epi16(ones8, qy0[t]), _mm_maddubs_epi16(ones8, qy1[t]));
                    }
                    const __m128i w01 = _mm_loadu_si128((const __m128i *) (bx[b].qs + sb * 32 +  0));
                    const __m128i w23 = _mm_loadu_si128((const __m128i *) (bx[b].qs + sb * 32 + 16));
                    const __m128i sh_lo[4] = { sh0, sh2, sh0, sh2 };
                    const __m128i sh_hi[4] = { sh1, sh3, sh1, sh3 };
                    const __m128i ws[4]    = { w01, w01, w23, w23 };
                    __m128i i32_tr[4][4];
                    for (int r = 0; r < 4; ++r) {
                        const __m128i c0 = wt_unpack_2b_x4_bytes(_mm_shuffle_epi8(ws[r], sh_lo[r]), m03, rotcnt);
                        const __m128i c1 = wt_unpack_2b_x4_bytes(_mm_shuffle_epi8(ws[r], sh_hi[r]), m03, rotcnt);
                        for (int t = 0; t < 4; ++t) {
                            const __m128i p   = _mm_add_epi16(_mm_maddubs_epi16(c0, qy0[t]), _mm_maddubs_epi16(c1, qy1[t]));
                            const __m128i net = _mm_sub_epi16(p, sy[t]);
                            i32_tr[t][r] = wt_reduce8_i16_to_i32(net, ones16, use_vphaddwd);
                        }
                    }
                    __m128 dt_lanes[4];
                    wt_broadcast_ps4(wt_fp16x4_to_fp32(yb.d), dt_lanes);
                    for (int t = 0; t < 4; ++t) {
                        const __m128 vf = _mm_cvtepi32_ps(wt_hsum4_epi32(i32_tr[t][0], i32_tr[t][1], i32_tr[t][2], i32_tr[t][3]));
                        subf[t] = wt_fmadd_ps(vf, dt_lanes[t], subf[t]);
                    }
                }
                for (int t = 0; t < 4; ++t) sumf[t] = wt_fmadd_ps(subf[t], d0, sumf[t]);
            }
            for (int t = 0; t < 4; ++t) _mm_storeu_ps(s + (size_t) (r0 + t) * bs + col, sumf[t]);
        }
    }
#else
    for (int r0 = 0; r0 < nr; r0 += 4) {
        const block_q8_0x4 * ya = y + (size_t) (r0 / 4) * (nb * 4);
        for (int col = 0; col < nc; col += 4) {
            const struct block_pq2_0x8 * bx = x + (size_t) (col / 4) * nb;
            float sumf[4][4] = {};
            for (int b = 0; b < nb; ++b) {
                for (int sb = 0; sb < 4; ++sb) {
                    const block_q8_0x4 & yb = ya[b * 4 + sb];
                    for (int t = 0; t < 4; ++t) {
                        const float d1 = wt_fp16_to_fp32(yb.d[t]);
                        for (int r = 0; r < 4; ++r) {
                            int32_t isum = 0;
                            const uint8_t * qs = &bx[b].qs[sb * 32 + r * 8];
                            for (int j = 0; j < 8; ++j) {
                                const int qoff = (j / 2) * 32 + t * 8 + (j % 2) * 4;
                                for (int k = 0; k < 4; ++k) {
                                    isum += ((int) ((qs[j] >> (2 * k)) & 3u) - 1) * (int) yb.qs[qoff + k];
                                }
                            }
                            sumf[t][r] += wt_fp16_to_fp32(bx[b].d[r]) * d1 * (float) isum;
                        }
                    }
                }
            }
            for (int t = 0; t < 4; ++t)
                for (int r = 0; r < 4; ++r)
                    s[(size_t) (r0 + t) * bs + col + r] = sumf[t][r];
        }
    }
#endif
}

void ggml_gemv_tq2_0_4x4_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    GGML_UNUSED(nr);
    GGML_UNUSED(bs);
    const int nb = n / QK_K;
    const struct block_tq2_0x4 * x = (const struct block_tq2_0x4 *) vx;
    const block_q8_K * y = (const block_q8_K *) vy;

#if WUKONG_TERNARY_AVX2
    const __m256i m03   = _mm256_set1_epi32(0x03030303);
#if !WT_HAVE_VNNI_256 && WT_HAVE_VNNI_INT8_256
    const __m256i ones8 = _mm256_set1_epi8(1);
#elif !WT_HAVE_VNNI_256 && !WT_HAVE_VNNI_INT8_256
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    for (int col = 0; col < nc; col += 4) {
        const struct block_tq2_0x4 * bx = x + (size_t) (col / 4) * nb;
        __m128 sumf = _mm_setzero_ps();

        for (int b = 0; b < nb; ++b) {
            const block_q8_K & yb = y[b];
            const __m128 d0 = wt_fp16x4_to_fp32(bx[b].d);
            const __m128 d1 = _mm_set1_ps(yb.d);

#if WT_HAVE_VNNI_256 || !WT_HAVE_VNNI_INT8_256
            const __m128i bs0 = _mm_loadu_si128((const __m128i *) yb.bsums);
            const __m128i bs1 = _mm_loadu_si128((const __m128i *) (yb.bsums + 8));
            const int32_t ysum_scalar = wt_hsum_epi32(wt_haddd_epi16(_mm_add_epi16(bs0, bs1)));
#endif

#if WT_HAVE_VNNI_256 || WT_HAVE_VNNI_INT8_256
            __m256i acc32[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
#else
            __m256i acc16[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
#endif
            for (int half = 0; half < 2; ++half) {
                const __m256i qy0 = _mm256_loadu_si256((const __m256i *) (yb.qs + half * 128 +  0));
                const __m256i qy1 = _mm256_loadu_si256((const __m256i *) (yb.qs + half * 128 + 32));
                const __m256i qy2 = _mm256_loadu_si256((const __m256i *) (yb.qs + half * 128 + 64));
                const __m256i qy3 = _mm256_loadu_si256((const __m256i *) (yb.qs + half * 128 + 96));
                const int c0_idx = half * 2 + 0;
                const int c1_idx = half * 2 + 1;
                for (int r = 0; r < 4; ++r) {
                    const __m128i w_lo = _mm_loadu_si128((const __m128i *) (bx[b].qs + c0_idx * 64 + r * 16));
                    const __m128i w_hi = _mm_loadu_si128((const __m128i *) (bx[b].qs + c1_idx * 64 + r * 16));
                    const __m256i q01  = _mm256_inserti128_si256(_mm256_castsi128_si256(w_lo), w_hi, 1);
                    const __m256i c0   = _mm256_and_si256(q01, m03);
                    const __m256i c1   = _mm256_and_si256(_mm256_srli_epi16(q01, 2), m03);
                    const __m256i c2   = _mm256_and_si256(_mm256_srli_epi16(q01, 4), m03);
                    const __m256i c3   = _mm256_and_si256(_mm256_srli_epi16(q01, 6), m03);
#if WT_HAVE_VNNI_256
                    acc32[r] = WT_DPBUSD_256(acc32[r], c0, qy0);
                    acc32[r] = WT_DPBUSD_256(acc32[r], c1, qy1);
                    acc32[r] = WT_DPBUSD_256(acc32[r], c2, qy2);
                    acc32[r] = WT_DPBUSD_256(acc32[r], c3, qy3);
#elif WT_HAVE_VNNI_INT8_256
                    acc32[r] = WT_DPBSSD_256(acc32[r], _mm256_sub_epi8(c0, ones8), qy0);
                    acc32[r] = WT_DPBSSD_256(acc32[r], _mm256_sub_epi8(c1, ones8), qy1);
                    acc32[r] = WT_DPBSSD_256(acc32[r], _mm256_sub_epi8(c2, ones8), qy2);
                    acc32[r] = WT_DPBSSD_256(acc32[r], _mm256_sub_epi8(c3, ones8), qy3);
#else
                    const __m256i p0 = _mm256_add_epi16(_mm256_maddubs_epi16(c0, qy0), _mm256_maddubs_epi16(c1, qy1));
                    const __m256i p1 = _mm256_add_epi16(_mm256_maddubs_epi16(c2, qy2), _mm256_maddubs_epi16(c3, qy3));
                    acc16[r] = _mm256_add_epi16(acc16[r], _mm256_add_epi16(p0, p1));
#endif
                }
            }
#if WT_HAVE_VNNI_256
            const __m128i sum4 = _mm_sub_epi32(wt_hsum4_epi32_avx2(acc32[0], acc32[1], acc32[2], acc32[3]), _mm_set1_epi32(ysum_scalar));
#elif WT_HAVE_VNNI_INT8_256
            const __m128i sum4 = wt_hsum4_epi32_avx2(acc32[0], acc32[1], acc32[2], acc32[3]);
#else
            const __m128i sum4 = _mm_sub_epi32(
                wt_hsum4_epi32_avx2(
                    _mm256_madd_epi16(acc16[0], ones16),
                    _mm256_madd_epi16(acc16[1], ones16),
                    _mm256_madd_epi16(acc16[2], ones16),
                    _mm256_madd_epi16(acc16[3], ones16)),
                _mm_set1_epi32(ysum_scalar));
#endif
            sumf = _mm_fmadd_ps(_mm_mul_ps(d0, d1), _mm_cvtepi32_ps(sum4), sumf);
        }
        _mm_storeu_ps(s + col, sumf);
    }
#elif WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const __m128i m03 = _mm_set1_epi8(0x03);
    for (int col = 0; col < nc; col += 4) {
        const struct block_tq2_0x4 * bx = x + (size_t) (col / 4) * nb;
        __m128 sumf = _mm_setzero_ps();

        for (int b = 0; b < nb; ++b) {
            const block_q8_K & yb = y[b];
            const __m128 d0 = wt_fp16x4_to_fp32(bx[b].d);
            const __m128 d1 = _mm_set1_ps(yb.d);

            // Preload Q8_K bsums sum across 16 blocks -> int16[8]
            const __m128i bs0 = _mm_loadu_si128((const __m128i *) yb.bsums);
            const __m128i bs1 = _mm_loadu_si128((const __m128i *) (yb.bsums + 8));
            const __m128i bsum_tot = _mm_add_epi16(bs0, bs1);
            const int32_t ysum_scalar = wt_hsum_epi32(wt_haddd_epi16(bsum_tot));

            __m128i acc16[4] = { _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128() };
            for (int c = 0; c < 4; ++c) {
                const int half_j = c / 2;
                const int seg    = c % 2;
                const int y_base = half_j * 128 + seg * 16;
                const __m128i qy0 = _mm_loadu_si128((const __m128i *) (yb.qs + y_base +  0));
                const __m128i qy1 = _mm_loadu_si128((const __m128i *) (yb.qs + y_base + 32));
                const __m128i qy2 = _mm_loadu_si128((const __m128i *) (yb.qs + y_base + 64));
                const __m128i qy3 = _mm_loadu_si128((const __m128i *) (yb.qs + y_base + 96));

                for (int r = 0; r < 4; ++r) {
                    const __m128i w = _mm_loadu_si128((const __m128i *) (bx[b].qs + c * 64 + r * 16));
                    const __m128i c0 = _mm_and_si128(w, m03);
                    const __m128i c1 = _mm_and_si128(_mm_srli_epi16(w, 2), m03);
                    const __m128i c2 = _mm_and_si128(_mm_srli_epi16(w, 4), m03);
                    const __m128i c3 = wt_shr_u8_const(w, 6);
                    const __m128i p0 = _mm_add_epi16(_mm_maddubs_epi16(c0, qy0), _mm_maddubs_epi16(c1, qy1));
                    const __m128i p1 = _mm_add_epi16(_mm_maddubs_epi16(c2, qy2), _mm_maddubs_epi16(c3, qy3));
                    acc16[r] = _mm_add_epi16(acc16[r], _mm_add_epi16(p0, p1));
                }
            }
            __m128i i32_r[4];
            for (int r = 0; r < 4; ++r) {
                i32_r[r] = wt_haddd_epi16(acc16[r]);
            }
            const __m128i ysum4 = _mm_set1_epi32(ysum_scalar);
            const __m128 vf = _mm_cvtepi32_ps(_mm_sub_epi32(wt_hsum4_epi32(i32_r[0], i32_r[1], i32_r[2], i32_r[3]), ysum4));
            sumf = wt_fmadd_ps(_mm_mul_ps(d0, d1), vf, sumf);
        }
        _mm_storeu_ps(s + col, sumf);
    }
#else
    for (int col = 0; col < nc; col += 4) {
        const struct block_tq2_0x4 * bx = x + (size_t) (col / 4) * nb;
        float sumf[4] = {};
        for (int b = 0; b < nb; ++b) {
            const block_q8_K & yb = y[b];
            for (int r = 0; r < 4; ++r) {
                int32_t isum = 0;
                for (int c = 0; c < 4; ++c) {
                    const int half_j = c / 2;
                    const int seg    = c % 2;
                    const uint8_t * qs = &bx[b].qs[c * 64 + r * 16];
                    for (int l = 0; l < 4; ++l) {
                        for (int m = 0; m < 16; ++m) {
                            const int w = (int) ((qs[m] >> (2 * l)) & 3u) - 1;
                            isum += w * (int) yb.qs[half_j * 128 + l * 32 + seg * 16 + m];
                        }
                    }
                }
                sumf[r] += wt_fp16_to_fp32(bx[b].d[r]) * yb.d * (float) isum;
            }
        }
        for (int r = 0; r < 4; ++r) s[col + r] = sumf[r];
    }
#endif
}

void ggml_gemm_tq2_0_4x4_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int nb = n / QK_K;
    const struct block_tq2_0x4 * x = (const struct block_tq2_0x4 *) vx;
    const block_q8_Kx4 * y = (const block_q8_Kx4 *) vy;

#if WUKONG_TERNARY_AVX2
    const __m256i m03   = _mm256_set1_epi32(0x03030303);
#if WT_HAVE_VNNI_INT8_256
    const __m256i ones8 = _mm256_set1_epi8(1);
#elif !WT_HAVE_VNNI_256
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    for (int r0 = 0; r0 < nr; r0 += 4) {
        const block_q8_Kx4 * ya = y + (size_t) (r0 / 4) * nb;
        for (int col = 0; col < nc; col += 4) {
            const struct block_tq2_0x4 * bx = x + (size_t) (col / 4) * nb;
            __m128 sumf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };

            for (int b = 0; b < nb; ++b) {
                const block_q8_Kx4 & yb = ya[b];
                __m256i qy[8][4];
                for (int g = 0; g < 8; ++g) {
                    wt_load_q8x4_full_avx2((const uint8_t *) yb.qs + g * 128, qy[g]);
                }
#if !WT_HAVE_VNNI_INT8_256
                int32_t ysum[4];
                for (int t = 0; t < 4; ++t) {
                    int32_t ys = 0;
                    for (int g = 0; g < 16; ++g) {
                        ys += yb.bsums[(g / 4) * 16 + t * 4 + (g % 4)];
                    }
                    ysum[t] = ys;
                }
#endif
#if WT_HAVE_VNNI_INT8_256 || WT_HAVE_VNNI_256
                __m256i acc32[4][4] = {};
#else
                __m256i acc16[4][4] = {};
#endif
                for (int half = 0; half < 2; ++half) {
                    const int c0_idx = half * 2 + 0;
                    const int c1_idx = half * 2 + 1;
                    const int g_base = half * 4;
                    for (int r = 0; r < 4; ++r) {
                        const __m128i w_lo = _mm_loadu_si128((const __m128i *) (bx[b].qs + c0_idx * 64 + r * 16));
                        const __m128i w_hi = _mm_loadu_si128((const __m128i *) (bx[b].qs + c1_idx * 64 + r * 16));
                        const __m256i q01  = _mm256_inserti128_si256(_mm256_castsi128_si256(w_lo), w_hi, 1);
                        const __m256i c0   = _mm256_and_si256(q01, m03);
                        const __m256i c1   = _mm256_and_si256(_mm256_srli_epi16(q01, 2), m03);
                        const __m256i c2   = _mm256_and_si256(_mm256_srli_epi16(q01, 4), m03);
                        const __m256i c3   = _mm256_and_si256(_mm256_srli_epi16(q01, 6), m03);
#if WT_HAVE_VNNI_INT8_256
                        const __m256i w0 = _mm256_sub_epi8(c0, ones8);
                        const __m256i w1 = _mm256_sub_epi8(c1, ones8);
                        const __m256i w2 = _mm256_sub_epi8(c2, ones8);
                        const __m256i w3 = _mm256_sub_epi8(c3, ones8);
                        for (int t = 0; t < 4; ++t) {
                            acc32[t][r] = WT_DPBSSD_256(acc32[t][r], w0, qy[g_base + 0][t]);
                            acc32[t][r] = WT_DPBSSD_256(acc32[t][r], w1, qy[g_base + 1][t]);
                            acc32[t][r] = WT_DPBSSD_256(acc32[t][r], w2, qy[g_base + 2][t]);
                            acc32[t][r] = WT_DPBSSD_256(acc32[t][r], w3, qy[g_base + 3][t]);
                        }
#elif WT_HAVE_VNNI_256
                        for (int t = 0; t < 4; ++t) {
                            acc32[t][r] = WT_DPBUSD_256(acc32[t][r], c0, qy[g_base + 0][t]);
                            acc32[t][r] = WT_DPBUSD_256(acc32[t][r], c1, qy[g_base + 1][t]);
                            acc32[t][r] = WT_DPBUSD_256(acc32[t][r], c2, qy[g_base + 2][t]);
                            acc32[t][r] = WT_DPBUSD_256(acc32[t][r], c3, qy[g_base + 3][t]);
                        }
#else
                        for (int t = 0; t < 4; ++t) {
                            const __m256i p0 = _mm256_add_epi16(_mm256_maddubs_epi16(c0, qy[g_base + 0][t]), _mm256_maddubs_epi16(c1, qy[g_base + 1][t]));
                            const __m256i p1 = _mm256_add_epi16(_mm256_maddubs_epi16(c2, qy[g_base + 2][t]), _mm256_maddubs_epi16(c3, qy[g_base + 3][t]));
                            acc16[t][r] = _mm256_add_epi16(acc16[t][r], _mm256_add_epi16(p0, p1));
                        }
#endif
                    }
                }
                const __m128 d0 = wt_fp16x4_to_fp32(bx[b].d);
                for (int t = 0; t < 4; ++t) {
#if WT_HAVE_VNNI_INT8_256
                    const __m128i sum4 = wt_hsum4_epi32_avx2(acc32[t][0], acc32[t][1], acc32[t][2], acc32[t][3]);
#elif WT_HAVE_VNNI_256
                    const __m128i sum4 = _mm_sub_epi32(wt_hsum4_epi32_avx2(acc32[t][0], acc32[t][1], acc32[t][2], acc32[t][3]), _mm_set1_epi32(ysum[t]));
#else
                    const __m128i sum4 = _mm_sub_epi32(
                        wt_hsum4_epi32_avx2(
                            _mm256_madd_epi16(acc16[t][0], ones16),
                            _mm256_madd_epi16(acc16[t][1], ones16),
                            _mm256_madd_epi16(acc16[t][2], ones16),
                            _mm256_madd_epi16(acc16[t][3], ones16)),
                        _mm_set1_epi32(ysum[t]));
#endif
                    const __m128 dt = _mm_mul_ps(d0, _mm_set1_ps(yb.d[t]));
                    sumf[t] = _mm_fmadd_ps(dt, _mm_cvtepi32_ps(sum4), sumf[t]);
                }
            }
            for (int t = 0; t < 4; ++t) {
                _mm_storeu_ps(s + (size_t) (r0 + t) * bs + col, sumf[t]);
            }
        }
    }
#else
    // Transpose 4x4 byte-chunks from block_q8_Kx4 (which stores 4-byte chunks per row)
    for (int r0 = 0; r0 < nr; r0 += 4) {
        const block_q8_Kx4 * ya = y + (size_t) (r0 / 4) * nb;
        for (int col = 0; col < nc; col += 4) {
            const struct block_tq2_0x4 * bx = x + (size_t) (col / 4) * nb;
            float sumf[4][4] = {};

            for (int b = 0; b < nb; ++b) {
                const block_q8_Kx4 & yb = ya[b];
                // Unpack 4 rows' Q8_K qs into contiguous 256-byte buffers once per superblock (reused across 4 weight rows)
                int8_t act4[4][QK_K];
                for (int j = 0; j < QK_K; ++j) {
                    const int row_id  = j % 4;
                    const int src_off = (j / 4) * 4;
                    std::memcpy(&act4[row_id][src_off], &yb.qs[j * 4], 4);
                }

#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
                const __m128i m03 = _mm_set1_epi8(0x03);
                int32_t ysum[4];
                for (int t = 0; t < 4; ++t) {
                    int32_t ys = 0;
                    for (int g = 0; g < 16; ++g) {
                        ys += yb.bsums[(g / 4) * 16 + t * 4 + (g % 4)];
                    }
                    ysum[t] = ys;
                }
                __m128i acc16[4][4];
                for (int t = 0; t < 4; ++t) {
                    for (int r = 0; r < 4; ++r) {
                        acc16[t][r] = _mm_setzero_si128();
                    }
                }
                for (int c = 0; c < 4; ++c) {
                    const int half_j = c / 2;
                    const int seg    = c % 2;
                    const int y_base = half_j * 128 + seg * 16;
                    for (int r = 0; r < 4; ++r) {
                        const __m128i w = _mm_loadu_si128((const __m128i *) (bx[b].qs + c * 64 + r * 16));
                        const __m128i c0 = _mm_and_si128(w, m03);
                        const __m128i c1 = _mm_and_si128(_mm_srli_epi16(w, 2), m03);
                        const __m128i c2 = _mm_and_si128(_mm_srli_epi16(w, 4), m03);
                        const __m128i c3 = wt_shr_u8_const(w, 6);
                        for (int t = 0; t < 4; ++t) {
                            const __m128i qy0 = _mm_loadu_si128((const __m128i *) (act4[t] + y_base +  0));
                            const __m128i qy1 = _mm_loadu_si128((const __m128i *) (act4[t] + y_base + 32));
                            const __m128i qy2 = _mm_loadu_si128((const __m128i *) (act4[t] + y_base + 64));
                            const __m128i qy3 = _mm_loadu_si128((const __m128i *) (act4[t] + y_base + 96));
                            const __m128i p0  = _mm_add_epi16(_mm_maddubs_epi16(c0, qy0), _mm_maddubs_epi16(c1, qy1));
                            const __m128i p1  = _mm_add_epi16(_mm_maddubs_epi16(c2, qy2), _mm_maddubs_epi16(c3, qy3));
                            acc16[t][r] = _mm_add_epi16(acc16[t][r], _mm_add_epi16(p0, p1));
                        }
                    }
                }
                const __m128 d0 = wt_fp16x4_to_fp32(bx[b].d);
                for (int t = 0; t < 4; ++t) {
                    const __m128i ysum4 = _mm_set1_epi32(ysum[t]);
                    const __m128i sum4 = _mm_sub_epi32(
                        wt_hsum4_epi32(
                            wt_haddd_epi16(acc16[t][0]),
                            wt_haddd_epi16(acc16[t][1]),
                            wt_haddd_epi16(acc16[t][2]),
                            wt_haddd_epi16(acc16[t][3])),
                        ysum4);
                    const __m128 vf = _mm_cvtepi32_ps(sum4);
                    const __m128 dt = _mm_mul_ps(d0, _mm_set1_ps(yb.d[t]));
                    const __m128 prev = _mm_loadu_ps(sumf[t]);
                    _mm_storeu_ps(sumf[t], wt_fmadd_ps(dt, vf, prev));
                }
#else
                for (int t = 0; t < 4; ++t) {
                    for (int r = 0; r < 4; ++r) {
                        int32_t isum = 0;
                        for (int c = 0; c < 4; ++c) {
                            const int half_j = c / 2;
                            const int seg    = c % 2;
                            const uint8_t * qs = &bx[b].qs[c * 64 + r * 16];
                            for (int l = 0; l < 4; ++l) {
                                for (int m = 0; m < 16; ++m) {
                                    const int w = (int) ((qs[m] >> (2 * l)) & 3u) - 1;
                                    isum += w * (int) act4[t][half_j * 128 + l * 32 + seg * 16 + m];
                                }
                            }
                        }
                        sumf[t][r] += wt_fp16_to_fp32(bx[b].d[r]) * yb.d[t] * (float) isum;
                    }
                }
#endif
            }
            for (int t = 0; t < 4; ++t) {
                for (int r = 0; r < 4; ++r) {
                    s[(size_t) (r0 + t) * bs + col + r] = sumf[t][r];
                }
            }
        }
    }
#endif
}

// ============================================================================
// Strategy B: Direct Base-3 (avg_epu8 + XOP VPSHLB) Helpers & 4x4 GEMV / GEMM
// ============================================================================

#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))

// Decode 16 packed base-3 bytes -> 5 x 16-byte vectors t[0..4] in {0, 1, 2} (zero stack buffers).
static inline void wt_decode_16x5_trits(__m128i q0, __m128i t[5]) {
    const __m128i m1  = _mm_set1_epi8(1);
    const __m128i m03 = _mm_set1_epi8(0x03);
    const __m128i z   = _mm_setzero_si128();

    const __m128i q1 = _mm_add_epi8(_mm_add_epi8(q0, q0), q0);
    const __m128i q2 = _mm_add_epi8(wt_shl_u8_const(q0, 3), q0);
    const __m128i q3 = _mm_add_epi8(wt_shl_u8_const(q1, 3), q1);
    const __m128i q4 = _mm_add_epi8(wt_shl_u8_const(q2, 3), q2);

    const __m128i qv[5] = { q0, q1, q2, q3, q4 };
    for (int n = 0; n < 5; ++n) {
        const __m128i qm = _mm_subs_epu8(qv[n], m1);
        const __m128i a  = _mm_avg_epu8(qm, _mm_avg_epu8(qm, z));
        t[n] = _mm_and_si128(_mm_srli_epi16(a, 6), m03);
    }
}

// Decode 8 bytes qs1 + 2 bytes qh -> 8 x 16-byte vectors aligned to Q8_0[2..3] halves.
static inline void wt_decode_ptq1_tail(const uint8_t * qs1_8, const uint8_t * qh_2,
                                       __m128i * w80_95, __m128i * w96_111, __m128i * w112_127) {
    // Pack [qs1[0..7], qh[0..1], 0..0] into 16 bytes
    uint8_t buf[16] = {};
    std::memcpy(buf, qs1_8, 8);
    buf[8] = qh_2[0];
    buf[9] = qh_2[1];
    __m128i u[5];
    wt_decode_16x5_trits(_mm_loadu_si128((const __m128i *) buf), u);

    *w80_95  = _mm_unpacklo_epi64(u[0], u[1]);
    *w96_111 = _mm_unpacklo_epi64(u[2], u[3]);

    // Extract bytes 8..9 from u[0..3] -> 8 contiguous bytes [e120..e127]
    const __m128i h0  = _mm_srli_si128(u[0], 8);
    const __m128i h1  = _mm_srli_si128(u[1], 8);
    const __m128i h2  = _mm_srli_si128(u[2], 8);
    const __m128i h3  = _mm_srli_si128(u[3], 8);
    const __m128i p01 = _mm_unpacklo_epi16(h0, h1);
    const __m128i p23 = _mm_unpacklo_epi16(h2, h3);
    const __m128i qh8 = _mm_unpacklo_epi32(p01, p23);
    *w112_127 = _mm_unpacklo_epi64(u[4], qh8);
}

#endif // WUKONG_TERNARY_X86 && (__SSSE3__ || __AVX__ || __XOP__)

void ggml_gemv_ptq1_0_4x4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    GGML_UNUSED(nr);
    GGML_UNUSED(bs);
    const int nb = n / QK_PTQ1_0;
    const struct block_ptq1_0x4 * x = (const struct block_ptq1_0x4 *) vx;
    const block_q8_0 * y = (const block_q8_0 *) vy;

#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const __m128i ones8 = _mm_set1_epi8(1);

    for (int col = 0; col < nc; col += 4) {
        const struct block_ptq1_0x4 * bx = x + (size_t) (col / 4) * nb;
        __m128 sumf = _mm_setzero_ps();

        for (int b = 0; b < nb; ++b) {
            const __m128 d0 = wt_fp16x4_to_fp32(bx[b].d);

            // Load 4 Q8_0 activation blocks once and reuse across all 4 rows
            __m128i qy[8], sy[4];
            float d1[4];
            for (int sb = 0; sb < 4; ++sb) {
                const block_q8_0 & yb = y[b * 4 + sb];
                d1[sb]      = wt_fp16_to_fp32(yb.d);
                qy[sb * 2]  = _mm_loadu_si128((const __m128i *) yb.qs);
                qy[sb * 2 + 1] = _mm_loadu_si128((const __m128i *) (yb.qs + 16));
                sy[sb]      = _mm_add_epi16(_mm_maddubs_epi16(ones8, qy[sb * 2]),
                                            _mm_maddubs_epi16(ones8, qy[sb * 2 + 1]));
            }

            __m128 subf = _mm_setzero_ps();
            __m128i i32_sr[4][4]; // [sb][row]
            for (int r = 0; r < 4; ++r) {
                __m128i t[5];
                wt_decode_16x5_trits(_mm_loadu_si128((const __m128i *) (bx[b].qs0 + r * 16)), t);
                __m128i w80_95, w96_111, w112_127;
                wt_decode_ptq1_tail(bx[b].qs1 + r * 8, bx[b].qh + r * 2, &w80_95, &w96_111, &w112_127);

                const __m128i p0 = _mm_add_epi16(_mm_maddubs_epi16(t[0], qy[0]), _mm_maddubs_epi16(t[1], qy[1]));
                const __m128i p1 = _mm_add_epi16(_mm_maddubs_epi16(t[2], qy[2]), _mm_maddubs_epi16(t[3], qy[3]));
                const __m128i p2 = _mm_add_epi16(_mm_maddubs_epi16(t[4], qy[4]), _mm_maddubs_epi16(w80_95, qy[5]));
                const __m128i p3 = _mm_add_epi16(_mm_maddubs_epi16(w96_111, qy[6]), _mm_maddubs_epi16(w112_127, qy[7]));

                i32_sr[0][r] = wt_haddd_epi16(_mm_sub_epi16(p0, sy[0]));
                i32_sr[1][r] = wt_haddd_epi16(_mm_sub_epi16(p1, sy[1]));
                i32_sr[2][r] = wt_haddd_epi16(_mm_sub_epi16(p2, sy[2]));
                i32_sr[3][r] = wt_haddd_epi16(_mm_sub_epi16(p3, sy[3]));
            }
            for (int sb = 0; sb < 4; ++sb) {
                const __m128 vf = _mm_cvtepi32_ps(wt_hsum4_epi32(i32_sr[sb][0], i32_sr[sb][1], i32_sr[sb][2], i32_sr[sb][3]));
                subf = wt_fmadd_ps(vf, _mm_set1_ps(d1[sb]), subf);
            }
            sumf = wt_fmadd_ps(subf, d0, sumf);
        }
        _mm_storeu_ps(s + col, sumf);
    }
#else
    for (int col = 0; col < nc; col += 4) {
        const struct block_ptq1_0x4 * bx = x + (size_t) (col / 4) * nb;
        float sumf[4] = {};
        for (int b = 0; b < nb; ++b) {
            for (int r = 0; r < 4; ++r) {
                block_ptq1_0 tmp;
                tmp.d = bx[b].d[r];
                std::memcpy(tmp.qs,      bx[b].qs0 + r * 16, 16);
                std::memcpy(tmp.qs + 16, bx[b].qs1 + r * 8,   8);
                std::memcpy(tmp.qh,      bx[b].qh  + r * 2,   2);
                uint8_t trits[128];
                ptq1_0_decode_trits(&tmp, trits);
                const float d0 = wt_fp16_to_fp32(tmp.d);
                for (int sb = 0; sb < 4; ++sb) {
                    const block_q8_0 & yb = y[b * 4 + sb];
                    int32_t isum = 0;
                    for (int j = 0; j < 32; ++j) {
                        isum += ((int) trits[sb * 32 + j] - 1) * (int) yb.qs[j];
                    }
                    sumf[r] += d0 * wt_fp16_to_fp32(yb.d) * (float) isum;
                }
            }
        }
        for (int r = 0; r < 4; ++r) s[col + r] = sumf[r];
    }
#endif
}

void ggml_gemm_ptq1_0_4x4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int nb = n / QK_PTQ1_0;
    const struct block_ptq1_0x4 * x = (const struct block_ptq1_0x4 *) vx;
    const block_q8_0x4 * y = (const block_q8_0x4 *) vy;

    for (int r0 = 0; r0 < nr; r0 += 4) {
        const block_q8_0x4 * ya = y + (size_t) (r0 / 4) * (nb * 4);
        for (int col = 0; col < nc; col += 4) {
            const struct block_ptq1_0x4 * bx = x + (size_t) (col / 4) * nb;
            float sumf[4][4] = {};

            for (int b = 0; b < nb; ++b) {
#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
                const __m128i ones8 = _mm_set1_epi8(1);
                __m128i qy[4][8], sy[4][4];
                __m128  vd1[4];
                auto load_q8x4_half = [](const uint8_t * qs, __m128i out[4]) {
                    const __m128i a0 = _mm_loadu_si128((const __m128i *) (qs +  0));
                    const __m128i a1 = _mm_loadu_si128((const __m128i *) (qs + 16));
                    const __m128i a2 = _mm_loadu_si128((const __m128i *) (qs + 32));
                    const __m128i a3 = _mm_loadu_si128((const __m128i *) (qs + 48));
                    const __m128i t0 = _mm_unpacklo_epi32(a0, a1);
                    const __m128i t1 = _mm_unpackhi_epi32(a0, a1);
                    const __m128i t2 = _mm_unpacklo_epi32(a2, a3);
                    const __m128i t3 = _mm_unpackhi_epi32(a2, a3);
                    out[0] = _mm_unpacklo_epi64(t0, t2);
                    out[1] = _mm_unpackhi_epi64(t0, t2);
                    out[2] = _mm_unpacklo_epi64(t1, t3);
                    out[3] = _mm_unpackhi_epi64(t1, t3);
                };

                for (int sb = 0; sb < 4; ++sb) {
                    const block_q8_0x4 & yb = ya[b * 4 + sb];
                    vd1[sb] = wt_fp16x4_to_fp32(yb.d);
                    __m128i h0[4], h1[4];
                    load_q8x4_half((const uint8_t *) yb.qs, h0);
                    load_q8x4_half((const uint8_t *) yb.qs + 64, h1);
                    for (int t = 0; t < 4; ++t) {
                        qy[t][sb * 2 + 0] = h0[t];
                        qy[t][sb * 2 + 1] = h1[t];
                        sy[t][sb] = _mm_add_epi16(_mm_maddubs_epi16(ones8, h0[t]),
                                                  _mm_maddubs_epi16(ones8, h1[t]));
                    }
                }

                __m128 subf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                __m128i i32_tsr[4][4][4]; // [t][sb][row]
                for (int r = 0; r < 4; ++r) {
                    __m128i w[8];
                    wt_decode_16x5_trits(_mm_loadu_si128((const __m128i *) (bx[b].qs0 + r * 16)), w);
                    wt_decode_ptq1_tail(bx[b].qs1 + r * 8, bx[b].qh + r * 2, &w[5], &w[6], &w[7]);
                    for (int t = 0; t < 4; ++t) {
                        for (int sb = 0; sb < 4; ++sb) {
                            const __m128i p = _mm_add_epi16(
                                _mm_maddubs_epi16(w[sb * 2 + 0], qy[t][sb * 2 + 0]),
                                _mm_maddubs_epi16(w[sb * 2 + 1], qy[t][sb * 2 + 1]));
                            i32_tsr[t][sb][r] = wt_haddd_epi16(_mm_sub_epi16(p, sy[t][sb]));
                        }
                    }
                }
                const __m128 d0 = wt_fp16x4_to_fp32(bx[b].d);
                __m128 dt_lanes[4][4];
                for (int sb = 0; sb < 4; ++sb) {
                    wt_broadcast_ps4(vd1[sb], dt_lanes[sb]);
                }
                for (int t = 0; t < 4; ++t) {
                    for (int sb = 0; sb < 4; ++sb) {
                        const __m128 vf = _mm_cvtepi32_ps(wt_hsum4_epi32(
                            i32_tsr[t][sb][0], i32_tsr[t][sb][1], i32_tsr[t][sb][2], i32_tsr[t][sb][3]));
                        subf[t] = wt_fmadd_ps(vf, dt_lanes[sb][t], subf[t]);
                    }
                    const __m128 prev = _mm_loadu_ps(sumf[t]);
                    _mm_storeu_ps(sumf[t], wt_fmadd_ps(subf[t], d0, prev));
                }
#else
                for (int r = 0; r < 4; ++r) {
                    block_ptq1_0 tmp;
                    tmp.d = bx[b].d[r];
                    std::memcpy(tmp.qs,      bx[b].qs0 + r * 16, 16);
                    std::memcpy(tmp.qs + 16, bx[b].qs1 + r * 8,   8);
                    std::memcpy(tmp.qh,      bx[b].qh  + r * 2,   2);
                    uint8_t trits[128];
                    ptq1_0_decode_trits(&tmp, trits);
                    const float d0 = wt_fp16_to_fp32(tmp.d);
                    for (int sb = 0; sb < 4; ++sb) {
                        const block_q8_0x4 & yb = ya[b * 4 + sb];
                        for (int t = 0; t < 4; ++t) {
                            int32_t isum = 0;
                            for (int c = 0; c < 8; ++c) {
                                for (int k = 0; k < 4; ++k) {
                                    isum += ((int) trits[sb * 32 + c * 4 + k] - 1) * (int) yb.qs[c * 16 + t * 4 + k];
                                }
                            }
                            sumf[t][r] += d0 * wt_fp16_to_fp32(yb.d[t]) * (float) isum;
                        }
                    }
                }
#endif
            }
            for (int t = 0; t < 4; ++t) {
                for (int r = 0; r < 4; ++r) {
                    s[(size_t) (r0 + t) * bs + col + r] = sumf[t][r];
                }
            }
        }
    }
}

void ggml_gemv_tq1_0_4x4_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    GGML_UNUSED(nr);
    GGML_UNUSED(bs);
    const int nb = n / QK_K;
    const struct block_tq1_0x4 * x = (const struct block_tq1_0x4 *) vx;
    const block_q8_K * y = (const block_q8_K *) vy;

#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    for (int col = 0; col < nc; col += 4) {
        const struct block_tq1_0x4 * bx = x + (size_t) (col / 4) * nb;
        __m128 sumf = _mm_setzero_ps();

        for (int b = 0; b < nb; ++b) {
            const block_q8_K & yb = y[b];
            const __m128 d0 = wt_fp16x4_to_fp32(bx[b].d);
            const __m128 d1 = _mm_set1_ps(yb.d);

            const __m128i bs0 = _mm_loadu_si128((const __m128i *) yb.bsums);
            const __m128i bs1 = _mm_loadu_si128((const __m128i *) (yb.bsums + 8));
            const int32_t ysum_scalar = wt_hsum_epi32(wt_haddd_epi16(_mm_add_epi16(bs0, bs1)));

            __m128i qy[16];
            for (int i = 0; i < 16; ++i) {
                qy[i] = _mm_loadu_si128((const __m128i *) (yb.qs + i * 16));
            }

            __m128i i32_r[4];
            for (int r = 0; r < 4; ++r) {
                __m128i a[5], b0[5], c0[5], h[5];
                wt_decode_16x5_trits(_mm_loadu_si128((const __m128i *) (bx[b].qs0 + r * 16)), a);
                wt_decode_16x5_trits(_mm_loadu_si128((const __m128i *) (bx[b].qs1 + r * 16)), b0);
                wt_decode_16x5_trits(_mm_loadu_si128((const __m128i *) (bx[b].qs2 + r * 16)), c0);

                uint8_t hbuf[16] = {};
                std::memcpy(hbuf, bx[b].qh + r * 4, 4);
                wt_decode_16x5_trits(_mm_loadu_si128((const __m128i *) hbuf), h);
                const __m128i h01 = _mm_unpacklo_epi32(h[0], h[1]);
                const __m128i h23 = _mm_unpacklo_epi32(h[2], h[3]);
                const __m128i w240 = _mm_unpacklo_epi64(h01, h23);

                __m128i acc16 = _mm_setzero_si128();
                for (int p = 0; p < 5; ++p) {
                    acc16 = _mm_add_epi16(acc16, _mm_maddubs_epi16(a[p],  qy[p * 2 + 0]));
                    acc16 = _mm_add_epi16(acc16, _mm_maddubs_epi16(b0[p], qy[p * 2 + 1]));
                    acc16 = _mm_add_epi16(acc16, _mm_maddubs_epi16(c0[p], qy[10 + p]));
                }
                acc16 = _mm_add_epi16(acc16, _mm_maddubs_epi16(w240, qy[15]));
                i32_r[r] = wt_haddd_epi16(acc16);
            }
            const __m128i ysum4 = _mm_set1_epi32(ysum_scalar);
            const __m128 vf = _mm_cvtepi32_ps(_mm_sub_epi32(wt_hsum4_epi32(i32_r[0], i32_r[1], i32_r[2], i32_r[3]), ysum4));
            sumf = wt_fmadd_ps(_mm_mul_ps(d0, d1), vf, sumf);
        }
        _mm_storeu_ps(s + col, sumf);
    }
#else
    for (int col = 0; col < nc; col += 4) {
        const struct block_tq1_0x4 * bx = x + (size_t) (col / 4) * nb;
        float sumf[4] = {};
        for (int b = 0; b < nb; ++b) {
            const block_q8_K & yb = y[b];
            for (int r = 0; r < 4; ++r) {
                block_tq1_0 tmp;
                tmp.d = bx[b].d[r];
                std::memcpy(tmp.qs,      bx[b].qs0 + r * 16, 16);
                std::memcpy(tmp.qs + 16, bx[b].qs1 + r * 16, 16);
                std::memcpy(tmp.qs + 32, bx[b].qs2 + r * 16, 16);
                std::memcpy(tmp.qh,      bx[b].qh  + r *  4,  4);
                uint8_t trits[256];
                tq1_0_decode_trits(&tmp, trits);
                int32_t isum = 0;
                for (int j = 0; j < 256; ++j) {
                    isum += ((int) trits[j] - 1) * (int) yb.qs[j];
                }
                sumf[r] += wt_fp16_to_fp32(tmp.d) * yb.d * (float) isum;
            }
        }
        for (int r = 0; r < 4; ++r) s[col + r] = sumf[r];
    }
#endif
}

void ggml_gemm_tq1_0_4x4_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int nb = n / QK_K;
    const struct block_tq1_0x4 * x = (const struct block_tq1_0x4 *) vx;
    const block_q8_Kx4 * y = (const block_q8_Kx4 *) vy;

    for (int r0 = 0; r0 < nr; r0 += 4) {
        const block_q8_Kx4 * ya = y + (size_t) (r0 / 4) * nb;
        for (int col = 0; col < nc; col += 4) {
            const struct block_tq1_0x4 * bx = x + (size_t) (col / 4) * nb;
            float sumf[4][4] = {};

            for (int b = 0; b < nb; ++b) {
                const block_q8_Kx4 & yb = ya[b];
                int8_t act4[4][QK_K];
                for (int j = 0; j < QK_K; ++j) {
                    const int row_id  = j % 4;
                    const int src_off = (j / 4) * 4;
                    std::memcpy(&act4[row_id][src_off], &yb.qs[j * 4], 4);
                }

#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
                int32_t ysum[4];
                __m128i qy[4][16];
                for (int t = 0; t < 4; ++t) {
                    int32_t ys = 0;
                    for (int g = 0; g < 16; ++g) {
                        ys += yb.bsums[(g / 4) * 16 + t * 4 + (g % 4)];
                    }
                    ysum[t] = ys;
                    for (int i = 0; i < 16; ++i) {
                        qy[t][i] = _mm_loadu_si128((const __m128i *) (act4[t] + i * 16));
                    }
                }

                __m128i i32_tr[4][4];
                for (int r = 0; r < 4; ++r) {
                    __m128i a[5], b0[5], c0[5], h[5];
                    wt_decode_16x5_trits(_mm_loadu_si128((const __m128i *) (bx[b].qs0 + r * 16)), a);
                    wt_decode_16x5_trits(_mm_loadu_si128((const __m128i *) (bx[b].qs1 + r * 16)), b0);
                    wt_decode_16x5_trits(_mm_loadu_si128((const __m128i *) (bx[b].qs2 + r * 16)), c0);

                    uint8_t hbuf[16] = {};
                    std::memcpy(hbuf, bx[b].qh + r * 4, 4);
                    wt_decode_16x5_trits(_mm_loadu_si128((const __m128i *) hbuf), h);
                    const __m128i h01 = _mm_unpacklo_epi32(h[0], h[1]);
                    const __m128i h23 = _mm_unpacklo_epi32(h[2], h[3]);
                    const __m128i w240 = _mm_unpacklo_epi64(h01, h23);

                    for (int t = 0; t < 4; ++t) {
                        __m128i acc16 = _mm_setzero_si128();
                        for (int p = 0; p < 5; ++p) {
                            acc16 = _mm_add_epi16(acc16, _mm_maddubs_epi16(a[p],  qy[t][p * 2 + 0]));
                            acc16 = _mm_add_epi16(acc16, _mm_maddubs_epi16(b0[p], qy[t][p * 2 + 1]));
                            acc16 = _mm_add_epi16(acc16, _mm_maddubs_epi16(c0[p], qy[t][10 + p]));
                        }
                        acc16 = _mm_add_epi16(acc16, _mm_maddubs_epi16(w240, qy[t][15]));
                        i32_tr[t][r] = wt_haddd_epi16(acc16);
                    }
                }
                const __m128 d0 = wt_fp16x4_to_fp32(bx[b].d);
                for (int t = 0; t < 4; ++t) {
                    const __m128i ysum4 = _mm_set1_epi32(ysum[t]);
                    const __m128 vf = _mm_cvtepi32_ps(_mm_sub_epi32(
                        wt_hsum4_epi32(i32_tr[t][0], i32_tr[t][1], i32_tr[t][2], i32_tr[t][3]),
                        ysum4));
                    const __m128 dt = _mm_mul_ps(d0, _mm_set1_ps(yb.d[t]));
                    const __m128 prev = _mm_loadu_ps(sumf[t]);
                    _mm_storeu_ps(sumf[t], wt_fmadd_ps(dt, vf, prev));
                }
#else
                for (int r = 0; r < 4; ++r) {
                    block_tq1_0 tmp;
                    tmp.d = bx[b].d[r];
                    std::memcpy(tmp.qs,      bx[b].qs0 + r * 16, 16);
                    std::memcpy(tmp.qs + 16, bx[b].qs1 + r * 16, 16);
                    std::memcpy(tmp.qs + 32, bx[b].qs2 + r * 16, 16);
                    std::memcpy(tmp.qh,      bx[b].qh  + r *  4,  4);
                    uint8_t trits[256];
                    tq1_0_decode_trits(&tmp, trits);
                    const float d0 = wt_fp16_to_fp32(tmp.d);
                    for (int t = 0; t < 4; ++t) {
                        int32_t isum = 0;
                        for (int j = 0; j < 256; ++j) {
                            isum += ((int) trits[j] - 1) * (int) act4[t][j];
                        }
                        sumf[t][r] += d0 * yb.d[t] * (float) isum;
                    }
                }
#endif
            }
            for (int t = 0; t < 4; ++t) {
                for (int r = 0; r < 4; ++r) {
                    s[(size_t) (r0 + t) * bs + col + r] = sumf[t][r];
                }
            }
        }
    }
}

// ============================================================================
// Strategy C: Native XOP VPPERM C-27 (3^3=27) & C-16 (4^2=16) LUT Kernels
// ============================================================================

static inline void c27_build_one_triplet(int a0, int a1, int a2, struct wukong_c27_triplet_lut * out) {
#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    static const int16_t W0[32] = {
        -1, 0, 1,-1, 0, 1,-1, 0,   1,-1, 0, 1,-1, 0, 1,-1,
         0, 1,-1, 0, 1,-1, 0, 1,  -1, 0, 1, 0, 0, 0, 0, 0
    };
    static const int16_t W1[32] = {
        -1,-1,-1, 0, 0, 0, 1, 1,   1,-1,-1,-1, 0, 0, 0, 1,
         1, 1,-1,-1,-1, 0, 0, 0,   1, 1, 1, 0, 0, 0, 0, 0
    };
    static const int16_t W2[32] = {
        -1,-1,-1,-1,-1,-1,-1,-1,  -1, 0, 0, 0, 0, 0, 0, 0,
         0, 0, 1, 1, 1, 1, 1, 1,   1, 1, 1, 0, 0, 0, 0, 0
    };
    const __m128i A0 = _mm_set1_epi16((int16_t) a0);
    const __m128i A1 = _mm_set1_epi16((int16_t) a1);
    const __m128i A2 = _mm_set1_epi16((int16_t) a2);
    const __m128i mFF = _mm_set1_epi16(0x00FF);

    __m128i v[4];
    for (int k = 0; k < 4; ++k) {
        const __m128i w0 = _mm_loadu_si128((const __m128i *) (W0 + k * 8));
        const __m128i w1 = _mm_loadu_si128((const __m128i *) (W1 + k * 8));
        const __m128i w2 = _mm_loadu_si128((const __m128i *) (W2 + k * 8));
        v[k] = _mm_add_epi16(_mm_add_epi16(_mm_sign_epi16(A0, w0), _mm_sign_epi16(A1, w1)),
                             _mm_sign_epi16(A2, w2));
    }
    const __m128i lo0 = _mm_packus_epi16(_mm_and_si128(v[0], mFF), _mm_and_si128(v[1], mFF));
    const __m128i lo1 = _mm_packus_epi16(_mm_and_si128(v[2], mFF), _mm_and_si128(v[3], mFF));
    const __m128i hi0 = _mm_packus_epi16(_mm_srli_epi16(v[0], 8),  _mm_srli_epi16(v[1], 8));
    const __m128i hi1 = _mm_packus_epi16(_mm_srli_epi16(v[2], 8),  _mm_srli_epi16(v[3], 8));
    _mm_storeu_si128((__m128i *) (out->lo +  0), lo0);
    _mm_storeu_si128((__m128i *) (out->lo + 16), lo1);
    _mm_storeu_si128((__m128i *) (out->hi +  0), hi0);
    _mm_storeu_si128((__m128i *) (out->hi + 16), hi1);
#else
    for (int t2 = 0; t2 < 3; ++t2) {
        for (int t1 = 0; t1 < 3; ++t1) {
            for (int t0 = 0; t0 < 3; ++t0) {
                const int idx = t0 + 3 * t1 + 9 * t2;
                const int16_t val = (int16_t) ((t0 - 1) * a0 + (t1 - 1) * a1 + (t2 - 1) * a2);
                out->lo[idx] = (uint8_t) (val & 0xFF);
                out->hi[idx] = (uint8_t) ((uint16_t) val >> 8);
            }
        }
    }
    for (int idx = 27; idx < 32; ++idx) {
        out->lo[idx] = 0;
        out->hi[idx] = 0;
    }
#endif
}

static inline void c16_build_one_pair(int a0, int a1, struct wukong_c16_pair_lut * out) {
#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    static const int16_t W0[16] = { -1, 0, 1, 2, -1, 0, 1, 2, -1, 0, 1, 2, -1, 0, 1, 2 };
    static const int16_t W1[16] = { -1,-1,-1,-1,  0, 0, 0, 0,  1, 1, 1, 1,  2, 2, 2, 2 };
    const __m128i A0  = _mm_set1_epi16((int16_t) a0);
    const __m128i A1  = _mm_set1_epi16((int16_t) a1);
    const __m128i mFF = _mm_set1_epi16(0x00FF);

    const __m128i v0 = _mm_add_epi16(
        _mm_mullo_epi16(A0, _mm_loadu_si128((const __m128i *) (W0 + 0))),
        _mm_mullo_epi16(A1, _mm_loadu_si128((const __m128i *) (W1 + 0))));
    const __m128i v1 = _mm_add_epi16(
        _mm_mullo_epi16(A0, _mm_loadu_si128((const __m128i *) (W0 + 8))),
        _mm_mullo_epi16(A1, _mm_loadu_si128((const __m128i *) (W1 + 8))));

    _mm_storeu_si128((__m128i *) out->lo, _mm_packus_epi16(_mm_and_si128(v0, mFF), _mm_and_si128(v1, mFF)));
    _mm_storeu_si128((__m128i *) out->hi, _mm_packus_epi16(_mm_srli_epi16(v0, 8),  _mm_srli_epi16(v1, 8)));
#else
    for (int q1 = 0; q1 < 4; ++q1) {
        for (int q0 = 0; q0 < 4; ++q0) {
            const int idx = q0 | (q1 << 2);
            const int16_t val = (int16_t) ((q0 - 1) * a0 + (q1 - 1) * a1);
            out->lo[idx] = (uint8_t) (val & 0xFF);
            out->hi[idx] = (uint8_t) ((uint16_t) val >> 8);
        }
    }
#endif
}

void wukong_c27_build_lut_q8_0(const block_q8_0 * a, int nb_q8, struct wukong_c27_triplet_lut * lut) {
    int out = 0;
    for (int b = 0; b < nb_q8; ++b) {
        const int8_t * qs = a[b].qs;
        for (int k = 0; k < 10; ++k) {
            c27_build_one_triplet(qs[k * 3], qs[k * 3 + 1], qs[k * 3 + 2], &lut[out++]);
        }
        c27_build_one_triplet(qs[30], qs[31], 0, &lut[out++]);
    }
}

void wukong_c27_build_lut_q8_K(const block_q8_K * a, int nb_q8k, struct wukong_c27_triplet_lut * lut) {
    int out = 0;
    for (int b = 0; b < nb_q8k; ++b) {
        const int8_t * qs = a[b].qs;
        for (int k = 0; k < 85; ++k) {
            c27_build_one_triplet(qs[k * 3], qs[k * 3 + 1], qs[k * 3 + 2], &lut[out++]);
        }
        c27_build_one_triplet(qs[255], 0, 0, &lut[out++]);
    }
}

void wukong_c16_build_lut_q8_0(const block_q8_0 * a, int nb_q8, struct wukong_c16_pair_lut * lut) {
    int out = 0;
    for (int b = 0; b < nb_q8; ++b) {
        const int8_t * qs = a[b].qs;
        for (int k = 0; k < 16; ++k) {
            c16_build_one_pair(qs[k * 2], qs[k * 2 + 1], &lut[out++]);
        }
    }
}

void wukong_c16_build_lut_q8_K(const block_q8_K * a, int nb_q8k, struct wukong_c16_pair_lut * lut) {
    int out = 0;
    for (int b = 0; b < nb_q8k; ++b) {
        const int8_t * qs = a[b].qs;
        for (int k = 0; k < 128; ++k) {
            c16_build_one_pair(qs[k * 2], qs[k * 2 + 1], &lut[out++]);
        }
    }
}

#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))

// Unpack 8 triplets across 16 rows using immediate VPSRLW (for shift 1,2,3 masked by 0x1F) + XOP VPSHLB
static inline void wt_c27_unpack_oct_x16(const uint8_t planes[5][16], __m128i idx[8]) {
    const __m128i m1F = _mm_set1_epi8(0x1F);
    const __m128i p0  = _mm_loadu_si128((const __m128i *) planes[0]);
    const __m128i p1  = _mm_loadu_si128((const __m128i *) planes[1]);
    const __m128i p2  = _mm_loadu_si128((const __m128i *) planes[2]);
    const __m128i p3  = _mm_loadu_si128((const __m128i *) planes[3]);
    const __m128i p4  = _mm_loadu_si128((const __m128i *) planes[4]);

    idx[0] = _mm_and_si128(p0, m1F);
    idx[1] = _mm_and_si128(_mm_or_si128(wt_shr_u8_const(p0, 5), wt_shl_u8_const(p1, 3)), m1F);
    idx[2] = _mm_and_si128(_mm_srli_epi16(p1, 2), m1F); // 0 bleed into bits 0..4
    idx[3] = _mm_and_si128(_mm_or_si128(wt_shr_u8_const(p1, 7), wt_shl_u8_const(p2, 1)), m1F);
    idx[4] = _mm_and_si128(_mm_or_si128(wt_shr_u8_const(p2, 4), wt_shl_u8_const(p3, 4)), m1F);
    idx[5] = _mm_and_si128(_mm_srli_epi16(p3, 1), m1F); // 0 bleed into bits 0..4
    idx[6] = _mm_and_si128(_mm_or_si128(wt_shr_u8_const(p3, 6), wt_shl_u8_const(p4, 2)), m1F);
    idx[7] = _mm_and_si128(_mm_srli_epi16(p4, 3), m1F); // 0 bleed into bits 0..4
}

static inline void wt_c27_unpack_tail4_x16(const uint8_t planes[3][16], __m128i idx[4]) {
    const __m128i m1F = _mm_set1_epi8(0x1F);
    const __m128i p0  = _mm_loadu_si128((const __m128i *) planes[0]);
    const __m128i p1  = _mm_loadu_si128((const __m128i *) planes[1]);
    const __m128i p2  = _mm_loadu_si128((const __m128i *) planes[2]);

    idx[0] = _mm_and_si128(p0, m1F);
    idx[1] = _mm_and_si128(_mm_or_si128(wt_shr_u8_const(p0, 5), wt_shl_u8_const(p1, 3)), m1F);
    idx[2] = _mm_and_si128(_mm_srli_epi16(p1, 2), m1F);
    idx[3] = _mm_and_si128(_mm_or_si128(wt_shr_u8_const(p1, 7), wt_shl_u8_const(p2, 1)), m1F);
}

static inline void wt_c27_unpack_tail6_x16(const uint8_t planes[4][16], __m128i idx[6]) {
    const __m128i m1F = _mm_set1_epi8(0x1F);
    const __m128i p0  = _mm_loadu_si128((const __m128i *) planes[0]);
    const __m128i p1  = _mm_loadu_si128((const __m128i *) planes[1]);
    const __m128i p2  = _mm_loadu_si128((const __m128i *) planes[2]);
    const __m128i p3  = _mm_loadu_si128((const __m128i *) planes[3]);

    idx[0] = _mm_and_si128(p0, m1F);
    idx[1] = _mm_and_si128(_mm_or_si128(wt_shr_u8_const(p0, 5), wt_shl_u8_const(p1, 3)), m1F);
    idx[2] = _mm_and_si128(_mm_srli_epi16(p1, 2), m1F);
    idx[3] = _mm_and_si128(_mm_or_si128(wt_shr_u8_const(p1, 7), wt_shl_u8_const(p2, 1)), m1F);
    idx[4] = _mm_and_si128(_mm_or_si128(wt_shr_u8_const(p2, 4), wt_shl_u8_const(p3, 4)), m1F);
    idx[5] = _mm_and_si128(_mm_srli_epi16(p3, 1), m1F);
}

static inline void wt_c27_lookup_add(__m128i idx, const struct wukong_c27_triplet_lut * lut,
                                     __m128i * sub_ev, __m128i * sub_od) {
    const __m128i lo0 = _mm_loadu_si128((const __m128i *) (lut->lo +  0));
    const __m128i lo1 = _mm_loadu_si128((const __m128i *) (lut->lo + 16));
    const __m128i hi0 = _mm_loadu_si128((const __m128i *) (lut->hi +  0));
    const __m128i hi1 = _mm_loadu_si128((const __m128i *) (lut->hi + 16));

    const __m128i vlo = wt_vpperm_32(lo0, lo1, idx);
    const __m128i vhi = wt_vpperm_32(hi0, hi1, idx);
    *sub_ev = _mm_add_epi16(*sub_ev, _mm_unpacklo_epi8(vlo, vhi));
    *sub_od = _mm_add_epi16(*sub_od, _mm_unpackhi_epi8(vlo, vhi));
}

static inline void wt_c16_lookup_add(__m128i idx, const struct wukong_c16_pair_lut * lut,
                                     __m128i * sub_ev, __m128i * sub_od) {
    const __m128i lo = _mm_loadu_si128((const __m128i *) lut->lo);
    const __m128i hi = _mm_loadu_si128((const __m128i *) lut->hi);
    const __m128i vlo = wt_vpperm_16(lo, idx);
    const __m128i vhi = wt_vpperm_16(hi, idx);
    *sub_ev = _mm_add_epi16(*sub_ev, _mm_unpacklo_epi8(vlo, vhi));
    *sub_od = _mm_add_epi16(*sub_od, _mm_unpackhi_epi8(vlo, vhi));
}

// Flush 16 x int16 rows (sub_ev=0..7, sub_od=8..15) into 4 x __m128 FP32 accumulators with scale d1
static inline void wt_flush_i16_to_fp32(__m128i sub_ev, __m128i sub_od, __m128 vd1, __m128 accf[4]) {
    __m128i i0, i1, i2, i3;
    wt_cvtepi16_epi32_pair(sub_ev, &i0, &i1);
    wt_cvtepi16_epi32_pair(sub_od, &i2, &i3);
    accf[0] = wt_fmadd_ps(_mm_cvtepi32_ps(i0), vd1, accf[0]);
    accf[1] = wt_fmadd_ps(_mm_cvtepi32_ps(i1), vd1, accf[1]);
    accf[2] = wt_fmadd_ps(_mm_cvtepi32_ps(i2), vd1, accf[2]);
    accf[3] = wt_fmadd_ps(_mm_cvtepi32_ps(i3), vd1, accf[3]);
}

// Stream one PTQ1_0 C-27x16 block (44 triplets) 2-3 triplets at a time with zero idx stack spills
static inline void wt_c27_stream_ptq1_block(
    const struct block_ptq1_0_c27x16 * bx,
    const struct wukong_c27_triplet_lut * blut,
    const __m128 vd1[4],
    __m128 subf[4]) {
    const __m128i m1F = _mm_set1_epi8(0x1F);
    __m128i sub_ev = _mm_setzero_si128();
    __m128i sub_od = _mm_setzero_si128();

    // oct 0 (0..7) + oct 1 [0..2] (8..10) -> sb 0, then oct 1 [3..7] (11..15) -> sb 1
    __m128i p0 = _mm_loadu_si128((const __m128i *) bx->octs[0][0]);
    __m128i p1 = _mm_loadu_si128((const __m128i *) bx->octs[0][1]);
    wt_c27_lookup_add(_mm_and_si128(p0, m1F), &blut[0], &sub_ev, &sub_od);
    wt_c27_lookup_add(_mm_and_si128(_mm_or_si128(wt_shr_u8_const(p0, 5), wt_shl_u8_const(p1, 3)), m1F), &blut[1], &sub_ev, &sub_od);
    wt_c27_lookup_add(_mm_and_si128(_mm_srli_epi16(p1, 2), m1F), &blut[2], &sub_ev, &sub_od);
    __m128i p2 = _mm_loadu_si128((const __m128i *) bx->octs[0][2]);
    wt_c27_lookup_add(_mm_and_si128(_mm_or_si128(wt_shr_u8_const(p1, 7), wt_shl_u8_const(p2, 1)), m1F), &blut[3], &sub_ev, &sub_od);
    __m128i p3 = _mm_loadu_si128((const __m128i *) bx->octs[0][3]);
    wt_c27_lookup_add(_mm_and_si128(_mm_or_si128(wt_shr_u8_const(p2, 4), wt_shl_u8_const(p3, 4)), m1F), &blut[4], &sub_ev, &sub_od);
    wt_c27_lookup_add(_mm_and_si128(_mm_srli_epi16(p3, 1), m1F), &blut[5], &sub_ev, &sub_od);
    __m128i p4 = _mm_loadu_si128((const __m128i *) bx->octs[0][4]);
    wt_c27_lookup_add(_mm_and_si128(_mm_or_si128(wt_shr_u8_const(p3, 6), wt_shl_u8_const(p4, 2)), m1F), &blut[6], &sub_ev, &sub_od);
    wt_c27_lookup_add(_mm_and_si128(_mm_srli_epi16(p4, 3), m1F), &blut[7], &sub_ev, &sub_od);

    p0 = _mm_loadu_si128((const __m128i *) bx->octs[1][0]);
    p1 = _mm_loadu_si128((const __m128i *) bx->octs[1][1]);
    wt_c27_lookup_add(_mm_and_si128(p0, m1F), &blut[8], &sub_ev, &sub_od);
    wt_c27_lookup_add(_mm_and_si128(_mm_or_si128(wt_shr_u8_const(p0, 5), wt_shl_u8_const(p1, 3)), m1F), &blut[9], &sub_ev, &sub_od);
    wt_c27_lookup_add(_mm_and_si128(_mm_srli_epi16(p1, 2), m1F), &blut[10], &sub_ev, &sub_od);
    wt_flush_i16_to_fp32(sub_ev, sub_od, vd1[0], subf);

    sub_ev = _mm_setzero_si128(); sub_od = _mm_setzero_si128();
    p2 = _mm_loadu_si128((const __m128i *) bx->octs[1][2]);
    wt_c27_lookup_add(_mm_and_si128(_mm_or_si128(wt_shr_u8_const(p1, 7), wt_shl_u8_const(p2, 1)), m1F), &blut[11], &sub_ev, &sub_od);
    p3 = _mm_loadu_si128((const __m128i *) bx->octs[1][3]);
    wt_c27_lookup_add(_mm_and_si128(_mm_or_si128(wt_shr_u8_const(p2, 4), wt_shl_u8_const(p3, 4)), m1F), &blut[12], &sub_ev, &sub_od);
    wt_c27_lookup_add(_mm_and_si128(_mm_srli_epi16(p3, 1), m1F), &blut[13], &sub_ev, &sub_od);
    p4 = _mm_loadu_si128((const __m128i *) bx->octs[1][4]);
    wt_c27_lookup_add(_mm_and_si128(_mm_or_si128(wt_shr_u8_const(p3, 6), wt_shl_u8_const(p4, 2)), m1F), &blut[14], &sub_ev, &sub_od);
    wt_c27_lookup_add(_mm_and_si128(_mm_srli_epi16(p4, 3), m1F), &blut[15], &sub_ev, &sub_od);

    // oct 2 [0..5] (16..21) -> flush sb 1, then oct 2 [6..7] (22..23) -> sb 2
    p0 = _mm_loadu_si128((const __m128i *) bx->octs[2][0]);
    p1 = _mm_loadu_si128((const __m128i *) bx->octs[2][1]);
    wt_c27_lookup_add(_mm_and_si128(p0, m1F), &blut[16], &sub_ev, &sub_od);
    wt_c27_lookup_add(_mm_and_si128(_mm_or_si128(wt_shr_u8_const(p0, 5), wt_shl_u8_const(p1, 3)), m1F), &blut[17], &sub_ev, &sub_od);
    wt_c27_lookup_add(_mm_and_si128(_mm_srli_epi16(p1, 2), m1F), &blut[18], &sub_ev, &sub_od);
    p2 = _mm_loadu_si128((const __m128i *) bx->octs[2][2]);
    wt_c27_lookup_add(_mm_and_si128(_mm_or_si128(wt_shr_u8_const(p1, 7), wt_shl_u8_const(p2, 1)), m1F), &blut[19], &sub_ev, &sub_od);
    p3 = _mm_loadu_si128((const __m128i *) bx->octs[2][3]);
    wt_c27_lookup_add(_mm_and_si128(_mm_or_si128(wt_shr_u8_const(p2, 4), wt_shl_u8_const(p3, 4)), m1F), &blut[20], &sub_ev, &sub_od);
    wt_c27_lookup_add(_mm_and_si128(_mm_srli_epi16(p3, 1), m1F), &blut[21], &sub_ev, &sub_od);
    wt_flush_i16_to_fp32(sub_ev, sub_od, vd1[1], subf);

    sub_ev = _mm_setzero_si128(); sub_od = _mm_setzero_si128();
    p4 = _mm_loadu_si128((const __m128i *) bx->octs[2][4]);
    wt_c27_lookup_add(_mm_and_si128(_mm_or_si128(wt_shr_u8_const(p3, 6), wt_shl_u8_const(p4, 2)), m1F), &blut[22], &sub_ev, &sub_od);
    wt_c27_lookup_add(_mm_and_si128(_mm_srli_epi16(p4, 3), m1F), &blut[23], &sub_ev, &sub_od);

    // oct 3 (24..31) + oct 4 [0] (32) -> flush sb 2, then oct 4 [1..7] + tail4 -> flush sb 3
    p0 = _mm_loadu_si128((const __m128i *) bx->octs[3][0]);
    p1 = _mm_loadu_si128((const __m128i *) bx->octs[3][1]);
    wt_c27_lookup_add(_mm_and_si128(p0, m1F), &blut[24], &sub_ev, &sub_od);
    wt_c27_lookup_add(_mm_and_si128(_mm_or_si128(wt_shr_u8_const(p0, 5), wt_shl_u8_const(p1, 3)), m1F), &blut[25], &sub_ev, &sub_od);
    wt_c27_lookup_add(_mm_and_si128(_mm_srli_epi16(p1, 2), m1F), &blut[26], &sub_ev, &sub_od);
    p2 = _mm_loadu_si128((const __m128i *) bx->octs[3][2]);
    wt_c27_lookup_add(_mm_and_si128(_mm_or_si128(wt_shr_u8_const(p1, 7), wt_shl_u8_const(p2, 1)), m1F), &blut[27], &sub_ev, &sub_od);
    p3 = _mm_loadu_si128((const __m128i *) bx->octs[3][3]);
    wt_c27_lookup_add(_mm_and_si128(_mm_or_si128(wt_shr_u8_const(p2, 4), wt_shl_u8_const(p3, 4)), m1F), &blut[28], &sub_ev, &sub_od);
    wt_c27_lookup_add(_mm_and_si128(_mm_srli_epi16(p3, 1), m1F), &blut[29], &sub_ev, &sub_od);
    p4 = _mm_loadu_si128((const __m128i *) bx->octs[3][4]);
    wt_c27_lookup_add(_mm_and_si128(_mm_or_si128(wt_shr_u8_const(p3, 6), wt_shl_u8_const(p4, 2)), m1F), &blut[30], &sub_ev, &sub_od);
    wt_c27_lookup_add(_mm_and_si128(_mm_srli_epi16(p4, 3), m1F), &blut[31], &sub_ev, &sub_od);

    p0 = _mm_loadu_si128((const __m128i *) bx->octs[4][0]);
    wt_c27_lookup_add(_mm_and_si128(p0, m1F), &blut[32], &sub_ev, &sub_od);
    wt_flush_i16_to_fp32(sub_ev, sub_od, vd1[2], subf);

    sub_ev = _mm_setzero_si128(); sub_od = _mm_setzero_si128();
    p1 = _mm_loadu_si128((const __m128i *) bx->octs[4][1]);
    wt_c27_lookup_add(_mm_and_si128(_mm_or_si128(wt_shr_u8_const(p0, 5), wt_shl_u8_const(p1, 3)), m1F), &blut[33], &sub_ev, &sub_od);
    wt_c27_lookup_add(_mm_and_si128(_mm_srli_epi16(p1, 2), m1F), &blut[34], &sub_ev, &sub_od);
    p2 = _mm_loadu_si128((const __m128i *) bx->octs[4][2]);
    wt_c27_lookup_add(_mm_and_si128(_mm_or_si128(wt_shr_u8_const(p1, 7), wt_shl_u8_const(p2, 1)), m1F), &blut[35], &sub_ev, &sub_od);
    p3 = _mm_loadu_si128((const __m128i *) bx->octs[4][3]);
    wt_c27_lookup_add(_mm_and_si128(_mm_or_si128(wt_shr_u8_const(p2, 4), wt_shl_u8_const(p3, 4)), m1F), &blut[36], &sub_ev, &sub_od);
    wt_c27_lookup_add(_mm_and_si128(_mm_srli_epi16(p3, 1), m1F), &blut[37], &sub_ev, &sub_od);
    p4 = _mm_loadu_si128((const __m128i *) bx->octs[4][4]);
    wt_c27_lookup_add(_mm_and_si128(_mm_or_si128(wt_shr_u8_const(p3, 6), wt_shl_u8_const(p4, 2)), m1F), &blut[38], &sub_ev, &sub_od);
    wt_c27_lookup_add(_mm_and_si128(_mm_srli_epi16(p4, 3), m1F), &blut[39], &sub_ev, &sub_od);

    p0 = _mm_loadu_si128((const __m128i *) bx->tail4[0]);
    p1 = _mm_loadu_si128((const __m128i *) bx->tail4[1]);
    p2 = _mm_loadu_si128((const __m128i *) bx->tail4[2]);
    wt_c27_lookup_add(_mm_and_si128(p0, m1F), &blut[40], &sub_ev, &sub_od);
    wt_c27_lookup_add(_mm_and_si128(_mm_or_si128(wt_shr_u8_const(p0, 5), wt_shl_u8_const(p1, 3)), m1F), &blut[41], &sub_ev, &sub_od);
    wt_c27_lookup_add(_mm_and_si128(_mm_srli_epi16(p1, 2), m1F), &blut[42], &sub_ev, &sub_od);
    wt_c27_lookup_add(_mm_and_si128(_mm_or_si128(wt_shr_u8_const(p1, 7), wt_shl_u8_const(p2, 1)), m1F), &blut[43], &sub_ev, &sub_od);
    wt_flush_i16_to_fp32(sub_ev, sub_od, vd1[3], subf);
}

#endif // WUKONG_TERNARY_X86

void wukong_c27_gemv_ptq1_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_ptq1_0_c27x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, const struct wukong_c27_triplet_lut * GGML_RESTRICT lut, int nc) {
    const int nb = n / QK_PTQ1_0;
#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const int nc_tile = 256; // 16 x16 panels (1 KiB output) + 2.75 KiB LUT <= 4 KiB << 16 KiB L1D
    for (int col_base = 0; col_base < nc; col_base += nc_tile) {
        const int col_end = std::min(nc, col_base + nc_tile);
        for (int b = 0; b < nb; ++b) {
            const struct wukong_c27_triplet_lut * blut = lut + (size_t) b * 44;
            const block_q8_0 * by = vy + (size_t) b * 4;
            const __m128 vd1_0 = _mm_set1_ps(wt_fp16_to_fp32(by[0].d));
            const __m128 vd1_1 = _mm_set1_ps(wt_fp16_to_fp32(by[1].d));
            const __m128 vd1_2 = _mm_set1_ps(wt_fp16_to_fp32(by[2].d));
            const __m128 vd1_3 = _mm_set1_ps(wt_fp16_to_fp32(by[3].d));
            const __m128 vd1[4] = { vd1_0, vd1_1, vd1_2, vd1_3 };

            for (int col = col_base; col < col_end; col += 16) {
                const struct block_ptq1_0_c27x16 * bx = vx + (size_t) (col / 16) * nb + b;
                const struct wukong_c27_triplet_lut * blut_col = blut;
#if defined(__clang__) || defined(__GNUC__)
                __asm__ volatile("" : "+r"(blut_col));
#endif
                __m128 subf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                wt_c27_stream_ptq1_block(bx, blut_col, vd1, subf);
                for (int g = 0; g < 4; ++g) {
                    const __m128 vd0  = wt_fp16x4_to_fp32(&bx->d[g * 4]);
                    const __m128 prev = (b == 0) ? _mm_setzero_ps() : _mm_loadu_ps(s + col + g * 4);
                    _mm_storeu_ps(s + col + g * 4, wt_fmadd_ps(subf[g], vd0, prev));
                }
            }
        }
    }
#else
    for (int col = 0; col < nc; col += 16) {
        const struct block_ptq1_0_c27x16 * bx = vx + (size_t) (col / 16) * nb;
        float sumf[16] = {};
        for (int b = 0; b < nb; ++b) {
            const struct wukong_c27_triplet_lut * blut = lut + (size_t) b * 44;
            const block_q8_0 * by = vy + (size_t) b * 4;
            uint8_t idx[16][44];
            for (int r = 0; r < 16; ++r) {
                for (int o = 0; o < 5; ++o) c27_unpack_oct_row(bx[b].octs[o], r, &idx[r][o * 8]);
                c27_unpack_tail4_row(bx[b].tail4, r, &idx[r][40]);
            }
            for (int r = 0; r < 16; ++r) {
                const float d0 = wt_fp16_to_fp32(bx[b].d[r]);
                for (int sb = 0; sb < 4; ++sb) {
                    int32_t isum = 0;
                    for (int k = 0; k < 11; ++k) {
                        const struct wukong_c27_triplet_lut & L = blut[sb * 11 + k];
                        const uint8_t ix = idx[r][sb * 11 + k];
                        isum += (int16_t) ((uint16_t) L.lo[ix] | ((uint16_t) L.hi[ix] << 8));
                    }
                    sumf[r] += d0 * wt_fp16_to_fp32(by[sb].d) * (float) isum;
                }
            }
        }
        for (int r = 0; r < 16; ++r) s[col + r] = sumf[r];
    }
#endif
}

void wukong_c27_gemv_tq1_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_tq1_0_c27x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c27_triplet_lut * GGML_RESTRICT lut, int nc) {
    const int nb = n / QK_K;
#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const int nc_tile = 256;
    for (int col_base = 0; col_base < nc; col_base += nc_tile) {
        const int col_end = std::min(nc, col_base + nc_tile);
        for (int b = 0; b < nb; ++b) {
            const struct wukong_c27_triplet_lut * blut = lut + (size_t) b * 86;
#if defined(__clang__) || defined(__GNUC__)
            __asm__ volatile("" : "+r"(blut));
#endif
            const __m128 vd1 = _mm_set1_ps(vy[b].d);

            for (int col = col_base; col < col_end; col += 16) {
                const struct block_tq1_0_c27x16 * bx = vx + (size_t) (col / 16) * nb + b;
                __m128i iacc[4] = { _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128() };

                for (int half = 0; half < 2; ++half) {
                    __m128i sub_ev = _mm_setzero_si128();
                    __m128i sub_od = _mm_setzero_si128();
                    if (half == 0) {
                        for (int o = 0; o < 5; ++o) {
                            __m128i idx[8];
                            wt_c27_unpack_oct_x16(bx->octs[o], idx);
                            for (int k = 0; k < 8; ++k) wt_c27_lookup_add(idx[k], &blut[o * 8 + k], &sub_ev, &sub_od);
                        }
                        __m128i idx5[8];
                        wt_c27_unpack_oct_x16(bx->octs[5], idx5);
                        for (int k = 0; k < 3; ++k) wt_c27_lookup_add(idx5[k], &blut[40 + k], &sub_ev, &sub_od);
                    } else {
                        __m128i idx5[8];
                        wt_c27_unpack_oct_x16(bx->octs[5], idx5);
                        for (int k = 3; k < 8; ++k) wt_c27_lookup_add(idx5[k], &blut[40 + k], &sub_ev, &sub_od);
                        for (int o = 6; o < 10; ++o) {
                            __m128i idx[8];
                            wt_c27_unpack_oct_x16(bx->octs[o], idx);
                            for (int k = 0; k < 8; ++k) wt_c27_lookup_add(idx[k], &blut[o * 8 + k], &sub_ev, &sub_od);
                        }
                        __m128i idxt[6];
                        wt_c27_unpack_tail6_x16(bx->tail6, idxt);
                        for (int k = 0; k < 6; ++k) wt_c27_lookup_add(idxt[k], &blut[80 + k], &sub_ev, &sub_od);
                    }
                    __m128i i0, i1, i2, i3;
                    wt_cvtepi16_epi32_pair(sub_ev, &i0, &i1);
                    wt_cvtepi16_epi32_pair(sub_od, &i2, &i3);
                    iacc[0] = _mm_add_epi32(iacc[0], i0);
                    iacc[1] = _mm_add_epi32(iacc[1], i1);
                    iacc[2] = _mm_add_epi32(iacc[2], i2);
                    iacc[3] = _mm_add_epi32(iacc[3], i3);
                }
                for (int g = 0; g < 4; ++g) {
                    const __m128 vd0  = wt_fp16x4_to_fp32(&bx->d[g * 4]);
                    const __m128 prev = (b == 0) ? _mm_setzero_ps() : _mm_loadu_ps(s + col + g * 4);
                    _mm_storeu_ps(s + col + g * 4, wt_fmadd_ps(_mm_mul_ps(vd0, vd1), _mm_cvtepi32_ps(iacc[g]), prev));
                }
            }
        }
    }
#else
    for (int col = 0; col < nc; col += 16) {
        const struct block_tq1_0_c27x16 * bx = vx + (size_t) (col / 16) * nb;
        float sumf[16] = {};
        for (int b = 0; b < nb; ++b) {
            const struct wukong_c27_triplet_lut * blut = lut + (size_t) b * 86;
            const float d1 = vy[b].d;
            for (int r = 0; r < 16; ++r) {
                uint8_t idx[86];
                for (int o = 0; o < 10; ++o) c27_unpack_oct_row(bx[b].octs[o], r, &idx[o * 8]);
                c27_unpack_tail6_row(bx[b].tail6, r, &idx[80]);
                int32_t isum = 0;
                for (int k = 0; k < 86; ++k) {
                    const struct wukong_c27_triplet_lut & L = blut[k];
                    const uint8_t ix = idx[k];
                    isum += (int16_t) ((uint16_t) L.lo[ix] | ((uint16_t) L.hi[ix] << 8));
                }
                sumf[r] += wt_fp16_to_fp32(bx[b].d[r]) * d1 * (float) isum;
            }
        }
        for (int r = 0; r < 16; ++r) s[col + r] = sumf[r];
    }
#endif
}

void wukong_c16_gemv_q2_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_q2_0_c16x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, const struct wukong_c16_pair_lut * GGML_RESTRICT lut, int nc) {
    const int nb = n / QK2_0;
#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const __m128i m0F = _mm_set1_epi8(0x0F);
    for (int col = 0; col < nc; col += 16) {
        const struct block_q2_0_c16x16 * bx = vx + (size_t) (col / 16) * nb;
        __m128 sumf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };

        for (int b = 0; b < nb; ++b) {
            if (b + 2 < nb) _mm_prefetch((const char *) (bx + b + 2), _MM_HINT_NTA);
            const struct wukong_c16_pair_lut * blut = lut + (size_t) b * 32;
#if defined(__clang__) || defined(__GNUC__)
            __asm__ volatile("" : "+r"(blut));
#endif
            const block_q8_0 * by = vy + (size_t) b * 2;
            const __m128 vd1[2] = {
                _mm_set1_ps(wt_fp16_to_fp32(by[0].d)),
                _mm_set1_ps(wt_fp16_to_fp32(by[1].d)),
            };
            __m128 subf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };

            for (int sb = 0; sb < 2; ++sb) {
                __m128i sub_ev = _mm_setzero_si128();
                __m128i sub_od = _mm_setzero_si128();
                for (int k = 0; k < 8; ++k) {
                    const __m128i w  = _mm_loadu_si128((const __m128i *) bx[b].qs[sb * 8 + k]);
                    const __m128i n0 = _mm_and_si128(w, m0F);
                    const __m128i n1 = _mm_srli_epi16(w, 4);
                    wt_c16_lookup_add(n0, &blut[sb * 16 + k * 2 + 0], &sub_ev, &sub_od);
                    wt_c16_lookup_add(_mm_and_si128(n1, m0F), &blut[sb * 16 + k * 2 + 1], &sub_ev, &sub_od);
                }
                wt_flush_i16_to_fp32(sub_ev, sub_od, vd1[sb], subf);
            }
            for (int g = 0; g < 4; ++g) {
                sumf[g] = wt_fmadd_ps(subf[g], wt_fp16x4_to_fp32(&bx[b].d[g * 4]), sumf[g]);
            }
        }
        for (int g = 0; g < 4; ++g) _mm_storeu_ps(s + col + g * 4, sumf[g]);
    }
#else
    for (int col = 0; col < nc; col += 16) {
        const struct block_q2_0_c16x16 * bx = vx + (size_t) (col / 16) * nb;
        float sumf[16] = {};
        for (int b = 0; b < nb; ++b) {
            const struct wukong_c16_pair_lut * blut = lut + (size_t) b * 32;
            const block_q8_0 * by = vy + (size_t) b * 2;
            for (int r = 0; r < 16; ++r) {
                const float d0 = wt_fp16_to_fp32(bx[b].d[r]);
                for (int sb = 0; sb < 2; ++sb) {
                    int32_t isum = 0;
                    for (int k = 0; k < 8; ++k) {
                        const uint8_t w = bx[b].qs[sb * 8 + k][r];
                        const uint8_t n0 = w & 0x0Fu, n1 = w >> 4;
                        const struct wukong_c16_pair_lut & L0 = blut[sb * 16 + k * 2 + 0];
                        const struct wukong_c16_pair_lut & L1 = blut[sb * 16 + k * 2 + 1];
                        isum += (int16_t) ((uint16_t) L0.lo[n0] | ((uint16_t) L0.hi[n0] << 8));
                        isum += (int16_t) ((uint16_t) L1.lo[n1] | ((uint16_t) L1.hi[n1] << 8));
                    }
                    sumf[r] += d0 * wt_fp16_to_fp32(by[sb].d) * (float) isum;
                }
            }
        }
        for (int r = 0; r < 16; ++r) s[col + r] = sumf[r];
    }
#endif
}

void wukong_c16_gemv_pq2_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_pq2_0_c16x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, const struct wukong_c16_pair_lut * GGML_RESTRICT lut, int nc) {
    const int nb = n / QK_PQ2_0;
#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const __m128i m0F = _mm_set1_epi8(0x0F);
    for (int col = 0; col < nc; col += 16) {
        const struct block_pq2_0_c16x16 * bx = vx + (size_t) (col / 16) * nb;
        __m128 sumf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };

        for (int b = 0; b < nb; ++b) {
            if (b + 2 < nb) _mm_prefetch((const char *) (bx + b + 2), _MM_HINT_NTA);
            const struct wukong_c16_pair_lut * blut = lut + (size_t) b * 64;
#if defined(__clang__) || defined(__GNUC__)
            __asm__ volatile("" : "+r"(blut));
#endif
            const block_q8_0 * by = vy + (size_t) b * 4;
            const __m128 vd1[4] = {
                _mm_set1_ps(wt_fp16_to_fp32(by[0].d)),
                _mm_set1_ps(wt_fp16_to_fp32(by[1].d)),
                _mm_set1_ps(wt_fp16_to_fp32(by[2].d)),
                _mm_set1_ps(wt_fp16_to_fp32(by[3].d)),
            };
            __m128 subf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };

            for (int sb = 0; sb < 4; ++sb) {
                __m128i sub_ev = _mm_setzero_si128();
                __m128i sub_od = _mm_setzero_si128();
                for (int k = 0; k < 8; ++k) {
                    const __m128i w  = _mm_loadu_si128((const __m128i *) bx[b].qs[sb * 8 + k]);
                    const __m128i n0 = _mm_and_si128(w, m0F);
                    const __m128i n1 = _mm_and_si128(_mm_srli_epi16(w, 4), m0F);
                    wt_c16_lookup_add(n0, &blut[sb * 16 + k * 2 + 0], &sub_ev, &sub_od);
                    wt_c16_lookup_add(n1, &blut[sb * 16 + k * 2 + 1], &sub_ev, &sub_od);
                }
                wt_flush_i16_to_fp32(sub_ev, sub_od, vd1[sb], subf);
            }
            for (int g = 0; g < 4; ++g) {
                sumf[g] = wt_fmadd_ps(subf[g], wt_fp16x4_to_fp32(&bx[b].d[g * 4]), sumf[g]);
            }
        }
        for (int g = 0; g < 4; ++g) _mm_storeu_ps(s + col + g * 4, sumf[g]);
    }
#else
    for (int col = 0; col < nc; col += 16) {
        const struct block_pq2_0_c16x16 * bx = vx + (size_t) (col / 16) * nb;
        float sumf[16] = {};
        for (int b = 0; b < nb; ++b) {
            const struct wukong_c16_pair_lut * blut = lut + (size_t) b * 64;
            const block_q8_0 * by = vy + (size_t) b * 4;
            for (int r = 0; r < 16; ++r) {
                const float d0 = wt_fp16_to_fp32(bx[b].d[r]);
                for (int sb = 0; sb < 4; ++sb) {
                    int32_t isum = 0;
                    for (int k = 0; k < 8; ++k) {
                        const uint8_t w = bx[b].qs[sb * 8 + k][r];
                        const uint8_t n0 = w & 0x0Fu, n1 = w >> 4;
                        const struct wukong_c16_pair_lut & L0 = blut[sb * 16 + k * 2 + 0];
                        const struct wukong_c16_pair_lut & L1 = blut[sb * 16 + k * 2 + 1];
                        isum += (int16_t) ((uint16_t) L0.lo[n0] | ((uint16_t) L0.hi[n0] << 8));
                        isum += (int16_t) ((uint16_t) L1.lo[n1] | ((uint16_t) L1.hi[n1] << 8));
                    }
                    sumf[r] += d0 * wt_fp16_to_fp32(by[sb].d) * (float) isum;
                }
            }
        }
        for (int r = 0; r < 16; ++r) s[col + r] = sumf[r];
    }
#endif
}

void wukong_c16_gemv_tq2_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_tq2_0_c16x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c16_pair_lut * GGML_RESTRICT lut, int nc) {
    const int nb = n / QK_K;
#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const __m128i m0F = _mm_set1_epi8(0x0F);
    for (int col = 0; col < nc; col += 16) {
        const struct block_tq2_0_c16x16 * bx = vx + (size_t) (col / 16) * nb;
        __m128 sumf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };

        for (int b = 0; b < nb; ++b) {
            if (b + 1 < nb) _mm_prefetch((const char *) (bx + b + 1), _MM_HINT_NTA);
            const struct wukong_c16_pair_lut * blut = lut + (size_t) b * 128;
#if defined(__clang__) || defined(__GNUC__)
            __asm__ volatile("" : "+r"(blut));
#endif
            const __m128 vd1 = _mm_set1_ps(vy[b].d);
            __m128i iacc[4] = { _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128() };

            for (int half = 0; half < 2; ++half) {
                __m128i sub_ev = _mm_setzero_si128();
                __m128i sub_od = _mm_setzero_si128();
                for (int k = 0; k < 32; ++k) {
                    const __m128i w  = _mm_loadu_si128((const __m128i *) bx[b].qs[half * 32 + k]);
                    const __m128i n0 = _mm_and_si128(w, m0F);
                    const __m128i n1 = _mm_and_si128(_mm_srli_epi16(w, 4), m0F);
                    wt_c16_lookup_add(n0, &blut[half * 64 + k * 2 + 0], &sub_ev, &sub_od);
                    wt_c16_lookup_add(n1, &blut[half * 64 + k * 2 + 1], &sub_ev, &sub_od);
                }
                __m128i i0, i1, i2, i3;
                wt_cvtepi16_epi32_pair(sub_ev, &i0, &i1);
                wt_cvtepi16_epi32_pair(sub_od, &i2, &i3);
                iacc[0] = _mm_add_epi32(iacc[0], i0);
                iacc[1] = _mm_add_epi32(iacc[1], i1);
                iacc[2] = _mm_add_epi32(iacc[2], i2);
                iacc[3] = _mm_add_epi32(iacc[3], i3);
            }
            for (int g = 0; g < 4; ++g) {
                const __m128 vd0 = wt_fp16x4_to_fp32(&bx[b].d[g * 4]);
                sumf[g] = wt_fmadd_ps(_mm_mul_ps(vd0, vd1), _mm_cvtepi32_ps(iacc[g]), sumf[g]);
            }
        }
        for (int g = 0; g < 4; ++g) _mm_storeu_ps(s + col + g * 4, sumf[g]);
    }
#else
    for (int col = 0; col < nc; col += 16) {
        const struct block_tq2_0_c16x16 * bx = vx + (size_t) (col / 16) * nb;
        float sumf[16] = {};
        for (int b = 0; b < nb; ++b) {
            const struct wukong_c16_pair_lut * blut = lut + (size_t) b * 128;
            const float d1 = vy[b].d;
            for (int r = 0; r < 16; ++r) {
                int32_t isum = 0;
                for (int k = 0; k < 64; ++k) {
                    const uint8_t w = bx[b].qs[k][r];
                    const uint8_t n0 = w & 0x0Fu, n1 = w >> 4;
                    const struct wukong_c16_pair_lut & L0 = blut[k * 2 + 0];
                    const struct wukong_c16_pair_lut & L1 = blut[k * 2 + 1];
                    isum += (int16_t) ((uint16_t) L0.lo[n0] | ((uint16_t) L0.hi[n0] << 8));
                    isum += (int16_t) ((uint16_t) L1.lo[n1] | ((uint16_t) L1.hi[n1] << 8));
                }
                sumf[r] += wt_fp16_to_fp32(bx[b].d[r]) * d1 * (float) isum;
            }
        }
        for (int r = 0; r < 16; ++r) s[col + r] = sumf[r];
    }
#endif
}

// Strategy C Multi-Row GEMM (T=4 M-tiling, nc_tile=128 b-outer/col-inner so 4*2.75 KiB = 11 KiB LUT stays in L1D)
void wukong_c27_gemm_ptq1_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_ptq1_0_c27x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c27_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc) {
    int r0 = 0;
#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const int nb = n / QK_PTQ1_0;
    const int nc_tile = 128;
    for (; r0 + 4 <= nr; r0 += 4) {
        for (int col_base = 0; col_base < nc; col_base += nc_tile) {
            const int col_end = std::min(nc, col_base + nc_tile);
            for (int b = 0; b < nb; ++b) {
                const block_q8_0 * by0 = vy + (size_t) (r0 + 0) * vy_stride_blocks + (size_t) b * 4;
                const block_q8_0 * by1 = vy + (size_t) (r0 + 1) * vy_stride_blocks + (size_t) b * 4;
                const block_q8_0 * by2 = vy + (size_t) (r0 + 2) * vy_stride_blocks + (size_t) b * 4;
                const block_q8_0 * by3 = vy + (size_t) (r0 + 3) * vy_stride_blocks + (size_t) b * 4;
                const struct wukong_c27_triplet_lut * bl0 = luts + (size_t) (r0 + 0) * lut_stride + (size_t) b * 44;
                const struct wukong_c27_triplet_lut * bl1 = luts + (size_t) (r0 + 1) * lut_stride + (size_t) b * 44;
                const struct wukong_c27_triplet_lut * bl2 = luts + (size_t) (r0 + 2) * lut_stride + (size_t) b * 44;
                const struct wukong_c27_triplet_lut * bl3 = luts + (size_t) (r0 + 3) * lut_stride + (size_t) b * 44;
#if defined(__clang__) || defined(__GNUC__)
                __asm__ volatile("" : "+r"(bl0), "+r"(bl1), "+r"(bl2), "+r"(bl3));
#endif
                for (int col = col_base; col < col_end; col += 16) {
                    const struct block_ptq1_0_c27x16 * bx = vx + (size_t) (col / 16) * nb + b;
                    __m128i idx[44];
                    for (int o = 0; o < 5; ++o) wt_c27_unpack_oct_x16(bx->octs[o], &idx[o * 8]);
                    wt_c27_unpack_tail4_x16(bx->tail4, &idx[40]);

                    __m128 subf[4][4] = {};
                    for (int sb = 0; sb < 4; ++sb) {
                        __m128i ev0 = _mm_setzero_si128(), od0 = _mm_setzero_si128();
                        __m128i ev1 = _mm_setzero_si128(), od1 = _mm_setzero_si128();
                        __m128i ev2 = _mm_setzero_si128(), od2 = _mm_setzero_si128();
                        __m128i ev3 = _mm_setzero_si128(), od3 = _mm_setzero_si128();
                        const int base = sb * 11;
                        for (int k = 0; k < 11; ++k) {
                            wt_c27_lookup_add(idx[base + k], &bl0[base + k], &ev0, &od0);
                            wt_c27_lookup_add(idx[base + k], &bl1[base + k], &ev1, &od1);
                            wt_c27_lookup_add(idx[base + k], &bl2[base + k], &ev2, &od2);
                            wt_c27_lookup_add(idx[base + k], &bl3[base + k], &ev3, &od3);
                        }
                        wt_flush_i16_to_fp32(ev0, od0, _mm_set1_ps(wt_fp16_to_fp32(by0[sb].d)), subf[0]);
                        wt_flush_i16_to_fp32(ev1, od1, _mm_set1_ps(wt_fp16_to_fp32(by1[sb].d)), subf[1]);
                        wt_flush_i16_to_fp32(ev2, od2, _mm_set1_ps(wt_fp16_to_fp32(by2[sb].d)), subf[2]);
                        wt_flush_i16_to_fp32(ev3, od3, _mm_set1_ps(wt_fp16_to_fp32(by3[sb].d)), subf[3]);
                    }
                    for (int g = 0; g < 4; ++g) {
                        const __m128 vd0 = wt_fp16x4_to_fp32(&bx->d[g * 4]);
                        for (int t = 0; t < 4; ++t) {
                            float * dst = s + (size_t) (r0 + t) * bs + col + g * 4;
                            const __m128 prev = (b == 0) ? _mm_setzero_ps() : _mm_loadu_ps(dst);
                            _mm_storeu_ps(dst, wt_fmadd_ps(subf[t][g], vd0, prev));
                        }
                    }
                }
            }
        }
    }
#endif
    for (; r0 < nr; ++r0) {
        wukong_c27_gemv_ptq1_0_x16(n, s + (size_t) r0 * bs, vx,
            vy + (size_t) r0 * vy_stride_blocks, luts + (size_t) r0 * lut_stride, nc);
    }
}

void wukong_c27_gemm_tq1_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq1_0_c27x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c27_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc) {
    for (int r0 = 0; r0 < nr; ++r0) {
        wukong_c27_gemv_tq1_0_x16(n, s + (size_t) r0 * bs, vx,
            vy + (size_t) r0 * vy_stride_blocks, luts + (size_t) r0 * lut_stride, nc);
    }
}

void wukong_c16_gemm_q2_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_q2_0_c16x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c16_pair_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc) {
    for (int r0 = 0; r0 < nr; ++r0) {
        wukong_c16_gemv_q2_0_x16(n, s + (size_t) r0 * bs, vx,
            vy + (size_t) r0 * vy_stride_blocks, luts + (size_t) r0 * lut_stride, nc);
    }
}

void wukong_c16_gemm_pq2_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_pq2_0_c16x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c16_pair_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc) {
    int r0 = 0;
#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const int nb = n / QK_PQ2_0;
    const __m128i m0F = _mm_set1_epi8(0x0F);
    for (; r0 + 4 <= nr; r0 += 4) {
        for (int col = 0; col < nc; col += 16) {
            const struct block_pq2_0_c16x16 * bx = vx + (size_t) (col / 16) * nb;
            __m128 sumf[4][4] = {};

            for (int b = 0; b < nb; ++b) {
                if (b + 2 < nb) _mm_prefetch((const char *) (bx + b + 2), _MM_HINT_NTA);
                const block_q8_0 * by0 = vy + (size_t) (r0 + 0) * vy_stride_blocks + (size_t) b * 4;
                const block_q8_0 * by1 = vy + (size_t) (r0 + 1) * vy_stride_blocks + (size_t) b * 4;
                const block_q8_0 * by2 = vy + (size_t) (r0 + 2) * vy_stride_blocks + (size_t) b * 4;
                const block_q8_0 * by3 = vy + (size_t) (r0 + 3) * vy_stride_blocks + (size_t) b * 4;
                const struct wukong_c16_pair_lut * bl0 = luts + (size_t) (r0 + 0) * lut_stride + (size_t) b * 64;
                const struct wukong_c16_pair_lut * bl1 = luts + (size_t) (r0 + 1) * lut_stride + (size_t) b * 64;
                const struct wukong_c16_pair_lut * bl2 = luts + (size_t) (r0 + 2) * lut_stride + (size_t) b * 64;
                const struct wukong_c16_pair_lut * bl3 = luts + (size_t) (r0 + 3) * lut_stride + (size_t) b * 64;
#if defined(__clang__) || defined(__GNUC__)
                __asm__ volatile("" : "+r"(bl0), "+r"(bl1), "+r"(bl2), "+r"(bl3));
#endif
                __m128 subf[4][4] = {};
                for (int sb = 0; sb < 4; ++sb) {
                    __m128i ev0 = _mm_setzero_si128(), od0 = _mm_setzero_si128();
                    __m128i ev1 = _mm_setzero_si128(), od1 = _mm_setzero_si128();
                    __m128i ev2 = _mm_setzero_si128(), od2 = _mm_setzero_si128();
                    __m128i ev3 = _mm_setzero_si128(), od3 = _mm_setzero_si128();
                    for (int k = 0; k < 8; ++k) {
                        const __m128i w  = _mm_loadu_si128((const __m128i *) bx[b].qs[sb * 8 + k]);
                        const __m128i n0 = _mm_and_si128(w, m0F);
                        const __m128i n1 = _mm_and_si128(_mm_srli_epi16(w, 4), m0F);
                        const int l0 = sb * 16 + k * 2 + 0;
                        const int l1 = sb * 16 + k * 2 + 1;
                        wt_c16_lookup_add(n0, &bl0[l0], &ev0, &od0); wt_c16_lookup_add(n1, &bl0[l1], &ev0, &od0);
                        wt_c16_lookup_add(n0, &bl1[l0], &ev1, &od1); wt_c16_lookup_add(n1, &bl1[l1], &ev1, &od1);
                        wt_c16_lookup_add(n0, &bl2[l0], &ev2, &od2); wt_c16_lookup_add(n1, &bl2[l1], &ev2, &od2);
                        wt_c16_lookup_add(n0, &bl3[l0], &ev3, &od3); wt_c16_lookup_add(n1, &bl3[l1], &ev3, &od3);
                    }
                    wt_flush_i16_to_fp32(ev0, od0, _mm_set1_ps(wt_fp16_to_fp32(by0[sb].d)), subf[0]);
                    wt_flush_i16_to_fp32(ev1, od1, _mm_set1_ps(wt_fp16_to_fp32(by1[sb].d)), subf[1]);
                    wt_flush_i16_to_fp32(ev2, od2, _mm_set1_ps(wt_fp16_to_fp32(by2[sb].d)), subf[2]);
                    wt_flush_i16_to_fp32(ev3, od3, _mm_set1_ps(wt_fp16_to_fp32(by3[sb].d)), subf[3]);
                }
                for (int g = 0; g < 4; ++g) {
                    const __m128 vd0 = wt_fp16x4_to_fp32(&bx[b].d[g * 4]);
                    for (int t = 0; t < 4; ++t) {
                        sumf[t][g] = wt_fmadd_ps(subf[t][g], vd0, sumf[t][g]);
                    }
                }
            }
            for (int t = 0; t < 4; ++t) {
                for (int g = 0; g < 4; ++g) {
                    _mm_storeu_ps(s + (size_t) (r0 + t) * bs + col + g * 4, sumf[t][g]);
                }
            }
        }
    }
#endif
    for (; r0 < nr; ++r0) {
        wukong_c16_gemv_pq2_0_x16(n, s + (size_t) r0 * bs, vx,
            vy + (size_t) r0 * vy_stride_blocks, luts + (size_t) r0 * lut_stride, nc);
    }
}

void wukong_c16_gemm_tq2_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq2_0_c16x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c16_pair_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc) {
    for (int r0 = 0; r0 < nr; ++r0) {
        wukong_c16_gemv_tq2_0_x16(n, s + (size_t) r0 * bs, vx,
            vy + (size_t) r0 * vy_stride_blocks, luts + (size_t) r0 * lut_stride, nc);
    }
}

// ============================================================================

// ============================================================================
// Hardware-Aware N-D Super-Tiled GEMV / GEMM Kernels (st4 x16 & st8 4x4)
// ============================================================================

static inline void wt_prefetch(const void * p, int lmhead_stream) {
#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    if (lmhead_stream) {
        _mm_prefetch((const char *) p, _MM_HINT_NTA);
    } else {
        _mm_prefetch((const char *) p, _MM_HINT_T0);
    }
#else
    GGML_UNUSED(p);
    GGML_UNUSED(lmhead_stream);
#endif
}

void wukong_c27_gemv_ptq1_0_x16_st4(
    int n, float * GGML_RESTRICT s, const struct block_ptq1_0_c27x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, const struct wukong_c27_triplet_lut * GGML_RESTRICT lut,
    int nc, int lmhead_stream) {
    const int nb = n / QK_PTQ1_0;
    const int n_st = nc / 64;
#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    for (int st = 0; st < n_st; ++st) {
        const int col_base = st * 64;
        for (int b = 0; b < nb; ++b) {
            const struct block_ptq1_0_c27x16 * bx_st = vx + ((size_t) st * nb + b) * 4;
            if (b + 1 < nb) {
                wt_prefetch(bx_st + 4, lmhead_stream);
                wt_prefetch(bx_st + 5, lmhead_stream);
            }
            const struct wukong_c27_triplet_lut * blut = lut + (size_t) b * 44;
            const block_q8_0 * by = vy + (size_t) b * 4;
            const __m128 vd1[4] = {
                _mm_set1_ps(wt_fp16_to_fp32(by[0].d)),
                _mm_set1_ps(wt_fp16_to_fp32(by[1].d)),
                _mm_set1_ps(wt_fp16_to_fp32(by[2].d)),
                _mm_set1_ps(wt_fp16_to_fp32(by[3].d)),
            };
            for (int pi = 0; pi < 4; ++pi) {
                const struct block_ptq1_0_c27x16 * bx = bx_st + pi;
                const struct wukong_c27_triplet_lut * blut_col = blut;
#if defined(__clang__) || defined(__GNUC__)
                __asm__ volatile("" : "+r"(blut_col));
#endif
                __m128 subf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                wt_c27_stream_ptq1_block(bx, blut_col, vd1, subf);
                const int col = col_base + pi * 16;
                for (int g = 0; g < 4; ++g) {
                    const __m128 vd0  = wt_fp16x4_to_fp32(&bx->d[g * 4]);
                    const __m128 prev = (b == 0) ? _mm_setzero_ps() : _mm_loadu_ps(s + col + g * 4);
                    _mm_storeu_ps(s + col + g * 4, wt_fmadd_ps(subf[g], vd0, prev));
                }
            }
        }
    }
#else
    GGML_UNUSED(lmhead_stream);
    for (int st = 0; st < n_st; ++st) {
        const int col_base = st * 64;
        float sumf[64] = {};
        for (int b = 0; b < nb; ++b) {
            const struct block_ptq1_0_c27x16 * bx_st = vx + ((size_t) st * nb + b) * 4;
            const struct wukong_c27_triplet_lut * blut = lut + (size_t) b * 44;
            const block_q8_0 * by = vy + (size_t) b * 4;
            for (int pi = 0; pi < 4; ++pi) {
                const struct block_ptq1_0_c27x16 & bx = bx_st[pi];
                uint8_t idx[16][44];
                for (int r = 0; r < 16; ++r) {
                    for (int o = 0; o < 5; ++o) c27_unpack_oct_row(bx.octs[o], r, &idx[r][o * 8]);
                    c27_unpack_tail4_row(bx.tail4, r, &idx[r][40]);
                }
                for (int r = 0; r < 16; ++r) {
                    const float d0 = wt_fp16_to_fp32(bx.d[r]);
                    for (int sb = 0; sb < 4; ++sb) {
                        int32_t isum = 0;
                        for (int k = 0; k < 11; ++k) {
                            const struct wukong_c27_triplet_lut & L = blut[sb * 11 + k];
                            const uint8_t ix = idx[r][sb * 11 + k];
                            isum += (int16_t) ((uint16_t) L.lo[ix] | ((uint16_t) L.hi[ix] << 8));
                        }
                        sumf[pi * 16 + r] += d0 * wt_fp16_to_fp32(by[sb].d) * (float) isum;
                    }
                }
            }
        }
        for (int r = 0; r < 64; ++r) s[col_base + r] = sumf[r];
    }
#endif
}

void wukong_c27_gemm_ptq1_0_x16_st4(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_ptq1_0_c27x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c27_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc) {
    int r0 = 0;
#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const int nb = n / QK_PTQ1_0;
    const int n_st = nc / 64;
    for (; r0 + 4 <= nr; r0 += 4) {
        for (int st = 0; st < n_st; ++st) {
            const int col_base = st * 64;
            for (int b = 0; b < nb; ++b) {
                const struct block_ptq1_0_c27x16 * bx_st = vx + ((size_t) st * nb + b) * 4;
                const block_q8_0 * by0 = vy + (size_t) (r0 + 0) * vy_stride_blocks + (size_t) b * 4;
                const block_q8_0 * by1 = vy + (size_t) (r0 + 1) * vy_stride_blocks + (size_t) b * 4;
                const block_q8_0 * by2 = vy + (size_t) (r0 + 2) * vy_stride_blocks + (size_t) b * 4;
                const block_q8_0 * by3 = vy + (size_t) (r0 + 3) * vy_stride_blocks + (size_t) b * 4;
                const struct wukong_c27_triplet_lut * bl0 = luts + (size_t) (r0 + 0) * lut_stride + (size_t) b * 44;
                const struct wukong_c27_triplet_lut * bl1 = luts + (size_t) (r0 + 1) * lut_stride + (size_t) b * 44;
                const struct wukong_c27_triplet_lut * bl2 = luts + (size_t) (r0 + 2) * lut_stride + (size_t) b * 44;
                const struct wukong_c27_triplet_lut * bl3 = luts + (size_t) (r0 + 3) * lut_stride + (size_t) b * 44;
#if defined(__clang__) || defined(__GNUC__)
                __asm__ volatile("" : "+r"(bl0), "+r"(bl1), "+r"(bl2), "+r"(bl3));
#endif
                for (int pi = 0; pi < 4; ++pi) {
                    const struct block_ptq1_0_c27x16 * bx = bx_st + pi;
                    __m128i idx[44];
                    for (int o = 0; o < 5; ++o) wt_c27_unpack_oct_x16(bx->octs[o], &idx[o * 8]);
                    wt_c27_unpack_tail4_x16(bx->tail4, &idx[40]);

                    __m128 subf[4][4] = {};
                    for (int sb = 0; sb < 4; ++sb) {
                        __m128i ev0 = _mm_setzero_si128(), od0 = _mm_setzero_si128();
                        __m128i ev1 = _mm_setzero_si128(), od1 = _mm_setzero_si128();
                        __m128i ev2 = _mm_setzero_si128(), od2 = _mm_setzero_si128();
                        __m128i ev3 = _mm_setzero_si128(), od3 = _mm_setzero_si128();
                        const int base = sb * 11;
                        for (int k = 0; k < 11; ++k) {
                            wt_c27_lookup_add(idx[base + k], &bl0[base + k], &ev0, &od0);
                            wt_c27_lookup_add(idx[base + k], &bl1[base + k], &ev1, &od1);
                            wt_c27_lookup_add(idx[base + k], &bl2[base + k], &ev2, &od2);
                            wt_c27_lookup_add(idx[base + k], &bl3[base + k], &ev3, &od3);
                        }
                        wt_flush_i16_to_fp32(ev0, od0, _mm_set1_ps(wt_fp16_to_fp32(by0[sb].d)), subf[0]);
                        wt_flush_i16_to_fp32(ev1, od1, _mm_set1_ps(wt_fp16_to_fp32(by1[sb].d)), subf[1]);
                        wt_flush_i16_to_fp32(ev2, od2, _mm_set1_ps(wt_fp16_to_fp32(by2[sb].d)), subf[2]);
                        wt_flush_i16_to_fp32(ev3, od3, _mm_set1_ps(wt_fp16_to_fp32(by3[sb].d)), subf[3]);
                    }
                    const int col = col_base + pi * 16;
                    for (int g = 0; g < 4; ++g) {
                        const __m128 vd0 = wt_fp16x4_to_fp32(&bx->d[g * 4]);
                        for (int t = 0; t < 4; ++t) {
                            float * dst = s + (size_t) (r0 + t) * bs + col + g * 4;
                            const __m128 prev = (b == 0) ? _mm_setzero_ps() : _mm_loadu_ps(dst);
                            _mm_storeu_ps(dst, wt_fmadd_ps(subf[t][g], vd0, prev));
                        }
                    }
                }
            }
        }
    }
#endif
    for (; r0 < nr; ++r0) {
        wukong_c27_gemv_ptq1_0_x16_st4(n, s + (size_t) r0 * bs, vx,
            vy + (size_t) r0 * vy_stride_blocks, luts + (size_t) r0 * lut_stride, nc, 0);
    }
}

void wukong_c27_gemv_tq1_0_x16_st4(
    int n, float * GGML_RESTRICT s, const struct block_tq1_0_c27x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c27_triplet_lut * GGML_RESTRICT lut,
    int nc, int lmhead_stream) {
    const int nb = n / QK_K;
    const int n_st = nc / 64;
    for (int st = 0; st < n_st; ++st) {
        const int col_base = st * 64;
        for (int b = 0; b < nb; ++b) {
            const struct block_tq1_0_c27x16 * bx_st = vx + ((size_t) st * nb + b) * 4;
            const struct wukong_c27_triplet_lut * blut = lut + (size_t) b * 86;
#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
            if (b + 1 < nb) {
                wt_prefetch(bx_st + 4, lmhead_stream);
            }
            const __m128 vd1 = _mm_set1_ps(vy[b].d);
            for (int pi = 0; pi < 4; ++pi) {
                const struct block_tq1_0_c27x16 * bx = bx_st + pi;
                __m128i iacc[4] = { _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128() };
                for (int half = 0; half < 2; ++half) {
                    __m128i sub_ev = _mm_setzero_si128();
                    __m128i sub_od = _mm_setzero_si128();
                    if (half == 0) {
                        for (int o = 0; o < 5; ++o) {
                            __m128i idx[8];
                            wt_c27_unpack_oct_x16(bx->octs[o], idx);
                            for (int k = 0; k < 8; ++k) wt_c27_lookup_add(idx[k], &blut[o * 8 + k], &sub_ev, &sub_od);
                        }
                        __m128i idx5[8];
                        wt_c27_unpack_oct_x16(bx->octs[5], idx5);
                        for (int k = 0; k < 3; ++k) wt_c27_lookup_add(idx5[k], &blut[40 + k], &sub_ev, &sub_od);
                    } else {
                        __m128i idx5[8];
                        wt_c27_unpack_oct_x16(bx->octs[5], idx5);
                        for (int k = 3; k < 8; ++k) wt_c27_lookup_add(idx5[k], &blut[40 + k], &sub_ev, &sub_od);
                        for (int o = 6; o < 10; ++o) {
                            __m128i idx[8];
                            wt_c27_unpack_oct_x16(bx->octs[o], idx);
                            for (int k = 0; k < 8; ++k) wt_c27_lookup_add(idx[k], &blut[o * 8 + k], &sub_ev, &sub_od);
                        }
                        __m128i idxt[6];
                        wt_c27_unpack_tail6_x16(bx->tail6, idxt);
                        for (int k = 0; k < 6; ++k) wt_c27_lookup_add(idxt[k], &blut[80 + k], &sub_ev, &sub_od);
                    }
                    __m128i i0, i1, i2, i3;
                    wt_cvtepi16_epi32_pair(sub_ev, &i0, &i1);
                    wt_cvtepi16_epi32_pair(sub_od, &i2, &i3);
                    iacc[0] = _mm_add_epi32(iacc[0], i0);
                    iacc[1] = _mm_add_epi32(iacc[1], i1);
                    iacc[2] = _mm_add_epi32(iacc[2], i2);
                    iacc[3] = _mm_add_epi32(iacc[3], i3);
                }
                const int col = col_base + pi * 16;
                for (int g = 0; g < 4; ++g) {
                    const __m128 vd0  = wt_fp16x4_to_fp32(&bx->d[g * 4]);
                    const __m128 prev = (b == 0) ? _mm_setzero_ps() : _mm_loadu_ps(s + col + g * 4);
                    _mm_storeu_ps(s + col + g * 4, wt_fmadd_ps(_mm_mul_ps(vd0, vd1), _mm_cvtepi32_ps(iacc[g]), prev));
                }
            }
#else
            GGML_UNUSED(lmhead_stream);
            const float d1 = vy[b].d;
            for (int pi = 0; pi < 4; ++pi) {
                const struct block_tq1_0_c27x16 & bx = bx_st[pi];
                const int col = col_base + pi * 16;
                for (int r = 0; r < 16; ++r) {
                    uint8_t idx[86];
                    for (int o = 0; o < 10; ++o) c27_unpack_oct_row(bx.octs[o], r, &idx[o * 8]);
                    c27_unpack_tail6_row(bx.tail6, r, &idx[80]);
                    int32_t isum = 0;
                    for (int k = 0; k < 86; ++k) {
                        const struct wukong_c27_triplet_lut & L = blut[k];
                        const uint8_t ix = idx[k];
                        isum += (int16_t) ((uint16_t) L.lo[ix] | ((uint16_t) L.hi[ix] << 8));
                    }
                    const float prev = (b == 0) ? 0.0f : s[col + r];
                    s[col + r] = prev + wt_fp16_to_fp32(bx.d[r]) * d1 * (float) isum;
                }
            }
#endif
        }
    }
}

void wukong_c27_gemm_tq1_0_x16_st4(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq1_0_c27x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c27_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc) {
    for (int r0 = 0; r0 < nr; ++r0) {
        wukong_c27_gemv_tq1_0_x16_st4(n, s + (size_t) r0 * bs, vx,
            vy + (size_t) r0 * vy_stride_blocks, luts + (size_t) r0 * lut_stride, nc, 0);
    }
}

void wukong_c16_gemv_q2_0_x16_st4(
    int n, float * GGML_RESTRICT s, const struct block_q2_0_c16x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, const struct wukong_c16_pair_lut * GGML_RESTRICT lut,
    int nc, int lmhead_stream) {
    const int nb = n / QK2_0;
    const int n_st = nc / 64;
#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const __m128i m0F = _mm_set1_epi8(0x0F);
    for (int st = 0; st < n_st; ++st) {
        const int col_base = st * 64;
        for (int b = 0; b < nb; ++b) {
            const struct block_q2_0_c16x16 * bx_st = vx + ((size_t) st * nb + b) * 4;
            if (b + 1 < nb) wt_prefetch(bx_st + 4, lmhead_stream);
            const struct wukong_c16_pair_lut * blut = lut + (size_t) b * 32;
            const block_q8_0 * by = vy + (size_t) b * 2;
            const __m128 vd1[2] = {
                _mm_set1_ps(wt_fp16_to_fp32(by[0].d)),
                _mm_set1_ps(wt_fp16_to_fp32(by[1].d)),
            };
            for (int pi = 0; pi < 4; ++pi) {
                const struct block_q2_0_c16x16 * bx = bx_st + pi;
                __m128 subf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                for (int sb = 0; sb < 2; ++sb) {
                    __m128i sub_ev = _mm_setzero_si128(), sub_od = _mm_setzero_si128();
                    for (int k = 0; k < 8; ++k) {
                        const __m128i w  = _mm_loadu_si128((const __m128i *) bx->qs[sb * 8 + k]);
                        const __m128i n0 = _mm_and_si128(w, m0F);
                        const __m128i n1 = _mm_and_si128(_mm_srli_epi16(w, 4), m0F);
                        wt_c16_lookup_add(n0, &blut[sb * 16 + k * 2 + 0], &sub_ev, &sub_od);
                        wt_c16_lookup_add(n1, &blut[sb * 16 + k * 2 + 1], &sub_ev, &sub_od);
                    }
                    wt_flush_i16_to_fp32(sub_ev, sub_od, vd1[sb], subf);
                }
                const int col = col_base + pi * 16;
                for (int g = 0; g < 4; ++g) {
                    const __m128 prev = (b == 0) ? _mm_setzero_ps() : _mm_loadu_ps(s + col + g * 4);
                    _mm_storeu_ps(s + col + g * 4, wt_fmadd_ps(subf[g], wt_fp16x4_to_fp32(&bx->d[g * 4]), prev));
                }
            }
        }
    }
#else
    GGML_UNUSED(lmhead_stream);
    for (int st = 0; st < n_st; ++st) {
        const int col_base = st * 64;
        float sumf[64] = {};
        for (int b = 0; b < nb; ++b) {
            const struct block_q2_0_c16x16 * bx_st = vx + ((size_t) st * nb + b) * 4;
            const struct wukong_c16_pair_lut * blut = lut + (size_t) b * 32;
            const block_q8_0 * by = vy + (size_t) b * 2;
            for (int pi = 0; pi < 4; ++pi) {
                const struct block_q2_0_c16x16 & bx = bx_st[pi];
                for (int r = 0; r < 16; ++r) {
                    const float d0 = wt_fp16_to_fp32(bx.d[r]);
                    for (int sb = 0; sb < 2; ++sb) {
                        int32_t isum = 0;
                        for (int k = 0; k < 8; ++k) {
                            const uint8_t w = bx.qs[sb * 8 + k][r];
                            const uint8_t n0 = w & 0x0Fu, n1 = w >> 4;
                            const struct wukong_c16_pair_lut & L0 = blut[sb * 16 + k * 2 + 0];
                            const struct wukong_c16_pair_lut & L1 = blut[sb * 16 + k * 2 + 1];
                            isum += (int16_t) ((uint16_t) L0.lo[n0] | ((uint16_t) L0.hi[n0] << 8));
                            isum += (int16_t) ((uint16_t) L1.lo[n1] | ((uint16_t) L1.hi[n1] << 8));
                        }
                        sumf[pi * 16 + r] += d0 * wt_fp16_to_fp32(by[sb].d) * (float) isum;
                    }
                }
            }
        }
        for (int r = 0; r < 64; ++r) s[col_base + r] = sumf[r];
    }
#endif
}

void wukong_c16_gemm_q2_0_x16_st4(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_q2_0_c16x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c16_pair_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc) {
    for (int r0 = 0; r0 < nr; ++r0) {
        wukong_c16_gemv_q2_0_x16_st4(n, s + (size_t) r0 * bs, vx,
            vy + (size_t) r0 * vy_stride_blocks, luts + (size_t) r0 * lut_stride, nc, 0);
    }
}

void wukong_c16_gemv_pq2_0_x16_st4(
    int n, float * GGML_RESTRICT s, const struct block_pq2_0_c16x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, const struct wukong_c16_pair_lut * GGML_RESTRICT lut,
    int nc, int lmhead_stream) {
    const int nb = n / QK_PQ2_0;
    const int n_st = nc / 64;
#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const __m128i m0F = _mm_set1_epi8(0x0F);
    for (int st = 0; st < n_st; ++st) {
        const int col_base = st * 64;
        for (int b = 0; b < nb; ++b) {
            const struct block_pq2_0_c16x16 * bx_st = vx + ((size_t) st * nb + b) * 4;
            if (b + 1 < nb) {
                wt_prefetch(bx_st + 4, lmhead_stream);
                wt_prefetch(bx_st + 5, lmhead_stream);
            }
            const struct wukong_c16_pair_lut * blut = lut + (size_t) b * 64;
#if defined(__clang__) || defined(__GNUC__)
            __asm__ volatile("" : "+r"(blut));
#endif
            const block_q8_0 * by = vy + (size_t) b * 4;
            const __m128 vd1[4] = {
                _mm_set1_ps(wt_fp16_to_fp32(by[0].d)),
                _mm_set1_ps(wt_fp16_to_fp32(by[1].d)),
                _mm_set1_ps(wt_fp16_to_fp32(by[2].d)),
                _mm_set1_ps(wt_fp16_to_fp32(by[3].d)),
            };
            for (int pi = 0; pi < 4; ++pi) {
                const struct block_pq2_0_c16x16 * bx = bx_st + pi;
                __m128 subf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                for (int sb = 0; sb < 4; ++sb) {
                    __m128i sub_ev = _mm_setzero_si128(), sub_od = _mm_setzero_si128();
                    for (int k = 0; k < 8; ++k) {
                        const __m128i w  = _mm_loadu_si128((const __m128i *) bx->qs[sb * 8 + k]);
                        const __m128i n0 = _mm_and_si128(w, m0F);
                        const __m128i n1 = _mm_and_si128(_mm_srli_epi16(w, 4), m0F);
                        wt_c16_lookup_add(n0, &blut[sb * 16 + k * 2 + 0], &sub_ev, &sub_od);
                        wt_c16_lookup_add(n1, &blut[sb * 16 + k * 2 + 1], &sub_ev, &sub_od);
                    }
                    wt_flush_i16_to_fp32(sub_ev, sub_od, vd1[sb], subf);
                }
                const int col = col_base + pi * 16;
                for (int g = 0; g < 4; ++g) {
                    const __m128 prev = (b == 0) ? _mm_setzero_ps() : _mm_loadu_ps(s + col + g * 4);
                    _mm_storeu_ps(s + col + g * 4, wt_fmadd_ps(subf[g], wt_fp16x4_to_fp32(&bx->d[g * 4]), prev));
                }
            }
        }
    }
#else
    GGML_UNUSED(lmhead_stream);
    for (int st = 0; st < n_st; ++st) {
        const int col_base = st * 64;
        float sumf[64] = {};
        for (int b = 0; b < nb; ++b) {
            const struct block_pq2_0_c16x16 * bx_st = vx + ((size_t) st * nb + b) * 4;
            const struct wukong_c16_pair_lut * blut = lut + (size_t) b * 64;
            const block_q8_0 * by = vy + (size_t) b * 4;
            for (int pi = 0; pi < 4; ++pi) {
                const struct block_pq2_0_c16x16 & bx = bx_st[pi];
                for (int r = 0; r < 16; ++r) {
                    const float d0 = wt_fp16_to_fp32(bx.d[r]);
                    for (int sb = 0; sb < 4; ++sb) {
                        int32_t isum = 0;
                        for (int k = 0; k < 8; ++k) {
                            const uint8_t w = bx.qs[sb * 8 + k][r];
                            const uint8_t n0 = w & 0x0Fu, n1 = w >> 4;
                            const struct wukong_c16_pair_lut & L0 = blut[sb * 16 + k * 2 + 0];
                            const struct wukong_c16_pair_lut & L1 = blut[sb * 16 + k * 2 + 1];
                            isum += (int16_t) ((uint16_t) L0.lo[n0] | ((uint16_t) L0.hi[n0] << 8));
                            isum += (int16_t) ((uint16_t) L1.lo[n1] | ((uint16_t) L1.hi[n1] << 8));
                        }
                        sumf[pi * 16 + r] += d0 * wt_fp16_to_fp32(by[sb].d) * (float) isum;
                    }
                }
            }
        }
        for (int r = 0; r < 64; ++r) s[col_base + r] = sumf[r];
    }
#endif
}

void wukong_c16_gemm_pq2_0_x16_st4(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_pq2_0_c16x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c16_pair_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc) {
    int r0 = 0;
#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const int nb = n / QK_PQ2_0;
    const int n_st = nc / 64;
    const __m128i m0F = _mm_set1_epi8(0x0F);
    for (; r0 + 4 <= nr; r0 += 4) {
        for (int st = 0; st < n_st; ++st) {
            const int col_base = st * 64;
            for (int b = 0; b < nb; ++b) {
                const struct block_pq2_0_c16x16 * bx_st = vx + ((size_t) st * nb + b) * 4;
                if (b + 1 < nb) _mm_prefetch((const char *) (bx_st + 4), _MM_HINT_T0);
                const block_q8_0 * by0 = vy + (size_t) (r0 + 0) * vy_stride_blocks + (size_t) b * 4;
                const block_q8_0 * by1 = vy + (size_t) (r0 + 1) * vy_stride_blocks + (size_t) b * 4;
                const block_q8_0 * by2 = vy + (size_t) (r0 + 2) * vy_stride_blocks + (size_t) b * 4;
                const block_q8_0 * by3 = vy + (size_t) (r0 + 3) * vy_stride_blocks + (size_t) b * 4;
                const struct wukong_c16_pair_lut * bl0 = luts + (size_t) (r0 + 0) * lut_stride + (size_t) b * 64;
                const struct wukong_c16_pair_lut * bl1 = luts + (size_t) (r0 + 1) * lut_stride + (size_t) b * 64;
                const struct wukong_c16_pair_lut * bl2 = luts + (size_t) (r0 + 2) * lut_stride + (size_t) b * 64;
                const struct wukong_c16_pair_lut * bl3 = luts + (size_t) (r0 + 3) * lut_stride + (size_t) b * 64;
#if defined(__clang__) || defined(__GNUC__)
                __asm__ volatile("" : "+r"(bl0), "+r"(bl1), "+r"(bl2), "+r"(bl3));
#endif
                for (int pi = 0; pi < 4; ++pi) {
                    const struct block_pq2_0_c16x16 * bx = bx_st + pi;
                    __m128 subf[4][4] = {};
                    for (int sb = 0; sb < 4; ++sb) {
                        __m128i ev0 = _mm_setzero_si128(), od0 = _mm_setzero_si128();
                        __m128i ev1 = _mm_setzero_si128(), od1 = _mm_setzero_si128();
                        __m128i ev2 = _mm_setzero_si128(), od2 = _mm_setzero_si128();
                        __m128i ev3 = _mm_setzero_si128(), od3 = _mm_setzero_si128();
                        for (int k = 0; k < 8; ++k) {
                            const __m128i w  = _mm_loadu_si128((const __m128i *) bx->qs[sb * 8 + k]);
                            const __m128i n0 = _mm_and_si128(w, m0F);
                            const __m128i n1 = _mm_and_si128(_mm_srli_epi16(w, 4), m0F);
                            const int l0 = sb * 16 + k * 2 + 0;
                            const int l1 = sb * 16 + k * 2 + 1;
                            wt_c16_lookup_add(n0, &bl0[l0], &ev0, &od0); wt_c16_lookup_add(n1, &bl0[l1], &ev0, &od0);
                            wt_c16_lookup_add(n0, &bl1[l0], &ev1, &od1); wt_c16_lookup_add(n1, &bl1[l1], &ev1, &od1);
                            wt_c16_lookup_add(n0, &bl2[l0], &ev2, &od2); wt_c16_lookup_add(n1, &bl2[l1], &ev2, &od2);
                            wt_c16_lookup_add(n0, &bl3[l0], &ev3, &od3); wt_c16_lookup_add(n1, &bl3[l1], &ev3, &od3);
                        }
                        wt_flush_i16_to_fp32(ev0, od0, _mm_set1_ps(wt_fp16_to_fp32(by0[sb].d)), subf[0]);
                        wt_flush_i16_to_fp32(ev1, od1, _mm_set1_ps(wt_fp16_to_fp32(by1[sb].d)), subf[1]);
                        wt_flush_i16_to_fp32(ev2, od2, _mm_set1_ps(wt_fp16_to_fp32(by2[sb].d)), subf[2]);
                        wt_flush_i16_to_fp32(ev3, od3, _mm_set1_ps(wt_fp16_to_fp32(by3[sb].d)), subf[3]);
                    }
                    const int col = col_base + pi * 16;
                    for (int g = 0; g < 4; ++g) {
                        const __m128 vd0 = wt_fp16x4_to_fp32(&bx->d[g * 4]);
                        for (int t = 0; t < 4; ++t) {
                            float * dst = s + (size_t) (r0 + t) * bs + col + g * 4;
                            const __m128 prev = (b == 0) ? _mm_setzero_ps() : _mm_loadu_ps(dst);
                            _mm_storeu_ps(dst, wt_fmadd_ps(subf[t][g], vd0, prev));
                        }
                    }
                }
            }
        }
    }
#endif
    for (; r0 < nr; ++r0) {
        wukong_c16_gemv_pq2_0_x16_st4(n, s + (size_t) r0 * bs, vx,
            vy + (size_t) r0 * vy_stride_blocks, luts + (size_t) r0 * lut_stride, nc, 0);
    }
}

void wukong_c16_gemv_tq2_0_x16_st4(
    int n, float * GGML_RESTRICT s, const struct block_tq2_0_c16x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c16_pair_lut * GGML_RESTRICT lut,
    int nc, int lmhead_stream) {
    const int nb = n / QK_K;
    const int n_st = nc / 64;
    for (int st = 0; st < n_st; ++st) {
        const int col_base = st * 64;
        for (int b = 0; b < nb; ++b) {
            const struct block_tq2_0_c16x16 * bx_st = vx + ((size_t) st * nb + b) * 4;
            const struct wukong_c16_pair_lut * blut = lut + (size_t) b * 128;
#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
            if (b + 1 < nb) wt_prefetch(bx_st + 4, lmhead_stream);
            const __m128i m0F = _mm_set1_epi8(0x0F);
            const __m128 vd1 = _mm_set1_ps(vy[b].d);
            for (int pi = 0; pi < 4; ++pi) {
                const struct block_tq2_0_c16x16 * bx = bx_st + pi;
                __m128i iacc[4] = { _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128() };
                for (int half = 0; half < 2; ++half) {
                    __m128i sub_ev = _mm_setzero_si128(), sub_od = _mm_setzero_si128();
                    for (int k = 0; k < 32; ++k) {
                        const __m128i w  = _mm_loadu_si128((const __m128i *) bx->qs[half * 32 + k]);
                        const __m128i n0 = _mm_and_si128(w, m0F);
                        const __m128i n1 = _mm_and_si128(_mm_srli_epi16(w, 4), m0F);
                        wt_c16_lookup_add(n0, &blut[half * 64 + k * 2 + 0], &sub_ev, &sub_od);
                        wt_c16_lookup_add(n1, &blut[half * 64 + k * 2 + 1], &sub_ev, &sub_od);
                    }
                    __m128i i0, i1, i2, i3;
                    wt_cvtepi16_epi32_pair(sub_ev, &i0, &i1);
                    wt_cvtepi16_epi32_pair(sub_od, &i2, &i3);
                    iacc[0] = _mm_add_epi32(iacc[0], i0);
                    iacc[1] = _mm_add_epi32(iacc[1], i1);
                    iacc[2] = _mm_add_epi32(iacc[2], i2);
                    iacc[3] = _mm_add_epi32(iacc[3], i3);
                }
                const int col = col_base + pi * 16;
                for (int g = 0; g < 4; ++g) {
                    const __m128 vd0 = wt_fp16x4_to_fp32(&bx->d[g * 4]);
                    const __m128 prev = (b == 0) ? _mm_setzero_ps() : _mm_loadu_ps(s + col + g * 4);
                    _mm_storeu_ps(s + col + g * 4, wt_fmadd_ps(_mm_mul_ps(vd0, vd1), _mm_cvtepi32_ps(iacc[g]), prev));
                }
            }
#else
            GGML_UNUSED(lmhead_stream);
            const float d1 = vy[b].d;
            for (int pi = 0; pi < 4; ++pi) {
                const struct block_tq2_0_c16x16 & bx = bx_st[pi];
                const int col = col_base + pi * 16;
                for (int r = 0; r < 16; ++r) {
                    int32_t isum = 0;
                    for (int k = 0; k < 64; ++k) {
                        const uint8_t w = bx.qs[k][r];
                        const uint8_t n0 = w & 0x0Fu, n1 = w >> 4;
                        const struct wukong_c16_pair_lut & L0 = blut[k * 2 + 0];
                        const struct wukong_c16_pair_lut & L1 = blut[k * 2 + 1];
                        isum += (int16_t) ((uint16_t) L0.lo[n0] | ((uint16_t) L0.hi[n0] << 8));
                        isum += (int16_t) ((uint16_t) L1.lo[n1] | ((uint16_t) L1.hi[n1] << 8));
                    }
                    const float prev = (b == 0) ? 0.0f : s[col + r];
                    s[col + r] = prev + wt_fp16_to_fp32(bx.d[r]) * d1 * (float) isum;
                }
            }
#endif
        }
    }
}

void wukong_c16_gemm_tq2_0_x16_st4(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq2_0_c16x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c16_pair_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc) {
    for (int r0 = 0; r0 < nr; ++r0) {
        wukong_c16_gemv_tq2_0_x16_st4(n, s + (size_t) r0 * bs, vx,
            vy + (size_t) r0 * vy_stride_blocks, luts + (size_t) r0 * lut_stride, nc, 0);
    }
}

void wukong_gemv_pq2_0_4x4_st8_q8_0(
    int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx,
    const void * GGML_RESTRICT vy, int nr, int nc, int lmhead_stream) {
    GGML_UNUSED(nr);
    GGML_UNUSED(bs);
    const int nb = n / QK_PQ2_0;
    const int n_st = nc / 32;
    const struct block_pq2_0x4 * x = (const struct block_pq2_0x4 *) vx;
    const block_q8_0 * y = (const block_q8_0 *) vy;

#if WUKONG_TERNARY_AVX2
    const __m256i m03    = _mm256_set1_epi32(0x03030303);
    const __m256i ones8  = _mm256_set1_epi8(1);
#if !WT_HAVE_VNNI_INT8_256 && !WT_HAVE_VNNI_256
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    const __m256i sh_u32[4] = {
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 0,-1,-1,-1,  1,-1,-1,-1,  2,-1,-1,-1,  3,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 4,-1,-1,-1,  5,-1,-1,-1,  6,-1,-1,-1,  7,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 8,-1,-1,-1,  9,-1,-1,-1, 10,-1,-1,-1, 11,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8(12,-1,-1,-1, 13,-1,-1,-1, 14,-1,-1,-1, 15,-1,-1,-1))
    };

    for (int st = 0; st < n_st; ++st) {
        const int col_base = st * 32;
        __m128 acc[8] = {
            _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(),
            _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()
        };
        for (int b = 0; b < nb; ++b) {
            const struct block_pq2_0x4 * bx_st = x + ((size_t) st * nb + b) * 8;
            if (b + 1 < nb) {
                wt_prefetch(bx_st + 8, lmhead_stream);
                wt_prefetch(bx_st + 12, lmhead_stream);
            }
            const block_q8_0 * yb_quad = y + (size_t) b * 4;
            __m256i qy_arr[4];
#if WT_HAVE_VNNI_256 || !WT_HAVE_VNNI_INT8_256
            __m256i sy_arr[4];
#endif
            __m128 d1_arr[4];
            for (int sb = 0; sb < 4; ++sb) {
                const block_q8_0 & yb = yb_quad[sb];
                d1_arr[sb] = _mm_set1_ps(wt_fp16_to_fp32(yb.d));
                qy_arr[sb] = _mm256_loadu_si256((const __m256i *) yb.qs);
#if WT_HAVE_VNNI_256
                const __m256i sy32 = WT_DPBUSD_256(_mm256_setzero_si256(), ones8, qy_arr[sb]);
                sy_arr[sb] = _mm256_sub_epi32(_mm256_setzero_si256(), sy32);
#elif !WT_HAVE_VNNI_INT8_256
                sy_arr[sb] = _mm256_maddubs_epi16(ones8, qy_arr[sb]);
#endif
            }
            for (int pi = 0; pi < 8; ++pi) {
                const struct block_pq2_0x4 & bx_b = bx_st[pi];
                const __m128 d0 = wt_fp16x4_to_fp32(bx_b.d);
                __m128 subf = _mm_setzero_ps();
                for (int sb = 0; sb < 4; ++sb) {
                    const __m256i w01 = _mm256_loadu_si256((const __m256i *) (bx_b.qs + sb * 32));
                    __m256i i32_r[4];
                    for (int r = 0; r < 4; ++r) {
#if WT_HAVE_VNNI_256
                        const __m256i c_r = wt_q2_unpack_row_avx2(w01, sh_u32[r], m03);
                        i32_r[r] = WT_DPBUSD_256(sy_arr[sb], c_r, qy_arr[sb]);
#elif WT_HAVE_VNNI_INT8_256
                        const __m256i w_r = _mm256_sub_epi8(wt_q2_unpack_row_avx2(w01, sh_u32[r], m03), ones8);
                        i32_r[r] = WT_DPBSSD_256(_mm256_setzero_si256(), w_r, qy_arr[sb]);
#else
                        const __m256i c_r = wt_q2_unpack_row_avx2(w01, sh_u32[r], m03);
                        const __m256i p   = _mm256_maddubs_epi16(c_r, qy_arr[sb]);
                        const __m256i net = _mm256_sub_epi16(p, sy_arr[sb]);
                        i32_r[r] = _mm256_madd_epi16(net, ones16);
#endif
                    }
                    const __m128 vf = _mm_cvtepi32_ps(wt_hsum4_epi32_avx2(i32_r[0], i32_r[1], i32_r[2], i32_r[3]));
                    subf = _mm_fmadd_ps(vf, d1_arr[sb], subf);
                }
                acc[pi] = _mm_fmadd_ps(subf, d0, acc[pi]);
            }
        }
        for (int pi = 0; pi < 8; ++pi) {
            _mm_storeu_ps(s + col_base + pi * 4, acc[pi]);
        }
    }
#elif WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const int use_vphaddwd = ggml_wukong_ternary_use_vphaddwd();
    const __m128i m03    = _mm_set1_epi8(0x03);
    const __m128i ones8  = _mm_set1_epi8(1);
    const __m128i ones16 = _mm_set1_epi16(1);
    const __m128i sh[4] = {
        _mm_setr_epi8(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3),
        _mm_setr_epi8(4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7),
        _mm_setr_epi8(8,8,8,8, 9,9,9,9, 10,10,10,10, 11,11,11,11),
        _mm_setr_epi8(12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15)
    };
#if defined(__XOP__)
    const __m128i rotcnt = _mm_setr_epi8(0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6);
    #define UNPACK_PQ2_ST8(rep) _mm_and_si128(_mm_shl_epi8((rep), rotcnt), m03)
#else
    #define UNPACK_PQ2_ST8(rep) \
        _mm_and_si128( \
            _mm_or_si128( \
                _mm_and_si128((rep), _mm_set1_epi32(0x00000003)), \
                _mm_or_si128( \
                    _mm_and_si128(_mm_srli_epi32((rep), 2), _mm_set1_epi32(0x00000300)), \
                    _mm_or_si128( \
                        _mm_and_si128(_mm_srli_epi32((rep), 4), _mm_set1_epi32(0x00030000)), \
                        _mm_and_si128(_mm_srli_epi32((rep), 6), _mm_set1_epi32(0x03000000))))), \
            m03)
#endif

    for (int st = 0; st < n_st; ++st) {
        const int col_base = st * 32;
        __m128 acc[8] = {
            _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(),
            _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()
        };
        for (int b = 0; b < nb; ++b) {
            const struct block_pq2_0x4 * bx_st = x + ((size_t) st * nb + b) * 8;
            if (b + 1 < nb) {
                wt_prefetch(bx_st + 8, lmhead_stream);
                wt_prefetch(bx_st + 12, lmhead_stream);
            }
            const block_q8_0 * yb_quad = y + (size_t) b * 4;
            __m128i qy0_arr[4], qy1_arr[4], sy_arr[4];
            __m128 d1_arr[4];
            for (int sb = 0; sb < 4; ++sb) {
                const block_q8_0 & yb = yb_quad[sb];
                d1_arr[sb]  = _mm_set1_ps(wt_fp16_to_fp32(yb.d));
                qy0_arr[sb] = _mm_loadu_si128((const __m128i *) yb.qs);
                qy1_arr[sb] = _mm_loadu_si128((const __m128i *) (yb.qs + 16));
                sy_arr[sb]  = _mm_add_epi16(_mm_maddubs_epi16(ones8, qy0_arr[sb]), _mm_maddubs_epi16(ones8, qy1_arr[sb]));
            }
            for (int pi = 0; pi < 8; ++pi) {
                const struct block_pq2_0x4 & bx_b = bx_st[pi];
                const __m128 d0 = wt_fp16x4_to_fp32(bx_b.d);
                __m128 subf = _mm_setzero_ps();
                for (int sb = 0; sb < 4; ++sb) {
                    const __m128i w0 = _mm_loadu_si128((const __m128i *) (bx_b.qs + (sb * 2 + 0) * 16));
                    const __m128i w1 = _mm_loadu_si128((const __m128i *) (bx_b.qs + (sb * 2 + 1) * 16));
                    __m128i i32_r[4];
                    for (int r = 0; r < 4; ++r) {
                        const __m128i c0  = UNPACK_PQ2_ST8(_mm_shuffle_epi8(w0, sh[r]));
                        const __m128i c1  = UNPACK_PQ2_ST8(_mm_shuffle_epi8(w1, sh[r]));
                        const __m128i p   = _mm_add_epi16(_mm_maddubs_epi16(c0, qy0_arr[sb]), _mm_maddubs_epi16(c1, qy1_arr[sb]));
                        const __m128i net = _mm_sub_epi16(p, sy_arr[sb]);
                        i32_r[r] = wt_reduce8_i16_to_i32(net, ones16, use_vphaddwd);
                    }
                    const __m128 vf = _mm_cvtepi32_ps(wt_hsum4_epi32(i32_r[0], i32_r[1], i32_r[2], i32_r[3]));
                    subf = wt_fmadd_ps(vf, d1_arr[sb], subf);
                }
                acc[pi] = wt_fmadd_ps(subf, d0, acc[pi]);
            }
        }
        for (int pi = 0; pi < 8; ++pi) {
            _mm_storeu_ps(s + col_base + pi * 4, acc[pi]);
        }
    }
    #undef UNPACK_PQ2_ST8
#else
    GGML_UNUSED(lmhead_stream);
    for (int st = 0; st < n_st; ++st) {
        const int col_base = st * 32;
        float sumf[32] = {};
        for (int b = 0; b < nb; ++b) {
            const struct block_pq2_0x4 * bx_st = x + ((size_t) st * nb + b) * 8;
            for (int sb = 0; sb < 4; ++sb) {
                const block_q8_0 & yb = y[b * 4 + sb];
                const float d1 = wt_fp16_to_fp32(yb.d);
                for (int pi = 0; pi < 8; ++pi) {
                    const struct block_pq2_0x4 & bx_b = bx_st[pi];
                    for (int r = 0; r < 4; ++r) {
                        int32_t isum = 0;
                        for (int c = 0; c < 2; ++c) {
                            const uint8_t * qs = &bx_b.qs[(sb * 2 + c) * 16 + r * 4];
                            for (int j = 0; j < 4; ++j) {
                                const uint8_t byte = qs[j];
                                for (int k = 0; k < 4; ++k) {
                                    const int w = (int) ((byte >> (2 * k)) & 3u) - 1;
                                    isum += w * (int) yb.qs[c * 16 + j * 4 + k];
                                }
                            }
                        }
                        sumf[pi * 4 + r] += wt_fp16_to_fp32(bx_b.d[r]) * d1 * (float) isum;
                    }
                }
            }
        }
        for (int r = 0; r < 32; ++r) s[col_base + r] = sumf[r];
    }
#endif
}

void wukong_gemm_pq2_0_4x4_st8_q8_0(
    int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx,
    const void * GGML_RESTRICT vy, int nr, int nc) {
    const int nb = n / QK_PQ2_0;
    const int n_st = nc / 32;
    const struct block_pq2_0x4 * x = (const struct block_pq2_0x4 *) vx;
    const block_q8_0x4 * y = (const block_q8_0x4 *) vy;

#if WUKONG_TERNARY_AVX2
    const __m256i m03    = _mm256_set1_epi32(0x03030303);
    const __m256i ones8  = _mm256_set1_epi8(1);
#if !WT_HAVE_VNNI_INT8_256 && !WT_HAVE_VNNI_256
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    const __m256i sh_u32[4] = {
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 0,-1,-1,-1,  1,-1,-1,-1,  2,-1,-1,-1,  3,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 4,-1,-1,-1,  5,-1,-1,-1,  6,-1,-1,-1,  7,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 8,-1,-1,-1,  9,-1,-1,-1, 10,-1,-1,-1, 11,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8(12,-1,-1,-1, 13,-1,-1,-1, 14,-1,-1,-1, 15,-1,-1,-1))
    };

    for (int r0 = 0; r0 < nr; r0 += 4) {
        const block_q8_0x4 * ya = y + (size_t) (r0 / 4) * (nb * 4);
        for (int st = 0; st < n_st; ++st) {
            const int col_base = st * 32;
            __m128 sumf[8][4] = {};
            for (int b = 0; b < nb; ++b) {
                const struct block_pq2_0x4 * bx_st = x + ((size_t) st * nb + b) * 8;
                __m256i qy[4][4];
#if !WT_HAVE_VNNI_INT8_256
                __m256i sy[4][4];
#endif
                __m128 dt_lanes[4][4];
                for (int sb = 0; sb < 4; ++sb) {
                    const block_q8_0x4 & yb = ya[b * 4 + sb];
                    wt_load_q8x4_full_avx2((const uint8_t *) yb.qs, qy[sb]);
#if !WT_HAVE_VNNI_INT8_256
                    for (int t = 0; t < 4; ++t) {
#if WT_HAVE_VNNI_256
                        const __m256i sy32 = WT_DPBUSD_256(_mm256_setzero_si256(), ones8, qy[sb][t]);
                        sy[sb][t] = _mm256_sub_epi32(_mm256_setzero_si256(), sy32);
#else
                        sy[sb][t] = _mm256_maddubs_epi16(ones8, qy[sb][t]);
#endif
                    }
#endif
                    wt_broadcast_ps4(wt_fp16x4_to_fp32(yb.d), dt_lanes[sb]);
                }
                for (int pi = 0; pi < 8; ++pi) {
                    const struct block_pq2_0x4 & bx_b = bx_st[pi];
                    const __m128 d0 = wt_fp16x4_to_fp32(bx_b.d);
                    __m128 subf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                    for (int sb = 0; sb < 4; ++sb) {
                        const __m256i w01 = _mm256_loadu_si256((const __m256i *) (bx_b.qs + sb * 32));
                        __m256i i32_tr[4][4];
                        for (int r = 0; r < 4; ++r) {
#if WT_HAVE_VNNI_INT8_256
                            const __m256i w_r = _mm256_sub_epi8(wt_q2_unpack_row_avx2(w01, sh_u32[r], m03), ones8);
                            for (int t = 0; t < 4; ++t) {
                                i32_tr[t][r] = WT_DPBSSD_256(_mm256_setzero_si256(), w_r, qy[sb][t]);
                            }
#else
                            const __m256i c_r = wt_q2_unpack_row_avx2(w01, sh_u32[r], m03);
                            for (int t = 0; t < 4; ++t) {
#if WT_HAVE_VNNI_256
                                i32_tr[t][r] = WT_DPBUSD_256(sy[sb][t], c_r, qy[sb][t]);
#else
                                const __m256i p   = _mm256_maddubs_epi16(c_r, qy[sb][t]);
                                const __m256i net = _mm256_sub_epi16(p, sy[sb][t]);
                                i32_tr[t][r] = _mm256_madd_epi16(net, ones16);
#endif
                            }
#endif
                        }
                        for (int t = 0; t < 4; ++t) {
                            const __m128 vf = _mm_cvtepi32_ps(wt_hsum4_epi32_avx2(i32_tr[t][0], i32_tr[t][1], i32_tr[t][2], i32_tr[t][3]));
                            subf[t] = _mm_fmadd_ps(vf, dt_lanes[sb][t], subf[t]);
                        }
                    }
                    for (int t = 0; t < 4; ++t) {
                        sumf[pi][t] = _mm_fmadd_ps(subf[t], d0, sumf[pi][t]);
                    }
                }
            }
            for (int pi = 0; pi < 8; ++pi) {
                for (int t = 0; t < 4; ++t) {
                    _mm_storeu_ps(s + (size_t) (r0 + t) * bs + col_base + pi * 4, sumf[pi][t]);
                }
            }
        }
    }
#elif WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const __m128i m03   = _mm_set1_epi8(0x03);
    const __m128i ones8 = _mm_set1_epi8(1);
    const __m128i sh[4] = {
        _mm_setr_epi8(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3),
        _mm_setr_epi8(4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7),
        _mm_setr_epi8(8,8,8,8, 9,9,9,9, 10,10,10,10, 11,11,11,11),
        _mm_setr_epi8(12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15)
    };
#if defined(__XOP__)
    const __m128i rotcnt = _mm_setr_epi8(0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6);
    #define UNPACK_PQ2_ST8_GEMM(rep) _mm_and_si128(_mm_shl_epi8((rep), rotcnt), m03)
#else
    #define UNPACK_PQ2_ST8_GEMM(rep) \
        _mm_and_si128( \
            _mm_or_si128( \
                _mm_and_si128((rep), _mm_set1_epi32(0x00000003)), \
                _mm_or_si128( \
                    _mm_and_si128(_mm_srli_epi32((rep), 2), _mm_set1_epi32(0x00000300)), \
                    _mm_or_si128( \
                        _mm_and_si128(_mm_srli_epi32((rep), 4), _mm_set1_epi32(0x00030000)), \
                        _mm_and_si128(_mm_srli_epi32((rep), 6), _mm_set1_epi32(0x03000000))))), \
            m03)
#endif

    auto load_q8x4_half = [](const uint8_t * qs, __m128i out[4]) {
        const __m128i r0 = _mm_loadu_si128((const __m128i *) (qs +  0));
        const __m128i r1 = _mm_loadu_si128((const __m128i *) (qs + 16));
        const __m128i r2 = _mm_loadu_si128((const __m128i *) (qs + 32));
        const __m128i r3 = _mm_loadu_si128((const __m128i *) (qs + 48));
        const __m128i t0 = _mm_unpacklo_epi32(r0, r1);
        const __m128i t1 = _mm_unpackhi_epi32(r0, r1);
        const __m128i t2 = _mm_unpacklo_epi32(r2, r3);
        const __m128i t3 = _mm_unpackhi_epi32(r2, r3);
        out[0] = _mm_unpacklo_epi64(t0, t2);
        out[1] = _mm_unpackhi_epi64(t0, t2);
        out[2] = _mm_unpacklo_epi64(t1, t3);
        out[3] = _mm_unpackhi_epi64(t1, t3);
    };

    for (int r0 = 0; r0 < nr; r0 += 4) {
        const block_q8_0x4 * ya = y + (size_t) (r0 / 4) * (nb * 4);
        for (int st = 0; st < n_st; ++st) {
            const int col_base = st * 32;
            __m128 sumf[8][4] = {};
            for (int b = 0; b < nb; ++b) {
                const struct block_pq2_0x4 * bx_st = x + ((size_t) st * nb + b) * 8;
                __m128i qy0[4][4], qy1[4][4], sy[4][4];
                __m128 dt_lanes[4][4];
                for (int sb = 0; sb < 4; ++sb) {
                    const block_q8_0x4 & yb = ya[b * 4 + sb];
                    load_q8x4_half((const uint8_t *) yb.qs, qy0[sb]);
                    load_q8x4_half((const uint8_t *) yb.qs + 64, qy1[sb]);
                    for (int t = 0; t < 4; ++t) {
                        sy[sb][t] = _mm_add_epi16(_mm_maddubs_epi16(ones8, qy0[sb][t]), _mm_maddubs_epi16(ones8, qy1[sb][t]));
                    }
                    wt_broadcast_ps4(wt_fp16x4_to_fp32(yb.d), dt_lanes[sb]);
                }
                for (int pi = 0; pi < 8; ++pi) {
                    const struct block_pq2_0x4 & bx_b = bx_st[pi];
                    const __m128 d0 = wt_fp16x4_to_fp32(bx_b.d);
                    __m128 subf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                    for (int sb = 0; sb < 4; ++sb) {
                        const __m128i w0 = _mm_loadu_si128((const __m128i *) (bx_b.qs + (sb * 2 + 0) * 16));
                        const __m128i w1 = _mm_loadu_si128((const __m128i *) (bx_b.qs + (sb * 2 + 1) * 16));
                        __m128i i32_tr[4][4];
                        for (int r = 0; r < 4; ++r) {
                            const __m128i c0 = UNPACK_PQ2_ST8_GEMM(_mm_shuffle_epi8(w0, sh[r]));
                            const __m128i c1 = UNPACK_PQ2_ST8_GEMM(_mm_shuffle_epi8(w1, sh[r]));
                            for (int t = 0; t < 4; ++t) {
                                const __m128i p   = _mm_add_epi16(_mm_maddubs_epi16(c0, qy0[sb][t]), _mm_maddubs_epi16(c1, qy1[sb][t]));
                                const __m128i net = _mm_sub_epi16(p, sy[sb][t]);
                                i32_tr[t][r] = wt_haddd_epi16(net);
                            }
                        }
                        for (int t = 0; t < 4; ++t) {
                            const __m128 vf = _mm_cvtepi32_ps(wt_hsum4_epi32(i32_tr[t][0], i32_tr[t][1], i32_tr[t][2], i32_tr[t][3]));
                            subf[t] = wt_fmadd_ps(vf, dt_lanes[sb][t], subf[t]);
                        }
                    }
                    for (int t = 0; t < 4; ++t) {
                        sumf[pi][t] = wt_fmadd_ps(subf[t], d0, sumf[pi][t]);
                    }
                }
            }
            for (int pi = 0; pi < 8; ++pi) {
                for (int t = 0; t < 4; ++t) {
                    _mm_storeu_ps(s + (size_t) (r0 + t) * bs + col_base + pi * 4, sumf[pi][t]);
                }
            }
        }
    }
    #undef UNPACK_PQ2_ST8_GEMM
#else
    for (int r0 = 0; r0 < nr; r0 += 4) {
        const block_q8_0x4 * ya = y + (size_t) (r0 / 4) * (nb * 4);
        for (int st = 0; st < n_st; ++st) {
            const int col_base = st * 32;
            float sumf[4][32] = {};
            for (int b = 0; b < nb; ++b) {
                const struct block_pq2_0x4 * bx_st = x + ((size_t) st * nb + b) * 8;
                for (int sb = 0; sb < 4; ++sb) {
                    const block_q8_0x4 & yb = ya[b * 4 + sb];
                    for (int t = 0; t < 4; ++t) {
                        const float d1 = wt_fp16_to_fp32(yb.d[t]);
                        for (int pi = 0; pi < 8; ++pi) {
                            const struct block_pq2_0x4 & bx_b = bx_st[pi];
                            for (int r = 0; r < 4; ++r) {
                                int32_t isum = 0;
                                for (int c = 0; c < 2; ++c) {
                                    const uint8_t * qs = &bx_b.qs[(sb * 2 + c) * 16 + r * 4];
                                    for (int j = 0; j < 4; ++j) {
                                        const uint8_t byte = qs[j];
                                        const int qoff = (c * 4 + j) * 16 + t * 4;
                                        for (int k = 0; k < 4; ++k) {
                                            const int w = (int) ((byte >> (2 * k)) & 3u) - 1;
                                            isum += w * (int) yb.qs[qoff + k];
                                        }
                                    }
                                }
                                sumf[t][pi * 4 + r] += wt_fp16_to_fp32(bx_b.d[r]) * d1 * (float) isum;
                            }
                        }
                    }
                }
            }
            for (int t = 0; t < 4; ++t) {
                for (int r = 0; r < 32; ++r) {
                    s[(size_t) (r0 + t) * bs + col_base + r] = sumf[t][r];
                }
            }
        }
    }
#endif
}

void wukong_gemv_q2_0_4x4_st8_q8_0(
    int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx,
    const void * GGML_RESTRICT vy, int nr, int nc, int lmhead_stream) {
    GGML_UNUSED(nr);
    GGML_UNUSED(bs);
    const int nb = n / QK2_0;
    const int n_st = nc / 32;
    const struct block_q2_0x4 * x = (const struct block_q2_0x4 *) vx;
    const block_q8_0 * y = (const block_q8_0 *) vy;
#if WUKONG_TERNARY_AVX2
    const __m256i m03    = _mm256_set1_epi32(0x03030303);
    const __m256i ones8  = _mm256_set1_epi8(1);
#if !WT_HAVE_VNNI_INT8_256 && !WT_HAVE_VNNI_256
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    const __m256i sh_u32[4] = {
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 0,-1,-1,-1,  1,-1,-1,-1,  2,-1,-1,-1,  3,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 4,-1,-1,-1,  5,-1,-1,-1,  6,-1,-1,-1,  7,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 8,-1,-1,-1,  9,-1,-1,-1, 10,-1,-1,-1, 11,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8(12,-1,-1,-1, 13,-1,-1,-1, 14,-1,-1,-1, 15,-1,-1,-1))
    };

    for (int st = 0; st < n_st; ++st) {
        const int col_base = st * 32;
        __m128 acc[8] = {
            _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(),
            _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()
        };
        for (int b = 0; b < nb; ++b) {
            const struct block_q2_0x4 * bx_st = x + ((size_t) st * nb + b) * 8;
            if (b + 1 < nb) {
                wt_prefetch(bx_st + 8, lmhead_stream);
                wt_prefetch(bx_st + 12, lmhead_stream);
            }
            const block_q8_0 * yb_pair = y + (size_t) b * 2;
            __m256i qy_arr[2];
#if WT_HAVE_VNNI_256 || !WT_HAVE_VNNI_INT8_256
            __m256i sy_arr[2];
#endif
            __m128 d1_arr[2];
            for (int sb = 0; sb < 2; ++sb) {
                const block_q8_0 & yb = yb_pair[sb];
                d1_arr[sb] = _mm_set1_ps(wt_fp16_to_fp32(yb.d));
                qy_arr[sb] = _mm256_loadu_si256((const __m256i *) yb.qs);
#if WT_HAVE_VNNI_256
                const __m256i sy32 = WT_DPBUSD_256(_mm256_setzero_si256(), ones8, qy_arr[sb]);
                sy_arr[sb] = _mm256_sub_epi32(_mm256_setzero_si256(), sy32);
#elif !WT_HAVE_VNNI_INT8_256
                sy_arr[sb] = _mm256_maddubs_epi16(ones8, qy_arr[sb]);
#endif
            }
            for (int pi = 0; pi < 8; ++pi) {
                const struct block_q2_0x4 & bx_b = bx_st[pi];
                const __m128 d0 = wt_fp16x4_to_fp32(bx_b.d);
                __m128 subf = _mm_setzero_ps();
                for (int sb = 0; sb < 2; ++sb) {
                    const __m256i w01 = _mm256_loadu_si256((const __m256i *) (bx_b.qs + sb * 32));
                    __m256i i32_r[4];
                    for (int r = 0; r < 4; ++r) {
#if WT_HAVE_VNNI_256
                        const __m256i c_r = wt_q2_unpack_row_avx2(w01, sh_u32[r], m03);
                        i32_r[r] = WT_DPBUSD_256(sy_arr[sb], c_r, qy_arr[sb]);
#elif WT_HAVE_VNNI_INT8_256
                        const __m256i w_r = _mm256_sub_epi8(wt_q2_unpack_row_avx2(w01, sh_u32[r], m03), ones8);
                        i32_r[r] = WT_DPBSSD_256(_mm256_setzero_si256(), w_r, qy_arr[sb]);
#else
                        const __m256i c_r = wt_q2_unpack_row_avx2(w01, sh_u32[r], m03);
                        const __m256i p   = _mm256_maddubs_epi16(c_r, qy_arr[sb]);
                        const __m256i net = _mm256_sub_epi16(p, sy_arr[sb]);
                        i32_r[r] = _mm256_madd_epi16(net, ones16);
#endif
                    }
                    const __m128 vf = _mm_cvtepi32_ps(wt_hsum4_epi32_avx2(i32_r[0], i32_r[1], i32_r[2], i32_r[3]));
                    subf = _mm_fmadd_ps(vf, d1_arr[sb], subf);
                }
                acc[pi] = _mm_fmadd_ps(subf, d0, acc[pi]);
            }
        }
        for (int pi = 0; pi < 8; ++pi) {
            _mm_storeu_ps(s + col_base + pi * 4, acc[pi]);
        }
    }
#else
    for (int st = 0; st < n_st; ++st) {
        const int col_base = st * 32;
        float sumf[32] = {};
        for (int b = 0; b < nb; ++b) {
            const struct block_q2_0x4 * bx_st = x + ((size_t) st * nb + b) * 8;
#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
            if (b + 1 < nb) wt_prefetch(bx_st + 8, lmhead_stream);
#else
            GGML_UNUSED(lmhead_stream);
#endif
            for (int pi = 0; pi < 8; ++pi) {
                float tmp[4] = {};
                ggml_gemv_q2_0_4x4_q8_0(QK2_0, tmp, 4, &bx_st[pi], y + (size_t) b * 2, 1, 4);
                for (int r = 0; r < 4; ++r) {
                    sumf[pi * 4 + r] += tmp[r];
                }
            }
        }
        for (int r = 0; r < 32; ++r) s[col_base + r] = sumf[r];
    }
#endif
}

void wukong_gemm_q2_0_4x4_st8_q8_0(
    int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx,
    const void * GGML_RESTRICT vy, int nr, int nc) {
    const int nb = n / QK2_0;
    const int n_st = nc / 32;
    const struct block_q2_0x4 * x = (const struct block_q2_0x4 *) vx;
    const block_q8_0x4 * y = (const block_q8_0x4 *) vy;
#if WUKONG_TERNARY_AVX2
    const __m256i m03    = _mm256_set1_epi32(0x03030303);
    const __m256i ones8  = _mm256_set1_epi8(1);
#if !WT_HAVE_VNNI_INT8_256 && !WT_HAVE_VNNI_256
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    const __m256i sh_u32[4] = {
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 0,-1,-1,-1,  1,-1,-1,-1,  2,-1,-1,-1,  3,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 4,-1,-1,-1,  5,-1,-1,-1,  6,-1,-1,-1,  7,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8( 8,-1,-1,-1,  9,-1,-1,-1, 10,-1,-1,-1, 11,-1,-1,-1)),
        _mm256_broadcastsi128_si256(_mm_setr_epi8(12,-1,-1,-1, 13,-1,-1,-1, 14,-1,-1,-1, 15,-1,-1,-1))
    };

    for (int r0 = 0; r0 < nr; r0 += 4) {
        const block_q8_0x4 * ya = y + (size_t) (r0 / 4) * (nb * 2);
        for (int st = 0; st < n_st; ++st) {
            const int col_base = st * 32;
            __m128 sumf[8][4] = {};
            for (int b = 0; b < nb; ++b) {
                const struct block_q2_0x4 * bx_st = x + ((size_t) st * nb + b) * 8;
                __m256i qy[2][4];
#if !WT_HAVE_VNNI_INT8_256
                __m256i sy[2][4];
#endif
                __m128 dt_lanes[2][4];
                for (int sb = 0; sb < 2; ++sb) {
                    const block_q8_0x4 & yb = ya[b * 2 + sb];
                    wt_load_q8x4_full_avx2((const uint8_t *) yb.qs, qy[sb]);
#if !WT_HAVE_VNNI_INT8_256
                    for (int t = 0; t < 4; ++t) {
#if WT_HAVE_VNNI_256
                        const __m256i sy32 = WT_DPBUSD_256(_mm256_setzero_si256(), ones8, qy[sb][t]);
                        sy[sb][t] = _mm256_sub_epi32(_mm256_setzero_si256(), sy32);
#else
                        sy[sb][t] = _mm256_maddubs_epi16(ones8, qy[sb][t]);
#endif
                    }
#endif
                    wt_broadcast_ps4(wt_fp16x4_to_fp32(yb.d), dt_lanes[sb]);
                }
                for (int pi = 0; pi < 8; ++pi) {
                    const struct block_q2_0x4 & bx_b = bx_st[pi];
                    const __m128 d0 = wt_fp16x4_to_fp32(bx_b.d);
                    __m128 subf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                    for (int sb = 0; sb < 2; ++sb) {
                        const __m256i w01 = _mm256_loadu_si256((const __m256i *) (bx_b.qs + sb * 32));
                        __m256i i32_tr[4][4];
                        for (int r = 0; r < 4; ++r) {
#if WT_HAVE_VNNI_INT8_256
                            const __m256i w_r = _mm256_sub_epi8(wt_q2_unpack_row_avx2(w01, sh_u32[r], m03), ones8);
                            for (int t = 0; t < 4; ++t) {
                                i32_tr[t][r] = WT_DPBSSD_256(_mm256_setzero_si256(), w_r, qy[sb][t]);
                            }
#else
                            const __m256i c_r = wt_q2_unpack_row_avx2(w01, sh_u32[r], m03);
                            for (int t = 0; t < 4; ++t) {
#if WT_HAVE_VNNI_256
                                i32_tr[t][r] = WT_DPBUSD_256(sy[sb][t], c_r, qy[sb][t]);
#else
                                const __m256i p   = _mm256_maddubs_epi16(c_r, qy[sb][t]);
                                const __m256i net = _mm256_sub_epi16(p, sy[sb][t]);
                                i32_tr[t][r] = _mm256_madd_epi16(net, ones16);
#endif
                            }
#endif
                        }
                        for (int t = 0; t < 4; ++t) {
                            const __m128 vf = _mm_cvtepi32_ps(wt_hsum4_epi32_avx2(i32_tr[t][0], i32_tr[t][1], i32_tr[t][2], i32_tr[t][3]));
                            subf[t] = _mm_fmadd_ps(vf, dt_lanes[sb][t], subf[t]);
                        }
                    }
                    for (int t = 0; t < 4; ++t) {
                        sumf[pi][t] = _mm_fmadd_ps(subf[t], d0, sumf[pi][t]);
                    }
                }
            }
            for (int pi = 0; pi < 8; ++pi) {
                for (int t = 0; t < 4; ++t) {
                    _mm_storeu_ps(s + (size_t) (r0 + t) * bs + col_base + pi * 4, sumf[pi][t]);
                }
            }
        }
    }
#else
    for (int r0 = 0; r0 < nr; r0 += 4) {
        const block_q8_0x4 * ya = y + (size_t) (r0 / 4) * (nb * 2);
        for (int st = 0; st < n_st; ++st) {
            const int col_base = st * 32;
            float sumf[4][32] = {};
            for (int b = 0; b < nb; ++b) {
                const struct block_q2_0x4 * bx_st = x + ((size_t) st * nb + b) * 8;
                for (int pi = 0; pi < 8; ++pi) {
                    float tmp[4][4] = {};
                    ggml_gemm_q2_0_4x4_q8_0(QK2_0, &tmp[0][0], 4, &bx_st[pi], ya + (size_t) b * 2, 4, 4);
                    for (int t = 0; t < 4; ++t) {
                        for (int r = 0; r < 4; ++r) {
                            sumf[t][pi * 4 + r] += tmp[t][r];
                        }
                    }
                }
            }
            for (int t = 0; t < 4; ++t) {
                for (int r = 0; r < 32; ++r) {
                    s[(size_t) (r0 + t) * bs + col_base + r] = sumf[t][r];
                }
            }
        }
    }
#endif
}

// ============================================================================
// Geometric C-14: Canonical Antipodal x16 LUT Pack/Unpack, Butterfly & Kernels
// Strictly for PTQ1_0, TQ1_0, and TQ2_0 (w in {-1, 0, +1}^3 ONLY).
// ============================================================================

static inline void c14_encode_triplet(uint8_t t0, uint8_t t1, uint8_t t2, uint8_t * out_c, uint8_t * out_s) {
    const uint8_t u = (uint8_t) (t0 + 3u * t1 + 9u * t2);
    if (u >= 13u) {
        *out_c = (uint8_t) (u - 13u);
        *out_s = 0u;
    } else {
        *out_c = (uint8_t) (13u - u);
        *out_s = 1u;
    }
}

static inline void c14_decode_triplet(uint8_t c, uint8_t s, uint8_t * t0, uint8_t * t1, uint8_t * t2) {
    const uint8_t u = (s == 0u) ? (uint8_t) (13u + c) : (uint8_t) (13u - c);
    *t0 = (uint8_t) (u % 3u);
    *t1 = (uint8_t) ((u / 3u) % 3u);
    *t2 = (uint8_t) (u / 9u);
}

static inline void c14_pack_oct_row(const uint8_t c[8], const uint8_t s[8], struct block_c14_oct * oct, int r) {
    oct->nib[0][r] = (uint8_t) ((c[0] & 0x0Fu) | ((c[1] & 0x0Fu) << 4));
    oct->nib[1][r] = (uint8_t) ((c[2] & 0x0Fu) | ((c[3] & 0x0Fu) << 4));
    oct->nib[2][r] = (uint8_t) ((c[4] & 0x0Fu) | ((c[5] & 0x0Fu) << 4));
    oct->nib[3][r] = (uint8_t) ((c[6] & 0x0Fu) | ((c[7] & 0x0Fu) << 4));
    oct->sgn[r]    = (uint8_t) (
        ((s[0] & 1u) << 0) | ((s[1] & 1u) << 1) | ((s[2] & 1u) << 2) | ((s[3] & 1u) << 3) |
        ((s[4] & 1u) << 4) | ((s[5] & 1u) << 5) | ((s[6] & 1u) << 6) | ((s[7] & 1u) << 7));
}

static inline void c14_unpack_oct_row(const struct block_c14_oct * oct, int r, uint8_t c[8], uint8_t s[8]) {
    for (int p = 0; p < 4; ++p) {
        const uint8_t b = oct->nib[p][r];
        c[2 * p + 0] = (uint8_t) (b & 0x0Fu);
        c[2 * p + 1] = (uint8_t) (b >> 4);
    }
    const uint8_t sg = oct->sgn[r];
    for (int k = 0; k < 8; ++k) {
        s[k] = (uint8_t) ((sg >> k) & 1u);
    }
}

static inline void c14_pack_tail4_row(const uint8_t c[4], const uint8_t s[4], struct block_c14_tail4 * tail, int r) {
    tail->nib[0][r] = (uint8_t) ((c[0] & 0x0Fu) | ((c[1] & 0x0Fu) << 4));
    tail->nib[1][r] = (uint8_t) ((c[2] & 0x0Fu) | ((c[3] & 0x0Fu) << 4));
    tail->sgn[r]    = (uint8_t) (
        ((s[0] & 1u) << 0) | ((s[1] & 1u) << 1) | ((s[2] & 1u) << 2) | ((s[3] & 1u) << 3));
}

static inline void c14_unpack_tail4_row(const struct block_c14_tail4 * tail, int r, uint8_t c[4], uint8_t s[4]) {
    c[0] = (uint8_t) (tail->nib[0][r] & 0x0Fu);
    c[1] = (uint8_t) (tail->nib[0][r] >> 4);
    c[2] = (uint8_t) (tail->nib[1][r] & 0x0Fu);
    c[3] = (uint8_t) (tail->nib[1][r] >> 4);
    const uint8_t sg = tail->sgn[r];
    for (int k = 0; k < 4; ++k) {
        s[k] = (uint8_t) ((sg >> k) & 1u);
    }
}

static inline void c14_pack_tail6_row(const uint8_t c[6], const uint8_t s[6], struct block_c14_tail6 * tail, int r) {
    tail->nib[0][r] = (uint8_t) ((c[0] & 0x0Fu) | ((c[1] & 0x0Fu) << 4));
    tail->nib[1][r] = (uint8_t) ((c[2] & 0x0Fu) | ((c[3] & 0x0Fu) << 4));
    tail->nib[2][r] = (uint8_t) ((c[4] & 0x0Fu) | ((c[5] & 0x0Fu) << 4));
    tail->sgn[r]    = (uint8_t) (
        ((s[0] & 1u) << 0) | ((s[1] & 1u) << 1) | ((s[2] & 1u) << 2) |
        ((s[3] & 1u) << 3) | ((s[4] & 1u) << 4) | ((s[5] & 1u) << 5));
}

static inline void c14_unpack_tail6_row(const struct block_c14_tail6 * tail, int r, uint8_t c[6], uint8_t s[6]) {
    for (int p = 0; p < 3; ++p) {
        const uint8_t b = tail->nib[p][r];
        c[2 * p + 0] = (uint8_t) (b & 0x0Fu);
        c[2 * p + 1] = (uint8_t) (b >> 4);
    }
    const uint8_t sg = tail->sgn[r];
    for (int k = 0; k < 6; ++k) {
        s[k] = (uint8_t) ((sg >> k) & 1u);
    }
}

void wukong_pack_ptq1_0_c14x16(const block_ptq1_0 * src_16_rows, int64_t nb, struct block_ptq1_0_c14x16 * dst) {
    for (int r = 0; r < 16; ++r) {
        const block_ptq1_0 & src = src_16_rows[(size_t) r * nb];
        dst->d[r] = src.d;
        uint8_t trits[128];
        ptq1_0_decode_trits(&src, trits);

        uint8_t c[44], sg[44];
        int tp = 0;
        for (int sb = 0; sb < 4; ++sb) {
            const uint8_t * tw = trits + sb * 32;
            for (int k = 0; k < 10; ++k) {
                c14_encode_triplet(tw[k * 3], tw[k * 3 + 1], tw[k * 3 + 2], &c[tp], &sg[tp]);
                ++tp;
            }
            c14_encode_triplet(tw[30], tw[31], 1u, &c[tp], &sg[tp]);
            ++tp;
        }
        for (int o = 0; o < 5; ++o) {
            c14_pack_oct_row(c + o * 8, sg + o * 8, &dst->octs[o], r);
        }
        c14_pack_tail4_row(c + 40, sg + 40, &dst->tail4, r);
    }
}

void wukong_unpack_ptq1_0_c14x16(const struct block_ptq1_0_c14x16 * src, block_ptq1_0 * dst_16_rows, int64_t nb) {
    for (int r = 0; r < 16; ++r) {
        uint8_t c[44], sg[44];
        for (int o = 0; o < 5; ++o) {
            c14_unpack_oct_row(&src->octs[o], r, c + o * 8, sg + o * 8);
        }
        c14_unpack_tail4_row(&src->tail4, r, c + 40, sg + 40);

        uint8_t trits[128];
        int tp = 0;
        for (int sb = 0; sb < 4; ++sb) {
            uint8_t * tw = trits + sb * 32;
            for (int k = 0; k < 10; ++k) {
                c14_decode_triplet(c[tp], sg[tp], &tw[k * 3 + 0], &tw[k * 3 + 1], &tw[k * 3 + 2]);
                ++tp;
            }
            uint8_t dummy = 1u;
            c14_decode_triplet(c[tp], sg[tp], &tw[30], &tw[31], &dummy);
            ++tp;
        }
        ptq1_0_encode_trits(trits, src->d[r], &dst_16_rows[(size_t) r * nb]);
    }
}

void wukong_pack_tq1_0_c14x16(const block_tq1_0 * src_16_rows, int64_t nb, struct block_tq1_0_c14x16 * dst) {
    for (int r = 0; r < 16; ++r) {
        const block_tq1_0 & src = src_16_rows[(size_t) r * nb];
        dst->d[r] = src.d;
        uint8_t trits[256];
        tq1_0_decode_trits(&src, trits);

        uint8_t c[86], sg[86];
        for (int k = 0; k < 85; ++k) {
            c14_encode_triplet(trits[k * 3], trits[k * 3 + 1], trits[k * 3 + 2], &c[k], &sg[k]);
        }
        c14_encode_triplet(trits[255], 1u, 1u, &c[85], &sg[85]);

        for (int o = 0; o < 10; ++o) {
            c14_pack_oct_row(c + o * 8, sg + o * 8, &dst->octs[o], r);
        }
        c14_pack_tail6_row(c + 80, sg + 80, &dst->tail6, r);
    }
}

void wukong_unpack_tq1_0_c14x16(const struct block_tq1_0_c14x16 * src, block_tq1_0 * dst_16_rows, int64_t nb) {
    for (int r = 0; r < 16; ++r) {
        uint8_t c[86], sg[86];
        for (int o = 0; o < 10; ++o) {
            c14_unpack_oct_row(&src->octs[o], r, c + o * 8, sg + o * 8);
        }
        c14_unpack_tail6_row(&src->tail6, r, c + 80, sg + 80);

        uint8_t trits[256];
        for (int k = 0; k < 85; ++k) {
            c14_decode_triplet(c[k], sg[k], &trits[k * 3 + 0], &trits[k * 3 + 1], &trits[k * 3 + 2]);
        }
        uint8_t dummy1 = 1u, dummy2 = 1u;
        c14_decode_triplet(c[85], sg[85], &trits[255], &dummy1, &dummy2);
        tq1_0_encode_trits(trits, src->d[r], &dst_16_rows[(size_t) r * nb]);
    }
}

void wukong_pack_tq2_0_c14x16(const block_tq2_0 * src_16_rows, int64_t nb, struct block_tq2_0_c14x16 * dst) {
    for (int r = 0; r < 16; ++r) {
        const block_tq2_0 & src = src_16_rows[(size_t) r * nb];
        dst->d[r] = src.d;
        uint8_t trits[256];
        int p = 0;
        for (size_t j = 0; j < 64; j += 32) {
            for (size_t l = 0; l < 4; ++l) {
                for (size_t m = 0; m < 32; ++m) {
                    const uint8_t q = (uint8_t) ((src.qs[j + m] >> (2 * l)) & 3u);
                    GGML_ASSERT(q <= 2u);
                    trits[p++] = q;
                }
            }
        }
        uint8_t c[86], sg[86];
        for (int k = 0; k < 85; ++k) {
            c14_encode_triplet(trits[k * 3], trits[k * 3 + 1], trits[k * 3 + 2], &c[k], &sg[k]);
        }
        c14_encode_triplet(trits[255], 1u, 1u, &c[85], &sg[85]);

        for (int o = 0; o < 10; ++o) {
            c14_pack_oct_row(c + o * 8, sg + o * 8, &dst->octs[o], r);
        }
        c14_pack_tail6_row(c + 80, sg + 80, &dst->tail6, r);
    }
}

void wukong_unpack_tq2_0_c14x16(const struct block_tq2_0_c14x16 * src, block_tq2_0 * dst_16_rows, int64_t nb) {
    for (int r = 0; r < 16; ++r) {
        uint8_t c[86], sg[86];
        for (int o = 0; o < 10; ++o) {
            c14_unpack_oct_row(&src->octs[o], r, c + o * 8, sg + o * 8);
        }
        c14_unpack_tail6_row(&src->tail6, r, c + 80, sg + 80);

        uint8_t trits[256];
        for (int k = 0; k < 85; ++k) {
            c14_decode_triplet(c[k], sg[k], &trits[k * 3 + 0], &trits[k * 3 + 1], &trits[k * 3 + 2]);
        }
        uint8_t dummy1 = 1u, dummy2 = 1u;
        c14_decode_triplet(c[85], sg[85], &trits[255], &dummy1, &dummy2);

        block_tq2_0 & d = dst_16_rows[(size_t) r * nb];
        d.d = src->d[r];
        std::memset(d.qs, 0, sizeof(d.qs));
        int p = 0;
        for (size_t j = 0; j < 64; j += 32) {
            for (size_t l = 0; l < 4; ++l) {
                for (size_t m = 0; m < 32; ++m) {
                    d.qs[j + m] |= (uint8_t) ((trits[p++] & 3u) << (2 * l));
                }
            }
        }
    }
}

// ============================================================================
// C-14 LUT Builders (Scalar/Per-Triplet & 8/16-Triplet Geometric Butterfly)
// ============================================================================

static inline void c14_build_one_triplet(int a0, int a1, int a2, struct wukong_c14_triplet_lut * out) {
#if WUKONG_TERNARY_AVX2
    static const int16_t W0[16] = { 0,  1, -1, 0, 1, -1,  0,  1,  -1, 0, 1, -1, 0, 1, 0, 0 };
    static const int16_t W1[16] = { 0,  0,  1, 1, 1, -1, -1, -1,   0, 0, 0,  1, 1, 1, 0, 0 };
    static const int16_t W2[16] = { 0,  0,  0, 0, 0,  1,  1,  1,   1, 1, 1,  1, 1, 1, 0, 0 };
    const __m256i A0  = _mm256_set1_epi16((int16_t) a0);
    const __m256i A1  = _mm256_set1_epi16((int16_t) a1);
    const __m256i A2  = _mm256_set1_epi16((int16_t) a2);
    const __m256i mFF = _mm256_set1_epi16(0x00FF);

    const __m256i v = _mm256_add_epi16(
        _mm256_add_epi16(
            _mm256_sign_epi16(A0, _mm256_loadu_si256((const __m256i *) W0)),
            _mm256_sign_epi16(A1, _mm256_loadu_si256((const __m256i *) W1))),
        _mm256_sign_epi16(A2, _mm256_loadu_si256((const __m256i *) W2)));

    const __m256i pk = _mm256_packus_epi16(_mm256_and_si256(v, mFF), _mm256_srli_epi16(v, 8));
    _mm256_storeu_si256((__m256i *) out, _mm256_permute4x64_epi64(pk, _MM_SHUFFLE(3, 1, 2, 0)));
#elif WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    // Canonical entries c = 0..13 (u = 13 + c):
    //   c = 0..7 : 0, a0, a1-a0, a1, a1+a0, a2-a1-a0, a2-a1, a2-a1+a0
    //   c = 8..15: a2-a0, a2, a2+a0, a2+a1-a0, a2+a1, a2+a1+a0, 0, 0
    static const int16_t W0[16] = { 0,  1, -1, 0, 1, -1,  0,  1,  -1, 0, 1, -1, 0, 1, 0, 0 };
    static const int16_t W1[16] = { 0,  0,  1, 1, 1, -1, -1, -1,   0, 0, 0,  1, 1, 1, 0, 0 };
    static const int16_t W2[16] = { 0,  0,  0, 0, 0,  1,  1,  1,   1, 1, 1,  1, 1, 1, 0, 0 };
    const __m128i A0  = _mm_set1_epi16((int16_t) a0);
    const __m128i A1  = _mm_set1_epi16((int16_t) a1);
    const __m128i A2  = _mm_set1_epi16((int16_t) a2);
    const __m128i mFF = _mm_set1_epi16(0x00FF);

    const __m128i v0 = _mm_add_epi16(
        _mm_add_epi16(
            _mm_sign_epi16(A0, _mm_loadu_si128((const __m128i *) (W0 + 0))),
            _mm_sign_epi16(A1, _mm_loadu_si128((const __m128i *) (W1 + 0)))),
        _mm_sign_epi16(A2, _mm_loadu_si128((const __m128i *) (W2 + 0))));
    const __m128i v1 = _mm_add_epi16(
        _mm_add_epi16(
            _mm_sign_epi16(A0, _mm_loadu_si128((const __m128i *) (W0 + 8))),
            _mm_sign_epi16(A1, _mm_loadu_si128((const __m128i *) (W1 + 8)))),
        _mm_sign_epi16(A2, _mm_loadu_si128((const __m128i *) (W2 + 8))));

    _mm_storeu_si128((__m128i *) out->lo, _mm_packus_epi16(_mm_and_si128(v0, mFF), _mm_and_si128(v1, mFF)));
    _mm_storeu_si128((__m128i *) out->hi, _mm_packus_epi16(_mm_srli_epi16(v0, 8),  _mm_srli_epi16(v1, 8)));
#else
    for (int c = 0; c < 14; ++c) {
        const int u  = 13 + c;
        const int w0 = (u % 3) - 1;
        const int w1 = ((u / 3) % 3) - 1;
        const int w2 = (u / 9) - 1;
        const int16_t val = (int16_t) (w0 * a0 + w1 * a1 + w2 * a2);
        out->lo[c] = (uint8_t) (val & 0xFF);
        out->hi[c] = (uint8_t) ((uint16_t) val >> 8);
    }
    out->lo[14] = 0; out->lo[15] = 0;
    out->hi[14] = 0; out->hi[15] = 0;
#endif
}

#if WUKONG_TERNARY_X86 && (defined(__SSE4_1__) || defined(__AVX__) || defined(__XOP__) || WUKONG_TERNARY_AVX2)
static inline void wt_transpose_8x8_i16(const __m128i in[8], __m128i out[8]) {
    const __m128i t0 = _mm_unpacklo_epi16(in[0], in[1]);
    const __m128i t1 = _mm_unpackhi_epi16(in[0], in[1]);
    const __m128i t2 = _mm_unpacklo_epi16(in[2], in[3]);
    const __m128i t3 = _mm_unpackhi_epi16(in[2], in[3]);
    const __m128i t4 = _mm_unpacklo_epi16(in[4], in[5]);
    const __m128i t5 = _mm_unpackhi_epi16(in[4], in[5]);
    const __m128i t6 = _mm_unpacklo_epi16(in[6], in[7]);
    const __m128i t7 = _mm_unpackhi_epi16(in[6], in[7]);

    const __m128i u0 = _mm_unpacklo_epi32(t0, t2);
    const __m128i u1 = _mm_unpackhi_epi32(t0, t2);
    const __m128i u2 = _mm_unpacklo_epi32(t1, t3);
    const __m128i u3 = _mm_unpackhi_epi32(t1, t3);
    const __m128i u4 = _mm_unpacklo_epi32(t4, t6);
    const __m128i u5 = _mm_unpackhi_epi32(t4, t6);
    const __m128i u6 = _mm_unpacklo_epi32(t5, t7);
    const __m128i u7 = _mm_unpackhi_epi32(t5, t7);

    out[0] = _mm_unpacklo_epi64(u0, u4);
    out[1] = _mm_unpackhi_epi64(u0, u4);
    out[2] = _mm_unpacklo_epi64(u1, u5);
    out[3] = _mm_unpackhi_epi64(u1, u5);
    out[4] = _mm_unpacklo_epi64(u2, u6);
    out[5] = _mm_unpackhi_epi64(u2, u6);
    out[6] = _mm_unpacklo_epi64(u3, u7);
    out[7] = _mm_unpackhi_epi64(u3, u7);
}

// Geometric butterfly: builds 8 C-14 LUTs (from 24 int8 activations) purely in XMM registers:
//   axis (A0, A1, A2) -> plane diagonals (A1+-A0, A2+-A1, A2+-A0) -> cube diagonals (A2+-A1+-A0)
static inline void c14_build_8_triplets_geo(const int8_t * a24, struct wukong_c14_triplet_lut * out8) {
    const __m128i q0 = _mm_loadu_si128((const __m128i *) (a24 +  0));
    const __m128i q1 = _mm_loadl_epi64((const __m128i *) (a24 + 16));

    const __m128i sh0_q0 = _mm_setr_epi8( 0, 3, 6, 9,12,15,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1);
    const __m128i sh0_q1 = _mm_setr_epi8(-1,-1,-1,-1,-1,-1, 2, 5, -1,-1,-1,-1,-1,-1,-1,-1);
    const __m128i sh1_q0 = _mm_setr_epi8( 1, 4, 7,10,13,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1);
    const __m128i sh1_q1 = _mm_setr_epi8(-1,-1,-1,-1,-1, 0, 3, 6, -1,-1,-1,-1,-1,-1,-1,-1);
    const __m128i sh2_q0 = _mm_setr_epi8( 2, 5, 8,11,14,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1);
    const __m128i sh2_q1 = _mm_setr_epi8(-1,-1,-1,-1,-1, 1, 4, 7, -1,-1,-1,-1,-1,-1,-1,-1);

    const __m128i A0 = _mm_cvtepi8_epi16(_mm_or_si128(_mm_shuffle_epi8(q0, sh0_q0), _mm_shuffle_epi8(q1, sh0_q1)));
    const __m128i A1 = _mm_cvtepi8_epi16(_mm_or_si128(_mm_shuffle_epi8(q0, sh1_q0), _mm_shuffle_epi8(q1, sh1_q1)));
    const __m128i A2 = _mm_cvtepi8_epi16(_mm_or_si128(_mm_shuffle_epi8(q0, sh2_q0), _mm_shuffle_epi8(q1, sh2_q1)));

    const __m128i zero = _mm_setzero_si128();
    const __m128i d2m1 = _mm_sub_epi16(A2, A1);
    const __m128i d2p1 = _mm_add_epi16(A2, A1);

    const __m128i e_lo[8] = {
        zero,
        A0,
        _mm_sub_epi16(A1, A0),
        A1,
        _mm_add_epi16(A1, A0),
        _mm_sub_epi16(d2m1, A0),
        d2m1,
        _mm_add_epi16(d2m1, A0),
    };
    const __m128i e_hi[8] = {
        _mm_sub_epi16(A2, A0),
        A2,
        _mm_add_epi16(A2, A0),
        _mm_sub_epi16(d2p1, A0),
        d2p1,
        _mm_add_epi16(d2p1, A0),
        zero,
        zero,
    };

    __m128i row_lo[8], row_hi[8];
    wt_transpose_8x8_i16(e_lo, row_lo);
    wt_transpose_8x8_i16(e_hi, row_hi);

    const __m128i mFF = _mm_set1_epi16(0x00FF);
    for (int k = 0; k < 8; ++k) {
        _mm_storeu_si128((__m128i *) out8[k].lo,
            _mm_packus_epi16(_mm_and_si128(row_lo[k], mFF), _mm_and_si128(row_hi[k], mFF)));
        _mm_storeu_si128((__m128i *) out8[k].hi,
            _mm_packus_epi16(_mm_srli_epi16(row_lo[k], 8),  _mm_srli_epi16(row_hi[k], 8)));
    }
}
#endif

#if WUKONG_TERNARY_AVX2
static inline void wt_transpose_8x8_i16_avx2(const __m256i in[8], __m256i out[8]) {
    const __m256i t0 = _mm256_unpacklo_epi16(in[0], in[1]);
    const __m256i t1 = _mm256_unpackhi_epi16(in[0], in[1]);
    const __m256i t2 = _mm256_unpacklo_epi16(in[2], in[3]);
    const __m256i t3 = _mm256_unpackhi_epi16(in[2], in[3]);
    const __m256i t4 = _mm256_unpacklo_epi16(in[4], in[5]);
    const __m256i t5 = _mm256_unpackhi_epi16(in[4], in[5]);
    const __m256i t6 = _mm256_unpacklo_epi16(in[6], in[7]);
    const __m256i t7 = _mm256_unpackhi_epi16(in[6], in[7]);

    const __m256i u0 = _mm256_unpacklo_epi32(t0, t2);
    const __m256i u1 = _mm256_unpackhi_epi32(t0, t2);
    const __m256i u2 = _mm256_unpacklo_epi32(t1, t3);
    const __m256i u3 = _mm256_unpackhi_epi32(t1, t3);
    const __m256i u4 = _mm256_unpacklo_epi32(t4, t6);
    const __m256i u5 = _mm256_unpackhi_epi32(t4, t6);
    const __m256i u6 = _mm256_unpacklo_epi32(t5, t7);
    const __m256i u7 = _mm256_unpackhi_epi32(t5, t7);

    out[0] = _mm256_unpacklo_epi64(u0, u4);
    out[1] = _mm256_unpackhi_epi64(u0, u4);
    out[2] = _mm256_unpacklo_epi64(u1, u5);
    out[3] = _mm256_unpackhi_epi64(u1, u5);
    out[4] = _mm256_unpacklo_epi64(u2, u6);
    out[5] = _mm256_unpackhi_epi64(u2, u6);
    out[6] = _mm256_unpacklo_epi64(u3, u7);
    out[7] = _mm256_unpackhi_epi64(u3, u7);
}

// 256-bit AVX2 geometric butterfly: builds 16 C-14 LUTs (from 48 int8 activations) in parallel
static inline void c14_build_16_triplets_geo_avx2(const int8_t * a48, struct wukong_c14_triplet_lut * out16) {
    const __m256i q02 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *) (a48 + 0))),
        _mm_loadu_si128((const __m128i *) (a48 + 24)), 1);
    const __m256i q13 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadl_epi64((const __m128i *) (a48 + 16))),
        _mm_loadl_epi64((const __m128i *) (a48 + 40)), 1);

    const __m256i sh0_q0 = _mm256_broadcastsi128_si256(_mm_setr_epi8( 0, 3, 6, 9,12,15,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1));
    const __m256i sh0_q1 = _mm256_broadcastsi128_si256(_mm_setr_epi8(-1,-1,-1,-1,-1,-1, 2, 5, -1,-1,-1,-1,-1,-1,-1,-1));
    const __m256i sh1_q0 = _mm256_broadcastsi128_si256(_mm_setr_epi8( 1, 4, 7,10,13,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1));
    const __m256i sh1_q1 = _mm256_broadcastsi128_si256(_mm_setr_epi8(-1,-1,-1,-1,-1, 0, 3, 6, -1,-1,-1,-1,-1,-1,-1,-1));
    const __m256i sh2_q0 = _mm256_broadcastsi128_si256(_mm_setr_epi8( 2, 5, 8,11,14,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1));
    const __m256i sh2_q1 = _mm256_broadcastsi128_si256(_mm_setr_epi8(-1,-1,-1,-1,-1, 1, 4, 7, -1,-1,-1,-1,-1,-1,-1,-1));

    const __m256i a0_b = _mm256_or_si256(_mm256_shuffle_epi8(q02, sh0_q0), _mm256_shuffle_epi8(q13, sh0_q1));
    const __m256i a1_b = _mm256_or_si256(_mm256_shuffle_epi8(q02, sh1_q0), _mm256_shuffle_epi8(q13, sh1_q1));
    const __m256i a2_b = _mm256_or_si256(_mm256_shuffle_epi8(q02, sh2_q0), _mm256_shuffle_epi8(q13, sh2_q1));

    const __m256i A0 = _mm256_srai_epi16(_mm256_unpacklo_epi8(a0_b, a0_b), 8);
    const __m256i A1 = _mm256_srai_epi16(_mm256_unpacklo_epi8(a1_b, a1_b), 8);
    const __m256i A2 = _mm256_srai_epi16(_mm256_unpacklo_epi8(a2_b, a2_b), 8);

    const __m256i zero = _mm256_setzero_si256();
    const __m256i d2m1 = _mm256_sub_epi16(A2, A1);
    const __m256i d2p1 = _mm256_add_epi16(A2, A1);

    const __m256i e_lo[8] = {
        zero,
        A0,
        _mm256_sub_epi16(A1, A0),
        A1,
        _mm256_add_epi16(A1, A0),
        _mm256_sub_epi16(d2m1, A0),
        d2m1,
        _mm256_add_epi16(d2m1, A0),
    };
    const __m256i e_hi[8] = {
        _mm256_sub_epi16(A2, A0),
        A2,
        _mm256_add_epi16(A2, A0),
        _mm256_sub_epi16(d2p1, A0),
        d2p1,
        _mm256_add_epi16(d2p1, A0),
        zero,
        zero,
    };

    __m256i row_lo[8], row_hi[8];
    wt_transpose_8x8_i16_avx2(e_lo, row_lo);
    wt_transpose_8x8_i16_avx2(e_hi, row_hi);

    const __m256i mFF = _mm256_set1_epi16(0x00FF);
    for (int k = 0; k < 8; ++k) {
        const __m256i lo_pk = _mm256_packus_epi16(_mm256_and_si256(row_lo[k], mFF), _mm256_and_si256(row_hi[k], mFF));
        const __m256i hi_pk = _mm256_packus_epi16(_mm256_srli_epi16(row_lo[k], 8),  _mm256_srli_epi16(row_hi[k], 8));
        _mm256_storeu_si256((__m256i *) &out16[k + 0], _mm256_permute2x128_si256(lo_pk, hi_pk, 0x20));
        _mm256_storeu_si256((__m256i *) &out16[k + 8], _mm256_permute2x128_si256(lo_pk, hi_pk, 0x31));
    }
}
#endif

void wukong_c14_build_lut_q8_0(const block_q8_0 * a, int nb_q8, struct wukong_c14_triplet_lut * lut) {
#if WUKONG_TERNARY_AVX2
    wukong_c14_build_lut_q8_0_geo(a, nb_q8, lut);
#else
    int out = 0;
    for (int b = 0; b < nb_q8; ++b) {
        const int8_t * qs = a[b].qs;
        for (int k = 0; k < 10; ++k) {
            c14_build_one_triplet(qs[k * 3], qs[k * 3 + 1], qs[k * 3 + 2], &lut[out++]);
        }
        c14_build_one_triplet(qs[30], qs[31], 0, &lut[out++]);
    }
#endif
}

void wukong_c14_build_lut_q8_K(const block_q8_K * a, int nb_q8k, struct wukong_c14_triplet_lut * lut) {
#if WUKONG_TERNARY_AVX2
    wukong_c14_build_lut_q8_K_geo(a, nb_q8k, lut);
#else
    int out = 0;
    for (int b = 0; b < nb_q8k; ++b) {
        const int8_t * qs = a[b].qs;
        for (int k = 0; k < 85; ++k) {
            c14_build_one_triplet(qs[k * 3], qs[k * 3 + 1], qs[k * 3 + 2], &lut[out++]);
        }
        c14_build_one_triplet(qs[255], 0, 0, &lut[out++]);
    }
#endif
}

void wukong_c14_build_lut_q8_0_geo(const block_q8_0 * a, int nb_q8, struct wukong_c14_triplet_lut * lut) {
#if WUKONG_TERNARY_X86 && (defined(__SSE4_1__) || defined(__AVX__) || defined(__XOP__) || WUKONG_TERNARY_AVX2)
    int out = 0;
    for (int b = 0; b < nb_q8; ++b) {
        const int8_t * qs = a[b].qs;
        c14_build_8_triplets_geo(qs, &lut[out]);
        c14_build_one_triplet(qs[24], qs[25], qs[26], &lut[out + 8]);
        c14_build_one_triplet(qs[27], qs[28], qs[29], &lut[out + 9]);
        c14_build_one_triplet(qs[30], qs[31], 0,      &lut[out + 10]);
        out += 11;
    }
#else
    wukong_c14_build_lut_q8_0(a, nb_q8, lut);
#endif
}

void wukong_c14_build_lut_q8_K_geo(const block_q8_K * a, int nb_q8k, struct wukong_c14_triplet_lut * lut) {
#if WUKONG_TERNARY_AVX2
    int out = 0;
    for (int b = 0; b < nb_q8k; ++b) {
        const int8_t * qs = a[b].qs;
        for (int o = 0; o < 5; ++o) {
            c14_build_16_triplets_geo_avx2(qs + o * 48, &lut[out + o * 16]);
        }
        for (int k = 80; k < 85; ++k) {
            c14_build_one_triplet(qs[k * 3], qs[k * 3 + 1], qs[k * 3 + 2], &lut[out + k]);
        }
        c14_build_one_triplet(qs[255], 0, 0, &lut[out + 85]);
        out += 86;
    }
#elif WUKONG_TERNARY_X86 && (defined(__SSE4_1__) || defined(__AVX__) || defined(__XOP__))
    int out = 0;
    for (int b = 0; b < nb_q8k; ++b) {
        const int8_t * qs = a[b].qs;
        for (int o = 0; o < 10; ++o) {
            c14_build_8_triplets_geo(qs + o * 24, &lut[out + o * 8]);
        }
        for (int k = 80; k < 85; ++k) {
            c14_build_one_triplet(qs[k * 3], qs[k * 3 + 1], qs[k * 3 + 2], &lut[out + k]);
        }
        c14_build_one_triplet(qs[255], 0, 0, &lut[out + 85]);
        out += 86;
    }
#else
    wukong_c14_build_lut_q8_K(a, nb_q8k, lut);
#endif
}

// ============================================================================
// C-14 Sign-Application & Reduction Primitives
// ============================================================================

enum wukong_c14_sign_mode {
    WUKONG_C14_SIGN_PSIGNW = 0,
    WUKONG_C14_SIGN_XOR    = 1,
    WUKONG_C14_SIGN_VPCMOV = 2,
};

#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))

template <int BitK>
static inline __m128i wt_c14_sg_msb(__m128i sg) {
    if constexpr (BitK == 7) {
        return sg;
    } else {
        return _mm_slli_epi16(sg, 7 - BitK);
    }
}

template <enum wukong_c14_sign_mode SignMode, int BitK>
static inline void wt_c14_lookup_add(
    __m128i idx, __m128i sg, __m128i aux,
    const struct wukong_c14_triplet_lut * lut,
    __m128i * sub_ev, __m128i * sub_od) {
    const __m128i lo  = _mm_loadu_si128((const __m128i *) lut->lo);
    const __m128i hi  = _mm_loadu_si128((const __m128i *) lut->hi);
    const __m128i vlo = wt_vpperm_16(lo, idx);
    const __m128i vhi = wt_vpperm_16(hi, idx);
    const __m128i val_ev = _mm_unpacklo_epi8(vlo, vhi);
    const __m128i val_od = _mm_unpackhi_epi8(vlo, vhi);

    const __m128i t_sh = wt_c14_sg_msb<BitK>(sg);
    if constexpr (SignMode == WUKONG_C14_SIGN_PSIGNW) {
        // aux = ones8: ensures every byte != 0 so VPSIGNW never zeros positive entries; bit 7 = sign
        const __m128i t_nz  = _mm_or_si128(t_sh, aux);
        const __m128i sm_ev = _mm_unpacklo_epi8(t_nz, t_nz);
        const __m128i sm_od = _mm_unpackhi_epi8(t_nz, t_nz);
        *sub_ev = _mm_add_epi16(*sub_ev, _mm_sign_epi16(val_ev, sm_ev));
        *sub_od = _mm_add_epi16(*sub_od, _mm_sign_epi16(val_od, sm_od));
    } else if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
        // aux = zero: accumulates (val ^ m); caller adds popcount(sgn) once per octet/sub-block
        const __m128i m8   = _mm_cmpgt_epi8(aux, t_sh);
        const __m128i m_ev = _mm_unpacklo_epi8(m8, m8);
        const __m128i m_od = _mm_unpackhi_epi8(m8, m8);
        *sub_ev = _mm_add_epi16(*sub_ev, _mm_xor_si128(val_ev, m_ev));
        *sub_od = _mm_add_epi16(*sub_od, _mm_xor_si128(val_od, m_od));
    } else {
        // WUKONG_C14_SIGN_VPCMOV: aux = zero, speculative add/sub in parallel + XOP VPCMOV
        const __m128i m8   = _mm_cmpgt_epi8(aux, t_sh);
        const __m128i m_ev = _mm_unpacklo_epi8(m8, m8);
        const __m128i m_od = _mm_unpackhi_epi8(m8, m8);
        const __m128i pos_ev = _mm_add_epi16(*sub_ev, val_ev);
        const __m128i neg_ev = _mm_sub_epi16(*sub_ev, val_ev);
        const __m128i pos_od = _mm_add_epi16(*sub_od, val_od);
        const __m128i neg_od = _mm_sub_epi16(*sub_od, val_od);
#if defined(__XOP__)
        *sub_ev = _mm_cmov_si128(neg_ev, pos_ev, m_ev);
        *sub_od = _mm_cmov_si128(neg_od, pos_od, m_od);
#else
        *sub_ev = _mm_or_si128(_mm_and_si128(m_ev, neg_ev), _mm_andnot_si128(m_ev, pos_ev));
        *sub_od = _mm_or_si128(_mm_and_si128(m_od, neg_od), _mm_andnot_si128(m_od, pos_od));
#endif
    }
}

static inline __m128i wt_c14_popcnt_epi8(__m128i v, __m128i pop_lut, __m128i m0F) {
    return _mm_add_epi8(
        _mm_shuffle_epi8(pop_lut, _mm_and_si128(v, m0F)),
        _mm_shuffle_epi8(pop_lut, _mm_and_si128(_mm_srli_epi16(v, 4), m0F)));
}

static inline void wt_c14_add_pop8(__m128i pop8, __m128i zero, __m128i * sub_ev, __m128i * sub_od) {
    *sub_ev = _mm_add_epi16(*sub_ev, _mm_unpacklo_epi8(pop8, zero));
    *sub_od = _mm_add_epi16(*sub_od, _mm_unpackhi_epi8(pop8, zero));
}

#if defined(__clang__) || defined(__GNUC__)
#define WUKONG_ALWAYS_INLINE __attribute__((always_inline)) inline
#elif defined(_MSC_VER)
#define WUKONG_ALWAYS_INLINE __forceinline
#else
#define WUKONG_ALWAYS_INLINE inline
#endif

template <enum wukong_c14_sign_mode SignMode>
static WUKONG_ALWAYS_INLINE void wt_c14_stream_ptq1_block(
    const struct block_ptq1_0_c14x16 * bx,
    const struct wukong_c14_triplet_lut * blut,
    const __m128 vd1[4],
    __m128 subf[4]) {
    const __m128i m0F     = _mm_set1_epi8(0x0F);
    const __m128i aux     = (SignMode == WUKONG_C14_SIGN_PSIGNW) ? _mm_set1_epi8(1) : _mm_setzero_si128();
    const __m128i zero    = _mm_setzero_si128();
    const __m128i pop_lut = _mm_setr_epi8(0,1,1,2, 1,2,2,3, 1,2,2,3, 2,3,3,4);

    // sb = 0 (triplets 0..10): octs[0] (0..7) + octs[1] (8..10)
    __m128i sub_ev = _mm_setzero_si128();
    __m128i sub_od = _mm_setzero_si128();
    {
        const __m128i sg0 = _mm_loadu_si128((const __m128i *) bx->octs[0].sgn);
        __m128i w = _mm_loadu_si128((const __m128i *) bx->octs[0].nib[0]);
        wt_c14_lookup_add<SignMode, 0>(_mm_and_si128(w, m0F), sg0, aux, &blut[0], &sub_ev, &sub_od);
        wt_c14_lookup_add<SignMode, 1>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg0, aux, &blut[1], &sub_ev, &sub_od);
        w = _mm_loadu_si128((const __m128i *) bx->octs[0].nib[1]);
        wt_c14_lookup_add<SignMode, 2>(_mm_and_si128(w, m0F), sg0, aux, &blut[2], &sub_ev, &sub_od);
        wt_c14_lookup_add<SignMode, 3>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg0, aux, &blut[3], &sub_ev, &sub_od);
        w = _mm_loadu_si128((const __m128i *) bx->octs[0].nib[2]);
        wt_c14_lookup_add<SignMode, 4>(_mm_and_si128(w, m0F), sg0, aux, &blut[4], &sub_ev, &sub_od);
        wt_c14_lookup_add<SignMode, 5>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg0, aux, &blut[5], &sub_ev, &sub_od);
        w = _mm_loadu_si128((const __m128i *) bx->octs[0].nib[3]);
        wt_c14_lookup_add<SignMode, 6>(_mm_and_si128(w, m0F), sg0, aux, &blut[6], &sub_ev, &sub_od);
        wt_c14_lookup_add<SignMode, 7>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg0, aux, &blut[7], &sub_ev, &sub_od);

        const __m128i sg1 = _mm_loadu_si128((const __m128i *) bx->octs[1].sgn);
        w = _mm_loadu_si128((const __m128i *) bx->octs[1].nib[0]);
        wt_c14_lookup_add<SignMode, 0>(_mm_and_si128(w, m0F), sg1, aux, &blut[8], &sub_ev, &sub_od);
        wt_c14_lookup_add<SignMode, 1>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg1, aux, &blut[9], &sub_ev, &sub_od);
        const __m128i w11 = _mm_loadu_si128((const __m128i *) bx->octs[1].nib[1]);
        wt_c14_lookup_add<SignMode, 2>(_mm_and_si128(w11, m0F), sg1, aux, &blut[10], &sub_ev, &sub_od);
        if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
            const __m128i pop8 = _mm_add_epi8(
                wt_c14_popcnt_epi8(sg0, pop_lut, m0F),
                wt_c14_popcnt_epi8(_mm_and_si128(sg1, _mm_set1_epi8(0x07)), pop_lut, m0F));
            wt_c14_add_pop8(pop8, zero, &sub_ev, &sub_od);
        }
        wt_flush_i16_to_fp32(sub_ev, sub_od, vd1[0], subf);

        // sb = 1 (triplets 11..21): octs[1] (11..15) + octs[2] (16..21)
        sub_ev = _mm_setzero_si128(); sub_od = _mm_setzero_si128();
        wt_c14_lookup_add<SignMode, 3>(_mm_and_si128(_mm_srli_epi16(w11, 4), m0F), sg1, aux, &blut[11], &sub_ev, &sub_od);
        w = _mm_loadu_si128((const __m128i *) bx->octs[1].nib[2]);
        wt_c14_lookup_add<SignMode, 4>(_mm_and_si128(w, m0F), sg1, aux, &blut[12], &sub_ev, &sub_od);
        wt_c14_lookup_add<SignMode, 5>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg1, aux, &blut[13], &sub_ev, &sub_od);
        w = _mm_loadu_si128((const __m128i *) bx->octs[1].nib[3]);
        wt_c14_lookup_add<SignMode, 6>(_mm_and_si128(w, m0F), sg1, aux, &blut[14], &sub_ev, &sub_od);
        wt_c14_lookup_add<SignMode, 7>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg1, aux, &blut[15], &sub_ev, &sub_od);

        const __m128i sg2 = _mm_loadu_si128((const __m128i *) bx->octs[2].sgn);
        w = _mm_loadu_si128((const __m128i *) bx->octs[2].nib[0]);
        wt_c14_lookup_add<SignMode, 0>(_mm_and_si128(w, m0F), sg2, aux, &blut[16], &sub_ev, &sub_od);
        wt_c14_lookup_add<SignMode, 1>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg2, aux, &blut[17], &sub_ev, &sub_od);
        w = _mm_loadu_si128((const __m128i *) bx->octs[2].nib[1]);
        wt_c14_lookup_add<SignMode, 2>(_mm_and_si128(w, m0F), sg2, aux, &blut[18], &sub_ev, &sub_od);
        wt_c14_lookup_add<SignMode, 3>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg2, aux, &blut[19], &sub_ev, &sub_od);
        w = _mm_loadu_si128((const __m128i *) bx->octs[2].nib[2]);
        wt_c14_lookup_add<SignMode, 4>(_mm_and_si128(w, m0F), sg2, aux, &blut[20], &sub_ev, &sub_od);
        wt_c14_lookup_add<SignMode, 5>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg2, aux, &blut[21], &sub_ev, &sub_od);
        if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
            const __m128i pop8 = _mm_add_epi8(
                wt_c14_popcnt_epi8(_mm_and_si128(sg1, _mm_set1_epi8((char) 0xF8)), pop_lut, m0F),
                wt_c14_popcnt_epi8(_mm_and_si128(sg2, _mm_set1_epi8(0x3F)), pop_lut, m0F));
            wt_c14_add_pop8(pop8, zero, &sub_ev, &sub_od);
        }
        wt_flush_i16_to_fp32(sub_ev, sub_od, vd1[1], subf);

        // sb = 2 (triplets 22..32): octs[2] (22..23) + octs[3] (24..31) + octs[4] (32)
        sub_ev = _mm_setzero_si128(); sub_od = _mm_setzero_si128();
        w = _mm_loadu_si128((const __m128i *) bx->octs[2].nib[3]);
        wt_c14_lookup_add<SignMode, 6>(_mm_and_si128(w, m0F), sg2, aux, &blut[22], &sub_ev, &sub_od);
        wt_c14_lookup_add<SignMode, 7>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg2, aux, &blut[23], &sub_ev, &sub_od);

        const __m128i sg3 = _mm_loadu_si128((const __m128i *) bx->octs[3].sgn);
        w = _mm_loadu_si128((const __m128i *) bx->octs[3].nib[0]);
        wt_c14_lookup_add<SignMode, 0>(_mm_and_si128(w, m0F), sg3, aux, &blut[24], &sub_ev, &sub_od);
        wt_c14_lookup_add<SignMode, 1>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg3, aux, &blut[25], &sub_ev, &sub_od);
        w = _mm_loadu_si128((const __m128i *) bx->octs[3].nib[1]);
        wt_c14_lookup_add<SignMode, 2>(_mm_and_si128(w, m0F), sg3, aux, &blut[26], &sub_ev, &sub_od);
        wt_c14_lookup_add<SignMode, 3>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg3, aux, &blut[27], &sub_ev, &sub_od);
        w = _mm_loadu_si128((const __m128i *) bx->octs[3].nib[2]);
        wt_c14_lookup_add<SignMode, 4>(_mm_and_si128(w, m0F), sg3, aux, &blut[28], &sub_ev, &sub_od);
        wt_c14_lookup_add<SignMode, 5>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg3, aux, &blut[29], &sub_ev, &sub_od);
        w = _mm_loadu_si128((const __m128i *) bx->octs[3].nib[3]);
        wt_c14_lookup_add<SignMode, 6>(_mm_and_si128(w, m0F), sg3, aux, &blut[30], &sub_ev, &sub_od);
        wt_c14_lookup_add<SignMode, 7>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg3, aux, &blut[31], &sub_ev, &sub_od);

        const __m128i sg4 = _mm_loadu_si128((const __m128i *) bx->octs[4].sgn);
        const __m128i w40 = _mm_loadu_si128((const __m128i *) bx->octs[4].nib[0]);
        wt_c14_lookup_add<SignMode, 0>(_mm_and_si128(w40, m0F), sg4, aux, &blut[32], &sub_ev, &sub_od);
        if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
            const __m128i pop8 = _mm_add_epi8(
                _mm_add_epi8(
                    wt_c14_popcnt_epi8(_mm_and_si128(sg2, _mm_set1_epi8((char) 0xC0)), pop_lut, m0F),
                    wt_c14_popcnt_epi8(sg3, pop_lut, m0F)),
                wt_c14_popcnt_epi8(_mm_and_si128(sg4, _mm_set1_epi8(0x01)), pop_lut, m0F));
            wt_c14_add_pop8(pop8, zero, &sub_ev, &sub_od);
        }
        wt_flush_i16_to_fp32(sub_ev, sub_od, vd1[2], subf);

        // sb = 3 (triplets 33..43): octs[4] (33..39) + tail4 (40..43)
        sub_ev = _mm_setzero_si128(); sub_od = _mm_setzero_si128();
        wt_c14_lookup_add<SignMode, 1>(_mm_and_si128(_mm_srli_epi16(w40, 4), m0F), sg4, aux, &blut[33], &sub_ev, &sub_od);
        w = _mm_loadu_si128((const __m128i *) bx->octs[4].nib[1]);
        wt_c14_lookup_add<SignMode, 2>(_mm_and_si128(w, m0F), sg4, aux, &blut[34], &sub_ev, &sub_od);
        wt_c14_lookup_add<SignMode, 3>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg4, aux, &blut[35], &sub_ev, &sub_od);
        w = _mm_loadu_si128((const __m128i *) bx->octs[4].nib[2]);
        wt_c14_lookup_add<SignMode, 4>(_mm_and_si128(w, m0F), sg4, aux, &blut[36], &sub_ev, &sub_od);
        wt_c14_lookup_add<SignMode, 5>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg4, aux, &blut[37], &sub_ev, &sub_od);
        w = _mm_loadu_si128((const __m128i *) bx->octs[4].nib[3]);
        wt_c14_lookup_add<SignMode, 6>(_mm_and_si128(w, m0F), sg4, aux, &blut[38], &sub_ev, &sub_od);
        wt_c14_lookup_add<SignMode, 7>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg4, aux, &blut[39], &sub_ev, &sub_od);

        const __m128i sgt = _mm_loadu_si128((const __m128i *) bx->tail4.sgn);
        w = _mm_loadu_si128((const __m128i *) bx->tail4.nib[0]);
        wt_c14_lookup_add<SignMode, 0>(_mm_and_si128(w, m0F), sgt, aux, &blut[40], &sub_ev, &sub_od);
        wt_c14_lookup_add<SignMode, 1>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sgt, aux, &blut[41], &sub_ev, &sub_od);
        w = _mm_loadu_si128((const __m128i *) bx->tail4.nib[1]);
        wt_c14_lookup_add<SignMode, 2>(_mm_and_si128(w, m0F), sgt, aux, &blut[42], &sub_ev, &sub_od);
        wt_c14_lookup_add<SignMode, 3>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sgt, aux, &blut[43], &sub_ev, &sub_od);
        if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
            const __m128i pop8 = _mm_add_epi8(
                wt_c14_popcnt_epi8(_mm_and_si128(sg4, _mm_set1_epi8((char) 0xFE)), pop_lut, m0F),
                wt_c14_popcnt_epi8(sgt, pop_lut, m0F));
            wt_c14_add_pop8(pop8, zero, &sub_ev, &sub_od);
        }
        wt_flush_i16_to_fp32(sub_ev, sub_od, vd1[3], subf);
    }
}

template <enum wukong_c14_sign_mode SignMode>
static inline void wt_c14_stream_oct_full(
    const struct block_c14_oct * oct,
    const struct wukong_c14_triplet_lut * blut,
    __m128i m0F, __m128i aux, __m128i pop_lut,
    __m128i * sub_ev, __m128i * sub_od, __m128i * pop8_acc) {
    const __m128i sg = _mm_loadu_si128((const __m128i *) oct->sgn);
    __m128i w = _mm_loadu_si128((const __m128i *) oct->nib[0]);
    wt_c14_lookup_add<SignMode, 0>(_mm_and_si128(w, m0F), sg, aux, &blut[0], sub_ev, sub_od);
    wt_c14_lookup_add<SignMode, 1>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg, aux, &blut[1], sub_ev, sub_od);
    w = _mm_loadu_si128((const __m128i *) oct->nib[1]);
    wt_c14_lookup_add<SignMode, 2>(_mm_and_si128(w, m0F), sg, aux, &blut[2], sub_ev, sub_od);
    wt_c14_lookup_add<SignMode, 3>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg, aux, &blut[3], sub_ev, sub_od);
    w = _mm_loadu_si128((const __m128i *) oct->nib[2]);
    wt_c14_lookup_add<SignMode, 4>(_mm_and_si128(w, m0F), sg, aux, &blut[4], sub_ev, sub_od);
    wt_c14_lookup_add<SignMode, 5>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg, aux, &blut[5], sub_ev, sub_od);
    w = _mm_loadu_si128((const __m128i *) oct->nib[3]);
    wt_c14_lookup_add<SignMode, 6>(_mm_and_si128(w, m0F), sg, aux, &blut[6], sub_ev, sub_od);
    wt_c14_lookup_add<SignMode, 7>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg, aux, &blut[7], sub_ev, sub_od);
    if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
        *pop8_acc = _mm_add_epi8(*pop8_acc, wt_c14_popcnt_epi8(sg, pop_lut, m0F));
    } else {
        GGML_UNUSED(pop_lut);
        GGML_UNUSED(pop8_acc);
    }
}

template <enum wukong_c14_sign_mode SignMode>
static WUKONG_ALWAYS_INLINE void wt_c14_stream_tq_block(
    const struct block_tq1_0_c14x16 * bx,
    const struct wukong_c14_triplet_lut * blut,
    __m128i iacc[4]) {
    const __m128i m0F     = _mm_set1_epi8(0x0F);
    const __m128i aux     = (SignMode == WUKONG_C14_SIGN_PSIGNW) ? _mm_set1_epi8(1) : _mm_setzero_si128();
    const __m128i zero    = _mm_setzero_si128();
    const __m128i pop_lut = _mm_setr_epi8(0,1,1,2, 1,2,2,3, 1,2,2,3, 2,3,3,4);

    for (int half = 0; half < 2; ++half) {
        __m128i sub_ev   = _mm_setzero_si128();
        __m128i sub_od   = _mm_setzero_si128();
        __m128i pop8_acc = _mm_setzero_si128();

        if (half == 0) {
            for (int o = 0; o < 5; ++o) {
                wt_c14_stream_oct_full<SignMode>(&bx->octs[o], &blut[o * 8], m0F, aux, pop_lut, &sub_ev, &sub_od, &pop8_acc);
            }
            const __m128i sg5 = _mm_loadu_si128((const __m128i *) bx->octs[5].sgn);
            __m128i w = _mm_loadu_si128((const __m128i *) bx->octs[5].nib[0]);
            wt_c14_lookup_add<SignMode, 0>(_mm_and_si128(w, m0F), sg5, aux, &blut[40], &sub_ev, &sub_od);
            wt_c14_lookup_add<SignMode, 1>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg5, aux, &blut[41], &sub_ev, &sub_od);
            w = _mm_loadu_si128((const __m128i *) bx->octs[5].nib[1]);
            wt_c14_lookup_add<SignMode, 2>(_mm_and_si128(w, m0F), sg5, aux, &blut[42], &sub_ev, &sub_od);
            if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                pop8_acc = _mm_add_epi8(pop8_acc, wt_c14_popcnt_epi8(_mm_and_si128(sg5, _mm_set1_epi8(0x07)), pop_lut, m0F));
                wt_c14_add_pop8(pop8_acc, zero, &sub_ev, &sub_od);
            }
        } else {
            const __m128i sg5 = _mm_loadu_si128((const __m128i *) bx->octs[5].sgn);
            __m128i w = _mm_loadu_si128((const __m128i *) bx->octs[5].nib[1]);
            wt_c14_lookup_add<SignMode, 3>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg5, aux, &blut[43], &sub_ev, &sub_od);
            w = _mm_loadu_si128((const __m128i *) bx->octs[5].nib[2]);
            wt_c14_lookup_add<SignMode, 4>(_mm_and_si128(w, m0F), sg5, aux, &blut[44], &sub_ev, &sub_od);
            wt_c14_lookup_add<SignMode, 5>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg5, aux, &blut[45], &sub_ev, &sub_od);
            w = _mm_loadu_si128((const __m128i *) bx->octs[5].nib[3]);
            wt_c14_lookup_add<SignMode, 6>(_mm_and_si128(w, m0F), sg5, aux, &blut[46], &sub_ev, &sub_od);
            wt_c14_lookup_add<SignMode, 7>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg5, aux, &blut[47], &sub_ev, &sub_od);
            if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                pop8_acc = _mm_add_epi8(pop8_acc, wt_c14_popcnt_epi8(_mm_and_si128(sg5, _mm_set1_epi8((char) 0xF8)), pop_lut, m0F));
            }
            for (int o = 6; o < 10; ++o) {
                wt_c14_stream_oct_full<SignMode>(&bx->octs[o], &blut[o * 8], m0F, aux, pop_lut, &sub_ev, &sub_od, &pop8_acc);
            }
            const __m128i sgt = _mm_loadu_si128((const __m128i *) bx->tail6.sgn);
            w = _mm_loadu_si128((const __m128i *) bx->tail6.nib[0]);
            wt_c14_lookup_add<SignMode, 0>(_mm_and_si128(w, m0F), sgt, aux, &blut[80], &sub_ev, &sub_od);
            wt_c14_lookup_add<SignMode, 1>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sgt, aux, &blut[81], &sub_ev, &sub_od);
            w = _mm_loadu_si128((const __m128i *) bx->tail6.nib[1]);
            wt_c14_lookup_add<SignMode, 2>(_mm_and_si128(w, m0F), sgt, aux, &blut[82], &sub_ev, &sub_od);
            wt_c14_lookup_add<SignMode, 3>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sgt, aux, &blut[83], &sub_ev, &sub_od);
            w = _mm_loadu_si128((const __m128i *) bx->tail6.nib[2]);
            wt_c14_lookup_add<SignMode, 4>(_mm_and_si128(w, m0F), sgt, aux, &blut[84], &sub_ev, &sub_od);
            wt_c14_lookup_add<SignMode, 5>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sgt, aux, &blut[85], &sub_ev, &sub_od);
            if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                pop8_acc = _mm_add_epi8(pop8_acc, wt_c14_popcnt_epi8(sgt, pop_lut, m0F));
                wt_c14_add_pop8(pop8_acc, zero, &sub_ev, &sub_od);
            }
        }
        __m128i i0, i1, i2, i3;
        wt_cvtepi16_epi32_pair(sub_ev, &i0, &i1);
        wt_cvtepi16_epi32_pair(sub_od, &i2, &i3);
        iacc[0] = _mm_add_epi32(iacc[0], i0);
        iacc[1] = _mm_add_epi32(iacc[1], i1);
        iacc[2] = _mm_add_epi32(iacc[2], i2);
        iacc[3] = _mm_add_epi32(iacc[3], i3);
    }
}

#if WUKONG_TERNARY_AVX2

static WUKONG_ALWAYS_INLINE __m256i wt_load_2p_128(const void * p0, const void * p1) {
    return _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *) p0)),
        _mm_loadu_si128((const __m128i *) p1), 1);
}

template <int BitK>
static WUKONG_ALWAYS_INLINE __m256i wt_c14_sg256_msb(__m256i sg) {
    if constexpr (BitK == 7) {
        return sg;
    } else {
        return _mm256_slli_epi16(sg, 7 - BitK);
    }
}

static WUKONG_ALWAYS_INLINE __m256i wt_c14_popcnt_epi8_avx2(__m256i v, __m256i pop_lut256, __m256i m0F256) {
    return _mm256_add_epi8(
        _mm256_shuffle_epi8(pop_lut256, _mm256_and_si256(v, m0F256)),
        _mm256_shuffle_epi8(pop_lut256, _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F256)));
}

static WUKONG_ALWAYS_INLINE void wt_c14_add_pop8_2p_avx2(
    __m256i pop8, __m256i zero256, __m256i * sub_ev, __m256i * sub_od) {
    *sub_ev = _mm256_add_epi16(*sub_ev, _mm256_unpacklo_epi8(pop8, zero256));
    *sub_od = _mm256_add_epi16(*sub_od, _mm256_unpackhi_epi8(pop8, zero256));
}

template <enum wukong_c14_sign_mode SignMode, int BitK>
static WUKONG_ALWAYS_INLINE void wt_c14_lookup_add_2p_avx2(
    __m256i idx_p0p1, __m256i sg_p0p1, __m256i aux256,
    const struct wukong_c14_triplet_lut * lut,
    __m256i * sub_ev, __m256i * sub_od) {
    const __m256i lo256  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) lut->lo));
    const __m256i hi256  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) lut->hi));
    const __m256i vlo    = _mm256_shuffle_epi8(lo256, idx_p0p1);
    const __m256i vhi    = _mm256_shuffle_epi8(hi256, idx_p0p1);
    const __m256i val_ev = _mm256_unpacklo_epi8(vlo, vhi);
    const __m256i val_od = _mm256_unpackhi_epi8(vlo, vhi);

    const __m256i t_sh = wt_c14_sg256_msb<BitK>(sg_p0p1);
    if constexpr (SignMode == WUKONG_C14_SIGN_PSIGNW) {
        const __m256i t_nz  = _mm256_or_si256(t_sh, aux256);
        const __m256i sm_ev = _mm256_unpacklo_epi8(t_nz, t_nz);
        const __m256i sm_od = _mm256_unpackhi_epi8(t_nz, t_nz);
        *sub_ev = _mm256_add_epi16(*sub_ev, _mm256_sign_epi16(val_ev, sm_ev));
        *sub_od = _mm256_add_epi16(*sub_od, _mm256_sign_epi16(val_od, sm_od));
    } else if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
        const __m256i m8   = _mm256_cmpgt_epi8(aux256, t_sh);
        const __m256i m_ev = _mm256_unpacklo_epi8(m8, m8);
        const __m256i m_od = _mm256_unpackhi_epi8(m8, m8);
        *sub_ev = _mm256_add_epi16(*sub_ev, _mm256_xor_si256(val_ev, m_ev));
        *sub_od = _mm256_add_epi16(*sub_od, _mm256_xor_si256(val_od, m_od));
    } else {
        const __m256i m8     = _mm256_cmpgt_epi8(aux256, t_sh);
        const __m256i m_ev   = _mm256_unpacklo_epi8(m8, m8);
        const __m256i m_od   = _mm256_unpackhi_epi8(m8, m8);
        const __m256i pos_ev = _mm256_add_epi16(*sub_ev, val_ev);
        const __m256i neg_ev = _mm256_sub_epi16(*sub_ev, val_ev);
        const __m256i pos_od = _mm256_add_epi16(*sub_od, val_od);
        const __m256i neg_od = _mm256_sub_epi16(*sub_od, val_od);
        *sub_ev = _mm256_blendv_epi8(pos_ev, neg_ev, m_ev);
        *sub_od = _mm256_blendv_epi8(pos_od, neg_od, m_od);
    }
}

// Single-panel dual-triplet 256-bit lookup: lo lane = triplet Bit0, hi lane = triplet Bit0+1
template <enum wukong_c14_sign_mode SignMode, int Bit0>
static WUKONG_ALWAYS_INLINE void wt_c14_lookup_add_1p2t_avx2(
    const uint8_t * nib_ptr, __m256i sg256, __m256i aux256, __m256i m0F256, __m256i shift_0_4,
    const struct wukong_c14_triplet_lut * lut0,
    const struct wukong_c14_triplet_lut * lut1,
    __m256i * sub_ev, __m256i * sub_od) {
    const __m256i w256   = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) nib_ptr));
    const __m256i idx_01 = _mm256_and_si256(_mm256_srlv_epi64(w256, shift_0_4), m0F256);
    const __m256i lo_01  = wt_load_2p_128(lut0->lo, lut1->lo);
    const __m256i hi_01  = wt_load_2p_128(lut0->hi, lut1->hi);
    const __m256i vlo    = _mm256_shuffle_epi8(lo_01, idx_01);
    const __m256i vhi    = _mm256_shuffle_epi8(hi_01, idx_01);
    const __m256i val_ev = _mm256_unpacklo_epi8(vlo, vhi);
    const __m256i val_od = _mm256_unpackhi_epi8(vlo, vhi);

    const __m256i sh_vec = _mm256_set_epi32(
        6 - Bit0, 6 - Bit0, 6 - Bit0, 6 - Bit0,
        7 - Bit0, 7 - Bit0, 7 - Bit0, 7 - Bit0);
    const __m256i t_sh = _mm256_sllv_epi32(sg256, sh_vec);

    if constexpr (SignMode == WUKONG_C14_SIGN_PSIGNW) {
        const __m256i t_nz  = _mm256_or_si256(t_sh, aux256);
        const __m256i sm_ev = _mm256_unpacklo_epi8(t_nz, t_nz);
        const __m256i sm_od = _mm256_unpackhi_epi8(t_nz, t_nz);
        *sub_ev = _mm256_add_epi16(*sub_ev, _mm256_sign_epi16(val_ev, sm_ev));
        *sub_od = _mm256_add_epi16(*sub_od, _mm256_sign_epi16(val_od, sm_od));
    } else if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
        const __m256i m8   = _mm256_cmpgt_epi8(aux256, t_sh);
        const __m256i m_ev = _mm256_unpacklo_epi8(m8, m8);
        const __m256i m_od = _mm256_unpackhi_epi8(m8, m8);
        *sub_ev = _mm256_add_epi16(*sub_ev, _mm256_xor_si256(val_ev, m_ev));
        *sub_od = _mm256_add_epi16(*sub_od, _mm256_xor_si256(val_od, m_od));
    } else {
        const __m256i m8     = _mm256_cmpgt_epi8(aux256, t_sh);
        const __m256i m_ev   = _mm256_unpacklo_epi8(m8, m8);
        const __m256i m_od   = _mm256_unpackhi_epi8(m8, m8);
        const __m256i pos_ev = _mm256_add_epi16(*sub_ev, val_ev);
        const __m256i neg_ev = _mm256_sub_epi16(*sub_ev, val_ev);
        const __m256i pos_od = _mm256_add_epi16(*sub_od, val_od);
        const __m256i neg_od = _mm256_sub_epi16(*sub_od, val_od);
        *sub_ev = _mm256_blendv_epi8(pos_ev, neg_ev, m_ev);
        *sub_od = _mm256_blendv_epi8(pos_od, neg_od, m_od);
    }
}

static WUKONG_ALWAYS_INLINE void wt_c14_collapse_1p2t_avx2(
    __m256i sub_ev, __m256i sub_od, __m128i * ev128, __m128i * od128) {
    *ev128 = _mm_add_epi16(_mm256_castsi256_si128(sub_ev), _mm256_extracti128_si256(sub_ev, 1));
    *od128 = _mm_add_epi16(_mm256_castsi256_si128(sub_od), _mm256_extracti128_si256(sub_od, 1));
}

static WUKONG_ALWAYS_INLINE void wt_flush_i16_2p_to_fp32_avx2(
    __m256i sub_ev, __m256i sub_od, __m256 vd1_256,
    __m256 accf_p0[2], __m256 accf_p1[2]) {
    const __m256i i0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(sub_ev));
    const __m256i i1 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(sub_od));
    const __m256i i2 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(sub_ev, 1));
    const __m256i i3 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(sub_od, 1));
    accf_p0[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i0), vd1_256, accf_p0[0]);
    accf_p0[1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i1), vd1_256, accf_p0[1]);
    accf_p1[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i2), vd1_256, accf_p1[0]);
    accf_p1[1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i3), vd1_256, accf_p1[1]);
}

static WUKONG_ALWAYS_INLINE void wt_flush_i16_1p_to_fp32_avx2(
    __m128i sub_ev, __m128i sub_od, __m256 vd1_256, __m256 accf[2]) {
    const __m256i i0 = _mm256_cvtepi16_epi32(sub_ev);
    const __m256i i1 = _mm256_cvtepi16_epi32(sub_od);
    accf[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i0), vd1_256, accf[0]);
    accf[1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i1), vd1_256, accf[1]);
}

template <enum wukong_c14_sign_mode SignMode>
static WUKONG_ALWAYS_INLINE void wt_c14_stream_ptq1_block_2p_avx2(
    const struct block_ptq1_0_c14x16 * bx0,
    const struct block_ptq1_0_c14x16 * bx1,
    const struct wukong_c14_triplet_lut * blut,
    const __m256 vd1_256[4],
    __m256 subf_p0[2], __m256 subf_p1[2]) {
    const __m256i m0F256     = _mm256_set1_epi8(0x0F);
    const __m256i aux256     = (SignMode == WUKONG_C14_SIGN_PSIGNW) ? _mm256_set1_epi8(1) : _mm256_setzero_si256();
    const __m256i zero256    = _mm256_setzero_si256();
    const __m256i pop_lut256 = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,1,1,2, 1,2,2,3, 1,2,2,3, 2,3,3,4));

    // sb = 0 (triplets 0..10): octs[0] (0..7) + octs[1] (8..10)
    __m256i sub_ev = _mm256_setzero_si256();
    __m256i sub_od = _mm256_setzero_si256();
    {
        const __m256i sg0 = wt_load_2p_128(bx0->octs[0].sgn, bx1->octs[0].sgn);
        __m256i w = wt_load_2p_128(bx0->octs[0].nib[0], bx1->octs[0].nib[0]);
        wt_c14_lookup_add_2p_avx2<SignMode, 0>(_mm256_and_si256(w, m0F256), sg0, aux256, &blut[0], &sub_ev, &sub_od);
        wt_c14_lookup_add_2p_avx2<SignMode, 1>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg0, aux256, &blut[1], &sub_ev, &sub_od);
        w = wt_load_2p_128(bx0->octs[0].nib[1], bx1->octs[0].nib[1]);
        wt_c14_lookup_add_2p_avx2<SignMode, 2>(_mm256_and_si256(w, m0F256), sg0, aux256, &blut[2], &sub_ev, &sub_od);
        wt_c14_lookup_add_2p_avx2<SignMode, 3>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg0, aux256, &blut[3], &sub_ev, &sub_od);
        w = wt_load_2p_128(bx0->octs[0].nib[2], bx1->octs[0].nib[2]);
        wt_c14_lookup_add_2p_avx2<SignMode, 4>(_mm256_and_si256(w, m0F256), sg0, aux256, &blut[4], &sub_ev, &sub_od);
        wt_c14_lookup_add_2p_avx2<SignMode, 5>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg0, aux256, &blut[5], &sub_ev, &sub_od);
        w = wt_load_2p_128(bx0->octs[0].nib[3], bx1->octs[0].nib[3]);
        wt_c14_lookup_add_2p_avx2<SignMode, 6>(_mm256_and_si256(w, m0F256), sg0, aux256, &blut[6], &sub_ev, &sub_od);
        wt_c14_lookup_add_2p_avx2<SignMode, 7>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg0, aux256, &blut[7], &sub_ev, &sub_od);

        const __m256i sg1 = wt_load_2p_128(bx0->octs[1].sgn, bx1->octs[1].sgn);
        w = wt_load_2p_128(bx0->octs[1].nib[0], bx1->octs[1].nib[0]);
        wt_c14_lookup_add_2p_avx2<SignMode, 0>(_mm256_and_si256(w, m0F256), sg1, aux256, &blut[8], &sub_ev, &sub_od);
        wt_c14_lookup_add_2p_avx2<SignMode, 1>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg1, aux256, &blut[9], &sub_ev, &sub_od);
        const __m256i w11 = wt_load_2p_128(bx0->octs[1].nib[1], bx1->octs[1].nib[1]);
        wt_c14_lookup_add_2p_avx2<SignMode, 2>(_mm256_and_si256(w11, m0F256), sg1, aux256, &blut[10], &sub_ev, &sub_od);
        if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
            const __m256i pop8 = _mm256_add_epi8(
                wt_c14_popcnt_epi8_avx2(sg0, pop_lut256, m0F256),
                wt_c14_popcnt_epi8_avx2(_mm256_and_si256(sg1, _mm256_set1_epi8(0x07)), pop_lut256, m0F256));
            wt_c14_add_pop8_2p_avx2(pop8, zero256, &sub_ev, &sub_od);
        }
        wt_flush_i16_2p_to_fp32_avx2(sub_ev, sub_od, vd1_256[0], subf_p0, subf_p1);

        // sb = 1 (triplets 11..21)
        sub_ev = _mm256_setzero_si256(); sub_od = _mm256_setzero_si256();
        wt_c14_lookup_add_2p_avx2<SignMode, 3>(_mm256_and_si256(_mm256_srli_epi16(w11, 4), m0F256), sg1, aux256, &blut[11], &sub_ev, &sub_od);
        w = wt_load_2p_128(bx0->octs[1].nib[2], bx1->octs[1].nib[2]);
        wt_c14_lookup_add_2p_avx2<SignMode, 4>(_mm256_and_si256(w, m0F256), sg1, aux256, &blut[12], &sub_ev, &sub_od);
        wt_c14_lookup_add_2p_avx2<SignMode, 5>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg1, aux256, &blut[13], &sub_ev, &sub_od);
        w = wt_load_2p_128(bx0->octs[1].nib[3], bx1->octs[1].nib[3]);
        wt_c14_lookup_add_2p_avx2<SignMode, 6>(_mm256_and_si256(w, m0F256), sg1, aux256, &blut[14], &sub_ev, &sub_od);
        wt_c14_lookup_add_2p_avx2<SignMode, 7>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg1, aux256, &blut[15], &sub_ev, &sub_od);

        const __m256i sg2 = wt_load_2p_128(bx0->octs[2].sgn, bx1->octs[2].sgn);
        w = wt_load_2p_128(bx0->octs[2].nib[0], bx1->octs[2].nib[0]);
        wt_c14_lookup_add_2p_avx2<SignMode, 0>(_mm256_and_si256(w, m0F256), sg2, aux256, &blut[16], &sub_ev, &sub_od);
        wt_c14_lookup_add_2p_avx2<SignMode, 1>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg2, aux256, &blut[17], &sub_ev, &sub_od);
        w = wt_load_2p_128(bx0->octs[2].nib[1], bx1->octs[2].nib[1]);
        wt_c14_lookup_add_2p_avx2<SignMode, 2>(_mm256_and_si256(w, m0F256), sg2, aux256, &blut[18], &sub_ev, &sub_od);
        wt_c14_lookup_add_2p_avx2<SignMode, 3>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg2, aux256, &blut[19], &sub_ev, &sub_od);
        w = wt_load_2p_128(bx0->octs[2].nib[2], bx1->octs[2].nib[2]);
        wt_c14_lookup_add_2p_avx2<SignMode, 4>(_mm256_and_si256(w, m0F256), sg2, aux256, &blut[20], &sub_ev, &sub_od);
        wt_c14_lookup_add_2p_avx2<SignMode, 5>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg2, aux256, &blut[21], &sub_ev, &sub_od);
        if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
            const __m256i pop8 = _mm256_add_epi8(
                wt_c14_popcnt_epi8_avx2(_mm256_and_si256(sg1, _mm256_set1_epi8((char) 0xF8)), pop_lut256, m0F256),
                wt_c14_popcnt_epi8_avx2(_mm256_and_si256(sg2, _mm256_set1_epi8(0x3F)), pop_lut256, m0F256));
            wt_c14_add_pop8_2p_avx2(pop8, zero256, &sub_ev, &sub_od);
        }
        wt_flush_i16_2p_to_fp32_avx2(sub_ev, sub_od, vd1_256[1], subf_p0, subf_p1);

        // sb = 2 (triplets 22..32)
        sub_ev = _mm256_setzero_si256(); sub_od = _mm256_setzero_si256();
        w = wt_load_2p_128(bx0->octs[2].nib[3], bx1->octs[2].nib[3]);
        wt_c14_lookup_add_2p_avx2<SignMode, 6>(_mm256_and_si256(w, m0F256), sg2, aux256, &blut[22], &sub_ev, &sub_od);
        wt_c14_lookup_add_2p_avx2<SignMode, 7>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg2, aux256, &blut[23], &sub_ev, &sub_od);

        const __m256i sg3 = wt_load_2p_128(bx0->octs[3].sgn, bx1->octs[3].sgn);
        w = wt_load_2p_128(bx0->octs[3].nib[0], bx1->octs[3].nib[0]);
        wt_c14_lookup_add_2p_avx2<SignMode, 0>(_mm256_and_si256(w, m0F256), sg3, aux256, &blut[24], &sub_ev, &sub_od);
        wt_c14_lookup_add_2p_avx2<SignMode, 1>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg3, aux256, &blut[25], &sub_ev, &sub_od);
        w = wt_load_2p_128(bx0->octs[3].nib[1], bx1->octs[3].nib[1]);
        wt_c14_lookup_add_2p_avx2<SignMode, 2>(_mm256_and_si256(w, m0F256), sg3, aux256, &blut[26], &sub_ev, &sub_od);
        wt_c14_lookup_add_2p_avx2<SignMode, 3>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg3, aux256, &blut[27], &sub_ev, &sub_od);
        w = wt_load_2p_128(bx0->octs[3].nib[2], bx1->octs[3].nib[2]);
        wt_c14_lookup_add_2p_avx2<SignMode, 4>(_mm256_and_si256(w, m0F256), sg3, aux256, &blut[28], &sub_ev, &sub_od);
        wt_c14_lookup_add_2p_avx2<SignMode, 5>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg3, aux256, &blut[29], &sub_ev, &sub_od);
        w = wt_load_2p_128(bx0->octs[3].nib[3], bx1->octs[3].nib[3]);
        wt_c14_lookup_add_2p_avx2<SignMode, 6>(_mm256_and_si256(w, m0F256), sg3, aux256, &blut[30], &sub_ev, &sub_od);
        wt_c14_lookup_add_2p_avx2<SignMode, 7>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg3, aux256, &blut[31], &sub_ev, &sub_od);

        const __m256i sg4 = wt_load_2p_128(bx0->octs[4].sgn, bx1->octs[4].sgn);
        const __m256i w40 = wt_load_2p_128(bx0->octs[4].nib[0], bx1->octs[4].nib[0]);
        wt_c14_lookup_add_2p_avx2<SignMode, 0>(_mm256_and_si256(w40, m0F256), sg4, aux256, &blut[32], &sub_ev, &sub_od);
        if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
            const __m256i pop8 = _mm256_add_epi8(
                _mm256_add_epi8(
                    wt_c14_popcnt_epi8_avx2(_mm256_and_si256(sg2, _mm256_set1_epi8((char) 0xC0)), pop_lut256, m0F256),
                    wt_c14_popcnt_epi8_avx2(sg3, pop_lut256, m0F256)),
                wt_c14_popcnt_epi8_avx2(_mm256_and_si256(sg4, _mm256_set1_epi8(0x01)), pop_lut256, m0F256));
            wt_c14_add_pop8_2p_avx2(pop8, zero256, &sub_ev, &sub_od);
        }
        wt_flush_i16_2p_to_fp32_avx2(sub_ev, sub_od, vd1_256[2], subf_p0, subf_p1);

        // sb = 3 (triplets 33..43)
        sub_ev = _mm256_setzero_si256(); sub_od = _mm256_setzero_si256();
        wt_c14_lookup_add_2p_avx2<SignMode, 1>(_mm256_and_si256(_mm256_srli_epi16(w40, 4), m0F256), sg4, aux256, &blut[33], &sub_ev, &sub_od);
        w = wt_load_2p_128(bx0->octs[4].nib[1], bx1->octs[4].nib[1]);
        wt_c14_lookup_add_2p_avx2<SignMode, 2>(_mm256_and_si256(w, m0F256), sg4, aux256, &blut[34], &sub_ev, &sub_od);
        wt_c14_lookup_add_2p_avx2<SignMode, 3>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg4, aux256, &blut[35], &sub_ev, &sub_od);
        w = wt_load_2p_128(bx0->octs[4].nib[2], bx1->octs[4].nib[2]);
        wt_c14_lookup_add_2p_avx2<SignMode, 4>(_mm256_and_si256(w, m0F256), sg4, aux256, &blut[36], &sub_ev, &sub_od);
        wt_c14_lookup_add_2p_avx2<SignMode, 5>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg4, aux256, &blut[37], &sub_ev, &sub_od);
        w = wt_load_2p_128(bx0->octs[4].nib[3], bx1->octs[4].nib[3]);
        wt_c14_lookup_add_2p_avx2<SignMode, 6>(_mm256_and_si256(w, m0F256), sg4, aux256, &blut[38], &sub_ev, &sub_od);
        wt_c14_lookup_add_2p_avx2<SignMode, 7>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg4, aux256, &blut[39], &sub_ev, &sub_od);

        const __m256i sgt = wt_load_2p_128(bx0->tail4.sgn, bx1->tail4.sgn);
        w = wt_load_2p_128(bx0->tail4.nib[0], bx1->tail4.nib[0]);
        wt_c14_lookup_add_2p_avx2<SignMode, 0>(_mm256_and_si256(w, m0F256), sgt, aux256, &blut[40], &sub_ev, &sub_od);
        wt_c14_lookup_add_2p_avx2<SignMode, 1>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sgt, aux256, &blut[41], &sub_ev, &sub_od);
        w = wt_load_2p_128(bx0->tail4.nib[1], bx1->tail4.nib[1]);
        wt_c14_lookup_add_2p_avx2<SignMode, 2>(_mm256_and_si256(w, m0F256), sgt, aux256, &blut[42], &sub_ev, &sub_od);
        wt_c14_lookup_add_2p_avx2<SignMode, 3>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sgt, aux256, &blut[43], &sub_ev, &sub_od);
        if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
            const __m256i pop8 = _mm256_add_epi8(
                wt_c14_popcnt_epi8_avx2(_mm256_and_si256(sg4, _mm256_set1_epi8((char) 0xFE)), pop_lut256, m0F256),
                wt_c14_popcnt_epi8_avx2(sgt, pop_lut256, m0F256));
            wt_c14_add_pop8_2p_avx2(pop8, zero256, &sub_ev, &sub_od);
        }
        wt_flush_i16_2p_to_fp32_avx2(sub_ev, sub_od, vd1_256[3], subf_p0, subf_p1);
    }
}

template <enum wukong_c14_sign_mode SignMode>
static WUKONG_ALWAYS_INLINE void wt_c14_stream_ptq1_block_1p2t_avx2(
    const struct block_ptq1_0_c14x16 * bx,
    const struct wukong_c14_triplet_lut * blut,
    const __m256 vd1_256[4],
    __m256 subf[2]) {
    const __m256i m0F256    = _mm256_set1_epi8(0x0F);
    const __m256i aux256    = (SignMode == WUKONG_C14_SIGN_PSIGNW) ? _mm256_set1_epi8(1) : _mm256_setzero_si256();
    const __m256i shift_0_4 = _mm256_set_epi64x(4, 4, 0, 0);
    const __m128i m0F       = _mm_set1_epi8(0x0F);
    const __m128i aux       = (SignMode == WUKONG_C14_SIGN_PSIGNW) ? _mm_set1_epi8(1) : _mm_setzero_si128();
    const __m128i zero      = _mm_setzero_si128();
    const __m128i pop_lut   = _mm_setr_epi8(0,1,1,2, 1,2,2,3, 1,2,2,3, 2,3,3,4);

    // sb = 0 (triplets 0..10)
    {
        __m256i sub_ev256 = _mm256_setzero_si256(), sub_od256 = _mm256_setzero_si256();
        const __m128i sg0 = _mm_loadu_si128((const __m128i *) bx->octs[0].sgn);
        const __m256i sg0_256 = _mm256_broadcastsi128_si256(sg0);
        wt_c14_lookup_add_1p2t_avx2<SignMode, 0>(bx->octs[0].nib[0], sg0_256, aux256, m0F256, shift_0_4, &blut[0], &blut[1], &sub_ev256, &sub_od256);
        wt_c14_lookup_add_1p2t_avx2<SignMode, 2>(bx->octs[0].nib[1], sg0_256, aux256, m0F256, shift_0_4, &blut[2], &blut[3], &sub_ev256, &sub_od256);
        wt_c14_lookup_add_1p2t_avx2<SignMode, 4>(bx->octs[0].nib[2], sg0_256, aux256, m0F256, shift_0_4, &blut[4], &blut[5], &sub_ev256, &sub_od256);
        wt_c14_lookup_add_1p2t_avx2<SignMode, 6>(bx->octs[0].nib[3], sg0_256, aux256, m0F256, shift_0_4, &blut[6], &blut[7], &sub_ev256, &sub_od256);

        const __m128i sg1 = _mm_loadu_si128((const __m128i *) bx->octs[1].sgn);
        const __m256i sg1_256 = _mm256_broadcastsi128_si256(sg1);
        wt_c14_lookup_add_1p2t_avx2<SignMode, 0>(bx->octs[1].nib[0], sg1_256, aux256, m0F256, shift_0_4, &blut[8], &blut[9], &sub_ev256, &sub_od256);

        __m128i ev128, od128;
        wt_c14_collapse_1p2t_avx2(sub_ev256, sub_od256, &ev128, &od128);
        const __m128i w11 = _mm_loadu_si128((const __m128i *) bx->octs[1].nib[1]);
        wt_c14_lookup_add<SignMode, 2>(_mm_and_si128(w11, m0F), sg1, aux, &blut[10], &ev128, &od128);
        if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
            const __m128i pop8 = _mm_add_epi8(
                wt_c14_popcnt_epi8(sg0, pop_lut, m0F),
                wt_c14_popcnt_epi8(_mm_and_si128(sg1, _mm_set1_epi8(0x07)), pop_lut, m0F));
            wt_c14_add_pop8(pop8, zero, &ev128, &od128);
        }
        wt_flush_i16_1p_to_fp32_avx2(ev128, od128, vd1_256[0], subf);

        // sb = 1 (triplets 11..21)
        sub_ev256 = _mm256_setzero_si256(); sub_od256 = _mm256_setzero_si256();
        wt_c14_lookup_add_1p2t_avx2<SignMode, 4>(bx->octs[1].nib[2], sg1_256, aux256, m0F256, shift_0_4, &blut[12], &blut[13], &sub_ev256, &sub_od256);
        wt_c14_lookup_add_1p2t_avx2<SignMode, 6>(bx->octs[1].nib[3], sg1_256, aux256, m0F256, shift_0_4, &blut[14], &blut[15], &sub_ev256, &sub_od256);
        const __m128i sg2 = _mm_loadu_si128((const __m128i *) bx->octs[2].sgn);
        const __m256i sg2_256 = _mm256_broadcastsi128_si256(sg2);
        wt_c14_lookup_add_1p2t_avx2<SignMode, 0>(bx->octs[2].nib[0], sg2_256, aux256, m0F256, shift_0_4, &blut[16], &blut[17], &sub_ev256, &sub_od256);
        wt_c14_lookup_add_1p2t_avx2<SignMode, 2>(bx->octs[2].nib[1], sg2_256, aux256, m0F256, shift_0_4, &blut[18], &blut[19], &sub_ev256, &sub_od256);
        wt_c14_lookup_add_1p2t_avx2<SignMode, 4>(bx->octs[2].nib[2], sg2_256, aux256, m0F256, shift_0_4, &blut[20], &blut[21], &sub_ev256, &sub_od256);
        wt_c14_collapse_1p2t_avx2(sub_ev256, sub_od256, &ev128, &od128);
        wt_c14_lookup_add<SignMode, 3>(_mm_and_si128(_mm_srli_epi16(w11, 4), m0F), sg1, aux, &blut[11], &ev128, &od128);
        if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
            const __m128i pop8 = _mm_add_epi8(
                wt_c14_popcnt_epi8(_mm_and_si128(sg1, _mm_set1_epi8((char) 0xF8)), pop_lut, m0F),
                wt_c14_popcnt_epi8(_mm_and_si128(sg2, _mm_set1_epi8(0x3F)), pop_lut, m0F));
            wt_c14_add_pop8(pop8, zero, &ev128, &od128);
        }
        wt_flush_i16_1p_to_fp32_avx2(ev128, od128, vd1_256[1], subf);

        // sb = 2 (triplets 22..32)
        sub_ev256 = _mm256_setzero_si256(); sub_od256 = _mm256_setzero_si256();
        wt_c14_lookup_add_1p2t_avx2<SignMode, 6>(bx->octs[2].nib[3], sg2_256, aux256, m0F256, shift_0_4, &blut[22], &blut[23], &sub_ev256, &sub_od256);
        const __m128i sg3 = _mm_loadu_si128((const __m128i *) bx->octs[3].sgn);
        const __m256i sg3_256 = _mm256_broadcastsi128_si256(sg3);
        wt_c14_lookup_add_1p2t_avx2<SignMode, 0>(bx->octs[3].nib[0], sg3_256, aux256, m0F256, shift_0_4, &blut[24], &blut[25], &sub_ev256, &sub_od256);
        wt_c14_lookup_add_1p2t_avx2<SignMode, 2>(bx->octs[3].nib[1], sg3_256, aux256, m0F256, shift_0_4, &blut[26], &blut[27], &sub_ev256, &sub_od256);
        wt_c14_lookup_add_1p2t_avx2<SignMode, 4>(bx->octs[3].nib[2], sg3_256, aux256, m0F256, shift_0_4, &blut[28], &blut[29], &sub_ev256, &sub_od256);
        wt_c14_lookup_add_1p2t_avx2<SignMode, 6>(bx->octs[3].nib[3], sg3_256, aux256, m0F256, shift_0_4, &blut[30], &blut[31], &sub_ev256, &sub_od256);
        wt_c14_collapse_1p2t_avx2(sub_ev256, sub_od256, &ev128, &od128);
        const __m128i sg4 = _mm_loadu_si128((const __m128i *) bx->octs[4].sgn);
        const __m128i w40 = _mm_loadu_si128((const __m128i *) bx->octs[4].nib[0]);
        wt_c14_lookup_add<SignMode, 0>(_mm_and_si128(w40, m0F), sg4, aux, &blut[32], &ev128, &od128);
        if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
            const __m128i pop8 = _mm_add_epi8(
                _mm_add_epi8(
                    wt_c14_popcnt_epi8(_mm_and_si128(sg2, _mm_set1_epi8((char) 0xC0)), pop_lut, m0F),
                    wt_c14_popcnt_epi8(sg3, pop_lut, m0F)),
                wt_c14_popcnt_epi8(_mm_and_si128(sg4, _mm_set1_epi8(0x01)), pop_lut, m0F));
            wt_c14_add_pop8(pop8, zero, &ev128, &od128);
        }
        wt_flush_i16_1p_to_fp32_avx2(ev128, od128, vd1_256[2], subf);

        // sb = 3 (triplets 33..43)
        sub_ev256 = _mm256_setzero_si256(); sub_od256 = _mm256_setzero_si256();
        const __m256i sg4_256 = _mm256_broadcastsi128_si256(sg4);
        wt_c14_lookup_add_1p2t_avx2<SignMode, 2>(bx->octs[4].nib[1], sg4_256, aux256, m0F256, shift_0_4, &blut[34], &blut[35], &sub_ev256, &sub_od256);
        wt_c14_lookup_add_1p2t_avx2<SignMode, 4>(bx->octs[4].nib[2], sg4_256, aux256, m0F256, shift_0_4, &blut[36], &blut[37], &sub_ev256, &sub_od256);
        wt_c14_lookup_add_1p2t_avx2<SignMode, 6>(bx->octs[4].nib[3], sg4_256, aux256, m0F256, shift_0_4, &blut[38], &blut[39], &sub_ev256, &sub_od256);
        const __m128i sgt = _mm_loadu_si128((const __m128i *) bx->tail4.sgn);
        const __m256i sgt_256 = _mm256_broadcastsi128_si256(sgt);
        wt_c14_lookup_add_1p2t_avx2<SignMode, 0>(bx->tail4.nib[0], sgt_256, aux256, m0F256, shift_0_4, &blut[40], &blut[41], &sub_ev256, &sub_od256);
        wt_c14_lookup_add_1p2t_avx2<SignMode, 2>(bx->tail4.nib[1], sgt_256, aux256, m0F256, shift_0_4, &blut[42], &blut[43], &sub_ev256, &sub_od256);
        wt_c14_collapse_1p2t_avx2(sub_ev256, sub_od256, &ev128, &od128);
        wt_c14_lookup_add<SignMode, 1>(_mm_and_si128(_mm_srli_epi16(w40, 4), m0F), sg4, aux, &blut[33], &ev128, &od128);
        if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
            const __m128i pop8 = _mm_add_epi8(
                wt_c14_popcnt_epi8(_mm_and_si128(sg4, _mm_set1_epi8((char) 0xFE)), pop_lut, m0F),
                wt_c14_popcnt_epi8(sgt, pop_lut, m0F));
            wt_c14_add_pop8(pop8, zero, &ev128, &od128);
        }
        wt_flush_i16_1p_to_fp32_avx2(ev128, od128, vd1_256[3], subf);
    }
}

template <enum wukong_c14_sign_mode SignMode>
static WUKONG_ALWAYS_INLINE void wt_c14_stream_oct_full_2p_avx2(
    const struct block_c14_oct * oct0,
    const struct block_c14_oct * oct1,
    const struct wukong_c14_triplet_lut * blut,
    __m256i m0F256, __m256i aux256, __m256i pop_lut256,
    __m256i * sub_ev, __m256i * sub_od, __m256i * pop8_acc) {
    const __m256i sg = wt_load_2p_128(oct0->sgn, oct1->sgn);
    __m256i w = wt_load_2p_128(oct0->nib[0], oct1->nib[0]);
    wt_c14_lookup_add_2p_avx2<SignMode, 0>(_mm256_and_si256(w, m0F256), sg, aux256, &blut[0], sub_ev, sub_od);
    wt_c14_lookup_add_2p_avx2<SignMode, 1>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg, aux256, &blut[1], sub_ev, sub_od);
    w = wt_load_2p_128(oct0->nib[1], oct1->nib[1]);
    wt_c14_lookup_add_2p_avx2<SignMode, 2>(_mm256_and_si256(w, m0F256), sg, aux256, &blut[2], sub_ev, sub_od);
    wt_c14_lookup_add_2p_avx2<SignMode, 3>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg, aux256, &blut[3], sub_ev, sub_od);
    w = wt_load_2p_128(oct0->nib[2], oct1->nib[2]);
    wt_c14_lookup_add_2p_avx2<SignMode, 4>(_mm256_and_si256(w, m0F256), sg, aux256, &blut[4], sub_ev, sub_od);
    wt_c14_lookup_add_2p_avx2<SignMode, 5>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg, aux256, &blut[5], sub_ev, sub_od);
    w = wt_load_2p_128(oct0->nib[3], oct1->nib[3]);
    wt_c14_lookup_add_2p_avx2<SignMode, 6>(_mm256_and_si256(w, m0F256), sg, aux256, &blut[6], sub_ev, sub_od);
    wt_c14_lookup_add_2p_avx2<SignMode, 7>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg, aux256, &blut[7], sub_ev, sub_od);
    if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
        *pop8_acc = _mm256_add_epi8(*pop8_acc, wt_c14_popcnt_epi8_avx2(sg, pop_lut256, m0F256));
    } else {
        GGML_UNUSED(pop_lut256);
        GGML_UNUSED(pop8_acc);
    }
}

template <enum wukong_c14_sign_mode SignMode>
static WUKONG_ALWAYS_INLINE void wt_c14_stream_tq_block_2p_avx2(
    const struct block_tq1_0_c14x16 * bx0,
    const struct block_tq1_0_c14x16 * bx1,
    const struct wukong_c14_triplet_lut * blut,
    __m256i iacc_p0[2], __m256i iacc_p1[2]) {
    const __m256i m0F256     = _mm256_set1_epi8(0x0F);
    const __m256i aux256     = (SignMode == WUKONG_C14_SIGN_PSIGNW) ? _mm256_set1_epi8(1) : _mm256_setzero_si256();
    const __m256i zero256    = _mm256_setzero_si256();
    const __m256i pop_lut256 = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,1,1,2, 1,2,2,3, 1,2,2,3, 2,3,3,4));

    for (int half = 0; half < 2; ++half) {
        __m256i sub_ev   = _mm256_setzero_si256();
        __m256i sub_od   = _mm256_setzero_si256();
        __m256i pop8_acc = _mm256_setzero_si256();

        if (half == 0) {
            for (int o = 0; o < 5; ++o) {
                wt_c14_stream_oct_full_2p_avx2<SignMode>(&bx0->octs[o], &bx1->octs[o], &blut[o * 8], m0F256, aux256, pop_lut256, &sub_ev, &sub_od, &pop8_acc);
            }
            const __m256i sg5 = wt_load_2p_128(bx0->octs[5].sgn, bx1->octs[5].sgn);
            __m256i w = wt_load_2p_128(bx0->octs[5].nib[0], bx1->octs[5].nib[0]);
            wt_c14_lookup_add_2p_avx2<SignMode, 0>(_mm256_and_si256(w, m0F256), sg5, aux256, &blut[40], &sub_ev, &sub_od);
            wt_c14_lookup_add_2p_avx2<SignMode, 1>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg5, aux256, &blut[41], &sub_ev, &sub_od);
            w = wt_load_2p_128(bx0->octs[5].nib[1], bx1->octs[5].nib[1]);
            wt_c14_lookup_add_2p_avx2<SignMode, 2>(_mm256_and_si256(w, m0F256), sg5, aux256, &blut[42], &sub_ev, &sub_od);
            if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                pop8_acc = _mm256_add_epi8(pop8_acc, wt_c14_popcnt_epi8_avx2(_mm256_and_si256(sg5, _mm256_set1_epi8(0x07)), pop_lut256, m0F256));
                wt_c14_add_pop8_2p_avx2(pop8_acc, zero256, &sub_ev, &sub_od);
            }
        } else {
            const __m256i sg5 = wt_load_2p_128(bx0->octs[5].sgn, bx1->octs[5].sgn);
            __m256i w = wt_load_2p_128(bx0->octs[5].nib[1], bx1->octs[5].nib[1]);
            wt_c14_lookup_add_2p_avx2<SignMode, 3>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg5, aux256, &blut[43], &sub_ev, &sub_od);
            w = wt_load_2p_128(bx0->octs[5].nib[2], bx1->octs[5].nib[2]);
            wt_c14_lookup_add_2p_avx2<SignMode, 4>(_mm256_and_si256(w, m0F256), sg5, aux256, &blut[44], &sub_ev, &sub_od);
            wt_c14_lookup_add_2p_avx2<SignMode, 5>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg5, aux256, &blut[45], &sub_ev, &sub_od);
            w = wt_load_2p_128(bx0->octs[5].nib[3], bx1->octs[5].nib[3]);
            wt_c14_lookup_add_2p_avx2<SignMode, 6>(_mm256_and_si256(w, m0F256), sg5, aux256, &blut[46], &sub_ev, &sub_od);
            wt_c14_lookup_add_2p_avx2<SignMode, 7>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg5, aux256, &blut[47], &sub_ev, &sub_od);
            if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                pop8_acc = _mm256_add_epi8(pop8_acc, wt_c14_popcnt_epi8_avx2(_mm256_and_si256(sg5, _mm256_set1_epi8((char) 0xF8)), pop_lut256, m0F256));
            }
            for (int o = 6; o < 10; ++o) {
                wt_c14_stream_oct_full_2p_avx2<SignMode>(&bx0->octs[o], &bx1->octs[o], &blut[o * 8], m0F256, aux256, pop_lut256, &sub_ev, &sub_od, &pop8_acc);
            }
            const __m256i sgt = wt_load_2p_128(bx0->tail6.sgn, bx1->tail6.sgn);
            w = wt_load_2p_128(bx0->tail6.nib[0], bx1->tail6.nib[0]);
            wt_c14_lookup_add_2p_avx2<SignMode, 0>(_mm256_and_si256(w, m0F256), sgt, aux256, &blut[80], &sub_ev, &sub_od);
            wt_c14_lookup_add_2p_avx2<SignMode, 1>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sgt, aux256, &blut[81], &sub_ev, &sub_od);
            w = wt_load_2p_128(bx0->tail6.nib[1], bx1->tail6.nib[1]);
            wt_c14_lookup_add_2p_avx2<SignMode, 2>(_mm256_and_si256(w, m0F256), sgt, aux256, &blut[82], &sub_ev, &sub_od);
            wt_c14_lookup_add_2p_avx2<SignMode, 3>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sgt, aux256, &blut[83], &sub_ev, &sub_od);
            w = wt_load_2p_128(bx0->tail6.nib[2], bx1->tail6.nib[2]);
            wt_c14_lookup_add_2p_avx2<SignMode, 4>(_mm256_and_si256(w, m0F256), sgt, aux256, &blut[84], &sub_ev, &sub_od);
            wt_c14_lookup_add_2p_avx2<SignMode, 5>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sgt, aux256, &blut[85], &sub_ev, &sub_od);
            if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                pop8_acc = _mm256_add_epi8(pop8_acc, wt_c14_popcnt_epi8_avx2(sgt, pop_lut256, m0F256));
                wt_c14_add_pop8_2p_avx2(pop8_acc, zero256, &sub_ev, &sub_od);
            }
        }
        iacc_p0[0] = _mm256_add_epi32(iacc_p0[0], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(sub_ev)));
        iacc_p0[1] = _mm256_add_epi32(iacc_p0[1], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(sub_od)));
        iacc_p1[0] = _mm256_add_epi32(iacc_p1[0], _mm256_cvtepi16_epi32(_mm256_extracti128_si256(sub_ev, 1)));
        iacc_p1[1] = _mm256_add_epi32(iacc_p1[1], _mm256_cvtepi16_epi32(_mm256_extracti128_si256(sub_od, 1)));
    }
}

template <enum wukong_c14_sign_mode SignMode>
static WUKONG_ALWAYS_INLINE void wt_c14_stream_tq_block_1p2t_avx2(
    const struct block_tq1_0_c14x16 * bx,
    const struct wukong_c14_triplet_lut * blut,
    __m256i iacc[2]) {
    const __m256i m0F256    = _mm256_set1_epi8(0x0F);
    const __m256i aux256    = (SignMode == WUKONG_C14_SIGN_PSIGNW) ? _mm256_set1_epi8(1) : _mm256_setzero_si256();
    const __m256i shift_0_4 = _mm256_set_epi64x(4, 4, 0, 0);
    const __m128i m0F       = _mm_set1_epi8(0x0F);
    const __m128i aux       = (SignMode == WUKONG_C14_SIGN_PSIGNW) ? _mm_set1_epi8(1) : _mm_setzero_si128();
    const __m128i zero      = _mm_setzero_si128();
    const __m128i pop_lut   = _mm_setr_epi8(0,1,1,2, 1,2,2,3, 1,2,2,3, 2,3,3,4);

    for (int half = 0; half < 2; ++half) {
        __m256i sub_ev256 = _mm256_setzero_si256();
        __m256i sub_od256 = _mm256_setzero_si256();
        __m128i ev128, od128;
        __m128i pop8_acc = _mm_setzero_si128();

        if (half == 0) {
            for (int o = 0; o < 5; ++o) {
                const __m128i sg = _mm_loadu_si128((const __m128i *) bx->octs[o].sgn);
                const __m256i sg256 = _mm256_broadcastsi128_si256(sg);
                for (int p = 0; p < 4; ++p) {
                    const int k0 = o * 8 + p * 2;
                    if (p == 0) wt_c14_lookup_add_1p2t_avx2<SignMode, 0>(bx->octs[o].nib[0], sg256, aux256, m0F256, shift_0_4, &blut[k0], &blut[k0 + 1], &sub_ev256, &sub_od256);
                    if (p == 1) wt_c14_lookup_add_1p2t_avx2<SignMode, 2>(bx->octs[o].nib[1], sg256, aux256, m0F256, shift_0_4, &blut[k0], &blut[k0 + 1], &sub_ev256, &sub_od256);
                    if (p == 2) wt_c14_lookup_add_1p2t_avx2<SignMode, 4>(bx->octs[o].nib[2], sg256, aux256, m0F256, shift_0_4, &blut[k0], &blut[k0 + 1], &sub_ev256, &sub_od256);
                    if (p == 3) wt_c14_lookup_add_1p2t_avx2<SignMode, 6>(bx->octs[o].nib[3], sg256, aux256, m0F256, shift_0_4, &blut[k0], &blut[k0 + 1], &sub_ev256, &sub_od256);
                }
                if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                    pop8_acc = _mm_add_epi8(pop8_acc, wt_c14_popcnt_epi8(sg, pop_lut, m0F));
                }
            }
            const __m128i sg5 = _mm_loadu_si128((const __m128i *) bx->octs[5].sgn);
            const __m256i sg5_256 = _mm256_broadcastsi128_si256(sg5);
            wt_c14_lookup_add_1p2t_avx2<SignMode, 0>(bx->octs[5].nib[0], sg5_256, aux256, m0F256, shift_0_4, &blut[40], &blut[41], &sub_ev256, &sub_od256);
            wt_c14_collapse_1p2t_avx2(sub_ev256, sub_od256, &ev128, &od128);
            const __m128i w = _mm_loadu_si128((const __m128i *) bx->octs[5].nib[1]);
            wt_c14_lookup_add<SignMode, 2>(_mm_and_si128(w, m0F), sg5, aux, &blut[42], &ev128, &od128);
            if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                pop8_acc = _mm_add_epi8(pop8_acc, wt_c14_popcnt_epi8(_mm_and_si128(sg5, _mm_set1_epi8(0x07)), pop_lut, m0F));
                wt_c14_add_pop8(pop8_acc, zero, &ev128, &od128);
            }
        } else {
            const __m128i sg5 = _mm_loadu_si128((const __m128i *) bx->octs[5].sgn);
            const __m256i sg5_256 = _mm256_broadcastsi128_si256(sg5);
            wt_c14_lookup_add_1p2t_avx2<SignMode, 4>(bx->octs[5].nib[2], sg5_256, aux256, m0F256, shift_0_4, &blut[44], &blut[45], &sub_ev256, &sub_od256);
            wt_c14_lookup_add_1p2t_avx2<SignMode, 6>(bx->octs[5].nib[3], sg5_256, aux256, m0F256, shift_0_4, &blut[46], &blut[47], &sub_ev256, &sub_od256);
            if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                pop8_acc = _mm_add_epi8(pop8_acc, wt_c14_popcnt_epi8(_mm_and_si128(sg5, _mm_set1_epi8((char) 0xF8)), pop_lut, m0F));
            }
            for (int o = 6; o < 10; ++o) {
                const __m128i sg = _mm_loadu_si128((const __m128i *) bx->octs[o].sgn);
                const __m256i sg256 = _mm256_broadcastsi128_si256(sg);
                for (int p = 0; p < 4; ++p) {
                    const int k0 = o * 8 + p * 2;
                    if (p == 0) wt_c14_lookup_add_1p2t_avx2<SignMode, 0>(bx->octs[o].nib[0], sg256, aux256, m0F256, shift_0_4, &blut[k0], &blut[k0 + 1], &sub_ev256, &sub_od256);
                    if (p == 1) wt_c14_lookup_add_1p2t_avx2<SignMode, 2>(bx->octs[o].nib[1], sg256, aux256, m0F256, shift_0_4, &blut[k0], &blut[k0 + 1], &sub_ev256, &sub_od256);
                    if (p == 2) wt_c14_lookup_add_1p2t_avx2<SignMode, 4>(bx->octs[o].nib[2], sg256, aux256, m0F256, shift_0_4, &blut[k0], &blut[k0 + 1], &sub_ev256, &sub_od256);
                    if (p == 3) wt_c14_lookup_add_1p2t_avx2<SignMode, 6>(bx->octs[o].nib[3], sg256, aux256, m0F256, shift_0_4, &blut[k0], &blut[k0 + 1], &sub_ev256, &sub_od256);
                }
                if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                    pop8_acc = _mm_add_epi8(pop8_acc, wt_c14_popcnt_epi8(sg, pop_lut, m0F));
                }
            }
            const __m128i sgt = _mm_loadu_si128((const __m128i *) bx->tail6.sgn);
            const __m256i sgt_256 = _mm256_broadcastsi128_si256(sgt);
            wt_c14_lookup_add_1p2t_avx2<SignMode, 0>(bx->tail6.nib[0], sgt_256, aux256, m0F256, shift_0_4, &blut[80], &blut[81], &sub_ev256, &sub_od256);
            wt_c14_lookup_add_1p2t_avx2<SignMode, 2>(bx->tail6.nib[1], sgt_256, aux256, m0F256, shift_0_4, &blut[82], &blut[83], &sub_ev256, &sub_od256);
            wt_c14_lookup_add_1p2t_avx2<SignMode, 4>(bx->tail6.nib[2], sgt_256, aux256, m0F256, shift_0_4, &blut[84], &blut[85], &sub_ev256, &sub_od256);
            wt_c14_collapse_1p2t_avx2(sub_ev256, sub_od256, &ev128, &od128);
            const __m128i w = _mm_loadu_si128((const __m128i *) bx->octs[5].nib[1]);
            wt_c14_lookup_add<SignMode, 3>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg5, aux, &blut[43], &ev128, &od128);
            if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                pop8_acc = _mm_add_epi8(pop8_acc, wt_c14_popcnt_epi8(sgt, pop_lut, m0F));
                wt_c14_add_pop8(pop8_acc, zero, &ev128, &od128);
            }
        }
        iacc[0] = _mm256_add_epi32(iacc[0], _mm256_cvtepi16_epi32(ev128));
        iacc[1] = _mm256_add_epi32(iacc[1], _mm256_cvtepi16_epi32(od128));
    }
}

#endif // WUKONG_TERNARY_AVX2

#endif // WUKONG_TERNARY_X86

// ============================================================================
// C-14 GEMV Kernels (PTQ1_0, TQ1_0, TQ2_0)
// ============================================================================

template <enum wukong_c14_sign_mode SignMode, int ST_PANELS = 1, bool LmheadStream = false>
static void wt_c14_gemv_ptq1_0_impl(
    int n, float * GGML_RESTRICT s, const struct block_ptq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut, int nc) {
    const int nb = n / QK_PTQ1_0;
#if WUKONG_TERNARY_AVX2
    const int nc_tile = 256; // 16 x16 panels (1 KiB output) + 1.375 KiB C-14 LUT <= 2.4 KiB << 16 KiB L1D
    for (int col_base = 0; col_base < nc; col_base += nc_tile) {
        const int col_end = std::min(nc, col_base + nc_tile);
        for (int b = 0; b < nb; ++b) {
            const struct wukong_c14_triplet_lut * blut = lut + (size_t) b * 44;
            const block_q8_0 * by = vy + (size_t) b * 4;
            const __m256 vd1_256[4] = {
                _mm256_set1_ps(wt_fp16_to_fp32(by[0].d)),
                _mm256_set1_ps(wt_fp16_to_fp32(by[1].d)),
                _mm256_set1_ps(wt_fp16_to_fp32(by[2].d)),
                _mm256_set1_ps(wt_fp16_to_fp32(by[3].d)),
            };
            int col = col_base;
            for (; col + 32 <= col_end; col += 32) {
                const struct block_ptq1_0_c14x16 * bx0 = (ST_PANELS == 4)
                    ? (vx + ((size_t) (col >> 6) * nb + b) * 4 + ((col >> 4) & 3))
                    : (vx + (size_t) (col / 16) * nb + b);
                const struct block_ptq1_0_c14x16 * bx1 = (ST_PANELS == 4) ? (bx0 + 1) : (bx0 + nb);
                if constexpr (LmheadStream) {
                    const char * pf0 = (const char *) (bx0 + (ST_PANELS == 4 ? 4 : 1));
                    _mm_prefetch(pf0,       _MM_HINT_NTA);
                    _mm_prefetch(pf0 + 128, _MM_HINT_NTA);
                    _mm_prefetch(pf0 + 256, _MM_HINT_NTA);
                    const char * pf1 = (const char *) (bx1 + (ST_PANELS == 4 ? 4 : 1));
                    _mm_prefetch(pf1,       _MM_HINT_NTA);
                    _mm_prefetch(pf1 + 128, _MM_HINT_NTA);
                    _mm_prefetch(pf1 + 256, _MM_HINT_NTA);
                }
                __m256 subf_p0[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
                __m256 subf_p1[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
                wt_c14_stream_ptq1_block_2p_avx2<SignMode>(bx0, bx1, blut, vd1_256, subf_p0, subf_p1);

                const __m256 prev0 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(s + col +  0);
                const __m256 prev1 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(s + col +  8);
                const __m256 prev2 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(s + col + 16);
                const __m256 prev3 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(s + col + 24);
                _mm256_storeu_ps(s + col +  0, _mm256_fmadd_ps(subf_p0[0], wt_fp16x8_to_fp32(&bx0->d[0]), prev0));
                _mm256_storeu_ps(s + col +  8, _mm256_fmadd_ps(subf_p0[1], wt_fp16x8_to_fp32(&bx0->d[8]), prev1));
                _mm256_storeu_ps(s + col + 16, _mm256_fmadd_ps(subf_p1[0], wt_fp16x8_to_fp32(&bx1->d[0]), prev2));
                _mm256_storeu_ps(s + col + 24, _mm256_fmadd_ps(subf_p1[1], wt_fp16x8_to_fp32(&bx1->d[8]), prev3));
            }
            if (col < col_end) {
                const struct block_ptq1_0_c14x16 * bx = (ST_PANELS == 4)
                    ? (vx + ((size_t) (col >> 6) * nb + b) * 4 + ((col >> 4) & 3))
                    : (vx + (size_t) (col / 16) * nb + b);
                __m256 subf[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
                wt_c14_stream_ptq1_block_1p2t_avx2<SignMode>(bx, blut, vd1_256, subf);
                const __m256 prev0 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(s + col + 0);
                const __m256 prev1 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(s + col + 8);
                _mm256_storeu_ps(s + col + 0, _mm256_fmadd_ps(subf[0], wt_fp16x8_to_fp32(&bx->d[0]), prev0));
                _mm256_storeu_ps(s + col + 8, _mm256_fmadd_ps(subf[1], wt_fp16x8_to_fp32(&bx->d[8]), prev1));
            }
        }
    }
#elif WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const int nc_tile = 256; // 16 x16 panels (1 KiB output) + 1.375 KiB C-14 LUT <= 2.4 KiB << 16 KiB L1D
    for (int col_base = 0; col_base < nc; col_base += nc_tile) {
        const int col_end = std::min(nc, col_base + nc_tile);
        for (int b = 0; b < nb; ++b) {
            const struct wukong_c14_triplet_lut * blut = lut + (size_t) b * 44;
            const block_q8_0 * by = vy + (size_t) b * 4;
            const __m128 vd1[4] = {
                _mm_set1_ps(wt_fp16_to_fp32(by[0].d)),
                _mm_set1_ps(wt_fp16_to_fp32(by[1].d)),
                _mm_set1_ps(wt_fp16_to_fp32(by[2].d)),
                _mm_set1_ps(wt_fp16_to_fp32(by[3].d)),
            };
            for (int col = col_base; col < col_end; col += 16) {
                const struct block_ptq1_0_c14x16 * bx = (ST_PANELS == 4)
                    ? (vx + ((size_t) (col >> 6) * nb + b) * 4 + ((col >> 4) & 3))
                    : (vx + (size_t) (col / 16) * nb + b);
                if constexpr (LmheadStream) {
                    const char * pf = (const char *) (bx + (ST_PANELS == 4 ? 4 : 1));
                    _mm_prefetch(pf,       _MM_HINT_NTA);
                    _mm_prefetch(pf + 128, _MM_HINT_NTA);
                    _mm_prefetch(pf + 256, _MM_HINT_NTA);
                }
                const struct wukong_c14_triplet_lut * blut_col = blut;
#if defined(__clang__) || defined(__GNUC__)
                __asm__ volatile("" : "+r"(blut_col));
#endif
                __m128 subf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                wt_c14_stream_ptq1_block<SignMode>(bx, blut_col, vd1, subf);
                for (int g = 0; g < 4; ++g) {
                    const __m128 vd0  = wt_fp16x4_to_fp32(&bx->d[g * 4]);
                    const __m128 prev = (b == 0) ? _mm_setzero_ps() : _mm_loadu_ps(s + col + g * 4);
                    _mm_storeu_ps(s + col + g * 4, wt_fmadd_ps(subf[g], vd0, prev));
                }
            }
        }
    }
#else
    GGML_UNUSED(SignMode);
    GGML_UNUSED(LmheadStream);
    for (int col = 0; col < nc; col += 16) {
        float sumf[16] = {};
        for (int b = 0; b < nb; ++b) {
            const struct block_ptq1_0_c14x16 * bx_b = (ST_PANELS == 4)
                ? (vx + ((size_t) (col >> 6) * nb + b) * 4 + ((col >> 4) & 3))
                : (vx + (size_t) (col / 16) * nb + b);
            const struct wukong_c14_triplet_lut * blut = lut + (size_t) b * 44;
            const block_q8_0 * by = vy + (size_t) b * 4;
            uint8_t c[16][44], sg[16][44];
            for (int r = 0; r < 16; ++r) {
                for (int o = 0; o < 5; ++o) c14_unpack_oct_row(&bx_b->octs[o], r, &c[r][o * 8], &sg[r][o * 8]);
                c14_unpack_tail4_row(&bx_b->tail4, r, &c[r][40], &sg[r][40]);
            }
            for (int r = 0; r < 16; ++r) {
                const float d0 = wt_fp16_to_fp32(bx_b->d[r]);
                for (int sb = 0; sb < 4; ++sb) {
                    int32_t isum = 0;
                    for (int k = 0; k < 11; ++k) {
                        const struct wukong_c14_triplet_lut & L = blut[sb * 11 + k];
                        const uint8_t ix = c[r][sb * 11 + k];
                        const int16_t v  = (int16_t) ((uint16_t) L.lo[ix] | ((uint16_t) L.hi[ix] << 8));
                        isum += sg[r][sb * 11 + k] ? -v : v;
                    }
                    sumf[r] += d0 * wt_fp16_to_fp32(by[sb].d) * (float) isum;
                }
            }
        }
        for (int r = 0; r < 16; ++r) s[col + r] = sumf[r];
    }
#endif
}

template <enum wukong_c14_sign_mode SignMode, int ST_PANELS = 1, bool LmheadStream = false>
static void wt_c14_gemv_tq_impl(
    int n, float * GGML_RESTRICT s, const struct block_tq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut, int nc) {
    const int nb = n / QK_K;
#if WUKONG_TERNARY_AVX2
    const int nc_tile = 256;
    for (int col_base = 0; col_base < nc; col_base += nc_tile) {
        const int col_end = std::min(nc, col_base + nc_tile);
        for (int b = 0; b < nb; ++b) {
            const struct wukong_c14_triplet_lut * blut = lut + (size_t) b * 86;
            const __m256 vd1_256 = _mm256_set1_ps(vy[b].d);
            int col = col_base;
            for (; col + 32 <= col_end; col += 32) {
                const struct block_tq1_0_c14x16 * bx0 = (ST_PANELS == 4)
                    ? (vx + ((size_t) (col >> 6) * nb + b) * 4 + ((col >> 4) & 3))
                    : (vx + (size_t) (col / 16) * nb + b);
                const struct block_tq1_0_c14x16 * bx1 = (ST_PANELS == 4) ? (bx0 + 1) : (bx0 + nb);
                if constexpr (LmheadStream) {
                    const char * pf0 = (const char *) (bx0 + (ST_PANELS == 4 ? 4 : 1));
                    _mm_prefetch(pf0,       _MM_HINT_NTA);
                    _mm_prefetch(pf0 + 128, _MM_HINT_NTA);
                    _mm_prefetch(pf0 + 256, _MM_HINT_NTA);
                    const char * pf1 = (const char *) (bx1 + (ST_PANELS == 4 ? 4 : 1));
                    _mm_prefetch(pf1,       _MM_HINT_NTA);
                    _mm_prefetch(pf1 + 128, _MM_HINT_NTA);
                    _mm_prefetch(pf1 + 256, _MM_HINT_NTA);
                }
                __m256i iacc_p0[2] = { _mm256_setzero_si256(), _mm256_setzero_si256() };
                __m256i iacc_p1[2] = { _mm256_setzero_si256(), _mm256_setzero_si256() };
                wt_c14_stream_tq_block_2p_avx2<SignMode>(bx0, bx1, blut, iacc_p0, iacc_p1);

                const __m256 prev0 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(s + col +  0);
                const __m256 prev1 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(s + col +  8);
                const __m256 prev2 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(s + col + 16);
                const __m256 prev3 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(s + col + 24);
                _mm256_storeu_ps(s + col +  0, _mm256_fmadd_ps(_mm256_mul_ps(wt_fp16x8_to_fp32(&bx0->d[0]), vd1_256), _mm256_cvtepi32_ps(iacc_p0[0]), prev0));
                _mm256_storeu_ps(s + col +  8, _mm256_fmadd_ps(_mm256_mul_ps(wt_fp16x8_to_fp32(&bx0->d[8]), vd1_256), _mm256_cvtepi32_ps(iacc_p0[1]), prev1));
                _mm256_storeu_ps(s + col + 16, _mm256_fmadd_ps(_mm256_mul_ps(wt_fp16x8_to_fp32(&bx1->d[0]), vd1_256), _mm256_cvtepi32_ps(iacc_p1[0]), prev2));
                _mm256_storeu_ps(s + col + 24, _mm256_fmadd_ps(_mm256_mul_ps(wt_fp16x8_to_fp32(&bx1->d[8]), vd1_256), _mm256_cvtepi32_ps(iacc_p1[1]), prev3));
            }
            if (col < col_end) {
                const struct block_tq1_0_c14x16 * bx = (ST_PANELS == 4)
                    ? (vx + ((size_t) (col >> 6) * nb + b) * 4 + ((col >> 4) & 3))
                    : (vx + (size_t) (col / 16) * nb + b);
                __m256i iacc[2] = { _mm256_setzero_si256(), _mm256_setzero_si256() };
                wt_c14_stream_tq_block_1p2t_avx2<SignMode>(bx, blut, iacc);
                const __m256 prev0 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(s + col + 0);
                const __m256 prev1 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(s + col + 8);
                _mm256_storeu_ps(s + col + 0, _mm256_fmadd_ps(_mm256_mul_ps(wt_fp16x8_to_fp32(&bx->d[0]), vd1_256), _mm256_cvtepi32_ps(iacc[0]), prev0));
                _mm256_storeu_ps(s + col + 8, _mm256_fmadd_ps(_mm256_mul_ps(wt_fp16x8_to_fp32(&bx->d[8]), vd1_256), _mm256_cvtepi32_ps(iacc[1]), prev1));
            }
        }
    }
#elif WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const int nc_tile = 256;
    for (int col_base = 0; col_base < nc; col_base += nc_tile) {
        const int col_end = std::min(nc, col_base + nc_tile);
        for (int b = 0; b < nb; ++b) {
            const struct wukong_c14_triplet_lut * blut = lut + (size_t) b * 86;
#if defined(__clang__) || defined(__GNUC__)
            __asm__ volatile("" : "+r"(blut));
#endif
            const __m128 vd1 = _mm_set1_ps(vy[b].d);
            for (int col = col_base; col < col_end; col += 16) {
                const struct block_tq1_0_c14x16 * bx = (ST_PANELS == 4)
                    ? (vx + ((size_t) (col >> 6) * nb + b) * 4 + ((col >> 4) & 3))
                    : (vx + (size_t) (col / 16) * nb + b);
                if constexpr (LmheadStream) {
                    const char * pf = (const char *) (bx + (ST_PANELS == 4 ? 4 : 1));
                    _mm_prefetch(pf,       _MM_HINT_NTA);
                    _mm_prefetch(pf + 128, _MM_HINT_NTA);
                    _mm_prefetch(pf + 256, _MM_HINT_NTA);
                }
                __m128i iacc[4] = { _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128() };
                wt_c14_stream_tq_block<SignMode>(bx, blut, iacc);
                for (int g = 0; g < 4; ++g) {
                    const __m128 vd0  = wt_fp16x4_to_fp32(&bx->d[g * 4]);
                    const __m128 prev = (b == 0) ? _mm_setzero_ps() : _mm_loadu_ps(s + col + g * 4);
                    _mm_storeu_ps(s + col + g * 4, wt_fmadd_ps(_mm_mul_ps(vd0, vd1), _mm_cvtepi32_ps(iacc[g]), prev));
                }
            }
        }
    }
#else
    GGML_UNUSED(SignMode);
    GGML_UNUSED(LmheadStream);
    for (int col = 0; col < nc; col += 16) {
        float sumf[16] = {};
        for (int b = 0; b < nb; ++b) {
            const struct block_tq1_0_c14x16 * bx_b = (ST_PANELS == 4)
                ? (vx + ((size_t) (col >> 6) * nb + b) * 4 + ((col >> 4) & 3))
                : (vx + (size_t) (col / 16) * nb + b);
            const struct wukong_c14_triplet_lut * blut = lut + (size_t) b * 86;
            const float d1 = vy[b].d;
            for (int r = 0; r < 16; ++r) {
                uint8_t c[86], sg[86];
                for (int o = 0; o < 10; ++o) c14_unpack_oct_row(&bx_b->octs[o], r, &c[o * 8], &sg[o * 8]);
                c14_unpack_tail6_row(&bx_b->tail6, r, &c[80], &sg[80]);
                int32_t isum = 0;
                for (int k = 0; k < 86; ++k) {
                    const struct wukong_c14_triplet_lut & L = blut[k];
                    const int16_t v = (int16_t) ((uint16_t) L.lo[c[k]] | ((uint16_t) L.hi[c[k]] << 8));
                    isum += sg[k] ? -v : v;
                }
                sumf[r] += wt_fp16_to_fp32(bx_b->d[r]) * d1 * (float) isum;
            }
        }
        for (int r = 0; r < 16; ++r) s[col + r] = sumf[r];
    }
#endif
}

void wukong_c14_psignw_gemv_ptq1_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_ptq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut, int nc) {
    wt_c14_gemv_ptq1_0_impl<WUKONG_C14_SIGN_PSIGNW>(n, s, vx, vy, lut, nc);
}

void wukong_c14_xor_gemv_ptq1_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_ptq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut, int nc) {
    wt_c14_gemv_ptq1_0_impl<WUKONG_C14_SIGN_XOR>(n, s, vx, vy, lut, nc);
}

void wukong_c14_vpcmov_gemv_ptq1_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_ptq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut, int nc) {
    wt_c14_gemv_ptq1_0_impl<WUKONG_C14_SIGN_VPCMOV>(n, s, vx, vy, lut, nc);
}

void wukong_c14_geo_gemv_ptq1_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_ptq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, int nc) {
    const int nb = n / QK_PTQ1_0;
#if WUKONG_TERNARY_AVX2
    const int nc_tile = 256;
    for (int col_base = 0; col_base < nc; col_base += nc_tile) {
        const int col_end = std::min(nc, col_base + nc_tile);
        for (int b = 0; b < nb; ++b) {
            alignas(32) struct wukong_c14_triplet_lut blut[44];
            const block_q8_0 * by = vy + (size_t) b * 4;
            wukong_c14_build_lut_q8_0_geo(by, 4, blut);
            const __m256 vd1_256[4] = {
                _mm256_set1_ps(wt_fp16_to_fp32(by[0].d)),
                _mm256_set1_ps(wt_fp16_to_fp32(by[1].d)),
                _mm256_set1_ps(wt_fp16_to_fp32(by[2].d)),
                _mm256_set1_ps(wt_fp16_to_fp32(by[3].d)),
            };
            int col = col_base;
            for (; col + 32 <= col_end; col += 32) {
                const struct block_ptq1_0_c14x16 * bx0 = vx + (size_t) (col / 16) * nb + b;
                const struct block_ptq1_0_c14x16 * bx1 = bx0 + nb;
                __m256 subf_p0[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
                __m256 subf_p1[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
                wt_c14_stream_ptq1_block_2p_avx2<WUKONG_C14_SIGN_PSIGNW>(bx0, bx1, blut, vd1_256, subf_p0, subf_p1);

                const __m256 prev0 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(s + col +  0);
                const __m256 prev1 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(s + col +  8);
                const __m256 prev2 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(s + col + 16);
                const __m256 prev3 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(s + col + 24);
                _mm256_storeu_ps(s + col +  0, _mm256_fmadd_ps(subf_p0[0], wt_fp16x8_to_fp32(&bx0->d[0]), prev0));
                _mm256_storeu_ps(s + col +  8, _mm256_fmadd_ps(subf_p0[1], wt_fp16x8_to_fp32(&bx0->d[8]), prev1));
                _mm256_storeu_ps(s + col + 16, _mm256_fmadd_ps(subf_p1[0], wt_fp16x8_to_fp32(&bx1->d[0]), prev2));
                _mm256_storeu_ps(s + col + 24, _mm256_fmadd_ps(subf_p1[1], wt_fp16x8_to_fp32(&bx1->d[8]), prev3));
            }
            if (col < col_end) {
                const struct block_ptq1_0_c14x16 * bx = vx + (size_t) (col / 16) * nb + b;
                __m256 subf[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
                wt_c14_stream_ptq1_block_1p2t_avx2<WUKONG_C14_SIGN_PSIGNW>(bx, blut, vd1_256, subf);
                const __m256 prev0 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(s + col + 0);
                const __m256 prev1 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(s + col + 8);
                _mm256_storeu_ps(s + col + 0, _mm256_fmadd_ps(subf[0], wt_fp16x8_to_fp32(&bx->d[0]), prev0));
                _mm256_storeu_ps(s + col + 8, _mm256_fmadd_ps(subf[1], wt_fp16x8_to_fp32(&bx->d[8]), prev1));
            }
        }
    }
#elif WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const int nc_tile = 256;
    for (int col_base = 0; col_base < nc; col_base += nc_tile) {
        const int col_end = std::min(nc, col_base + nc_tile);
        for (int b = 0; b < nb; ++b) {
            alignas(16) struct wukong_c14_triplet_lut blut[44];
            const block_q8_0 * by = vy + (size_t) b * 4;
            wukong_c14_build_lut_q8_0_geo(by, 4, blut);
            const __m128 vd1[4] = {
                _mm_set1_ps(wt_fp16_to_fp32(by[0].d)),
                _mm_set1_ps(wt_fp16_to_fp32(by[1].d)),
                _mm_set1_ps(wt_fp16_to_fp32(by[2].d)),
                _mm_set1_ps(wt_fp16_to_fp32(by[3].d)),
            };
            for (int col = col_base; col < col_end; col += 16) {
                const struct block_ptq1_0_c14x16 * bx = vx + (size_t) (col / 16) * nb + b;
                __m128 subf[4] = { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                wt_c14_stream_ptq1_block<WUKONG_C14_SIGN_PSIGNW>(bx, blut, vd1, subf);
                for (int g = 0; g < 4; ++g) {
                    const __m128 vd0  = wt_fp16x4_to_fp32(&bx->d[g * 4]);
                    const __m128 prev = (b == 0) ? _mm_setzero_ps() : _mm_loadu_ps(s + col + g * 4);
                    _mm_storeu_ps(s + col + g * 4, wt_fmadd_ps(subf[g], vd0, prev));
                }
            }
        }
    }
#else
    std::vector<wukong_c14_triplet_lut> luts((size_t) nb * 44);
    wukong_c14_build_lut_q8_0(vy, nb * 4, luts.data());
    wt_c14_gemv_ptq1_0_impl<WUKONG_C14_SIGN_XOR>(n, s, vx, vy, luts.data(), nc);
#endif
}

void wukong_c14_psignw_gemv_tq1_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_tq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut, int nc) {
    wt_c14_gemv_tq_impl<WUKONG_C14_SIGN_PSIGNW>(n, s, vx, vy, lut, nc);
}

void wukong_c14_xor_gemv_tq1_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_tq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut, int nc) {
    wt_c14_gemv_tq_impl<WUKONG_C14_SIGN_XOR>(n, s, vx, vy, lut, nc);
}

void wukong_c14_vpcmov_gemv_tq1_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_tq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut, int nc) {
    wt_c14_gemv_tq_impl<WUKONG_C14_SIGN_VPCMOV>(n, s, vx, vy, lut, nc);
}

void wukong_c14_geo_gemv_tq1_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_tq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, int nc) {
    const int nb = n / QK_K;
#if WUKONG_TERNARY_AVX2
    const int nc_tile = 256;
    for (int col_base = 0; col_base < nc; col_base += nc_tile) {
        const int col_end = std::min(nc, col_base + nc_tile);
        for (int b = 0; b < nb; ++b) {
            alignas(32) struct wukong_c14_triplet_lut blut[86];
            wukong_c14_build_lut_q8_K_geo(&vy[b], 1, blut);
            const __m256 vd1_256 = _mm256_set1_ps(vy[b].d);
            int col = col_base;
            for (; col + 32 <= col_end; col += 32) {
                const struct block_tq1_0_c14x16 * bx0 = vx + (size_t) (col / 16) * nb + b;
                const struct block_tq1_0_c14x16 * bx1 = bx0 + nb;
                __m256i iacc_p0[2] = { _mm256_setzero_si256(), _mm256_setzero_si256() };
                __m256i iacc_p1[2] = { _mm256_setzero_si256(), _mm256_setzero_si256() };
                wt_c14_stream_tq_block_2p_avx2<WUKONG_C14_SIGN_PSIGNW>(bx0, bx1, blut, iacc_p0, iacc_p1);

                const __m256 prev0 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(s + col +  0);
                const __m256 prev1 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(s + col +  8);
                const __m256 prev2 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(s + col + 16);
                const __m256 prev3 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(s + col + 24);
                _mm256_storeu_ps(s + col +  0, _mm256_fmadd_ps(_mm256_mul_ps(wt_fp16x8_to_fp32(&bx0->d[0]), vd1_256), _mm256_cvtepi32_ps(iacc_p0[0]), prev0));
                _mm256_storeu_ps(s + col +  8, _mm256_fmadd_ps(_mm256_mul_ps(wt_fp16x8_to_fp32(&bx0->d[8]), vd1_256), _mm256_cvtepi32_ps(iacc_p0[1]), prev1));
                _mm256_storeu_ps(s + col + 16, _mm256_fmadd_ps(_mm256_mul_ps(wt_fp16x8_to_fp32(&bx1->d[0]), vd1_256), _mm256_cvtepi32_ps(iacc_p1[0]), prev2));
                _mm256_storeu_ps(s + col + 24, _mm256_fmadd_ps(_mm256_mul_ps(wt_fp16x8_to_fp32(&bx1->d[8]), vd1_256), _mm256_cvtepi32_ps(iacc_p1[1]), prev3));
            }
            if (col < col_end) {
                const struct block_tq1_0_c14x16 * bx = vx + (size_t) (col / 16) * nb + b;
                __m256i iacc[2] = { _mm256_setzero_si256(), _mm256_setzero_si256() };
                wt_c14_stream_tq_block_1p2t_avx2<WUKONG_C14_SIGN_PSIGNW>(bx, blut, iacc);
                const __m256 prev0 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(s + col + 0);
                const __m256 prev1 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(s + col + 8);
                _mm256_storeu_ps(s + col + 0, _mm256_fmadd_ps(_mm256_mul_ps(wt_fp16x8_to_fp32(&bx->d[0]), vd1_256), _mm256_cvtepi32_ps(iacc[0]), prev0));
                _mm256_storeu_ps(s + col + 8, _mm256_fmadd_ps(_mm256_mul_ps(wt_fp16x8_to_fp32(&bx->d[8]), vd1_256), _mm256_cvtepi32_ps(iacc[1]), prev1));
            }
        }
    }
#elif WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const int nc_tile = 256;
    for (int col_base = 0; col_base < nc; col_base += nc_tile) {
        const int col_end = std::min(nc, col_base + nc_tile);
        for (int b = 0; b < nb; ++b) {
            alignas(16) struct wukong_c14_triplet_lut blut[86];
            wukong_c14_build_lut_q8_K_geo(&vy[b], 1, blut);
            const __m128 vd1 = _mm_set1_ps(vy[b].d);
            for (int col = col_base; col < col_end; col += 16) {
                const struct block_tq1_0_c14x16 * bx = vx + (size_t) (col / 16) * nb + b;
                __m128i iacc[4] = { _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128() };
                wt_c14_stream_tq_block<WUKONG_C14_SIGN_PSIGNW>(bx, blut, iacc);
                for (int g = 0; g < 4; ++g) {
                    const __m128 vd0  = wt_fp16x4_to_fp32(&bx->d[g * 4]);
                    const __m128 prev = (b == 0) ? _mm_setzero_ps() : _mm_loadu_ps(s + col + g * 4);
                    _mm_storeu_ps(s + col + g * 4, wt_fmadd_ps(_mm_mul_ps(vd0, vd1), _mm_cvtepi32_ps(iacc[g]), prev));
                }
            }
        }
    }
#else
    std::vector<wukong_c14_triplet_lut> luts((size_t) nb * 86);
    wukong_c14_build_lut_q8_K(vy, nb, luts.data());
    wt_c14_gemv_tq_impl<WUKONG_C14_SIGN_XOR>(n, s, vx, vy, luts.data(), nc);
#endif
}

void wukong_c14_psignw_gemv_tq2_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_tq2_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut, int nc) {
    wt_c14_gemv_tq_impl<WUKONG_C14_SIGN_PSIGNW>(n, s, (const struct block_tq1_0_c14x16 *) vx, vy, lut, nc);
}

void wukong_c14_xor_gemv_tq2_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_tq2_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut, int nc) {
    wt_c14_gemv_tq_impl<WUKONG_C14_SIGN_XOR>(n, s, (const struct block_tq1_0_c14x16 *) vx, vy, lut, nc);
}

void wukong_c14_vpcmov_gemv_tq2_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_tq2_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut, int nc) {
    wt_c14_gemv_tq_impl<WUKONG_C14_SIGN_VPCMOV>(n, s, (const struct block_tq1_0_c14x16 *) vx, vy, lut, nc);
}

void wukong_c14_geo_gemv_tq2_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_tq2_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, int nc) {
    wukong_c14_geo_gemv_tq1_0_x16(n, s, (const struct block_tq1_0_c14x16 *) vx, vy, nc);
}

// ============================================================================
// C-14 T=4 Multi-Row GEMM Kernels (Weight+Sign Decoded Once Across 4 Rows)
// ============================================================================

#if WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))

template <enum wukong_c14_sign_mode SignMode, int BitK>
static inline void wt_c14_gemm4_triplet(
    __m128i idx, __m128i sg, __m128i aux,
    const struct wukong_c14_triplet_lut * bl0,
    const struct wukong_c14_triplet_lut * bl1,
    const struct wukong_c14_triplet_lut * bl2,
    const struct wukong_c14_triplet_lut * bl3,
    __m128i ev[4], __m128i od[4]) {
    const struct wukong_c14_triplet_lut * bl[4] = { bl0, bl1, bl2, bl3 };
    const __m128i t_sh = wt_c14_sg_msb<BitK>(sg);

    if constexpr (SignMode == WUKONG_C14_SIGN_PSIGNW) {
        const __m128i t_nz  = _mm_or_si128(t_sh, aux);
        const __m128i sm_ev = _mm_unpacklo_epi8(t_nz, t_nz);
        const __m128i sm_od = _mm_unpackhi_epi8(t_nz, t_nz);
        for (int t = 0; t < 4; ++t) {
            const __m128i vlo = wt_vpperm_16(_mm_loadu_si128((const __m128i *) bl[t]->lo), idx);
            const __m128i vhi = wt_vpperm_16(_mm_loadu_si128((const __m128i *) bl[t]->hi), idx);
            ev[t] = _mm_add_epi16(ev[t], _mm_sign_epi16(_mm_unpacklo_epi8(vlo, vhi), sm_ev));
            od[t] = _mm_add_epi16(od[t], _mm_sign_epi16(_mm_unpackhi_epi8(vlo, vhi), sm_od));
        }
    } else if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
        const __m128i m8   = _mm_cmpgt_epi8(aux, t_sh);
        const __m128i m_ev = _mm_unpacklo_epi8(m8, m8);
        const __m128i m_od = _mm_unpackhi_epi8(m8, m8);
        for (int t = 0; t < 4; ++t) {
            const __m128i vlo = wt_vpperm_16(_mm_loadu_si128((const __m128i *) bl[t]->lo), idx);
            const __m128i vhi = wt_vpperm_16(_mm_loadu_si128((const __m128i *) bl[t]->hi), idx);
            ev[t] = _mm_add_epi16(ev[t], _mm_xor_si128(_mm_unpacklo_epi8(vlo, vhi), m_ev));
            od[t] = _mm_add_epi16(od[t], _mm_xor_si128(_mm_unpackhi_epi8(vlo, vhi), m_od));
        }
    } else {
        const __m128i m8   = _mm_cmpgt_epi8(aux, t_sh);
        const __m128i m_ev = _mm_unpacklo_epi8(m8, m8);
        const __m128i m_od = _mm_unpackhi_epi8(m8, m8);
        for (int t = 0; t < 4; ++t) {
            const __m128i vlo    = wt_vpperm_16(_mm_loadu_si128((const __m128i *) bl[t]->lo), idx);
            const __m128i vhi    = wt_vpperm_16(_mm_loadu_si128((const __m128i *) bl[t]->hi), idx);
            const __m128i val_ev = _mm_unpacklo_epi8(vlo, vhi);
            const __m128i val_od = _mm_unpackhi_epi8(vlo, vhi);
            const __m128i pos_ev = _mm_add_epi16(ev[t], val_ev);
            const __m128i neg_ev = _mm_sub_epi16(ev[t], val_ev);
            const __m128i pos_od = _mm_add_epi16(od[t], val_od);
            const __m128i neg_od = _mm_sub_epi16(od[t], val_od);
#if defined(__XOP__)
            ev[t] = _mm_cmov_si128(neg_ev, pos_ev, m_ev);
            od[t] = _mm_cmov_si128(neg_od, pos_od, m_od);
#else
            ev[t] = _mm_or_si128(_mm_and_si128(m_ev, neg_ev), _mm_andnot_si128(m_ev, pos_ev));
            od[t] = _mm_or_si128(_mm_and_si128(m_od, neg_od), _mm_andnot_si128(m_od, pos_od));
#endif
        }
    }
}

template <enum wukong_c14_sign_mode SignMode>
static inline void wt_c14_gemm4_oct_full(
    const struct block_c14_oct * oct,
    const struct wukong_c14_triplet_lut * bl0,
    const struct wukong_c14_triplet_lut * bl1,
    const struct wukong_c14_triplet_lut * bl2,
    const struct wukong_c14_triplet_lut * bl3,
    __m128i m0F, __m128i aux, __m128i pop_lut,
    __m128i ev[4], __m128i od[4], __m128i * pop8_acc) {
    const __m128i sg = _mm_loadu_si128((const __m128i *) oct->sgn);
    __m128i w = _mm_loadu_si128((const __m128i *) oct->nib[0]);
    wt_c14_gemm4_triplet<SignMode, 0>(_mm_and_si128(w, m0F), sg, aux, bl0+0, bl1+0, bl2+0, bl3+0, ev, od);
    wt_c14_gemm4_triplet<SignMode, 1>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg, aux, bl0+1, bl1+1, bl2+1, bl3+1, ev, od);
    w = _mm_loadu_si128((const __m128i *) oct->nib[1]);
    wt_c14_gemm4_triplet<SignMode, 2>(_mm_and_si128(w, m0F), sg, aux, bl0+2, bl1+2, bl2+2, bl3+2, ev, od);
    wt_c14_gemm4_triplet<SignMode, 3>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg, aux, bl0+3, bl1+3, bl2+3, bl3+3, ev, od);
    w = _mm_loadu_si128((const __m128i *) oct->nib[2]);
    wt_c14_gemm4_triplet<SignMode, 4>(_mm_and_si128(w, m0F), sg, aux, bl0+4, bl1+4, bl2+4, bl3+4, ev, od);
    wt_c14_gemm4_triplet<SignMode, 5>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg, aux, bl0+5, bl1+5, bl2+5, bl3+5, ev, od);
    w = _mm_loadu_si128((const __m128i *) oct->nib[3]);
    wt_c14_gemm4_triplet<SignMode, 6>(_mm_and_si128(w, m0F), sg, aux, bl0+6, bl1+6, bl2+6, bl3+6, ev, od);
    wt_c14_gemm4_triplet<SignMode, 7>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg, aux, bl0+7, bl1+7, bl2+7, bl3+7, ev, od);
    if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
        *pop8_acc = _mm_add_epi8(*pop8_acc, wt_c14_popcnt_epi8(sg, pop_lut, m0F));
    } else {
        GGML_UNUSED(pop_lut);
        GGML_UNUSED(pop8_acc);
    }
}

static inline void wt_flush_i16_to_acc(
    __m128i sub_ev, __m128i sub_od, __m128 vd1, float acc16[16]) {
    __m128i i0, i1, i2, i3;
    wt_cvtepi16_epi32_pair(sub_ev, &i0, &i1);
    wt_cvtepi16_epi32_pair(sub_od, &i2, &i3);
    _mm_store_ps(acc16 +  0, wt_fmadd_ps(vd1, _mm_cvtepi32_ps(i0), _mm_load_ps(acc16 +  0)));
    _mm_store_ps(acc16 +  4, wt_fmadd_ps(vd1, _mm_cvtepi32_ps(i1), _mm_load_ps(acc16 +  4)));
    _mm_store_ps(acc16 +  8, wt_fmadd_ps(vd1, _mm_cvtepi32_ps(i2), _mm_load_ps(acc16 +  8)));
    _mm_store_ps(acc16 + 12, wt_fmadd_ps(vd1, _mm_cvtepi32_ps(i3), _mm_load_ps(acc16 + 12)));
}

#if WUKONG_TERNARY_AVX2

template <enum wukong_c14_sign_mode SignMode, int BitK>
static WUKONG_ALWAYS_INLINE void wt_c14_gemm4_triplet_2p_avx2(
    __m256i idx_p0p1, __m256i sg_p0p1, __m256i aux256,
    const struct wukong_c14_triplet_lut * bl0,
    const struct wukong_c14_triplet_lut * bl1,
    const struct wukong_c14_triplet_lut * bl2,
    const struct wukong_c14_triplet_lut * bl3,
    __m256i ev[4], __m256i od[4]) {
    const struct wukong_c14_triplet_lut * bl[4] = { bl0, bl1, bl2, bl3 };
    const __m256i t_sh = wt_c14_sg256_msb<BitK>(sg_p0p1);

    if constexpr (SignMode == WUKONG_C14_SIGN_PSIGNW) {
        const __m256i t_nz  = _mm256_or_si256(t_sh, aux256);
        const __m256i sm_ev = _mm256_unpacklo_epi8(t_nz, t_nz);
        const __m256i sm_od = _mm256_unpackhi_epi8(t_nz, t_nz);
        for (int t = 0; t < 4; ++t) {
            const __m256i vlo = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) bl[t]->lo)), idx_p0p1);
            const __m256i vhi = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) bl[t]->hi)), idx_p0p1);
            ev[t] = _mm256_add_epi16(ev[t], _mm256_sign_epi16(_mm256_unpacklo_epi8(vlo, vhi), sm_ev));
            od[t] = _mm256_add_epi16(od[t], _mm256_sign_epi16(_mm256_unpackhi_epi8(vlo, vhi), sm_od));
        }
    } else if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
        const __m256i m8   = _mm256_cmpgt_epi8(aux256, t_sh);
        const __m256i m_ev = _mm256_unpacklo_epi8(m8, m8);
        const __m256i m_od = _mm256_unpackhi_epi8(m8, m8);
        for (int t = 0; t < 4; ++t) {
            const __m256i vlo = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) bl[t]->lo)), idx_p0p1);
            const __m256i vhi = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) bl[t]->hi)), idx_p0p1);
            ev[t] = _mm256_add_epi16(ev[t], _mm256_xor_si256(_mm256_unpacklo_epi8(vlo, vhi), m_ev));
            od[t] = _mm256_add_epi16(od[t], _mm256_xor_si256(_mm256_unpackhi_epi8(vlo, vhi), m_od));
        }
    } else {
        const __m256i m8   = _mm256_cmpgt_epi8(aux256, t_sh);
        const __m256i m_ev = _mm256_unpacklo_epi8(m8, m8);
        const __m256i m_od = _mm256_unpackhi_epi8(m8, m8);
        for (int t = 0; t < 4; ++t) {
            const __m256i vlo    = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) bl[t]->lo)), idx_p0p1);
            const __m256i vhi    = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) bl[t]->hi)), idx_p0p1);
            const __m256i val_ev = _mm256_unpacklo_epi8(vlo, vhi);
            const __m256i val_od = _mm256_unpackhi_epi8(vlo, vhi);
            const __m256i pos_ev = _mm256_add_epi16(ev[t], val_ev);
            const __m256i neg_ev = _mm256_sub_epi16(ev[t], val_ev);
            const __m256i pos_od = _mm256_add_epi16(od[t], val_od);
            const __m256i neg_od = _mm256_sub_epi16(od[t], val_od);
            ev[t] = _mm256_blendv_epi8(pos_ev, neg_ev, m_ev);
            od[t] = _mm256_blendv_epi8(pos_od, neg_od, m_od);
        }
    }
}

template <enum wukong_c14_sign_mode SignMode>
static WUKONG_ALWAYS_INLINE void wt_c14_gemm4_oct_full_2p_avx2(
    const struct block_c14_oct * oct0,
    const struct block_c14_oct * oct1,
    const struct wukong_c14_triplet_lut * bl0,
    const struct wukong_c14_triplet_lut * bl1,
    const struct wukong_c14_triplet_lut * bl2,
    const struct wukong_c14_triplet_lut * bl3,
    __m256i m0F256, __m256i aux256, __m256i pop_lut256,
    __m256i ev[4], __m256i od[4], __m256i * pop8_acc) {
    const __m256i sg = wt_load_2p_128(oct0->sgn, oct1->sgn);
    __m256i w = wt_load_2p_128(oct0->nib[0], oct1->nib[0]);
    wt_c14_gemm4_triplet_2p_avx2<SignMode, 0>(_mm256_and_si256(w, m0F256), sg, aux256, bl0+0, bl1+0, bl2+0, bl3+0, ev, od);
    wt_c14_gemm4_triplet_2p_avx2<SignMode, 1>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg, aux256, bl0+1, bl1+1, bl2+1, bl3+1, ev, od);
    w = wt_load_2p_128(oct0->nib[1], oct1->nib[1]);
    wt_c14_gemm4_triplet_2p_avx2<SignMode, 2>(_mm256_and_si256(w, m0F256), sg, aux256, bl0+2, bl1+2, bl2+2, bl3+2, ev, od);
    wt_c14_gemm4_triplet_2p_avx2<SignMode, 3>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg, aux256, bl0+3, bl1+3, bl2+3, bl3+3, ev, od);
    w = wt_load_2p_128(oct0->nib[2], oct1->nib[2]);
    wt_c14_gemm4_triplet_2p_avx2<SignMode, 4>(_mm256_and_si256(w, m0F256), sg, aux256, bl0+4, bl1+4, bl2+4, bl3+4, ev, od);
    wt_c14_gemm4_triplet_2p_avx2<SignMode, 5>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg, aux256, bl0+5, bl1+5, bl2+5, bl3+5, ev, od);
    w = wt_load_2p_128(oct0->nib[3], oct1->nib[3]);
    wt_c14_gemm4_triplet_2p_avx2<SignMode, 6>(_mm256_and_si256(w, m0F256), sg, aux256, bl0+6, bl1+6, bl2+6, bl3+6, ev, od);
    wt_c14_gemm4_triplet_2p_avx2<SignMode, 7>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg, aux256, bl0+7, bl1+7, bl2+7, bl3+7, ev, od);
    if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
        *pop8_acc = _mm256_add_epi8(*pop8_acc, wt_c14_popcnt_epi8_avx2(sg, pop_lut256, m0F256));
    } else {
        GGML_UNUSED(pop_lut256);
        GGML_UNUSED(pop8_acc);
    }
}

template <enum wukong_c14_sign_mode SignMode, int Bit0>
static WUKONG_ALWAYS_INLINE void wt_c14_gemm4_pair_1p2t_avx2(
    const uint8_t * nib_ptr, __m256i sg256, __m256i aux256, __m256i m0F256, __m256i shift_0_4,
    const struct wukong_c14_triplet_lut * bl0,
    const struct wukong_c14_triplet_lut * bl1,
    const struct wukong_c14_triplet_lut * bl2,
    const struct wukong_c14_triplet_lut * bl3,
    __m256i ev[4], __m256i od[4]) {
    const struct wukong_c14_triplet_lut * bl[4] = { bl0, bl1, bl2, bl3 };
    const __m256i w256   = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) nib_ptr));
    const __m256i idx_01 = _mm256_and_si256(_mm256_srlv_epi64(w256, shift_0_4), m0F256);
    const __m256i sh_vec = _mm256_set_epi32(
        6 - Bit0, 6 - Bit0, 6 - Bit0, 6 - Bit0,
        7 - Bit0, 7 - Bit0, 7 - Bit0, 7 - Bit0);
    const __m256i t_sh = _mm256_sllv_epi32(sg256, sh_vec);

    if constexpr (SignMode == WUKONG_C14_SIGN_PSIGNW) {
        const __m256i t_nz  = _mm256_or_si256(t_sh, aux256);
        const __m256i sm_ev = _mm256_unpacklo_epi8(t_nz, t_nz);
        const __m256i sm_od = _mm256_unpackhi_epi8(t_nz, t_nz);
        for (int t = 0; t < 4; ++t) {
            const __m256i vlo = _mm256_shuffle_epi8(wt_load_2p_128(bl[t][0].lo, bl[t][1].lo), idx_01);
            const __m256i vhi = _mm256_shuffle_epi8(wt_load_2p_128(bl[t][0].hi, bl[t][1].hi), idx_01);
            ev[t] = _mm256_add_epi16(ev[t], _mm256_sign_epi16(_mm256_unpacklo_epi8(vlo, vhi), sm_ev));
            od[t] = _mm256_add_epi16(od[t], _mm256_sign_epi16(_mm256_unpackhi_epi8(vlo, vhi), sm_od));
        }
    } else if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
        const __m256i m8   = _mm256_cmpgt_epi8(aux256, t_sh);
        const __m256i m_ev = _mm256_unpacklo_epi8(m8, m8);
        const __m256i m_od = _mm256_unpackhi_epi8(m8, m8);
        for (int t = 0; t < 4; ++t) {
            const __m256i vlo = _mm256_shuffle_epi8(wt_load_2p_128(bl[t][0].lo, bl[t][1].lo), idx_01);
            const __m256i vhi = _mm256_shuffle_epi8(wt_load_2p_128(bl[t][0].hi, bl[t][1].hi), idx_01);
            ev[t] = _mm256_add_epi16(ev[t], _mm256_xor_si256(_mm256_unpacklo_epi8(vlo, vhi), m_ev));
            od[t] = _mm256_add_epi16(od[t], _mm256_xor_si256(_mm256_unpackhi_epi8(vlo, vhi), m_od));
        }
    } else {
        const __m256i m8   = _mm256_cmpgt_epi8(aux256, t_sh);
        const __m256i m_ev = _mm256_unpacklo_epi8(m8, m8);
        const __m256i m_od = _mm256_unpackhi_epi8(m8, m8);
        for (int t = 0; t < 4; ++t) {
            const __m256i vlo    = _mm256_shuffle_epi8(wt_load_2p_128(bl[t][0].lo, bl[t][1].lo), idx_01);
            const __m256i vhi    = _mm256_shuffle_epi8(wt_load_2p_128(bl[t][0].hi, bl[t][1].hi), idx_01);
            const __m256i val_ev = _mm256_unpacklo_epi8(vlo, vhi);
            const __m256i val_od = _mm256_unpackhi_epi8(vlo, vhi);
            const __m256i pos_ev = _mm256_add_epi16(ev[t], val_ev);
            const __m256i neg_ev = _mm256_sub_epi16(ev[t], val_ev);
            const __m256i pos_od = _mm256_add_epi16(od[t], val_od);
            const __m256i neg_od = _mm256_sub_epi16(od[t], val_od);
            ev[t] = _mm256_blendv_epi8(pos_ev, neg_ev, m_ev);
            od[t] = _mm256_blendv_epi8(pos_od, neg_od, m_od);
        }
    }
}

static WUKONG_ALWAYS_INLINE void wt_flush_i16_2p_to_acc_avx2(
    __m256i sub_ev, __m256i sub_od, __m256 vd1_256,
    float acc_p0[16], float acc_p1[16]) {
    const __m256i i0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(sub_ev));
    const __m256i i1 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(sub_od));
    const __m256i i2 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(sub_ev, 1));
    const __m256i i3 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(sub_od, 1));
    _mm256_store_ps(acc_p0 + 0, _mm256_fmadd_ps(vd1_256, _mm256_cvtepi32_ps(i0), _mm256_load_ps(acc_p0 + 0)));
    _mm256_store_ps(acc_p0 + 8, _mm256_fmadd_ps(vd1_256, _mm256_cvtepi32_ps(i1), _mm256_load_ps(acc_p0 + 8)));
    _mm256_store_ps(acc_p1 + 0, _mm256_fmadd_ps(vd1_256, _mm256_cvtepi32_ps(i2), _mm256_load_ps(acc_p1 + 0)));
    _mm256_store_ps(acc_p1 + 8, _mm256_fmadd_ps(vd1_256, _mm256_cvtepi32_ps(i3), _mm256_load_ps(acc_p1 + 8)));
}

static WUKONG_ALWAYS_INLINE void wt_flush_i16_1p_to_acc_avx2(
    __m128i sub_ev, __m128i sub_od, __m256 vd1_256, float acc16[16]) {
    const __m256i i0 = _mm256_cvtepi16_epi32(sub_ev);
    const __m256i i1 = _mm256_cvtepi16_epi32(sub_od);
    _mm256_store_ps(acc16 + 0, _mm256_fmadd_ps(vd1_256, _mm256_cvtepi32_ps(i0), _mm256_load_ps(acc16 + 0)));
    _mm256_store_ps(acc16 + 8, _mm256_fmadd_ps(vd1_256, _mm256_cvtepi32_ps(i1), _mm256_load_ps(acc16 + 8)));
}

#endif // WUKONG_TERNARY_AVX2

#endif // WUKONG_TERNARY_X86 && (SSSE3 || AVX || XOP)

template <enum wukong_c14_sign_mode SignMode, int ST_PANELS = 1>
static void wt_c14_gemm_ptq1_0_impl(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_ptq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc) {
    int r0 = 0;
#if WUKONG_TERNARY_AVX2
    const int nb      = n / QK_PTQ1_0;
    const int nc_tile = 128; // 4 * 1.375 KiB LUT + 2 KiB out = 7.5 KiB << 16 KiB L1D
    const __m256i m0F256     = _mm256_set1_epi8(0x0F);
    const __m256i aux256     = (SignMode == WUKONG_C14_SIGN_PSIGNW) ? _mm256_set1_epi8(1) : _mm256_setzero_si256();
    const __m256i zero256    = _mm256_setzero_si256();
    const __m256i pop_lut256 = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,1,1,2, 1,2,2,3, 1,2,2,3, 2,3,3,4));
    const __m256i shift_0_4  = _mm256_set_epi64x(4, 4, 0, 0);
    const __m128i m0F        = _mm_set1_epi8(0x0F);
    const __m128i aux        = (SignMode == WUKONG_C14_SIGN_PSIGNW) ? _mm_set1_epi8(1) : _mm_setzero_si128();
    const __m128i zero       = _mm_setzero_si128();
    const __m128i pop_lut    = _mm_setr_epi8(0,1,1,2, 1,2,2,3, 1,2,2,3, 2,3,3,4);

    for (; r0 + 4 <= nr; r0 += 4) {
        for (int col_base = 0; col_base < nc; col_base += nc_tile) {
            const int col_end = std::min(nc, col_base + nc_tile);
            for (int b = 0; b < nb; ++b) {
                const block_q8_0 * by0 = vy + (size_t) (r0 + 0) * vy_stride_blocks + (size_t) b * 4;
                const block_q8_0 * by1 = vy + (size_t) (r0 + 1) * vy_stride_blocks + (size_t) b * 4;
                const block_q8_0 * by2 = vy + (size_t) (r0 + 2) * vy_stride_blocks + (size_t) b * 4;
                const block_q8_0 * by3 = vy + (size_t) (r0 + 3) * vy_stride_blocks + (size_t) b * 4;
                const struct wukong_c14_triplet_lut * bl0 = luts + (size_t) (r0 + 0) * lut_stride + (size_t) b * 44;
                const struct wukong_c14_triplet_lut * bl1 = luts + (size_t) (r0 + 1) * lut_stride + (size_t) b * 44;
                const struct wukong_c14_triplet_lut * bl2 = luts + (size_t) (r0 + 2) * lut_stride + (size_t) b * 44;
                const struct wukong_c14_triplet_lut * bl3 = luts + (size_t) (r0 + 3) * lut_stride + (size_t) b * 44;
                int col = col_base;
                for (; col + 32 <= col_end; col += 32) {
                    const struct block_ptq1_0_c14x16 * bx0 = (ST_PANELS == 4)
                        ? (vx + ((size_t) (col >> 6) * nb + b) * 4 + ((col >> 4) & 3))
                        : (vx + (size_t) (col / 16) * nb + b);
                    const struct block_ptq1_0_c14x16 * bx1 = (ST_PANELS == 4) ? (bx0 + 1) : (bx0 + nb);
                    alignas(32) float acc_p0[4][16] = {};
                    alignas(32) float acc_p1[4][16] = {};

                    // sb = 0 (0..10)
                    __m256i ev[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
                    __m256i od[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
                    __m256i pop8_acc = _mm256_setzero_si256();
                    wt_c14_gemm4_oct_full_2p_avx2<SignMode>(&bx0->octs[0], &bx1->octs[0], bl0, bl1, bl2, bl3, m0F256, aux256, pop_lut256, ev, od, &pop8_acc);
                    const __m256i sg1 = wt_load_2p_128(bx0->octs[1].sgn, bx1->octs[1].sgn);
                    __m256i w = wt_load_2p_128(bx0->octs[1].nib[0], bx1->octs[1].nib[0]);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 0>(_mm256_and_si256(w, m0F256), sg1, aux256, bl0+8, bl1+8, bl2+8, bl3+8, ev, od);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 1>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg1, aux256, bl0+9, bl1+9, bl2+9, bl3+9, ev, od);
                    const __m256i w11 = wt_load_2p_128(bx0->octs[1].nib[1], bx1->octs[1].nib[1]);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 2>(_mm256_and_si256(w11, m0F256), sg1, aux256, bl0+10, bl1+10, bl2+10, bl3+10, ev, od);
                    if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                        pop8_acc = _mm256_add_epi8(pop8_acc, wt_c14_popcnt_epi8_avx2(_mm256_and_si256(sg1, _mm256_set1_epi8(0x07)), pop_lut256, m0F256));
                        for (int t = 0; t < 4; ++t) wt_c14_add_pop8_2p_avx2(pop8_acc, zero256, &ev[t], &od[t]);
                    }
                    wt_flush_i16_2p_to_acc_avx2(ev[0], od[0], _mm256_set1_ps(wt_fp16_to_fp32(by0[0].d)), acc_p0[0], acc_p1[0]);
                    wt_flush_i16_2p_to_acc_avx2(ev[1], od[1], _mm256_set1_ps(wt_fp16_to_fp32(by1[0].d)), acc_p0[1], acc_p1[1]);
                    wt_flush_i16_2p_to_acc_avx2(ev[2], od[2], _mm256_set1_ps(wt_fp16_to_fp32(by2[0].d)), acc_p0[2], acc_p1[2]);
                    wt_flush_i16_2p_to_acc_avx2(ev[3], od[3], _mm256_set1_ps(wt_fp16_to_fp32(by3[0].d)), acc_p0[3], acc_p1[3]);

                    // sb = 1 (11..21)
                    for (int t = 0; t < 4; ++t) { ev[t] = _mm256_setzero_si256(); od[t] = _mm256_setzero_si256(); }
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 3>(_mm256_and_si256(_mm256_srli_epi16(w11, 4), m0F256), sg1, aux256, bl0+11, bl1+11, bl2+11, bl3+11, ev, od);
                    w = wt_load_2p_128(bx0->octs[1].nib[2], bx1->octs[1].nib[2]);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 4>(_mm256_and_si256(w, m0F256), sg1, aux256, bl0+12, bl1+12, bl2+12, bl3+12, ev, od);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 5>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg1, aux256, bl0+13, bl1+13, bl2+13, bl3+13, ev, od);
                    w = wt_load_2p_128(bx0->octs[1].nib[3], bx1->octs[1].nib[3]);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 6>(_mm256_and_si256(w, m0F256), sg1, aux256, bl0+14, bl1+14, bl2+14, bl3+14, ev, od);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 7>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg1, aux256, bl0+15, bl1+15, bl2+15, bl3+15, ev, od);
                    const __m256i sg2 = wt_load_2p_128(bx0->octs[2].sgn, bx1->octs[2].sgn);
                    w = wt_load_2p_128(bx0->octs[2].nib[0], bx1->octs[2].nib[0]);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 0>(_mm256_and_si256(w, m0F256), sg2, aux256, bl0+16, bl1+16, bl2+16, bl3+16, ev, od);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 1>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg2, aux256, bl0+17, bl1+17, bl2+17, bl3+17, ev, od);
                    w = wt_load_2p_128(bx0->octs[2].nib[1], bx1->octs[2].nib[1]);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 2>(_mm256_and_si256(w, m0F256), sg2, aux256, bl0+18, bl1+18, bl2+18, bl3+18, ev, od);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 3>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg2, aux256, bl0+19, bl1+19, bl2+19, bl3+19, ev, od);
                    w = wt_load_2p_128(bx0->octs[2].nib[2], bx1->octs[2].nib[2]);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 4>(_mm256_and_si256(w, m0F256), sg2, aux256, bl0+20, bl1+20, bl2+20, bl3+20, ev, od);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 5>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg2, aux256, bl0+21, bl1+21, bl2+21, bl3+21, ev, od);
                    if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                        const __m256i pop8 = _mm256_add_epi8(
                            wt_c14_popcnt_epi8_avx2(_mm256_and_si256(sg1, _mm256_set1_epi8((char) 0xF8)), pop_lut256, m0F256),
                            wt_c14_popcnt_epi8_avx2(_mm256_and_si256(sg2, _mm256_set1_epi8(0x3F)), pop_lut256, m0F256));
                        for (int t = 0; t < 4; ++t) wt_c14_add_pop8_2p_avx2(pop8, zero256, &ev[t], &od[t]);
                    }
                    wt_flush_i16_2p_to_acc_avx2(ev[0], od[0], _mm256_set1_ps(wt_fp16_to_fp32(by0[1].d)), acc_p0[0], acc_p1[0]);
                    wt_flush_i16_2p_to_acc_avx2(ev[1], od[1], _mm256_set1_ps(wt_fp16_to_fp32(by1[1].d)), acc_p0[1], acc_p1[1]);
                    wt_flush_i16_2p_to_acc_avx2(ev[2], od[2], _mm256_set1_ps(wt_fp16_to_fp32(by2[1].d)), acc_p0[2], acc_p1[2]);
                    wt_flush_i16_2p_to_acc_avx2(ev[3], od[3], _mm256_set1_ps(wt_fp16_to_fp32(by3[1].d)), acc_p0[3], acc_p1[3]);

                    // sb = 2 (22..32)
                    for (int t = 0; t < 4; ++t) { ev[t] = _mm256_setzero_si256(); od[t] = _mm256_setzero_si256(); }
                    pop8_acc = _mm256_setzero_si256();
                    w = wt_load_2p_128(bx0->octs[2].nib[3], bx1->octs[2].nib[3]);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 6>(_mm256_and_si256(w, m0F256), sg2, aux256, bl0+22, bl1+22, bl2+22, bl3+22, ev, od);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 7>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg2, aux256, bl0+23, bl1+23, bl2+23, bl3+23, ev, od);
                    wt_c14_gemm4_oct_full_2p_avx2<SignMode>(&bx0->octs[3], &bx1->octs[3], bl0+24, bl1+24, bl2+24, bl3+24, m0F256, aux256, pop_lut256, ev, od, &pop8_acc);
                    const __m256i sg4 = wt_load_2p_128(bx0->octs[4].sgn, bx1->octs[4].sgn);
                    const __m256i w40 = wt_load_2p_128(bx0->octs[4].nib[0], bx1->octs[4].nib[0]);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 0>(_mm256_and_si256(w40, m0F256), sg4, aux256, bl0+32, bl1+32, bl2+32, bl3+32, ev, od);
                    if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                        pop8_acc = _mm256_add_epi8(pop8_acc, _mm256_add_epi8(
                            wt_c14_popcnt_epi8_avx2(_mm256_and_si256(sg2, _mm256_set1_epi8((char) 0xC0)), pop_lut256, m0F256),
                            wt_c14_popcnt_epi8_avx2(_mm256_and_si256(sg4, _mm256_set1_epi8(0x01)), pop_lut256, m0F256)));
                        for (int t = 0; t < 4; ++t) wt_c14_add_pop8_2p_avx2(pop8_acc, zero256, &ev[t], &od[t]);
                    }
                    wt_flush_i16_2p_to_acc_avx2(ev[0], od[0], _mm256_set1_ps(wt_fp16_to_fp32(by0[2].d)), acc_p0[0], acc_p1[0]);
                    wt_flush_i16_2p_to_acc_avx2(ev[1], od[1], _mm256_set1_ps(wt_fp16_to_fp32(by1[2].d)), acc_p0[1], acc_p1[1]);
                    wt_flush_i16_2p_to_acc_avx2(ev[2], od[2], _mm256_set1_ps(wt_fp16_to_fp32(by2[2].d)), acc_p0[2], acc_p1[2]);
                    wt_flush_i16_2p_to_acc_avx2(ev[3], od[3], _mm256_set1_ps(wt_fp16_to_fp32(by3[2].d)), acc_p0[3], acc_p1[3]);

                    // sb = 3 (33..43)
                    for (int t = 0; t < 4; ++t) { ev[t] = _mm256_setzero_si256(); od[t] = _mm256_setzero_si256(); }
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 1>(_mm256_and_si256(_mm256_srli_epi16(w40, 4), m0F256), sg4, aux256, bl0+33, bl1+33, bl2+33, bl3+33, ev, od);
                    w = wt_load_2p_128(bx0->octs[4].nib[1], bx1->octs[4].nib[1]);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 2>(_mm256_and_si256(w, m0F256), sg4, aux256, bl0+34, bl1+34, bl2+34, bl3+34, ev, od);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 3>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg4, aux256, bl0+35, bl1+35, bl2+35, bl3+35, ev, od);
                    w = wt_load_2p_128(bx0->octs[4].nib[2], bx1->octs[4].nib[2]);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 4>(_mm256_and_si256(w, m0F256), sg4, aux256, bl0+36, bl1+36, bl2+36, bl3+36, ev, od);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 5>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg4, aux256, bl0+37, bl1+37, bl2+37, bl3+37, ev, od);
                    w = wt_load_2p_128(bx0->octs[4].nib[3], bx1->octs[4].nib[3]);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 6>(_mm256_and_si256(w, m0F256), sg4, aux256, bl0+38, bl1+38, bl2+38, bl3+38, ev, od);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 7>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg4, aux256, bl0+39, bl1+39, bl2+39, bl3+39, ev, od);

                    const __m256i sgt = wt_load_2p_128(bx0->tail4.sgn, bx1->tail4.sgn);
                    w = wt_load_2p_128(bx0->tail4.nib[0], bx1->tail4.nib[0]);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 0>(_mm256_and_si256(w, m0F256), sgt, aux256, bl0+40, bl1+40, bl2+40, bl3+40, ev, od);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 1>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sgt, aux256, bl0+41, bl1+41, bl2+41, bl3+41, ev, od);
                    w = wt_load_2p_128(bx0->tail4.nib[1], bx1->tail4.nib[1]);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 2>(_mm256_and_si256(w, m0F256), sgt, aux256, bl0+42, bl1+42, bl2+42, bl3+42, ev, od);
                    wt_c14_gemm4_triplet_2p_avx2<SignMode, 3>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sgt, aux256, bl0+43, bl1+43, bl2+43, bl3+43, ev, od);
                    if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                        const __m256i pop8 = _mm256_add_epi8(
                            wt_c14_popcnt_epi8_avx2(_mm256_and_si256(sg4, _mm256_set1_epi8((char) 0xFE)), pop_lut256, m0F256),
                            wt_c14_popcnt_epi8_avx2(sgt, pop_lut256, m0F256));
                        for (int t = 0; t < 4; ++t) wt_c14_add_pop8_2p_avx2(pop8, zero256, &ev[t], &od[t]);
                    }
                    wt_flush_i16_2p_to_acc_avx2(ev[0], od[0], _mm256_set1_ps(wt_fp16_to_fp32(by0[3].d)), acc_p0[0], acc_p1[0]);
                    wt_flush_i16_2p_to_acc_avx2(ev[1], od[1], _mm256_set1_ps(wt_fp16_to_fp32(by1[3].d)), acc_p0[1], acc_p1[1]);
                    wt_flush_i16_2p_to_acc_avx2(ev[2], od[2], _mm256_set1_ps(wt_fp16_to_fp32(by2[3].d)), acc_p0[2], acc_p1[2]);
                    wt_flush_i16_2p_to_acc_avx2(ev[3], od[3], _mm256_set1_ps(wt_fp16_to_fp32(by3[3].d)), acc_p0[3], acc_p1[3]);

                    const __m256 vd0_p0_0 = wt_fp16x8_to_fp32(&bx0->d[0]);
                    const __m256 vd0_p0_1 = wt_fp16x8_to_fp32(&bx0->d[8]);
                    const __m256 vd0_p1_0 = wt_fp16x8_to_fp32(&bx1->d[0]);
                    const __m256 vd0_p1_1 = wt_fp16x8_to_fp32(&bx1->d[8]);
                    for (int t = 0; t < 4; ++t) {
                        float * dst = s + (size_t) (r0 + t) * bs + col;
                        const __m256 prev0 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(dst +  0);
                        const __m256 prev1 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(dst +  8);
                        const __m256 prev2 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(dst + 16);
                        const __m256 prev3 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(dst + 24);
                        _mm256_storeu_ps(dst +  0, _mm256_fmadd_ps(_mm256_load_ps(acc_p0[t] + 0), vd0_p0_0, prev0));
                        _mm256_storeu_ps(dst +  8, _mm256_fmadd_ps(_mm256_load_ps(acc_p0[t] + 8), vd0_p0_1, prev1));
                        _mm256_storeu_ps(dst + 16, _mm256_fmadd_ps(_mm256_load_ps(acc_p1[t] + 0), vd0_p1_0, prev2));
                        _mm256_storeu_ps(dst + 24, _mm256_fmadd_ps(_mm256_load_ps(acc_p1[t] + 8), vd0_p1_1, prev3));
                    }
                }
                if (col < col_end) {
                    const struct block_ptq1_0_c14x16 * bx = (ST_PANELS == 4)
                        ? (vx + ((size_t) (col >> 6) * nb + b) * 4 + ((col >> 4) & 3))
                        : (vx + (size_t) (col / 16) * nb + b);
                    alignas(32) float acc[4][16] = {};
                    __m256i ev256[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
                    __m256i od256[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
                    __m128i ev128[4], od128[4];

                    // sb = 0 (0..10)
                    const __m128i sg0 = _mm_loadu_si128((const __m128i *) bx->octs[0].sgn);
                    const __m256i sg0_256 = _mm256_broadcastsi128_si256(sg0);
                    wt_c14_gemm4_pair_1p2t_avx2<SignMode, 0>(bx->octs[0].nib[0], sg0_256, aux256, m0F256, shift_0_4, bl0+0, bl1+0, bl2+0, bl3+0, ev256, od256);
                    wt_c14_gemm4_pair_1p2t_avx2<SignMode, 2>(bx->octs[0].nib[1], sg0_256, aux256, m0F256, shift_0_4, bl0+2, bl1+2, bl2+2, bl3+2, ev256, od256);
                    wt_c14_gemm4_pair_1p2t_avx2<SignMode, 4>(bx->octs[0].nib[2], sg0_256, aux256, m0F256, shift_0_4, bl0+4, bl1+4, bl2+4, bl3+4, ev256, od256);
                    wt_c14_gemm4_pair_1p2t_avx2<SignMode, 6>(bx->octs[0].nib[3], sg0_256, aux256, m0F256, shift_0_4, bl0+6, bl1+6, bl2+6, bl3+6, ev256, od256);
                    const __m128i sg1 = _mm_loadu_si128((const __m128i *) bx->octs[1].sgn);
                    const __m256i sg1_256 = _mm256_broadcastsi128_si256(sg1);
                    wt_c14_gemm4_pair_1p2t_avx2<SignMode, 0>(bx->octs[1].nib[0], sg1_256, aux256, m0F256, shift_0_4, bl0+8, bl1+8, bl2+8, bl3+8, ev256, od256);
                    for (int t = 0; t < 4; ++t) wt_c14_collapse_1p2t_avx2(ev256[t], od256[t], &ev128[t], &od128[t]);
                    const __m128i w11 = _mm_loadu_si128((const __m128i *) bx->octs[1].nib[1]);
                    wt_c14_gemm4_triplet<SignMode, 2>(_mm_and_si128(w11, m0F), sg1, aux, bl0+10, bl1+10, bl2+10, bl3+10, ev128, od128);
                    if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                        const __m128i pop8 = _mm_add_epi8(wt_c14_popcnt_epi8(sg0, pop_lut, m0F), wt_c14_popcnt_epi8(_mm_and_si128(sg1, _mm_set1_epi8(0x07)), pop_lut, m0F));
                        for (int t = 0; t < 4; ++t) wt_c14_add_pop8(pop8, zero, &ev128[t], &od128[t]);
                    }
                    wt_flush_i16_1p_to_acc_avx2(ev128[0], od128[0], _mm256_set1_ps(wt_fp16_to_fp32(by0[0].d)), acc[0]);
                    wt_flush_i16_1p_to_acc_avx2(ev128[1], od128[1], _mm256_set1_ps(wt_fp16_to_fp32(by1[0].d)), acc[1]);
                    wt_flush_i16_1p_to_acc_avx2(ev128[2], od128[2], _mm256_set1_ps(wt_fp16_to_fp32(by2[0].d)), acc[2]);
                    wt_flush_i16_1p_to_acc_avx2(ev128[3], od128[3], _mm256_set1_ps(wt_fp16_to_fp32(by3[0].d)), acc[3]);

                    // sb = 1 (11..21)
                    for (int t = 0; t < 4; ++t) { ev256[t] = _mm256_setzero_si256(); od256[t] = _mm256_setzero_si256(); }
                    wt_c14_gemm4_pair_1p2t_avx2<SignMode, 4>(bx->octs[1].nib[2], sg1_256, aux256, m0F256, shift_0_4, bl0+12, bl1+12, bl2+12, bl3+12, ev256, od256);
                    wt_c14_gemm4_pair_1p2t_avx2<SignMode, 6>(bx->octs[1].nib[3], sg1_256, aux256, m0F256, shift_0_4, bl0+14, bl1+14, bl2+14, bl3+14, ev256, od256);
                    const __m128i sg2 = _mm_loadu_si128((const __m128i *) bx->octs[2].sgn);
                    const __m256i sg2_256 = _mm256_broadcastsi128_si256(sg2);
                    wt_c14_gemm4_pair_1p2t_avx2<SignMode, 0>(bx->octs[2].nib[0], sg2_256, aux256, m0F256, shift_0_4, bl0+16, bl1+16, bl2+16, bl3+16, ev256, od256);
                    wt_c14_gemm4_pair_1p2t_avx2<SignMode, 2>(bx->octs[2].nib[1], sg2_256, aux256, m0F256, shift_0_4, bl0+18, bl1+18, bl2+18, bl3+18, ev256, od256);
                    wt_c14_gemm4_pair_1p2t_avx2<SignMode, 4>(bx->octs[2].nib[2], sg2_256, aux256, m0F256, shift_0_4, bl0+20, bl1+20, bl2+20, bl3+20, ev256, od256);
                    for (int t = 0; t < 4; ++t) wt_c14_collapse_1p2t_avx2(ev256[t], od256[t], &ev128[t], &od128[t]);
                    wt_c14_gemm4_triplet<SignMode, 3>(_mm_and_si128(_mm_srli_epi16(w11, 4), m0F), sg1, aux, bl0+11, bl1+11, bl2+11, bl3+11, ev128, od128);
                    if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                        const __m128i pop8 = _mm_add_epi8(wt_c14_popcnt_epi8(_mm_and_si128(sg1, _mm_set1_epi8((char) 0xF8)), pop_lut, m0F), wt_c14_popcnt_epi8(_mm_and_si128(sg2, _mm_set1_epi8(0x3F)), pop_lut, m0F));
                        for (int t = 0; t < 4; ++t) wt_c14_add_pop8(pop8, zero, &ev128[t], &od128[t]);
                    }
                    wt_flush_i16_1p_to_acc_avx2(ev128[0], od128[0], _mm256_set1_ps(wt_fp16_to_fp32(by0[1].d)), acc[0]);
                    wt_flush_i16_1p_to_acc_avx2(ev128[1], od128[1], _mm256_set1_ps(wt_fp16_to_fp32(by1[1].d)), acc[1]);
                    wt_flush_i16_1p_to_acc_avx2(ev128[2], od128[2], _mm256_set1_ps(wt_fp16_to_fp32(by2[1].d)), acc[2]);
                    wt_flush_i16_1p_to_acc_avx2(ev128[3], od128[3], _mm256_set1_ps(wt_fp16_to_fp32(by3[1].d)), acc[3]);

                    // sb = 2 (22..32)
                    for (int t = 0; t < 4; ++t) { ev256[t] = _mm256_setzero_si256(); od256[t] = _mm256_setzero_si256(); }
                    wt_c14_gemm4_pair_1p2t_avx2<SignMode, 6>(bx->octs[2].nib[3], sg2_256, aux256, m0F256, shift_0_4, bl0+22, bl1+22, bl2+22, bl3+22, ev256, od256);
                    const __m128i sg3 = _mm_loadu_si128((const __m128i *) bx->octs[3].sgn);
                    const __m256i sg3_256 = _mm256_broadcastsi128_si256(sg3);
                    wt_c14_gemm4_pair_1p2t_avx2<SignMode, 0>(bx->octs[3].nib[0], sg3_256, aux256, m0F256, shift_0_4, bl0+24, bl1+24, bl2+24, bl3+24, ev256, od256);
                    wt_c14_gemm4_pair_1p2t_avx2<SignMode, 2>(bx->octs[3].nib[1], sg3_256, aux256, m0F256, shift_0_4, bl0+26, bl1+26, bl2+26, bl3+26, ev256, od256);
                    wt_c14_gemm4_pair_1p2t_avx2<SignMode, 4>(bx->octs[3].nib[2], sg3_256, aux256, m0F256, shift_0_4, bl0+28, bl1+28, bl2+28, bl3+28, ev256, od256);
                    wt_c14_gemm4_pair_1p2t_avx2<SignMode, 6>(bx->octs[3].nib[3], sg3_256, aux256, m0F256, shift_0_4, bl0+30, bl1+30, bl2+30, bl3+30, ev256, od256);
                    for (int t = 0; t < 4; ++t) wt_c14_collapse_1p2t_avx2(ev256[t], od256[t], &ev128[t], &od128[t]);
                    const __m128i sg4 = _mm_loadu_si128((const __m128i *) bx->octs[4].sgn);
                    const __m128i w40 = _mm_loadu_si128((const __m128i *) bx->octs[4].nib[0]);
                    wt_c14_gemm4_triplet<SignMode, 0>(_mm_and_si128(w40, m0F), sg4, aux, bl0+32, bl1+32, bl2+32, bl3+32, ev128, od128);
                    if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                        const __m128i pop8 = _mm_add_epi8(_mm_add_epi8(
                            wt_c14_popcnt_epi8(_mm_and_si128(sg2, _mm_set1_epi8((char) 0xC0)), pop_lut, m0F),
                            wt_c14_popcnt_epi8(sg3, pop_lut, m0F)),
                            wt_c14_popcnt_epi8(_mm_and_si128(sg4, _mm_set1_epi8(0x01)), pop_lut, m0F));
                        for (int t = 0; t < 4; ++t) wt_c14_add_pop8(pop8, zero, &ev128[t], &od128[t]);
                    }
                    wt_flush_i16_1p_to_acc_avx2(ev128[0], od128[0], _mm256_set1_ps(wt_fp16_to_fp32(by0[2].d)), acc[0]);
                    wt_flush_i16_1p_to_acc_avx2(ev128[1], od128[1], _mm256_set1_ps(wt_fp16_to_fp32(by1[2].d)), acc[1]);
                    wt_flush_i16_1p_to_acc_avx2(ev128[2], od128[2], _mm256_set1_ps(wt_fp16_to_fp32(by2[2].d)), acc[2]);
                    wt_flush_i16_1p_to_acc_avx2(ev128[3], od128[3], _mm256_set1_ps(wt_fp16_to_fp32(by3[2].d)), acc[3]);

                    // sb = 3 (33..43)
                    for (int t = 0; t < 4; ++t) { ev256[t] = _mm256_setzero_si256(); od256[t] = _mm256_setzero_si256(); }
                    const __m256i sg4_256 = _mm256_broadcastsi128_si256(sg4);
                    wt_c14_gemm4_pair_1p2t_avx2<SignMode, 2>(bx->octs[4].nib[1], sg4_256, aux256, m0F256, shift_0_4, bl0+34, bl1+34, bl2+34, bl3+34, ev256, od256);
                    wt_c14_gemm4_pair_1p2t_avx2<SignMode, 4>(bx->octs[4].nib[2], sg4_256, aux256, m0F256, shift_0_4, bl0+36, bl1+36, bl2+36, bl3+36, ev256, od256);
                    wt_c14_gemm4_pair_1p2t_avx2<SignMode, 6>(bx->octs[4].nib[3], sg4_256, aux256, m0F256, shift_0_4, bl0+38, bl1+38, bl2+38, bl3+38, ev256, od256);
                    const __m128i sgt = _mm_loadu_si128((const __m128i *) bx->tail4.sgn);
                    const __m256i sgt_256 = _mm256_broadcastsi128_si256(sgt);
                    wt_c14_gemm4_pair_1p2t_avx2<SignMode, 0>(bx->tail4.nib[0], sgt_256, aux256, m0F256, shift_0_4, bl0+40, bl1+40, bl2+40, bl3+40, ev256, od256);
                    wt_c14_gemm4_pair_1p2t_avx2<SignMode, 2>(bx->tail4.nib[1], sgt_256, aux256, m0F256, shift_0_4, bl0+42, bl1+42, bl2+42, bl3+42, ev256, od256);
                    for (int t = 0; t < 4; ++t) wt_c14_collapse_1p2t_avx2(ev256[t], od256[t], &ev128[t], &od128[t]);
                    wt_c14_gemm4_triplet<SignMode, 1>(_mm_and_si128(_mm_srli_epi16(w40, 4), m0F), sg4, aux, bl0+33, bl1+33, bl2+33, bl3+33, ev128, od128);
                    if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                        const __m128i pop8 = _mm_add_epi8(wt_c14_popcnt_epi8(_mm_and_si128(sg4, _mm_set1_epi8((char) 0xFE)), pop_lut, m0F), wt_c14_popcnt_epi8(sgt, pop_lut, m0F));
                        for (int t = 0; t < 4; ++t) wt_c14_add_pop8(pop8, zero, &ev128[t], &od128[t]);
                    }
                    wt_flush_i16_1p_to_acc_avx2(ev128[0], od128[0], _mm256_set1_ps(wt_fp16_to_fp32(by0[3].d)), acc[0]);
                    wt_flush_i16_1p_to_acc_avx2(ev128[1], od128[1], _mm256_set1_ps(wt_fp16_to_fp32(by1[3].d)), acc[1]);
                    wt_flush_i16_1p_to_acc_avx2(ev128[2], od128[2], _mm256_set1_ps(wt_fp16_to_fp32(by2[3].d)), acc[2]);
                    wt_flush_i16_1p_to_acc_avx2(ev128[3], od128[3], _mm256_set1_ps(wt_fp16_to_fp32(by3[3].d)), acc[3]);

                    const __m256 vd0_0 = wt_fp16x8_to_fp32(&bx->d[0]);
                    const __m256 vd0_1 = wt_fp16x8_to_fp32(&bx->d[8]);
                    for (int t = 0; t < 4; ++t) {
                        float * dst = s + (size_t) (r0 + t) * bs + col;
                        const __m256 prev0 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(dst + 0);
                        const __m256 prev1 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(dst + 8);
                        _mm256_storeu_ps(dst + 0, _mm256_fmadd_ps(_mm256_load_ps(acc[t] + 0), vd0_0, prev0));
                        _mm256_storeu_ps(dst + 8, _mm256_fmadd_ps(_mm256_load_ps(acc[t] + 8), vd0_1, prev1));
                    }
                }
            }
        }
    }
#elif WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const int nb      = n / QK_PTQ1_0;
    const int nc_tile = 128; // 4 * 1.375 KiB LUT + 2 KiB out = 7.5 KiB << 16 KiB L1D
    const __m128i m0F     = _mm_set1_epi8(0x0F);
    const __m128i aux     = (SignMode == WUKONG_C14_SIGN_PSIGNW) ? _mm_set1_epi8(1) : _mm_setzero_si128();
    const __m128i zero    = _mm_setzero_si128();
    const __m128i pop_lut = _mm_setr_epi8(0,1,1,2, 1,2,2,3, 1,2,2,3, 2,3,3,4);

    for (; r0 + 4 <= nr; r0 += 4) {
        for (int col_base = 0; col_base < nc; col_base += nc_tile) {
            const int col_end = std::min(nc, col_base + nc_tile);
            for (int b = 0; b < nb; ++b) {
                const block_q8_0 * by0 = vy + (size_t) (r0 + 0) * vy_stride_blocks + (size_t) b * 4;
                const block_q8_0 * by1 = vy + (size_t) (r0 + 1) * vy_stride_blocks + (size_t) b * 4;
                const block_q8_0 * by2 = vy + (size_t) (r0 + 2) * vy_stride_blocks + (size_t) b * 4;
                const block_q8_0 * by3 = vy + (size_t) (r0 + 3) * vy_stride_blocks + (size_t) b * 4;
                const struct wukong_c14_triplet_lut * bl0 = luts + (size_t) (r0 + 0) * lut_stride + (size_t) b * 44;
                const struct wukong_c14_triplet_lut * bl1 = luts + (size_t) (r0 + 1) * lut_stride + (size_t) b * 44;
                const struct wukong_c14_triplet_lut * bl2 = luts + (size_t) (r0 + 2) * lut_stride + (size_t) b * 44;
                const struct wukong_c14_triplet_lut * bl3 = luts + (size_t) (r0 + 3) * lut_stride + (size_t) b * 44;
#if defined(__clang__) || defined(__GNUC__)
                __asm__ volatile("" : "+r"(bl0), "+r"(bl1), "+r"(bl2), "+r"(bl3));
#endif
                for (int col = col_base; col < col_end; col += 16) {
                    const struct block_ptq1_0_c14x16 * bx = (ST_PANELS == 4)
                        ? (vx + ((size_t) (col >> 6) * nb + b) * 4 + ((col >> 4) & 3))
                        : (vx + (size_t) (col / 16) * nb + b);
                    alignas(16) float acc[4][16] = {};

                    // sb = 0 (0..10)
                    __m128i ev[4] = { _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128() };
                    __m128i od[4] = { _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128() };
                    __m128i pop8_acc = _mm_setzero_si128();
                    wt_c14_gemm4_oct_full<SignMode>(&bx->octs[0], bl0, bl1, bl2, bl3, m0F, aux, pop_lut, ev, od, &pop8_acc);
                    const __m128i sg1 = _mm_loadu_si128((const __m128i *) bx->octs[1].sgn);
                    __m128i w = _mm_loadu_si128((const __m128i *) bx->octs[1].nib[0]);
                    wt_c14_gemm4_triplet<SignMode, 0>(_mm_and_si128(w, m0F), sg1, aux, bl0+8, bl1+8, bl2+8, bl3+8, ev, od);
                    wt_c14_gemm4_triplet<SignMode, 1>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg1, aux, bl0+9, bl1+9, bl2+9, bl3+9, ev, od);
                    const __m128i w11 = _mm_loadu_si128((const __m128i *) bx->octs[1].nib[1]);
                    wt_c14_gemm4_triplet<SignMode, 2>(_mm_and_si128(w11, m0F), sg1, aux, bl0+10, bl1+10, bl2+10, bl3+10, ev, od);
                    if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                        pop8_acc = _mm_add_epi8(pop8_acc, wt_c14_popcnt_epi8(_mm_and_si128(sg1, _mm_set1_epi8(0x07)), pop_lut, m0F));
                        for (int t = 0; t < 4; ++t) wt_c14_add_pop8(pop8_acc, zero, &ev[t], &od[t]);
                    }
                    wt_flush_i16_to_acc(ev[0], od[0], _mm_set1_ps(wt_fp16_to_fp32(by0[0].d)), acc[0]);
                    wt_flush_i16_to_acc(ev[1], od[1], _mm_set1_ps(wt_fp16_to_fp32(by1[0].d)), acc[1]);
                    wt_flush_i16_to_acc(ev[2], od[2], _mm_set1_ps(wt_fp16_to_fp32(by2[0].d)), acc[2]);
                    wt_flush_i16_to_acc(ev[3], od[3], _mm_set1_ps(wt_fp16_to_fp32(by3[0].d)), acc[3]);

                    // sb = 1 (11..21)
                    for (int t = 0; t < 4; ++t) { ev[t] = _mm_setzero_si128(); od[t] = _mm_setzero_si128(); }
                    wt_c14_gemm4_triplet<SignMode, 3>(_mm_and_si128(_mm_srli_epi16(w11, 4), m0F), sg1, aux, bl0+11, bl1+11, bl2+11, bl3+11, ev, od);
                    w = _mm_loadu_si128((const __m128i *) bx->octs[1].nib[2]);
                    wt_c14_gemm4_triplet<SignMode, 4>(_mm_and_si128(w, m0F), sg1, aux, bl0+12, bl1+12, bl2+12, bl3+12, ev, od);
                    wt_c14_gemm4_triplet<SignMode, 5>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg1, aux, bl0+13, bl1+13, bl2+13, bl3+13, ev, od);
                    w = _mm_loadu_si128((const __m128i *) bx->octs[1].nib[3]);
                    wt_c14_gemm4_triplet<SignMode, 6>(_mm_and_si128(w, m0F), sg1, aux, bl0+14, bl1+14, bl2+14, bl3+14, ev, od);
                    wt_c14_gemm4_triplet<SignMode, 7>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg1, aux, bl0+15, bl1+15, bl2+15, bl3+15, ev, od);
                    const __m128i sg2 = _mm_loadu_si128((const __m128i *) bx->octs[2].sgn);
                    w = _mm_loadu_si128((const __m128i *) bx->octs[2].nib[0]);
                    wt_c14_gemm4_triplet<SignMode, 0>(_mm_and_si128(w, m0F), sg2, aux, bl0+16, bl1+16, bl2+16, bl3+16, ev, od);
                    wt_c14_gemm4_triplet<SignMode, 1>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg2, aux, bl0+17, bl1+17, bl2+17, bl3+17, ev, od);
                    w = _mm_loadu_si128((const __m128i *) bx->octs[2].nib[1]);
                    wt_c14_gemm4_triplet<SignMode, 2>(_mm_and_si128(w, m0F), sg2, aux, bl0+18, bl1+18, bl2+18, bl3+18, ev, od);
                    wt_c14_gemm4_triplet<SignMode, 3>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg2, aux, bl0+19, bl1+19, bl2+19, bl3+19, ev, od);
                    w = _mm_loadu_si128((const __m128i *) bx->octs[2].nib[2]);
                    wt_c14_gemm4_triplet<SignMode, 4>(_mm_and_si128(w, m0F), sg2, aux, bl0+20, bl1+20, bl2+20, bl3+20, ev, od);
                    wt_c14_gemm4_triplet<SignMode, 5>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg2, aux, bl0+21, bl1+21, bl2+21, bl3+21, ev, od);
                    if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                        const __m128i pop8 = _mm_add_epi8(
                            wt_c14_popcnt_epi8(_mm_and_si128(sg1, _mm_set1_epi8((char) 0xF8)), pop_lut, m0F),
                            wt_c14_popcnt_epi8(_mm_and_si128(sg2, _mm_set1_epi8(0x3F)), pop_lut, m0F));
                        for (int t = 0; t < 4; ++t) wt_c14_add_pop8(pop8, zero, &ev[t], &od[t]);
                    }
                    wt_flush_i16_to_acc(ev[0], od[0], _mm_set1_ps(wt_fp16_to_fp32(by0[1].d)), acc[0]);
                    wt_flush_i16_to_acc(ev[1], od[1], _mm_set1_ps(wt_fp16_to_fp32(by1[1].d)), acc[1]);
                    wt_flush_i16_to_acc(ev[2], od[2], _mm_set1_ps(wt_fp16_to_fp32(by2[1].d)), acc[2]);
                    wt_flush_i16_to_acc(ev[3], od[3], _mm_set1_ps(wt_fp16_to_fp32(by3[1].d)), acc[3]);

                    // sb = 2 (22..32)
                    for (int t = 0; t < 4; ++t) { ev[t] = _mm_setzero_si128(); od[t] = _mm_setzero_si128(); }
                    pop8_acc = _mm_setzero_si128();
                    w = _mm_loadu_si128((const __m128i *) bx->octs[2].nib[3]);
                    wt_c14_gemm4_triplet<SignMode, 6>(_mm_and_si128(w, m0F), sg2, aux, bl0+22, bl1+22, bl2+22, bl3+22, ev, od);
                    wt_c14_gemm4_triplet<SignMode, 7>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg2, aux, bl0+23, bl1+23, bl2+23, bl3+23, ev, od);
                    wt_c14_gemm4_oct_full<SignMode>(&bx->octs[3], bl0+24, bl1+24, bl2+24, bl3+24, m0F, aux, pop_lut, ev, od, &pop8_acc);
                    const __m128i sg4 = _mm_loadu_si128((const __m128i *) bx->octs[4].sgn);
                    const __m128i w40 = _mm_loadu_si128((const __m128i *) bx->octs[4].nib[0]);
                    wt_c14_gemm4_triplet<SignMode, 0>(_mm_and_si128(w40, m0F), sg4, aux, bl0+32, bl1+32, bl2+32, bl3+32, ev, od);
                    if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                        pop8_acc = _mm_add_epi8(pop8_acc, _mm_add_epi8(
                            wt_c14_popcnt_epi8(_mm_and_si128(sg2, _mm_set1_epi8((char) 0xC0)), pop_lut, m0F),
                            wt_c14_popcnt_epi8(_mm_and_si128(sg4, _mm_set1_epi8(0x01)), pop_lut, m0F)));
                        for (int t = 0; t < 4; ++t) wt_c14_add_pop8(pop8_acc, zero, &ev[t], &od[t]);
                    }
                    wt_flush_i16_to_acc(ev[0], od[0], _mm_set1_ps(wt_fp16_to_fp32(by0[2].d)), acc[0]);
                    wt_flush_i16_to_acc(ev[1], od[1], _mm_set1_ps(wt_fp16_to_fp32(by1[2].d)), acc[1]);
                    wt_flush_i16_to_acc(ev[2], od[2], _mm_set1_ps(wt_fp16_to_fp32(by2[2].d)), acc[2]);
                    wt_flush_i16_to_acc(ev[3], od[3], _mm_set1_ps(wt_fp16_to_fp32(by3[2].d)), acc[3]);

                    // sb = 3 (33..43)
                    for (int t = 0; t < 4; ++t) { ev[t] = _mm_setzero_si128(); od[t] = _mm_setzero_si128(); }
                    wt_c14_gemm4_triplet<SignMode, 1>(_mm_and_si128(_mm_srli_epi16(w40, 4), m0F), sg4, aux, bl0+33, bl1+33, bl2+33, bl3+33, ev, od);
                    w = _mm_loadu_si128((const __m128i *) bx->octs[4].nib[1]);
                    wt_c14_gemm4_triplet<SignMode, 2>(_mm_and_si128(w, m0F), sg4, aux, bl0+34, bl1+34, bl2+34, bl3+34, ev, od);
                    wt_c14_gemm4_triplet<SignMode, 3>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg4, aux, bl0+35, bl1+35, bl2+35, bl3+35, ev, od);
                    w = _mm_loadu_si128((const __m128i *) bx->octs[4].nib[2]);
                    wt_c14_gemm4_triplet<SignMode, 4>(_mm_and_si128(w, m0F), sg4, aux, bl0+36, bl1+36, bl2+36, bl3+36, ev, od);
                    wt_c14_gemm4_triplet<SignMode, 5>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg4, aux, bl0+37, bl1+37, bl2+37, bl3+37, ev, od);
                    w = _mm_loadu_si128((const __m128i *) bx->octs[4].nib[3]);
                    wt_c14_gemm4_triplet<SignMode, 6>(_mm_and_si128(w, m0F), sg4, aux, bl0+38, bl1+38, bl2+38, bl3+38, ev, od);
                    wt_c14_gemm4_triplet<SignMode, 7>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg4, aux, bl0+39, bl1+39, bl2+39, bl3+39, ev, od);

                    const __m128i sgt = _mm_loadu_si128((const __m128i *) bx->tail4.sgn);
                    w = _mm_loadu_si128((const __m128i *) bx->tail4.nib[0]);
                    wt_c14_gemm4_triplet<SignMode, 0>(_mm_and_si128(w, m0F), sgt, aux, bl0+40, bl1+40, bl2+40, bl3+40, ev, od);
                    wt_c14_gemm4_triplet<SignMode, 1>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sgt, aux, bl0+41, bl1+41, bl2+41, bl3+41, ev, od);
                    w = _mm_loadu_si128((const __m128i *) bx->tail4.nib[1]);
                    wt_c14_gemm4_triplet<SignMode, 2>(_mm_and_si128(w, m0F), sgt, aux, bl0+42, bl1+42, bl2+42, bl3+42, ev, od);
                    wt_c14_gemm4_triplet<SignMode, 3>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sgt, aux, bl0+43, bl1+43, bl2+43, bl3+43, ev, od);
                    if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                        const __m128i pop8 = _mm_add_epi8(
                            wt_c14_popcnt_epi8(_mm_and_si128(sg4, _mm_set1_epi8((char) 0xFE)), pop_lut, m0F),
                            wt_c14_popcnt_epi8(sgt, pop_lut, m0F));
                        for (int t = 0; t < 4; ++t) wt_c14_add_pop8(pop8, zero, &ev[t], &od[t]);
                    }
                    wt_flush_i16_to_acc(ev[0], od[0], _mm_set1_ps(wt_fp16_to_fp32(by0[3].d)), acc[0]);
                    wt_flush_i16_to_acc(ev[1], od[1], _mm_set1_ps(wt_fp16_to_fp32(by1[3].d)), acc[1]);
                    wt_flush_i16_to_acc(ev[2], od[2], _mm_set1_ps(wt_fp16_to_fp32(by2[3].d)), acc[2]);
                    wt_flush_i16_to_acc(ev[3], od[3], _mm_set1_ps(wt_fp16_to_fp32(by3[3].d)), acc[3]);

                    for (int g = 0; g < 4; ++g) {
                        const __m128 vd0 = wt_fp16x4_to_fp32(&bx->d[g * 4]);
                        for (int t = 0; t < 4; ++t) {
                            float * dst = s + (size_t) (r0 + t) * bs + col + g * 4;
                            const __m128 prev = (b == 0) ? _mm_setzero_ps() : _mm_loadu_ps(dst);
                            _mm_storeu_ps(dst, wt_fmadd_ps(_mm_load_ps(acc[t] + g * 4), vd0, prev));
                        }
                    }
                }
            }
        }
    }
#endif
    for (; r0 < nr; ++r0) {
        wt_c14_gemv_ptq1_0_impl<SignMode, ST_PANELS>(n, s + (size_t) r0 * bs, vx,
            vy + (size_t) r0 * vy_stride_blocks, luts + (size_t) r0 * lut_stride, nc);
    }
}

template <enum wukong_c14_sign_mode SignMode, int ST_PANELS = 1>
static void wt_c14_gemm_tq_impl(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc) {
    int r0 = 0;
#if WUKONG_TERNARY_AVX2
    const int nb      = n / QK_K;
    const int nc_tile = 64; // 4 * 2.69 KiB LUT + 1 KiB out = 11.75 KiB << 16 KiB L1D
    const __m256i m0F256     = _mm256_set1_epi8(0x0F);
    const __m256i aux256     = (SignMode == WUKONG_C14_SIGN_PSIGNW) ? _mm256_set1_epi8(1) : _mm256_setzero_si256();
    const __m256i zero256    = _mm256_setzero_si256();
    const __m256i pop_lut256 = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,1,1,2, 1,2,2,3, 1,2,2,3, 2,3,3,4));
    const __m256i shift_0_4  = _mm256_set_epi64x(4, 4, 0, 0);
    const __m128i m0F        = _mm_set1_epi8(0x0F);
    const __m128i aux        = (SignMode == WUKONG_C14_SIGN_PSIGNW) ? _mm_set1_epi8(1) : _mm_setzero_si128();
    const __m128i zero       = _mm_setzero_si128();
    const __m128i pop_lut    = _mm_setr_epi8(0,1,1,2, 1,2,2,3, 1,2,2,3, 2,3,3,4);

    for (; r0 + 4 <= nr; r0 += 4) {
        for (int col_base = 0; col_base < nc; col_base += nc_tile) {
            const int col_end = std::min(nc, col_base + nc_tile);
            for (int b = 0; b < nb; ++b) {
                const struct wukong_c14_triplet_lut * bl0 = luts + (size_t) (r0 + 0) * lut_stride + (size_t) b * 86;
                const struct wukong_c14_triplet_lut * bl1 = luts + (size_t) (r0 + 1) * lut_stride + (size_t) b * 86;
                const struct wukong_c14_triplet_lut * bl2 = luts + (size_t) (r0 + 2) * lut_stride + (size_t) b * 86;
                const struct wukong_c14_triplet_lut * bl3 = luts + (size_t) (r0 + 3) * lut_stride + (size_t) b * 86;
                const __m256 vd1_256[4] = {
                    _mm256_set1_ps(vy[(size_t) (r0 + 0) * vy_stride_blocks + b].d),
                    _mm256_set1_ps(vy[(size_t) (r0 + 1) * vy_stride_blocks + b].d),
                    _mm256_set1_ps(vy[(size_t) (r0 + 2) * vy_stride_blocks + b].d),
                    _mm256_set1_ps(vy[(size_t) (r0 + 3) * vy_stride_blocks + b].d),
                };
                int col = col_base;
                for (; col + 32 <= col_end; col += 32) {
                    const struct block_tq1_0_c14x16 * bx0 = (ST_PANELS == 4)
                        ? (vx + ((size_t) (col >> 6) * nb + b) * 4 + ((col >> 4) & 3))
                        : (vx + (size_t) (col / 16) * nb + b);
                    const struct block_tq1_0_c14x16 * bx1 = (ST_PANELS == 4) ? (bx0 + 1) : (bx0 + nb);
                    alignas(32) float acc_p0[4][16] = {};
                    alignas(32) float acc_p1[4][16] = {};

                    // half 0 (triplets 0..42)
                    {
                        __m256i ev[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
                        __m256i od[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
                        __m256i pop8_acc = _mm256_setzero_si256();
                        for (int o = 0; o < 5; ++o) {
                            const int off = o * 8;
                            wt_c14_gemm4_oct_full_2p_avx2<SignMode>(&bx0->octs[o], &bx1->octs[o], bl0+off, bl1+off, bl2+off, bl3+off, m0F256, aux256, pop_lut256, ev, od, &pop8_acc);
                        }
                        const __m256i sg5 = wt_load_2p_128(bx0->octs[5].sgn, bx1->octs[5].sgn);
                        __m256i w = wt_load_2p_128(bx0->octs[5].nib[0], bx1->octs[5].nib[0]);
                        wt_c14_gemm4_triplet_2p_avx2<SignMode, 0>(_mm256_and_si256(w, m0F256), sg5, aux256, bl0+40, bl1+40, bl2+40, bl3+40, ev, od);
                        wt_c14_gemm4_triplet_2p_avx2<SignMode, 1>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg5, aux256, bl0+41, bl1+41, bl2+41, bl3+41, ev, od);
                        w = wt_load_2p_128(bx0->octs[5].nib[1], bx1->octs[5].nib[1]);
                        wt_c14_gemm4_triplet_2p_avx2<SignMode, 2>(_mm256_and_si256(w, m0F256), sg5, aux256, bl0+42, bl1+42, bl2+42, bl3+42, ev, od);
                        if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                            pop8_acc = _mm256_add_epi8(pop8_acc, wt_c14_popcnt_epi8_avx2(_mm256_and_si256(sg5, _mm256_set1_epi8(0x07)), pop_lut256, m0F256));
                            for (int t = 0; t < 4; ++t) wt_c14_add_pop8_2p_avx2(pop8_acc, zero256, &ev[t], &od[t]);
                        }
                        for (int t = 0; t < 4; ++t) wt_flush_i16_2p_to_acc_avx2(ev[t], od[t], vd1_256[t], acc_p0[t], acc_p1[t]);
                    }
                    // half 1 (triplets 43..85)
                    {
                        __m256i ev[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
                        __m256i od[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
                        __m256i pop8_acc = _mm256_setzero_si256();
                        const __m256i sg5 = wt_load_2p_128(bx0->octs[5].sgn, bx1->octs[5].sgn);
                        __m256i w = wt_load_2p_128(bx0->octs[5].nib[1], bx1->octs[5].nib[1]);
                        wt_c14_gemm4_triplet_2p_avx2<SignMode, 3>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg5, aux256, bl0+43, bl1+43, bl2+43, bl3+43, ev, od);
                        w = wt_load_2p_128(bx0->octs[5].nib[2], bx1->octs[5].nib[2]);
                        wt_c14_gemm4_triplet_2p_avx2<SignMode, 4>(_mm256_and_si256(w, m0F256), sg5, aux256, bl0+44, bl1+44, bl2+44, bl3+44, ev, od);
                        wt_c14_gemm4_triplet_2p_avx2<SignMode, 5>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg5, aux256, bl0+45, bl1+45, bl2+45, bl3+45, ev, od);
                        w = wt_load_2p_128(bx0->octs[5].nib[3], bx1->octs[5].nib[3]);
                        wt_c14_gemm4_triplet_2p_avx2<SignMode, 6>(_mm256_and_si256(w, m0F256), sg5, aux256, bl0+46, bl1+46, bl2+46, bl3+46, ev, od);
                        wt_c14_gemm4_triplet_2p_avx2<SignMode, 7>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sg5, aux256, bl0+47, bl1+47, bl2+47, bl3+47, ev, od);
                        if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                            pop8_acc = _mm256_add_epi8(pop8_acc, wt_c14_popcnt_epi8_avx2(_mm256_and_si256(sg5, _mm256_set1_epi8((char) 0xF8)), pop_lut256, m0F256));
                        }
                        for (int o = 6; o < 10; ++o) {
                            const int off = o * 8;
                            wt_c14_gemm4_oct_full_2p_avx2<SignMode>(&bx0->octs[o], &bx1->octs[o], bl0+off, bl1+off, bl2+off, bl3+off, m0F256, aux256, pop_lut256, ev, od, &pop8_acc);
                        }
                        const __m256i sgt = wt_load_2p_128(bx0->tail6.sgn, bx1->tail6.sgn);
                        w = wt_load_2p_128(bx0->tail6.nib[0], bx1->tail6.nib[0]);
                        wt_c14_gemm4_triplet_2p_avx2<SignMode, 0>(_mm256_and_si256(w, m0F256), sgt, aux256, bl0+80, bl1+80, bl2+80, bl3+80, ev, od);
                        wt_c14_gemm4_triplet_2p_avx2<SignMode, 1>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sgt, aux256, bl0+81, bl1+81, bl2+81, bl3+81, ev, od);
                        w = wt_load_2p_128(bx0->tail6.nib[1], bx1->tail6.nib[1]);
                        wt_c14_gemm4_triplet_2p_avx2<SignMode, 2>(_mm256_and_si256(w, m0F256), sgt, aux256, bl0+82, bl1+82, bl2+82, bl3+82, ev, od);
                        wt_c14_gemm4_triplet_2p_avx2<SignMode, 3>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sgt, aux256, bl0+83, bl1+83, bl2+83, bl3+83, ev, od);
                        w = wt_load_2p_128(bx0->tail6.nib[2], bx1->tail6.nib[2]);
                        wt_c14_gemm4_triplet_2p_avx2<SignMode, 4>(_mm256_and_si256(w, m0F256), sgt, aux256, bl0+84, bl1+84, bl2+84, bl3+84, ev, od);
                        wt_c14_gemm4_triplet_2p_avx2<SignMode, 5>(_mm256_and_si256(_mm256_srli_epi16(w, 4), m0F256), sgt, aux256, bl0+85, bl1+85, bl2+85, bl3+85, ev, od);
                        if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                            pop8_acc = _mm256_add_epi8(pop8_acc, wt_c14_popcnt_epi8_avx2(sgt, pop_lut256, m0F256));
                            for (int t = 0; t < 4; ++t) wt_c14_add_pop8_2p_avx2(pop8_acc, zero256, &ev[t], &od[t]);
                        }
                        for (int t = 0; t < 4; ++t) wt_flush_i16_2p_to_acc_avx2(ev[t], od[t], vd1_256[t], acc_p0[t], acc_p1[t]);
                    }
                    const __m256 vd0_p0_0 = wt_fp16x8_to_fp32(&bx0->d[0]);
                    const __m256 vd0_p0_1 = wt_fp16x8_to_fp32(&bx0->d[8]);
                    const __m256 vd0_p1_0 = wt_fp16x8_to_fp32(&bx1->d[0]);
                    const __m256 vd0_p1_1 = wt_fp16x8_to_fp32(&bx1->d[8]);
                    for (int t = 0; t < 4; ++t) {
                        float * dst = s + (size_t) (r0 + t) * bs + col;
                        const __m256 prev0 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(dst +  0);
                        const __m256 prev1 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(dst +  8);
                        const __m256 prev2 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(dst + 16);
                        const __m256 prev3 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(dst + 24);
                        _mm256_storeu_ps(dst +  0, _mm256_fmadd_ps(_mm256_load_ps(acc_p0[t] + 0), vd0_p0_0, prev0));
                        _mm256_storeu_ps(dst +  8, _mm256_fmadd_ps(_mm256_load_ps(acc_p0[t] + 8), vd0_p0_1, prev1));
                        _mm256_storeu_ps(dst + 16, _mm256_fmadd_ps(_mm256_load_ps(acc_p1[t] + 0), vd0_p1_0, prev2));
                        _mm256_storeu_ps(dst + 24, _mm256_fmadd_ps(_mm256_load_ps(acc_p1[t] + 8), vd0_p1_1, prev3));
                    }
                }
                if (col < col_end) {
                    const struct block_tq1_0_c14x16 * bx = (ST_PANELS == 4)
                        ? (vx + ((size_t) (col >> 6) * nb + b) * 4 + ((col >> 4) & 3))
                        : (vx + (size_t) (col / 16) * nb + b);
                    alignas(32) float acc[4][16] = {};

                    // half 0 (triplets 0..42)
                    {
                        __m256i ev256[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
                        __m256i od256[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
                        __m128i pop8_acc = _mm_setzero_si128();
                        for (int o = 0; o < 5; ++o) {
                            const int off = o * 8;
                            const __m128i sg = _mm_loadu_si128((const __m128i *) bx->octs[o].sgn);
                            const __m256i sg256 = _mm256_broadcastsi128_si256(sg);
                            wt_c14_gemm4_pair_1p2t_avx2<SignMode, 0>(bx->octs[o].nib[0], sg256, aux256, m0F256, shift_0_4, bl0+off+0, bl1+off+0, bl2+off+0, bl3+off+0, ev256, od256);
                            wt_c14_gemm4_pair_1p2t_avx2<SignMode, 2>(bx->octs[o].nib[1], sg256, aux256, m0F256, shift_0_4, bl0+off+2, bl1+off+2, bl2+off+2, bl3+off+2, ev256, od256);
                            wt_c14_gemm4_pair_1p2t_avx2<SignMode, 4>(bx->octs[o].nib[2], sg256, aux256, m0F256, shift_0_4, bl0+off+4, bl1+off+4, bl2+off+4, bl3+off+4, ev256, od256);
                            wt_c14_gemm4_pair_1p2t_avx2<SignMode, 6>(bx->octs[o].nib[3], sg256, aux256, m0F256, shift_0_4, bl0+off+6, bl1+off+6, bl2+off+6, bl3+off+6, ev256, od256);
                            if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                                pop8_acc = _mm_add_epi8(pop8_acc, wt_c14_popcnt_epi8(sg, pop_lut, m0F));
                            }
                        }
                        const __m128i sg5 = _mm_loadu_si128((const __m128i *) bx->octs[5].sgn);
                        const __m256i sg5_256 = _mm256_broadcastsi128_si256(sg5);
                        wt_c14_gemm4_pair_1p2t_avx2<SignMode, 0>(bx->octs[5].nib[0], sg5_256, aux256, m0F256, shift_0_4, bl0+40, bl1+40, bl2+40, bl3+40, ev256, od256);
                        __m128i ev128[4], od128[4];
                        for (int t = 0; t < 4; ++t) wt_c14_collapse_1p2t_avx2(ev256[t], od256[t], &ev128[t], &od128[t]);
                        const __m128i w = _mm_loadu_si128((const __m128i *) bx->octs[5].nib[1]);
                        wt_c14_gemm4_triplet<SignMode, 2>(_mm_and_si128(w, m0F), sg5, aux, bl0+42, bl1+42, bl2+42, bl3+42, ev128, od128);
                        if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                            pop8_acc = _mm_add_epi8(pop8_acc, wt_c14_popcnt_epi8(_mm_and_si128(sg5, _mm_set1_epi8(0x07)), pop_lut, m0F));
                            for (int t = 0; t < 4; ++t) wt_c14_add_pop8(pop8_acc, zero, &ev128[t], &od128[t]);
                        }
                        for (int t = 0; t < 4; ++t) wt_flush_i16_1p_to_acc_avx2(ev128[t], od128[t], vd1_256[t], acc[t]);
                    }
                    // half 1 (triplets 43..85)
                    {
                        __m256i ev256[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
                        __m256i od256[4] = { _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256() };
                        __m128i pop8_acc = _mm_setzero_si128();
                        const __m128i sg5 = _mm_loadu_si128((const __m128i *) bx->octs[5].sgn);
                        const __m256i sg5_256 = _mm256_broadcastsi128_si256(sg5);
                        wt_c14_gemm4_pair_1p2t_avx2<SignMode, 4>(bx->octs[5].nib[2], sg5_256, aux256, m0F256, shift_0_4, bl0+44, bl1+44, bl2+44, bl3+44, ev256, od256);
                        wt_c14_gemm4_pair_1p2t_avx2<SignMode, 6>(bx->octs[5].nib[3], sg5_256, aux256, m0F256, shift_0_4, bl0+46, bl1+46, bl2+46, bl3+46, ev256, od256);
                        if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                            pop8_acc = _mm_add_epi8(pop8_acc, wt_c14_popcnt_epi8(_mm_and_si128(sg5, _mm_set1_epi8((char) 0xF8)), pop_lut, m0F));
                        }
                        for (int o = 6; o < 10; ++o) {
                            const int off = o * 8;
                            const __m128i sg = _mm_loadu_si128((const __m128i *) bx->octs[o].sgn);
                            const __m256i sg256 = _mm256_broadcastsi128_si256(sg);
                            wt_c14_gemm4_pair_1p2t_avx2<SignMode, 0>(bx->octs[o].nib[0], sg256, aux256, m0F256, shift_0_4, bl0+off+0, bl1+off+0, bl2+off+0, bl3+off+0, ev256, od256);
                            wt_c14_gemm4_pair_1p2t_avx2<SignMode, 2>(bx->octs[o].nib[1], sg256, aux256, m0F256, shift_0_4, bl0+off+2, bl1+off+2, bl2+off+2, bl3+off+2, ev256, od256);
                            wt_c14_gemm4_pair_1p2t_avx2<SignMode, 4>(bx->octs[o].nib[2], sg256, aux256, m0F256, shift_0_4, bl0+off+4, bl1+off+4, bl2+off+4, bl3+off+4, ev256, od256);
                            wt_c14_gemm4_pair_1p2t_avx2<SignMode, 6>(bx->octs[o].nib[3], sg256, aux256, m0F256, shift_0_4, bl0+off+6, bl1+off+6, bl2+off+6, bl3+off+6, ev256, od256);
                            if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                                pop8_acc = _mm_add_epi8(pop8_acc, wt_c14_popcnt_epi8(sg, pop_lut, m0F));
                            }
                        }
                        const __m128i sgt = _mm_loadu_si128((const __m128i *) bx->tail6.sgn);
                        const __m256i sgt_256 = _mm256_broadcastsi128_si256(sgt);
                        wt_c14_gemm4_pair_1p2t_avx2<SignMode, 0>(bx->tail6.nib[0], sgt_256, aux256, m0F256, shift_0_4, bl0+80, bl1+80, bl2+80, bl3+80, ev256, od256);
                        wt_c14_gemm4_pair_1p2t_avx2<SignMode, 2>(bx->tail6.nib[1], sgt_256, aux256, m0F256, shift_0_4, bl0+82, bl1+82, bl2+82, bl3+82, ev256, od256);
                        wt_c14_gemm4_pair_1p2t_avx2<SignMode, 4>(bx->tail6.nib[2], sgt_256, aux256, m0F256, shift_0_4, bl0+84, bl1+84, bl2+84, bl3+84, ev256, od256);
                        __m128i ev128[4], od128[4];
                        for (int t = 0; t < 4; ++t) wt_c14_collapse_1p2t_avx2(ev256[t], od256[t], &ev128[t], &od128[t]);
                        const __m128i w = _mm_loadu_si128((const __m128i *) bx->octs[5].nib[1]);
                        wt_c14_gemm4_triplet<SignMode, 3>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg5, aux, bl0+43, bl1+43, bl2+43, bl3+43, ev128, od128);
                        if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                            pop8_acc = _mm_add_epi8(pop8_acc, wt_c14_popcnt_epi8(sgt, pop_lut, m0F));
                            for (int t = 0; t < 4; ++t) wt_c14_add_pop8(pop8_acc, zero, &ev128[t], &od128[t]);
                        }
                        for (int t = 0; t < 4; ++t) wt_flush_i16_1p_to_acc_avx2(ev128[t], od128[t], vd1_256[t], acc[t]);
                    }
                    const __m256 vd0_0 = wt_fp16x8_to_fp32(&bx->d[0]);
                    const __m256 vd0_1 = wt_fp16x8_to_fp32(&bx->d[8]);
                    for (int t = 0; t < 4; ++t) {
                        float * dst = s + (size_t) (r0 + t) * bs + col;
                        const __m256 prev0 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(dst + 0);
                        const __m256 prev1 = (b == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(dst + 8);
                        _mm256_storeu_ps(dst + 0, _mm256_fmadd_ps(_mm256_load_ps(acc[t] + 0), vd0_0, prev0));
                        _mm256_storeu_ps(dst + 8, _mm256_fmadd_ps(_mm256_load_ps(acc[t] + 8), vd0_1, prev1));
                    }
                }
            }
        }
    }
#elif WUKONG_TERNARY_X86 && (defined(__SSSE3__) || defined(__AVX__) || defined(__XOP__))
    const int nb      = n / QK_K;
    const int nc_tile = 64; // 4 * 2.69 KiB LUT + 1 KiB out = 11.75 KiB << 16 KiB L1D
    const __m128i m0F     = _mm_set1_epi8(0x0F);
    const __m128i aux     = (SignMode == WUKONG_C14_SIGN_PSIGNW) ? _mm_set1_epi8(1) : _mm_setzero_si128();
    const __m128i zero    = _mm_setzero_si128();
    const __m128i pop_lut = _mm_setr_epi8(0,1,1,2, 1,2,2,3, 1,2,2,3, 2,3,3,4);

    for (; r0 + 4 <= nr; r0 += 4) {
        for (int col_base = 0; col_base < nc; col_base += nc_tile) {
            const int col_end = std::min(nc, col_base + nc_tile);
            for (int b = 0; b < nb; ++b) {
                const struct wukong_c14_triplet_lut * bl0 = luts + (size_t) (r0 + 0) * lut_stride + (size_t) b * 86;
                const struct wukong_c14_triplet_lut * bl1 = luts + (size_t) (r0 + 1) * lut_stride + (size_t) b * 86;
                const struct wukong_c14_triplet_lut * bl2 = luts + (size_t) (r0 + 2) * lut_stride + (size_t) b * 86;
                const struct wukong_c14_triplet_lut * bl3 = luts + (size_t) (r0 + 3) * lut_stride + (size_t) b * 86;
                const __m128 vd1[4] = {
                    _mm_set1_ps(vy[(size_t) (r0 + 0) * vy_stride_blocks + b].d),
                    _mm_set1_ps(vy[(size_t) (r0 + 1) * vy_stride_blocks + b].d),
                    _mm_set1_ps(vy[(size_t) (r0 + 2) * vy_stride_blocks + b].d),
                    _mm_set1_ps(vy[(size_t) (r0 + 3) * vy_stride_blocks + b].d),
                };
#if defined(__clang__) || defined(__GNUC__)
                __asm__ volatile("" : "+r"(bl0), "+r"(bl1), "+r"(bl2), "+r"(bl3));
#endif
                for (int col = col_base; col < col_end; col += 16) {
                    const struct block_tq1_0_c14x16 * bx = (ST_PANELS == 4)
                        ? (vx + ((size_t) (col >> 6) * nb + b) * 4 + ((col >> 4) & 3))
                        : (vx + (size_t) (col / 16) * nb + b);
                    alignas(16) float acc[4][16] = {};

                    // half 0 (triplets 0..42)
                    {
                        __m128i ev[4] = { _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128() };
                        __m128i od[4] = { _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128() };
                        __m128i pop8_acc = _mm_setzero_si128();
                        for (int o = 0; o < 5; ++o) {
                            const int off = o * 8;
                            wt_c14_gemm4_oct_full<SignMode>(&bx->octs[o], bl0+off, bl1+off, bl2+off, bl3+off, m0F, aux, pop_lut, ev, od, &pop8_acc);
                        }
                        const __m128i sg5 = _mm_loadu_si128((const __m128i *) bx->octs[5].sgn);
                        __m128i w = _mm_loadu_si128((const __m128i *) bx->octs[5].nib[0]);
                        wt_c14_gemm4_triplet<SignMode, 0>(_mm_and_si128(w, m0F), sg5, aux, bl0+40, bl1+40, bl2+40, bl3+40, ev, od);
                        wt_c14_gemm4_triplet<SignMode, 1>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg5, aux, bl0+41, bl1+41, bl2+41, bl3+41, ev, od);
                        w = _mm_loadu_si128((const __m128i *) bx->octs[5].nib[1]);
                        wt_c14_gemm4_triplet<SignMode, 2>(_mm_and_si128(w, m0F), sg5, aux, bl0+42, bl1+42, bl2+42, bl3+42, ev, od);
                        if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                            pop8_acc = _mm_add_epi8(pop8_acc, wt_c14_popcnt_epi8(_mm_and_si128(sg5, _mm_set1_epi8(0x07)), pop_lut, m0F));
                            for (int t = 0; t < 4; ++t) wt_c14_add_pop8(pop8_acc, zero, &ev[t], &od[t]);
                        }
                        for (int t = 0; t < 4; ++t) wt_flush_i16_to_acc(ev[t], od[t], vd1[t], acc[t]);
                    }
                    // half 1 (triplets 43..85)
                    {
                        __m128i ev[4] = { _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128() };
                        __m128i od[4] = { _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128() };
                        __m128i pop8_acc = _mm_setzero_si128();
                        const __m128i sg5 = _mm_loadu_si128((const __m128i *) bx->octs[5].sgn);
                        __m128i w = _mm_loadu_si128((const __m128i *) bx->octs[5].nib[1]);
                        wt_c14_gemm4_triplet<SignMode, 3>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg5, aux, bl0+43, bl1+43, bl2+43, bl3+43, ev, od);
                        w = _mm_loadu_si128((const __m128i *) bx->octs[5].nib[2]);
                        wt_c14_gemm4_triplet<SignMode, 4>(_mm_and_si128(w, m0F), sg5, aux, bl0+44, bl1+44, bl2+44, bl3+44, ev, od);
                        wt_c14_gemm4_triplet<SignMode, 5>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg5, aux, bl0+45, bl1+45, bl2+45, bl3+45, ev, od);
                        w = _mm_loadu_si128((const __m128i *) bx->octs[5].nib[3]);
                        wt_c14_gemm4_triplet<SignMode, 6>(_mm_and_si128(w, m0F), sg5, aux, bl0+46, bl1+46, bl2+46, bl3+46, ev, od);
                        wt_c14_gemm4_triplet<SignMode, 7>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sg5, aux, bl0+47, bl1+47, bl2+47, bl3+47, ev, od);
                        if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                            pop8_acc = _mm_add_epi8(pop8_acc, wt_c14_popcnt_epi8(_mm_and_si128(sg5, _mm_set1_epi8((char) 0xF8)), pop_lut, m0F));
                        }
                        for (int o = 6; o < 10; ++o) {
                            const int off = o * 8;
                            wt_c14_gemm4_oct_full<SignMode>(&bx->octs[o], bl0+off, bl1+off, bl2+off, bl3+off, m0F, aux, pop_lut, ev, od, &pop8_acc);
                        }
                        const __m128i sgt = _mm_loadu_si128((const __m128i *) bx->tail6.sgn);
                        w = _mm_loadu_si128((const __m128i *) bx->tail6.nib[0]);
                        wt_c14_gemm4_triplet<SignMode, 0>(_mm_and_si128(w, m0F), sgt, aux, bl0+80, bl1+80, bl2+80, bl3+80, ev, od);
                        wt_c14_gemm4_triplet<SignMode, 1>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sgt, aux, bl0+81, bl1+81, bl2+81, bl3+81, ev, od);
                        w = _mm_loadu_si128((const __m128i *) bx->tail6.nib[1]);
                        wt_c14_gemm4_triplet<SignMode, 2>(_mm_and_si128(w, m0F), sgt, aux, bl0+82, bl1+82, bl2+82, bl3+82, ev, od);
                        wt_c14_gemm4_triplet<SignMode, 3>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sgt, aux, bl0+83, bl1+83, bl2+83, bl3+83, ev, od);
                        w = _mm_loadu_si128((const __m128i *) bx->tail6.nib[2]);
                        wt_c14_gemm4_triplet<SignMode, 4>(_mm_and_si128(w, m0F), sgt, aux, bl0+84, bl1+84, bl2+84, bl3+84, ev, od);
                        wt_c14_gemm4_triplet<SignMode, 5>(_mm_and_si128(_mm_srli_epi16(w, 4), m0F), sgt, aux, bl0+85, bl1+85, bl2+85, bl3+85, ev, od);
                        if constexpr (SignMode == WUKONG_C14_SIGN_XOR) {
                            pop8_acc = _mm_add_epi8(pop8_acc, wt_c14_popcnt_epi8(sgt, pop_lut, m0F));
                            for (int t = 0; t < 4; ++t) wt_c14_add_pop8(pop8_acc, zero, &ev[t], &od[t]);
                        }
                        for (int t = 0; t < 4; ++t) wt_flush_i16_to_acc(ev[t], od[t], vd1[t], acc[t]);
                    }
                    for (int g = 0; g < 4; ++g) {
                        const __m128 vd0 = wt_fp16x4_to_fp32(&bx->d[g * 4]);
                        for (int t = 0; t < 4; ++t) {
                            float * dst = s + (size_t) (r0 + t) * bs + col + g * 4;
                            const __m128 prev = (b == 0) ? _mm_setzero_ps() : _mm_loadu_ps(dst);
                            _mm_storeu_ps(dst, wt_fmadd_ps(_mm_load_ps(acc[t] + g * 4), vd0, prev));
                        }
                    }
                }
            }
        }
    }
#endif
    for (; r0 < nr; ++r0) {
        wt_c14_gemv_tq_impl<SignMode, ST_PANELS>(n, s + (size_t) r0 * bs, vx,
            vy + (size_t) r0 * vy_stride_blocks, luts + (size_t) r0 * lut_stride, nc);
    }
}

void wukong_c14_psignw_gemm_ptq1_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_ptq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc) {
    wt_c14_gemm_ptq1_0_impl<WUKONG_C14_SIGN_PSIGNW>(n, s, bs, vx, vy, vy_stride_blocks, luts, lut_stride, nr, nc);
}

void wukong_c14_xor_gemm_ptq1_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_ptq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc) {
    wt_c14_gemm_ptq1_0_impl<WUKONG_C14_SIGN_XOR>(n, s, bs, vx, vy, vy_stride_blocks, luts, lut_stride, nr, nc);
}

void wukong_c14_vpcmov_gemm_ptq1_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_ptq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc) {
    wt_c14_gemm_ptq1_0_impl<WUKONG_C14_SIGN_VPCMOV>(n, s, bs, vx, vy, vy_stride_blocks, luts, lut_stride, nr, nc);
}

void wukong_c14_psignw_gemm_tq1_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc) {
    wt_c14_gemm_tq_impl<WUKONG_C14_SIGN_PSIGNW>(n, s, bs, vx, vy, vy_stride_blocks, luts, lut_stride, nr, nc);
}

void wukong_c14_xor_gemm_tq1_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc) {
    wt_c14_gemm_tq_impl<WUKONG_C14_SIGN_XOR>(n, s, bs, vx, vy, vy_stride_blocks, luts, lut_stride, nr, nc);
}

void wukong_c14_vpcmov_gemm_tq1_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc) {
    wt_c14_gemm_tq_impl<WUKONG_C14_SIGN_VPCMOV>(n, s, bs, vx, vy, vy_stride_blocks, luts, lut_stride, nr, nc);
}

void wukong_c14_psignw_gemm_tq2_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq2_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc) {
    wt_c14_gemm_tq_impl<WUKONG_C14_SIGN_PSIGNW>(n, s, bs, (const struct block_tq1_0_c14x16 *) vx, vy, vy_stride_blocks, luts, lut_stride, nr, nc);
}

void wukong_c14_xor_gemm_tq2_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq2_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc) {
    wt_c14_gemm_tq_impl<WUKONG_C14_SIGN_XOR>(n, s, bs, (const struct block_tq1_0_c14x16 *) vx, vy, vy_stride_blocks, luts, lut_stride, nr, nc);
}

void wukong_c14_vpcmov_gemm_tq2_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq2_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc) {
    wt_c14_gemm_tq_impl<WUKONG_C14_SIGN_VPCMOV>(n, s, bs, (const struct block_tq1_0_c14x16 *) vx, vy, vy_stride_blocks, luts, lut_stride, nr, nc);
}

void wukong_c14_psignw_gemv_ptq1_0_x16_st4(
    int n, float * GGML_RESTRICT s, const struct block_ptq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut,
    int nc, int lmhead_stream) {
    if (lmhead_stream) {
        wt_c14_gemv_ptq1_0_impl<WUKONG_C14_SIGN_PSIGNW, 4, true>(n, s, vx, vy, lut, nc);
    } else {
        wt_c14_gemv_ptq1_0_impl<WUKONG_C14_SIGN_PSIGNW, 4, false>(n, s, vx, vy, lut, nc);
    }
}

void wukong_c14_psignw_gemm_ptq1_0_x16_st4(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_ptq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc) {
    wt_c14_gemm_ptq1_0_impl<WUKONG_C14_SIGN_PSIGNW, 4>(n, s, bs, vx, vy, vy_stride_blocks, luts, lut_stride, nr, nc);
}

void wukong_c14_psignw_gemv_tq1_0_x16_st4(
    int n, float * GGML_RESTRICT s, const struct block_tq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut,
    int nc, int lmhead_stream) {
    if (lmhead_stream) {
        wt_c14_gemv_tq_impl<WUKONG_C14_SIGN_PSIGNW, 4, true>(n, s, vx, vy, lut, nc);
    } else {
        wt_c14_gemv_tq_impl<WUKONG_C14_SIGN_PSIGNW, 4, false>(n, s, vx, vy, lut, nc);
    }
}

void wukong_c14_psignw_gemm_tq1_0_x16_st4(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc) {
    wt_c14_gemm_tq_impl<WUKONG_C14_SIGN_PSIGNW, 4>(n, s, bs, vx, vy, vy_stride_blocks, luts, lut_stride, nr, nc);
}

void wukong_c14_psignw_gemv_tq2_0_x16_st4(
    int n, float * GGML_RESTRICT s, const struct block_tq2_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut,
    int nc, int lmhead_stream) {
    if (lmhead_stream) {
        wt_c14_gemv_tq_impl<WUKONG_C14_SIGN_PSIGNW, 4, true>(n, s, (const struct block_tq1_0_c14x16 *) vx, vy, lut, nc);
    } else {
        wt_c14_gemv_tq_impl<WUKONG_C14_SIGN_PSIGNW, 4, false>(n, s, (const struct block_tq1_0_c14x16 *) vx, vy, lut, nc);
    }
}

void wukong_c14_psignw_gemm_tq2_0_x16_st4(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq2_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc) {
    wt_c14_gemm_tq_impl<WUKONG_C14_SIGN_PSIGNW, 4>(n, s, bs, (const struct block_tq1_0_c14x16 *) vx, vy, vy_stride_blocks, luts, lut_stride, nr, nc);
}
