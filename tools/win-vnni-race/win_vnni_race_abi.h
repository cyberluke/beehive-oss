#ifndef BEEHIVE_WIN_VNNI_RACE_ABI_H
#define BEEHIVE_WIN_VNNI_RACE_ABI_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Stable C ABI for BEEHIVE Arrow Lake-S (Lion Cove P-core) 3-Compiler Tournament.
 *
 * Compiles identically under:
 *   1. MSVC cl.exe (19.44+): /O2 /arch:AVX2 /D__AVXVNNI__ /D__AVXVNNIINT8__
 *   2. LLVM clang-cl.exe (19.1.5): /clang:-O3 /clang:-march=arrowlake-s
 *   3. MSYS2 UCRT64 gcc.exe (16.2.0): -O3 -march=arrowlake-s
 */

#define BEEHIVE_WIN_VNNI_RACE_ABI_VERSION 1u

#if defined(_MSC_VER) && !defined(__clang__)
#  define RACE_INLINE   static __forceinline
#  define RACE_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#  define RACE_INLINE   static inline __attribute__((always_inline))
#  define RACE_NOINLINE __attribute__((noinline))
#else
#  define RACE_INLINE   static inline
#  define RACE_NOINLINE
#endif

#define RACE_QK8_0     32
#define RACE_QK_K      256
#define RACE_QK_PQ2_0  128
#define RACE_QK_PTQ1_0 128
#define RACE_FWHT_BLK  512
#define RACE_GDN_D     128

typedef uint16_t race_fp16_t;

/* Standard Q8_0 (34 B) & Q8_K (292 B) */
typedef struct {
    race_fp16_t d;
    int8_t      qs[RACE_QK8_0];
} race_block_q8_0;

typedef struct {
    float   d;
    int8_t  qs[RACE_QK_K];
    int16_t bsums[RACE_QK_K / 16];
} race_block_q8_K;

/* Repacked 4x4 weight blocks */
typedef struct {
    race_fp16_t d[4];
    int8_t      qs[RACE_QK8_0 * 4];
} race_block_q8_0x4;

typedef struct {
    race_fp16_t d[4];
    uint8_t     qs[128]; /* 4 sub-blocks * 32 bytes = 8 chunks * 4 rows * 4 bytes */
} race_block_pq2_0x4;

typedef struct {
    race_fp16_t d[4];
    race_fp16_t dmin[4];
    uint8_t     scales[48];
    uint8_t     qs[512];
} race_block_q4_Kx4;

/* Geometric C-14 PTQ1_0 x16 block (480 B) + 32 B triplet LUT */
typedef struct {
    uint8_t nib[4][16];
    uint8_t sgn[16];
} race_c14_oct;

typedef struct {
    uint8_t nib[2][16];
    uint8_t sgn[16];
} race_c14_tail4;

typedef struct {
    race_fp16_t    d[16];
    race_c14_oct   octs[5];
    race_c14_tail4 tail4;
} race_block_ptq1_0_c14x16;

typedef struct {
    uint8_t lo[16];
    uint8_t hi[16];
} race_c14_triplet_lut;

/* Kernel function pointer types */
typedef void (*race_arl_gemv_q8_0_4x4_fn)(
    int n, float * s, const race_block_q8_0x4 * vx,
    const race_block_q8_0 * vy, int nc);

typedef void (*race_arl_gemv_pq2_0_4x4_fn)(
    int n, float * s, const race_block_pq2_0x4 * vx,
    const race_block_q8_0 * vy, int nc);

typedef void (*race_arl_gemv_q4_k_4x4_fn)(
    int n, float * s, const race_block_q4_Kx4 * vx,
    const race_block_q8_K * vy, int nc);

typedef void (*race_arl_gemv_ptq1_0_c14x16_fn)(
    int n, float * s, const race_block_ptq1_0_c14x16 * vx,
    const race_block_q8_0 * vy, const race_c14_triplet_lut * lut, int nc);

typedef void (*race_arl_fwht_512_q8_0_fn)(
    int n_elems, race_block_q8_0 * dst, const float * src, const float * signs);

typedef void (*race_arl_gdn_state_128_fn)(
    int head_size, float * S, float * attn_out,
    const float * k, const float * v, const float * q,
    float g_exp, float beta, float scale);

typedef struct {
    uint32_t                        abi_version;
    const char *                    provider_name;
    const char *                    compiler_info;
    race_arl_gemv_q8_0_4x4_fn       q8_0_4x4_avx2;
    race_arl_gemv_q8_0_4x4_fn       q8_0_4x4_vnni;
    race_arl_gemv_q8_0_4x4_fn       q8_0_4x4_vnni_int8;
    race_arl_gemv_pq2_0_4x4_fn      pq2_0_4x4_avx2;
    race_arl_gemv_pq2_0_4x4_fn      pq2_0_4x4_vnni;
    race_arl_gemv_pq2_0_4x4_fn      pq2_0_4x4_vnni_int8;
    race_arl_gemv_q4_k_4x4_fn       q4_k_4x4_avx2;
    race_arl_gemv_q4_k_4x4_fn       q4_k_4x4_vnni;
    race_arl_gemv_q4_k_4x4_fn       q4_k_4x4_vnni_int8;
    race_arl_gemv_ptq1_0_c14x16_fn  ptq1_0_c14_x16;
    race_arl_fwht_512_q8_0_fn       fwht_512_q8_0;
    race_arl_gdn_state_128_fn       gdn_state_128;
} beehive_win_vnni_race_v1;

/* Entrypoints per compiler + scalar oracle */
const beehive_win_vnni_race_v1 * msvc_arl_get_kernels(void);
const beehive_win_vnni_race_v1 * clang_arl_get_kernels(void);
const beehive_win_vnni_race_v1 * gcc_arl_get_kernels(void);
const beehive_win_vnni_race_v1 * scalar_arl_get_kernels(void);

/* Shared portable FP16 conversion helpers */
RACE_INLINE float race_fp16_to_fp32(race_fp16_t h) {
    uint32_t sign = ((uint32_t) (h & 0x8000u)) << 16;
    uint32_t exp  = (uint32_t) ((h >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t) (h & 0x03FFu);
    uint32_t bits;
    float out;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    memcpy(&out, &bits, sizeof(out));
    return out;
}

RACE_INLINE race_fp16_t race_fp32_to_fp16(float f) {
    uint32_t bits;
    uint32_t sign;
    int32_t  exp;
    uint32_t mant;
    memcpy(&bits, &f, sizeof(bits));
    sign = (bits >> 16) & 0x8000u;
    exp  = (int32_t) ((bits >> 23) & 0xFFu) - 127 + 15;
    mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) {
            return (race_fp16_t) sign;
        }
        mant = (mant | 0x00800000u) >> (1 - exp);
        if (mant & 0x00001000u) {
            mant += 0x00002000u;
        }
        return (race_fp16_t) (sign | (mant >> 13));
    }
    if (exp >= 31) {
        if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
            return (race_fp16_t) (sign | 0x7E00u | (mant >> 13));
        }
        return (race_fp16_t) (sign | 0x7C00u);
    }
    if (mant & 0x00001000u) {
        mant += 0x00002000u;
        if (mant & 0x00800000u) {
            mant = 0;
            ++exp;
        }
    }
    if (exp >= 31) {
        return (race_fp16_t) (sign | 0x7C00u);
    }
    return (race_fp16_t) (sign | ((uint32_t) exp << 10) | (mant >> 13));
}

#ifdef __cplusplus
}
#endif

#endif /* BEEHIVE_WIN_VNNI_RACE_ABI_H */
