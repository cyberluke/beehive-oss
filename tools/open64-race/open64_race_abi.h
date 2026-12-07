#ifndef BEEHIVE_OPEN64_RACE_ABI_H
#define BEEHIVE_OPEN64_RACE_ABI_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Stable C89/C99 ABI for BEEHIVE: PILEDRIVER RACING WEEKEND II.
 *
 * Designed so any C99/C89 + Open64-compatible compiler (opencc, clang, gcc,
 * clang-cl, MSVC) can compile isolated competing kernel .o/.obj objects and
 * link them head-to-head into Beehive's parity & RDTSCP benchmark harness.
 *
 * All block layouts match ggml-common.h / repack.h / wukong-ternary.h / ops.cpp
 * byte-for-byte with zero C++ dependencies.
 */

#define BEEHIVE_RACE_ABI_VERSION 1u

#if defined(_MSC_VER)
#  define RACE_INLINE static __forceinline
#elif defined(__OPEN64__) || defined(__GNUC__) || defined(__clang__)
#  define RACE_INLINE static inline __attribute__((always_inline))
#else
#  define RACE_INLINE static inline
#endif

#define RACE_QK8_0    32
#define RACE_QK_K     256
#define RACE_QK_PQ2_0 128
#define RACE_QK_PTQ1_0 128
#define RACE_FWHT_BLK 512
#define RACE_KVARN_GROUP 128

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
    race_fp16_t dmin[4];
    uint8_t     scales[48];
    uint8_t     qs[512];
} race_block_q4_Kx4;

typedef struct {
    race_fp16_t d[4];
    int8_t      scales[64];
    uint8_t     ql[512];
    uint8_t     qh[256];
} race_block_q6_Kx4;

typedef struct {
    race_fp16_t d[4];
    uint8_t     qs[128]; /* 8 chunks * 4 rows * 4 bytes */
} race_block_pq2_0x4;

/* C-27 VPPERM x16 PTQ1_0 block (480 B) + L1D triplet LUT (64 B) */
typedef struct {
    race_fp16_t d[16];
    uint8_t     octs[5][5][16];
    uint8_t     tail4[3][16];
} race_block_ptq1_0_c27x16;

typedef struct {
    uint8_t lo[32];
    uint8_t hi[32];
} race_c27_triplet_lut;

/*
 * KVarN4 128-token record layout (matches kvarn_cpu_make_record_layout(128, 4, value)):
 *   bits=4, record_dim=128, KVAR_N_GROUP=128:
 *   payload = 128 * 128 * 4 / 8 = 8192 bytes
 *   scales  = 128 * 2 = 256 bytes (fp16)
 *   zps     = 128 * 2 = 256 bytes (fp16)
 *   others  = 128 * 2 = 256 bytes (fp16)
 *   Total   = 8960 bytes per record group.
 *   Key (value=0): payload[d * 64 + (p >> 1)] low/high nibble; scale/zp per d, other per p.
 *   Val (value=1): payload[p * 64 + (d >> 1)] low/high nibble; scale/zp per p, other per d.
 */
#define RACE_KVARN4_PAYLOAD_BYTES 8192
#define RACE_KVARN4_AXIS_BYTES    256
#define RACE_KVARN4_RECORD_BYTES  8960

typedef struct {
    uint8_t     payload[RACE_KVARN4_PAYLOAD_BYTES];
    race_fp16_t scale[RACE_KVARN_GROUP];
    race_fp16_t zp[RACE_KVARN_GROUP];
    race_fp16_t other[RACE_KVARN_GROUP];
} race_kvarn4_record_128;

/*
 * Individual C-ABI kernel function pointer types.
 * Every implementation uses restrict-free C89/C99 pointers so opencc/clang/gcc/MSVC
 * all agree on SysV / Win64 calling conventions.
 */

/* 1. C-27 VPPERM PTQ1_0 x16 GEMV (s[nc], vx=block_ptq1_0_c27x16[nc/16 * n/128], vy=block_q8_0[n/32], lut[44 * n/128]) */
typedef void (*race_gemv_ptq1_0_c27x16_fn)(
    int n, float * s, const race_block_ptq1_0_c27x16 * vx,
    const race_block_q8_0 * vy, const race_c27_triplet_lut * lut, int nc);

/* 2. Packed ternary dot PQ2_0 4x4 GEMV (s[nc], vx=block_pq2_0x4[nc/4 * n/128], vy=block_q8_0[n/32]) */
typedef void (*race_gemv_pq2_0_4x4_fn)(
    int n, float * s, const race_block_pq2_0x4 * vx,
    const race_block_q8_0 * vy, int nc);

/* 3. Q4_K 4x4 GEMV (s[nc], vx=block_q4_Kx4[nc/4 * n/256], vy=block_q8_K[n/256]) */
typedef void (*race_gemv_q4_k_4x4_fn)(
    int n, float * s, const race_block_q4_Kx4 * vx,
    const race_block_q8_K * vy, int nc);

/* 4. Q6_K 4x4 GEMV (s[nc], vx=block_q6_Kx4[nc/4 * n/256], vy=block_q8_K[n/256]) */
typedef void (*race_gemv_q6_k_4x4_fn)(
    int n, float * s, const race_block_q6_Kx4 * vx,
    const race_block_q8_K * vy, int nc);

/* 5. Q8_0 4x4 GEMV (s[nc], vx=block_q8_0x4[nc/4 * n/32], vy=block_q8_0[n/32]) */
typedef void (*race_gemv_q8_0_4x4_fn)(
    int n, float * s, const race_block_q8_0x4 * vx,
    const race_block_q8_0 * vy, int nc);

/* 6a. FWHT-512 F32 transform (signs optional; n_elems multiple of 512; out = (1/sqrt(512)) * H_512 * (signs * in)) */
typedef void (*race_fwht_512_f32_fn)(
    int n_elems, float * dst, const float * src, const float * signs);

/* 6b. Fused Sign + FWHT-512 -> Q8_0 (n_elems multiple of 512; dst has n_elems/32 blocks) */
typedef void (*race_fwht_512_q8_0_fn)(
    int n_elems, race_block_q8_0 * dst, const float * src, const float * signs);

/*
 * 7. KVarN4 8-token record-blocked QK + PV step (rec_dim=128, 1 slice):
 *    - Q_scaled[gqa][128], k_bias[gqa], k_other[128]
 *    - k_rec: one 128-token KVarN4 key record; pos8 in [0, 120] step 8
 *    - v_rec: one 128-token KVarN4 val record; pos8 in [0, 120] step 8
 *    - updates M_rec[gqa], S_rec[gqa], zp_sum[gqa], acc_rec[gqa][128] via online softmax over the 8 tokens
 */
typedef void (*race_kvarn4_rb_qk_pv_fn)(
    const race_kvarn4_record_128 * k_rec,
    const race_kvarn4_record_128 * v_rec,
    int pos8,
    int gqa,
    const float * Q_scaled, /* [gqa * 128] */
    const float * k_bias,   /* [gqa] */
    const float * k_other,  /* [128] */
    const float * v_scale,  /* [128] */
    const float * v_zp,     /* [128] */
    float * M_rec,          /* [gqa] */
    float * S_rec,          /* [gqa] */
    float * zp_sum,         /* [gqa] */
    float * acc_rec);       /* [gqa * 128] */

/*
 * 8. KVarN4 16-token integer QK dot product (rec_dim=128):
 *    Computes raw_dot[g][0..15] for pos16 in [0, 112] step 16 using quantized Q8 pairs
 *    (q_i8[gqa][128] already scaled by q_scale[gqa]) and k_rec nibbles, folding k_bias & k_other.
 */
typedef void (*race_kvarn4_int_qk_fn)(
    const race_kvarn4_record_128 * k_rec,
    int pos16,
    int gqa,
    const int8_t * q_i8,    /* [gqa * 128] */
    const float * q_scale,  /* [gqa] */
    const float * k_bias,   /* [gqa] */
    const float * k_other,  /* [128] */
    float * raw_dot_out);   /* [gqa * 16] */

/*
 * 9. Gated DeltaNet single-head, single-step L1D-tiled state update (head_size = S_v, e.g. 128):
 *    Updates S[S_v * S_v] in-place (row-major [j][i]):
 *      sk[j] = sum_i S[j, i] * k[i]
 *      sq[j] = sum_i S[j, i] * q[i]
 *      delta[j] = (v[j] - g_exp * sk[j]) * beta
 *      attn_out[j] = (g_exp * sq[j] + delta[j] * kq_dot) * scale
 *      S[j, i] = g_exp * S[j, i] + delta[j] * k[i]
 */
typedef void (*race_gdn_state_update_fn)(
    int head_size,
    float * S,        /* [head_size * head_size], updated in-place */
    float * attn_out, /* [head_size] */
    const float * k,  /* [head_size] */
    const float * v,  /* [head_size] */
    const float * q,  /* [head_size] */
    float g_exp,
    float beta,
    float scale);

typedef struct {
    uint32_t                   abi_version;
    const char *               provider_name;
    const char *               compiler_info;
    race_gemv_ptq1_0_c27x16_fn gemv_ptq1_0_c27x16;
    race_gemv_pq2_0_4x4_fn     gemv_pq2_0_4x4;
    race_gemv_q4_k_4x4_fn      gemv_q4_k_4x4;
    race_gemv_q6_k_4x4_fn      gemv_q6_k_4x4;
    race_gemv_q8_0_4x4_fn      gemv_q8_0_4x4;
    race_fwht_512_f32_fn       fwht_512_f32;
    race_fwht_512_q8_0_fn      fwht_512_q8_0;
    race_kvarn4_rb_qk_pv_fn    kvarn4_rb_qk_pv;
    race_kvarn4_int_qk_fn      kvarn4_int_qk;
    race_gdn_state_update_fn   gdn_state_update;
} beehive_race_kernels_v1;

/* Provided by race_kernels_ref.c */
const beehive_race_kernels_v1 * beehive_race_get_kernels_ref(void);

/* Provided by race_kernels_c99.c (competing compiler units can rename via -DRACE_ENTRYPOINT=...) */
const beehive_race_kernels_v1 * beehive_race_get_kernels_c99(void);
const beehive_race_kernels_v1 * beehive_race_get_kernels_open64(void);
const beehive_race_kernels_v1 * beehive_race_get_kernels_clang(void);
const beehive_race_kernels_v1 * beehive_race_get_kernels_gcc(void);

/* Shared FP16 conversion helpers for C89/C99 kernels */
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

static inline race_fp16_t race_fp32_to_fp16(float f) {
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

#endif /* BEEHIVE_OPEN64_RACE_ABI_H */
