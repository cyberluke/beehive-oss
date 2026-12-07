#pragma once

#ifdef __cplusplus
#define GGML_COMMON_DECL_CPP
#else
#define GGML_COMMON_DECL_C
#endif
#include "ggml-common.h"
#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Runtime strategy selector for BEEHIVE_TERNARY_MODE={generic,a,b,c,c14,c14_xor,c14_vpcmov,c14_geo,hybrid,auto}
enum ggml_beehive_ternary_mode {
    BEEHIVE_TERNARY_GENERIC    = 0,
    BEEHIVE_TERNARY_A          = 1, // Strategy A: Direct packed 2-bit integer dot (Q2_0 / PQ2_0 / TQ2_0)
    BEEHIVE_TERNARY_B          = 2, // Strategy B: Direct base-3 avg_epu8 in-register (PTQ1_0 / TQ1_0)
    BEEHIVE_TERNARY_C          = 3, // Strategy C: Native XOP VPPERM LUT (C-27 for PTQ1_0/TQ1_0, C-16 for PQ2_0/Q2_0/TQ2_0)
    BEEHIVE_TERNARY_C14        = 4, // Geometric C-14 antipodal LUT + VPSIGNW (PTQ1_0 / TQ1_0 / TQ2_0 ONLY)
    BEEHIVE_TERNARY_C14_XOR    = 5, // Geometric C-14 antipodal LUT + XOR/popcount-sub (PTQ1_0 / TQ1_0 / TQ2_0 ONLY)
    BEEHIVE_TERNARY_C14_VPCMOV = 6, // Geometric C-14 antipodal LUT + XOP VPCMOV (PTQ1_0 / TQ1_0 / TQ2_0 ONLY)
    BEEHIVE_TERNARY_C14_GEO    = 7, // Geometric C-14 butterfly LUT + fused L1D GEMV (PTQ1_0 / TQ1_0 / TQ2_0 ONLY)
    BEEHIVE_TERNARY_HYBRID     = 8, // Workload-aware hybrid: C-27 st4 decode (nr<4) + C-14 st4 prefill (nr>=4) within dual budget
};

// Workload preference for BEEHIVE_TERNARY_WORKLOAD={auto,decode,prefill,hybrid}
enum ggml_beehive_ternary_workload {
    BEEHIVE_TERNARY_WL_AUTO    = 0,
    BEEHIVE_TERNARY_WL_DECODE  = 1,
    BEEHIVE_TERNARY_WL_PREFILL = 2,
    BEEHIVE_TERNARY_WL_HYBRID  = 3,
};

// Runtime repack selector for GGML_WUKONG_TERNARY={off,auto,4x4,4x8,x16}
enum ggml_wukong_ternary_repack {
    WUKONG_TERNARY_REPACK_OFF  = 0,
    WUKONG_TERNARY_REPACK_AUTO = 1,
    WUKONG_TERNARY_REPACK_4X4  = 2,
    WUKONG_TERNARY_REPACK_X16  = 3,
    WUKONG_TERNARY_REPACK_4X8  = 4,
};

enum ggml_beehive_ternary_mode     ggml_beehive_get_ternary_mode_raw(void);
enum ggml_beehive_ternary_mode     ggml_beehive_get_ternary_mode_for_type(enum ggml_type type);
enum ggml_beehive_ternary_workload ggml_beehive_get_ternary_workload(void);
size_t                             ggml_beehive_get_ternary_dual_budget_bytes(void);
enum ggml_wukong_ternary_repack    ggml_wukong_get_ternary_repack_policy(void);
int                                ggml_wukong_ternary_use_vphaddwd(void);

// ============================================================================
// Strategy A: 4x4 Zero-Overhead Packed 2-Bit Layouts
// ============================================================================

struct block_q2_0x4 {
    ggml_half d[4];
    uint8_t   qs[64]; // 4 chunks * (4 rows * 4 bytes)
};

struct block_pq2_0x4 {
    ggml_half d[4];
    uint8_t   qs[128]; // 8 chunks * (4 rows * 4 bytes)
};

struct block_tq2_0x4 {
    ggml_half d[4];
    uint8_t   qs[256]; // 4 chunks * (4 rows * 16 bytes)
};

// Strategy A: 4x8 (INTER_SIZE=8, NB_COLS=4) A/B ablation layouts (32 weights/chunk = 1 Q8_0 sub-block)
struct block_q2_0x8 {
    ggml_half d[4];
    uint8_t   qs[64]; // 2 chunks * (4 rows * 8 bytes)
};

struct block_pq2_0x8 {
    ggml_half d[4];
    uint8_t   qs[128]; // 4 chunks * (4 rows * 8 bytes)
};

// ============================================================================
// Strategy B: 4x4 Zero-Overhead Base-3 Layouts
// ============================================================================

struct block_ptq1_0x4 {
    ggml_half d[4];
    uint8_t   qs0[64]; // 4 rows * 16 bytes (stage 1: 80 weights/row)
    uint8_t   qs1[32]; // 4 rows *  8 bytes (stage 2: 40 weights/row)
    uint8_t   qh[8];   // 4 rows *  2 bytes (4 trits/byte: 8 weights/row)
};

struct block_tq1_0x4 {
    ggml_half d[4];
    uint8_t   qs0[64]; // 4 rows * 16 bytes (qs[0..15])
    uint8_t   qs1[64]; // 4 rows * 16 bytes (qs[16..31])
    uint8_t   qs2[64]; // 4 rows * 16 bytes (qs[32..47])
    uint8_t   qh[16];  // 4 rows *  4 bytes (qh[0..3])
};

// ============================================================================
// Strategy C: x16 VPPERM LUT Layouts (C-27 5-bit triplet & C-16 nibble pair)
// ============================================================================

// PTQ1_0 -> C-27 (4 sub-blocks of 11 triplets = 44 triplets/row):
//   octs[0..4] = 40 triplets (5 bit-sliced planes of 16 bytes per oct)
//   tail4      =  4 triplets (3 bit-sliced planes of 16 bytes)
// Footprint: 32 + 400 + 48 = 480 bytes / 16 rows = 30 bytes/row/128w (1.875 bpw)
struct block_ptq1_0_c27x16 {
    ggml_half d[16];
    uint8_t   octs[5][5][16];
    uint8_t   tail4[3][16];
};

// TQ1_0 -> C-27 (86 triplets/row covering 256 weights; last triplet pads w255,0,0):
//   octs[0..9] = 80 triplets (10 * 5 * 16 = 800 bytes)
//   tail6      =  6 triplets ( 4 * 16     =  64 bytes)
// Footprint: 32 + 800 + 64 = 896 bytes / 16 rows = 56 bytes/row/256w (1.750 bpw)
struct block_tq1_0_c27x16 {
    ggml_half d[16];
    uint8_t   octs[10][5][16];
    uint8_t   tail6[4][16];
};

// Q2_0 / PQ2_0 / TQ2_0 -> C-16 (4^2 = 16 states per nibble, lossless {-1,0,+1,+2}):
// Zero memory overhead vs native GGUF!
struct block_q2_0_c16x16 {
    ggml_half d[16];
    uint8_t   qs[16][16]; // 16 bytes/row transposed across 16 rows
};

struct block_pq2_0_c16x16 {
    ggml_half d[16];
    uint8_t   qs[32][16]; // 32 bytes/row transposed across 16 rows
};

struct block_tq2_0_c16x16 {
    ggml_half d[16];
    uint8_t   qs[64][16]; // 64 sequential nibble-pair bytes/row across 16 rows
};

// L1D-resident activation LUT entries (<= 3 KiB per 128-weight K-tile):
struct wukong_c27_triplet_lut {
    uint8_t lo[32]; // entries 0..26 (bytes 0..15 + 16..26)
    uint8_t hi[32];
};

struct wukong_c16_pair_lut {
    uint8_t lo[16];
    uint8_t hi[16];
};

// ============================================================================
// Geometric C-14: Canonical Antipodal x16 LUT Layouts (PTQ1_0 / TQ1_0 / TQ2_0 ONLY)
// Never apply to Q2_0 / PQ2_0 (which contain +2).
// ============================================================================

struct block_c14_oct {
    uint8_t nib[4][16]; // 8 canonical 4-bit triplet indices [0..13] packed as 4 nibble-pair planes
    uint8_t sgn[16];    // 8 sign bits per row (bit k=1 -> negate canonical entry k)
};

struct block_c14_tail4 {
    uint8_t nib[2][16]; // 4 canonical 4-bit triplet indices [0..13]
    uint8_t sgn[16];    // bits 0..3 = sign bits, bits 4..7 = 0
};

struct block_c14_tail6 {
    uint8_t nib[3][16]; // 6 canonical 4-bit triplet indices [0..13]
    uint8_t sgn[16];    // bits 0..5 = sign bits, bits 6..7 = 0
};

// PTQ1_0 -> C-14 (44 triplets/row, 30 bytes/row/128w = 480 bytes/16 rows)
struct block_ptq1_0_c14x16 {
    ggml_half            d[16];
    struct block_c14_oct octs[5];
    struct block_c14_tail4 tail4;
};

// TQ1_0 -> C-14 (86 triplets/row, 56 bytes/row/256w = 896 bytes/16 rows)
struct block_tq1_0_c14x16 {
    ggml_half            d[16];
    struct block_c14_oct octs[10];
    struct block_c14_tail6 tail6;
};

// TQ2_0 -> C-14 (86 triplets/row, 56 bytes/row/256w = 896 bytes/16 rows, 15.2% smaller than native TQ2_0)
struct block_tq2_0_c14x16 {
    ggml_half            d[16];
    struct block_c14_oct octs[10];
    struct block_c14_tail6 tail6;
};

// Single-XMM-register (16-byte lo + 16-byte hi) C-14 LUT (<= 1.38 KiB per 128w block)
struct wukong_c14_triplet_lut {
    uint8_t lo[16]; // canonical entries 0..13 (bytes 14..15 = 0)
    uint8_t hi[16];
};

#ifdef __cplusplus
static_assert(sizeof(struct block_q2_0x4)       ==  4 * sizeof(block_q2_0),   "wrong block_q2_0x4 size");
static_assert(sizeof(struct block_pq2_0x4)      ==  4 * sizeof(block_pq2_0),  "wrong block_pq2_0x4 size");
static_assert(sizeof(struct block_q2_0x8)       ==  4 * sizeof(block_q2_0),   "wrong block_q2_0x8 size");
static_assert(sizeof(struct block_pq2_0x8)      ==  4 * sizeof(block_pq2_0),  "wrong block_pq2_0x8 size");
static_assert(sizeof(struct block_tq2_0x4)      ==  4 * sizeof(block_tq2_0),  "wrong block_tq2_0x4 size");
static_assert(sizeof(struct block_ptq1_0x4)     ==  4 * sizeof(block_ptq1_0), "wrong block_ptq1_0x4 size");
static_assert(sizeof(struct block_tq1_0x4)      ==  4 * sizeof(block_tq1_0),  "wrong block_tq1_0x4 size");
static_assert(sizeof(struct block_ptq1_0_c27x16)== 480,                       "wrong block_ptq1_0_c27x16 size");
static_assert(sizeof(struct block_tq1_0_c27x16) == 896,                       "wrong block_tq1_0_c27x16 size");
static_assert(sizeof(struct block_q2_0_c16x16)  == 16 * sizeof(block_q2_0),   "wrong block_q2_0_c16x16 size");
static_assert(sizeof(struct block_pq2_0_c16x16) == 16 * sizeof(block_pq2_0),  "wrong block_pq2_0_c16x16 size");
static_assert(sizeof(struct block_tq2_0_c16x16) == 16 * sizeof(block_tq2_0),  "wrong block_tq2_0_c16x16 size");
static_assert(sizeof(struct wukong_c27_triplet_lut) == 64,                    "wrong wukong_c27_triplet_lut size");
static_assert(sizeof(struct wukong_c16_pair_lut)    == 32,                    "wrong wukong_c16_pair_lut size");
static_assert(sizeof(struct block_c14_oct)          == 80,                    "wrong block_c14_oct size");
static_assert(sizeof(struct block_c14_tail4)        == 48,                    "wrong block_c14_tail4 size");
static_assert(sizeof(struct block_c14_tail6)        == 64,                    "wrong block_c14_tail6 size");
static_assert(sizeof(struct block_ptq1_0_c14x16)    == 480,                   "wrong block_ptq1_0_c14x16 size");
static_assert(sizeof(struct block_tq1_0_c14x16)     == 896,                   "wrong block_tq1_0_c14x16 size");
static_assert(sizeof(struct block_tq2_0_c14x16)     == 896,                   "wrong block_tq2_0_c14x16 size");
static_assert(sizeof(struct wukong_c14_triplet_lut) == 32,                    "wrong wukong_c14_triplet_lut size");
#endif

// ============================================================================
// Pack / Unpack (Lossless to_native) APIs
// ============================================================================

void wukong_pack_q2_0x4(const block_q2_0 * src_4_rows, int64_t nb, struct block_q2_0x4 * dst);
void wukong_unpack_q2_0x4(const struct block_q2_0x4 * src, block_q2_0 * dst_4_rows, int64_t nb);

void wukong_pack_pq2_0x4(const block_pq2_0 * src_4_rows, int64_t nb, struct block_pq2_0x4 * dst);
void wukong_unpack_pq2_0x4(const struct block_pq2_0x4 * src, block_pq2_0 * dst_4_rows, int64_t nb);

void wukong_pack_q2_0x8(const block_q2_0 * src_4_rows, int64_t nb, struct block_q2_0x8 * dst);
void wukong_unpack_q2_0x8(const struct block_q2_0x8 * src, block_q2_0 * dst_4_rows, int64_t nb);

void wukong_pack_pq2_0x8(const block_pq2_0 * src_4_rows, int64_t nb, struct block_pq2_0x8 * dst);
void wukong_unpack_pq2_0x8(const struct block_pq2_0x8 * src, block_pq2_0 * dst_4_rows, int64_t nb);

void wukong_pack_tq2_0x4(const block_tq2_0 * src_4_rows, int64_t nb, struct block_tq2_0x4 * dst);
void wukong_unpack_tq2_0x4(const struct block_tq2_0x4 * src, block_tq2_0 * dst_4_rows, int64_t nb);

void wukong_pack_ptq1_0x4(const block_ptq1_0 * src_4_rows, int64_t nb, struct block_ptq1_0x4 * dst);
void wukong_unpack_ptq1_0x4(const struct block_ptq1_0x4 * src, block_ptq1_0 * dst_4_rows, int64_t nb);

void wukong_pack_tq1_0x4(const block_tq1_0 * src_4_rows, int64_t nb, struct block_tq1_0x4 * dst);
void wukong_unpack_tq1_0x4(const struct block_tq1_0x4 * src, block_tq1_0 * dst_4_rows, int64_t nb);

void wukong_pack_ptq1_0_c27x16(const block_ptq1_0 * src_16_rows, int64_t nb, struct block_ptq1_0_c27x16 * dst);
void wukong_unpack_ptq1_0_c27x16(const struct block_ptq1_0_c27x16 * src, block_ptq1_0 * dst_16_rows, int64_t nb);

void wukong_pack_tq1_0_c27x16(const block_tq1_0 * src_16_rows, int64_t nb, struct block_tq1_0_c27x16 * dst);
void wukong_unpack_tq1_0_c27x16(const struct block_tq1_0_c27x16 * src, block_tq1_0 * dst_16_rows, int64_t nb);

void wukong_pack_q2_0_c16x16(const block_q2_0 * src_16_rows, int64_t nb, struct block_q2_0_c16x16 * dst);
void wukong_unpack_q2_0_c16x16(const struct block_q2_0_c16x16 * src, block_q2_0 * dst_16_rows, int64_t nb);

void wukong_pack_pq2_0_c16x16(const block_pq2_0 * src_16_rows, int64_t nb, struct block_pq2_0_c16x16 * dst);
void wukong_unpack_pq2_0_c16x16(const struct block_pq2_0_c16x16 * src, block_pq2_0 * dst_16_rows, int64_t nb);

void wukong_pack_tq2_0_c16x16(const block_tq2_0 * src_16_rows, int64_t nb, struct block_tq2_0_c16x16 * dst);
void wukong_unpack_tq2_0_c16x16(const struct block_tq2_0_c16x16 * src, block_tq2_0 * dst_16_rows, int64_t nb);

// ============================================================================
// Strategy A & B GEMV / GEMM Kernels (4x4)
// ============================================================================

void ggml_gemv_q2_0_4x4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q2_0_4x4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);

void ggml_gemv_pq2_0_4x4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_pq2_0_4x4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);

void ggml_gemv_q2_0_4x8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q2_0_4x8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);

void ggml_gemv_pq2_0_4x8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_pq2_0_4x8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);

void ggml_gemv_tq2_0_4x4_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_tq2_0_4x4_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);

void ggml_gemv_ptq1_0_4x4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_ptq1_0_4x4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);

void ggml_gemv_tq1_0_4x4_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_tq1_0_4x4_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);

// ============================================================================
// Strategy C LUT Build & x16 GEMV / GEMM Kernels
// ============================================================================

void wukong_c27_build_lut_q8_0(const block_q8_0 * a, int nb_q8, struct wukong_c27_triplet_lut * lut);
void wukong_c27_build_lut_q8_K(const block_q8_K * a, int nb_q8k, struct wukong_c27_triplet_lut * lut);

void wukong_c16_build_lut_q8_0(const block_q8_0 * a, int nb_q8, struct wukong_c16_pair_lut * lut);
void wukong_c16_build_lut_q8_K(const block_q8_K * a, int nb_q8k, struct wukong_c16_pair_lut * lut);

void wukong_c27_gemv_ptq1_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_ptq1_0_c27x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, const struct wukong_c27_triplet_lut * GGML_RESTRICT lut, int nc);

void wukong_c27_gemv_tq1_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_tq1_0_c27x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c27_triplet_lut * GGML_RESTRICT lut, int nc);

void wukong_c16_gemv_q2_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_q2_0_c16x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, const struct wukong_c16_pair_lut * GGML_RESTRICT lut, int nc);

void wukong_c16_gemv_pq2_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_pq2_0_c16x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, const struct wukong_c16_pair_lut * GGML_RESTRICT lut, int nc);

void wukong_c16_gemv_tq2_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_tq2_0_c16x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c16_pair_lut * GGML_RESTRICT lut, int nc);

void wukong_c27_gemm_ptq1_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_ptq1_0_c27x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c27_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc);

void wukong_c27_gemm_tq1_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq1_0_c27x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c27_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc);

void wukong_c16_gemm_q2_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_q2_0_c16x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c16_pair_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc);

void wukong_c16_gemm_pq2_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_pq2_0_c16x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c16_pair_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc);

void wukong_c16_gemm_tq2_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq2_0_c16x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c16_pair_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc);

// ============================================================================
// Hardware-Aware N-D Super-Tiled GEMV / GEMM Kernels:
//   - Strategy C x16_st4: 4 panels/super-tile (64 rows), K-block-outer [st][b][pi]
//   - Strategy A 4x4_st8: 8 panels/super-tile (32 rows), K-block-outer [st][b][pi]
// ============================================================================

void wukong_c27_gemv_ptq1_0_x16_st4(
    int n, float * GGML_RESTRICT s, const struct block_ptq1_0_c27x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, const struct wukong_c27_triplet_lut * GGML_RESTRICT lut,
    int nc, int lmhead_stream);

void wukong_c27_gemm_ptq1_0_x16_st4(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_ptq1_0_c27x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c27_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc);

void wukong_c27_gemv_tq1_0_x16_st4(
    int n, float * GGML_RESTRICT s, const struct block_tq1_0_c27x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c27_triplet_lut * GGML_RESTRICT lut,
    int nc, int lmhead_stream);

void wukong_c27_gemm_tq1_0_x16_st4(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq1_0_c27x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c27_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc);

void wukong_c16_gemv_q2_0_x16_st4(
    int n, float * GGML_RESTRICT s, const struct block_q2_0_c16x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, const struct wukong_c16_pair_lut * GGML_RESTRICT lut,
    int nc, int lmhead_stream);

void wukong_c16_gemm_q2_0_x16_st4(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_q2_0_c16x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c16_pair_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc);

void wukong_c16_gemv_pq2_0_x16_st4(
    int n, float * GGML_RESTRICT s, const struct block_pq2_0_c16x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, const struct wukong_c16_pair_lut * GGML_RESTRICT lut,
    int nc, int lmhead_stream);

void wukong_c16_gemm_pq2_0_x16_st4(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_pq2_0_c16x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c16_pair_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc);

void wukong_c16_gemv_tq2_0_x16_st4(
    int n, float * GGML_RESTRICT s, const struct block_tq2_0_c16x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c16_pair_lut * GGML_RESTRICT lut,
    int nc, int lmhead_stream);

void wukong_c16_gemm_tq2_0_x16_st4(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq2_0_c16x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c16_pair_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc);

void wukong_gemv_pq2_0_4x4_st8_q8_0(
    int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx,
    const void * GGML_RESTRICT vy, int nr, int nc, int lmhead_stream);

void wukong_gemm_pq2_0_4x4_st8_q8_0(
    int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx,
    const void * GGML_RESTRICT vy, int nr, int nc);

void wukong_gemv_q2_0_4x4_st8_q8_0(
    int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx,
    const void * GGML_RESTRICT vy, int nr, int nc, int lmhead_stream);

void wukong_gemm_q2_0_4x4_st8_q8_0(
    int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx,
    const void * GGML_RESTRICT vy, int nr, int nc);

// ============================================================================
// Geometric C-14 Pack / Unpack, LUT Build & x16 GEMV / GEMM Kernels
// ============================================================================

void wukong_pack_ptq1_0_c14x16(const block_ptq1_0 * src_16_rows, int64_t nb, struct block_ptq1_0_c14x16 * dst);
void wukong_unpack_ptq1_0_c14x16(const struct block_ptq1_0_c14x16 * src, block_ptq1_0 * dst_16_rows, int64_t nb);

void wukong_pack_tq1_0_c14x16(const block_tq1_0 * src_16_rows, int64_t nb, struct block_tq1_0_c14x16 * dst);
void wukong_unpack_tq1_0_c14x16(const struct block_tq1_0_c14x16 * src, block_tq1_0 * dst_16_rows, int64_t nb);

void wukong_pack_tq2_0_c14x16(const block_tq2_0 * src_16_rows, int64_t nb, struct block_tq2_0_c14x16 * dst);
void wukong_unpack_tq2_0_c14x16(const struct block_tq2_0_c14x16 * src, block_tq2_0 * dst_16_rows, int64_t nb);

void wukong_c14_build_lut_q8_0(const block_q8_0 * a, int nb_q8, struct wukong_c14_triplet_lut * lut);
void wukong_c14_build_lut_q8_K(const block_q8_K * a, int nb_q8k, struct wukong_c14_triplet_lut * lut);

void wukong_c14_build_lut_q8_0_geo(const block_q8_0 * a, int nb_q8, struct wukong_c14_triplet_lut * lut);
void wukong_c14_build_lut_q8_K_geo(const block_q8_K * a, int nb_q8k, struct wukong_c14_triplet_lut * lut);

// PTQ1_0 C-14 GEMV variants (c14_psignw, c14_xor_sub, c14_vpcmov, c14_geo fused L1D)
void wukong_c14_psignw_gemv_ptq1_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_ptq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut, int nc);

void wukong_c14_xor_gemv_ptq1_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_ptq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut, int nc);

void wukong_c14_vpcmov_gemv_ptq1_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_ptq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut, int nc);

void wukong_c14_geo_gemv_ptq1_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_ptq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, int nc);

// TQ1_0 C-14 GEMV variants
void wukong_c14_psignw_gemv_tq1_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_tq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut, int nc);

void wukong_c14_xor_gemv_tq1_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_tq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut, int nc);

void wukong_c14_vpcmov_gemv_tq1_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_tq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut, int nc);

void wukong_c14_geo_gemv_tq1_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_tq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, int nc);

// TQ2_0 C-14 GEMV variants (strictly ternary {-1,0,+1})
void wukong_c14_psignw_gemv_tq2_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_tq2_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut, int nc);

void wukong_c14_xor_gemv_tq2_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_tq2_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut, int nc);

void wukong_c14_vpcmov_gemv_tq2_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_tq2_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut, int nc);

void wukong_c14_geo_gemv_tq2_0_x16(
    int n, float * GGML_RESTRICT s, const struct block_tq2_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, int nc);

// C-14 T=4 Multi-Row GEMM variants (PTQ1_0, TQ1_0, TQ2_0)
void wukong_c14_psignw_gemm_ptq1_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_ptq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc);

void wukong_c14_xor_gemm_ptq1_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_ptq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc);

void wukong_c14_vpcmov_gemm_ptq1_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_ptq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc);

void wukong_c14_psignw_gemm_tq1_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc);

void wukong_c14_xor_gemm_tq1_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc);

void wukong_c14_vpcmov_gemm_tq1_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc);

void wukong_c14_psignw_gemm_tq2_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq2_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc);

void wukong_c14_xor_gemm_tq2_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq2_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc);

void wukong_c14_vpcmov_gemm_tq2_0_x16(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq2_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc);

// N-D Super-tiled C-14 x16_st4 variants (ST_PANELS=4 + optional NTA lmhead streaming)
void wukong_c14_psignw_gemv_ptq1_0_x16_st4(
    int n, float * GGML_RESTRICT s, const struct block_ptq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut,
    int nc, int lmhead_stream);

void wukong_c14_psignw_gemm_ptq1_0_x16_st4(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_ptq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_0 * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc);

void wukong_c14_psignw_gemv_tq1_0_x16_st4(
    int n, float * GGML_RESTRICT s, const struct block_tq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut,
    int nc, int lmhead_stream);

void wukong_c14_psignw_gemm_tq1_0_x16_st4(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq1_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc);

void wukong_c14_psignw_gemv_tq2_0_x16_st4(
    int n, float * GGML_RESTRICT s, const struct block_tq2_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const struct wukong_c14_triplet_lut * GGML_RESTRICT lut,
    int nc, int lmhead_stream);

void wukong_c14_psignw_gemm_tq2_0_x16_st4(
    int n, float * GGML_RESTRICT s, size_t bs, const struct block_tq2_0_c14x16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, size_t vy_stride_blocks,
    const struct wukong_c14_triplet_lut * GGML_RESTRICT luts, size_t lut_stride, int nr, int nc);

#ifdef __cplusplus
}
#endif
