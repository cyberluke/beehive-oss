#pragma once

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml.h"

#include <cstddef>
#include <cstdint>

// Lossless T-MAC-inspired 4-weight bit-plane LUT format for GGUF Q4_K and Q3_K (16 output rows/tile).
// Zero memory expansion vs native GGUF:
//   - block_tmac_q4_Kx16: 16 * 144 = 2304 bytes
//   - block_tmac_q3_Kx16: 16 * 110 = 1760 bytes
struct block_tmac_q4_Kx16 {
    ggml_half d[16];
    ggml_half dmin[16];
    uint8_t   scales[16 * K_SCALE_SIZE]; // exact 12-byte GGUF scales per row: scales[row * 12 + i]
    uint8_t   bp[64 * 4 * 8];            // 64 groups of 4 weights x 4 bit-planes x 8 bytes (2 rows/byte)
};
static_assert(sizeof(block_tmac_q4_Kx16) == 16 * sizeof(block_q4_K), "wrong block_tmac_q4_Kx16 size");

struct block_tmac_q3_Kx16 {
    ggml_half d[16];
    uint8_t   scales[16 * 12]; // exact 12-byte GGUF scales per row
    uint8_t   bp[64 * 3 * 8];  // 64 groups of 4 weights x 3 bit-planes x 8 bytes (2 rows/byte)
};
static_assert(sizeof(block_tmac_q3_Kx16) == 16 * sizeof(block_q3_K), "wrong block_tmac_q3_Kx16 size");

// Per-superblock activation LUT: 64 groups x (16 lo bytes + 16 hi bytes) = 2048 bytes (L1D-resident).
struct wukong_tmac_q8k_lut {
    uint8_t lo[64][16];
    uint8_t hi[64][16];
};

#ifdef __cplusplus
extern "C" {
#endif

void wukong_tmac_pack_q4_Kx16(const block_q4_K * src_16_rows_blk, int64_t row_stride_blocks, block_tmac_q4_Kx16 * dst);
void wukong_tmac_unpack_q4_Kx16(const block_tmac_q4_Kx16 * src, block_q4_K * dst_16_rows_blk, int64_t row_stride_blocks);

void wukong_tmac_pack_q3_Kx16(const block_q3_K * src_16_rows_blk, int64_t row_stride_blocks, block_tmac_q3_Kx16 * dst);
void wukong_tmac_unpack_q3_Kx16(const block_tmac_q3_Kx16 * src, block_q3_K * dst_16_rows_blk, int64_t row_stride_blocks);

void wukong_tmac_build_lut_q8k_ref(const block_q8_K * a, int nb, wukong_tmac_q8k_lut * lut);
void wukong_tmac_build_lut_q8k(const block_q8_K * a, int nb, wukong_tmac_q8k_lut * lut);

void wukong_tmac_gemv_q4_Kx16_ref(
    int n, float * GGML_RESTRICT s, const block_tmac_q4_Kx16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const wukong_tmac_q8k_lut * GGML_RESTRICT lut, int nc);

void wukong_tmac_gemv_q4_Kx16_simd(
    int n, float * GGML_RESTRICT s, const block_tmac_q4_Kx16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const wukong_tmac_q8k_lut * GGML_RESTRICT lut, int nc, bool use_vpperm);

void wukong_tmac_gemv_q3_Kx16_ref(
    int n, float * GGML_RESTRICT s, const block_tmac_q3_Kx16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const wukong_tmac_q8k_lut * GGML_RESTRICT lut, int nc);

void wukong_tmac_gemv_q3_Kx16_simd(
    int n, float * GGML_RESTRICT s, const block_tmac_q3_Kx16 * GGML_RESTRICT vx,
    const block_q8_K * GGML_RESTRICT vy, const wukong_tmac_q8k_lut * GGML_RESTRICT lut, int nc, bool use_vpperm);

// Returns true if T-MAC LUT beats current XOP 4x4 on this host (or forced via GGML_WUKONG_TMAC=on).
bool wukong_tmac_autotune_beats_4x4(ggml_type wtype, int64_t n, int64_t nc,
                                    double * out_tmac_us, double * out_xop4x4_us);

#ifdef __cplusplus
}
#endif
