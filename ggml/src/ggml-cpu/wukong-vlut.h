#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "ggml.h"
#include "ggml-common.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Wukong Vec-LUT: 1-to-N Vector Lookup Engine for Piledriver (bdver2) & x86
//
// Adapts OpenBitSys/vlut.cpp (MIT) concepts for AMD Piledriver (16 KiB L1D,
// 2 MiB L2, 128-bit XMM, XOP + FMA4 + FMA + F16C, zero AVX2) and x86-64 AVX2
// (256-bit YMM, PSHUFB, VPSIGNW, FMA, F16C):
//   - Lossless in-memory repacking from PTQ1_0, TQ1_0, TQ2_0, PQ2_0, Q2_0
//   - Both direct consumption of existing c14x16/c27x16/c16x16 x16 weights
//     and cache-optimal NC_ST=64 Vec-LUT layouts (C14/C27/C41/I4/C16)
//   - Contiguous B-token (tile_m = 8, 16, 32, 64) 1->N vector accumulation
//   - L1D/L2 working-set-aware nc_tile + K-subblock tiling
//   - Fused F32 -> Vec-LUT tiled Q8_0 / Q8_K activation quantization
// ============================================================================

enum wukong_vlut_encoding {
    WUKONG_VLUT_ENC_C14_X16   = 0, // Existing block_*_c14x16 (14-entry antipodal triplet LUT)
    WUKONG_VLUT_ENC_C27_X16   = 1, // Existing block_*_c27x16 (27-entry direct triplet LUT)
    WUKONG_VLUT_ENC_C16_X16   = 2, // Existing block_*_c16x16 (16-entry 2-bit pair LUT)
    WUKONG_VLUT_ENC_C14_TILED = 3, // NC_ST=64 [st][b][sb] C-14 antipodal triplet (11 triplets/32w)
    WUKONG_VLUT_ENC_C27_TILED = 4, // NC_ST=64 [st][b][sb] C-27 direct triplet (11 triplets/32w)
    WUKONG_VLUT_ENC_C41_TILED = 5, // NC_ST=64 [st][b][sb] C-41 antipodal quad (8 quads/32w, 0 bit-unpack)
    WUKONG_VLUT_ENC_I4_TILED  = 6, // NC_ST=64 [st][b][sb] I4 direct quad (8 quads/32w, 0 bit-unpack, 0 sign)
    WUKONG_VLUT_ENC_C16_TILED = 7, // NC_ST=64 [st][b][sb] C-16 2-bit pair (16 pairs/32w, 0% expansion)
};

enum wukong_vlut_sign_mode {
    WUKONG_VLUT_SIGN_AUTO    = 0,
    WUKONG_VLUT_SIGN_VPSIGNW = 1,
    WUKONG_VLUT_SIGN_XOR     = 2,
    WUKONG_VLUT_SIGN_VPCMOV  = 3,
};

enum wukong_vlut_act_type {
    WUKONG_VLUT_ACT_Q8_0 = 0, // 32-element block, fp16-matched scale (PTQ1_0, PQ2_0, Q2_0)
    WUKONG_VLUT_ACT_Q8_K = 1, // 256-element superblock, fp32 scale (TQ1_0, TQ2_0)
};

// Policy & introspection
const char *               wukong_vlut_encoding_name(enum wukong_vlut_encoding enc);
const char *               wukong_vlut_sign_mode_name(enum wukong_vlut_sign_mode mode);
bool                       wukong_vlut_supports_type(enum ggml_type src_type, enum wukong_vlut_encoding enc);
enum wukong_vlut_act_type  wukong_vlut_default_act_type(enum ggml_type src_type);
int                        wukong_vlut_select_tile_m(int64_t m_rows, enum wukong_vlut_encoding enc);
enum wukong_vlut_sign_mode wukong_vlut_resolve_sign_mode(enum wukong_vlut_sign_mode req);
bool                       wukong_vlut_should_dispatch(enum ggml_type src_type, int64_t m_rows, int64_t n_rows, int64_t k_cols);

// Lossless weight packing & canonical inverse (n_rows = ne01 output cols, k_cols = ne00 inner dim)
size_t wukong_vlut_packed_size(
    enum ggml_type src_type, enum wukong_vlut_encoding enc, int64_t n_rows, int64_t k_cols);

int wukong_vlut_pack(
    enum ggml_type src_type, enum wukong_vlut_encoding enc,
    const void * src, size_t src_bytes,
    void * dst, size_t dst_bytes,
    int64_t n_rows, int64_t k_cols);

int wukong_vlut_unpack(
    enum ggml_type src_type, enum wukong_vlut_encoding enc,
    const void * src, size_t src_bytes,
    void * dst, size_t dst_bytes,
    int64_t n_rows, int64_t k_cols);

// Fused activation quantization into [n_m_tiles][n_sb/n_bk][d[tile_m], qs[sb][tile_m]]
size_t wukong_vlut_act_size(
    enum wukong_vlut_act_type act_type, int64_t m_rows, int64_t k_cols, int tile_m);

void wukong_vlut_quantize_act(
    enum wukong_vlut_act_type act_type,
    const float * src1, size_t src1_stride_floats,
    void * dst_act, int64_t m_rows, int64_t k_cols, int tile_m,
    int ith, int nth);

void wukong_vlut_quantize_act_from_q8_0(
    const void * src_q8_0, size_t row_stride_blocks,
    void * dst_act, int64_t m_rows, int64_t k_cols, int tile_m,
    int ith, int nth);

void wukong_vlut_quantize_act_from_q8_K(
    const void * src_q8_K, size_t row_stride_blocks,
    void * dst_act, int64_t m_rows, int64_t k_cols, int tile_m,
    int ith, int nth);

// Multi-token Vec-LUT GEMM: dst[m * dst_stride_floats + col] for m in [0, m_rows), col in [col_start, col_end)
void wukong_vlut_gemm(
    enum ggml_type src_type, enum wukong_vlut_encoding enc, enum wukong_vlut_act_type act_type,
    int64_t k_cols, float * dst, size_t dst_stride_floats,
    const void * vx, const void * vy_act,
    int64_t m_rows, int64_t n_rows,
    int64_t col_start, int64_t col_end,
    int tile_m, enum wukong_vlut_sign_mode sign_mode);

const char * wukong_vlut_simd_mode(void);

#ifdef __cplusplus
}
#endif
