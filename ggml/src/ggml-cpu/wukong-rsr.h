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

// ============================================================================
// Wukong RSR / RSR++ (Redundant Segment Reduction) Descriptor & Kernel ABI
// Shared contract between Agent A (core/Piledriver kernels) and
// Agent B (metadata, scales, and adaptive-k screening).
// ============================================================================

#define WUKONG_RSR_MAGIC   0x52535231u // "RSR1"
#define WUKONG_RSR_VERSION 1u
#define WUKONG_RSR_MAX_K   16
#define WUKONG_RSR_RSRPP_MAX_K 10

enum wukong_rsr_algo {
    WUKONG_RSR_ALGO_SPLIT_SCATTER            = 0, // A = B(+) - B(-) (+ 2*B(+2)), independent binary RSR bitmask scatter
    WUKONG_RSR_ALGO_SPLIT_RSRPP              = 1, // A = B(+) - B(-) (+ 2*B(+2)), RSR++ 2^k butterfly reduction
    WUKONG_RSR_ALGO_TERNARY_UNIFIED          = 2, // Unified 2k-bit / base-3 ternary (pos_mask, neg_mask) bitmask scatter
    WUKONG_RSR_ALGO_TERNARY_ANTIPODAL        = 3, // Geometric antipodal p/-p canonical grouping + signed gather + bitmask scatter
    WUKONG_RSR_ALGO_TERNARY_ANTIPODAL_RSRPP  = 4, // Geometric antipodal p/-p canonical grouping + unified RSR++ 2^k butterfly
    WUKONG_RSR_ALGO_BINARY_SCATTER           = 5, // Pure binary {0, 1} RSR bitmask scatter
    WUKONG_RSR_ALGO_BINARY_RSRPP             = 6, // Pure binary {0, 1} RSR++ 2^k butterfly
};

enum wukong_rsr_scale_mode {
    WUKONG_RSR_SCALE_NONE           = 0, // Unscaled (scale = 1.0f)
    WUKONG_RSR_SCALE_PER_ROW        = 1, // 1 FP32 scale per output row (length m)
    WUKONG_RSR_SCALE_PER_TILE       = 2, // 1 FP32 scale per (row, k_tile)
    WUKONG_RSR_SCALE_PER_GGML_BLOCK = 3, // Extracted from GGML blocks (PTQ1_0=128, TQ1_0=256, TQ2_0=256, PQ2_0=128, Q2_0=64)
};

enum wukong_rsr_isa {
    WUKONG_RSR_ISA_AUTO       = 0, // Runtime dispatch (Piledriver XMM/XOP/FMA4/FMA3/SSSE3/SSE4.1/BMI1 or scalar fallback)
    WUKONG_RSR_ISA_SCALAR     = 1, // Pure scalar C/C++ reference path
    WUKONG_RSR_ISA_PILEDRIVER = 2, // Piledriver 128-bit SIMD + 8-way unrolled prefetch gather (no AVX2/BMI2/VNNI)
};

// Packed 8-byte group metadata entry (1 aligned 64-bit load in hot loops).
// - For SPLIT / TERNARY_UNIFIED / BINARY_SCATTER:
//     [prev_end .. pos_end) is the contiguous perm slice; neg_end == pos_end.
//     pos_mask / neg_mask encode row bits r in [0, k) where bit r = row r in block.
// - For TERNARY_ANTIPODAL / TERNARY_ANTIPODAL_RSRPP:
//     [prev_end .. pos_end) are +p_canon columns; [pos_end .. neg_end) are -p_canon columns.
//     agg = sum(+p_canon) - sum(-p_canon), scattered once via (pos_mask, neg_mask).
// - For RSRPP variants:
//     pos_mask holds the k-bit bucket ID in [1, 2^k); neg_mask holds 0 (split/binary) or -p mask (antipodal).
struct wukong_rsr_group {
    uint16_t pos_end;
    uint16_t neg_end;
    uint16_t pos_mask;
    uint16_t neg_mask;
};

struct wukong_rsr_tile_meta {
    uint32_t perm_offset;  // Element offset into plane->perms
    uint32_t group_offset; // Element offset into plane->groups
    uint32_t n_groups;     // Number of non-zero groups in this tile
    uint32_t perm_len;     // Number of active (non-zero) columns in this tile (<= tile_cols)
};

struct wukong_rsr_plane {
    void *                       perms;     // uint8_t* if perm_elem_bytes==1, uint16_t* if perm_elem_bytes==2
    size_t                       n_perms;   // Total elements in perms
    struct wukong_rsr_group *    groups;    // Flat group entries across all tiles
    size_t                       n_groups;  // Total elements in groups
    struct wukong_rsr_tile_meta * tiles;    // [num_row_blocks * num_k_tiles]
};

struct wukong_rsr_desc {
    uint32_t                    magic;
    uint32_t                    version;
    int32_t                     m;               // Output rows
    int32_t                     n;               // Input cols
    int32_t                     k;               // Block height (1..16)
    int32_t                     tile_cols;       // Columns per K-tile (<= 65535)
    int32_t                     num_row_blocks;  // ceil(m / k)
    int32_t                     num_k_tiles;     // ceil(n / tile_cols)
    int32_t                     num_tiles;       // num_row_blocks * num_k_tiles
    enum wukong_rsr_algo        algo;
    enum wukong_rsr_scale_mode  scale_mode;
    enum ggml_type              src_type;
    uint8_t                     perm_elem_bytes; // 1 (tile_cols <= 256) or 2 (tile_cols <= 65535)
    uint8_t                     has_neg_plane;   // 1 for SPLIT_* on ternary/2-bit
    uint8_t                     has_two_plane;   // 1 if +2 entries exist (Q2_0 / PQ2_0)
    uint8_t                     reserved;
};

struct wukong_rsr_stats {
    size_t   total_bytes;
    size_t   perm_bytes;
    size_t   group_bytes;
    size_t   tile_meta_bytes;
    size_t   scale_bytes;
    uint64_t total_nonzeros;
    uint64_t total_active_cols;
    uint64_t total_groups;
    double   avg_group_len;
    double   bits_per_weight;
    double   prep_ms;
};

struct wukong_rsr_matrix {
    struct wukong_rsr_desc  desc;
    struct wukong_rsr_plane plane_pos; // Primary plane (unified, antipodal, binary, or B(+))
    struct wukong_rsr_plane plane_neg; // Secondary plane (B(-) for SPLIT_* only)
    struct wukong_rsr_plane plane_two; // Optional +2 plane (B(+2) for Q2_0 / PQ2_0 when present)
    float *                 row_scales;  // [num_row_blocks * k] (padded with 0.0f) when SCALE_PER_ROW
    float *                 tile_scales; // [num_row_blocks * num_k_tiles * k] when SCALE_PER_TILE / PER_GGML_BLOCK
    struct wukong_rsr_stats stats;
};

struct wukong_rsr_prep_params {
    int32_t              k;         // 0 = auto (default 4)
    int32_t              tile_cols; // 0 = auto (GGML block size if scales vary, else min(n, 4096))
    enum wukong_rsr_algo algo;      // RSR algorithm / grouping variant
    int32_t              n_threads; // 0 or 1 = single-thread preprocessing
};

// ============================================================================
// Preprocessing & Lifecycle APIs
// ============================================================================

struct wukong_rsr_prep_params wukong_rsr_default_prep_params(void);

// Preprocess an m x n row-major int8_t matrix.
// - Ternary values in {-1, 0, +1}, or 2-bit in {-1, 0, +1, +2}, or binary in {0, 1}.
// - scale_mode:
//     NONE: scales may be NULL.
//     PER_ROW: scales has m floats.
//     PER_TILE: scales has m * ceil(n / scale_block_k) floats (row-major [m][n_sb]).
struct wukong_rsr_matrix * wukong_rsr_preprocess_i8(
    const int8_t *                      W,
    int32_t                             m,
    int32_t                             n,
    const float *                       scales,
    enum wukong_rsr_scale_mode          scale_mode,
    int32_t                             scale_block_k,
    const struct wukong_rsr_prep_params * params);

// Preprocess an m x n GGML quantized matrix (PTQ1_0, TQ1_0, TQ2_0, PQ2_0, Q2_0).
// Losslessly decodes native trits / 2-bit quants and factors FP16 per-block scales outside segment sums.
struct wukong_rsr_matrix * wukong_rsr_preprocess_ggml(
    const void *                        W_ggml,
    enum ggml_type                      src_type,
    int32_t                             m,
    int32_t                             n,
    const struct wukong_rsr_prep_params * params);

void   wukong_rsr_free(struct wukong_rsr_matrix * mat);
void   wukong_rsr_get_stats(const struct wukong_rsr_matrix * mat, struct wukong_rsr_stats * out_stats);
size_t wukong_rsr_estimate_bytes(const struct wukong_rsr_matrix * mat);

// ============================================================================
// Inference APIs (Single-thread ith=0,nth=1 or Multi-thread row-block sliced)
// ============================================================================

void wukong_rsr_gemv_f32(
    const struct wukong_rsr_matrix * GGML_RESTRICT mat,
    const float *                    GGML_RESTRICT v,
    float *                          GGML_RESTRICT out,
    enum wukong_rsr_isa                            isa,
    int                                            ith,
    int                                            nth);

// Multi-row GEMM (nr >= 1): V has shape [nr][v_stride_floats], OUT has shape [nr][out_stride_floats].
void wukong_rsr_gemm_f32(
    const struct wukong_rsr_matrix * GGML_RESTRICT mat,
    const float *                    GGML_RESTRICT V,
    int32_t                                        nr,
    size_t                                         v_stride_floats,
    float *                          GGML_RESTRICT OUT,
    size_t                                         out_stride_floats,
    enum wukong_rsr_isa                            isa,
    int                                            ith,
    int                                            nth);

// Quantized activation entry points (dequantize Q8_0 / Q8_K on-the-fly in L1D or scratch_f32).
void wukong_rsr_gemv_q8_0(
    const struct wukong_rsr_matrix * GGML_RESTRICT mat,
    const void *                     GGML_RESTRICT vy_q8_0,
    float *                          GGML_RESTRICT out,
    float *                          GGML_RESTRICT scratch_f32,
    enum wukong_rsr_isa                            isa,
    int                                            ith,
    int                                            nth);

void wukong_rsr_gemv_q8_K(
    const struct wukong_rsr_matrix * GGML_RESTRICT mat,
    const void *                     GGML_RESTRICT vy_q8_K,
    float *                          GGML_RESTRICT out,
    float *                          GGML_RESTRICT scratch_f32,
    enum wukong_rsr_isa                            isa,
    int                                            ith,
    int                                            nth);

// Batched sibling-layer GEMV (e.g. Q+K+V or gate+up sharing input vector v).
void wukong_rsr_gemv_batch_f32(
    int                                            num_mats,
    const struct wukong_rsr_matrix * const *       mats,
    const float *                    GGML_RESTRICT v,
    float * const *                                outs,
    enum wukong_rsr_isa                            isa,
    int                                            ith,
    int                                            nth);

// ============================================================================
// Scalar Reference & Metadata Helpers
// ============================================================================

void wukong_rsr_ref_gemv_i8(
    const int8_t *             W,
    int32_t                    m,
    int32_t                    n,
    const float *              scales,
    enum wukong_rsr_scale_mode scale_mode,
    int32_t                    scale_block_k,
    const float *              v,
    float *                    out);

void wukong_rsr_ref_gemv_ggml(
    const void *   W_ggml,
    enum ggml_type src_type,
    int32_t        m,
    int32_t        n,
    const float *  v,
    float *        out);

int          wukong_rsr_max_k_for_algo(enum wukong_rsr_algo algo);
const char * wukong_rsr_algo_name(enum wukong_rsr_algo algo);
bool         wukong_rsr_isa_supported(enum wukong_rsr_isa isa);

#ifdef __cplusplus
}
#endif
