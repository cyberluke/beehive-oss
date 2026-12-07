#pragma once

// Wukong RSR (Redundant-Subset Reduction / Method of Four Russians) Metadata Layer.
//
// Provides:
//   1. Exact format metadata & scale-compatibility guards for PTQ1_0, TQ1_0,
//      TQ2_0 (ternary {-1,0,+1}*d) and PQ2_0, Q2_0 (4-valued {-1,0,+1,+2}*d).
//      Never silently maps +2 to ternary and never factors per-block FP16
//      scales across qk-block boundaries.
//   2. Canonical pattern extraction with uint16_t pos/neg/two bitmasks (k <= 16)
//      and antipodal p / -p canonical symmetry (restricted to patterns without +2).
//   3. Three benchmarkable metadata encodings with lossless encode/decode:
//        - WUKONG_RSR_ENC_U16_EXPLICIT  (uint16_t indices + explicit group masks)
//        - WUKONG_RSR_ENC_PACKED_U8     (packed uint8_t idx/sign + compact masks)
//        - WUKONG_RSR_ENC_DELTA_VARINT  (4b/8b nibble-varint deltas + bit-sliced masks)
//   4. NUMA-local metadata ownership across multi-node hosts (4 NUMA nodes on
//      Dual Opteron 6328), supporting both per-node contiguous metadata slabs
//      and ggml_topology_bind_tensor_numa_shards_ex uniform-stride binding.

#ifdef __cplusplus
#    define GGML_COMMON_DECL_CPP
#else
#    define GGML_COMMON_DECL_C
#endif
#include "ggml-common.h"
#include "ggml.h"
#include "ggml-topology.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#    include <vector>
#endif

#define WUKONG_RSR_MAX_K_ROWS 16
#define WUKONG_RSR_MAX_K_TILE 256

#ifdef __cplusplus
extern "C" {
#endif

enum wukong_rsr_encoding {
    WUKONG_RSR_ENC_U16_EXPLICIT = 0,
    WUKONG_RSR_ENC_PACKED_U8    = 1,
    WUKONG_RSR_ENC_DELTA_VARINT = 2,
    WUKONG_RSR_ENC_COUNT        = 3,
};

enum wukong_rsr_group_flags {
    WUKONG_RSR_GRP_ANTIPODAL = 1u << 0,
    WUKONG_RSR_GRP_HAS_TWO   = 1u << 1,
};

struct wukong_rsr_type_info {
    enum ggml_type type;
    const char   * name;
    int32_t        qk;
    size_t         block_bytes;
    double         baseline_bpw;
    bool           is_ternary; // true for PTQ1_0, TQ1_0, TQ2_0
    bool           has_plus2;  // true for PQ2_0, Q2_0 ({-1,0,+1,+2})
};

struct wukong_rsr_group_desc {
    uint16_t pos_mask;  // bit r = 1 iff weight[r] == +1
    uint16_t neg_mask;  // bit r = 1 iff weight[r] == -1
    uint16_t two_mask;  // bit r = 1 iff weight[r] == +2 (always 0 when antipodal-flipped)
    uint16_t col_begin; // start offset in tile's column-permutation array
    uint16_t col_count; // number of columns sharing this canonical pattern
    uint8_t  flags;     // wukong_rsr_group_flags
    uint8_t  pad;
};

struct wukong_rsr_tile_stats {
    int32_t  k_rows;
    int32_t  k_tile;
    uint32_t n_groups;
    uint32_t n_nz_cols;
    uint32_t n_zero_cols;
    uint32_t n_antipodal_flips;
    uint32_t n_plus2_cols;
    uint32_t n_plus2_groups;
    uint64_t baseline_nz_ops;    // non-zero weight entries in tile
    uint64_t rsr_reduce_ops;     // n_nz_cols (1 add/sub per non-zero column)
    uint64_t rsr_scatter_ops;    // sum_g popcount(pos|neg|two)
    size_t   bytes_u16_explicit; // metadata bytes (excluding scales)
    size_t   bytes_packed_u8;    // metadata bytes (excluding scales)
    size_t   bytes_delta_varint; // metadata bytes (excluding scales)
    size_t   bytes_scales;       // k_rows * sizeof(ggml_half)
};

struct wukong_rsr_screen_summary {
    enum ggml_type         type;
    enum wukong_rsr_encoding encoding;
    int64_t                nrows;
    int64_t                ncols;
    int32_t                k_rows;
    int32_t                k_tile;
    bool                   antipodal;
    bool                   scale_compatible;
    int32_t                qk;
    int64_t                n_panels;
    int64_t                n_tiles;
    uint64_t               max_theoretical_patterns;
    double                 mean_unique_patterns;
    uint32_t               min_unique_patterns;
    uint32_t               max_unique_patterns;
    double                 mean_group_occupancy;
    double                 zero_col_fraction;
    double                 antipodal_merge_fraction; // (raw_groups - canon_groups) / raw_groups
    double                 aggregate_reuse_ratio;    // baseline_nz_ops / (reduce_ops + scatter_ops)
    double                 dense_op_ratio;           // (k_rows * k_tile) / (reduce_ops + scatter_ops)
    double                 bpw_baseline;
    double                 bpw_meta_only;
    double                 bpw_scales;
    double                 bpw_total;
    double                 bpw_u16_explicit;
    double                 bpw_packed_u8;
    double                 bpw_delta_varint;
    bool                   traffic_exceeds_baseline; // bpw_total > bpw_baseline
    bool                   traffic_exceeds_158;      // bpw_total > 1.5849625
    bool                   arith_savings_negative;   // aggregate_reuse_ratio <= 1.0
    bool                   gemv_net_win;             // scale_compatible && !traffic_exceeds_baseline && aggregate_reuse_ratio > 1.0
    int32_t                gemm_breakeven_m;         // smallest batch M where bpw_total / M < bpw_baseline (-1 if arith_savings_negative)
    double                 preprocess_ms;
    size_t                 peak_temp_bytes;
};

struct wukong_rsr_tile_view {
    int32_t                        k_rows;
    int32_t                        k_tile;
    enum wukong_rsr_encoding       encoding;
    bool                           antipodal;
    bool                           has_plus2;
    uint16_t                       n_groups;
    uint16_t                       n_nz_cols;
    uint16_t                       scales_fp16[WUKONG_RSR_MAX_K_ROWS];
    const uint8_t                * payload;
    size_t                         payload_bytes;
};

struct wukong_rsr_numa_slice_desc {
    int32_t worker_idx;
    int32_t numa_node_id;
    int64_t panel_begin;
    int64_t panel_end;
    int64_t row_begin;
    int64_t row_end;
    size_t  slab_bytes;
    size_t  slab_capacity;
    void  * slab_ptr;
    struct ggml_topology_phys_alloc_info alloc_info;
};

// Format & scale compatibility helpers
const char * wukong_rsr_encoding_name(enum wukong_rsr_encoding enc);
bool         wukong_rsr_type_supported(enum ggml_type type);
bool         wukong_rsr_get_type_info(enum ggml_type type, struct wukong_rsr_type_info * out);
bool         wukong_rsr_is_scale_compatible(enum ggml_type type, int32_t k_tile);
int32_t      wukong_rsr_max_scale_compatible_tile(enum ggml_type type);

// Exact block decoding matching ggml-quants.c bit-for-bit.
// out_codes must hold info.qk signed int8 values in {-1, 0, +1} or {-1, 0, +1, +2}.
bool wukong_rsr_decode_block_codes(
    enum ggml_type type,
    const void   * block_ptr,
    int8_t       * out_codes,
    ggml_half    * out_d);

// Decode an entire row (ncols must be a multiple of info.qk) into codes[ncols] and scales[ncols/qk].
bool wukong_rsr_decode_row_codes(
    enum ggml_type type,
    const void   * row_ptr,
    int64_t        ncols,
    int8_t       * out_codes,
    ggml_half    * out_scales);

// Build explicit groups & permutation from a k_rows x k_tile code matrix (row-major [k_rows][k_tile]).
// Caller provides output arrays:
//   out_groups    : capacity >= k_tile
//   out_perm      : capacity >= k_tile
//   out_sign_neg  : capacity >= k_tile (0 = +1, 1 = -1; may be NULL if !antipodal)
//   out_stats     : optional tile stats (computes byte sizes for all 3 encodings)
bool wukong_rsr_analyze_tile_codes(
    const int8_t                 * codes,
    int32_t                        codes_stride,
    int32_t                        k_rows,
    int32_t                        k_tile,
    bool                           antipodal,
    struct wukong_rsr_group_desc * out_groups,
    uint16_t                     * out_perm,
    uint8_t                      * out_sign_neg,
    uint16_t                     * out_n_groups,
    uint16_t                     * out_n_nz_cols,
    struct wukong_rsr_tile_stats * out_stats);

// Encode a k_rows x k_tile code panel into one of the 3 compact encodings.
// Returns required payload bytes (if out_buf == NULL or out_cap < required, sets *out_bytes and returns false when out_buf != NULL).
bool wukong_rsr_encode_tile(
    const int8_t           * codes,
    int32_t                  codes_stride,
    const ggml_half        * scales_fp16,
    int32_t                  k_rows,
    int32_t                  k_tile,
    enum wukong_rsr_encoding encoding,
    bool                     antipodal,
    uint8_t                * out_buf,
    size_t                   out_cap,
    size_t                 * out_bytes,
    struct wukong_rsr_tile_stats * out_stats);

// Decode a tile blob back into exact row-major codes[k_rows][k_tile] and scales_fp16[k_rows].
bool wukong_rsr_decode_tile(
    const uint8_t * blob,
    size_t          blob_bytes,
    int32_t         k_rows,
    int32_t         k_tile,
    enum wukong_rsr_encoding encoding,
    bool            antipodal,
    int8_t        * out_codes,
    int32_t         out_stride,
    ggml_half     * out_scales_fp16);

// Reference GEMV evaluation directly from an encoded tile blob (for verification).
// Accumulates y[r] += d[r] * sum_c w[r,c] * x[c] for r in [0, k_rows).
bool wukong_rsr_tile_gemv_ref(
    const uint8_t * blob,
    size_t          blob_bytes,
    int32_t         k_rows,
    int32_t         k_tile,
    enum wukong_rsr_encoding encoding,
    bool            antipodal,
    const ggml_half * scales_fp16,
    const float   * x,
    float         * y_accum);

// Bind a uniform-stride panel buffer via ggml_topology_bind_tensor_numa_shards_ex(..., col_align=1, super_tile_rows=k_rows).
bool wukong_rsr_bind_uniform_shards(
    void    * base,
    int64_t   n_panels,
    int32_t   k_rows,
    size_t    panel_bytes);

#ifdef __cplusplus
} // extern "C"

struct wukong_rsr_encoded_matrix {
    ggml_type                type      = GGML_TYPE_COUNT;
    wukong_rsr_encoding      encoding  = WUKONG_RSR_ENC_PACKED_U8;
    int64_t                  nrows     = 0;
    int64_t                  ncols     = 0;
    int32_t                  k_rows    = 0;
    int32_t                  k_tile    = 0;
    int32_t                  qk        = 0;
    bool                     antipodal = true;
    bool                     scale_compatible = false;

    int64_t                  n_panels  = 0;
    int64_t                  n_tiles_k = 0;

    // NUMA-local per-worker slabs (each page-aligned & bound to its worker's NUMA node).
    std::vector<wukong_rsr_numa_slice_desc> slices;

    // Per-tile offsets relative to the owning slice's slab_ptr.
    // Indexed as [panel * n_tiles_k + kt].
    std::vector<uint32_t>  tile_slice_idx;
    std::vector<uint32_t>  tile_offsets;
    std::vector<uint32_t>  tile_sizes;

    // Per-(panel, qk_block) FP16 scales stored in slice-local order or flat [panel][nb_qk][k_rows].
    std::vector<ggml_half> scales_fp16;

    ~wukong_rsr_encoded_matrix();
    wukong_rsr_encoded_matrix() = default;
    wukong_rsr_encoded_matrix(const wukong_rsr_encoded_matrix &) = delete;
    wukong_rsr_encoded_matrix & operator=(const wukong_rsr_encoded_matrix &) = delete;
    wukong_rsr_encoded_matrix(wukong_rsr_encoded_matrix && other) noexcept;
    wukong_rsr_encoded_matrix & operator=(wukong_rsr_encoded_matrix && other) noexcept;

    void clear();

    const uint8_t * tile_ptr(int64_t panel, int64_t kt, size_t * out_bytes = nullptr) const;
    const ggml_half * panel_block_scales(int64_t panel, int64_t qk_blk) const;
};

// Build a NUMA-local RSR-encoded matrix from raw native GGUF tensor bytes.
// If topo_override != nullptr, uses that topology snapshot for planning (e.g. synthetic 4-node Opteron test);
// otherwise uses ggml_topology_get_snapshot().
bool wukong_rsr_build_numa_matrix(
    enum ggml_type                    type,
    const void                      * src_data,
    int64_t                           nrows,
    int64_t                           ncols,
    int32_t                           k_rows,
    int32_t                           k_tile,
    enum wukong_rsr_encoding          encoding,
    bool                              antipodal,
    const ggml_topology_snapshot    * topo_override,
    wukong_rsr_encoded_matrix       * out_matrix,
    wukong_rsr_screen_summary       * out_summary);

// Screen a raw native GGUF tensor without retaining encoded slabs (fast sweep across k & k_tile).
bool wukong_rsr_screen_tensor(
    enum ggml_type              type,
    const void                * src_data,
    int64_t                     nrows,
    int64_t                     ncols,
    int32_t                     k_rows,
    int32_t                     k_tile,
    enum wukong_rsr_encoding    encoding,
    bool                        antipodal,
    wukong_rsr_screen_summary * out_summary);

// Compute full matrix-vector product y = W * x from the NUMA-sharded RSR representation (reference verification).
bool wukong_rsr_matrix_gemv_ref(
    const wukong_rsr_encoded_matrix & mat,
    const float                     * x,
    float                           * y);

#endif // __cplusplus
