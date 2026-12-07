#pragma once

// Wukong Geometrically Compressed Gated DeltaNet (GDN) CPU Kernels.
//
// Implements arXiv:2612.02307 ("Compressing Gated DeltaNet States with a Shared
// Value Basis and an Adaptive Residual") directly in factored coordinates:
//
//   S_hat = C * E^T + B * U^T,   E^T E = I_c,  U^T U = I_r,  E^T U = 0
//
// where:
//   - E [d_v x c] is the calibrated value basis shared across requests & layer groups
//   - C [d_k x c] are the shared-basis coefficients (FP32, FP16, or symmetric INT8)
//   - U [d_v x r] is the request/head-adaptive orthonormal residual basis
//   - B [d_k x r] are the adaptive-residual coefficients (FP32, FP16, or symmetric INT8)
//
// All updates and readouts execute directly in rank-(c, r) coordinates without
// ever materializing the dense d_k x d_v state matrix S.
//
// SIMD policy: strictly 128-bit x86 (SSE2/SSE4.1/AVX1/FMA3/FMA4/F16C) + scalar
// fallback. ZERO AVX2 / 256-bit integer / AVX-512 instructions are emitted.

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUKONG_GDN_COMP_MAX_RANK 128

enum wukong_gdn_update_mode {
    WUKONG_GDN_UPDATE_PLANE      = 0, // Default: O((d_k + d_v) r) single Givens plane rotation
    WUKONG_GDN_UPDATE_SPECTRAL   = 1, // Exact Frobenius-optimal FP64 Jacobi + Householder truncation
    WUKONG_GDN_UPDATE_FIXED_ONLY = 2, // Shared core (E, C) only, r = 0 (reads current out-of-span innovation)
};

enum wukong_gdn_coeff_fmt {
    WUKONG_GDN_COEFF_FP32            = 0, // C: FP32, B: FP32
    WUKONG_GDN_COEFF_FP16            = 1, // C: FP16 (F16C), B: FP16 (F16C)
    WUKONG_GDN_COEFF_INT8            = 2, // C: INT8+FP32 scale, B: INT8+FP32 scale
    WUKONG_GDN_COEFF_MIXED_FP16_INT8 = 3, // C: FP16 (F16C), B: INT8+FP32 scale
    WUKONG_GDN_COEFF_MIXED_INT8_FP16 = 4, // C: INT8+FP32 scale, B: FP16 (F16C)
};

enum wukong_gdn_comp_flags {
    WUKONG_GDN_FLAG_NONE                 = 0u,
    WUKONG_GDN_FLAG_U_FP16               = 1u << 0, // Store adaptive basis U in FP16 (default FP32)
    WUKONG_GDN_FLAG_CONFLICT_FREE_STRIDE = 1u << 1, // Pad head stride for Piledriver 0x100 L1D bank avoidance
};

struct wukong_gdn_comp_config {
    int32_t                     d_k;
    int32_t                     d_v;
    int32_t                     rank_shared; // c (e.g. 13, 16, 32, 48, 64)
    int32_t                     rank_res;    // r (e.g. 0, 4, 8, 16)
    enum wukong_gdn_update_mode update_mode;
    enum wukong_gdn_coeff_fmt   coeff_fmt;
    uint32_t                    flags;
};

struct wukong_gdn_comp_head_layout {
    size_t c_off;
    size_t c_bytes;
    size_t c_col_stride_bytes;
    size_t c_scales_off;
    size_t c_scales_bytes;

    size_t b_off;
    size_t b_bytes;
    size_t b_col_stride_bytes;
    size_t b_scales_off;
    size_t b_scales_bytes;

    size_t u_off;
    size_t u_bytes;
    size_t u_col_stride_bytes;

    size_t logical_bytes; // Exact packed tensor + scale bytes (without alignment padding)
    size_t total_bytes;   // Aligned/padded head stride in bytes (>= logical_bytes)
};

struct wukong_gdn_comp_stats {
    uint64_t steps;
    uint64_t omitted_innovations;
    uint64_t spectral_repairs;
    double   max_u_orth_err;
    double   max_eu_overlap;
};

// Validates config and computes column-major per-head memory layout.
// Returns true if config is valid.
bool wukong_gdn_comp_compute_head_layout(
        const struct wukong_gdn_comp_config      * cfg,
        struct wukong_gdn_comp_head_layout       * out_layout);

// Returns minimum number of floats required in per-worker `scratch` passed to wukong_gdn_comp_step_head.
size_t wukong_gdn_comp_scratch_floats(const struct wukong_gdn_comp_config * cfg);

// Initializes one head buffer to zero state (C=0, B=0, scales=1, U orthonormal in complement of E).
// `E` is column-major [rank_shared][E_col_stride_floats], with E_col_stride_floats >= d_v.
bool wukong_gdn_comp_init_head(
        const struct wukong_gdn_comp_config      * cfg,
        const struct wukong_gdn_comp_head_layout * layout,
        void                                     * head_buf,
        const float                              * E,
        int32_t                                    E_col_stride_floats);

// Packs FP32 column-major factors (C [c x d_k], B [r x d_k], U [r x d_v]) into `head_buf`.
// Any of C_fp32/B_fp32/U_fp32 may be NULL if the corresponding rank is 0.
bool wukong_gdn_comp_pack_head(
        const struct wukong_gdn_comp_config      * cfg,
        const struct wukong_gdn_comp_head_layout * layout,
        void                                     * head_buf,
        const float                              * C_fp32,
        int32_t                                    C_col_stride_floats,
        const float                              * B_fp32,
        int32_t                                    B_col_stride_floats,
        const float                              * U_fp32,
        int32_t                                    U_col_stride_floats);

// Unpacks `head_buf` into FP32 column-major factors (C, B, U).
bool wukong_gdn_comp_unpack_head(
        const struct wukong_gdn_comp_config      * cfg,
        const struct wukong_gdn_comp_head_layout * layout,
        const void                               * head_buf,
        float                                    * C_fp32,
        int32_t                                    C_col_stride_floats,
        float                                    * B_fp32,
        int32_t                                    B_col_stride_floats,
        float                                    * U_fp32,
        int32_t                                    U_col_stride_floats);

// Reconstructs dense S_hat = C*E^T + B*U^T for verification or fallback.
// If dst_is_dv_by_dk is true, writes ops.cpp transposed layout dst[j * d_k + i] = S[i][j].
// Otherwise writes row-major S[i * d_v + j].
bool wukong_gdn_comp_reconstruct_dense(
        const struct wukong_gdn_comp_config      * cfg,
        const struct wukong_gdn_comp_head_layout * layout,
        const void                               * head_buf,
        const float                              * E,
        int32_t                                    E_col_stride_floats,
        float                                    * dst_s,
        bool                                       dst_is_dv_by_dk);

// Single-step direct-factored GDN update + readout for one head:
//   S^+ = alpha * S_hat + beta * k * (v - alpha * S_hat^T k)^T
//   y_out = ((S^+)^T q) * out_scale
// Updates `head_buf` in-place directly in factored coordinates.
// `scratch` must contain at least wukong_gdn_comp_scratch_floats(cfg) floats (16-byte aligned preferred).
void wukong_gdn_comp_step_head(
        const struct wukong_gdn_comp_config      * cfg,
        const struct wukong_gdn_comp_head_layout * layout,
        void                                     * head_buf,
        const float                              * E,
        int32_t                                    E_col_stride_floats,
        const float                              * q,
        const float                              * k,
        const float                              * v,
        float                                      alpha,
        float                                      beta,
        float                                      out_scale,
        float                                    * y_out,
        float                                    * scratch,
        struct wukong_gdn_comp_stats             * stats);

// Multi-head / multi-sequence / multi-token worker slice runner (ir in [ir0, ir1), ir = seq * n_heads_v + head_v).
// `state_base` points to [n_seqs][n_heads_v] head buffers spaced by `head_stride_bytes` (>= layout->total_bytes)
// and `seq_stride_bytes` (>= n_heads_v * head_stride_bytes).
// `E_layer_base` points to [n_heads_v] shared basis matrices spaced by `E_head_stride_floats`.
// `g_ptr` stores log-decay values (alpha = expf(g)); `beta_ptr` stores write gates.
// If `raw_gates` is true, applies beta = sigmoid(beta_raw) and g = softplus(g_raw + dt_bias[h]) * ssm_a[h].
void wukong_gdn_comp_forward_slice(
        const struct wukong_gdn_comp_config      * cfg,
        const struct wukong_gdn_comp_head_layout * layout,
        void                                     * state_base,
        size_t                                     seq_stride_bytes,
        size_t                                     head_stride_bytes,
        const float                              * E_layer_base,
        int32_t                                    E_col_stride_floats,
        size_t                                     E_head_stride_floats,
        const float                              * q_base,
        size_t                                     q_tok_stride,
        size_t                                     q_head_stride,
        size_t                                     q_seq_stride,
        const float                              * k_base,
        size_t                                     k_tok_stride,
        size_t                                     k_head_stride,
        size_t                                     k_seq_stride,
        const float                              * v_base,
        size_t                                     v_tok_stride,
        size_t                                     v_head_stride,
        size_t                                     v_seq_stride,
        const float                              * g_base,
        size_t                                     g_tok_stride,
        size_t                                     g_head_stride,
        size_t                                     g_seq_stride,
        const float                              * beta_base,
        size_t                                     beta_tok_stride,
        size_t                                     beta_head_stride,
        size_t                                     beta_seq_stride,
        bool                                       raw_gates,
        const float                              * dt_bias,
        const float                              * ssm_a,
        float                                    * y_base,
        size_t                                     y_tok_stride,
        size_t                                     y_head_stride,
        size_t                                     y_seq_stride,
        int64_t                                    n_heads_q,
        int64_t                                    n_heads_k,
        int64_t                                    n_heads_v,
        int64_t                                    n_tokens,
        int64_t                                    ir0,
        int64_t                                    ir1,
        float                                      out_scale,
        float                                    * scratch,
        struct wukong_gdn_comp_stats             * stats);

// Exact FP32 dense GDN step matching ops.cpp transposed layout s_transposed[j * d_k + i] = S[i][j].
// Used for parity testing and latency baseline comparisons.
void wukong_gdn_comp_dense_step_ref(
        int32_t       d_k,
        int32_t       d_v,
        float       * s_transposed,
        const float * q,
        const float * k,
        const float * v,
        float         alpha,
        float         beta,
        float         out_scale,
        float       * y_out);

// Binds multi-head recurrent state memory across NUMA nodes by head ownership.
bool wukong_gdn_comp_bind_numa_heads(
        void    * state_base,
        int64_t   n_rows,
        size_t    row_bytes,
        int64_t   n_heads_v,
        size_t    head_bytes);

// Human-readable name of the compiled 128-bit SIMD path (never AVX2).
const char * wukong_gdn_comp_active_isa_name(void);

#ifdef __cplusplus
}
#endif
