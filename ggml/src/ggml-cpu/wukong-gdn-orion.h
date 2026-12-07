#pragma once

// OrionsBelt Gated DeltaNet & Causal Depthwise Conv1D Kernels (Piledriver 128-bit x86)
//
// Ported from alexcasper/OrionsBelt (Apache-2.0) mathematical algorithms to
// Piledriver-native 128-bit x86 SIMD (SSE2 / AVX1 / FMA3 / FMA4 / F16C — zero
// AVX2, zero BMI2, zero AVX512):
//   - Chunkwise WY delta-rule prefill (C = 16, 32, 64) with L1D-aware 16-row
//     state tiling (16 * 128 floats = 8 KiB < 16 KiB Piledriver L1D) and
//     in-register forward substitution (reduced intermediate materialization).
//   - Register-resident fused decay + state update for n=1 decode.
//   - 4-row / 8-channel unrolled FMA3/FMA4 accumulator scheduling.
//   - Causal depthwise Conv1D (k=4) with sliding-window register state and
//     optional fused SiLU activation.
//   - Optional FP16 persistent state (F16C narrow storage, FP32 compute).

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_compute_params;
struct ggml_tensor;

// Parameters for raw-pointer Gated DeltaNet entry points.
struct wukong_gdn_orion_params {
    int64_t S_v;          // Head dimension (e.g., 128)
    int64_t H_k;          // Number of key/query heads (e.g., 16)
    int64_t H_v;          // Number of value heads (e.g., 16 or 32)
    int64_t n_tokens;     // Sequence length per call (1, 16, 64, 128, 512, ...)
    int64_t n_seqs;       // Batch size
    int     chunk_size;   // 0 = auto, or 16 / 32 / 64 (-1 = force token-by-token decode path)
    bool    use_raw_gates;// true = apply sigmoid(beta) and softplus(g + dt_bias) * ssm_a
    bool    inplace;      // true = update state_in in-place; false = read state_in, write state_out
    float   scale;        // 0.0f = default 1.0f / sqrtf((float) S_v)
};

// Recommended scratch size in floats per worker thread for chunkwise WY prefill.
size_t wukong_gdn_orion_scratch_floats(int64_t S_v, int chunk_size);

// ----------------------------------------------------------------------------
// OrionsBelt Primitive Micro-Kernels (Channel-Vectorized 128-bit x86)
// ----------------------------------------------------------------------------

// Inclusive prefix product along the sequence axis:
//   decay[t][c] = prod_{i <= t} a[i][c], layout [seq][channels] row-major.
void wukong_gdn_cumdecay_f32(
        const float * a,
        float *       decay,
        size_t        seq,
        size_t        channels);

// Elementwise gated scan along the sequence axis:
//   state[c] = g[t][c] * state[c] + x[t][c]; s[t][c] = state[c].
void wukong_gdn_gated_scan_f32(
        const float * g,
        const float * x,
        float *       s,
        float *       state,
        size_t        seq,
        size_t        channels);

// Mixed-precision FP16-state gated scan (F16C narrow storage, FP32 accumulate).
void wukong_gdn_gated_scan_f16(
        const float *  g,
        const float *  x,
        float *        s,
        ggml_fp16_t *  state,
        size_t         seq,
        size_t         channels);

// OrionsBelt token-major causal depthwise Conv1D (k=4, optional fused SiLU):
//   in[seq][channels], w[4][channels], out[seq][channels], hist[3][channels].
void wukong_dwconv1d_orion_f32(
        const float * in,
        const float * w,
        float *       out,
        float *       hist,
        size_t        seq,
        size_t        channels,
        bool          fuse_silu);

// ----------------------------------------------------------------------------
// BeeLlama SSM_CONV (k=4) Kernel with Sliding-Window Registers + Optional SiLU
// ----------------------------------------------------------------------------

// Channel-major input layout matching ggml_ssm_conv:
//   src0: [ncs, nr, n_s] where ncs = 3 + n_t, nr = channels (byte strides nb00, nb01, nb02)
//   src1: [4, nr]        (byte stride nb11)
//   dst:  [nr, n_t, n_s] (byte strides nb0, nb1, nb2)
// Processes channels [ir0, ir1).
void wukong_ssm_conv_orion_f32(
        const float * src0,
        size_t        nb00,
        size_t        nb01,
        size_t        nb02,
        const float * src1,
        size_t        nb11,
        float *       dst,
        size_t        nb0,
        size_t        nb1,
        size_t        nb2,
        int64_t       ncs,
        int64_t       nr,
        int64_t       n_t,
        int64_t       n_s,
        int64_t       ir0,
        int64_t       ir1,
        bool          fuse_silu);

// Drop-in GGML tensor wrapper for ggml_ssm_conv.
void wukong_ssm_conv_orion_tensor(
        const struct ggml_compute_params * params,
        struct ggml_tensor *               dst,
        bool                               fuse_silu);

// ----------------------------------------------------------------------------
// Full Gated DeltaNet Kernels (Chunkwise WY Prefill + Register-Resident Decode)
// ----------------------------------------------------------------------------

// Contiguous or strided FP32-state GDN kernel over head-sequence range [ir0, ir1)
// where ir = iv3 * H_v + iv1 in [0, n_seqs * H_v).
// Tensor layouts match ggml_gated_delta_net:
//   q:         [S_v, H_k, n_tokens, n_seqs] with byte strides nbq1, nbq2, nbq3
//   k:         [S_v, H_k, n_tokens, n_seqs] with byte strides nbk1, nbk2, nbk3
//   v:         [S_v, H_v, n_tokens, n_seqs] with byte strides nbv1, nbv2, nbv3
//   g:         [1,   H_v, n_tokens, n_seqs] with byte strides nbg1, nbg2, nbg3
//   beta:      [1,   H_v, n_tokens, n_seqs] with byte strides nbb1, nbb2, nbb3
//   dt_bias:   [H_v] (nullptr if !use_raw_gates)
//   ssm_a:     [H_v] (nullptr if !use_raw_gates)
//   state_in:  [S_v, S_v, H_v, n_cells] (updated in-place if p->inplace)
//   state_out: [S_v, S_v, H_v, n_seqs]  (nullptr if p->inplace)
//   rows:      [n_seqs] int32 cell indices (nullptr => identity iv3)
//   attn_out:  [S_v, H_v, n_tokens, n_seqs] contiguous
//   scratch:   optional caller-supplied scratch buffer (>= wukong_gdn_orion_scratch_floats),
//              or nullptr to use internal thread-local scratch.
void wukong_gdn_orion_f32_strided(
        const struct wukong_gdn_orion_params * p,
        const float *                          q,
        size_t                                 nbq1,
        size_t                                 nbq2,
        size_t                                 nbq3,
        const float *                          k,
        size_t                                 nbk1,
        size_t                                 nbk2,
        size_t                                 nbk3,
        const float *                          v,
        size_t                                 nbv1,
        size_t                                 nbv2,
        size_t                                 nbv3,
        const float *                          g,
        size_t                                 nbg1,
        size_t                                 nbg2,
        size_t                                 nbg3,
        const float *                          beta,
        size_t                                 nbb1,
        size_t                                 nbb2,
        size_t                                 nbb3,
        const float *                          dt_bias,
        const float *                          ssm_a,
        float *                                state_in,
        int64_t                                state_seq_stride_elems,
        float *                                state_out,
        const int32_t *                        rows,
        float *                                attn_out,
        int64_t                                ir0,
        int64_t                                ir1,
        float *                                scratch);

// Convenience contiguous FP32-state entry point (processes all ir in [0, n_seqs * H_v)).
void wukong_gdn_orion_f32(
        const struct wukong_gdn_orion_params * p,
        const float *                          q,
        const float *                          k,
        const float *                          v,
        const float *                          g,
        const float *                          beta,
        const float *                          dt_bias,
        const float *                          ssm_a,
        float *                                state_in,
        float *                                state_out,
        const int32_t *                        rows,
        float *                                attn_out,
        float *                                scratch);

// Mixed-precision FP16 persistent state variant (F16C narrow storage, FP32 compute).
// All math, chunkwise WY projections, and accumulators remain FP32; state_in/state_out
// are stored as IEEE 754 binary16 (ggml_fp16_t), halving persistent GDN state memory.
void wukong_gdn_orion_f16_state(
        const struct wukong_gdn_orion_params * p,
        const float *                          q,
        const float *                          k,
        const float *                          v,
        const float *                          g,
        const float *                          beta,
        const float *                          dt_bias,
        const float *                          ssm_a,
        ggml_fp16_t *                          state_in,
        ggml_fp16_t *                          state_out,
        const int32_t *                        rows,
        float *                                attn_out,
        int64_t                                ir0,
        int64_t                                ir1,
        float *                                scratch);

// Drop-in GGML op entry point for ggml_compute_forward_gated_delta_net_one_chunk.
// Supports K=1, !kda, !replay with chunkwise WY prefill and register-resident decode.
// Returns true if handled; false if caller should fall back (e.g., kda, K>1, replay).
bool wukong_gdn_orion_compute_one_chunk(
        const struct ggml_compute_params * params,
        struct ggml_tensor *               dst,
        int64_t                            ir0,
        int64_t                            ir1,
        int                                chunk_size_override);

#ifdef __cplusplus
}
#endif
