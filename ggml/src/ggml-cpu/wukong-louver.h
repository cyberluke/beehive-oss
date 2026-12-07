#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

// ============================================================================
// Wukong Louver: CPU-Native 128-bit Geometric Sparse Attention Index
//
// Inspired by UIC-InDeXLab/Louver (MIT), adapted for BeeLlama / Piledriver
// (bdver2: 128-bit AVX1 + FMA3/FMA4 + F16C + SSE4.1, NO AVX2/BMI2/AVX512/VNNI)
// and composed directly with KVarN4 rotated KV records.
//
// Key guarantees:
//   1. Provable zero false negatives vs exact <q, k_quant> >= tau AND vs
//      unquantized <q, k_true> >= tau via conservative quantization margin
//      eps_q * ||q||_2 + IEEE-754 rounding guard.
//   2. Pure 128-bit XMM SIMD layout: contiguous cluster summaries (ball centroid
//      + radius AND axis-aligned bounding box mid + half-extent) aligned to 16B.
//   3. Orthogonal Hadamard composition: <H_D q, H_D k> = <q, k> allows bounds
//      and pruning directly in the rotated KVarN4 domain.
// ============================================================================

constexpr uint32_t WUKONG_LOUVER_MAX_DIM = 512;
constexpr uint32_t WUKONG_LOUVER_MAX_GQA = 16;
constexpr uint32_t WUKONG_LOUVER_N_SUB   = 4;

enum wukong_louver_bound_mode {
    WUKONG_LOUVER_BOUND_BALL     = 0, // Cauchy-Schwarz enclosing ball: <q, c> + ||q||*(r + eps_q)
    WUKONG_LOUVER_BOUND_BOX      = 1, // Holder axis-aligned box: <q, m> + <|q|, h> + ||q||*eps_q
    WUKONG_LOUVER_BOUND_BALL_BOX = 2, // Two-stage filter: min(U_ball, U_box) (ball first, box on pass)
};

enum wukong_louver_thresh_mode {
    WUKONG_LOUVER_THRESH_EXPLICIT    = 0, // Caller-supplied tau (range search / exact recall mode)
    WUKONG_LOUVER_THRESH_RUNNING_MAX = 1, // tau = m_lb - logit_drop / scale (dynamic running max)
    WUKONG_LOUVER_THRESH_SAMPLE_MAX  = 2, // tau = max(strided sample, max centroid) - logit_drop / scale
    WUKONG_LOUVER_THRESH_TOP_P_BUDGET= 3, // Adaptive logit_drop controller targeting scan budget
};

enum wukong_louver_key_format {
    WUKONG_LOUVER_FMT_F32    = 0,
    WUKONG_LOUVER_FMT_F16    = 1,
    WUKONG_LOUVER_FMT_Q8_0   = 2,
    WUKONG_LOUVER_FMT_Q4_0   = 3,
    WUKONG_LOUVER_FMT_KVARN4 = 4, // 128-token rotated KVarN4 records (4-bit K/V)
};

struct wukong_louver_config {
    uint32_t block_size     = 32;   // Leaf cluster size B in {16, 32, 64}
    uint32_t super_fanout   = 4;    // Level-1 super-cluster fanout (4 * 32 = 128 KVarN record)
    uint32_t head_dim       = 128;  // Head dimension D in {64, 128, 256, 512}
    uint32_t n_head_kv      = 1;    // Number of KV heads
    uint32_t crossover_n_kv = 1024; // Dynamic dense fallback below this n_kv
    wukong_louver_bound_mode bound_mode = WUKONG_LOUVER_BOUND_BALL_BOX;
    bool rotated_domain     = false;// True when keys/bounds live in H_D rotated domain
    bool store_box_bounds   = true; // Store [mid, half] AABB alongside [centroid, radius]
    bool pin_sink_block     = false;// Always attend first sink_tokens (e.g. 128)
    uint32_t sink_tokens    = 0;
};

struct wukong_louver_thresh_config {
    wukong_louver_thresh_mode mode = WUKONG_LOUVER_THRESH_RUNNING_MAX;
    float explicit_tau     = 0.0f;  // Used when mode == EXPLICIT
    float logit_drop       = 9.21f; // exp(-9.21) ~= 1e-4 drop below max logit
    float min_logit_drop   = 5.5f;  // Lower clamp for TOP_P_BUDGET
    float max_logit_drop   = 12.0f; // Upper clamp for TOP_P_BUDGET
    float target_scan_frac = 0.20f; // Desired leaf scan fraction for TOP_P_BUDGET
    uint32_t sample_stride = 64;    // Stride for SAMPLE_MAX pilot
};

struct wukong_louver_search_stats {
    uint32_t super_total         = 0;
    uint32_t super_passed        = 0;
    uint32_t leaf_total          = 0;
    uint32_t leaf_passed         = 0;
    uint32_t candidates_scanned  = 0;
    uint32_t survivors_passed    = 0;
    uint32_t total_tokens        = 0;
    float    tau_used            = 0.0f;
    float    q_norm              = 0.0f;
    bool     used_dense_fallback = false;
    double   scan_fraction() const {
        return total_tokens > 0 ? double(candidates_scanned) / double(total_tokens) : 0.0;
    }
};

// Separate 3-part error accounting required by Louver + KVarN4 composition:
//   (a) candidate search vs threshold tau (zero false negatives)
//   (b) pruning approximation vs dense softmax (on same quantized keys)
//   (c) KV quantization error (dense quantized vs dense FP32 oracle)
struct wukong_louver_eval_metrics {
    // (a) Candidate search vs threshold tau
    uint32_t gt_above_tau_quant   = 0;
    uint32_t fn_vs_quant          = 0; // MUST be 0
    double   recall_vs_quant      = 1.0;
    uint32_t gt_above_tau_true    = 0;
    uint32_t fn_vs_true           = 0; // MUST be 0 when eps_q inflation is active
    double   recall_vs_true       = 1.0;
    double   scan_fraction        = 0.0;

    // (b) Pruning approximation vs dense quantized softmax
    double   prune_l1_err         = 0.0;
    double   prune_max_abs_err    = 0.0;
    double   prune_cosine_sim     = 1.0;
    double   prune_attn_mass_kept = 1.0;

    // (c) KV quantization error (dense quantized vs dense FP32 oracle)
    double   quant_l1_err         = 0.0;
    double   quant_max_abs_err    = 0.0;
    double   quant_cosine_sim     = 1.0;

    // End-to-end (sparse quantized vs dense FP32 oracle)
    double   e2e_l1_err           = 0.0;
    double   e2e_max_abs_err      = 0.0;
    double   e2e_cosine_sim       = 1.0;
};

// 16-byte aligned buffer wrapper for 128-bit SIMD loads/stores
struct wukong_louver_aligned_f32 {
    std::vector<float> storage;
    size_t offset = 0; // element offset so data() is 16-byte aligned

    wukong_louver_aligned_f32() = default;
    wukong_louver_aligned_f32(wukong_louver_aligned_f32 &&) noexcept = default;
    wukong_louver_aligned_f32 & operator=(wukong_louver_aligned_f32 &&) noexcept = default;
    wukong_louver_aligned_f32(const wukong_louver_aligned_f32 & other) {
        *this = other;
    }
    wukong_louver_aligned_f32 & operator=(const wukong_louver_aligned_f32 & other) {
        if (this != &other) {
            resize_zero(other.logical_size);
            if (other.logical_size > 0) {
                std::memcpy(data(), other.data(), other.logical_size * sizeof(float));
            }
        }
        return *this;
    }

    void resize_zero(size_t count);
    void clear();
    size_t size() const { return logical_size; }
    bool empty() const { return logical_size == 0; }
    float * data() { return storage.empty() ? nullptr : storage.data() + offset; }
    const float * data() const { return storage.empty() ? nullptr : storage.data() + offset; }
    float & operator[](size_t i) { return data()[i]; }
    const float & operator[](size_t i) const { return data()[i]; }

private:
    size_t logical_size = 0;
};

// Per-KV-head Louver geometric index (contiguous cluster blocks B = 16, 32, 64)
struct wukong_louver_head_index {
    uint32_t n_tokens   = 0;
    uint32_t n_clusters = 0;
    uint32_t n_super    = 0;

    // Level 0 (leaf clusters of up to B contiguous tokens)
    wukong_louver_aligned_f32 leaf_centroids; // [n_clusters * D]
    wukong_louver_aligned_f32 leaf_radii;     // [n_clusters] (includes FP rounding guard)
    wukong_louver_aligned_f32 leaf_sub_radii; // [n_clusters * WUKONG_LOUVER_N_SUB] (4-subspace radii)
    wukong_louver_aligned_f32 leaf_eps_q;     // [n_clusters] (max ||k_true - k_quant||_2)
    wukong_louver_aligned_f32 leaf_box_mid;   // [n_clusters * D]
    wukong_louver_aligned_f32 leaf_box_half;  // [n_clusters * D] (includes FP rounding guard)
    std::vector<uint32_t>     leaf_start;     // [n_clusters]
    std::vector<uint16_t>     leaf_count;     // [n_clusters] (0 => evicted/empty)
    std::vector<int32_t>      leaf_min_pos;   // [n_clusters]
    std::vector<int32_t>      leaf_max_pos;   // [n_clusters]
    std::vector<uint8_t>      leaf_dirty;     // [n_clusters]

    // Level 1 (super-clusters of up to super_fanout leaf clusters)
    wukong_louver_aligned_f32 super_centroids; // [n_super * D]
    wukong_louver_aligned_f32 super_radii;     // [n_super]
    wukong_louver_aligned_f32 super_sub_radii; // [n_super * WUKONG_LOUVER_N_SUB]
    wukong_louver_aligned_f32 super_eps_q;     // [n_super]
    wukong_louver_aligned_f32 super_box_mid;   // [n_super * D]
    wukong_louver_aligned_f32 super_box_half;  // [n_super * D]
    std::vector<uint16_t>     super_valid;     // [n_super]
    std::vector<uint8_t>      super_dirty;     // [n_super]

    // Incremental append / rollback metadata
    std::vector<int32_t>      token_pos;       // [n_tokens] (-1 if evicted)
    std::vector<uint8_t>      token_valid;     // [n_tokens] (1 if live, 0 if evicted)

    void clear();
    size_t memory_bytes() const;
};

struct wukong_louver_index {
    wukong_louver_config config;
    std::vector<wukong_louver_head_index> heads; // [n_head_kv]

    // Adaptive state for TOP_P_BUDGET threshold controller (per KV head)
    std::vector<float> adaptive_logit_drop;

    void init(const wukong_louver_config & cfg);
    void clear();
    size_t memory_bytes() const;
    bool valid() const;
};

// ============================================================================
// Pure 128-bit Hadamard & Quantization Error Bound Helpers
// ============================================================================

// Pure 128-bit normalized Walsh-Hadamard transform for D in {64, 128, 256, 512}.
// Orthogonal: <H_D q, H_D k> == <q, k>. Safe for src == dst.
void wukong_louver_hadamard_f32(float * dst, const float * src, int head_dim);

// Pure 128-bit vector norm & dot primitives (exposed for tests and callers).
float wukong_louver_dot_f32(const float * a, const float * b, int dim);
float wukong_louver_norm2_f32(const float * a, int dim);
void  wukong_louver_abs_f32(float * dst, const float * src, int dim);

// Conservative analytical quantization error bounds ||k_true - k_quant||_2
float wukong_louver_quant_eps_f16(const ggml_fp16_t * k_f16, int dim);
float wukong_louver_quant_eps_q8_0(const void * k_q8_0, int dim);
float wukong_louver_quant_eps_q4_0(const void * k_q4_0, int dim);

// Conservative quantization bound for a KVarN4 record group (128 tokens, 1 slice
// of record_dim). Returns per-token upper bound on ||k_true_rot - k_quant_rot||_2
// into out_eps_per_tok[0..127] (or maximum across cluster).
float wukong_louver_quant_eps_kvarn_record(
        const uint8_t * record,
        int record_dim,
        int bits,
        int n_slices);

// ============================================================================
// Index Construction & Incremental Maintenance
// ============================================================================

void wukong_louver_build_head_f32(
        wukong_louver_index & index,
        uint32_t kv_head,
        const float * keys,         // [n_tokens * D] (already rotated if config.rotated_domain)
        uint32_t n_tokens,
        const int32_t * positions = nullptr,
        const float * eps_q_per_token = nullptr);

void wukong_louver_build_head_f16(
        wukong_louver_index & index,
        uint32_t kv_head,
        const ggml_fp16_t * keys,   // [n_tokens * D]
        uint32_t n_tokens,
        const int32_t * positions = nullptr,
        const float * exact_f32_keys = nullptr); // optional for exact eps_q measurement

void wukong_louver_build_head_q8_0(
        wukong_louver_index & index,
        uint32_t kv_head,
        const void * keys_q8_0,     // [n_tokens] rows of block_q8_0
        size_t row_stride_bytes,
        uint32_t n_tokens,
        const int32_t * positions = nullptr,
        const float * exact_f32_keys = nullptr);

void wukong_louver_build_head_q4_0(
        wukong_louver_index & index,
        uint32_t kv_head,
        const void * keys_q4_0,     // [n_tokens] rows of block_q4_0
        size_t row_stride_bytes,
        uint32_t n_tokens,
        const int32_t * positions = nullptr,
        const float * exact_f32_keys = nullptr);

// Build from KVarN4 records (128 tokens/record, head_slices in {1, 2, 4}).
// Records live in the rotated Hadamard domain.
void wukong_louver_build_head_kvarn(
        wukong_louver_index & index,
        uint32_t kv_head,
        const uint8_t * const * slice_records, // [n_slices] base ptrs for this kv_head
        size_t group_stride_bytes,
        int record_dim,
        int bits,
        int n_slices,
        uint32_t n_tokens,                     // must be <= n_groups * 128
        const ggml_fp16_t * tail_f16_rot = nullptr, // optional trailing F16 rotated keys
        uint32_t n_tail_tokens = 0,
        const int32_t * positions = nullptr,
        const float * exact_rot_f32_keys = nullptr);

// Incremental append of m new tokens (F32 keys in index domain) to kv_head.
void wukong_louver_append_head_f32(
        wukong_louver_index & index,
        uint32_t kv_head,
        const float * new_keys,
        uint32_t m_tokens,
        const int32_t * new_positions = nullptr,
        const float * eps_q_per_token = nullptr);

// Incremental append of one sealed 128-token KVarN record group across n_slices.
void wukong_louver_append_head_kvarn_group(
        wukong_louver_index & index,
        uint32_t kv_head,
        const uint8_t * const * slice_group_records, // [n_slices] pointers to this group's record
        int record_dim,
        int bits,
        int n_slices,
        uint32_t valid_tokens_in_group,              // typically 128
        const int32_t * positions = nullptr,
        const float * exact_rot_f32_group = nullptr);

// Suffix rollback: discard tokens [new_n_tokens .. old_n_tokens) and mark/recompute boundary cluster.
void wukong_louver_rollback_head_f32(
        wukong_louver_index & index,
        uint32_t kv_head,
        uint32_t new_n_tokens,
        const float * surviving_keys_f32 = nullptr);

// Mark tokens matching predicate (or [p0, p1)) evicted, updating super/leaf validity & dirty flags.
void wukong_louver_evict_pos_range(
        wukong_louver_index & index,
        uint32_t kv_head,
        int32_t p0,
        int32_t p1);

// Mark clusters overlapping [p0, p1) dirty (e.g. after RoPE seq_add shift).
void wukong_louver_mark_pos_dirty(
        wukong_louver_index & index,
        uint32_t kv_head,
        int32_t p0,
        int32_t p1);

// Recompute all dirty leaf and super-cluster summaries from live F32 keys.
void wukong_louver_recompute_dirty_f32(
        wukong_louver_index & index,
        uint32_t kv_head,
        const float * keys_f32);

// Rebuild super-cluster summaries from current leaf clusters for kv_head.
void wukong_louver_rebuild_super(wukong_louver_index & index, uint32_t kv_head);

// ============================================================================
// Threshold Calibration, Range Search & Sparse Attention Kernels
// ============================================================================

// Calibrate threshold tau for a single query head q[D].
// Uses sink/tail/max-centroid lower bound so running-max tau never drops
// keys within logit_drop of the true maximum logit (when pin/max-centroid is valid).
float wukong_louver_calibrate_threshold(
        const wukong_louver_index & index,
        uint32_t kv_head,
        const float * q,
        float scale,
        const wukong_louver_thresh_config & tcfg,
        const float * sample_keys_f32 = nullptr,
        uint32_t n_sample_stride_keys = 0);

// Search index for kv_head against query q[D] and threshold tau.
// Populates contiguous surviving candidate token indices in out_candidates[0..out_count-1].
// If exact_scores != nullptr and keys_f32 != nullptr, performs exact filter and returns
// passing indices with <q, k_quant> >= tau - ||q|| * eps_q_inflated.
void wukong_louver_search_candidates(
        const wukong_louver_index & index,
        uint32_t kv_head,
        const float * q,
        float tau,
        bool inflate_eps_q,
        std::vector<uint32_t> & out_candidates,
        wukong_louver_search_stats * out_stats = nullptr);

// Exact filter + online softmax attention over F32 keys/values (single or GQA group).
// q: [gqa * D], keys/values: [n_kv * D] (or strided by row_stride_bytes), out: [gqa * D].
// Note: if index.config.rotated_domain is true, q MUST already be Hadamard-rotated (or use _kvarn).
void wukong_louver_attend_f32(
        wukong_louver_index & index,
        uint32_t kv_head,
        const float * q,
        uint32_t gqa,
        float scale,
        const wukong_louver_thresh_config & tcfg,
        const float * keys_f32,
        const float * values_f32,
        float * out_f32,
        const uint8_t * token_active_mask = nullptr, // optional [n_tokens] per-sequence visibility
        wukong_louver_search_stats * out_stats = nullptr);

void wukong_louver_attend_f16(
        wukong_louver_index & index,
        uint32_t kv_head,
        const float * q,
        uint32_t gqa,
        float scale,
        const wukong_louver_thresh_config & tcfg,
        const ggml_fp16_t * keys_f16,
        const ggml_fp16_t * values_f16,
        float * out_f32,
        const uint8_t * token_active_mask = nullptr,
        wukong_louver_search_stats * out_stats = nullptr);

void wukong_louver_attend_q8_0(
        wukong_louver_index & index,
        uint32_t kv_head,
        const float * q,
        uint32_t gqa,
        float scale,
        const wukong_louver_thresh_config & tcfg,
        const void * keys_q8_0,
        const void * values_q8_0,
        size_t k_stride_bytes,
        size_t v_stride_bytes,
        float * out_f32,
        const uint8_t * token_active_mask = nullptr,
        wukong_louver_search_stats * out_stats = nullptr);

void wukong_louver_attend_q4_0(
        wukong_louver_index & index,
        uint32_t kv_head,
        const float * q,
        uint32_t gqa,
        float scale,
        const wukong_louver_thresh_config & tcfg,
        const void * keys_q4_0,
        const void * values_q4_0,
        size_t k_stride_bytes,
        size_t v_stride_bytes,
        float * out_f32,
        const uint8_t * token_active_mask = nullptr,
        wukong_louver_search_stats * out_stats = nullptr);

// KVarN4 + Louver composed attention:
//   1. Rotates q -> q_rot = H_D(q) once per GQA head.
//   2. Prunes 128-token KVarN4 records via Level-1 super-clusters and B-token
//      Level-0 leaf clusters in rotated domain (with eps_q bound inflation).
//   3. Evaluates exact rotated QK and accumulates rotated V ONLY for survivors.
//   4. Applies inverse H_D once at output.
void wukong_louver_attend_kvarn(
        wukong_louver_index & index,
        uint32_t kv_head,
        const float * q_unrot,
        uint32_t gqa,
        float scale,
        const wukong_louver_thresh_config & tcfg,
        const uint8_t * const * k_slice_records,
        const uint8_t * const * v_slice_records,
        size_t k_group_stride_bytes,
        size_t v_group_stride_bytes,
        int record_dim,
        int k_bits,
        int v_bits,
        int n_slices,
        uint32_t n_record_tokens,
        const ggml_fp16_t * k_tail_f16_rot,
        const ggml_fp16_t * v_tail_f16_rot,
        uint32_t n_tail_tokens,
        float * out_unrot,
        const uint8_t * token_active_mask = nullptr,
        wukong_louver_search_stats * out_stats = nullptr);

// Dense 128-bit reference/baseline attention kernels (same SIMD width for fair crossover)
void wukong_louver_dense_attend_f32(
        const float * q, uint32_t gqa, int dim, float scale,
        const float * keys_f32, const float * values_f32, uint32_t n_tokens,
        float * out_f32);

void wukong_louver_dense_attend_f16(
        const float * q, uint32_t gqa, int dim, float scale,
        const ggml_fp16_t * keys_f16, const ggml_fp16_t * values_f16, uint32_t n_tokens,
        float * out_f32);

void wukong_louver_dense_attend_q8_0(
        const float * q, uint32_t gqa, int dim, float scale,
        const void * keys_q8_0, const void * values_q8_0,
        size_t k_stride_bytes, size_t v_stride_bytes, uint32_t n_tokens,
        float * out_f32);

void wukong_louver_dense_attend_q4_0(
        const float * q, uint32_t gqa, int dim, float scale,
        const void * keys_q4_0, const void * values_q4_0,
        size_t k_stride_bytes, size_t v_stride_bytes, uint32_t n_tokens,
        float * out_f32);

void wukong_louver_dense_attend_kvarn(
        const float * q_unrot, uint32_t gqa, int head_dim, float scale,
        const uint8_t * const * k_slice_records,
        const uint8_t * const * v_slice_records,
        size_t k_group_stride_bytes, size_t v_group_stride_bytes,
        int record_dim, int k_bits, int v_bits, int n_slices,
        uint32_t n_record_tokens,
        const ggml_fp16_t * k_tail_f16_rot,
        const ggml_fp16_t * v_tail_f16_rot,
        uint32_t n_tail_tokens,
        float * out_unrot);

// Separate 3-part error audit:
//   (a) Candidate search recall vs threshold tau
//   (b) Pruning approximation error vs dense quantized softmax
//   (c) KV quantization error (dense quantized vs dense FP32 oracle)
wukong_louver_eval_metrics wukong_louver_audit_errors(
        const wukong_louver_index & index,
        uint32_t kv_head,
        const float * q,                // [D] in index domain
        float scale,
        float tau,
        bool inflate_eps_q,
        const float * keys_quant_f32,   // [n_tokens * D] dequantized keys in index domain
        const float * values_quant_f32, // [n_tokens * D] dequantized values in index domain
        const float * keys_true_f32,    // [n_tokens * D] unquantized keys in index domain
        const float * values_true_f32); // [n_tokens * D] unquantized values in index domain

// Serialization helpers for checkpoint save/restore
bool wukong_louver_serialize_index(const wukong_louver_index & index, std::vector<uint8_t> & out_bytes);
bool wukong_louver_deserialize_index(const uint8_t * data, size_t size, wukong_louver_index & out_index);

// Runtime opt-in dispatch for ggml flash_attn_ext (BEEHIVE_LOUVER=1)
struct ggml_compute_params;
struct ggml_tensor;
bool wukong_louver_env_enabled();
bool wukong_louver_ops_try_attend_f16(const struct ggml_compute_params * params, struct ggml_tensor * dst);
