#pragma once

// Gated DeltaNet (GDN) Shared Value Basis Calibration, Endpoint Fit,
// and Compressed State Checkpoint/Rollback Store (arXiv:2612.02307).
//
// Lives in libllama (src/) and depends only on ggml public APIs + standard C++
// so it links cleanly in both static and GGML_BACKEND_DL=ON builds.

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <vector>

struct llama_gdn_basis_params {
    int32_t n_layers    = 18;  // Number of recurrent GDN layers (e.g. 18 on Bonsai-2 2B, 24 on 4B)
    int32_t n_heads_v   = 16;  // Number of V heads (16 on 2B, 32 on 4B)
    int32_t n_heads_k   = 16;  // Number of K/Q heads (16 on 2B and 4B)
    int32_t d_k         = 128; // Key/query head dimension
    int32_t d_v         = 128; // Value head dimension
    int32_t group_size  = 3;   // Recurrent layers sharing one calibrated basis E
    int32_t rank_shared = 13;  // c: shared basis rank
    int32_t rank_res    = 8;   // r: adaptive residual rank

    int32_t n_groups() const {
        return group_size > 0 ? (n_layers + group_size - 1) / group_size : n_layers;
    }
    int32_t group_for_layer(int32_t layer) const {
        return group_size > 0 ? (layer / group_size) : layer;
    }
};

// Stores calibrated shared orthonormal value bases E [d_v x c] per (layer_group, head_v).
// Each E matrix is column-major with E_col_stride_floats >= d_v (16-byte aligned).
class llama_gdn_basis_bank {
public:
    llama_gdn_basis_bank() = default;
    explicit llama_gdn_basis_bank(const llama_gdn_basis_params & params);

    bool init_default_orthogonal(const llama_gdn_basis_params & params);

    const llama_gdn_basis_params & params() const { return params_; }
    int32_t col_stride_floats() const { return col_stride_floats_; }
    size_t  head_basis_stride_floats() const { return (size_t) params_.rank_shared * col_stride_floats_; }
    size_t  group_basis_stride_floats() const { return (size_t) params_.n_heads_v * head_basis_stride_floats(); }

    const float * get_basis_for_group(int32_t group, int32_t head_v) const;
    float *       get_basis_for_group_mut(int32_t group, int32_t head_v);

    const float * get_basis_for_layer(int32_t layer, int32_t head_v) const;
    const float * get_group_base(int32_t group) const;

    // Logical persistent storage bytes for E (FP32 or INT8 + scales + triangular QR correction).
    size_t shared_bytes(bool int8_basis = false) const;

    // Maximum deviation max_{g,h} max_{i,j} |(E^T E - I_c)_{ij}|
    double max_orthonormality_error() const;

    // Binary serialization / deserialization (magic "BGEB", version 1, FNV-1a checksum)
    bool save_bytes(std::vector<uint8_t> & out) const;
    bool load_bytes(const uint8_t * data, size_t size);

private:
    llama_gdn_basis_params params_{};
    int32_t                col_stride_floats_ = 0;
    std::vector<float>     data_;
};

// Accumulates FP64 uncentered second moments sum_i y_i y_i^T per (group, head_v)
// from native recurrent readout vectors y_i [d_v] before downstream gating.
class llama_gdn_calib_accumulator {
public:
    explicit llama_gdn_calib_accumulator(const llama_gdn_basis_params & params);

    void reset();
    void add_readout(int32_t layer, int32_t head_v, const float * y_dv);
    void add_readout_batch(int32_t layer, int32_t head_v, const float * ys, int64_t n_vecs, int64_t stride_floats);

    uint64_t sample_count(int32_t group, int32_t head_v) const;

    // Computes FP64 symmetric Jacobi eigendecomposition per (group, head_v) and writes
    // leading c eigenvectors into out_bank (with two-pass MGS orthogonalization).
    bool finalize(llama_gdn_basis_bank & out_bank) const;

private:
    llama_gdn_basis_params params_{};
    std::vector<double>    moments_; // [n_groups][n_heads_v][d_v * d_v]
    std::vector<uint64_t>  counts_;  // [n_groups][n_heads_v]
};

// Endpoint fit (Prompt Processing -> Compressed Factor Initialization):
//   C = S_T * E
//   R = S_T - C * E^T
//   U = right singular subspace of R orthogonalized against E (rank r)
//   B = R * U
//
// `S_T` layout:
//   - if s_is_dv_by_dk == true  (ops.cpp layout): S_T[v * d_k + k] = S[k][v]
//   - if s_is_dv_by_dk == false (row-major):      S_T[k * d_v + v] = S[k][v]
// Outputs C_out [c x d_k], B_out [r x d_k], U_out [r x d_v] in column-major FP32.
bool llama_gdn_fit_endpoint_randomized(
        int32_t       d_k,
        int32_t       d_v,
        int32_t       c,
        int32_t       r,
        const float * S_T,
        bool          s_is_dv_by_dk,
        const float * E,
        int32_t       E_col_stride_floats,
        float       * C_out,
        int32_t       C_col_stride_floats,
        float       * B_out,
        int32_t       B_col_stride_floats,
        float       * U_out,
        int32_t       U_col_stride_floats,
        uint32_t      seed        = 20261102u,
        int32_t       oversample  = 8,
        int32_t       n_power_it  = 3);

// Exact FP64 Gram/Jacobi SVD endpoint fit (Eckart-Young reference for testing).
bool llama_gdn_fit_endpoint_exact(
        int32_t       d_k,
        int32_t       d_v,
        int32_t       c,
        int32_t       r,
        const float * S_T,
        bool          s_is_dv_by_dk,
        const float * E,
        int32_t       E_col_stride_floats,
        float       * C_out,
        int32_t       C_col_stride_floats,
        float       * B_out,
        int32_t       B_col_stride_floats,
        float       * U_out,
        int32_t       U_col_stride_floats);

// Storage accounting summary (Eq. 5 of arXiv:2612.02307).
struct llama_gdn_memory_report {
    size_t dense_fp32_bytes;
    size_t compressed_private_bytes; // C, B, U, scales across batch N
    size_t compressed_shared_bytes;  // Shared E across layer groups
    size_t compressed_total_bytes;   // private + shared
    double compression_ratio;
};

llama_gdn_memory_report llama_gdn_compute_memory_report(
        const llama_gdn_basis_params & params,
        int32_t                        batch_size,
        int32_t                        coeff_fmt,
        bool                           u_fp16,
        bool                           e_int8);

// Checkpoint & Rollback Store for Compressed Recurrent States (s_l equivalent):
//   Maintains (1 + n_rs_seq) snapshot slots per sequence in a zero-copy ring buffer,
//   binds per-head buffers across NUMA nodes, and serializes/deserializes sequence
//   states with integrity checking for session checkpoints and speculative rollback.
class llama_gdn_comp_checkpoint_store {
public:
    llama_gdn_comp_checkpoint_store() = default;
    ~llama_gdn_comp_checkpoint_store();

    llama_gdn_comp_checkpoint_store(const llama_gdn_comp_checkpoint_store &) = delete;
    llama_gdn_comp_checkpoint_store & operator=(const llama_gdn_comp_checkpoint_store &) = delete;

    bool init(
            const llama_gdn_basis_params & params,
            uint32_t                       n_seqs,
            uint32_t                       n_rs_seq,
            size_t                         head_stride_bytes,
            size_t                         head_logical_bytes,
            int32_t                        coeff_fmt,
            int32_t                        update_mode,
            uint32_t                       comp_flags);

    void clear(bool zero_data = true);

    uint32_t n_seqs() const { return n_seqs_; }
    uint32_t n_rs_seq() const { return n_rs_seq_; }
    uint32_t n_slots_per_seq() const { return 1u + n_rs_seq_; }
    size_t   head_stride_bytes() const { return head_stride_bytes_; }
    size_t   layer_seq_stride_bytes() const { return (size_t) params_.n_heads_v * head_stride_bytes_; }
    size_t   total_bytes() const { return data_.size(); }

    uint32_t active_slot(uint32_t seq_id) const;
    uint32_t available_rollbacks(uint32_t seq_id) const;

    void *       head_ptr(uint32_t seq_id, uint32_t slot, int32_t layer, int32_t head_v);
    const void * head_ptr(uint32_t seq_id, uint32_t slot, int32_t layer, int32_t head_v) const;

    void *       active_head_ptr(uint32_t seq_id, int32_t layer, int32_t head_v);
    const void * active_head_ptr(uint32_t seq_id, int32_t layer, int32_t head_v) const;

    void *       active_layer_base(uint32_t seq_id, int32_t layer);

    // Advances the ring slot for `seq_id`, copying the current active state across all layers
    // into the new active slot so the previous state remains preserved for rollback.
    bool snapshot_advance(uint32_t seq_id);

    // Rolls back `rollback_steps` (1 <= rollback_steps <= available_rollbacks(seq_id)) in O(1).
    bool rollback(uint32_t seq_id, uint32_t rollback_steps);

    // Serializes `seq_id` (active slot + valid rollback ring history) with magic "BGDN" + FNV-1a checksum.
    bool serialize_seq(uint32_t seq_id, std::vector<uint8_t> & out) const;

    // Deserializes `seq_id` from bytes; validates header, dimensions, and checksum (fails closed).
    bool deserialize_seq(uint32_t seq_id, const uint8_t * data, size_t size);

private:
    llama_gdn_basis_params params_{};
    uint32_t               n_seqs_            = 0;
    uint32_t               n_rs_seq_          = 0;
    size_t                 head_stride_bytes_ = 0;
    size_t                 head_logical_bytes_= 0;
    int32_t                coeff_fmt_         = 0;
    int32_t                update_mode_       = 0;
    uint32_t               comp_flags_        = 0;

    std::vector<uint32_t>  ring_head_;
    std::vector<uint32_t>  rs_avail_;
    std::vector<uint8_t>   data_; // [n_layers][n_seqs * (1 + n_rs_seq)][n_heads_v * head_stride_bytes]
};
