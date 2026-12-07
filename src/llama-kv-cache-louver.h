#pragma once

#include "llama-hparams.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "wukong-louver.h"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <vector>

// ============================================================================
// llama_kv_cache_louver
//
// Hybrid-aware Louver sparse-attention KV cache wrapper / manager.
//   - Wraps an underlying llama_memory_i (llama_kv_cache or llama_kv_cache_kvarn),
//     or operates standalone for unit/lifecycle verification.
//   - Gates Louver strictly to full-attention dense-KV layers:
//       * Skips GDN / recurrent layers (!hparams.has_kv(il) || hparams.is_recr(il))
//       * Skips short SWA layers (hparams.is_swa(il))
//       * Skips MLA latent layers (hparams.is_mla())
//       * Dynamically falls back to dense attention when n_kv < crossover_n_kv.
//   - Preserves full KV lifecycle: incremental append, KVarN4 group seal,
//     context shift (seq_add), SWA/prefix eviction (seq_rm / seq_rm_cell),
//     slot clone (seq_cp), session isolation (seq_keep + per-cell seq mask),
//     prompt divergence suffix rollback, and transactional state_write/state_read.
// ============================================================================

struct llama_louver_params {
    bool     enabled        = true;
    uint32_t block_size     = 32;     // B in {16, 32, 64}
    uint32_t super_fanout   = 4;      // 4 * 32 = 128 tokens (aligns with KVarN4 record)
    uint32_t crossover_n_kv = 1024;   // Dynamic dense fallback threshold
    wukong_louver_bound_mode  bound_mode  = WUKONG_LOUVER_BOUND_BALL_BOX;
    wukong_louver_thresh_mode thresh_mode = WUKONG_LOUVER_THRESH_RUNNING_MAX;
    float    logit_drop     = 9.21f;  // exp(-9.21) ~= 1e-4 drop from running max
    float    target_budget  = 0.20f;  // Target scan fraction for TOP_P_BUDGET
    bool     rotated_domain = false;  // True when composed with KVarN4 rotated KV
    bool     pin_sink_block = true;   // Keep first sink_tokens exact
    uint32_t sink_tokens    = 128;
};

class llama_kv_cache_louver : public llama_memory_i {
public:
    using key_reconstruct_fn = std::function<bool(
        int32_t il, uint32_t stream, uint32_t cell_idx, float * out_head_k_f32)>;

    struct stream_state {
        wukong_louver_index      index;          // [n_head_kv] Louver indices
        std::vector<int32_t>     cell_pos;       // [kv_size], -1 if empty
        std::vector<uint64_t>    cell_seq_mask;  // [kv_size], bitmask for seq_id < 64
        std::vector<int32_t>     cell_to_ord;    // [kv_size], -1 if not indexed
        std::vector<uint32_t>    ord_to_cell;    // [n_tokens], maps ordinal -> physical cell
        uint32_t                 active_tokens = 0;

        void reset(uint32_t kv_size);
    };

    struct layer_state {
        uint32_t il         = 0;
        uint32_t n_head_kv  = 0;
        uint32_t head_dim   = 0;
        bool     eligible   = false;
        std::vector<stream_state> streams; // [n_stream]
    };

    llama_kv_cache_louver(
            const llama_hparams & hparams,
            std::unique_ptr<llama_memory_i> inner,
            llama_louver_params params,
            uint32_t kv_size,
            uint32_t n_seq_max,
            bool     unified);

    ~llama_kv_cache_louver() override = default;

    // Hybrid architecture layer eligibility gate
    static bool is_layer_eligible(const llama_hparams & hparams, uint32_t il);

    // Runtime gate: true iff layer is eligible AND n_kv >= crossover_n_kv
    bool should_use_louver(int32_t il, uint32_t n_kv) const;
    bool is_layer_indexed(int32_t il) const;

    const llama_louver_params & get_params() const { return params; }
    llama_memory_i * get_inner() const { return inner.get(); }

    const wukong_louver_index * get_layer_index(int32_t il, uint32_t stream) const;
    wukong_louver_index *       get_layer_index_mut(int32_t il, uint32_t stream);

    // Build per-sequence visibility mask aligned to index ordinal [0..n_tokens-1]
    void build_seq_active_mask(
            int32_t il,
            uint32_t stream,
            llama_seq_id seq_id,
            std::vector<uint8_t> & out_mask) const;

    // Incremental append hook (called after KV write / graph compute)
    // keys_per_head_f32: [n_head_kv][m_tokens * head_dim]
    void on_kv_append_f32(
            int32_t il,
            uint32_t stream,
            llama_seq_id seq_id,
            const uint32_t * cells,
            const llama_pos * positions,
            uint32_t m_tokens,
            const float * const * keys_per_head_f32,
            const float * const * eps_per_head = nullptr);

    // Incremental append hook for a sealed 128-token KVarN4 record group
    void on_kvarn_group_sealed(
            int32_t il,
            uint32_t stream,
            llama_seq_id seq_id,
            const uint32_t * cells,
            const llama_pos * positions,
            uint32_t valid_tokens_in_group,
            const uint8_t * const * const * k_records_per_head_slice, // [n_head_kv][n_slices]
            int record_dim,
            int bits,
            int n_slices,
            const float * const * exact_rot_f32_per_head = nullptr);

    // Lazy recompute of any dirty clusters (e.g., after seq_add RoPE shift)
    // head_keys_f32: [n_head_kv][n_tokens * head_dim]
    void sync_dirty_clusters(
            int32_t il,
            uint32_t stream,
            const float * const * head_keys_f32);

    uint32_t get_stream_for_seq(llama_seq_id seq_id) const;
    uint32_t get_layer_active_tokens(int32_t il, uint32_t stream) const;
    size_t   louver_memory_bytes() const;

    //
    // llama_memory_i overrides
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;
    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    uint32_t get_kv_n_stream() const override;
    uint32_t get_kv_size() const override;
    llama_memory_context_ptr init_kv_batch(const std::vector<llama_ubatch> & ubatches) override;

    bool get_can_shift() const override;
    seq_rm_capability get_seq_rm_capability() const override;

    void clear(bool data) override;

    bool can_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const override;
    bool seq_rm_plan(
            llama_seq_id seq_id, llama_pos p0, llama_pos p1,
            llama_pos & planned_p0, llama_pos & planned_p1) const override;
    bool seq_rm     (llama_seq_id seq_id, llama_pos p0, llama_pos p1) override;
    bool seq_rm_cell(llama_seq_id seq_id, uint32_t cell_idx) override;

    int cells_at_pos(llama_seq_id seq_id, llama_pos pos, uint32_t * cell_indices, int n_max) override;

    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id) override;
    void seq_add (llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;
    llama_kv_memory_stats kv_memory_stats() const override;
    ggml_type get_kv_tail_type() const override;
    uint32_t get_kv_tail_group_count() const override;
    bool get_kv_tail_coverage(
            uint32_t group_index,
            llama_seq_id seq_id,
            llama_kv_tail_coverage_info & out) const override;
    void reset_kv_tail_planner_timing() override;
    uint64_t get_kv_tail_planner_timing_ns() const override;

    bool requires_state_for_partial_restore() const override;
    bool state_seq_can_save   (llama_seq_id seq_id) const override;
    bool state_seq_can_restore(llama_seq_id seq_id) const override;
    bool state_seq_can_save   (llama_seq_id seq_id, llama_state_seq_flags flags) const override;
    bool state_seq_can_restore(llama_seq_id seq_id, llama_state_seq_flags flags) const override;
    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

private:
    const llama_hparams & hparams;
    std::unique_ptr<llama_memory_i> inner;
    llama_louver_params params;

    uint32_t kv_size   = 0;
    uint32_t n_seq_max = 1;
    uint32_t n_stream  = 1;
    bool     unified   = false;

    std::vector<layer_state> layers;
    std::vector<int32_t>     map_layer_ids; // [n_layer] -> index in layers or -1

    void copy_stream_state(uint32_t ssrc, uint32_t sdst, llama_seq_id seq_dst, llama_pos p0, llama_pos p1);
    bool stream_is_exclusive_for(llama_seq_id seq_id) const;
};

class llama_kv_cache_louver_context : public llama_memory_context_i {
public:
    llama_kv_cache_louver_context(
            llama_kv_cache_louver * owner,
            llama_memory_context_ptr inner_ctx);

    explicit llama_kv_cache_louver_context(llama_memory_status status);

    ~llama_kv_cache_louver_context() override = default;

    bool next() override;
    bool apply() override;
    void graph_compute_start() override;
    void graph_compute_finish(ggml_status status) override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    llama_memory_context_i * get_inner_context() const { return inner_ctx.get(); }

private:
    llama_kv_cache_louver * owner = nullptr;
    llama_memory_context_ptr inner_ctx;
    llama_memory_status fallback_status = LLAMA_MEMORY_STATUS_SUCCESS;
    llama_ubatch empty_ubatch = {};
};
