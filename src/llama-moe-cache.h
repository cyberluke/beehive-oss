#pragma once

#include "ggml-backend.h"

#include <map>
#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn passes them to the MoE cache
struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
};

// the lookup of the selected experts of a layer in the MoE cache, see llama_moe_cache::build_lookup
struct llama_moe_cache_lookup {
    int32_t       il      = -1;
    ggml_tensor * slots   = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    ggml_tensor * cpu_ids = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr
};

// builds the experts selected by mm_ids up to the down projection, from the MoE cache if cached: [n_embd, n_expert_used, n_tokens]
// cur is the expert input and ids are the selected experts, for the biases and scales (see llm_graph_context::build_moe_ffn)
using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data);

enum llama_moe_cache_scale {
    LLAMA_MOE_CACHE_SCALE_WEIGHT,
    LLAMA_MOE_CACHE_SCALE_INPUT,
    LLAMA_MOE_CACHE_SCALE_COUNT,
};

enum llama_lw_cache_policy {
    LLAMA_LW_CACHE_OFF   = 0,
    LLAMA_LW_CACHE_FIXED = 1,
    LLAMA_LW_CACHE_ADMIT = 2,
};

struct llama_moe_cache_lw_stats {
    llama_lw_cache_policy policy = LLAMA_LW_CACHE_OFF;
    size_t resident_slots        = 0;
    size_t resident_bytes        = 0;
    size_t admitted_count        = 0;
    size_t total_admitted_count  = 0;
    size_t active_slots          = 0;
    size_t admit_budget          = 0;
    size_t prepare_h2d_bytes     = 0;
    size_t batch_d2d_bytes       = 0;
    size_t batch_h2d_bytes       = 0;
};

struct llama_moe_cache_stats {
    size_t hits_small           = 0;
    size_t misses_small         = 0;
    size_t cpu_small            = 0;
    size_t bytes_small          = 0;
    size_t hits_large           = 0;
    size_t misses_large         = 0;
    size_t cpu_large            = 0;
    size_t bytes_large          = 0;
    size_t copy_hits            = 0;
    size_t copy_bytes           = 0;
    size_t sync_calls           = 0;
    size_t d2h_sel_bytes        = 0;
    size_t h2d_slot_map_bytes   = 0;
    size_t d2d_slot_map_bytes   = 0;
    size_t zero_split_lookups   = 0;
    size_t device_lru_lookups   = 0;
    size_t device_lru_hits      = 0;
    size_t device_lru_misses    = 0;
    size_t device_lru_bytes     = 0;
    size_t cuda_graphs          = 0;
    size_t wide64_lookups       = 0;
    float  cpu_share_prefill    = 0.0f;
    float  cpu_share_decode     = 0.0f;
    float  last_cpu_share       = 0.0f;
};

struct llama_moe_cache_elastic_stats {
    bool    elastic_enabled    = false;
    bool    vmm_active         = false;
    size_t  vmm_granularity    = 0;
    size_t  reserved_bytes     = 0;
    size_t  mapped_bytes       = 0;
    int32_t decode_slots       = 0;
    int32_t active_slots       = 0;
    size_t  shrink_count       = 0;
    size_t  expand_count       = 0;
    size_t  relocated_experts  = 0;
    size_t  displaced_recorded = 0;
    size_t  warm_refilled      = 0;
    double  last_shrink_ms     = 0.0;
    double  last_expand_ms     = 0.0;
};

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, int32_t elastic_mode = -1);
    ~llama_moe_cache();

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w) const;

    // the graph of a MoE layer, built by llm_graph_context::build_moe_ffn in two steps:

    // 1. the lookup of the selected experts in the cache, built after the expert input and before the expert matmuls
    //    returns no slots if the layer does not read its experts from the cache for this ubatch
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    // 2. the experts of a layer with slots, from the cache and from the host experts: [n_embd, n_expert_used, n_tokens]
    // calls build synchronously; does not retain user_data
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const;

    // weight or input scales of w on the cache device: in cache-slot order, or a copy of the per-tensor scale
    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    // layer-wise prefill expert retention policy (BEEHIVE_LW_CACHE_POLICY=off|fixed|admit)
    void set_lw_policy(llama_lw_cache_policy policy);
    llama_lw_cache_policy get_lw_policy() const;

    // prepare the cache at the start of an lw batch (after any shrink_for_prefill); returns resident slots
    size_t lw_prepare(ggml_backend_t bc, llama_lw_cache_policy policy);

    // copy cached experts D2D to dst, or under LLAMA_LW_CACHE_ADMIT admit misses up to batch budget
    int64_t copy_or_admit_experts(
            ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst,
            int64_t e, int64_t last,
            size_t * out_admitted = nullptr, size_t * out_h2d_bytes = nullptr);

    // flush dirty device_slot_map tensors and sync host LRU state to device_lru after an lw batch
    void lw_finish(ggml_backend_t bc);

    llama_moe_cache_lw_stats get_lw_stats() const;
    int32_t get_expert_slot(int32_t il, int32_t e) const;
    float   get_expert_crf(int32_t il, int32_t e) const;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    llama_moe_cache_stats get_stats() const;

    // Elastic CUDA VMM prefill <-> decode rebalancing
    bool is_elastic() const;
    bool is_shrunk() const;
    size_t shrink_for_prefill(size_t bytes_needed);
    bool expand_for_decode(size_t max_bytes_avail = SIZE_MAX);
    llama_moe_cache_elastic_stats get_elastic_stats() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
