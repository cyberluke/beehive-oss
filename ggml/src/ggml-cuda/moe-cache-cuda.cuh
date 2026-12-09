#pragma once

#include "common.cuh"

#include <cstddef>
#include <cstdint>

#define GGML_CUDA_MOE_CACHE_ABI_VERSION 2u
#define GGML_CUDA_MOE_CACHE_OP_ID "ggml_cuda_moe_cache_lookup_fill"

struct ggml_cuda_vram_budget {
    uint32_t struct_size;
    size_t   cuda_free;
    size_t   cuda_total;
    size_t   nvml_free;
    size_t   nvml_total;
    size_t   effective_free;
    bool     nvml_valid;
    bool     vmm_supported;
    size_t   vmm_granularity;
};

struct ggml_cuda_moe_cache_copy_desc {
    const void * host_ptr;
    size_t       item_bytes;
    void       * dev_bank;
    void       * host_buf_base;
    size_t       host_buf_size;
    bool         allow_stage;
};

struct ggml_cuda_moe_cache_layer_init {
    int32_t layer_in_group;
    int32_t n_descs;
    const ggml_cuda_moe_cache_copy_desc * descs;
};

struct ggml_cuda_moe_cache_group_init {
    uint32_t struct_size;
    uint32_t abi_version;
    ggml_backend_t backend;
    int32_t n_layers;
    int32_t n_expert;
    int32_t n_slots;
    int32_t max_batch;
    int32_t n_expert_used;
    const ggml_cuda_moe_cache_layer_init * layers;
};

struct ggml_cuda_moe_cache_stats {
    uint64_t hits;
    uint64_t misses;
    uint64_t bytes_uploaded;
};

struct ggml_cuda_moe_cache_api {
    uint32_t struct_size;
    uint32_t abi_version;
    void * (*create_group)(const ggml_cuda_moe_cache_group_init * init);
    void (*destroy_group)(void * group_handle);
    const char * (*op_id)(void);
    const void * (*get_layer_ctx)(void * group_handle, int32_t layer_in_group);
    bool (*sync_to_host)(void * group_handle, int32_t * out_key_to_slot, int32_t * out_slot_to_key);
    bool (*sync_from_host)(void * group_handle, const int32_t * key_to_slot, const int32_t * slot_to_key);
    bool (*get_stats)(void * group_handle, ggml_cuda_moe_cache_stats * out_stats);
    size_t (*get_cuda_graph_count)(ggml_backend_t backend);
    bool (*set_active_slots)(void * group_handle, int32_t active_slots);
    bool (*warm_refill)(void * group_handle, ggml_backend_t backend, int32_t n_items,
            const int32_t * layer_in_group, const int32_t * expert, const int32_t * slot);
    void * (*create_vmm_bank)(ggml_backend_t backend, size_t total_bytes, size_t slot_bytes,
            int32_t decode_slots, int32_t guard_slots, bool allow_vmm,
            void ** out_dev_ptr, size_t * out_granularity, bool * out_uses_vmm);
    void (*destroy_vmm_bank)(void * bank_handle);
    bool (*vmm_bank_set_active_slots)(void * bank_handle, int32_t active_slots,
            int32_t * out_achieved_slots, size_t * out_mapped_bytes);
    bool (*vmm_bank_info)(void * bank_handle, size_t * out_reserved_bytes,
            size_t * out_mapped_bytes, size_t * out_granularity, bool * out_uses_vmm);
    ggml_backend_buffer_t (*wrap_vmm_bank_buffer)(ggml_backend_buffer_type_t buft, void * dev_ptr, size_t size);
};

bool ggml_cuda_vram_budget_query(ggml_backend_dev_t dev, ggml_cuda_vram_budget * out);
size_t ggml_cuda_pool_trim(ggml_backend_t backend);
ggml_backend_buffer_t ggml_cuda_wrap_vmm_bank_buffer(ggml_backend_buffer_type_t buft, void * dev_ptr, size_t size);

const ggml_cuda_moe_cache_api * ggml_cuda_moe_cache_lookup_fill();

bool ggml_cuda_moe_cache_op_supported(const ggml_tensor * op);

void ggml_cuda_moe_cache_op_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
