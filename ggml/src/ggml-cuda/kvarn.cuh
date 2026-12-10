#pragma once

#include "common.cuh"

constexpr uint32_t GGML_CUDA_KVARN_STORE_ROUTE_STATS_ABI_VERSION = 2;

struct ggml_cuda_kvarn_store_route_stats {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t headwide_workspace;
    uint64_t headwide_monolithic;
    uint64_t single_slice_workspace;
    uint64_t direct_store;
    uint64_t high_shared_fallback;
    uint64_t low_shared_store;
    uint64_t sealer_128;
    uint64_t sealer_256;
    uint64_t sealer_candidates;
};

void ggml_cuda_op_kvarn_store(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_kvarn_materialize(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

const uint8_t * ggml_cuda_kvarn_get_dev_host_ptr(uint64_t host_addr);

void ggml_cuda_kvarn_tier_admit_read(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * tier_meta_tensor,
    ggml_tensor * records_tensor,
    uint64_t host_records_addr,
    const ggml_tensor * kv_rows_tensor,
    const ggml_tensor * indices_tensor,
    int n_kv,
    int n_heads,
    int record_bytes,
    int groups_per_stream,
    int stage_groups,
    int tail_groups,
    bool swa,
    bool eager_records,
    bool read_indirect);

size_t ggml_cuda_kvarn_required_shared_bytes();
size_t ggml_cuda_kvarn_low_shared_bytes();

void ggml_cuda_kvarn_profile_dump();
void ggml_cuda_kvarn_store_route_stats_reset();
void ggml_cuda_kvarn_store_route_stats_get(ggml_cuda_kvarn_store_route_stats * stats);
