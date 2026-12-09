#include "common.cuh"

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);

size_t ggml_cuda_lightning_indexer_louver_bounds_bytes(int64_t n_kv, int64_t n_stream);
void ggml_cuda_lightning_indexer_louver_build_bounds(
        ggml_backend_cuda_context & ctx, const ggml_tensor * k, void * bounds_out);
void ggml_cuda_lightning_indexer_louver_build_bounds_range(
        ggml_backend_cuda_context & ctx, const ggml_tensor * k, void * bounds_out, int64_t start_group, int64_t end_group);
void ggml_cuda_lightning_indexer_louver_invalidate(int device, const void * k_data);
bool ggml_cuda_lightning_indexer_louver_exec(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const void * cached_bounds, int n_top);
