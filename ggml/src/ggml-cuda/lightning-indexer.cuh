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
bool ggml_cuda_lightning_indexer_top_k_supported(
        int device, const ggml_tensor * indexer_dst, const ggml_tensor * topk_dst);
void ggml_cuda_op_lightning_indexer_top_k(
        ggml_backend_cuda_context & ctx, ggml_tensor * indexer_dst, ggml_tensor * topk_dst);
void ggml_cuda_top_k_candidates_f32(
        const float * cand_scores,
        const int   * cand_cols,
        const int   * cand_counts,
        const float * tau,
        int         * dst,
        int         * need_fallback,
        int           cand_cap,
        int           nrows,
        int           n_batch_chunk,
        int           k,
        size_t        dst_nb1,
        size_t        dst_nb3,
        cudaStream_t  stream);
