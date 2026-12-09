#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

#if defined(GGML_USE_CUDA) && defined(TEST_QSA_CUDA_BENCH)
extern "C" bool ggml_cuda_lightning_indexer_louver_bench_cached(
        ggml_backend_t backend,
        struct ggml_tensor * dst,
        int n_top,
        int n_warmup,
        int n_iters,
        double * out_build_ms,
        double * out_query_ms,
        double * out_onthefly_ms);
#endif

static void require(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "test-qsa-kv-rows FAILED: %s\n", msg);
        std::abort();
    }
}

static bool backend_supports_kvarn(ggml_backend_t backend) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (!dev) {
        return true;
    }
    ggml_init_params p = { 8 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * src = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 2, 16);
    ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 16);
    ggml_tensor * stg = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 128, 2, 256);
    ggml_tensor * rec = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, 8960, 2, 1);
    ggml_tensor * op  = ggml_kvarn_store(ctx, src, idx, stg, rec, 4, 16, false, 2);
    const bool ok = ggml_backend_dev_supports_op(dev, op);
    ggml_free(ctx);
    return ok;
}

static void set_env_var(const char * name, const char * val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val && val[0] != '\0') {
        setenv(name, val, 1);
    } else {
        unsetenv(name);
    }
#endif
}

static void fill_normal(std::vector<float> & v, std::mt19937 & rng, float stddev = 0.2f) {
    std::normal_distribution<float> dist(0.0f, stddev);
    for (float & x : v) {
        x = dist(rng);
    }
}

static void quantize_rows(ggml_type type, const float * src, void * dst, int64_t ne0, int64_t nrows) {
    if (type == GGML_TYPE_F32) {
        std::memcpy(dst, src, size_t(ne0) * nrows * sizeof(float));
        return;
    }
    if (type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(src, (ggml_fp16_t *) dst, ne0 * nrows);
        return;
    }
    const size_t row_bytes = ggml_row_size(type, ne0);
    for (int64_t r = 0; r < nrows; ++r) {
        ggml_quantize_chunk(type, src + r * ne0, (char *) dst + r * row_bytes, 0, 1, ne0, nullptr);
    }
}

static double run_timed_ms(ggml_backend_t backend, ggml_cgraph * gf, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) {
        require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "graph compute warmup failed");
    }
    ggml_backend_synchronize(backend);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "graph compute bench failed");
    }
    ggml_backend_synchronize(backend);
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
}

static void test_top_k_rows_and_masks(ggml_backend_t backend, const char * bname) {
    const int64_t n_kv = 128;
    const int64_t kpool = 4;
    const int64_t n_pool = 24;
    const int64_t n_top = 4;
    const int64_t n_tail_extra = kpool - 1; // 3
    const int64_t n_sel = kpool * n_top + n_tail_extra; // 19
    const int64_t n_kv_rows = 256;
    const int64_t n_tokens = 3;
    const int64_t tail_stride = 8;

    ggml_init_params params = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * top_k = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_top, n_tokens);
    ggml_tensor * score = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_pool, n_tokens);
    ggml_tensor * pool_idxs = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kpool, n_pool);
    ggml_tensor * tail_idxs = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_tail_extra, n_tokens);
    ggml_tensor * causal_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n_tokens);
    ggml_tensor * kq_mask_tail = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, tail_stride, n_tokens);
    ggml_tensor * tail_bias_idxs = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, tail_stride, n_tokens);

    ggml_tensor * kv_rows = ggml_top_k_rows(ctx, top_k, score, pool_idxs, tail_idxs, n_kv, n_kv_rows);
    ggml_tensor * body_mask = ggml_kv_rows_mask(ctx, kv_rows, causal_mask, n_kv);
    ggml_tensor * filtered_tail_mask = ggml_kv_rows_tail_mask(ctx, kq_mask_tail, kv_rows, tail_bias_idxs, n_kv);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, kv_rows);
    ggml_build_forward_expand(gf, body_mask);
    ggml_build_forward_expand(gf, filtered_tail_mask);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buf != nullptr, "alloc_ctx_tensors failed");

    std::vector<int32_t> h_pool_idxs(kpool * n_pool);
    for (int64_t p = 0; p < n_pool; ++p) {
        for (int64_t k = 0; k < kpool; ++k) {
            h_pool_idxs[p * kpool + k] = (p < 20) ? int32_t(p * kpool + k) : int32_t(n_kv); // last 4 pools padded
        }
    }
    std::vector<float> h_score(n_pool * n_tokens, -INFINITY);
    std::vector<int32_t> h_top_k(n_top * n_tokens);
    std::vector<int32_t> h_tail_idxs(n_tail_extra * n_tokens, int32_t(n_kv));
    for (int64_t t = 0; t < n_tokens; ++t) {
        // pool 0, 2, 5 live; pool 20 padded (sentinel) or invisible (-inf)
        h_score[t * n_pool + 0] = 3.0f;
        h_score[t * n_pool + 2] = 2.0f;
        h_score[t * n_pool + 5] = 1.0f;
        h_score[t * n_pool + 20] = -INFINITY;
        h_top_k[t * n_top + 0] = 0;
        h_top_k[t * n_top + 1] = 2;
        h_top_k[t * n_top + 2] = 5;
        h_top_k[t * n_top + 3] = 20; // dead!
        h_tail_idxs[t * n_tail_extra + 0] = 100 + int32_t(t);
        if (t > 0) {
            h_tail_idxs[t * n_tail_extra + 1] = 110 + int32_t(t);
        }
    }

    // Mark cell 2 (inside pool 0) and cell 100+t (tail_idx) as excluded from body (exact tail)
    std::vector<ggml_fp16_t> h_causal(n_kv * n_tokens, ggml_fp32_to_fp16(0.0f));
    for (int64_t t = 0; t < n_tokens; ++t) {
        h_causal[t * n_kv + 2] = ggml_fp32_to_fp16(-INFINITY);
        h_causal[t * n_kv + 100 + t] = ggml_fp32_to_fp16(-INFINITY);
    }

    std::vector<ggml_fp16_t> h_tail_mask(tail_stride * n_tokens, ggml_fp32_to_fp16(-INFINITY));
    std::vector<int32_t> h_bias_idxs(tail_stride * n_tokens, 0);
    for (int64_t t = 0; t < n_tokens; ++t) {
        // slot 0: cell 2 (selected in pool 0 -> KEEP)
        h_tail_mask[t * tail_stride + 0] = ggml_fp32_to_fp16(0.0f);
        h_bias_idxs[t * tail_stride + 0] = int32_t(t * n_kv + 2);
        // slot 1: cell 7 (in pool 1, NOT selected -> MUST BECOME -INF)
        h_tail_mask[t * tail_stride + 1] = ggml_fp32_to_fp16(0.0f);
        h_bias_idxs[t * tail_stride + 1] = int32_t(t * n_kv + 7);
        // slot 2: cell 100+t (in tail_idxs -> KEEP)
        h_tail_mask[t * tail_stride + 2] = ggml_fp32_to_fp16(0.0f);
        h_bias_idxs[t * tail_stride + 2] = int32_t(t * n_kv + 100 + t);
    }

    ggml_backend_tensor_set(top_k, h_top_k.data(), 0, ggml_nbytes(top_k));
    ggml_backend_tensor_set(score, h_score.data(), 0, ggml_nbytes(score));
    ggml_backend_tensor_set(pool_idxs, h_pool_idxs.data(), 0, ggml_nbytes(pool_idxs));
    ggml_backend_tensor_set(tail_idxs, h_tail_idxs.data(), 0, ggml_nbytes(tail_idxs));
    ggml_backend_tensor_set(causal_mask, h_causal.data(), 0, ggml_nbytes(causal_mask));
    ggml_backend_tensor_set(kq_mask_tail, h_tail_mask.data(), 0, ggml_nbytes(kq_mask_tail));
    ggml_backend_tensor_set(tail_bias_idxs, h_bias_idxs.data(), 0, ggml_nbytes(tail_bias_idxs));

    require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "test_top_k_rows compute failed");

    std::vector<int32_t> out_rows(n_kv_rows * n_tokens);
    std::vector<ggml_fp16_t> out_mask(n_kv_rows * n_tokens);
    std::vector<ggml_fp16_t> out_tail(tail_stride * n_tokens);
    ggml_backend_tensor_get(kv_rows, out_rows.data(), 0, ggml_nbytes(kv_rows));
    ggml_backend_tensor_get(body_mask, out_mask.data(), 0, ggml_nbytes(body_mask));
    ggml_backend_tensor_get(filtered_tail_mask, out_tail.data(), 0, ggml_nbytes(filtered_tail_mask));

    for (int64_t t = 0; t < n_tokens; ++t) {
        // pool 0 (0..3), pool 2 (8..11), pool 5 (20..23), dead pool 20 (-1), tail_idxs
        for (int64_t r = 0; r < n_kv_rows; ++r) {
            int32_t exp_r = -1;
            if (r < 4) { exp_r = int32_t(r); }
            else if (r < 8) { exp_r = int32_t(8 + (r - 4)); }
            else if (r < 12) { exp_r = int32_t(20 + (r - 8)); }
            else if (r < 16) { exp_r = -1; }
            else if (r == 16) { exp_r = 100 + int32_t(t); }
            else if (r == 17 && t > 0) { exp_r = 110 + int32_t(t); }
            else { exp_r = -1; }

            require(out_rows[t * n_kv_rows + r] == exp_r, "kv_rows mismatch");
            const float mv = ggml_fp16_to_fp32(out_mask[t * n_kv_rows + r]);
            const bool exp_live = exp_r >= 0 && exp_r != 2 && exp_r != (100 + t);
            if (exp_live) {
                require(mv == 0.0f, "expected 0.0f in body_mask");
            } else {
                require(mv == -INFINITY, "expected -inf in body_mask");
            }
        }
        require(ggml_fp16_to_fp32(out_tail[t * tail_stride + 0]) == 0.0f, "tail slot 0 should remain finite");
        require(ggml_fp16_to_fp32(out_tail[t * tail_stride + 1]) == -INFINITY, "tail slot 1 should be masked -inf");
        require(ggml_fp16_to_fp32(out_tail[t * tail_stride + 2]) == 0.0f, "tail slot 2 should remain finite");
        for (int64_t s = 3; s < tail_stride; ++s) {
            require(ggml_fp16_to_fp32(out_tail[t * tail_stride + s]) == -INFINITY, "inactive tail slot should be -inf");
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    std::printf("[PASS] test_top_k_rows_and_masks (%s)\n", bname);
}

enum qsa_kv_mode {
    QSA_KV_F16,
    QSA_KV_Q8_0,
    QSA_KV_KVARN4,
    QSA_KV_KVARN4_TAIL,
    QSA_KV_F16_TAIL,
};

static const char * qsa_kv_mode_name(qsa_kv_mode m) {
    switch (m) {
        case QSA_KV_F16:         return "F16";
        case QSA_KV_Q8_0:        return "Q8_0";
        case QSA_KV_KVARN4:      return "KVarN4";
        case QSA_KV_KVARN4_TAIL: return "KVarN4+ExactTail";
        case QSA_KV_F16_TAIL:    return "F16+ExactTail";
    }
    return "?";
}

static std::vector<float> run_qsa_attention_graph(
        ggml_backend_t backend,
        qsa_kv_mode mode,
        bool use_kv_rows,
        int64_t D,
        int64_t n_head,
        int64_t n_head_kv,
        int64_t n_kv,
        int64_t n_tokens,
        int64_t kpool,
        int64_t n_top,
        const std::vector<float> & h_q,
        const std::vector<float> & h_k,
        const std::vector<float> & h_v,
        const std::vector<int32_t> & h_pool_idxs,
        const std::vector<int32_t> & h_top_k,
        const std::vector<float> & h_score,
        const std::vector<int32_t> & h_tail_idxs,
        int64_t tail_slots,
        const std::vector<int32_t> & h_tail_cells,
        double * out_latency_ms = nullptr,
        size_t * out_mask_bytes = nullptr,
        int bench_warmup = 0,
        int bench_iters = 0) {
    const int64_t n_pool = h_pool_idxs.size() / kpool;
    const int64_t n_tail_extra = kpool - 1;
    const int64_t n_sel = kpool * n_top + n_tail_extra;
    const int64_t n_kv_rows = GGML_PAD(n_sel, 256);
    const float kq_scale = 1.0f / std::sqrt((float) D);

    const bool is_kvarn = (mode == QSA_KV_KVARN4 || mode == QSA_KV_KVARN4_TAIL);
    const bool has_tail = (mode == QSA_KV_KVARN4_TAIL || mode == QSA_KV_F16_TAIL);

    // Separate setup graph for KVarN store so timed attention benchmarks do not include 512K-token KVarN quantization!
    ggml_init_params kv_params = { 16 * 1024 * 1024, nullptr, true };
    ggml_context * ctx_kv = ggml_init(kv_params);
    ggml_backend_buffer_t buf_kv = nullptr;

    ggml_tensor * kv_indices = nullptr;
    ggml_tensor * k_stage = nullptr;
    ggml_tensor * v_stage = nullptr;
    ggml_tensor * k_records = nullptr;
    ggml_tensor * v_records = nullptr;
    int64_t kvarn_slices = 1;
    int64_t kvarn_stage_groups = 17;

    if (is_kvarn) {
        const int64_t record_dim = 128;
        kvarn_slices = D / record_dim;
        const int64_t record_heads = n_head_kv * kvarn_slices;
        const int64_t groups_per_stream = (n_kv + 127) / 128;
        const int64_t record_bytes = ((128 * 128) * 4 + 7) / 8 + (2 * 128 + 128) * sizeof(ggml_fp16_t); // 8960

        kv_indices = ggml_new_tensor_1d(ctx_kv, GGML_TYPE_I64, n_kv);
        k_stage    = ggml_new_tensor_3d(ctx_kv, GGML_TYPE_F16, record_dim, record_heads, 128 * kvarn_stage_groups);
        v_stage    = ggml_new_tensor_3d(ctx_kv, GGML_TYPE_F16, record_dim, record_heads, 128 * kvarn_stage_groups);
        k_records  = ggml_new_tensor_3d(ctx_kv, GGML_TYPE_I8, record_bytes, record_heads, groups_per_stream);
        v_records  = ggml_new_tensor_3d(ctx_kv, GGML_TYPE_I8, record_bytes, record_heads, groups_per_stream);

        ggml_init_params st_params = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx_st = ggml_init(st_params);
        ggml_tensor * k_raw_in = ggml_new_tensor_3d(ctx_st, GGML_TYPE_F32, record_dim, record_heads, n_kv);
        ggml_tensor * v_raw_in = ggml_new_tensor_3d(ctx_st, GGML_TYPE_F32, record_dim, record_heads, n_kv);

        ggml_tensor * k_rot = ggml_kvarn_wht(ctx_st, ggml_reshape_3d(ctx_st, k_raw_in, D, n_head_kv, n_kv), (int) D);
        ggml_tensor * v_rot = ggml_kvarn_wht(ctx_st, ggml_reshape_3d(ctx_st, v_raw_in, D, n_head_kv, n_kv), (int) D);
        k_rot = ggml_reshape_3d(ctx_st, k_rot, record_dim, record_heads, n_kv);
        v_rot = ggml_reshape_3d(ctx_st, v_rot, record_dim, record_heads, n_kv);

        ggml_tensor * stored_k = ggml_kvarn_store(ctx_st, k_rot, kv_indices, k_stage, k_records, 4, 16, false, (int) kvarn_stage_groups);
        ggml_tensor * stored_v = ggml_kvarn_store(ctx_st, v_rot, kv_indices, v_stage, v_records, 4, 16, true,  (int) kvarn_stage_groups);
        stored_k->op_params[3] = (int32_t) n_kv;
        stored_v->op_params[3] = (int32_t) n_kv;
        stored_k->op_params[5] = (int32_t) kvarn_slices;
        stored_v->op_params[5] = (int32_t) kvarn_slices;
        stored_k->op_params[9] = 1;
        stored_v->op_params[9] = 1;

        ggml_cgraph * gf_st = ggml_new_graph(ctx_st);
        ggml_build_forward_expand(gf_st, stored_k);
        ggml_build_forward_expand(gf_st, stored_v);

        buf_kv = ggml_backend_alloc_ctx_tensors(ctx_kv, backend);
        require(buf_kv != nullptr, "alloc_ctx_tensors(kv) failed");
        ggml_backend_buffer_t buf_st = ggml_backend_alloc_ctx_tensors(ctx_st, backend);
        require(buf_st != nullptr, "alloc_ctx_tensors(st) failed");

        std::vector<int64_t> h_idx(n_kv);
        std::iota(h_idx.begin(), h_idx.end(), 0);
        ggml_backend_tensor_set(kv_indices, h_idx.data(), 0, ggml_nbytes(kv_indices));
        ggml_backend_tensor_set(k_raw_in, h_k.data(), 0, ggml_nbytes(k_raw_in));
        ggml_backend_tensor_set(v_raw_in, h_v.data(), 0, ggml_nbytes(v_raw_in));

        require(ggml_backend_graph_compute(backend, gf_st) == GGML_STATUS_SUCCESS, "kvarn setup store failed");
        ggml_backend_synchronize(backend);

        ggml_backend_buffer_free(buf_st);
        ggml_free(ctx_st);
    } else {
        const ggml_type kv_t = (mode == QSA_KV_Q8_0) ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
        k_records = ggml_new_tensor_4d(ctx_kv, kv_t, D, n_head_kv, n_kv, 1);
        v_records = ggml_new_tensor_4d(ctx_kv, kv_t, D, n_head_kv, n_kv, 1);
        buf_kv = ggml_backend_alloc_ctx_tensors(ctx_kv, backend);
        require(buf_kv != nullptr, "alloc_ctx_tensors(kv) failed");

        std::vector<uint8_t> buf_k(ggml_nbytes(k_records));
        std::vector<uint8_t> buf_v(ggml_nbytes(v_records));
        quantize_rows(kv_t, h_k.data(), buf_k.data(), D, n_head_kv * n_kv);
        quantize_rows(kv_t, h_v.data(), buf_v.data(), D, n_head_kv * n_kv);
        ggml_backend_tensor_set(k_records, buf_k.data(), 0, ggml_nbytes(k_records));
        ggml_backend_tensor_set(v_records, buf_v.data(), 0, ggml_nbytes(v_records));
    }

    ggml_init_params params = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * q_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_head, n_tokens);
    ggml_tensor * top_k = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_top, n_tokens);
    ggml_tensor * score = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_pool, n_tokens);
    ggml_tensor * pool_idxs = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kpool, n_pool);
    ggml_tensor * tail_idxs = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_tail_extra, n_tokens);

    ggml_tensor * causal_mask = has_tail ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n_tokens) : nullptr;
    ggml_tensor * k_tail = has_tail ? ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, n_head_kv, tail_slots, 1) : nullptr;
    ggml_tensor * v_tail = has_tail ? ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, n_head_kv, tail_slots, 1) : nullptr;
    ggml_tensor * kq_mask_tail = has_tail ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, tail_slots, n_tokens) : nullptr;
    ggml_tensor * tail_bias_idxs = has_tail ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, tail_slots, n_tokens) : nullptr;
    ggml_tensor * query_order = has_tail ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_tokens, 1) : nullptr;
    ggml_tensor * run_desc = has_tail ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 6 + tail_slots, 1) : nullptr;

    ggml_tensor * k = nullptr;
    ggml_tensor * v = nullptr;

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);

    if (is_kvarn) {
        k = ggml_kvarn_view(ctx, k_records, k_stage, kv_indices, n_kv, 0, 1, 4, false, (int) kvarn_stage_groups);
        v = ggml_kvarn_view(ctx, v_records, v_stage, kv_indices, n_kv, 0, 1, 4, true,  (int) kvarn_stage_groups);
        k->op_params[5] = (int32_t) kvarn_slices;
        v->op_params[5] = (int32_t) kvarn_slices;
        k->op_params[9] = 1;
        v->op_params[9] = 1;
        if (kvarn_slices > 1) {
            k = ggml_reshape_4d(ctx, k, D, n_head_kv, n_kv, 1);
            v = ggml_reshape_4d(ctx, v, D, n_head_kv, n_kv, 1);
        }
    } else {
        k = k_records;
        v = v_records;
    }

    ggml_tensor * q_work = is_kvarn ? ggml_kvarn_wht(ctx, q_in, (int) D) : q_in;
    ggml_tensor * k_tail_rot = (is_kvarn && has_tail) ? ggml_kvarn_wht(ctx, k_tail, (int) D) : k_tail;
    ggml_tensor * v_tail_rot = (is_kvarn && has_tail) ? ggml_kvarn_wht(ctx, v_tail, (int) D) : v_tail;

    ggml_tensor * kv_rows = nullptr;
    ggml_tensor * body_mask = nullptr;
    ggml_tensor * final_tail_mask = kq_mask_tail;

    if (use_kv_rows) {
        kv_rows = ggml_top_k_rows(ctx, top_k, score, pool_idxs, tail_idxs, n_kv, n_kv_rows);
        body_mask = ggml_kv_rows_mask(ctx, kv_rows, causal_mask, n_kv);
        if (has_tail) {
            final_tail_mask = ggml_kv_rows_tail_mask(ctx, kq_mask_tail, kv_rows, tail_bias_idxs, n_kv);
        }
        if (out_mask_bytes) {
            *out_mask_bytes = ggml_nbytes(kv_rows) + ggml_nbytes(body_mask);
        }
    } else {
        ggml_tensor * keep = ggml_fill(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F16, n_kv), 0.0f);
        ggml_tensor * sel = ggml_top_k_mask(ctx, keep, top_k, score, pool_idxs, tail_idxs);
        body_mask = has_tail ? ggml_add(ctx, sel, causal_mask) : sel;
        if (has_tail) {
            ggml_tensor * flat_sel = ggml_reshape_2d(ctx, sel, 1, n_kv * n_tokens);
            ggml_tensor * gather = ggml_get_rows(ctx, flat_sel, ggml_reshape_1d(ctx, tail_bias_idxs, tail_slots * n_tokens));
            gather = ggml_cast(ctx, ggml_reshape_2d(ctx, gather, tail_slots, n_tokens), GGML_TYPE_F16);
            final_tail_mask = ggml_add(ctx, kq_mask_tail, gather);
        }
        if (out_mask_bytes) {
            *out_mask_bytes = ggml_nbytes(sel);
        }
    }

    const int64_t n_stream_q = use_kv_rows ? n_tokens : 1;
    ggml_tensor * q_attn = ggml_view_4d(ctx, q_work, D, n_head, n_tokens / n_stream_q, n_stream_q,
            q_work->nb[1], q_work->nb[2], q_work->nb[2] * (n_tokens / n_stream_q), 0);
    q_attn = ggml_permute(ctx, q_attn, 0, 2, 1, 3);
    ggml_tensor * k_attn = ggml_permute(ctx, k, 0, 2, 1, 3);
    ggml_tensor * v_attn = ggml_permute(ctx, v, 0, 2, 1, 3);
    body_mask = ggml_reshape_4d(ctx, body_mask, body_mask->ne[0], n_tokens / n_stream_q, 1, n_stream_q);

    ggml_tensor * attn = nullptr;
    if (use_kv_rows && (!has_tail || !is_kvarn)) {
        attn = ggml_flash_attn_ext_rows(ctx, q_attn, k_attn, v_attn, body_mask, kv_rows, kq_scale, 0.0f, 0.0f);
        if (has_tail) {
            attn->src[5] = nullptr;
        }
    } else {
        if (use_kv_rows && is_kvarn) {
            ggml_kvarn_view_set_kv_rows(k_attn, kv_rows);
            ggml_kvarn_view_set_kv_rows(v_attn, kv_rows);
        }
        attn = ggml_flash_attn_ext(ctx, q_attn, k_attn, v_attn, body_mask, kq_scale, 0.0f, 0.0f);
    }
    if (is_kvarn) {
        attn->op_params[GGML_FLASH_ATTN_EXT_OP_PARAM_KVARN_DOMAIN] = GGML_FLASH_ATTN_EXT_KVARN_DOMAIN_ROTATED;
    }
    if (has_tail) {
        ggml_tensor * kt_perm = ggml_permute(ctx, k_tail_rot, 0, 2, 1, 3);
        ggml_tensor * vt_perm = ggml_permute(ctx, v_tail_rot, 0, 2, 1, 3);
        final_tail_mask = ggml_reshape_4d(ctx, final_tail_mask, final_tail_mask->ne[0], n_tokens / n_stream_q, 1, n_stream_q);
        attn = ggml_kv_tail_attention_merge(ctx, attn, kt_perm, vt_perm, final_tail_mask, query_order, run_desc);
        if (use_kv_rows && !is_kvarn) {
            attn->src[10] = kv_rows;
        }
    }
    ggml_prec_set_acc(attn, GGML_PREC_F32);
    if (is_kvarn) {
        attn = ggml_kvarn_wht(ctx, attn, (int) D);
    }
    ggml_tensor * out = ggml_reshape_2d(ctx, attn, D * n_head, n_tokens);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buf != nullptr, "alloc_ctx_tensors failed in run_qsa_attention_graph");

    ggml_backend_tensor_set(q_in, h_q.data(), 0, ggml_nbytes(q_in));
    ggml_backend_tensor_set(top_k, h_top_k.data(), 0, ggml_nbytes(top_k));
    ggml_backend_tensor_set(score, h_score.data(), 0, ggml_nbytes(score));
    ggml_backend_tensor_set(pool_idxs, h_pool_idxs.data(), 0, ggml_nbytes(pool_idxs));
    ggml_backend_tensor_set(tail_idxs, h_tail_idxs.data(), 0, ggml_nbytes(tail_idxs));

    if (has_tail) {
        std::vector<ggml_fp16_t> h_causal(n_kv * n_tokens, ggml_fp32_to_fp16(0.0f));
        std::vector<float> h_kt_f32(D * n_head_kv * tail_slots, 0.0f);
        std::vector<float> h_vt_f32(D * n_head_kv * tail_slots, 0.0f);
        for (int64_t s = 0; s < tail_slots; ++s) {
            const int32_t cell = h_tail_cells[s];
            for (int64_t t = 0; t < n_tokens; ++t) {
                h_causal[t * n_kv + cell] = ggml_fp32_to_fp16(-INFINITY);
            }
            for (int64_t h = 0; h < n_head_kv; ++h) {
                const float * src_k = h_k.data() + (cell * n_head_kv + h) * D;
                const float * src_v = h_v.data() + (cell * n_head_kv + h) * D;
                std::memcpy(h_kt_f32.data() + (s * n_head_kv + h) * D, src_k, size_t(D) * sizeof(float));
                std::memcpy(h_vt_f32.data() + (s * n_head_kv + h) * D, src_v, size_t(D) * sizeof(float));
            }
        }
        std::vector<ggml_fp16_t> h_kt(D * n_head_kv * tail_slots);
        std::vector<ggml_fp16_t> h_vt(D * n_head_kv * tail_slots);
        ggml_fp32_to_fp16_row(h_kt_f32.data(), h_kt.data(), D * n_head_kv * tail_slots);
        ggml_fp32_to_fp16_row(h_vt_f32.data(), h_vt.data(), D * n_head_kv * tail_slots);

        std::vector<ggml_fp16_t> h_mt(tail_slots * n_tokens, ggml_fp32_to_fp16(0.0f));
        std::vector<int32_t> h_bidxs(tail_slots * n_tokens);
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t s = 0; s < tail_slots; ++s) {
                h_bidxs[t * tail_slots + s] = int32_t(t * n_kv + h_tail_cells[s]);
            }
        }
        std::vector<int32_t> h_qo(n_tokens);
        std::iota(h_qo.begin(), h_qo.end(), 0);
        std::vector<int32_t> h_rd(6 + tail_slots, 0);
        h_rd[0] = 0;
        h_rd[2] = (int32_t) n_tokens;
        h_rd[4] = (int32_t) tail_slots;
        for (int64_t s = 0; s < tail_slots; ++s) {
            h_rd[6 + s] = (int32_t) s;
        }

        ggml_backend_tensor_set(causal_mask, h_causal.data(), 0, ggml_nbytes(causal_mask));
        ggml_backend_tensor_set(k_tail, h_kt.data(), 0, ggml_nbytes(k_tail));
        ggml_backend_tensor_set(v_tail, h_vt.data(), 0, ggml_nbytes(v_tail));
        ggml_backend_tensor_set(kq_mask_tail, h_mt.data(), 0, ggml_nbytes(kq_mask_tail));
        ggml_backend_tensor_set(tail_bias_idxs, h_bidxs.data(), 0, ggml_nbytes(tail_bias_idxs));
        ggml_backend_tensor_set(query_order, h_qo.data(), 0, ggml_nbytes(query_order));
        ggml_backend_tensor_set(run_desc, h_rd.data(), 0, ggml_nbytes(run_desc));
    }

    if (out_latency_ms && bench_iters > 0) {
        *out_latency_ms = run_timed_ms(backend, gf, bench_warmup, bench_iters);
    } else {
        require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "qsa attention compute failed");
        ggml_backend_synchronize(backend);
    }

    std::vector<float> res(D * n_head * n_tokens);
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_buffer_free(buf_kv);
    ggml_free(ctx_kv);
    return res;
}

static void test_qsa_attention_parity(ggml_backend_t backend, const char * bname) {
    std::mt19937 rng(42);
    const int64_t D = 256;
    const int64_t n_head = 8;
    const int64_t n_head_kv = 2;
    const int64_t kpool = 4;
    const int64_t n_pool = 400;
    const int64_t n_kv = 1600; // > n_sel, includes non-256 aligned n_kv
    const int64_t n_top = 64;
    const int64_t n_tail_extra = kpool - 1;
    const int64_t tail_slots = 16;

    std::vector<float> h_k(D * n_head_kv * n_kv);
    std::vector<float> h_v(D * n_head_kv * n_kv);
    fill_normal(h_k, rng, 0.25f);
    fill_normal(h_v, rng, 0.25f);

    std::vector<int32_t> h_pool_idxs(kpool * n_pool);
    for (int64_t p = 0; p < n_pool; ++p) {
        for (int64_t k = 0; k < kpool; ++k) {
            const int64_t cell = p * kpool + k;
            h_pool_idxs[p * kpool + k] = (p < 380 && cell < n_kv) ? int32_t(cell) : int32_t(n_kv);
        }
    }

    // Mix of selected exact-tail cells (inside pool 3) and unselected exact-tail cells (inside pool 7)
    std::vector<int32_t> h_tail_cells(tail_slots);
    for (int64_t s = 0; s < tail_slots; ++s) {
        h_tail_cells[s] = (s < 8) ? int32_t(3 * kpool + (s % 4) + (s / 4) * 16) : int32_t(1500 + s);
    }

    const bool has_kvarn = backend_supports_kvarn(backend);
    for (int64_t n_tokens : { int64_t(1), int64_t(16) }) {
        std::vector<float> h_q(D * n_head * n_tokens);
        fill_normal(h_q, rng, 0.25f);

        std::vector<float> h_score(n_pool * n_tokens, -INFINITY);
        std::vector<int32_t> h_top_k(n_top * n_tokens);
        std::vector<int32_t> h_tail_idxs(n_tail_extra * n_tokens, int32_t(n_kv));

        for (int64_t t = 0; t < n_tokens; ++t) {
            // Make 50 pools visible (fewer than n_top=64) to exercise dead/invisible top_k slots too!
            for (int64_t i = 0; i < n_top; ++i) {
                int32_t p = int32_t((i * 7 + t * 3) % 379);
                if (p >= 3) {
                    ++p;
                }
                h_top_k[t * n_top + i] = p;
                if (i < 50) {
                    h_score[t * n_pool + p] = 10.0f - 0.1f * i;
                } else {
                    h_score[t * n_pool + p] = -INFINITY; // dead pick
                }
            }
            // Ensure pool 3 is always live so some exact-tail cells are selected and some aren't
            h_top_k[t * n_top + 0] = 3;
            h_score[t * n_pool + 3] = 20.0f;
            h_tail_idxs[t * n_tail_extra + 0] = 1520;
            if (t % 2 == 1) {
                h_tail_idxs[t * n_tail_extra + 1] = 1521;
            }
        }

        for (qsa_kv_mode mode : { QSA_KV_F16, QSA_KV_Q8_0, QSA_KV_KVARN4, QSA_KV_KVARN4_TAIL, QSA_KV_F16_TAIL }) {
            if (!has_kvarn && (mode == QSA_KV_KVARN4 || mode == QSA_KV_KVARN4_TAIL)) {
                std::printf("[SKIP]  %-6s %-16s (GGML_CUDA_KVARN=OFF)\n", bname, qsa_kv_mode_name(mode));
                continue;
            }
            auto ref = run_qsa_attention_graph(backend, mode, false, D, n_head, n_head_kv, n_kv, n_tokens,
                    kpool, n_top, h_q, h_k, h_v, h_pool_idxs, h_top_k, h_score, h_tail_idxs,
                    tail_slots, h_tail_cells);
            auto got = run_qsa_attention_graph(backend, mode, true, D, n_head, n_head_kv, n_kv, n_tokens,
                    kpool, n_top, h_q, h_k, h_v, h_pool_idxs, h_top_k, h_score, h_tail_idxs,
                    tail_slots, h_tail_cells);
            require(ref.size() == got.size(), "output size mismatch");
            float max_err = 0.0f;
            for (size_t i = 0; i < ref.size(); ++i) {
                require(std::isfinite(got[i]), "non-finite output in kv_rows attention");
                max_err = std::max(max_err, std::fabs(ref[i] - got[i]));
            }
            std::printf("[PARITY] %-6s %-16s n_tokens=%2lld max_abs_err=%.6g\n",
                    bname, qsa_kv_mode_name(mode), (long long) n_tokens, max_err);
            require(max_err <= 1.0e-3f, "QSA kv_rows attention parity error exceeded 1e-3");
        }
    }
}

static std::vector<int32_t> run_indexer_topk(
        ggml_backend_t backend,
        ggml_type type_k,
        int64_t n_head,
        int64_t n_pool,
        int64_t n_top,
        const std::vector<float> & h_q,
        const std::vector<float> & h_k,
        const std::vector<float> & h_w,
        const std::vector<ggml_fp16_t> & h_m,
        bool use_louver,
        std::vector<float> * out_scores = nullptr) {
    set_env_var("BEEHIVE_INDEXER_LOUVER", use_louver ? "1" : "0");

    ggml_init_params params = { 32 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, n_head, 1, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, type_k, 128, 1, n_pool, 1);
    ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_head, 1, 1, 1);
    ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_pool, 1, 1, 1);

    ggml_tensor * score = ggml_lightning_indexer(ctx, q, k, w, m);
    ggml_lightning_indexer_set_top_k(score, (int32_t) n_top);
    ggml_tensor * top_k = ggml_top_k(ctx, score, n_top);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, top_k);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buf != nullptr, "indexer alloc_ctx_tensors failed");

    ggml_backend_tensor_set(q, h_q.data(), 0, ggml_nbytes(q));
    std::vector<uint8_t> k_buf(ggml_nbytes(k));
    quantize_rows(type_k, h_k.data(), k_buf.data(), 128, n_pool);
    ggml_backend_tensor_set(k, k_buf.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(w, h_w.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(m, h_m.data(), 0, ggml_nbytes(m));

    require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "indexer graph compute failed");
    ggml_backend_synchronize(backend);

    if (out_scores) {
        out_scores->resize(n_pool);
        ggml_backend_tensor_get(score, out_scores->data(), 0, ggml_nbytes(score));
    }
    std::vector<int32_t> ids(n_top);
    ggml_backend_tensor_get(top_k, ids.data(), 0, ggml_nbytes(top_k));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    set_env_var("BEEHIVE_INDEXER_LOUVER", "");
    return ids;
}

static void build_clustered_keys(
        std::vector<float> & k_out,
        int64_t n_pool,
        int64_t dim,
        int64_t group_size,
        float intra_noise,
        std::mt19937 & rng) {
    k_out.resize(size_t(n_pool) * dim);
    std::normal_distribution<float> d_center(0.0f, 1.0f);
    std::normal_distribution<float> d_noise(0.0f, intra_noise);
    const int64_t n_groups = (n_pool + group_size - 1) / group_size;
    std::vector<float> center(dim);
    for (int64_t g = 0; g < n_groups; ++g) {
        for (int64_t d = 0; d < dim; ++d) {
            center[d] = d_center(rng);
        }
        const int64_t p0 = g * group_size;
        const int64_t p1 = std::min(n_pool, p0 + group_size);
        for (int64_t p = p0; p < p1; ++p) {
            for (int64_t d = 0; d < dim; ++d) {
                k_out[size_t(p) * dim + d] = center[d] + d_noise(rng);
            }
        }
    }
}

static void test_louver_indexer_parity(ggml_backend_t cuda_backend) {
    std::mt19937 rng(123);

    // 1. Exact tie-case test: create duplicate key vectors across many groups so boundary ties occur!
    {
        const int64_t n_pool = 8192;
        const int64_t n_top = 512;
        const int64_t n_head = 4;
        std::vector<float> h_q(128 * n_head);
        std::vector<float> h_w = { 0.25f, -0.15f, 0.3f, 0.1f }; // mix of positive & negative weights!
        fill_normal(h_q, rng, 0.4f);

        std::vector<float> h_k(128 * n_pool);
        std::vector<float> proto(128);
        fill_normal(proto, rng, 0.5f);
        for (int64_t p = 0; p < n_pool; ++p) {
            const float scale = (p % 17 == 0) ? 1.0f : (0.1f + 0.01f * (p % 13));
            for (int d = 0; d < 128; ++d) {
                h_k[p * 128 + d] = proto[d] * scale;
            }
        }
        std::vector<ggml_fp16_t> h_m(n_pool, ggml_fp32_to_fp16(0.0f));
        // Mask out last 500 pools
        for (int64_t p = n_pool - 500; p < n_pool; ++p) {
            h_m[p] = ggml_fp32_to_fp16(-INFINITY);
        }

        auto base_ids = run_indexer_topk(cuda_backend, GGML_TYPE_F32, n_head, n_pool, n_top, h_q, h_k, h_w, h_m, false);
        auto louv_ids = run_indexer_topk(cuda_backend, GGML_TYPE_F32, n_head, n_pool, n_top, h_q, h_k, h_w, h_m, true);
        std::sort(base_ids.begin(), base_ids.end());
        std::sort(louv_ids.begin(), louv_ids.end());
        require(base_ids == louv_ids, "Louver tie-case top-k IDs did not match baseline identically");
        std::printf("[PASS] test_louver_tie_case (n_pool=%lld, n_top=%lld, mixed-sign W): 100%% exact match\n",
                (long long) n_pool, (long long) n_top);
    }

    // 2. Clustered & unclustered parity across F32 / F16 / Q8_0 and n_head = 4, 32 at 32K & 128K
    for (int64_t n_pool : { int64_t(32768), int64_t(131072) }) {
        const int64_t n_top = 512;
        for (int64_t n_head : { int64_t(4), int64_t(32) }) {
            for (ggml_type tk : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
                if (n_pool == 131072 && n_head == 32 && tk == GGML_TYPE_Q8_0) {
                    continue;
                }
                std::vector<float> h_q(128 * n_head);
                std::vector<float> h_w(n_head);
                fill_normal(h_q, rng, 0.3f);
                fill_normal(h_w, rng, 0.2f);
                std::vector<ggml_fp16_t> h_m(n_pool, ggml_fp32_to_fp16(0.0f));
                for (int64_t p = n_pool - 100; p < n_pool; ++p) {
                    h_m[p] = ggml_fp32_to_fp16(-INFINITY);
                }
                std::vector<float> h_k;
                build_clustered_keys(h_k, n_pool, 128, 64, 0.08f, rng);

                std::vector<float> s_base, s_louv;
                auto base_ids = run_indexer_topk(cuda_backend, tk, n_head, n_pool, n_top, h_q, h_k, h_w, h_m, false, &s_base);
                auto louv_ids = run_indexer_topk(cuda_backend, tk, n_head, n_pool, n_top, h_q, h_k, h_w, h_m, true, &s_louv);

                // Note: for n_head >= 16 and non-F32, baseline uses FP16 MMA whereas Louver uses F32 dot;
                // verify Louver F32 matches exact CPU/F32 reference or check recall/exactness for F32/n_head=4!
                if (tk == GGML_TYPE_F32 || n_head == 4) {
                    std::sort(base_ids.begin(), base_ids.end());
                    std::sort(louv_ids.begin(), louv_ids.end());
                    require(base_ids == louv_ids, "Louver top-k IDs mismatch vs baseline");
                } else {
                    // Compare Louver (F32) vs F32 baseline on quantized data? Check s_louv finite & non-pruned match!
                    std::set<int32_t> sb(base_ids.begin(), base_ids.end());
                    std::set<int32_t> sl(louv_ids.begin(), louv_ids.end());
                    int common = 0;
                    for (int32_t id : sb) {
                        if (sl.count(id)) { ++common; }
                    }
                    require(common >= n_top - 4, "Louver vs MMA F16 diverge beyond FP16 rounding");
                }
                std::printf("[PASS] test_louver_parity n_pool=%6lld n_head=%2lld type=%-4s\n",
                        (long long) n_pool, (long long) n_head, ggml_type_name(tk));
            }
        }
    }
}

static void bench_qsa_attention_and_indexer(ggml_backend_t cuda_backend) {
    std::mt19937 rng(777);
    std::printf("\n=== RTX 4090 QSA FlashAttention Benchmark (kv_rows vs dense kq_mask_override) ===\n");
    std::printf("%-16s | %-7s | %-5s | %-9s | %-9s | %-8s | %-11s | %-11s\n",
            "KV Mode", "n_kv", "n_tok", "dense_ms", "kvrows_ms", "speedup", "dense_mask", "kvrows_mask");
    std::printf("-----------------+---------+-------+-----------+-----------+----------+-------------+------------\n");

    const int64_t D = 256;
    const int64_t n_head = 32;
    const int64_t n_head_kv = 4;
    const int64_t kpool = 4;
    const int64_t n_top = 512; // n_sel = 2051, n_kv_rows = 2304
    const int64_t n_tail_extra = kpool - 1;
    const int64_t tail_slots = 64;

    const bool has_kvarn = backend_supports_kvarn(cuda_backend);
    for (int64_t n_kv : { int64_t(32768), int64_t(131072), int64_t(524288) }) {
        const int64_t n_pool = n_kv / kpool;
        std::vector<float> h_k(size_t(D) * n_head_kv * n_kv);
        std::vector<float> h_v(size_t(D) * n_head_kv * n_kv);
        fill_normal(h_k, rng, 0.2f);
        fill_normal(h_v, rng, 0.2f);

        std::vector<int32_t> h_pool_idxs(size_t(kpool) * n_pool);
        for (int64_t p = 0; p < n_pool; ++p) {
            for (int64_t k = 0; k < kpool; ++k) {
                h_pool_idxs[p * kpool + k] = int32_t(p * kpool + k);
            }
        }
        std::vector<int32_t> h_tail_cells(tail_slots);
        for (int64_t s = 0; s < tail_slots; ++s) {
            h_tail_cells[s] = int32_t(n_kv - tail_slots + s);
        }

        for (int64_t n_tokens : { int64_t(1), int64_t(128) }) {
            // At 512K x 128, dense kq_mask is 128 MiB F16 + 128 MiB F16 add/copy = fits in 24GB VRAM!
            std::vector<float> h_q(size_t(D) * n_head * n_tokens);
            fill_normal(h_q, rng, 0.2f);
            std::vector<float> h_score(size_t(n_pool) * n_tokens, 1.0f);
            std::vector<int32_t> h_top_k(size_t(n_top) * n_tokens);
            std::vector<int32_t> h_tail_idxs(size_t(n_tail_extra) * n_tokens);
            for (int64_t t = 0; t < n_tokens; ++t) {
                for (int64_t i = 0; i < n_top; ++i) {
                    h_top_k[t * n_top + i] = int32_t((i * 13 + t * 5) % n_pool);
                }
                for (int64_t k = 0; k < n_tail_extra; ++k) {
                    h_tail_idxs[t * n_tail_extra + k] = int32_t(n_kv - n_tail_extra + k);
                }
            }

            for (qsa_kv_mode mode : { QSA_KV_F16, QSA_KV_Q8_0, QSA_KV_KVARN4, QSA_KV_KVARN4_TAIL }) {
                if (!has_kvarn && (mode == QSA_KV_KVARN4 || mode == QSA_KV_KVARN4_TAIL)) {
                    continue;
                }
                if (n_kv == 524288 && n_tokens == 128 && (mode == QSA_KV_KVARN4 || mode == QSA_KV_KVARN4_TAIL)) {
                    // Also benchmark KVarN4 at 512K x 128; note k_raw_in is F32 512K*1024*4 = 2GB -> fits comfortably in 24GB!
                }
                double dense_ms = 0.0, kvrows_ms = 0.0;
                size_t dense_bytes = 0, kvrows_bytes = 0;
                const int iters = (n_tokens == 1) ? 20 : 5;
                run_qsa_attention_graph(cuda_backend, mode, false, D, n_head, n_head_kv, n_kv, n_tokens,
                        kpool, n_top, h_q, h_k, h_v, h_pool_idxs, h_top_k, h_score, h_tail_idxs,
                        tail_slots, h_tail_cells, &dense_ms, &dense_bytes, 3, iters);
                run_qsa_attention_graph(cuda_backend, mode, true, D, n_head, n_head_kv, n_kv, n_tokens,
                        kpool, n_top, h_q, h_k, h_v, h_pool_idxs, h_top_k, h_score, h_tail_idxs,
                        tail_slots, h_tail_cells, &kvrows_ms, &kvrows_bytes, 3, iters);

                std::printf("%-16s | %7lld | %5lld | %9.3f | %9.3f | %7.2fx | %8.2f MB | %8.2f MB\n",
                        qsa_kv_mode_name(mode), (long long) n_kv, (long long) n_tokens,
                        dense_ms, kvrows_ms, dense_ms / kvrows_ms,
                        dense_bytes / (1024.0 * 1024.0), kvrows_bytes / (1024.0 * 1024.0));
                std::fflush(stdout);
            }
        }
    }

    std::printf("\n=== RTX 4090 Lightning Indexer Benchmark (Baseline vs Louver Bounds, n_top=512, n_batch=1) ===\n");
    std::printf("%-6s | %-6s | %-7s | %-11s | %-10s | %-12s | %-11s | %-11s\n",
            "TypeK", "n_head", "n_pool", "Dist", "Base_ms", "LouverFly_ms", "LouvCach_ms", "Build_ms");
    std::printf("-------+--------+---------+-------------+------------+--------------+-------------+------------\n");

    for (int64_t n_pool : { int64_t(32768), int64_t(131072), int64_t(524288) }) {
        const int64_t n_top = 512;
        for (int64_t n_head : { int64_t(4), int64_t(32) }) {
            for (ggml_type tk : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
                for (bool clustered : { true, false }) {
                    std::vector<float> h_q(128 * n_head);
                    std::vector<float> h_w(n_head);
                    fill_normal(h_q, rng, 0.3f);
                    fill_normal(h_w, rng, 0.2f);
                    std::vector<ggml_fp16_t> h_m(n_pool, ggml_fp32_to_fp16(0.0f));
                    std::vector<float> h_k;
                    if (clustered) {
                        build_clustered_keys(h_k, n_pool, 128, 64, 0.05f, rng);
                    } else {
                        h_k.resize(size_t(n_pool) * 128);
                        fill_normal(h_k, rng, 0.5f);
                    }

                    ggml_init_params params = { 32 * 1024 * 1024, nullptr, true };
                    ggml_context * ctx = ggml_init(params);
                    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, n_head, 1, 1);
                    ggml_tensor * k = ggml_new_tensor_4d(ctx, tk, 128, 1, n_pool, 1);
                    ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_head, 1, 1, 1);
                    ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_pool, 1, 1, 1);
                    ggml_tensor * score = ggml_lightning_indexer(ctx, q, k, w, m);
                    ggml_cgraph * gf = ggml_new_graph(ctx);
                    ggml_build_forward_expand(gf, score);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda_backend);
                    require(buf != nullptr, "bench indexer alloc failed");

                    ggml_backend_tensor_set(q, h_q.data(), 0, ggml_nbytes(q));
                    std::vector<uint8_t> k_buf(ggml_nbytes(k));
                    quantize_rows(tk, h_k.data(), k_buf.data(), 128, n_pool);
                    ggml_backend_tensor_set(k, k_buf.data(), 0, ggml_nbytes(k));
                    ggml_backend_tensor_set(w, h_w.data(), 0, ggml_nbytes(w));
                    ggml_backend_tensor_set(m, h_m.data(), 0, ggml_nbytes(m));

                    set_env_var("BEEHIVE_INDEXER_LOUVER", "0");
                    const double base_ms = run_timed_ms(cuda_backend, gf, 5, 30);

                    double build_ms = 0.0, cached_ms = 0.0, onthefly_ms = 0.0;
#if defined(GGML_USE_CUDA) && defined(TEST_QSA_CUDA_BENCH)
                    require(ggml_cuda_lightning_indexer_louver_bench_cached(
                            cuda_backend, score, (int) n_top, 5, 30, &build_ms, &cached_ms, &onthefly_ms),
                            "louver bench failed");
#endif
                    std::printf("%-6s | %6lld | %7lld | %-11s | %10.4f | %12.4f | %11.4f | %10.4f\n",
                            ggml_type_name(tk), (long long) n_head, (long long) n_pool,
                            clustered ? "clustered" : "uniform",
                            base_ms, onthefly_ms, cached_ms, build_ms);
                    std::fflush(stdout);

                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                }
            }
        }
    }
}

static void test_kv_tier_batched_gather_and_clock_parity(ggml_backend_t backend, const char * bname) {
    std::mt19937 rng(2026);
    const int64_t D = 256;
    const int64_t n_head = 32;
    const int64_t n_head_kv = 4;
    const int64_t n_embd_gqa = D * n_head_kv;
    const int64_t n_kv = 4096;
    const int32_t page_size = 4;
    const int64_t n_res = 512;
    const int32_t n_pages = (int32_t) (n_kv / page_size);
    const int32_t n_slots = (int32_t) (n_res / page_size);
    const int64_t n_q = 512;
    const int64_t n_kv_sel = 256;
    const int64_t max_gather_rows = 16384;
    const float kq_scale = 1.0f / std::sqrt((float) D);

    std::vector<float> h_k_f32(size_t(n_embd_gqa) * n_kv);
    std::vector<float> h_v_f32(size_t(n_embd_gqa) * n_kv);
    fill_normal(h_k_f32, rng, 0.25f);
    fill_normal(h_v_f32, rng, 0.25f);

    std::vector<float> h_q(size_t(D) * n_head * n_q);
    fill_normal(h_q, rng, 0.25f);

    // Build kv_rows [n_kv_sel, n_q] mixing earlier host cells [0..3583], current staged cells [3584..4095], and -1 padding
    std::vector<int32_t> h_kv_rows(size_t(n_kv_sel) * n_q, -1);
    std::vector<ggml_fp16_t> h_mask(size_t(n_kv_sel) * n_q, ggml_fp32_to_fp16(-INFINITY));
    for (int64_t t = 0; t < n_q; ++t) {
        const int64_t cur_cell_limit = 3584 + t + 1;
        for (int64_t i = 0; i < 200; ++i) {
            int32_t cell = -1;
            if (i < 160) {
                cell = int32_t(((t * 17 + i * 29) % 896) * 4 + (i % 4)); // older host pages [0..3583]
            } else {
                const int64_t stage_off = (t + i * 3) % (t + 1);
                cell = int32_t(3584 + stage_off); // current ubatch staged cells!
            }
            if (cell >= 0 && cell < cur_cell_limit) {
                h_kv_rows[t * n_kv_sel + i] = cell;
                h_mask[t * n_kv_sel + i] = ggml_fp32_to_fp16(0.0f);
            }
        }
    }

    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t host_buft = (dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU)
            ? ggml_backend_dev_host_buffer_type(dev)
            : ggml_backend_cpu_buffer_type();
    if (!host_buft) {
        host_buft = ggml_backend_cpu_buffer_type();
    }

    for (ggml_type tk : { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_F8_E4M3 }) {
        // 1. Allocate pinned host KV and resident reference KV
        ggml_init_params hp = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx_host = ggml_init(hp);
        ggml_tensor * host_k = ggml_new_tensor_2d(ctx_host, tk, n_embd_gqa, n_kv);
        ggml_tensor * host_v = ggml_new_tensor_2d(ctx_host, tk, n_embd_gqa, n_kv);
        ggml_backend_buffer_t host_buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_host, host_buft);
        require(host_buf != nullptr, "failed to alloc pinned host KV buffer");
        ggml_backend_buffer_clear(host_buf, 0);

        const size_t row_bytes = ggml_row_size(tk, n_embd_gqa);
        std::vector<uint8_t> q_k_bytes(row_bytes * n_kv);
        std::vector<uint8_t> q_v_bytes(row_bytes * n_kv);
        quantize_rows(tk, h_k_f32.data(), q_k_bytes.data(), n_embd_gqa, n_kv);
        quantize_rows(tk, h_v_f32.data(), q_v_bytes.data(), n_embd_gqa, n_kv);
        // Copy only [0..3583] to host_k/v; [3584..4095] must come from staged prefill writeback!
        std::memcpy(host_k->data, q_k_bytes.data(), row_bytes * 3584);
        std::memcpy(host_v->data, q_v_bytes.data(), row_bytes * 3584);

        ggml_context * ctx_dev = ggml_init(hp);
        ggml_tensor * k_ref = ggml_new_tensor_4d(ctx_dev, tk, D, n_head_kv, n_kv, 1);
        ggml_tensor * v_ref = ggml_new_tensor_4d(ctx_dev, tk, D, n_head_kv, n_kv, 1);
        ggml_tensor * k_res = ggml_new_tensor_4d(ctx_dev, tk, D, n_head_kv, n_res, 1);
        ggml_tensor * v_res = ggml_new_tensor_4d(ctx_dev, tk, D, n_head_kv, n_res, 1);
        ggml_tensor * stage_k = ggml_new_tensor_2d(ctx_dev, tk, n_embd_gqa, n_q);
        ggml_tensor * stage_v = ggml_new_tensor_2d(ctx_dev, tk, n_embd_gqa, n_q);
        ggml_tensor * stage_idxs = ggml_new_tensor_1d(ctx_dev, GGML_TYPE_I64, n_q);
        ggml_tensor * gather_k = ggml_new_tensor_2d(ctx_dev, GGML_TYPE_F16, n_embd_gqa, max_gather_rows);
        ggml_tensor * gather_v = ggml_new_tensor_2d(ctx_dev, GGML_TYPE_F16, n_embd_gqa, max_gather_rows);
        ggml_tensor * tier_meta = ggml_new_tensor_1d(ctx_dev, GGML_TYPE_I32, 8 + n_pages + 4 * n_slots);
        ggml_backend_buffer_t dev_buf = ggml_backend_alloc_ctx_tensors(ctx_dev, backend);
        require(dev_buf != nullptr, "failed to alloc dev KV tier buffers");

        ggml_backend_tensor_set(k_ref, q_k_bytes.data(), 0, ggml_nbytes(k_ref));
        ggml_backend_tensor_set(v_ref, q_v_bytes.data(), 0, ggml_nbytes(v_ref));
        {
            std::vector<int64_t> s_idxs(n_q);
            std::iota(s_idxs.begin(), s_idxs.end(), 0);
            ggml_backend_tensor_set(stage_idxs, s_idxs.data(), 0, ggml_nbytes(stage_idxs));

            std::vector<int32_t> init_meta(8 + n_pages + 4 * n_slots, 0);
            init_meta[0] = n_pages;
            init_meta[1] = n_slots;
            init_meta[5] = page_size;
            std::fill(init_meta.begin() + 8, init_meta.begin() + 8 + n_pages + n_slots, -1);
            ggml_backend_tensor_set(tier_meta, init_meta.data(), 0, ggml_nbytes(tier_meta));
        }

        // 2. Reference resident graph (n_q = 512 over full k_ref/v_ref)
        auto run_ref = [&](int64_t n_q_run, const float * q_ptr, const int32_t * rows_ptr, const ggml_fp16_t * mask_ptr) {
            ggml_init_params gp = { 32 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(gp);
            ggml_tensor * q_in   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_head, n_q_run);
            ggml_tensor * rows   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv_sel, n_q_run);
            ggml_tensor * mask   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv_sel, 1, 1, n_q_run);
            ggml_tensor * q_4d   = ggml_view_4d(ctx, q_in, D, n_head, 1, n_q_run, q_in->nb[1], q_in->nb[2], q_in->nb[2], 0);
            ggml_tensor * q_perm = ggml_permute(ctx, q_4d, 0, 2, 1, 3);
            ggml_tensor * k_perm = ggml_permute(ctx, k_ref, 0, 2, 1, 3);
            ggml_tensor * v_perm = ggml_permute(ctx, v_ref, 0, 2, 1, 3);
            ggml_tensor * attn   = ggml_flash_attn_ext_rows(ctx, q_perm, k_perm, v_perm, mask, rows, kq_scale, 0.0f, 0.0f);
            ggml_prec_set_acc(attn, GGML_PREC_F32);
            ggml_tensor * out    = ggml_reshape_2d(ctx, attn, D * n_head, n_q_run);
            ggml_cgraph * gf     = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            require(buf != nullptr, "ref alloc failed");
            ggml_backend_tensor_set(q_in, q_ptr, 0, ggml_nbytes(q_in));
            ggml_backend_tensor_set(rows, rows_ptr, 0, ggml_nbytes(rows));
            ggml_backend_tensor_set(mask, mask_ptr, 0, ggml_nbytes(mask));
            require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "ref graph failed");
            ggml_backend_synchronize(backend);
            std::vector<float> res(size_t(D) * n_head * n_q_run);
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };

        auto ref_pp = run_ref(n_q, h_q.data(), h_kv_rows.data(), h_mask.data());

        // 3. Staged prefill writeback (submode=1) + batched gather (submode=3)
        struct plan_hdr_t {
            int64_t magic;
            int64_t n_tokens;
            int64_t is_contig;
            int64_t contig_host_start;
            int64_t n_runs;
            int64_t runs_ptr;
        };
        std::vector<int64_t> runs = { 3584, 0, n_q };
        plan_hdr_t plan = { 0x4B5654504C414E31LL, n_q, 1, 3584, 1, (int64_t) (uintptr_t) runs.data() };
        const int32_t flags = (int32_t(tk) & 0xFF) | ((int32_t(tk) & 0xFF) << 8) | (1 << 16);
        const uint64_t plan_addr = (uint64_t) (uintptr_t) &plan;

        std::vector<float> got_pp(size_t(D) * n_head * n_q);
        {
            ggml_init_params gp = { 32 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(gp);
            ggml_tensor * q_in   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_head, n_q);
            ggml_tensor * k_cur  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_head_kv, n_q);
            ggml_tensor * v_cur  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_head_kv, n_q);
            ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_q);
            ggml_tensor * rows   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv_sel, n_q);
            ggml_tensor * mask   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv_sel, 1, 1, n_q);

            ggml_tensor * k_w = ggml_set_rows(ctx, stage_k, ggml_view_2d(ctx, k_cur, n_embd_gqa, n_q, k_cur->nb[2], 0), stage_idxs);
            ggml_tensor * v_w = ggml_set_rows(ctx, stage_v, ggml_view_2d(ctx, v_cur, n_embd_gqa, n_q, v_cur->nb[2], 0), stage_idxs);
            ggml_tensor * wb  = ggml_kv_tier_resolve(ctx, k_idxs, stage_k, stage_v, host_k, host_v, tier_meta, stage_idxs, k_w, v_w, 1, page_size);
            std::memcpy(&wb->op_params[3], &flags, sizeof(int32_t));
            std::memcpy(&wb->op_params[14], &plan_addr, sizeof(uint64_t));

            ggml_tensor * compact_rows = ggml_kv_tier_resolve(ctx, rows, gather_k, gather_v, host_k, host_v, tier_meta, stage_k, wb, stage_v, 2, page_size);
            const int32_t sub3 = 3;
            std::memcpy(&compact_rows->op_params[1], &sub3, sizeof(int32_t));
            std::memcpy(&compact_rows->op_params[3], &flags, sizeof(int32_t));
            std::memcpy(&compact_rows->op_params[14], &plan_addr, sizeof(uint64_t));

            ggml_tensor * gk_4d = ggml_view_4d(ctx, gather_k, D, n_head_kv, max_gather_rows, 1,
                    ggml_row_size(GGML_TYPE_F16, D), ggml_row_size(GGML_TYPE_F16, n_embd_gqa),
                    ggml_row_size(GGML_TYPE_F16, n_embd_gqa * max_gather_rows), 0);
            ggml_tensor * gv_4d = ggml_view_4d(ctx, gather_v, D, n_head_kv, max_gather_rows, 1,
                    ggml_row_size(GGML_TYPE_F16, D), ggml_row_size(GGML_TYPE_F16, n_embd_gqa),
                    ggml_row_size(GGML_TYPE_F16, n_embd_gqa * max_gather_rows), 0);
            ggml_tensor * q_4d   = ggml_view_4d(ctx, q_in, D, n_head, 1, n_q, q_in->nb[1], q_in->nb[2], q_in->nb[2], 0);
            ggml_tensor * q_perm = ggml_permute(ctx, q_4d, 0, 2, 1, 3);
            ggml_tensor * k_perm = ggml_permute(ctx, gk_4d, 0, 2, 1, 3);
            ggml_tensor * v_perm = ggml_permute(ctx, gv_4d, 0, 2, 1, 3);
            ggml_tensor * attn   = ggml_flash_attn_ext_rows(ctx, q_perm, k_perm, v_perm, mask, compact_rows, kq_scale, 0.0f, 0.0f);
            ggml_prec_set_acc(attn, GGML_PREC_F32);
            ggml_tensor * out    = ggml_reshape_2d(ctx, attn, D * n_head, n_q);

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, wb);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            require(buf != nullptr, "tiered prefill alloc failed");

            ggml_backend_tensor_set(q_in, h_q.data(), 0, ggml_nbytes(q_in));
            ggml_backend_tensor_set(k_cur, h_k_f32.data() + size_t(3584) * n_embd_gqa, 0, ggml_nbytes(k_cur));
            ggml_backend_tensor_set(v_cur, h_v_f32.data() + size_t(3584) * n_embd_gqa, 0, ggml_nbytes(v_cur));
            std::vector<int64_t> h_k_idxs(n_q);
            std::iota(h_k_idxs.begin(), h_k_idxs.end(), 3584);
            ggml_backend_tensor_set(k_idxs, h_k_idxs.data(), 0, ggml_nbytes(k_idxs));
            ggml_backend_tensor_set(rows, h_kv_rows.data(), 0, ggml_nbytes(rows));
            ggml_backend_tensor_set(mask, h_mask.data(), 0, ggml_nbytes(mask));

            require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "tiered prefill compute failed");
            ggml_backend_synchronize(backend);
            ggml_backend_tensor_get(out, got_pp.data(), 0, ggml_nbytes(out));

            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }

        double err2 = 0.0, ref2 = 0.0;
        float max_err = 0.0f;
        for (size_t i = 0; i < ref_pp.size(); ++i) {
            require(std::isfinite(got_pp[i]), "non-finite output in tiered prefill gather");
            const double d = double(ref_pp[i]) - double(got_pp[i]);
            err2 += d * d;
            ref2 += double(ref_pp[i]) * double(ref_pp[i]);
            max_err = std::max(max_err, (float) std::fabs(d));
        }
        const double nmse_pp = err2 / std::max(ref2, 1e-12);
        std::printf("[PARITY] %-6s kv_tier submode=3 %-8s n_q=%lld nmse=%.3e max_abs=%.6g\n",
                bname, ggml_type_name(tk), (long long) n_q, nmse_pp, max_err);
        require(nmse_pp <= 1.0e-5, "kv_tier prefill gather NMSE exceeded 1e-5");

        // 4. Decode steps (n_q = 1 and n_q = 8) forcing single-CTA block_scan CLOCK evictions!
        // Note: wait on kv_copy_stream happens automatically inside submode=0/2!
        for (int step = 0; step < 6; ++step) {
            const int64_t n_q_dec = (step < 4) ? 1 : 8;
            std::vector<float> h_q_dec(size_t(D) * n_head * n_q_dec);
            fill_normal(h_q_dec, rng, 0.25f);
            std::vector<int32_t> h_rows_dec(size_t(n_kv_sel) * n_q_dec, -1);
            std::vector<ggml_fp16_t> h_mask_dec(size_t(n_kv_sel) * n_q_dec, ggml_fp32_to_fp16(-INFINITY));
            for (int64_t t = 0; t < n_q_dec; ++t) {
                for (int64_t i = 0; i < 48; ++i) {
                    // Stride through all 1024 pages across steps so CLOCK evicts & wraps around 128 slots
                    // (keep total unique pages per step <= 96 so the step's working set fits in n_slots=128)
                    const int32_t p = (int32_t) ((step * 67 + (t & 1) + i * 3) % n_pages);
                    h_rows_dec[t * n_kv_sel + i] = p * page_size + (int32_t) (i % page_size);
                    h_mask_dec[t * n_kv_sel + i] = ggml_fp32_to_fp16(0.0f);
                }
            }
            auto ref_dec = run_ref(n_q_dec, h_q_dec.data(), h_rows_dec.data(), h_mask_dec.data());

            ggml_init_params gp = { 32 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(gp);
            ggml_tensor * q_in   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_head, n_q_dec);
            ggml_tensor * k_cur  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_head_kv, n_q_dec);
            ggml_tensor * v_cur  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_head_kv, n_q_dec);
            ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_q_dec);
            ggml_tensor * rows   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv_sel, n_q_dec);
            ggml_tensor * mask   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv_sel, 1, 1, n_q_dec);

            ggml_tensor * k_res_2d = ggml_view_2d(ctx, k_res, n_embd_gqa, n_res, ggml_row_size(tk, n_embd_gqa), 0);
            ggml_tensor * v_res_2d = ggml_view_2d(ctx, v_res, n_embd_gqa, n_res, ggml_row_size(tk, n_embd_gqa), 0);
            ggml_tensor * slot_w   = ggml_kv_tier_resolve(ctx, k_idxs, k_res_2d, v_res_2d, host_k, host_v, tier_meta, nullptr, nullptr, nullptr, 0, page_size);
            ggml_tensor * k_w      = ggml_set_rows(ctx, k_res_2d, ggml_view_2d(ctx, k_cur, n_embd_gqa, n_q_dec, k_cur->nb[2], 0), slot_w);
            ggml_tensor * v_w      = ggml_set_rows(ctx, v_res_2d, ggml_view_2d(ctx, v_cur, n_embd_gqa, n_q_dec, v_cur->nb[2], 0), slot_w);
            ggml_tensor * wb       = ggml_kv_tier_resolve(ctx, k_idxs, k_res_2d, v_res_2d, host_k, host_v, tier_meta, slot_w, k_w, v_w, 1, page_size);
            ggml_tensor * slot_r   = ggml_kv_tier_resolve(ctx, rows, k_res_2d, v_res_2d, host_k, host_v, tier_meta, nullptr, wb, nullptr, 2, page_size);

            ggml_tensor * q_4d   = ggml_view_4d(ctx, q_in, D, n_head, 1, n_q_dec, q_in->nb[1], q_in->nb[2], q_in->nb[2], 0);
            ggml_tensor * q_perm = ggml_permute(ctx, q_4d, 0, 2, 1, 3);
            ggml_tensor * k_perm = ggml_permute(ctx, k_res, 0, 2, 1, 3);
            ggml_tensor * v_perm = ggml_permute(ctx, v_res, 0, 2, 1, 3);
            ggml_tensor * attn   = ggml_flash_attn_ext_rows(ctx, q_perm, k_perm, v_perm, mask, slot_r, kq_scale, 0.0f, 0.0f);
            ggml_prec_set_acc(attn, GGML_PREC_F32);
            ggml_tensor * out    = ggml_reshape_2d(ctx, attn, D * n_head, n_q_dec);

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, wb);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            require(buf != nullptr, "tiered decode alloc failed");

            const int64_t write_cell = 3584 + (step % 4) * 8;
            ggml_backend_tensor_set(q_in, h_q_dec.data(), 0, ggml_nbytes(q_in));
            ggml_backend_tensor_set(k_cur, h_k_f32.data() + size_t(write_cell) * n_embd_gqa, 0, ggml_nbytes(k_cur));
            ggml_backend_tensor_set(v_cur, h_v_f32.data() + size_t(write_cell) * n_embd_gqa, 0, ggml_nbytes(v_cur));
            std::vector<int64_t> w_idxs(n_q_dec);
            std::iota(w_idxs.begin(), w_idxs.end(), write_cell);
            ggml_backend_tensor_set(k_idxs, w_idxs.data(), 0, ggml_nbytes(k_idxs));
            ggml_backend_tensor_set(rows, h_rows_dec.data(), 0, ggml_nbytes(rows));
            ggml_backend_tensor_set(mask, h_mask_dec.data(), 0, ggml_nbytes(mask));

            require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "tiered decode compute failed");
            ggml_backend_synchronize(backend);
            std::vector<float> got_dec(size_t(D) * n_head * n_q_dec);
            ggml_backend_tensor_get(out, got_dec.data(), 0, ggml_nbytes(out));

            ggml_backend_buffer_free(buf);
            ggml_free(ctx);

            double d_err2 = 0.0, d_ref2 = 0.0;
            for (size_t i = 0; i < ref_dec.size(); ++i) {
                require(std::isfinite(got_dec[i]), "non-finite output in tiered decode");
                const double d = double(ref_dec[i]) - double(got_dec[i]);
                d_err2 += d * d;
                d_ref2 += double(ref_dec[i]) * double(ref_dec[i]);
            }
            const double nmse_dec = d_err2 / std::max(d_ref2, 1e-12);
            if (nmse_dec > 1.0e-5 || step == 5) {
                std::printf("[PARITY] %-6s kv_tier CLOCK     %-8s step=%d n_q=%lld nmse=%.3e\n",
                        bname, ggml_type_name(tk), step, (long long) n_q_dec, nmse_dec);
            }
            require(nmse_dec <= 1.0e-5, "kv_tier decode CLOCK NMSE exceeded 1e-5");
        }

        ggml_backend_buffer_free(dev_buf);
        ggml_free(ctx_dev);
        ggml_backend_buffer_free(host_buf);
        ggml_free(ctx_host);
    }
}

static void bench_kv_tier_batched_gather(ggml_backend_t cuda_backend) {
    std::mt19937 rng(9001);
    const int64_t D = 256;
    const int64_t n_head = 32;
    const int64_t n_head_kv = 4;
    const int64_t n_embd_gqa = D * n_head_kv;
    const int64_t n_kv = 131072;
    const int32_t page_size = 4;
    const int64_t n_res = 32768;
    const int32_t n_pages = (int32_t) (n_kv / page_size);
    const int32_t n_slots = (int32_t) (n_res / page_size);
    const int64_t n_q = 512;
    const int64_t n_kv_sel = 2304;
    const int64_t max_gather_rows = 65536;
    const float kq_scale = 1.0f / std::sqrt((float) D);

    std::printf("\n=== RTX 4090 kv_tier Prefill Benchmark (submode=3 Batched Gather vs q_chunk=14 Serial CLOCK, 128K ctx, n_q=512) ===\n");
    std::printf("%-8s | %-11s | %-11s | %-8s\n", "KV Type", "serial_ms", "gather_ms", "speedup");
    std::printf("---------+-------------+-------------+---------\n");

    ggml_backend_dev_t dev = ggml_backend_get_device(cuda_backend);
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    require(host_buft != nullptr, "host buft required for bench");

    std::vector<float> h_q(size_t(D) * n_head * n_q);
    fill_normal(h_q, rng, 0.2f);
    // Simulate realistic overlapping QSA pool selections (~8000 unique pages across 512 queries)
    std::vector<int32_t> h_kv_rows(size_t(n_kv_sel) * n_q, -1);
    std::vector<ggml_fp16_t> h_mask(size_t(n_kv_sel) * n_q, ggml_fp32_to_fp16(-INFINITY));
    for (int64_t t = 0; t < n_q; ++t) {
        for (int64_t i = 0; i < 2048; ++i) {
            const int32_t p = (int32_t) (((i / 4) * 13 + (t / 8) * 37) % 12000);
            h_kv_rows[t * n_kv_sel + i] = p * page_size + (int32_t) (i % 4);
            h_mask[t * n_kv_sel + i] = ggml_fp32_to_fp16(0.0f);
        }
    }

    for (ggml_type tk : { GGML_TYPE_Q8_0, GGML_TYPE_F8_E4M3, GGML_TYPE_F16 }) {
        ggml_init_params hp = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx_host = ggml_init(hp);
        ggml_tensor * host_k = ggml_new_tensor_2d(ctx_host, tk, n_embd_gqa, n_kv);
        ggml_tensor * host_v = ggml_new_tensor_2d(ctx_host, tk, n_embd_gqa, n_kv);
        ggml_backend_buffer_t host_buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_host, host_buft);
        require(host_buf != nullptr, "bench host alloc failed");
        ggml_backend_buffer_clear(host_buf, 0);

        ggml_context * ctx_dev = ggml_init(hp);
        ggml_tensor * k_res     = ggml_new_tensor_4d(ctx_dev, tk, D, n_head_kv, n_res, 1);
        ggml_tensor * v_res     = ggml_new_tensor_4d(ctx_dev, tk, D, n_head_kv, n_res, 1);
        ggml_tensor * gather_k  = ggml_new_tensor_2d(ctx_dev, GGML_TYPE_F16, n_embd_gqa, max_gather_rows);
        ggml_tensor * gather_v  = ggml_new_tensor_2d(ctx_dev, GGML_TYPE_F16, n_embd_gqa, max_gather_rows);
        ggml_tensor * tier_meta = ggml_new_tensor_1d(ctx_dev, GGML_TYPE_I32, 8 + n_pages + 4 * n_slots);
        ggml_backend_buffer_t dev_buf = ggml_backend_alloc_ctx_tensors(ctx_dev, cuda_backend);
        require(dev_buf != nullptr, "bench dev alloc failed");

        std::vector<int32_t> init_meta(8 + n_pages + 4 * n_slots, 0);
        init_meta[0] = n_pages;
        init_meta[1] = n_slots;
        init_meta[5] = page_size;
        std::fill(init_meta.begin() + 8, init_meta.begin() + 8 + n_pages + n_slots, -1);
        ggml_backend_tensor_set(tier_meta, init_meta.data(), 0, ggml_nbytes(tier_meta));

        double serial_ms = 0.0, gather_ms = 0.0;
        // Old serial q_chunk = 14 loop
        {
            ggml_init_params gp = { 64 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(gp);
            ggml_tensor * q_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_head, n_q);
            ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv_sel, n_q);
            ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv_sel, 1, 1, n_q);
            ggml_tensor * k_res_2d = ggml_view_2d(ctx, k_res, n_embd_gqa, n_res, ggml_row_size(tk, n_embd_gqa), 0);
            ggml_tensor * v_res_2d = ggml_view_2d(ctx, v_res, n_embd_gqa, n_res, ggml_row_size(tk, n_embd_gqa), 0);

            const int64_t q_chunk = 14;
            ggml_tensor * dep = nullptr;
            ggml_tensor * cur = nullptr;
            for (int64_t t0 = 0; t0 < n_q; t0 += q_chunk) {
                const int64_t tc = std::min(q_chunk, n_q - t0);
                ggml_tensor * q_c    = ggml_view_4d(ctx, q_in, D, n_head, 1, tc, q_in->nb[1], q_in->nb[2], q_in->nb[2], size_t(t0) * q_in->nb[2]);
                ggml_tensor * rows_c = ggml_view_2d(ctx, rows, n_kv_sel, tc, rows->nb[1], size_t(t0) * rows->nb[1]);
                ggml_tensor * mask_c = ggml_view_4d(ctx, mask, n_kv_sel, 1, 1, tc, mask->nb[1], mask->nb[2], mask->nb[3], size_t(t0) * mask->nb[3]);
                ggml_tensor * slot_r = ggml_kv_tier_resolve(ctx, rows_c, k_res_2d, v_res_2d, host_k, host_v, tier_meta, nullptr, dep, nullptr, 2, page_size);
                ggml_tensor * q_perm = ggml_permute(ctx, q_c, 0, 2, 1, 3);
                ggml_tensor * k_perm = ggml_permute(ctx, k_res, 0, 2, 1, 3);
                ggml_tensor * v_perm = ggml_permute(ctx, v_res, 0, 2, 1, 3);
                ggml_tensor * attn_c = ggml_flash_attn_ext_rows(ctx, q_perm, k_perm, v_perm, mask_c, slot_r, kq_scale, 0.0f, 0.0f);
                ggml_tensor * cur_c  = ggml_reshape_2d(ctx, attn_c, D * n_head, tc);
                dep = cur_c;
                cur = cur ? ggml_concat(ctx, cur, cur_c, 1) : cur_c;
            }
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2048, false);
            ggml_build_forward_expand(gf, cur);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda_backend);
            require(buf != nullptr, "bench serial alloc failed");
            ggml_backend_tensor_set(q_in, h_q.data(), 0, ggml_nbytes(q_in));
            ggml_backend_tensor_set(rows, h_kv_rows.data(), 0, ggml_nbytes(rows));
            ggml_backend_tensor_set(mask, h_mask.data(), 0, ggml_nbytes(mask));
            serial_ms = run_timed_ms(cuda_backend, gf, 1, 5);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }

        // New submode=3 deduplicated batched gather
        {
            ggml_init_params gp = { 32 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(gp);
            ggml_tensor * q_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_head, n_q);
            ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv_sel, n_q);
            ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv_sel, 1, 1, n_q);
            ggml_tensor * compact_r = ggml_kv_tier_resolve(ctx, rows, gather_k, gather_v, host_k, host_v, tier_meta, nullptr, nullptr, nullptr, 2, page_size);
            const int32_t sub3 = 3;
            std::memcpy(&compact_r->op_params[1], &sub3, sizeof(int32_t));
            const int32_t flags = (int32_t(tk) & 0xFF) | ((int32_t(tk) & 0xFF) << 8);
            std::memcpy(&compact_r->op_params[3], &flags, sizeof(int32_t));
            ggml_tensor * gk_4d = ggml_view_4d(ctx, gather_k, D, n_head_kv, max_gather_rows, 1,
                    ggml_row_size(GGML_TYPE_F16, D), ggml_row_size(GGML_TYPE_F16, n_embd_gqa),
                    ggml_row_size(GGML_TYPE_F16, n_embd_gqa * max_gather_rows), 0);
            ggml_tensor * gv_4d = ggml_view_4d(ctx, gather_v, D, n_head_kv, max_gather_rows, 1,
                    ggml_row_size(GGML_TYPE_F16, D), ggml_row_size(GGML_TYPE_F16, n_embd_gqa),
                    ggml_row_size(GGML_TYPE_F16, n_embd_gqa * max_gather_rows), 0);
            ggml_tensor * q_4d   = ggml_view_4d(ctx, q_in, D, n_head, 1, n_q, q_in->nb[1], q_in->nb[2], q_in->nb[2], 0);
            ggml_tensor * q_perm = ggml_permute(ctx, q_4d, 0, 2, 1, 3);
            ggml_tensor * k_perm = ggml_permute(ctx, gk_4d, 0, 2, 1, 3);
            ggml_tensor * v_perm = ggml_permute(ctx, gv_4d, 0, 2, 1, 3);
            ggml_tensor * attn   = ggml_flash_attn_ext_rows(ctx, q_perm, k_perm, v_perm, mask, compact_r, kq_scale, 0.0f, 0.0f);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, attn);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda_backend);
            require(buf != nullptr, "bench gather alloc failed");
            ggml_backend_tensor_set(q_in, h_q.data(), 0, ggml_nbytes(q_in));
            ggml_backend_tensor_set(rows, h_kv_rows.data(), 0, ggml_nbytes(rows));
            ggml_backend_tensor_set(mask, h_mask.data(), 0, ggml_nbytes(mask));
            gather_ms = run_timed_ms(cuda_backend, gf, 1, 5);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }

        std::printf("%-8s | %11.3f | %11.3f | %7.2fx\n",
                ggml_type_name(tk), serial_ms, gather_ms, serial_ms / std::max(gather_ms, 1e-6));
        std::fflush(stdout);

        ggml_backend_buffer_free(dev_buf);
        ggml_free(ctx_dev);
        ggml_backend_buffer_free(host_buf);
        ggml_free(ctx_host);
    }
}

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool run_bench = true;
    bool kv_tier_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) {
            run_bench = false;
        } else if (std::strcmp(argv[i], "--kv-tier-only") == 0) {
            kv_tier_only = true;
        }
    }

    ggml_backend_t cpu_backend = ggml_backend_cpu_init();
    require(cpu_backend != nullptr, "failed to init CPU backend");
    ggml_backend_cpu_set_n_threads(cpu_backend, 4);

    if (!kv_tier_only) {
        test_top_k_rows_and_masks(cpu_backend, "CPU");
        test_qsa_attention_parity(cpu_backend, "CPU");
    }
    test_kv_tier_batched_gather_and_clock_parity(cpu_backend, "CPU");

#ifdef GGML_USE_CUDA
    if (ggml_backend_cuda_get_device_count() > 0) {
        ggml_backend_t cuda_backend = ggml_backend_cuda_init(0);
        require(cuda_backend != nullptr, "failed to init CUDA backend");

        if (!kv_tier_only) {
            test_top_k_rows_and_masks(cuda_backend, "CUDA0");
            test_qsa_attention_parity(cuda_backend, "CUDA0");
        }
        test_kv_tier_batched_gather_and_clock_parity(cuda_backend, "CUDA0");
        if (!kv_tier_only) {
            test_louver_indexer_parity(cuda_backend);
        }

        if (run_bench) {
            if (!kv_tier_only) {
                bench_qsa_attention_and_indexer(cuda_backend);
            }
            bench_kv_tier_batched_gather(cuda_backend);
        }

        ggml_backend_free(cuda_backend);
    } else {
        std::printf("No CUDA devices found; skipped CUDA tests\n");
    }
#endif

    ggml_backend_free(cpu_backend);
    std::printf("\nALL test-qsa-kv-rows CHECKS PASSED\n");
    return 0;
}
