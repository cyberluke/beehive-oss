#include "wukong-louver.h"
#include "llama-kv-cache-louver.h"
#include "llama-kvarn.h"
#include "llama-hparams.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

// ============================================================================
// Synthetic Clustered KV Generator + Exact KVarN4 / Q8_0 / Q4_0 / F16 Quantizers
// ============================================================================

struct kv_dataset {
    uint32_t n_tokens = 0;
    uint32_t dim      = 0;
    std::vector<float> k_true;      // [n_tokens * dim]
    std::vector<float> v_true;      // [n_tokens * dim]
    std::vector<float> k_rot_true;  // [n_tokens * dim]
    std::vector<float> v_rot_true;  // [n_tokens * dim]
};

// Generate realistic LLM KV cache keys with topic blocks + RoPE-like phases + outlier channels
static kv_dataset generate_clustered_kv(uint32_t n_tokens, uint32_t dim, uint32_t seed) {
    kv_dataset ds;
    ds.n_tokens = n_tokens;
    ds.dim      = dim;
    ds.k_true.resize(size_t(n_tokens) * dim);
    ds.v_true.resize(size_t(n_tokens) * dim);
    ds.k_rot_true.resize(size_t(n_tokens) * dim);
    ds.v_rot_true.resize(size_t(n_tokens) * dim);

    std::mt19937 rng(seed);
    std::normal_distribution<float> norm01(0.0f, 1.0f);

    const uint32_t topic_len = 64;
    const uint32_t n_topics  = std::max<uint32_t>(1, (n_tokens + topic_len - 1) / topic_len);
    std::vector<float> topic_centers(size_t(n_topics) * dim);
    for (uint32_t tp = 0; tp < n_topics; ++tp) {
        // Distinct topic directions across subspaces (realistic semantic/RoPE clusters, ||c|| ~ 16)
        const uint32_t slot = tp % (dim / 4);
        for (uint32_t d = 0; d < dim; ++d) {
            float base = norm01(rng) * 0.6f;
            if ((d / 4) == slot) {
                base += 8.0f * ((tp & 1u) ? 1.0f : -1.0f);
            }
            // Simulate LLM outlier channel in dims 0, 1 (strong reason why KVarN rotates!)
            if (d < 2) {
                base *= 3.0f;
            }
            topic_centers[size_t(tp) * dim + d] = base;
        }
    }

    for (uint32_t t = 0; t < n_tokens; ++t) {
        const uint32_t tp = t / topic_len;
        const float * tc = topic_centers.data() + size_t(tp) * dim;
        float * kt = ds.k_true.data() + size_t(t) * dim;
        float * vt = ds.v_true.data() + size_t(t) * dim;
        for (uint32_t d = 0; d < dim; ++d) {
            kt[d] = tc[d] + norm01(rng) * 0.08f;
            vt[d] = norm01(rng) * 0.50f + ((d == (tp % dim)) ? 1.5f : 0.0f);
        }
        wukong_louver_hadamard_f32(ds.k_rot_true.data() + size_t(t) * dim, kt, int(dim));
        wukong_louver_hadamard_f32(ds.v_rot_true.data() + size_t(t) * dim, vt, int(dim));
    }
    return ds;
}

static void make_aligned_query(
        const kv_dataset & ds,
        uint32_t target_cluster_idx,
        uint32_t block_size,
        float * q_out,
        uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0.0f, 0.05f);
    const uint32_t tok = std::min(ds.n_tokens - 1, target_cluster_idx * block_size + block_size / 2);
    const float * kt = ds.k_true.data() + size_t(tok) * ds.dim;
    for (uint32_t d = 0; d < ds.dim; ++d) {
        q_out[d] = kt[d] + noise(rng);
    }
}

// Quantize 128-token rotated K and V groups into separate KVarN4 records matching ops.cpp layout
struct kvarn_records_bundle {
    int record_dim = 128;
    int n_slices   = 1;
    int bits       = 4;
    size_t k_rec_bytes = 0;
    size_t v_rec_bytes = 0;
    uint32_t n_groups  = 0;
    std::vector<std::vector<uint8_t>> k_slices; // [n_slices][n_groups * k_rec_bytes]
    std::vector<std::vector<uint8_t>> v_slices; // [n_slices][n_groups * v_rec_bytes]
    std::vector<const uint8_t *> k_slice_ptrs;
    std::vector<const uint8_t *> v_slice_ptrs;
    std::vector<float> k_rot_deq;               // [n_tokens * dim]
    std::vector<float> v_rot_deq;               // [n_tokens * dim]
};

static kvarn_records_bundle encode_kvarn4_records(
        const float * k_rot,
        const float * v_rot,
        uint32_t n_tokens,
        int dim) {
    kvarn_records_bundle b;
    b.record_dim = (dim == 64) ? 64 : 128;
    b.n_slices   = dim / b.record_dim;
    b.bits       = 4;
    const auto k_ly = llama_kvarn_make_record_layout(b.record_dim, 4, false);
    const auto v_ly = llama_kvarn_make_record_layout(b.record_dim, 4, true);
    b.k_rec_bytes = k_ly.record_bytes;
    b.v_rec_bytes = v_ly.record_bytes;
    b.n_groups    = (n_tokens + 127u) / 128u;
    b.k_slices.resize(b.n_slices);
    b.v_slices.resize(b.n_slices);
    b.k_slice_ptrs.resize(b.n_slices);
    b.v_slice_ptrs.resize(b.n_slices);
    b.k_rot_deq.resize(size_t(n_tokens) * dim);
    b.v_rot_deq.resize(size_t(n_tokens) * dim);

    for (int s = 0; s < b.n_slices; ++s) {
        b.k_slices[s].assign(size_t(b.n_groups) * b.k_rec_bytes, 0);
        b.v_slices[s].assign(size_t(b.n_groups) * b.v_rec_bytes, 0);
        b.k_slice_ptrs[s] = b.k_slices[s].data();
        b.v_slice_ptrs[s] = b.v_slices[s].data();
    }

    auto quant_tile = [&](const float * tile, int rows, int cols, size_t payload_bytes,
                          size_t scale_off, size_t zp_off, size_t other_off, uint8_t * rec,
                          std::vector<float> & out_deq) {
        // Simple 2-step row/col variance balancing + 4-bit packing
        std::vector<float> s_row(rows, 1.0f), s_col(cols, 1.0f);
        for (int c = 0; c < cols; ++c) {
            double ss = 0.0;
            for (int r = 0; r < rows; ++r) {
                ss += double(tile[r * cols + c]) * tile[r * cols + c];
            }
            s_col[c] = float(std::clamp(std::sqrt(ss / rows), 1e-3, 1e3));
        }
        std::vector<float> bal(size_t(rows) * cols);
        for (int r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (int c = 0; c < cols; ++c) {
                const float v = tile[r * cols + c] / s_col[c];
                bal[r * cols + c] = v;
                ss += double(v) * v;
            }
            s_row[r] = float(std::clamp(std::sqrt(ss / cols), 1e-3, 1e3));
            for (int c = 0; c < cols; ++c) {
                bal[r * cols + c] /= s_row[r];
            }
        }
        std::vector<uint8_t> q(size_t(rows) * cols, 0);
        ggml_fp16_t * sc_p  = (ggml_fp16_t *) (rec + scale_off);
        ggml_fp16_t * zp_p  = (ggml_fp16_t *) (rec + zp_off);
        ggml_fp16_t * oth_p = (ggml_fp16_t *) (rec + other_off);
        for (int c = 0; c < cols; ++c) {
            oth_p[c] = ggml_fp32_to_fp16(s_col[c]);
        }
        for (int r = 0; r < rows; ++r) {
            float lo = bal[r * cols], hi = bal[r * cols];
            for (int c = 1; c < cols; ++c) {
                lo = std::min(lo, bal[r * cols + c]);
                hi = std::max(hi, bal[r * cols + c]);
            }
            const float sc = std::max((hi - lo) / 15.0f, 1e-10f);
            sc_p[r] = ggml_fp32_to_fp16(s_row[r] * sc);
            zp_p[r] = ggml_fp32_to_fp16(s_row[r] * lo);
            const float sc_q = ggml_fp16_to_fp32(sc_p[r]);
            const float zp_q = ggml_fp16_to_fp32(zp_p[r]);
            for (int c = 0; c < cols; ++c) {
                const int qi = std::clamp(int(std::lround((bal[r * cols + c] - lo) / sc)), 0, 15);
                q[r * cols + c] = uint8_t(qi);
                out_deq[r * cols + c] = (float(qi) * sc_q + zp_q) * ggml_fp16_to_fp32(oth_p[c]);
            }
        }
        for (size_t i = 0; i < payload_bytes; ++i) {
            rec[i] = uint8_t((q[2 * i] & 0x0Fu) | ((q[2 * i + 1] & 0x0Fu) << 4));
        }
    };

    std::vector<float> k_tile(size_t(b.record_dim) * 128, 0.0f);
    std::vector<float> v_tile(size_t(128) * b.record_dim, 0.0f);
    std::vector<float> k_deq_tile(size_t(b.record_dim) * 128);
    std::vector<float> v_deq_tile(size_t(128) * b.record_dim);

    for (uint32_t g = 0; g < b.n_groups; ++g) {
        const uint32_t g_toks = std::min<uint32_t>(128u, n_tokens - g * 128u);
        for (int s = 0; s < b.n_slices; ++s) {
            std::fill(k_tile.begin(), k_tile.end(), 0.0f);
            std::fill(v_tile.begin(), v_tile.end(), 0.0f);
            for (uint32_t t = 0; t < g_toks; ++t) {
                const uint32_t tid = g * 128u + t;
                for (int d = 0; d < b.record_dim; ++d) {
                    k_tile[size_t(d) * 128 + t]            = k_rot[size_t(tid) * dim + s * b.record_dim + d];
                    v_tile[size_t(t) * b.record_dim + d]   = v_rot[size_t(tid) * dim + s * b.record_dim + d];
                }
            }
            quant_tile(k_tile.data(), b.record_dim, 128, k_ly.payload_bytes,
                       k_ly.scale_off, k_ly.zp_off, k_ly.other_off,
                       b.k_slices[s].data() + size_t(g) * b.k_rec_bytes, k_deq_tile);
            quant_tile(v_tile.data(), 128, b.record_dim, v_ly.payload_bytes,
                       v_ly.scale_off, v_ly.zp_off, v_ly.other_off,
                       b.v_slices[s].data() + size_t(g) * b.v_rec_bytes, v_deq_tile);
            for (uint32_t t = 0; t < g_toks; ++t) {
                const uint32_t tid = g * 128u + t;
                for (int d = 0; d < b.record_dim; ++d) {
                    b.k_rot_deq[size_t(tid) * dim + s * b.record_dim + d] = k_deq_tile[size_t(d) * 128 + t];
                    b.v_rot_deq[size_t(tid) * dim + s * b.record_dim + d] = v_deq_tile[size_t(t) * b.record_dim + d];
                }
            }
        }
    }
    return b;
}

// In-memory checkpoint IO mock matching llama_io_write_i / llama_io_read_i
struct memory_io_writer : public llama_io_write_i {
    std::vector<uint8_t> buf;
    void write(const void * src, size_t size) override {
        const uint8_t * p = (const uint8_t *) src;
        buf.insert(buf.end(), p, p + size);
    }
    void write_tensor(ggml_tensor *, size_t, size_t) override {}
    size_t n_bytes() override { return buf.size(); }
};

struct memory_io_reader : public llama_io_read_i {
    const std::vector<uint8_t> & buf;
    size_t pos = 0;
    std::vector<std::function<void()>> commits;
    explicit memory_io_reader(const std::vector<uint8_t> & b) : buf(b) {}
    void read(void * dst, size_t size) override {
        if (pos + size > buf.size()) {
            throw std::runtime_error("memory_io_reader: EOF");
        }
        std::memcpy(dst, buf.data() + pos, size);
        pos += size;
    }
    void read_tensor(ggml_tensor *, size_t, size_t) override {}
    void stage_tensor_set(ggml_tensor *, const void *, size_t, size_t) override {}
    void stage_tensor_clear(ggml_tensor *, size_t, size_t) override {}
    void on_commit(std::function<void()> cb) override { commits.push_back(std::move(cb)); }
    void commit() override {
        for (auto & cb : commits) {
            cb();
        }
        commits.clear();
    }
    void cancel() override { commits.clear(); }
    size_t n_bytes() override { return pos; }
};

// ============================================================================
// Test 1: Hadamard Orthogonality & KVarN Parity (D = 64, 128, 256, 512)
// ============================================================================

static void test_hadamard_orthogonality() {
    std::printf("[1/5] Hadamard orthogonality & KVarN parity...\n");
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    for (int D : { 64, 128, 256, 512 }) {
        std::vector<float> q(D), k(D), qh(D), kh(D), q_inv(D);
        for (int i = 0; i < D; ++i) {
            q[i] = dist(rng);
            k[i] = dist(rng);
        }
        wukong_louver_hadamard_f32(qh.data(), q.data(), D);
        wukong_louver_hadamard_f32(kh.data(), k.data(), D);
        wukong_louver_hadamard_f32(q_inv.data(), qh.data(), D);

        const float dot_orig = wukong_louver_dot_f32(q.data(), k.data(), D);
        const float dot_rot  = wukong_louver_dot_f32(qh.data(), kh.data(), D);
        CHECK(std::fabs(dot_orig - dot_rot) < 1e-4f);

        float max_inv_err = 0.0f;
        for (int i = 0; i < D; ++i) {
            max_inv_err = std::max(max_inv_err, std::fabs(q[i] - q_inv[i]));
        }
        CHECK(max_inv_err < 1e-5f);

        if (D == 64 || D == 128) {
            std::vector<float> ref = q;
            if (D == 64) {
                llama_kvarn_hadamard_64(ref.data());
            } else {
                llama_kvarn_hadamard_128(ref.data());
            }
            float max_ref_err = 0.0f;
            for (int i = 0; i < D; ++i) {
                max_ref_err = std::max(max_ref_err, std::fabs(qh[i] - ref[i]));
            }
            CHECK(max_ref_err < 1e-5f);
        }
    }
    std::printf("      PASS (D=64,128,256,512 inner-product & involution verified)\n");
}

// ============================================================================
// Test 2: Zero-False-Negative Verification Across Formats, Dims, B, Bounds
// ============================================================================

static void test_zero_false_negatives_and_error_accounting() {
    std::printf("[2/5] Zero-false-negative recall & 3-part error accounting...\n");
    const uint32_t N = 2048;

    for (uint32_t D : { 64u, 128u, 256u }) {
        const kv_dataset ds = generate_clustered_kv(N, D, 1000u + D);
        const float scale = 1.0f / std::sqrt(float(D));

        std::vector<float> q_unrot(D), q_rot(D);
        make_aligned_query(ds, 11, 32, q_unrot.data(), 77u + D);
        wukong_louver_hadamard_f32(q_rot.data(), q_unrot.data(), int(D));

        // 2a. F32 across B = 16, 32, 64 and Bound Modes = BALL, BOX, BALL_BOX
        for (uint32_t B : { 16u, 32u, 64u }) {
            for (auto bmode : { WUKONG_LOUVER_BOUND_BALL, WUKONG_LOUVER_BOUND_BOX, WUKONG_LOUVER_BOUND_BALL_BOX }) {
                wukong_louver_config cfg;
                cfg.block_size     = B;
                cfg.super_fanout   = 128u / B;
                cfg.head_dim       = D;
                cfg.n_head_kv      = 1;
                cfg.crossover_n_kv = 512;
                cfg.bound_mode     = bmode;
                cfg.rotated_domain = false;

                wukong_louver_index idx;
                idx.init(cfg);
                wukong_louver_build_head_f32(idx, 0, ds.k_true.data(), N);

                // Choose tau near 85th percentile of scores
                std::vector<float> all_scores(N);
                for (uint32_t t = 0; t < N; ++t) {
                    all_scores[t] = wukong_louver_dot_f32(q_unrot.data(), ds.k_true.data() + size_t(t) * D, int(D));
                }
                auto sorted = all_scores;
                std::sort(sorted.begin(), sorted.end());
                const float tau = sorted[size_t(0.90 * N)];

                const auto em = wukong_louver_audit_errors(
                    idx, 0, q_unrot.data(), scale, tau, false,
                    ds.k_true.data(), ds.v_true.data(), ds.k_true.data(), ds.v_true.data());
                CHECK(em.gt_above_tau_quant > 0);
                CHECK(em.fn_vs_quant == 0);
                CHECK(em.fn_vs_true == 0);
                CHECK(em.recall_vs_quant == 1.0);
                if (D == 128 && B == 32 && bmode == WUKONG_LOUVER_BOUND_BALL_BOX) {
                    std::printf("      F32   D=%u B=%u BALL_BOX: gt=%u fn=%u scan=%.1f%% prune_cos=%.6f\n",
                                D, B, em.gt_above_tau_quant, em.fn_vs_quant,
                                em.scan_fraction * 100.0, em.prune_cosine_sim);
                }
            }
        }

        // 2b. F16, Q8_0, Q4_0 with analytical eps_q (built purely from quantized bytes!)
        std::vector<ggml_fp16_t> k_f16(size_t(N) * D), v_f16(size_t(N) * D);
        std::vector<float> k_f16_deq(size_t(N) * D), v_f16_deq(size_t(N) * D);
        ggml_fp32_to_fp16_row(ds.k_true.data(), k_f16.data(), int64_t(N) * D);
        ggml_fp32_to_fp16_row(ds.v_true.data(), v_f16.data(), int64_t(N) * D);
        ggml_fp16_to_fp32_row(k_f16.data(), k_f16_deq.data(), int64_t(N) * D);
        ggml_fp16_to_fp32_row(v_f16.data(), v_f16_deq.data(), int64_t(N) * D);

        const size_t q8_row = ggml_row_size(GGML_TYPE_Q8_0, D);
        const size_t q4_row = ggml_row_size(GGML_TYPE_Q4_0, D);
        std::vector<uint8_t> k_q8(size_t(N) * q8_row), v_q8(size_t(N) * q8_row);
        std::vector<uint8_t> k_q4(size_t(N) * q4_row), v_q4(size_t(N) * q4_row);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, ds.k_true.data(), k_q8.data(), 0, N, D, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, ds.v_true.data(), v_q8.data(), 0, N, D, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q4_0, ds.k_true.data(), k_q4.data(), 0, N, D, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q4_0, ds.v_true.data(), v_q4.data(), 0, N, D, nullptr);

        std::vector<float> k_q8_deq(size_t(N) * D), v_q8_deq(size_t(N) * D);
        std::vector<float> k_q4_deq(size_t(N) * D), v_q4_deq(size_t(N) * D);
        const auto * qt_q8 = ggml_get_type_traits(GGML_TYPE_Q8_0);
        const auto * qt_q4 = ggml_get_type_traits(GGML_TYPE_Q4_0);
        qt_q8->to_float(k_q8.data(), k_q8_deq.data(), int64_t(N) * D);
        qt_q8->to_float(v_q8.data(), v_q8_deq.data(), int64_t(N) * D);
        qt_q4->to_float(k_q4.data(), k_q4_deq.data(), int64_t(N) * D);
        qt_q4->to_float(v_q4.data(), v_q4_deq.data(), int64_t(N) * D);

        std::vector<float> true_scores(N);
        for (uint32_t t = 0; t < N; ++t) {
            true_scores[t] = wukong_louver_dot_f32(q_unrot.data(), ds.k_true.data() + size_t(t) * D, int(D));
        }
        auto s_true = true_scores;
        std::sort(s_true.begin(), s_true.end());
        const float tau_90 = s_true[size_t(0.90 * N)];

        wukong_louver_config cfg_q;
        cfg_q.block_size     = 32;
        cfg_q.super_fanout   = 4;
        cfg_q.head_dim       = D;
        cfg_q.n_head_kv      = 1;
        cfg_q.crossover_n_kv = 512;
        cfg_q.bound_mode     = WUKONG_LOUVER_BOUND_BALL_BOX;

        auto check_fmt = [&](const char * name, wukong_louver_index & idx,
                             const float * kq_deq, const float * vq_deq) {
            const auto em = wukong_louver_audit_errors(
                idx, 0, q_unrot.data(), scale, tau_90, true,
                kq_deq, vq_deq, ds.k_true.data(), ds.v_true.data());
            CHECK(em.gt_above_tau_quant > 0);
            CHECK(em.gt_above_tau_true > 0);
            CHECK(em.fn_vs_quant == 0);
            CHECK(em.fn_vs_true == 0);
            if (D == 128) {
                std::printf("      %-6s D=%u: FN_q=%u FN_true=%u scan=%.1f%% | prune_L1=%.2e mass=%.5f | quant_L1=%.2e\n",
                            name, D, em.fn_vs_quant, em.fn_vs_true, em.scan_fraction * 100.0,
                            em.prune_l1_err, em.prune_attn_mass_kept, em.quant_l1_err);
            }
        };

        {
            wukong_louver_index idx_f16;
            idx_f16.init(cfg_q);
            wukong_louver_build_head_f16(idx_f16, 0, k_f16.data(), N, nullptr, nullptr);
            check_fmt("F16", idx_f16, k_f16_deq.data(), v_f16_deq.data());
            if (D == 128) {
                std::vector<float> out_s(D), out_d(D), out_ref(D);
                wukong_louver_thresh_config tcfg;
                tcfg.mode = WUKONG_LOUVER_THRESH_RUNNING_MAX;
                tcfg.logit_drop = 9.21f;
                wukong_louver_attend_f16(idx_f16, 0, q_unrot.data(), 1, scale, tcfg, k_f16.data(), v_f16.data(), out_s.data());
                wukong_louver_dense_attend_f16(q_unrot.data(), 1, int(D), scale, k_f16.data(), v_f16.data(), N, out_d.data());
                wukong_louver_dense_attend_f32(q_unrot.data(), 1, int(D), scale, k_f16_deq.data(), v_f16_deq.data(), N, out_ref.data());
                double d_sd = 0.0, d_dr = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    d_sd = std::max(d_sd, std::fabs(double(out_s[d]) - double(out_d[d])));
                    d_dr = std::max(d_dr, std::fabs(double(out_d[d]) - double(out_ref[d])));
                }
                CHECK(d_sd < 5e-3);
                CHECK(d_dr < 1e-5);
            }
        }
        {
            wukong_louver_index idx_q8;
            idx_q8.init(cfg_q);
            wukong_louver_build_head_q8_0(idx_q8, 0, k_q8.data(), q8_row, N, nullptr, nullptr);
            check_fmt("Q8_0", idx_q8, k_q8_deq.data(), v_q8_deq.data());
            if (D == 128) {
                std::vector<float> out_s(D), out_d(D), out_ref(D);
                wukong_louver_thresh_config tcfg;
                tcfg.mode = WUKONG_LOUVER_THRESH_RUNNING_MAX;
                tcfg.logit_drop = 9.21f;
                wukong_louver_attend_q8_0(idx_q8, 0, q_unrot.data(), 1, scale, tcfg, k_q8.data(), v_q8.data(), q8_row, q8_row, out_s.data());
                wukong_louver_dense_attend_q8_0(q_unrot.data(), 1, int(D), scale, k_q8.data(), v_q8.data(), q8_row, q8_row, N, out_d.data());
                wukong_louver_dense_attend_f32(q_unrot.data(), 1, int(D), scale, k_q8_deq.data(), v_q8_deq.data(), N, out_ref.data());
                double d_sd = 0.0, d_dr = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    d_sd = std::max(d_sd, std::fabs(double(out_s[d]) - double(out_d[d])));
                    d_dr = std::max(d_dr, std::fabs(double(out_d[d]) - double(out_ref[d])));
                }
                CHECK(d_sd < 5e-3);
                CHECK(d_dr < 1e-5);
            }
        }
        {
            wukong_louver_index idx_q4;
            idx_q4.init(cfg_q);
            wukong_louver_build_head_q4_0(idx_q4, 0, k_q4.data(), q4_row, N, nullptr, nullptr);
            check_fmt("Q4_0", idx_q4, k_q4_deq.data(), v_q4_deq.data());
            if (D == 128) {
                std::vector<float> out_s(D), out_d(D), out_ref(D);
                wukong_louver_thresh_config tcfg;
                tcfg.mode = WUKONG_LOUVER_THRESH_RUNNING_MAX;
                tcfg.logit_drop = 9.21f;
                wukong_louver_attend_q4_0(idx_q4, 0, q_unrot.data(), 1, scale, tcfg, k_q4.data(), v_q4.data(), q4_row, q4_row, out_s.data());
                wukong_louver_dense_attend_q4_0(q_unrot.data(), 1, int(D), scale, k_q4.data(), v_q4.data(), q4_row, q4_row, N, out_d.data());
                wukong_louver_dense_attend_f32(q_unrot.data(), 1, int(D), scale, k_q4_deq.data(), v_q4_deq.data(), N, out_ref.data());
                double d_sd = 0.0, d_dr = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    d_sd = std::max(d_sd, std::fabs(double(out_s[d]) - double(out_d[d])));
                    d_dr = std::max(d_dr, std::fabs(double(out_d[d]) - double(out_ref[d])));
                }
                CHECK(d_sd < 5e-3);
                CHECK(d_dr < 1e-5);
            }
        }

        // 2c. KVarN4 rotated keys (analytical eps_q AND measured eps_q)
        const auto kv4 = encode_kvarn4_records(ds.k_rot_true.data(), ds.v_rot_true.data(), N, int(D));
        wukong_louver_config cfg_kvarn = cfg_q;
        cfg_kvarn.rotated_domain = true;

        for (bool exact_eps : { false, true }) {
            wukong_louver_index idx_kv4;
            idx_kv4.init(cfg_kvarn);
            wukong_louver_build_head_kvarn(
                idx_kv4, 0, kv4.k_slice_ptrs.data(), kv4.k_rec_bytes,
                kv4.record_dim, kv4.bits, kv4.n_slices, N,
                nullptr, 0, nullptr, exact_eps ? ds.k_rot_true.data() : nullptr);

            const auto em = wukong_louver_audit_errors(
                idx_kv4, 0, q_rot.data(), scale, tau_90, true,
                kv4.k_rot_deq.data(), kv4.v_rot_deq.data(),
                ds.k_rot_true.data(), ds.v_rot_true.data());
            CHECK(em.gt_above_tau_quant > 0);
            CHECK(em.gt_above_tau_true > 0);
            CHECK(em.fn_vs_quant == 0);
            CHECK(em.fn_vs_true == 0);
            if (D == 128) {
                std::printf("      KVarN4(%s) D=%u: FN_q=%u FN_true=%u scan=%.1f%% | prune_L1=%.2e mass=%.5f | quant_L1=%.2e\n",
                            exact_eps ? "meas" : "analyt", D,
                            em.fn_vs_quant, em.fn_vs_true, em.scan_fraction * 100.0,
                            em.prune_l1_err, em.prune_attn_mass_kept, em.quant_l1_err);
            }

            // Also verify end-to-end wukong_louver_attend_kvarn vs wukong_louver_dense_attend_kvarn
            if (D == 128 && exact_eps) {
                std::vector<float> out_sparse(D), out_dense(D);
                wukong_louver_thresh_config tcfg;
                tcfg.mode       = WUKONG_LOUVER_THRESH_RUNNING_MAX;
                tcfg.logit_drop = 9.21f;
                wukong_louver_search_stats st;
                wukong_louver_attend_kvarn(
                    idx_kv4, 0, q_unrot.data(), 1, scale, tcfg,
                    kv4.k_slice_ptrs.data(), kv4.v_slice_ptrs.data(),
                    kv4.k_rec_bytes, kv4.v_rec_bytes,
                    kv4.record_dim, kv4.bits, kv4.bits, kv4.n_slices,
                    N, nullptr, nullptr, 0, out_sparse.data(), nullptr, &st);
                wukong_louver_dense_attend_kvarn(
                    q_unrot.data(), 1, int(D), scale,
                    kv4.k_slice_ptrs.data(), kv4.v_slice_ptrs.data(),
                    kv4.k_rec_bytes, kv4.v_rec_bytes,
                    kv4.record_dim, kv4.bits, kv4.bits, kv4.n_slices,
                    N, nullptr, nullptr, 0, out_dense.data());

                double max_diff = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    max_diff = std::max(max_diff, std::fabs(double(out_sparse[d]) - double(out_dense[d])));
                }
                CHECK(max_diff < 5e-3);
                std::printf("      KVarN4 attend_kvarn vs dense_attend_kvarn max_diff=%.2e (scan=%.1f%%)\n",
                            max_diff, st.scan_fraction() * 100.0);
            }
        }
    }
    std::printf("      PASS (0 false negatives across F32/F16/Q8_0/Q4_0/KVarN4 for D=64,128,256)\n");
}

// ============================================================================
// Test 3: GQA Shared Scan & Adaptive Threshold Calibration
// ============================================================================

static void test_gqa_and_adaptive_thresholds() {
    std::printf("[3/5] GQA shared scan & adaptive threshold modes...\n");
    const uint32_t N   = 2048;
    const uint32_t D   = 128;
    const uint32_t GQA = 4;
    const float scale  = 1.0f / std::sqrt(float(D));

    const kv_dataset ds = generate_clustered_kv(N, D, 999u);
    wukong_louver_config cfg;
    cfg.block_size     = 32;
    cfg.super_fanout   = 4;
    cfg.head_dim       = D;
    cfg.n_head_kv      = 1;
    cfg.crossover_n_kv = 512;
    cfg.bound_mode     = WUKONG_LOUVER_BOUND_BALL_BOX;

    wukong_louver_index idx;
    idx.init(cfg);
    wukong_louver_build_head_f32(idx, 0, ds.k_true.data(), N);

    std::vector<float> q_gqa(size_t(GQA) * D);
    for (uint32_t h = 0; h < GQA; ++h) {
        make_aligned_query(ds, 5u + h * 9u, 32, q_gqa.data() + size_t(h) * D, 200u + h);
    }

    std::vector<float> out_dense(size_t(GQA) * D);
    wukong_louver_dense_attend_f32(q_gqa.data(), GQA, int(D), scale, ds.k_true.data(), ds.v_true.data(), N, out_dense.data());

    for (auto tmode : { WUKONG_LOUVER_THRESH_RUNNING_MAX, WUKONG_LOUVER_THRESH_SAMPLE_MAX, WUKONG_LOUVER_THRESH_TOP_P_BUDGET }) {
        wukong_louver_thresh_config tcfg;
        tcfg.mode             = tmode;
        tcfg.logit_drop       = 9.21f;
        tcfg.target_scan_frac = 0.20f;

        std::vector<float> out_sparse(size_t(GQA) * D);
        wukong_louver_search_stats st;
        wukong_louver_attend_f32(
            idx, 0, q_gqa.data(), GQA, scale, tcfg,
            ds.k_true.data(), ds.v_true.data(), out_sparse.data(), nullptr, &st);

        double max_diff = 0.0;
        for (size_t i = 0; i < out_sparse.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(double(out_sparse[i]) - double(out_dense[i])));
        }
        CHECK(max_diff < 5e-3);
        std::printf("      mode=%d gqa=%u scan=%.1f%% max_diff=%.2e\n",
                    int(tmode), GQA, st.scan_fraction() * 100.0, max_diff);
    }
    std::printf("      PASS\n");
}

// ============================================================================
// Test 4: Hybrid Architecture Gating & KV Lifecycle (Append, Shift, Evict,
//         Slot Clone, Checkpoint Save/Restore, Divergence Rollback, Isolation)
// ============================================================================

static void test_lifecycle_and_hybrid_gating() {
    std::printf("[4/5] Lifecycle & hybrid layer gating...\n");

    // Configure hybrid hparams: 12 layers total
    //   n_layer = 12, set_recr_pattern(4, false) => layers 3, 7, 11 are full-attn?
    //   Wait: check set_recr_pattern / set_swa_pattern semantics in llama-hparams.cpp:
    //   Let's build explicit recurrent + SWA pattern where some layers are recurrent, some SWA, some full-attn!
    llama_hparams hp = {};
    hp.n_layer_all = 12;
    for (uint32_t il = 0; il < 12; ++il) {
        hp.n_head_arr[il]     = 8;
        hp.n_head_kv_arr[il]  = 2;
        hp.kv_source_impl[il] = il;
    }
    hp.n_embd_head_k_full = 128;
    hp.n_embd_head_v_full = 128;
    hp.n_embd_head_k_swa  = 128;
    hp.n_embd_head_v_swa  = 128;
    hp.n_swa = 256;
    hp.swa_type = LLAMA_SWA_TYPE_STANDARD;
    // Mark layers 0,1,2, 4,5,6, 8,9,10 as recurrent (every 4th layer 3,7,11 is attention)
    hp.set_recr_pattern(4, false);
    // Mark layer 3 as SWA and layers 7, 11 as dense full-attention!
    hp.is_swa_impl.fill(0);
    hp.is_swa_impl[3] = 1;

    CHECK(llama_kv_cache_louver::is_layer_eligible(hp, 0) == false); // GDN recurrent -> skipped
    CHECK(llama_kv_cache_louver::is_layer_eligible(hp, 3) == false); // SWA -> skipped
    CHECK(llama_kv_cache_louver::is_layer_eligible(hp, 7) == true);  // Full-attn -> indexed
    CHECK(llama_kv_cache_louver::is_layer_eligible(hp, 11) == true); // Full-attn -> indexed

    llama_louver_params lparams;
    lparams.block_size     = 32;
    lparams.super_fanout   = 4;
    lparams.crossover_n_kv = 1024;
    lparams.pin_sink_block = false;

    const uint32_t kv_size = 2048;
    const uint32_t n_seq_max = 4;
    llama_kv_cache_louver cache(hp, nullptr, lparams, kv_size, n_seq_max, /*unified=*/false);

    CHECK(cache.is_layer_indexed(0) == false);
    CHECK(cache.is_layer_indexed(3) == false);
    CHECK(cache.is_layer_indexed(7) == true);
    CHECK(cache.is_layer_indexed(11) == true);

    // Dynamic dense crossover gate
    CHECK(cache.should_use_louver(7, 512) == false);
    CHECK(cache.should_use_louver(7, 1024) == true);

    // Incremental append into seq 0 (stream 0) across 3 batches: 300 + 500 + 400 = 1200 tokens
    const uint32_t N0 = 1200;
    const kv_dataset ds = generate_clustered_kv(N0, 128, 31415u);
    std::vector<float> k_h1 = ds.k_true; // reuse for kv_head 1
    auto append_range = [&](uint32_t beg, uint32_t len, llama_seq_id seq_id) {
        std::vector<uint32_t> cells(len);
        std::vector<llama_pos> pos(len);
        for (uint32_t i = 0; i < len; ++i) {
            cells[i] = beg + i;
            pos[i]   = llama_pos(beg + i);
        }
        const float * ptrs[2] = { ds.k_true.data() + size_t(beg) * 128, k_h1.data() + size_t(beg) * 128 };
        cache.on_kv_append_f32(7, cache.get_stream_for_seq(seq_id), seq_id, cells.data(), pos.data(), len, ptrs);
    };
    append_range(0, 300, 0);
    append_range(300, 500, 0);
    append_range(800, 400, 0);
    CHECK(cache.get_layer_active_tokens(7, 0) == 1200);
    CHECK(cache.seq_pos_min(0) == 0);
    CHECK(cache.seq_pos_max(0) == 1199);

    // Verify 0-FN search after incremental append
    std::vector<float> q(128);
    make_aligned_query(ds, 10, 32, q.data(), 555u);
    std::vector<uint32_t> cands;
    wukong_louver_search_candidates(*cache.get_layer_index(7, 0), 0, q.data(), 5.0f, false, cands);
    for (uint32_t t = 0; t < N0; ++t) {
        if (wukong_louver_dot_f32(q.data(), ds.k_true.data() + size_t(t) * 128, 128) >= 5.0f) {
            CHECK(std::binary_search(cands.begin(), cands.end(), t));
        }
    }

    // Slot clone seq 0 -> seq 1 (multi-stream isolation)
    cache.seq_cp(0, 1, -1, -1);
    CHECK(cache.get_layer_active_tokens(7, 1) == 1200);
    CHECK(cache.seq_pos_max(1) == 1199);

    // Prompt divergence suffix rollback on seq 1 ONLY (mid-cluster at pos 811)
    CHECK(cache.seq_rm(1, 811, -1) == true);
    CHECK(cache.get_layer_active_tokens(7, 1) == 811);
    CHECK(cache.seq_pos_max(1) == 810);
    // Session isolation check: seq 0 MUST still have all 1200 tokens!
    CHECK(cache.get_layer_active_tokens(7, 0) == 1200);
    CHECK(cache.seq_pos_max(0) == 1199);

    // Verify rolled-back seq 1 still has 0 FN on [0..810] and never returns >= 811
    cands.clear();
    wukong_louver_search_candidates(*cache.get_layer_index(7, 1), 0, q.data(), 5.0f, false, cands);
    for (uint32_t id : cands) {
        CHECK(id < 811);
    }
    for (uint32_t t = 0; t < 811; ++t) {
        if (wukong_louver_dot_f32(q.data(), ds.k_true.data() + size_t(t) * 128, 128) >= 5.0f) {
            CHECK(std::binary_search(cands.begin(), cands.end(), t));
        }
    }

    // SWA / prefix eviction on seq 1 ([0, 128)) + context shift seq_add(1, 128, -1, -128)
    CHECK(cache.seq_rm(1, 0, 128) == true);
    CHECK(cache.get_layer_active_tokens(7, 1) == 811 - 128);
    cache.seq_add(1, 128, -1, -128);
    CHECK(cache.seq_pos_min(1) == 0);
    CHECK(cache.seq_pos_max(1) == 810 - 128);
    const float * sync_ptrs[2] = { ds.k_true.data(), k_h1.data() };
    cache.sync_dirty_clusters(7, 1, sync_ptrs);

    // Checkpoint save/restore (full state + corrupt-state atomic rollback test)
    memory_io_writer writer;
    cache.state_write(writer, -1, 0);
    CHECK(writer.buf.size() > 64);

    // Mutate seq 0 destructively, then verify corrupt read does NOT touch live state
    std::vector<uint8_t> corrupt = writer.buf;
    corrupt[0] = 0xFF;
    {
        memory_io_reader bad_reader(corrupt);
        bool threw = false;
        try {
            cache.state_read(bad_reader, -1, 0);
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw);
        CHECK(cache.get_layer_active_tokens(7, 0) == 1200);
    }

    // Clear completely, then restore valid checkpoint and verify exact parity
    cache.clear(true);
    CHECK(cache.get_layer_active_tokens(7, 0) == 0);
    CHECK(cache.get_layer_active_tokens(7, 1) == 0);
    {
        memory_io_reader ok_reader(writer.buf);
        cache.state_read(ok_reader, -1, 0);
        ok_reader.commit();
    }
    CHECK(cache.get_layer_active_tokens(7, 0) == 1200);
    CHECK(cache.get_layer_active_tokens(7, 1) == 811 - 128);
    CHECK(cache.seq_pos_max(0) == 1199);

    // seq_keep(0) purges seq 1 cleanly while keeping seq 0 intact
    cache.seq_keep(0);
    CHECK(cache.get_layer_active_tokens(7, 0) == 1200);
    CHECK(cache.get_layer_active_tokens(7, 1) == 0);

    std::printf("      PASS (hybrid gating, append, clone, divergence rollback, SWA evict, shift, state_write/read, isolation)\n");
}

// ============================================================================
// Test 5: Latency Crossover Benchmark (n_kv = 512, 2048, 8192, 16384, 32768)
// ============================================================================

static void bench_crossover_latency() {
    std::printf("[5/5] Latency crossover benchmark (D=128, B=32, GQA=4)...\n");
    std::printf("      %8s | %9s | %9s %10s %9s | %9s %10s %9s | %7s\n",
                "n_kv", "idx_ms", "dense_f16", "louver_f16", "f16_spdup", "dense_kv4", "louver_kv4", "kv4_spdup", "scan%");

    const uint32_t D   = 128;
    const uint32_t GQA = 4;
    const float scale  = 1.0f / std::sqrt(float(D));

    for (uint32_t N : { 512u, 2048u, 8192u, 16384u, 32768u }) {
        const kv_dataset ds = generate_clustered_kv(N, D, 70000u + N);

        std::vector<ggml_fp16_t> k_f16(size_t(N) * D), v_f16(size_t(N) * D);
        ggml_fp32_to_fp16_row(ds.k_true.data(), k_f16.data(), int64_t(N) * D);
        ggml_fp32_to_fp16_row(ds.v_true.data(), v_f16.data(), int64_t(N) * D);

        const auto kv4 = encode_kvarn4_records(ds.k_rot_true.data(), ds.v_rot_true.data(), N, int(D));

        std::vector<float> q_gqa(size_t(GQA) * D);
        for (uint32_t h = 0; h < GQA; ++h) {
            make_aligned_query(ds, 3u + h * 4u, 32, q_gqa.data() + size_t(h) * D, 900u + h);
        }

        wukong_louver_config cfg_f16;
        cfg_f16.block_size     = 32;
        cfg_f16.super_fanout   = 4;
        cfg_f16.head_dim       = D;
        cfg_f16.n_head_kv      = 1;
        cfg_f16.crossover_n_kv = 0; // force Louver active at all N to show true crossover point
        cfg_f16.bound_mode     = WUKONG_LOUVER_BOUND_BALL_BOX;

        wukong_louver_index idx_f16;
        idx_f16.init(cfg_f16);
        const auto t_b0 = std::chrono::steady_clock::now();
        wukong_louver_build_head_f32(idx_f16, 0, ds.k_true.data(), N);
        const auto t_b1 = std::chrono::steady_clock::now();
        const double idx_ms = std::chrono::duration<double, std::milli>(t_b1 - t_b0).count();

        wukong_louver_config cfg_kv4 = cfg_f16;
        cfg_kv4.rotated_domain = true;
        wukong_louver_index idx_kv4;
        idx_kv4.init(cfg_kv4);
        wukong_louver_build_head_f32(idx_kv4, 0, kv4.k_rot_deq.data(), N);

        wukong_louver_thresh_config tcfg;
        tcfg.mode       = WUKONG_LOUVER_THRESH_RUNNING_MAX;
        tcfg.logit_drop = 9.21f;

        std::vector<float> out(size_t(GQA) * D);
        wukong_louver_search_stats st;

        const int iters = N <= 2048 ? 20 : (N <= 8192 ? 10 : 4);

        auto time_us = [&](auto && fn) {
            fn(); // warmup
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) {
                fn();
            }
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count() / double(iters);
        };

        const double df16_us = time_us([&]() {
            wukong_louver_dense_attend_f16(q_gqa.data(), GQA, int(D), scale, k_f16.data(), v_f16.data(), N, out.data());
        });
        const double lf16_us = time_us([&]() {
            wukong_louver_attend_f16(idx_f16, 0, q_gqa.data(), GQA, scale, tcfg, k_f16.data(), v_f16.data(), out.data(), nullptr, &st);
        });
        const double dkv4_us = time_us([&]() {
            wukong_louver_dense_attend_kvarn(
                q_gqa.data(), GQA, int(D), scale,
                kv4.k_slice_ptrs.data(), kv4.v_slice_ptrs.data(),
                kv4.k_rec_bytes, kv4.v_rec_bytes,
                kv4.record_dim, kv4.bits, kv4.bits, kv4.n_slices,
                N, nullptr, nullptr, 0, out.data());
        });
        const double lkv4_us = time_us([&]() {
            wukong_louver_attend_kvarn(
                idx_kv4, 0, q_gqa.data(), GQA, scale, tcfg,
                kv4.k_slice_ptrs.data(), kv4.v_slice_ptrs.data(),
                kv4.k_rec_bytes, kv4.v_rec_bytes,
                kv4.record_dim, kv4.bits, kv4.bits, kv4.n_slices,
                N, nullptr, nullptr, 0, out.data(), nullptr, &st);
        });

        std::printf("      %8u | %7.2fms | %7.1fus %8.1fus %8.2fx | %7.1fus %8.1fus %8.2fx | %6.1f%%\n",
                    N, idx_ms, df16_us, lf16_us, df16_us / std::max(1.0, lf16_us),
                    dkv4_us, lkv4_us, dkv4_us / std::max(1.0, lkv4_us), st.scan_fraction() * 100.0);
    }
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    std::printf("=== Wukong Louver Geometric Sparse Attention + KVarN4 Verification ===\n");
    test_hadamard_orthogonality();
    test_zero_false_negatives_and_error_accounting();
    test_gqa_and_adaptive_thresholds();
    test_lifecycle_and_hybrid_gating();
    bench_crossover_latency();
    std::printf("ALL LOUVER TESTS PASSED\n");
    return 0;
}
