// Verification & benchmark suite for OrionsBelt Gated DeltaNet & Causal Conv1D kernels
// (ggml/src/ggml-cpu/wukong-gdn-orion.{h,cpp}).
//
// Tests:
//  1. OrionsBelt primitives: cumdecay, gated_scan (FP32 & FP16 state), dwconv1d (k=4, +/- SiLU)
//  2. BeeLlama SSM_CONV (k=4, +/- fused SiLU) vs live ggml_ssm_conv (+ ggml_silu)
//     across Bonsai-2 2B (nr=6144) and 4B (nr=8192), seq_len = 1, 16, 64, 128, 512
//  3. Full Gated DeltaNet parity (< 1e-4) vs live Beehive ggml_gated_delta_net_rows
//     across Bonsai-2 2B (Hv=16, Hk=16, D=128) and 4B (Hv=32, Hk=16, D=128),
//     seq_len = 1, 16, 64, 128, 512, chunk sizes C = 16, 32, 64, decode C = -1,
//     raw_gates = {false, true}, inplace = {false, true}, and rows indirection
//  4. Optional FP16 persistent state (F16C narrow storage, FP32 compute) vs FP32
//  5. Multi-threaded & single-threaded benchmarks vs current Beehive GDN & SSM_CONV

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "wukong-gdn-orion.h"

#undef NDEBUG
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

namespace {

struct err_stats {
    float max_abs  = 0.0f;
    float max_rel  = 0.0f;
    double cos_sim = 1.0;
};

static err_stats compute_err(const std::vector<float> & got, const std::vector<float> & ref) {
    assert(got.size() == ref.size());
    err_stats st;
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float g = got[i];
        const float r = ref[i];
        assert(std::isfinite(g) && std::isfinite(r));
        const float ad = fabsf(g - r);
        if (ad > st.max_abs) st.max_abs = ad;
        const float denom = std::max(fabsf(r), 1e-6f);
        const float rd = ad / denom;
        if (rd > st.max_rel) st.max_rel = rd;
        dot += (double) g * (double) r;
        ng  += (double) g * (double) g;
        nr  += (double) r * (double) r;
    }
    if (ng > 0.0 && nr > 0.0) {
        st.cos_sim = dot / (sqrt(ng) * sqrt(nr));
    }
    return st;
}

static void check_tol(const char * label, const std::vector<float> & got, const std::vector<float> & ref, float tol) {
    const err_stats st = compute_err(got, ref);
    if (st.max_abs > tol) {
        fprintf(stderr, "FAIL [%s]: max_abs=%.6g > tol=%.6g (max_rel=%.6g, cos=%.8f)\n",
                label, st.max_abs, tol, st.max_rel, st.cos_sim);
        std::exit(1);
    }
}

static void l2_normalize_heads(std::vector<float> & x, int64_t D, int64_t H, int64_t T, int64_t B) {
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t h = 0; h < H; ++h) {
                float * p = x.data() + (((size_t) b * T + t) * H + h) * D;
                double s = 0.0;
                for (int64_t i = 0; i < D; ++i) s += (double) p[i] * (double) p[i];
                const float inv = (s > 1e-12) ? (float) (1.0 / sqrt(s)) : 1.0f;
                for (int64_t i = 0; i < D; ++i) p[i] *= inv;
            }
        }
    }
}

class persistent_pool {
public:
    explicit persistent_pool(int n_threads) : nth_(std::max(1, n_threads)) {
        for (int t = 1; t < nth_; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
    }
    ~persistent_pool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto & w : workers_) w.join();
    }

    template <typename Fn>
    void parallel_for(int64_t total, Fn && fn) {
        if (nth_ <= 1 || total <= 1) {
            fn(0, total);
            return;
        }
        std::function<void(int64_t, int64_t)> task = fn;
        const int active = (int) std::min<int64_t>(nth_, total);
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_       = &task;
            total_      = total;
            active_nth_ = active;
            done_count_.store(0, std::memory_order_relaxed);
            ++gen_;
        }
        cv_work_.notify_all();

        // Main thread executes chunk 0
        run_chunk(0);
        if (active > 1) {
            while (done_count_.load(std::memory_order_acquire) < active - 1) {
                std::this_thread::yield();
            }
        }
    }

private:
    void run_chunk(int tid) {
        if (tid >= active_nth_) return;
        const int64_t chunk = (total_ + active_nth_ - 1) / active_nth_;
        const int64_t ir0   = tid * chunk;
        const int64_t ir1   = std::min(ir0 + chunk, total_);
        if (ir0 < ir1) {
            (*task_)(ir0, ir1);
        }
    }

    void worker_loop(int tid) {
        uint64_t seen_gen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return stop_ || gen_ != seen_gen; });
                if (stop_) return;
                seen_gen = gen_;
            }
            run_chunk(tid);
            done_count_.fetch_add(1, std::memory_order_release);
        }
    }

    int nth_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    bool stop_ = false;
    uint64_t gen_ = 0;
    std::function<void(int64_t, int64_t)> * task_ = nullptr;
    int64_t total_ = 0;
    int active_nth_ = 1;
    std::atomic<int> done_count_{0};
};

// ----------------------------------------------------------------------------
// 1. OrionsBelt Primitive Micro-Kernels Test
// ----------------------------------------------------------------------------

static void test_orion_primitives() {
    std::mt19937 rng(1337);
    std::uniform_real_distribution<float> u_pos(0.85f, 0.999f);
    std::uniform_real_distribution<float> u_sym(-0.5f, 0.5f);

    const size_t seq_cases[] = { 1, 16, 64, 128 };
    const size_t ch_cases[]  = { 128, 131, 141, 2048 }; // includes 8/4/1-element tails

    for (size_t seq : seq_cases) {
        for (size_t ch : ch_cases) {
            // cumdecay
            std::vector<float> a(seq * ch), got_dec(seq * ch), ref_dec(seq * ch);
            for (float & v : a) v = u_pos(rng);
            wukong_gdn_cumdecay_f32(a.data(), got_dec.data(), seq, ch);
            for (size_t c = 0; c < ch; ++c) {
                float run = 1.0f;
                for (size_t t = 0; t < seq; ++t) {
                    run *= a[t * ch + c];
                    ref_dec[t * ch + c] = run;
                }
            }
            check_tol("cumdecay", got_dec, ref_dec, 1e-5f);

            // gated_scan_f32 + gated_scan_f16
            std::vector<float> x(seq * ch), s_init(ch), s_ref(ch), s_got(ch);
            std::vector<float> out_ref(seq * ch), out_got(seq * ch);
            for (float & v : x) v = u_sym(rng);
            for (float & v : s_init) v = u_sym(rng);
            s_ref = s_init;
            s_got = s_init;
            wukong_gdn_gated_scan_f32(a.data(), x.data(), out_got.data(), s_got.data(), seq, ch);
            for (size_t c = 0; c < ch; ++c) {
                float st = s_ref[c];
                for (size_t t = 0; t < seq; ++t) {
                    st = st * a[t * ch + c] + x[t * ch + c];
                    out_ref[t * ch + c] = st;
                }
                s_ref[c] = st;
            }
            check_tol("gated_scan_f32_out", out_got, out_ref, 1e-5f);
            check_tol("gated_scan_f32_st", s_got, s_ref, 1e-5f);

            std::vector<ggml_fp16_t> s_f16(ch);
            for (size_t c = 0; c < ch; ++c) s_f16[c] = ggml_fp32_to_fp16(s_init[c]);
            std::vector<float> out_f16(seq * ch);
            wukong_gdn_gated_scan_f16(a.data(), x.data(), out_f16.data(), s_f16.data(), seq, ch);
            const err_stats st_f16 = compute_err(out_f16, out_ref);
            assert(st_f16.max_abs < 2e-3f && st_f16.cos_sim > 0.99999);

            // dwconv1d_orion_f32 (both fuse_silu=false and fuse_silu=true)
            for (bool fuse_silu : { false, true }) {
                std::vector<float> w(4 * ch), hist_ref(3 * ch), hist_got(3 * ch);
                std::vector<float> conv_ref(seq * ch), conv_got(seq * ch);
                for (float & v : w) v = u_sym(rng);
                for (float & v : hist_ref) v = u_sym(rng);
                hist_got = hist_ref;
                wukong_dwconv1d_orion_f32(x.data(), w.data(), conv_got.data(), hist_got.data(), seq, ch, fuse_silu);
                for (size_t c = 0; c < ch; ++c) {
                    float h0 = hist_ref[0 * ch + c], h1 = hist_ref[1 * ch + c], h2 = hist_ref[2 * ch + c];
                    for (size_t t = 0; t < seq; ++t) {
                        const float cur = x[t * ch + c];
                        float acc = h0 * w[0 * ch + c] + h1 * w[1 * ch + c] + h2 * w[2 * ch + c] + cur * w[3 * ch + c];
                        if (fuse_silu) acc = acc / (1.0f + expf(-acc));
                        conv_ref[t * ch + c] = acc;
                        h0 = h1; h1 = h2; h2 = cur;
                    }
                    hist_ref[0 * ch + c] = h0;
                    hist_ref[1 * ch + c] = h1;
                    hist_ref[2 * ch + c] = h2;
                }
                check_tol(fuse_silu ? "dwconv1d_silu" : "dwconv1d", conv_got, conv_ref, 1e-5f);
                check_tol("dwconv1d_hist", hist_got, hist_ref, 1e-5f);
            }
        }
    }
    printf("PASS [primitives] cumdecay / gated_scan (f32+f16) / dwconv1d (+/- silu)\n");
}

// ----------------------------------------------------------------------------
// 2. BeeLlama SSM_CONV (k=4, +/- SiLU) Parity vs Live ggml_ssm_conv
// ----------------------------------------------------------------------------

static void test_ssm_conv_parity(ggml_backend_t cpu_backend) {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    const int64_t nr_cases[]  = { 6144, 8192, 131, 141 }; // Bonsai-2 2B, 4B, and 8/4/1 tails
    const int64_t seq_cases[] = { 1, 16, 64, 128, 512 };

    for (int64_t nr : nr_cases) {
        for (int64_t n_t : seq_cases) {
            if ((nr == 131 || nr == 141) && n_t > 64) continue;
            const int64_t n_s = (n_t <= 16) ? 2 : 1;
            const int64_t ncs = 3 + n_t;

            std::vector<float> s0((size_t) ncs * nr * n_s);
            std::vector<float> s1((size_t) 4 * nr);
            for (float & v : s0) v = dist(rng);
            for (float & v : s1) v = dist(rng);

            ggml_init_params gp = { 64 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(gp);
            ggml_tensor * ts0  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ncs, nr, n_s);
            ggml_tensor * ts1  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, nr);
            ggml_tensor * conv = ggml_ssm_conv(ctx, ts0, ts1);
            ggml_tensor * silu = ggml_silu(ctx, conv);
            ggml_set_output(conv);
            ggml_set_output(silu);

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, silu);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu_backend);

            ggml_backend_tensor_set(ts0, s0.data(), 0, s0.size() * sizeof(float));
            ggml_backend_tensor_set(ts1, s1.data(), 0, s1.size() * sizeof(float));
            assert(ggml_backend_graph_compute(cpu_backend, gf) == GGML_STATUS_SUCCESS);

            std::vector<float> ref_conv((size_t) ggml_nelements(conv));
            std::vector<float> ref_silu((size_t) ggml_nelements(silu));
            ggml_backend_tensor_get(conv, ref_conv.data(), 0, ref_conv.size() * sizeof(float));
            ggml_backend_tensor_get(silu, ref_silu.data(), 0, ref_silu.size() * sizeof(float));

            std::vector<float> got_conv(ref_conv.size());
            std::vector<float> got_silu(ref_silu.size());
            wukong_ssm_conv_orion_f32(
                s0.data(), sizeof(float), (size_t) ncs * sizeof(float), (size_t) ncs * nr * sizeof(float),
                s1.data(), 4 * sizeof(float),
                got_conv.data(), sizeof(float), (size_t) nr * sizeof(float), (size_t) nr * n_t * sizeof(float),
                ncs, nr, n_t, n_s, 0, nr, false);
            wukong_ssm_conv_orion_f32(
                s0.data(), sizeof(float), (size_t) ncs * sizeof(float), (size_t) ncs * nr * sizeof(float),
                s1.data(), 4 * sizeof(float),
                got_silu.data(), sizeof(float), (size_t) nr * sizeof(float), (size_t) nr * n_t * sizeof(float),
                ncs, nr, n_t, n_s, 0, nr, true);

            char lbl[64];
            snprintf(lbl, sizeof(lbl), "ssm_conv_nr%lld_T%lld", (long long) nr, (long long) n_t);
            check_tol(lbl, got_conv, ref_conv, 1e-5f);
            snprintf(lbl, sizeof(lbl), "ssm_conv_silu_nr%lld_T%lld", (long long) nr, (long long) n_t);
            check_tol(lbl, got_silu, ref_silu, 1e-4f);

            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
    printf("PASS [ssm_conv] parity < 1e-5 (raw) and < 1e-4 (fused SiLU) across 2B/4B/tail shapes\n");
}

// ----------------------------------------------------------------------------
// 3. Full GDN Parity vs Live Beehive ggml_gated_delta_net_rows
// ----------------------------------------------------------------------------

struct gdn_test_case {
    const char * name;
    int64_t S_v;
    int64_t H_k;
    int64_t H_v;
    int64_t T;
    int64_t B;
    bool    raw_gates;
    bool    use_rows;
    bool    inplace;
};

static void run_beehive_gdn_ref(
        ggml_backend_t             cpu_backend,
        const gdn_test_case &      tc,
        const std::vector<float> & q,
        const std::vector<float> & k,
        const std::vector<float> & v,
        const std::vector<float> & g,
        const std::vector<float> & beta,
        const std::vector<float> & dt_bias,
        const std::vector<float> & ssm_a,
        const std::vector<float> & s0,
        const std::vector<int32_t> & rows,
        int64_t                    n_cells,
        std::vector<float> &       out_attn,
        std::vector<float> &       out_state) {
    ggml_init_params gp = { 256 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(gp);

    ggml_tensor * tq  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, tc.S_v, tc.H_k, tc.T, tc.B);
    ggml_tensor * tk  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, tc.S_v, tc.H_k, tc.T, tc.B);
    ggml_tensor * tv  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, tc.S_v, tc.H_v, tc.T, tc.B);
    ggml_tensor * tg  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,      tc.H_v, tc.T, tc.B);
    ggml_tensor * tb  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,      tc.H_v, tc.T, tc.B);
    ggml_tensor * ts  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, tc.S_v, tc.S_v, tc.H_v, n_cells);
    ggml_tensor * tr  = tc.use_rows ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tc.B) : nullptr;
    ggml_tensor * tdt = tc.raw_gates ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, tc.H_v) : nullptr;
    ggml_tensor * ta  = tc.raw_gates ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, tc.H_v) : nullptr;

    ggml_tensor * res = ggml_gated_delta_net_rows(ctx, tq, tk, tv, tg, tb, ts, tr, tc.inplace);
    if (tc.raw_gates) {
        ggml_gated_delta_net_set_raw_gates(res, tdt, ta);
    }
    ggml_set_output(res);
    if (tc.inplace) {
        ggml_set_output(ts);
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, res);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu_backend);

    ggml_backend_tensor_set(tq,   q.data(),    0, q.size()    * sizeof(float));
    ggml_backend_tensor_set(tk,   k.data(),    0, k.size()    * sizeof(float));
    ggml_backend_tensor_set(tv,   v.data(),    0, v.size()    * sizeof(float));
    ggml_backend_tensor_set(tg,   g.data(),    0, g.size()    * sizeof(float));
    ggml_backend_tensor_set(tb,   beta.data(), 0, beta.size() * sizeof(float));
    ggml_backend_tensor_set(ts,   s0.data(),   0, s0.size()   * sizeof(float));
    if (tr)  ggml_backend_tensor_set(tr,  rows.data(),    0, rows.size()    * sizeof(int32_t));
    if (tdt) ggml_backend_tensor_set(tdt, dt_bias.data(), 0, dt_bias.size() * sizeof(float));
    if (ta)  ggml_backend_tensor_set(ta,  ssm_a.data(),   0, ssm_a.size()   * sizeof(float));

    assert(ggml_backend_graph_compute(cpu_backend, gf) == GGML_STATUS_SUCCESS);

    const size_t attn_elems  = (size_t) tc.S_v * tc.H_v * tc.T * tc.B;
    const size_t state_elems = (size_t) tc.S_v * tc.S_v * tc.H_v * tc.B;
    std::vector<float> full((size_t) ggml_nelements(res));
    ggml_backend_tensor_get(res, full.data(), 0, full.size() * sizeof(float));

    out_attn.assign(full.begin(), full.begin() + (ptrdiff_t) attn_elems);
    out_state.resize(state_elems);
    if (tc.inplace) {
        std::vector<float> full_s(s0.size());
        ggml_backend_tensor_get(ts, full_s.data(), 0, full_s.size() * sizeof(float));
        const size_t seq_sz = (size_t) tc.S_v * tc.S_v * tc.H_v;
        for (int64_t b = 0; b < tc.B; ++b) {
            const int64_t row = tc.use_rows ? rows[(size_t) b] : b;
            std::memcpy(out_state.data() + (size_t) b * seq_sz,
                        full_s.data() + (size_t) row * seq_sz,
                        seq_sz * sizeof(float));
        }
    } else {
        std::memcpy(out_state.data(), full.data() + attn_elems, state_elems * sizeof(float));
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void test_gdn_parity_suite(ggml_backend_t cpu_backend) {
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> d_qk(-1.0f, 1.0f);
    std::uniform_real_distribution<float> d_v(-0.4f, 0.4f);
    std::uniform_real_distribution<float> d_gate(-1.5f, 0.5f);
    std::uniform_real_distribution<float> d_beta_pre(0.05f, 0.85f);
    std::uniform_real_distribution<float> d_g_pre(-0.4f, -0.01f);

    const std::vector<gdn_test_case> cases = {
        // Bonsai-2 2B: Hv=16, Hk=16, D=128
        { "2B_T1",   128, 16, 16,   1, 1, true,  false, true  },
        { "2B_T16",  128, 16, 16,  16, 1, true,  false, false },
        { "2B_T64",  128, 16, 16,  64, 1, true,  true,  true  },
        { "2B_T128", 128, 16, 16, 128, 1, false, false, false },
        { "2B_T512", 128, 16, 16, 512, 1, true,  false, false },
        // Bonsai-2 4B: Hv=32, Hk=16, D=128 (2x GVA broadcast on V-heads)
        { "4B_T1",   128, 16, 32,   1, 1, true,  false, true  },
        { "4B_T16",  128, 16, 32,  16, 2, true,  true,  true  },
        { "4B_T64",  128, 16, 32,  64, 1, false, false, false },
        { "4B_T128", 128, 16, 32, 128, 1, true,  false, false },
        { "4B_T512", 128, 16, 32, 512, 1, true,  true,  false },
        // Non-chunk-multiple remainder + non-128 S_v
        { "2B_T77",  128, 16, 16,  77, 1, true,  false, true  },
        { "D64_T50",  64,  8, 16,  50, 1, true,  false, false },
    };

    const int chunk_modes[] = { 16, 32, 64, -1 }; // -1 = decode step reference check

    for (const auto & tc : cases) {
        const int64_t n_cells = tc.use_rows ? 4 : tc.B;
        std::vector<float> q((size_t) tc.S_v * tc.H_k * tc.T * tc.B);
        std::vector<float> k((size_t) tc.S_v * tc.H_k * tc.T * tc.B);
        std::vector<float> v((size_t) tc.S_v * tc.H_v * tc.T * tc.B);
        std::vector<float> g((size_t) tc.H_v * tc.T * tc.B);
        std::vector<float> b((size_t) tc.H_v * tc.T * tc.B);
        std::vector<float> dt_bias((size_t) tc.H_v);
        std::vector<float> ssm_a((size_t) tc.H_v);
        std::vector<float> s0((size_t) tc.S_v * tc.S_v * tc.H_v * n_cells);

        for (float & x : q) x = d_qk(rng);
        for (float & x : k) x = d_qk(rng);
        l2_normalize_heads(q, tc.S_v, tc.H_k, tc.T, tc.B);
        l2_normalize_heads(k, tc.S_v, tc.H_k, tc.T, tc.B);

        for (float & x : v) x = d_v(rng);
        for (float & x : g) x = tc.raw_gates ? d_gate(rng) : d_g_pre(rng);
        for (float & x : b) x = tc.raw_gates ? d_gate(rng) : d_beta_pre(rng);
        for (float & x : dt_bias) x = d_v(rng);
        for (float & x : ssm_a)   x = -0.15f - fabsf(d_v(rng));
        for (float & x : s0)      x = 0.05f * d_v(rng);

        std::vector<int32_t> rows;
        if (tc.use_rows) {
            rows.resize((size_t) tc.B);
            for (int64_t seq = 0; seq < tc.B; ++seq) {
                rows[(size_t) seq] = (int32_t) ((seq * 2 + 1) % n_cells);
            }
        }

        std::vector<float> ref_attn, ref_state;
        run_beehive_gdn_ref(
            cpu_backend, tc, q, k, v, g, b, dt_bias, ssm_a, s0, rows, n_cells, ref_attn, ref_state);

        for (int cmode : chunk_modes) {
            if (tc.T == 1 && cmode > 0) continue; // T=1 always takes decode path
            if (tc.T >= 512 && cmode == -1) continue; // decode step check already covered by <=128

            std::vector<float> s_work = s0;
            std::vector<float> got_attn(ref_attn.size());
            std::vector<float> got_state(ref_state.size());

            wukong_gdn_orion_params op_p = {};
            op_p.S_v           = tc.S_v;
            op_p.H_k           = tc.H_k;
            op_p.H_v           = tc.H_v;
            op_p.n_tokens      = tc.T;
            op_p.n_seqs        = tc.B;
            op_p.chunk_size    = cmode;
            op_p.use_raw_gates = tc.raw_gates;
            op_p.inplace       = tc.inplace;
            op_p.scale         = 0.0f;

            wukong_gdn_orion_f32(
                &op_p,
                q.data(), k.data(), v.data(), g.data(), b.data(),
                tc.raw_gates ? dt_bias.data() : nullptr,
                tc.raw_gates ? ssm_a.data()   : nullptr,
                s_work.data(),
                tc.inplace ? nullptr : got_state.data(),
                tc.use_rows ? rows.data() : nullptr,
                got_attn.data(),
                nullptr);

            if (tc.inplace) {
                const size_t seq_sz = (size_t) tc.S_v * tc.S_v * tc.H_v;
                for (int64_t seq = 0; seq < tc.B; ++seq) {
                    const int64_t row = tc.use_rows ? rows[(size_t) seq] : seq;
                    std::memcpy(got_state.data() + (size_t) seq * seq_sz,
                                s_work.data() + (size_t) row * seq_sz,
                                seq_sz * sizeof(float));
                }
            }

            char lbl[96];
            snprintf(lbl, sizeof(lbl), "%s_C%d_attn", tc.name, cmode);
            check_tol(lbl, got_attn, ref_attn, 1e-4f);
            snprintf(lbl, sizeof(lbl), "%s_C%d_state", tc.name, cmode);
            check_tol(lbl, got_state, ref_state, 1e-4f);
        }

        // Optional FP16 persistent state (F16C) accuracy comparison vs FP32
        if (tc.S_v == 128 && tc.B == 1) {
            std::vector<ggml_fp16_t> s_f16(s0.size());
            for (size_t i = 0; i < s0.size(); ++i) s_f16[i] = ggml_fp32_to_fp16(s0[i]);
            std::vector<ggml_fp16_t> s_f16_out(ref_state.size());
            std::vector<float> f16_attn(ref_attn.size());

            wukong_gdn_orion_params op_p = {};
            op_p.S_v           = tc.S_v;
            op_p.H_k           = tc.H_k;
            op_p.H_v           = tc.H_v;
            op_p.n_tokens      = tc.T;
            op_p.n_seqs        = tc.B;
            op_p.chunk_size    = (tc.T == 1) ? 0 : 32;
            op_p.use_raw_gates = tc.raw_gates;
            op_p.inplace       = tc.inplace;
            op_p.scale         = 0.0f;

            wukong_gdn_orion_f16_state(
                &op_p,
                q.data(), k.data(), v.data(), g.data(), b.data(),
                tc.raw_gates ? dt_bias.data() : nullptr,
                tc.raw_gates ? ssm_a.data()   : nullptr,
                s_f16.data(),
                tc.inplace ? nullptr : s_f16_out.data(),
                tc.use_rows ? rows.data() : nullptr,
                f16_attn.data(),
                0, tc.H_v * tc.B, nullptr);

            const err_stats st = compute_err(f16_attn, ref_attn);
            printf("  FP16-state [%s]: max_abs=%.6f cos_sim=%.7f\n", tc.name, st.max_abs, st.cos_sim);
            assert(st.max_abs < 2e-2f && st.cos_sim > 0.9999);
        }
    }
    printf("PASS [gdn] exact parity < 1e-4 across 2B & 4B (T=1,16,64,128,512; C=16,32,64; raw_gates/rows/inplace)\n");
}

// ----------------------------------------------------------------------------
// 4. Head-to-Head Benchmark vs Current Beehive GDN & SSM_CONV
// ----------------------------------------------------------------------------

static void benchmark_vs_beehive(ggml_backend_t cpu_backend, int n_threads) {
    printf("\n=== Benchmark: OrionsBelt GDN & SSM_CONV vs Current Beehive (threads=%d) ===\n", n_threads);
    ggml_backend_cpu_set_n_threads(cpu_backend, n_threads);
    persistent_pool pool(n_threads);

    std::mt19937 rng(9001);
    std::uniform_real_distribution<float> d_qk(-1.0f, 1.0f);
    std::uniform_real_distribution<float> d_v(-0.3f, 0.3f);
    std::uniform_real_distribution<float> d_g(-1.0f, 0.2f);

    struct bench_shape { const char * label; int64_t S_v, H_k, H_v; };
    const bench_shape shapes[] = {
        { "Bonsai-2 2B (Hv=16,Hk=16,D=128)", 128, 16, 16 },
        { "Bonsai-2 4B (Hv=32,Hk=16,D=128)", 128, 16, 32 },
    };
    const int64_t seq_lens[] = { 1, 16, 64, 128, 512 };

    for (const auto & sh : shapes) {
        printf("\n-- %s --\n", sh.label);
        printf("%-6s | %10s | %10s | %10s | %10s | %10s | %9s\n",
               "Seq", "Beehive ms", "Orion16 ms", "Orion32 ms", "Orion64 ms", "OrionF16ms", "Best Spd");
        printf("-------+------------+------------+------------+------------+------------+----------\n");

        for (int64_t T : seq_lens) {
            const int64_t B = 1;
            const int iters = (T == 1) ? 400 : (T <= 64 ? 40 : (T <= 128 ? 20 : 6));
            const int warmup = 3;

            std::vector<float> q((size_t) sh.S_v * sh.H_k * T * B);
            std::vector<float> k((size_t) sh.S_v * sh.H_k * T * B);
            std::vector<float> v((size_t) sh.S_v * sh.H_v * T * B);
            std::vector<float> g((size_t) sh.H_v * T * B);
            std::vector<float> b((size_t) sh.H_v * T * B);
            std::vector<float> dt((size_t) sh.H_v);
            std::vector<float> sa((size_t) sh.H_v);
            std::vector<float> s0((size_t) sh.S_v * sh.S_v * sh.H_v * B);
            std::vector<ggml_fp16_t> s0_f16(s0.size());
            std::vector<float> attn((size_t) sh.S_v * sh.H_v * T * B);

            for (float & x : q)  x = d_qk(rng);
            for (float & x : k)  x = d_qk(rng);
            l2_normalize_heads(q, sh.S_v, sh.H_k, T, B);
            l2_normalize_heads(k, sh.S_v, sh.H_k, T, B);
            for (float & x : v)  x = d_v(rng);
            for (float & x : g)  x = d_g(rng);
            for (float & x : b)  x = d_g(rng);
            for (float & x : dt) x = d_v(rng);
            for (float & x : sa) x = -0.2f;
            for (size_t i = 0; i < s0.size(); ++i) {
                s0[i] = 0.05f * d_v(rng);
                s0_f16[i] = ggml_fp32_to_fp16(s0[i]);
            }

            // Build Beehive graph once and measure graph_compute
            ggml_init_params gp = { 256 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(gp);
            ggml_tensor * tq  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sh.S_v, sh.H_k, T, B);
            ggml_tensor * tk  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sh.S_v, sh.H_k, T, B);
            ggml_tensor * tv  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sh.S_v, sh.H_v, T, B);
            ggml_tensor * tg  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,      sh.H_v, T, B);
            ggml_tensor * tb  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,      sh.H_v, T, B);
            ggml_tensor * ts  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sh.S_v, sh.S_v, sh.H_v, B);
            ggml_tensor * tdt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, sh.H_v);
            ggml_tensor * ta  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, sh.H_v);
            ggml_tensor * res = ggml_gated_delta_net_rows(ctx, tq, tk, tv, tg, tb, ts, nullptr, true);
            ggml_gated_delta_net_set_raw_gates(res, tdt, ta);
            ggml_set_output(res);
            ggml_set_output(ts);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, res);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu_backend);
            ggml_backend_tensor_set(tq,  q.data(),  0, q.size()  * sizeof(float));
            ggml_backend_tensor_set(tk,  k.data(),  0, k.size()  * sizeof(float));
            ggml_backend_tensor_set(tv,  v.data(),  0, v.size()  * sizeof(float));
            ggml_backend_tensor_set(tg,  g.data(),  0, g.size()  * sizeof(float));
            ggml_backend_tensor_set(tb,  b.data(),  0, b.size()  * sizeof(float));
            ggml_backend_tensor_set(ts,  s0.data(), 0, s0.size() * sizeof(float));
            ggml_backend_tensor_set(tdt, dt.data(), 0, dt.size() * sizeof(float));
            ggml_backend_tensor_set(ta,  sa.data(), 0, sa.size() * sizeof(float));

            for (int w = 0; w < warmup; ++w) {
                ggml_backend_graph_compute(cpu_backend, gf);
            }
            const auto t_b0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                ggml_backend_graph_compute(cpu_backend, gf);
            }
            const auto t_b1 = std::chrono::steady_clock::now();
            const double beehive_ms = std::chrono::duration<double, std::milli>(t_b1 - t_b0).count() / iters;

            ggml_backend_buffer_free(buf);
            ggml_free(ctx);

            auto bench_orion = [&](int cmode, bool f16_state) -> double {
                wukong_gdn_orion_params op_p = {};
                op_p.S_v           = sh.S_v;
                op_p.H_k           = sh.H_k;
                op_p.H_v           = sh.H_v;
                op_p.n_tokens      = T;
                op_p.n_seqs        = B;
                op_p.chunk_size    = cmode;
                op_p.use_raw_gates = true;
                op_p.inplace       = true;
                op_p.scale         = 0.0f;

                const size_t nbq1 = (size_t) sh.S_v * sizeof(float);
                const size_t nbq2 = nbq1 * (size_t) sh.H_k;
                const size_t nbq3 = nbq2 * (size_t) T;
                const size_t nbv1 = (size_t) sh.S_v * sizeof(float);
                const size_t nbv2 = nbv1 * (size_t) sh.H_v;
                const size_t nbv3 = nbv2 * (size_t) T;
                const size_t nbg1 = sizeof(float);
                const size_t nbg2 = nbg1 * (size_t) sh.H_v;
                const size_t nbg3 = nbg2 * (size_t) T;
                const int64_t state_stride = sh.S_v * sh.S_v * sh.H_v;

                auto run_once = [&]() {
                    pool.parallel_for(sh.H_v * B, [&](int64_t ir0, int64_t ir1) {
                        if (f16_state) {
                            wukong_gdn_orion_f16_state(
                                &op_p, q.data(), k.data(), v.data(), g.data(), b.data(),
                                dt.data(), sa.data(), s0_f16.data(), nullptr, nullptr,
                                attn.data(), ir0, ir1, nullptr);
                        } else {
                            wukong_gdn_orion_f32_strided(
                                &op_p,
                                q.data(), nbq1, nbq2, nbq3,
                                k.data(), nbq1, nbq2, nbq3,
                                v.data(), nbv1, nbv2, nbv3,
                                g.data(), nbg1, nbg2, nbg3,
                                b.data(), nbg1, nbg2, nbg3,
                                dt.data(), sa.data(),
                                s0.data(), state_stride, nullptr, nullptr,
                                attn.data(), ir0, ir1, nullptr);
                        }
                    });
                };

                for (int w = 0; w < warmup; ++w) run_once();
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it) run_once();
                const auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
            };

            const double o16  = (T == 1) ? bench_orion(0, false) : bench_orion(16, false);
            const double o32  = (T == 1) ? o16                   : bench_orion(32, false);
            const double o64  = (T == 1) ? o16                   : bench_orion(64, false);
            const double of16 = bench_orion(T == 1 ? 0 : 32, true);
            const double best_f32 = std::min({ o16, o32, o64 });

            printf("T=%-4lld | %10.3f | %10.3f | %10.3f | %10.3f | %10.3f | %8.2fx\n",
                   (long long) T, beehive_ms, o16, o32, o64, of16, beehive_ms / best_f32);
        }
    }

    // SSM_CONV + SiLU Benchmark
    printf("\n-- SSM_CONV (k=4) + SiLU Benchmark --\n");
    printf("%-10s | %-6s | %14s | %14s | %9s\n", "Channels", "Seq", "Beehive+SiLU", "Orion Fused", "Speedup");
    printf("-----------+--------+----------------+----------------+----------\n");
    for (int64_t nr : { (int64_t) 6144, (int64_t) 8192 }) {
        for (int64_t T : { (int64_t) 1, (int64_t) 128, (int64_t) 512 }) {
            const int iters = (T == 1) ? 400 : 30;
            const int64_t ncs = 3 + T;
            std::vector<float> s0((size_t) ncs * nr);
            std::vector<float> s1((size_t) 4 * nr);
            std::vector<float> dst((size_t) nr * T);
            for (float & x : s0) x = d_v(rng);
            for (float & x : s1) x = d_v(rng);

            ggml_init_params gp = { 128 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(gp);
            ggml_tensor * ts0  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ncs, nr, 1);
            ggml_tensor * ts1  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, nr);
            ggml_tensor * conv = ggml_ssm_conv(ctx, ts0, ts1);
            ggml_tensor * silu = ggml_silu(ctx, conv);
            ggml_set_output(silu);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, silu);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu_backend);
            ggml_backend_tensor_set(ts0, s0.data(), 0, s0.size() * sizeof(float));
            ggml_backend_tensor_set(ts1, s1.data(), 0, s1.size() * sizeof(float));

            for (int w = 0; w < 3; ++w) ggml_backend_graph_compute(cpu_backend, gf);
            const auto tb0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) ggml_backend_graph_compute(cpu_backend, gf);
            const auto tb1 = std::chrono::steady_clock::now();
            const double bee_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count() / iters;

            ggml_backend_buffer_free(buf);
            ggml_free(ctx);

            auto run_orion_conv = [&]() {
                pool.parallel_for(nr, [&](int64_t ir0, int64_t ir1) {
                    wukong_ssm_conv_orion_f32(
                        s0.data(), sizeof(float), (size_t) ncs * sizeof(float), (size_t) ncs * nr * sizeof(float),
                        s1.data(), 4 * sizeof(float),
                        dst.data(), sizeof(float), (size_t) nr * sizeof(float), (size_t) nr * T * sizeof(float),
                        ncs, nr, T, 1, ir0, ir1, true);
                });
            };
            for (int w = 0; w < 3; ++w) run_orion_conv();
            const auto to0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) run_orion_conv();
            const auto to1 = std::chrono::steady_clock::now();
            const double ori_ms = std::chrono::duration<double, std::milli>(to1 - to0).count() / iters;

            printf("nr=%-7lld | T=%-4lld | %11.3f ms | %11.3f ms | %8.2fx\n",
                   (long long) nr, (long long) T, bee_ms, ori_ms, bee_ms / ori_ms);
        }
    }
}

} // namespace

int main(int argc, char ** argv) {
    (void) argc;
    (void) argv;

    if (!std::getenv("BEEHIVE_GDN_ORION")) {
#ifdef _WIN32
        _putenv_s("BEEHIVE_GDN_ORION", "0");
#else
        setenv("BEEHIVE_GDN_ORION", "0", 0);
#endif
    }

    ggml_backend_t cpu_backend = ggml_backend_cpu_init();
    assert(cpu_backend != nullptr);

    const int hw_threads = (int) std::thread::hardware_concurrency();
    const int n_threads  = std::max(1, std::min(8, hw_threads > 0 ? hw_threads : 4));
    ggml_backend_cpu_set_n_threads(cpu_backend, n_threads);

    printf("test-gdn-orion: n_threads=%d (AVX=%d FMA=%d FMA4=%d F16C=%d AVX2=%d)\n",
           n_threads, ggml_cpu_has_avx(), ggml_cpu_has_fma(), ggml_cpu_has_fma4(),
           ggml_cpu_has_f16c(), ggml_cpu_has_avx2());

    test_orion_primitives();
    test_ssm_conv_parity(cpu_backend);
    test_gdn_parity_suite(cpu_backend);
    benchmark_vs_beehive(cpu_backend, 1);
    benchmark_vs_beehive(cpu_backend, n_threads);

    ggml_backend_free(cpu_backend);
    printf("\nALL test-gdn-orion GATES PASSED\n");
    return 0;
}
