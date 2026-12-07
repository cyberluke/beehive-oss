#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"
#include "wukong-rsr.h"
#include "wukong-ternary.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, (double) std::fabs(a[i] - b[i]));
    }
    return m;
}

static double max_rel_diff(const std::vector<float> & a, const std::vector<float> & b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double denom = std::max(1.0, (double) std::fabs(b[i]));
        m = std::max(m, (double) std::fabs(a[i] - b[i]) / denom);
    }
    return m;
}

static void fill_random_i8(
    std::mt19937 & rng, std::vector<int8_t> & W, int32_t m, int32_t n, int mode) {
    W.resize((size_t) m * n);
    if (mode == 0) {
        // Uniform ternary {-1, 0, +1}
        std::uniform_int_distribution<int> dist(-1, 1);
        for (auto & x : W) x = (int8_t) dist(rng);
    } else if (mode == 1) {
        // Pure binary {0, 1}
        std::uniform_int_distribution<int> dist(0, 1);
        for (auto & x : W) x = (int8_t) dist(rng);
    } else if (mode == 2) {
        // Structured / redundant ternary (repeated column motifs + sparsity)
        std::uniform_int_distribution<int> dist(0, 9);
        for (int32_t r = 0; r < m; ++r) {
            for (int32_t c = 0; c < n; ++c) {
                const int v = dist(rng);
                if (v < 6)      W[(size_t) r * n + c] = 0;
                else if (v < 8) W[(size_t) r * n + c] = 1;
                else            W[(size_t) r * n + c] = -1;
            }
        }
    } else {
        // 4-valued PQ2_0/Q2_0-like {-1, 0, +1, +2}
        std::uniform_int_distribution<int> dist(-1, 2);
        for (auto & x : W) x = (int8_t) dist(rng);
    }
}

static void fill_random_f32(std::mt19937 & rng, std::vector<float> & v, int32_t n, bool integer_vals) {
    v.resize((size_t) n);
    if (integer_vals) {
        std::uniform_int_distribution<int> dist(-4, 4);
        for (auto & x : v) x = (float) dist(rng);
    } else {
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        for (auto & x : v) x = dist(rng);
    }
}

static bool test_i8_parity(std::mt19937 & rng) {
    const wukong_rsr_algo ternary_algos[] = {
        WUKONG_RSR_ALGO_SPLIT_SCATTER,
        WUKONG_RSR_ALGO_SPLIT_RSRPP,
        WUKONG_RSR_ALGO_TERNARY_UNIFIED,
        WUKONG_RSR_ALGO_TERNARY_ANTIPODAL,
        WUKONG_RSR_ALGO_TERNARY_ANTIPODAL_RSRPP,
    };
    const wukong_rsr_algo binary_algos[] = {
        WUKONG_RSR_ALGO_BINARY_SCATTER,
        WUKONG_RSR_ALGO_BINARY_RSRPP,
    };
    const wukong_rsr_isa isas[] = {
        WUKONG_RSR_ISA_SCALAR,
        WUKONG_RSR_ISA_PILEDRIVER,
    };

    struct shape_cfg {
        int32_t m;
        int32_t n;
        int32_t k;
        int32_t tile_cols;
        wukong_rsr_scale_mode smode;
        int32_t sbk;
        int     wmode;
        bool    int_v;
    };
    const shape_cfg cfgs[] = {
        { 131,  256, 3,   0, WUKONG_RSR_SCALE_NONE,     0,   0, true  }, // exact 0.0 integer test, m % k != 0
        { 128,  512, 4,   0, WUKONG_RSR_SCALE_PER_ROW,  0,   0, false }, // uniform row scale
        { 130,  384, 6, 128, WUKONG_RSR_SCALE_PER_TILE, 128, 2, false }, // structured + per-tile scale + m % k != 0
        { 256,  512, 8, 256, WUKONG_RSR_SCALE_PER_TILE, 256, 0, false }, // k=8, tile=256
        {  96,  256, 10, 128, WUKONG_RSR_SCALE_PER_ROW, 0,   2, false }, // k=10 max RSR++
        { 128,  512, 4, 128, WUKONG_RSR_SCALE_PER_TILE, 128, 3, false }, // 4-valued {-1,0,+1,+2}
    };

    for (const auto & c : cfgs) {
        std::vector<int8_t> W;
        fill_random_i8(rng, W, c.m, c.n, c.wmode);
        std::vector<float> v;
        fill_random_f32(rng, v, c.n, c.int_v);

        std::vector<float> scales;
        if (c.smode == WUKONG_RSR_SCALE_PER_ROW) {
            scales.resize((size_t) c.m);
            std::uniform_real_distribution<float> sd(0.01f, 0.25f);
            for (auto & s : scales) s = sd(rng);
        } else if (c.smode == WUKONG_RSR_SCALE_PER_TILE) {
            const int32_t n_sb = (c.n + c.sbk - 1) / c.sbk;
            scales.resize((size_t) c.m * n_sb);
            std::uniform_real_distribution<float> sd(0.005f, 0.05f);
            for (auto & s : scales) s = sd(rng);
        }

        std::vector<float> ref(c.m, 0.0f);
        wukong_rsr_ref_gemv_i8(
            W.data(), c.m, c.n, scales.empty() ? nullptr : scales.data(), c.smode, c.sbk, v.data(), ref.data());

        for (auto algo : ternary_algos) {
            wukong_rsr_prep_params p = wukong_rsr_default_prep_params();
            p.k         = c.k;
            p.tile_cols = c.tile_cols;
            p.algo      = algo;

            wukong_rsr_matrix * mat = wukong_rsr_preprocess_i8(
                W.data(), c.m, c.n, scales.empty() ? nullptr : scales.data(), c.smode, c.sbk, &p);
            if (!mat) {
                std::fprintf(stderr, "FAIL: preprocess_i8 null for algo=%s m=%d n=%d k=%d\n",
                             wukong_rsr_algo_name(algo), c.m, c.n, c.k);
                return false;
            }

            for (auto isa : isas) {
                std::vector<float> out(c.m, 0.0f);
                wukong_rsr_gemv_f32(mat, v.data(), out.data(), isa, 0, 1);
                const double err = max_abs_diff(out, ref);
                const double tol = c.int_v ? 0.0 : 1e-5;
                if (err > tol) {
                    std::fprintf(stderr, "FAIL: parity algo=%s isa=%d m=%d n=%d k=%d err=%.8g tol=%.8g\n",
                                 wukong_rsr_algo_name(algo), (int) isa, c.m, c.n, c.k, err, tol);
                    wukong_rsr_free(mat);
                    return false;
                }
            }

            // Multi-thread slice parity (nth=4)
            {
                std::vector<float> out_mt(c.m, 0.0f);
                std::vector<std::thread> ths;
                for (int t = 0; t < 4; ++t) {
                    ths.emplace_back([&, t]() {
                        wukong_rsr_gemv_f32(mat, v.data(), out_mt.data(), WUKONG_RSR_ISA_PILEDRIVER, t, 4);
                    });
                }
                for (auto & th : ths) th.join();
                const double err = max_abs_diff(out_mt, ref);
                if (err > 1e-5) {
                    std::fprintf(stderr, "FAIL: MT parity algo=%s err=%.8g\n", wukong_rsr_algo_name(algo), err);
                    wukong_rsr_free(mat);
                    return false;
                }
            }

            wukong_rsr_free(mat);
        }
    }

    // Pure binary {0, 1} tests
    {
        const int32_t m = 135, n = 512;
        std::vector<int8_t> W;
        fill_random_i8(rng, W, m, n, 1);
        std::vector<float> v;
        fill_random_f32(rng, v, n, true);
        std::vector<float> ref(m, 0.0f);
        wukong_rsr_ref_gemv_i8(W.data(), m, n, nullptr, WUKONG_RSR_SCALE_NONE, 0, v.data(), ref.data());

        for (auto algo : binary_algos) {
            for (int k : { 4, 8 }) {
                wukong_rsr_prep_params p = wukong_rsr_default_prep_params();
                p.k = k;
                p.algo = algo;
                wukong_rsr_matrix * mat = wukong_rsr_preprocess_i8(
                    W.data(), m, n, nullptr, WUKONG_RSR_SCALE_NONE, 0, &p);
                if (!mat) return false;
                std::vector<float> out(m, 0.0f);
                wukong_rsr_gemv_f32(mat, v.data(), out.data(), WUKONG_RSR_ISA_PILEDRIVER, 0, 1);
                const double err = max_abs_diff(out, ref);
                wukong_rsr_free(mat);
                if (err > 0.0) {
                    std::fprintf(stderr, "FAIL: binary parity algo=%s k=%d err=%.8g\n",
                                 wukong_rsr_algo_name(algo), k, err);
                    return false;
                }
            }
        }
    }

    // GEMM (nr=5) + batch (3 sibling matrices) parity
    {
        const int32_t m = 128, n = 256, nr = 5;
        std::vector<int8_t> W0, W1, W2;
        fill_random_i8(rng, W0, m, n, 0);
        fill_random_i8(rng, W1, m, n, 2);
        fill_random_i8(rng, W2, m, n, 3);
        std::vector<float> V((size_t) nr * n);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto & x : V) x = dist(rng);

        wukong_rsr_prep_params p = wukong_rsr_default_prep_params();
        p.k = 4;
        p.algo = WUKONG_RSR_ALGO_TERNARY_ANTIPODAL;
        wukong_rsr_matrix * m0 = wukong_rsr_preprocess_i8(W0.data(), m, n, nullptr, WUKONG_RSR_SCALE_NONE, 0, &p);
        p.algo = WUKONG_RSR_ALGO_TERNARY_ANTIPODAL_RSRPP;
        wukong_rsr_matrix * m1 = wukong_rsr_preprocess_i8(W1.data(), m, n, nullptr, WUKONG_RSR_SCALE_NONE, 0, &p);
        p.algo = WUKONG_RSR_ALGO_SPLIT_SCATTER;
        wukong_rsr_matrix * m2 = wukong_rsr_preprocess_i8(W2.data(), m, n, nullptr, WUKONG_RSR_SCALE_NONE, 0, &p);

        std::vector<float> out_gemm((size_t) nr * m, 0.0f);
        wukong_rsr_gemm_f32(m0, V.data(), nr, n, out_gemm.data(), m, WUKONG_RSR_ISA_PILEDRIVER, 0, 1);
        for (int r = 0; r < nr; ++r) {
            std::vector<float> ref(m, 0.0f);
            wukong_rsr_ref_gemv_i8(W0.data(), m, n, nullptr, WUKONG_RSR_SCALE_NONE, 0, V.data() + (size_t) r * n, ref.data());
            std::vector<float> got(out_gemm.begin() + (size_t) r * m, out_gemm.begin() + (size_t) (r + 1) * m);
            if (max_abs_diff(got, ref) > 1e-5) {
                std::fprintf(stderr, "FAIL: gemm row %d parity\n", r);
                return false;
            }
        }

        const wukong_rsr_matrix * mats[3] = { m0, m1, m2 };
        std::vector<float> o0(m), o1(m), o2(m), r0(m), r1(m), r2(m);
        float * outs[3] = { o0.data(), o1.data(), o2.data() };
        wukong_rsr_gemv_batch_f32(3, mats, V.data(), outs, WUKONG_RSR_ISA_PILEDRIVER, 0, 1);
        wukong_rsr_ref_gemv_i8(W0.data(), m, n, nullptr, WUKONG_RSR_SCALE_NONE, 0, V.data(), r0.data());
        wukong_rsr_ref_gemv_i8(W1.data(), m, n, nullptr, WUKONG_RSR_SCALE_NONE, 0, V.data(), r1.data());
        wukong_rsr_ref_gemv_i8(W2.data(), m, n, nullptr, WUKONG_RSR_SCALE_NONE, 0, V.data(), r2.data());
        if (max_abs_diff(o0, r0) > 1e-5 || max_abs_diff(o1, r1) > 1e-5 || max_abs_diff(o2, r2) > 1e-5) {
            std::fprintf(stderr, "FAIL: batch parity\n");
            return false;
        }

        wukong_rsr_free(m0);
        wukong_rsr_free(m1);
        wukong_rsr_free(m2);
    }

    std::printf("[PASS] test_i8_parity (all 7 algos, SCALAR+PILEDRIVER, MT, GEMM, batch)\n");
    return true;
}

static bool test_ggml_formats_and_c27_c14_parity(std::mt19937 & rng) {
    const ggml_type types[] = {
        GGML_TYPE_PTQ1_0,
        GGML_TYPE_TQ1_0,
        GGML_TYPE_TQ2_0,
        GGML_TYPE_PQ2_0,
        GGML_TYPE_Q2_0,
    };
    const int32_t m = 128;
    const int32_t n = 512;

    std::vector<float> w_f32((size_t) m * n);
    std::uniform_real_distribution<float> wdist(-0.5f, 0.5f);
    for (auto & x : w_f32) x = wdist(rng);

    std::vector<float> v_f32(n);
    std::uniform_real_distribution<float> vdist(-1.5f, 1.5f);
    for (auto & x : v_f32) x = vdist(rng);

    const auto * q8_0_tr = ggml_get_type_traits(GGML_TYPE_Q8_0);
    const auto * q8_k_tr = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    std::vector<block_q8_0> v_q8_0(n / QK8_0);
    std::vector<block_q8_K> v_q8_k(n / QK_K);
    q8_0_tr->from_float_ref(v_f32.data(), v_q8_0.data(), n);
    q8_k_tr->from_float(v_f32.data(), v_q8_k.data(), n);

    for (ggml_type t : types) {
        const auto * tr = ggml_get_type_traits(t);
        const size_t row_bytes = ggml_row_size(t, n);
        std::vector<uint8_t> W_ggml((size_t) m * row_bytes);
        for (int32_t r = 0; r < m; ++r) {
            tr->from_float_ref(w_f32.data() + (size_t) r * n, W_ggml.data() + (size_t) r * row_bytes, n);
        }

        std::vector<float> ref_f32(m, 0.0f);
        wukong_rsr_ref_gemv_ggml(W_ggml.data(), t, m, n, v_f32.data(), ref_f32.data());

        for (auto algo : { WUKONG_RSR_ALGO_SPLIT_RSRPP, WUKONG_RSR_ALGO_TERNARY_UNIFIED, WUKONG_RSR_ALGO_TERNARY_ANTIPODAL, WUKONG_RSR_ALGO_TERNARY_ANTIPODAL_RSRPP }) {
            wukong_rsr_prep_params p = wukong_rsr_default_prep_params();
            p.k    = 4;
            p.algo = algo;
            wukong_rsr_matrix * mat = wukong_rsr_preprocess_ggml(W_ggml.data(), t, m, n, &p);
            if (!mat) {
                std::fprintf(stderr, "FAIL: preprocess_ggml null type=%s algo=%s\n",
                             ggml_type_name(t), wukong_rsr_algo_name(algo));
                return false;
            }
            std::vector<float> out_f32(m, 0.0f);
            wukong_rsr_gemv_f32(mat, v_f32.data(), out_f32.data(), WUKONG_RSR_ISA_PILEDRIVER, 0, 1);
            const double rel = max_rel_diff(out_f32, ref_f32);
            if (rel > 1e-5) {
                std::fprintf(stderr, "FAIL: ggml f32 parity type=%s algo=%s rel=%.8g\n",
                             ggml_type_name(t), wukong_rsr_algo_name(algo), rel);
                wukong_rsr_free(mat);
                return false;
            }

            // Parity against Wukong C-27 / C-14 / native Q8 vec_dot on identical Q8_0 input
            if (t == GGML_TYPE_PTQ1_0) {
                std::vector<float> out_q8(m, 0.0f);
                wukong_rsr_gemv_q8_0(mat, v_q8_0.data(), out_q8.data(), nullptr, WUKONG_RSR_ISA_PILEDRIVER, 0, 1);

                // C-27 x16
                const int nb = n / QK_PTQ1_0;
                std::vector<block_ptq1_0_c27x16> packed_c27((size_t) (m / 16) * nb);
                for (int r16 = 0; r16 < m / 16; ++r16) {
                    for (int l = 0; l < nb; ++l) {
                        wukong_pack_ptq1_0_c27x16(
                            ((const block_ptq1_0 *) W_ggml.data()) + (size_t) r16 * 16 * nb + l,
                            nb, &packed_c27[(size_t) r16 * nb + l]);
                    }
                }
                std::vector<wukong_c27_triplet_lut> lut_c27((size_t) nb * 44);
                wukong_c27_build_lut_q8_0(v_q8_0.data(), n / QK8_0, lut_c27.data());
                std::vector<float> out_c27(m, 0.0f);
                wukong_c27_gemv_ptq1_0_x16(n, out_c27.data(), packed_c27.data(), v_q8_0.data(), lut_c27.data(), m);

                // C-14 geo
                std::vector<block_ptq1_0_c14x16> packed_c14((size_t) (m / 16) * nb);
                for (int r16 = 0; r16 < m / 16; ++r16) {
                    for (int l = 0; l < nb; ++l) {
                        wukong_pack_ptq1_0_c14x16(
                            ((const block_ptq1_0 *) W_ggml.data()) + (size_t) r16 * 16 * nb + l,
                            nb, &packed_c14[(size_t) r16 * nb + l]);
                    }
                }
                std::vector<float> out_c14(m, 0.0f);
                wukong_c14_geo_gemv_ptq1_0_x16(n, out_c14.data(), packed_c14.data(), v_q8_0.data(), m);

                const double err_c27 = max_abs_diff(out_q8, out_c27);
                const double err_c14 = max_abs_diff(out_q8, out_c14);
                if (err_c27 > 1e-4 || err_c14 > 1e-4) {
                    std::fprintf(stderr, "FAIL: PTQ1_0 parity vs C27(%.6g) / C14(%.6g)\n", err_c27, err_c14);
                    wukong_rsr_free(mat);
                    return false;
                }
            } else if (t == GGML_TYPE_TQ1_0) {
                std::vector<float> out_q8k(m, 0.0f);
                wukong_rsr_gemv_q8_K(mat, v_q8_k.data(), out_q8k.data(), nullptr, WUKONG_RSR_ISA_PILEDRIVER, 0, 1);
                const int nb = n / QK_K;
                std::vector<block_tq1_0_c27x16> packed_c27((size_t) (m / 16) * nb);
                for (int r16 = 0; r16 < m / 16; ++r16) {
                    for (int l = 0; l < nb; ++l) {
                        wukong_pack_tq1_0_c27x16(
                            ((const block_tq1_0 *) W_ggml.data()) + (size_t) r16 * 16 * nb + l,
                            nb, &packed_c27[(size_t) r16 * nb + l]);
                    }
                }
                std::vector<wukong_c27_triplet_lut> lut_c27((size_t) nb * 86);
                wukong_c27_build_lut_q8_K(v_q8_k.data(), nb, lut_c27.data());
                std::vector<float> out_c27(m, 0.0f);
                wukong_c27_gemv_tq1_0_x16(n, out_c27.data(), packed_c27.data(), v_q8_k.data(), lut_c27.data(), m);
                const double err_c27 = max_abs_diff(out_q8k, out_c27);
                if (err_c27 > 1e-4) {
                    std::fprintf(stderr, "FAIL: TQ1_0 parity vs C27(%.6g)\n", err_c27);
                    wukong_rsr_free(mat);
                    return false;
                }
            }
            wukong_rsr_free(mat);
        }
    }

    std::printf("[PASS] test_ggml_formats_and_c27_c14_parity (PTQ1_0, TQ1_0, TQ2_0, PQ2_0, Q2_0; C-27 & C-14 parity <1e-4)\n");
    return true;
}

class SimplePool {
public:
    explicit SimplePool(int n_threads) : nth_(n_threads) {
        for (int t = 1; t < nth_; ++t) {
            workers_.emplace_back([this, t]() {
                int local_gen = 0;
                for (;;) {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_start_.wait(lk, [&]() { return stop_ || gen_ != local_gen; });
                    if (stop_) return;
                    local_gen = gen_;
                    auto fn = fn_;
                    lk.unlock();
                    fn(t, nth_);
                    if (done_cnt_.fetch_add(1, std::memory_order_acq_rel) + 1 == nth_ - 1) {
                        std::lock_guard<std::mutex> lk2(mu_);
                        cv_done_.notify_one();
                    }
                }
            });
        }
    }
    ~SimplePool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_start_.notify_all();
        for (auto & w : workers_) w.join();
    }
    void run(std::function<void(int, int)> fn) {
        if (nth_ <= 1) {
            fn(0, 1);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = std::move(fn);
            done_cnt_.store(0, std::memory_order_release);
            ++gen_;
        }
        cv_start_.notify_all();
        fn_(0, nth_);
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return done_cnt_.load(std::memory_order_acquire) == nth_ - 1; });
    }
private:
    int nth_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_, cv_done_;
    std::function<void(int, int)> fn_;
    std::atomic<int> done_cnt_{0};
    int gen_ = 0;
    bool stop_ = false;
};

static void run_bonsai_microbench(int iters, int mt_threads) {
    struct shape_t {
        int32_t m;
        int32_t n;
    };
    const shape_t shapes[] = {
        { 2048, 6144 },
        { 6144, 2048 },
        { 2560, 8192 },
        { 9216, 2560 },
    };

    SimplePool pool(mt_threads);
    std::mt19937 rng(42);
    const auto * ptq_tr = ggml_get_type_traits(GGML_TYPE_PTQ1_0);
    const auto * q8_tr  = ggml_get_type_traits(GGML_TYPE_Q8_0);

    std::printf("\n=== Windows Bonsai 2B/4B Shape Microbench (iters=%d, mt_threads=%d, AVX2=OFF) ===\n",
                iters, mt_threads);
    std::printf("%-11s | %-30s | %5s | %6s | %8s | %8s | %8s | %7s\n",
                "Shape(mxn)", "Kernel / Algo", "bpw", "avgGrp", "1T(us)", "MT(us)", "1T_GB/s", "MT_vsC27");
    std::printf("------------+--------------------------------+-------+--------+----------+----------+----------+---------\n");

    for (const auto & sh : shapes) {
        const int32_t m = sh.m;
        const int32_t n = sh.n;
        const int32_t nb = n / QK_PTQ1_0;
        const size_t row_bytes = ggml_row_size(GGML_TYPE_PTQ1_0, n);

        std::vector<float> w_f32((size_t) m * n);
        std::uniform_real_distribution<float> wdist(-0.5f, 0.5f);
        for (auto & x : w_f32) x = wdist(rng);

        std::vector<uint8_t> W_ptq((size_t) m * row_bytes);
        for (int32_t r = 0; r < m; ++r) {
            ptq_tr->from_float_ref(w_f32.data() + (size_t) r * n, W_ptq.data() + (size_t) r * row_bytes, n);
        }

        // Dense uniform-row-scale ternary i8 and 80%-sparse ternary i8
        std::vector<int8_t> W_i8((size_t) m * n);
        std::vector<int8_t> W_sp((size_t) m * n);
        std::vector<float> row_scales((size_t) m, 0.02f);
        {
            std::uniform_int_distribution<int> tdist(-1, 1);
            std::uniform_int_distribution<int> sdist(0, 9);
            for (size_t i = 0; i < W_i8.size(); ++i) {
                W_i8[i] = (int8_t) tdist(rng);
                const int s = sdist(rng);
                W_sp[i] = (s == 0) ? 1 : (s == 1 ? -1 : 0);
            }
        }

        std::vector<float> v_f32(n);
        std::uniform_real_distribution<float> vdist(-1.0f, 1.0f);
        for (auto & x : v_f32) x = vdist(rng);
        std::vector<block_q8_0> v_q8(n / QK8_0);
        q8_tr->from_float_ref(v_f32.data(), v_q8.data(), n);

        std::vector<float> out(m, 0.0f);

        // 1. Wukong C-27 x16 baseline
        std::vector<block_ptq1_0_c27x16> packed_c27((size_t) (m / 16) * nb);
        for (int r16 = 0; r16 < m / 16; ++r16) {
            for (int l = 0; l < nb; ++l) {
                wukong_pack_ptq1_0_c27x16(
                    ((const block_ptq1_0 *) W_ptq.data()) + (size_t) r16 * 16 * nb + l,
                    nb, &packed_c27[(size_t) r16 * nb + l]);
            }
        }
        std::vector<wukong_c27_triplet_lut> lut_c27((size_t) nb * 44);

        auto time_fn = [&](auto && fn) -> double {
            fn();
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) fn();
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        };

        const double c27_1t = time_fn([&]() {
            wukong_c27_build_lut_q8_0(v_q8.data(), n / QK8_0, lut_c27.data());
            wukong_c27_gemv_ptq1_0_x16(n, out.data(), packed_c27.data(), v_q8.data(), lut_c27.data(), m);
        });
        const double c27_mt = time_fn([&]() {
            wukong_c27_build_lut_q8_0(v_q8.data(), n / QK8_0, lut_c27.data());
            const int r16_tot = m / 16;
            pool.run([&](int t, int nth) {
                const int b0 = (r16_tot * t) / nth;
                const int b1 = (r16_tot * (t + 1)) / nth;
                if (b0 < b1) {
                    wukong_c27_gemv_ptq1_0_x16(
                        n, out.data() + b0 * 16, packed_c27.data() + (size_t) b0 * nb,
                        v_q8.data(), lut_c27.data(), (b1 - b0) * 16);
                }
            });
        });
        const double c27_bytes = (double) packed_c27.size() * sizeof(block_ptq1_0_c27x16);
        char shp_buf[32];
        std::snprintf(shp_buf, sizeof(shp_buf), "%dx%d", m, n);
        std::printf("%-11s | %-30s | %5.2f | %6s | %8.1f | %8.1f | %8.2f | %6.2fx\n",
                    shp_buf, "Wukong C-27 x16 (Q8_0)",
                    (c27_bytes * 8.0) / ((double) m * n), "-",
                    c27_1t, c27_mt, (c27_bytes / 1e9) / (c27_1t / 1e6), 1.0);

        // 2. Wukong C-14 geo baseline
        std::vector<block_ptq1_0_c14x16> packed_c14((size_t) (m / 16) * nb);
        for (int r16 = 0; r16 < m / 16; ++r16) {
            for (int l = 0; l < nb; ++l) {
                wukong_pack_ptq1_0_c14x16(
                    ((const block_ptq1_0 *) W_ptq.data()) + (size_t) r16 * 16 * nb + l,
                    nb, &packed_c14[(size_t) r16 * nb + l]);
            }
        }
        const double c14_1t = time_fn([&]() {
            wukong_c14_geo_gemv_ptq1_0_x16(n, out.data(), packed_c14.data(), v_q8.data(), m);
        });
        const double c14_mt = time_fn([&]() {
            const int r16_tot = m / 16;
            pool.run([&](int t, int nth) {
                const int b0 = (r16_tot * t) / nth;
                const int b1 = (r16_tot * (t + 1)) / nth;
                if (b0 < b1) {
                    wukong_c14_geo_gemv_ptq1_0_x16(
                        n, out.data() + b0 * 16, packed_c14.data() + (size_t) b0 * nb,
                        v_q8.data(), (b1 - b0) * 16);
                }
            });
        });
        std::printf("%-11s | %-30s | %5.2f | %6s | %8.1f | %8.1f | %8.2f | %6.2fx\n",
                    shp_buf, "Wukong C-14 geo (Q8_0)",
                    (c27_bytes * 8.0) / ((double) m * n), "-",
                    c14_1t, c14_mt, (c27_bytes / 1e9) / (c14_1t / 1e6), c27_mt / c14_mt);

        // 3. RSR variants (PTQ1_0 per-block, Uniform dense, 80%-sparse, GEMM nr=4 per-tok)
        struct rsr_cfg {
            const char *    label;
            int             src_kind; // 0=PTQ1, 1=Unif, 2=Sparse80
            wukong_rsr_algo algo;
            int32_t         k;
            int32_t         tc;
        };
        const rsr_cfg rcfgs[] = {
            { "RSR PTQ1 split_rsrpp k4",       0, WUKONG_RSR_ALGO_SPLIT_RSRPP,             4, 128 },
            { "RSR PTQ1 antipodal k3",         0, WUKONG_RSR_ALGO_TERNARY_ANTIPODAL,       3, 128 },
            { "RSR Unif split_rsrpp k8",       1, WUKONG_RSR_ALGO_SPLIT_RSRPP,             8, n   },
            { "RSR Unif antipodal k6",         1, WUKONG_RSR_ALGO_TERNARY_ANTIPODAL,       6, n   },
            { "RSR Unif antipodal_pp k6",      1, WUKONG_RSR_ALGO_TERNARY_ANTIPODAL_RSRPP, 6, n   },
            { "RSR Sp80 split_rsrpp k8",       2, WUKONG_RSR_ALGO_SPLIT_RSRPP,             8, n   },
            { "RSR Sp80 antipodal k6",         2, WUKONG_RSR_ALGO_TERNARY_ANTIPODAL,       6, n   },
        };
        for (const auto & rc : rcfgs) {
            wukong_rsr_prep_params p = wukong_rsr_default_prep_params();
            p.k         = rc.k;
            p.tile_cols = rc.tc;
            p.algo      = rc.algo;
            wukong_rsr_matrix * rmat = nullptr;
            if (rc.src_kind == 0) {
                rmat = wukong_rsr_preprocess_ggml(W_ptq.data(), GGML_TYPE_PTQ1_0, m, n, &p);
            } else if (rc.src_kind == 1) {
                rmat = wukong_rsr_preprocess_i8(W_i8.data(), m, n, row_scales.data(), WUKONG_RSR_SCALE_PER_ROW, n, &p);
            } else {
                rmat = wukong_rsr_preprocess_i8(W_sp.data(), m, n, row_scales.data(), WUKONG_RSR_SCALE_PER_ROW, n, &p);
            }
            wukong_rsr_stats st;
            wukong_rsr_get_stats(rmat, &st);

            const double r_1t = time_fn([&]() {
                wukong_rsr_gemv_f32(rmat, v_f32.data(), out.data(), WUKONG_RSR_ISA_PILEDRIVER, 0, 1);
            });
            const double r_mt = time_fn([&]() {
                pool.run([&](int t, int nth) {
                    wukong_rsr_gemv_f32(rmat, v_f32.data(), out.data(), WUKONG_RSR_ISA_PILEDRIVER, t, nth);
                });
            });
            std::printf("%-11s | %-30s | %5.2f | %6.2f | %8.1f | %8.1f | %8.2f | %6.2fx\n",
                        shp_buf, rc.label, st.bits_per_weight, st.avg_group_len,
                        r_1t, r_mt, ((double) st.total_bytes / 1e9) / (r_1t / 1e6), c27_mt / r_mt);
            wukong_rsr_free(rmat);
        }

        // 4. GEMM nr=4 (per-token latency = time / 4) on Unif antipodal k6
        {
            wukong_rsr_prep_params p = wukong_rsr_default_prep_params();
            p.k = 6; p.tile_cols = n; p.algo = WUKONG_RSR_ALGO_TERNARY_ANTIPODAL;
            wukong_rsr_matrix * rmat = wukong_rsr_preprocess_i8(
                W_i8.data(), m, n, row_scales.data(), WUKONG_RSR_SCALE_PER_ROW, n, &p);
            wukong_rsr_stats st;
            wukong_rsr_get_stats(rmat, &st);
            std::vector<float> V4((size_t) 4 * n), OUT4((size_t) 4 * m);
            for (int r = 0; r < 4; ++r) std::memcpy(&V4[(size_t) r * n], v_f32.data(), (size_t) n * sizeof(float));
            const double g_1t = time_fn([&]() {
                wukong_rsr_gemm_f32(rmat, V4.data(), 4, n, OUT4.data(), m, WUKONG_RSR_ISA_PILEDRIVER, 0, 1);
            }) / 4.0;
            const double g_mt = time_fn([&]() {
                pool.run([&](int t, int nth) {
                    wukong_rsr_gemm_f32(rmat, V4.data(), 4, n, OUT4.data(), m, WUKONG_RSR_ISA_PILEDRIVER, t, nth);
                });
            }) / 4.0;
            std::printf("%-11s | %-30s | %5.2f | %6.2f | %8.1f | %8.1f | %8.2f | %6.2fx\n",
                        shp_buf, "RSR Unif antipodal k6 GEMM4/tok", st.bits_per_weight, st.avg_group_len,
                        g_1t, g_mt, ((double) st.total_bytes / 1e9) / (g_1t / 1e6), c27_mt / g_mt);
            wukong_rsr_free(rmat);
        }
        std::printf("------------+--------------------------------+-------+--------+----------+----------+----------+---------\n");
    }
}

} // namespace

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    bool bench_full = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            bench_full = true;
        }
    }

    std::printf("init ggml_time...\n");
    ggml_time_init();
    std::mt19937 rng(1337);

    std::printf("running test_i8_parity...\n");
    if (!test_i8_parity(rng)) {
        return 1;
    }
    std::printf("running test_ggml_formats_and_c27_c14_parity...\n");
    if (!test_ggml_formats_and_c27_c14_parity(rng)) {
        return 1;
    }

    const int hw_threads = (int) std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    run_bonsai_microbench(bench_full ? 25 : 6, hw_threads);
    return 0;
}
