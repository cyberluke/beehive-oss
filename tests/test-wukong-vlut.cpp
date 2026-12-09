#include "wukong-vlut.h"
#include "wukong-ternary.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"
#include "repack.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static uint32_t xorshift32(uint32_t & state) {
    uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

static void fill_rand_f32(std::vector<float> & v, uint32_t seed, float scale = 1.0f) {
    uint32_t rng = seed;
    for (size_t i = 0; i < v.size(); ++i) {
        const float u = (float) (xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f;
        v[i] = u * scale;
    }
}

static size_t src_row_bytes(enum ggml_type t, int64_t k_cols) {
    return ggml_row_size(t, k_cols);
}

static void quantize_weights_src(
    enum ggml_type t, const float * w_f32, void * out_w, int64_t n_rows, int64_t k_cols) {
    if (t == GGML_TYPE_PTQ1_0)      quantize_ptq1_0(w_f32, out_w, n_rows, k_cols, nullptr);
    else if (t == GGML_TYPE_TQ1_0)  quantize_tq1_0 (w_f32, out_w, n_rows, k_cols, nullptr);
    else if (t == GGML_TYPE_TQ2_0)  quantize_tq2_0 (w_f32, out_w, n_rows, k_cols, nullptr);
    else if (t == GGML_TYPE_PQ2_0)  quantize_pq2_0 (w_f32, out_w, n_rows, k_cols, nullptr);
    else if (t == GGML_TYPE_Q2_0)   quantize_q2_0  (w_f32, out_w, n_rows, k_cols, nullptr);
}

static void dequantize_row_src(enum ggml_type t, const void * blk_row, float * out_f32, int64_t k_cols) {
    if (t == GGML_TYPE_PTQ1_0)      dequantize_row_ptq1_0((const block_ptq1_0 *) blk_row, out_f32, k_cols);
    else if (t == GGML_TYPE_TQ1_0)  dequantize_row_tq1_0 ((const block_tq1_0  *) blk_row, out_f32, k_cols);
    else if (t == GGML_TYPE_TQ2_0)  dequantize_row_tq2_0 ((const block_tq2_0  *) blk_row, out_f32, k_cols);
    else if (t == GGML_TYPE_PQ2_0)  dequantize_row_pq2_0 ((const block_pq2_0  *) blk_row, out_f32, k_cols);
    else if (t == GGML_TYPE_Q2_0)   dequantize_row_q2_0  ((const block_q2_0   *) blk_row, out_f32, k_cols);
}

static void reference_qdot_matmul(
    enum ggml_type w_type, enum wukong_vlut_act_type act_type,
    const void * weights, const float * act_f32, float * out_dst,
    int64_t m_rows, int64_t n_rows, int64_t k_cols) {
    const size_t w_row_sz = src_row_bytes(w_type, k_cols);
    std::vector<float> w_deq((size_t) k_cols);
    std::vector<float> a_deq((size_t) k_cols);

    // Quantize & dequantize activations using ggml reference Q8_0 / Q8_K so parity checks exact kernel math
    std::vector<std::vector<float>> act_q_deq((size_t) m_rows, std::vector<float>((size_t) k_cols));
    for (int64_t m = 0; m < m_rows; ++m) {
        if (act_type == WUKONG_VLUT_ACT_Q8_K) {
            std::vector<block_q8_K> q((size_t) k_cols / QK_K);
            quantize_row_q8_K_ref(act_f32 + (size_t) m * k_cols, q.data(), k_cols);
            dequantize_row_q8_K(q.data(), act_q_deq[m].data(), k_cols);
        } else {
            std::vector<block_q8_0> q((size_t) k_cols / QK8_0);
            quantize_row_q8_0_ref(act_f32 + (size_t) m * k_cols, q.data(), k_cols);
            dequantize_row_q8_0(q.data(), act_q_deq[m].data(), k_cols);
        }
    }

    for (int64_t n = 0; n < n_rows; ++n) {
        dequantize_row_src(w_type, (const char *) weights + (size_t) n * w_row_sz, w_deq.data(), k_cols);
        for (int64_t m = 0; m < m_rows; ++m) {
            double acc = 0.0;
            const float * a = act_q_deq[m].data();
            for (int64_t k = 0; k < k_cols; ++k) {
                acc += (double) w_deq[k] * (double) a[k];
            }
            out_dst[(size_t) m * n_rows + n] = (float) acc;
        }
    }
}

static bool test_roundtrip_pack_unpack() {
    printf("[1/4] Testing lossless pack -> unpack roundtrip...\n");
    struct Case {
        enum ggml_type t;
        int64_t n_rows;
        int64_t k_cols;
    };
    const Case cases[] = {
        { GGML_TYPE_PTQ1_0, 128, 256 },
        { GGML_TYPE_PTQ1_0,  80, 384 }, // 64 + 16 tail
        { GGML_TYPE_PTQ1_0,  20, 128 }, // 4-col tail only (tiled)
        { GGML_TYPE_TQ1_0,   64, 512 },
        { GGML_TYPE_TQ2_0,   80, 512 },
        { GGML_TYPE_PQ2_0,   80, 256 },
        { GGML_TYPE_Q2_0,    80, 192 },
    };
    const enum wukong_vlut_encoding encs[] = {
        WUKONG_VLUT_ENC_C14_X16,
        WUKONG_VLUT_ENC_C27_X16,
        WUKONG_VLUT_ENC_C16_X16,
        WUKONG_VLUT_ENC_C14_TILED,
        WUKONG_VLUT_ENC_C27_TILED,
        WUKONG_VLUT_ENC_C41_TILED,
        WUKONG_VLUT_ENC_I4_TILED,
        WUKONG_VLUT_ENC_C16_TILED,
    };

    int checked = 0;
    for (const auto & c : cases) {
        const size_t raw_sz = (size_t) c.n_rows * src_row_bytes(c.t, c.k_cols);
        std::vector<float> wf((size_t) c.n_rows * (size_t) c.k_cols);
        fill_rand_f32(wf, (uint32_t) (0x1234u + c.t + c.n_rows), 1.0f);
        std::vector<uint8_t> raw(raw_sz);
        quantize_weights_src(c.t, wf.data(), raw.data(), c.n_rows, c.k_cols);

        for (auto enc : encs) {
            if (!wukong_vlut_supports_type(c.t, enc)) continue;
            const size_t psz = wukong_vlut_packed_size(c.t, enc, c.n_rows, c.k_cols);
            if (psz == 0) continue; // e.g., n_rows=20 not divisible by 16 for _X16
            std::vector<uint8_t> packed(psz, 0xA5);
            std::vector<uint8_t> unpacked(raw_sz, 0x5A);

            if (wukong_vlut_pack(c.t, enc, raw.data(), raw.size(), packed.data(), packed.size(), c.n_rows, c.k_cols) != 0) {
                fprintf(stderr, "FAIL: pack failed for %s / %s\n", ggml_type_name(c.t), wukong_vlut_encoding_name(enc));
                return false;
            }
            if (wukong_vlut_unpack(c.t, enc, packed.data(), packed.size(), unpacked.data(), unpacked.size(), c.n_rows, c.k_cols) != 0) {
                fprintf(stderr, "FAIL: unpack failed for %s / %s\n", ggml_type_name(c.t), wukong_vlut_encoding_name(enc));
                return false;
            }
            // Note: TQ2_0 -> C14/C27/C41/I4 clamps only {0,1,2} trits; quantize_tq2_0 only generates {0,1,2} so exact byte match!
            if (std::memcmp(raw.data(), unpacked.data(), raw_sz) != 0) {
                fprintf(stderr, "FAIL: roundtrip byte mismatch for %s / %s (N=%lld, K=%lld)\n",
                        ggml_type_name(c.t), wukong_vlut_encoding_name(enc),
                        (long long) c.n_rows, (long long) c.k_cols);
                return false;
            }
            ++checked;
        }
    }
    printf("  PASS: %d pack/unpack roundtrip cases matched bit-for-bit.\n", checked);
    return true;
}

static bool test_matmul_parity() {
    printf("[2/4] Testing numerical parity (<1e-4 relative/max) across types, encodings, B, and sign modes...\n");
    struct MatCase {
        enum ggml_type t;
        int64_t m_rows;
        int64_t n_rows;
        int64_t k_cols;
    };
    const MatCase cases[] = {
        { GGML_TYPE_PTQ1_0,   1,  80, 256 },
        { GGML_TYPE_PTQ1_0,   4,  80, 256 },
        { GGML_TYPE_PTQ1_0,   7,  80, 256 },
        { GGML_TYPE_PTQ1_0,   9, 128, 384 },
        { GGML_TYPE_PTQ1_0,  17,  64, 256 },
        { GGML_TYPE_PTQ1_0,  35,  80, 256 },
        { GGML_TYPE_PTQ1_0,  64,  64, 256 },
        { GGML_TYPE_PTQ1_0, 128,  64, 256 },
        { GGML_TYPE_TQ1_0,    1,  64, 512 },
        { GGML_TYPE_TQ1_0,    4,  64, 512 },
        { GGML_TYPE_TQ1_0,    8,  64, 512 },
        { GGML_TYPE_TQ1_0,   17,  80, 512 },
        { GGML_TYPE_TQ1_0,   32,  64, 512 },
        { GGML_TYPE_TQ1_0,  128,  64, 512 },
        { GGML_TYPE_TQ2_0,    9,  80, 512 },
        { GGML_TYPE_PQ2_0,    1,  80, 256 },
        { GGML_TYPE_PQ2_0,    8,  80, 256 },
        { GGML_TYPE_PQ2_0,   16,  80, 256 },
        { GGML_TYPE_PQ2_0,   32,  80, 256 },
        { GGML_TYPE_PQ2_0,  128,  64, 256 },
        { GGML_TYPE_Q2_0,    12,  80, 192 },
    };
    const enum wukong_vlut_encoding encs[] = {
        WUKONG_VLUT_ENC_C14_X16,
        WUKONG_VLUT_ENC_C27_X16,
        WUKONG_VLUT_ENC_C16_X16,
        WUKONG_VLUT_ENC_C14_TILED,
        WUKONG_VLUT_ENC_C27_TILED,
        WUKONG_VLUT_ENC_C41_TILED,
        WUKONG_VLUT_ENC_I4_TILED,
        WUKONG_VLUT_ENC_C16_TILED,
    };
    const enum wukong_vlut_sign_mode smodes[] = {
        WUKONG_VLUT_SIGN_VPSIGNW,
        WUKONG_VLUT_SIGN_XOR,
        WUKONG_VLUT_SIGN_VPCMOV,
    };
    const int tile_ms[] = { 4, 8, 16, 32, 64 };

    int checked = 0;
    double worst_rel = 0.0;
    for (const auto & mc : cases) {
        const enum wukong_vlut_act_type act_t = wukong_vlut_default_act_type(mc.t);
        std::vector<float> wf((size_t) mc.n_rows * (size_t) mc.k_cols);
        std::vector<float> af((size_t) mc.m_rows * (size_t) mc.k_cols);
        fill_rand_f32(wf, (uint32_t) (0xBEEFu + mc.t + mc.m_rows), 1.0f);
        fill_rand_f32(af, (uint32_t) (0xCAFEu + mc.t + mc.n_rows), 1.5f);

        const size_t raw_sz = (size_t) mc.n_rows * src_row_bytes(mc.t, mc.k_cols);
        std::vector<uint8_t> raw_w(raw_sz);
        quantize_weights_src(mc.t, wf.data(), raw_w.data(), mc.n_rows, mc.k_cols);

        std::vector<float> ref((size_t) mc.m_rows * (size_t) mc.n_rows, 0.0f);
        reference_qdot_matmul(mc.t, act_t, raw_w.data(), af.data(), ref.data(), mc.m_rows, mc.n_rows, mc.k_cols);

        double max_ref_abs = 1e-6;
        for (float v : ref) max_ref_abs = std::max(max_ref_abs, (double) std::fabs(v));

        for (auto enc : encs) {
            if (!wukong_vlut_supports_type(mc.t, enc)) continue;
            const size_t psz = wukong_vlut_packed_size(mc.t, enc, mc.n_rows, mc.k_cols);
            if (psz == 0) continue;
            std::vector<uint8_t> packed_w(psz);
            wukong_vlut_pack(mc.t, enc, raw_w.data(), raw_w.size(), packed_w.data(), packed_w.size(), mc.n_rows, mc.k_cols);

            for (int B : tile_ms) {
                // Keep test matrix concise while covering all B values
                if (mc.m_rows > 17 && B == 8) continue;
                if (mc.m_rows <= 4 && B == 64) continue;
                const size_t asz = wukong_vlut_act_size(act_t, mc.m_rows, mc.k_cols, B);
                std::vector<uint8_t> packed_a(asz);
                wukong_vlut_quantize_act(act_t, af.data(), (size_t) mc.k_cols, packed_a.data(), mc.m_rows, mc.k_cols, B, 0, 1);

                for (auto sm : smodes) {
                    const bool signed_enc = (enc == WUKONG_VLUT_ENC_C14_X16 || enc == WUKONG_VLUT_ENC_C14_TILED || enc == WUKONG_VLUT_ENC_C41_TILED);
                    if (!signed_enc && sm != WUKONG_VLUT_SIGN_XOR) continue;

                    std::vector<float> got((size_t) mc.m_rows * (size_t) mc.n_rows, -999.0f);
                    wukong_vlut_gemm(
                        mc.t, enc, act_t, mc.k_cols,
                        got.data(), (size_t) mc.n_rows,
                        packed_w.data(), packed_a.data(),
                        mc.m_rows, mc.n_rows, 0, mc.n_rows, B, sm);

                    double max_diff = 0.0;
                    for (size_t i = 0; i < ref.size(); ++i) {
                        max_diff = std::max(max_diff, (double) std::fabs(ref[i] - got[i]));
                    }
                    const double rel = max_diff / max_ref_abs;
                    worst_rel = std::max(worst_rel, rel);
                    if (rel > 1e-4) {
                        fprintf(stderr, "FAIL parity: %s enc=%s B=%d sign=%s M=%lld N=%lld K=%lld max_diff=%g rel=%g\n",
                                ggml_type_name(mc.t), wukong_vlut_encoding_name(enc), B, wukong_vlut_sign_mode_name(sm),
                                (long long) mc.m_rows, (long long) mc.n_rows, (long long) mc.k_cols, max_diff, rel);
                        return false;
                    }
                    ++checked;
                }
            }
        }
    }
    printf("  PASS: %d parity runs passed (worst rel err = %.3e <= 1e-4).\n", checked, worst_rel);
    return true;
}

static bool test_wukong_ternary_parity_and_mt() {
    printf("[3/4] Testing parity vs Wukong C-27/C-14 & multi-thread column split...\n");
    const int64_t M = 16, N = 256, K = 512;
    std::vector<float> wf((size_t) N * K), af((size_t) M * K);
    fill_rand_f32(wf, 0x7777u, 1.0f);
    fill_rand_f32(af, 0x8888u, 1.2f);

    std::vector<block_ptq1_0> raw_w((size_t) N * (K / QK_PTQ1_0));
    quantize_ptq1_0(wf.data(), raw_w.data(), N, K, nullptr);

    // Quantize activations to Q8_0 (matching wukong-ternary)
    std::vector<block_q8_0> q8((size_t) M * (K / QK8_0));
    for (int64_t m = 0; m < M; ++m) {
        quantize_row_q8_0_ref(af.data() + m * K, q8.data() + m * (K / QK8_0), K);
    }

    // Wukong C-27 GEMM output
    std::vector<block_ptq1_0_c27x16> w_c27((size_t) (N / 16) * (K / QK_PTQ1_0));
    wukong_vlut_pack(GGML_TYPE_PTQ1_0, WUKONG_VLUT_ENC_C27_X16,
                     raw_w.data(), raw_w.size() * sizeof(block_ptq1_0),
                     w_c27.data(), w_c27.size() * sizeof(block_ptq1_0_c27x16), N, K);
    std::vector<wukong_c27_triplet_lut> lut_c27((size_t) M * (K / QK_PTQ1_0) * 44);
    for (int64_t m = 0; m < M; ++m) {
        wukong_c27_build_lut_q8_0(q8.data() + m * (K / QK8_0), K / QK8_0, lut_c27.data() + m * (K / QK_PTQ1_0) * 44);
    }
    std::vector<float> out_c27((size_t) M * N, 0.0f);
    wukong_c27_gemm_ptq1_0_x16((int) K, out_c27.data(), N, w_c27.data(), q8.data(), K / QK8_0,
                               lut_c27.data(), (size_t) (K / QK_PTQ1_0) * 44, (int) M, (int) N);

    // Vec-LUT from exact same Q8_0 across 4 threads
    std::vector<uint8_t> w_c41(wukong_vlut_packed_size(GGML_TYPE_PTQ1_0, WUKONG_VLUT_ENC_C41_TILED, N, K));
    wukong_vlut_pack(GGML_TYPE_PTQ1_0, WUKONG_VLUT_ENC_C41_TILED,
                     raw_w.data(), raw_w.size() * sizeof(block_ptq1_0),
                     w_c41.data(), w_c41.size(), N, K);
    const int B = 16;
    std::vector<uint8_t> act_vlut(wukong_vlut_act_size(WUKONG_VLUT_ACT_Q8_0, M, K, B));
    {
        std::vector<std::thread> ths;
        for (int ith = 0; ith < 4; ++ith) {
            ths.emplace_back([&, ith]() {
                wukong_vlut_quantize_act_from_q8_0(q8.data(), K / QK8_0, act_vlut.data(), M, K, B, ith, 4);
            });
        }
        for (auto & t : ths) t.join();
    }
    std::vector<float> out_vlut((size_t) M * N, -1.0f);
    {
        std::vector<std::thread> ths;
        for (int ith = 0; ith < 4; ++ith) {
            const int64_t c0 = ith * 64;
            const int64_t c1 = c0 + 64;
            ths.emplace_back([&, c0, c1]() {
                wukong_vlut_gemm(GGML_TYPE_PTQ1_0, WUKONG_VLUT_ENC_C41_TILED, WUKONG_VLUT_ACT_Q8_0,
                                 K, out_vlut.data(), N, w_c41.data(), act_vlut.data(), M, N, c0, c1, B, WUKONG_VLUT_SIGN_XOR);
            });
        }
        for (auto & t : ths) t.join();
    }

    double max_diff = 0.0, max_abs = 1e-6;
    for (size_t i = 0; i < out_c27.size(); ++i) {
        max_abs = std::max(max_abs, (double) std::fabs(out_c27[i]));
        max_diff = std::max(max_diff, (double) std::fabs(out_c27[i] - out_vlut[i]));
    }
    if (max_diff / max_abs > 1e-5) {
        fprintf(stderr, "FAIL: MT Vec-LUT vs Wukong C-27 mismatch: max_diff=%g rel=%g\n", max_diff, max_diff / max_abs);
        return false;
    }
    printf("  PASS: 4-thread Vec-LUT C41_TILED vs Wukong C-27 GEMM max_diff=%.3e (rel=%.3e).\n", max_diff, max_diff / max_abs);
    return true;
}

struct BenchShape {
    const char * name;
    int64_t n_rows;
    int64_t k_cols;
};

template <typename Fn>
static double bench_ms(Fn && fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / (double) iters;
}

static void run_benchmark_suite(bool full_suite) {
    printf("\n[4/4] Benchmark Screening vs Wukong C-27 / C-14 / Strategy A\n");
    printf("CPU caps: AVX=%d FMA=%d F16C=%d XOP=%d FMA4=%d AVX2=%d\n",
           ggml_cpu_has_avx(), ggml_cpu_has_fma(), ggml_cpu_has_f16c(),
           ggml_cpu_has_xop(), ggml_cpu_has_fma4(), ggml_cpu_has_avx2());

    const BenchShape shapes_full[] = {
        { "Bonsai2B_up (6144x2048)",   6144, 2048 },
        { "Bonsai2B_dn (2048x6144)",   2048, 6144 },
        { "Bonsai4B_qkv (8192x2560)",  8192, 2560 },
        { "Bonsai4B_dn (2560x9216)",   2560, 9216 },
    };
    const BenchShape shapes_quick[] = {
        { "Bonsai2B_up (6144x2048)",   6144, 2048 },
    };
    const BenchShape * shapes = full_suite ? shapes_full : shapes_quick;
    const int n_shapes = full_suite ? 4 : 1;

    const int ms_full[]  = { 1, 4, 8, 16, 32, 64, 128 };
    const int ms_quick[] = { 1, 4, 8, 16, 32, 64, 128 };
    const int * ms = full_suite ? ms_full : ms_quick;
    const int n_ms = 7;

    const int hw_threads = (int) std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    const int thread_cfgs_full[2]  = { 1, hw_threads };
    const int thread_cfgs_quick[1] = { 1 };
    const int * t_cfgs = full_suite ? thread_cfgs_full : thread_cfgs_quick;
    const int n_tcfgs  = full_suite ? 2 : 1;

    for (int si = 0; si < n_shapes; ++si) {
        const int64_t N = shapes[si].n_rows;
        const int64_t K = shapes[si].k_cols;
        printf("\n=== Shape: %s ===\n", shapes[si].name);

        std::vector<float> wf((size_t) N * K);
        fill_rand_f32(wf, 0x4242u + (uint32_t) si, 1.0f);
        std::vector<block_ptq1_0> raw_ptq((size_t) N * (K / QK_PTQ1_0));
        quantize_ptq1_0(wf.data(), raw_ptq.data(), N, K, nullptr);

        // Pack C27_X16, C14_X16, C14_TILED, C27_TILED, C41_TILED, I4_TILED
        auto pack_buf = [&](enum wukong_vlut_encoding enc) {
            std::vector<uint8_t> b(wukong_vlut_packed_size(GGML_TYPE_PTQ1_0, enc, N, K));
            wukong_vlut_pack(GGML_TYPE_PTQ1_0, enc, raw_ptq.data(), raw_ptq.size() * sizeof(block_ptq1_0), b.data(), b.size(), N, K);
            return b;
        };
        auto w_c27x16 = pack_buf(WUKONG_VLUT_ENC_C27_X16);
        auto w_c14x16 = pack_buf(WUKONG_VLUT_ENC_C14_X16);
        auto w_c14t   = pack_buf(WUKONG_VLUT_ENC_C14_TILED);
        auto w_c27t   = pack_buf(WUKONG_VLUT_ENC_C27_TILED);
        auto w_c41t   = pack_buf(WUKONG_VLUT_ENC_C41_TILED);
        auto w_i4t    = pack_buf(WUKONG_VLUT_ENC_I4_TILED);

        for (int ti = 0; ti < n_tcfgs; ++ti) {
            const int nth = t_cfgs[ti];
            printf("--- Threads = %d (units: GOPS, higher is better; ms in parens) ---\n", nth);
            printf("%-5s | %-15s | %-15s | %-15s | %-15s | %-15s | %-15s | %-15s | %-15s\n",
                   "M", "Wukong_C27_x16", "Wukong_C14_xor", "VLUT_C14_x16", "VLUT_C27_x16", "VLUT_C14_tiled", "VLUT_C27_tiled", "VLUT_C41_tiled", "VLUT_I4_tiled");

            for (int mi = 0; mi < n_ms; ++mi) {
                const int M = ms[mi];
                const double ops = 2.0 * (double) M * (double) N * (double) K;
                const int iters = (M <= 8) ? (full_suite ? 6 : 3) : (full_suite ? 4 : 2);
                const int warm  = 1;

                std::vector<float> af((size_t) M * K);
                fill_rand_f32(af, 0x9999u + (uint32_t) M, 1.0f);
                std::vector<block_q8_0> q8((size_t) M * (K / QK8_0));
                std::vector<wukong_c27_triplet_lut> lut_c27((size_t) M * (K / QK_PTQ1_0) * 44);
                std::vector<wukong_c14_triplet_lut> lut_c14((size_t) M * (K / QK_PTQ1_0) * 44);
                std::vector<float> dst((size_t) M * N);

                auto run_mt = [&](auto && worker) {
                    if (nth == 1) {
                        worker(0, 1);
                    } else {
                        std::vector<std::thread> ths;
                        ths.reserve((size_t) nth);
                        for (int ith = 0; ith < nth; ++ith) ths.emplace_back(worker, ith, nth);
                        for (auto & t : ths) t.join();
                    }
                };

                // Baseline Wukong C-27 (including Q8_0 quant + LUT build + GEMV/GEMM)
                const double ms_c27 = bench_ms([&]() {
                    run_mt([&](int ith, int n_t) {
                        for (int m = ith; m < M; m += n_t) {
                            quantize_row_q8_0_ref(af.data() + (size_t) m * K, q8.data() + (size_t) m * (K / QK8_0), K);
                            wukong_c27_build_lut_q8_0(q8.data() + (size_t) m * (K / QK8_0), (int) (K / QK8_0),
                                                      lut_c27.data() + (size_t) m * (K / QK_PTQ1_0) * 44);
                        }
                    });
                    run_mt([&](int ith, int n_t) {
                        const int64_t p0 = (ith * (N / 16)) / n_t;
                        const int64_t p1 = ((ith + 1) * (N / 16)) / n_t;
                        const int64_t c0 = p0 * 16;
                        const int64_t nc = (p1 - p0) * 16;
                        if (nc <= 0) return;
                        const block_ptq1_0_c27x16 * wx = (const block_ptq1_0_c27x16 *) w_c27x16.data() + (size_t) p0 * (K / QK_PTQ1_0);
                        if (M == 1) {
                            wukong_c27_gemv_ptq1_0_x16((int) K, dst.data() + c0, wx, q8.data(), lut_c27.data(), (int) nc);
                        } else {
                            wukong_c27_gemm_ptq1_0_x16((int) K, dst.data() + c0, (size_t) N, wx, q8.data(), (size_t) (K / QK8_0),
                                                       lut_c27.data(), (size_t) (K / QK_PTQ1_0) * 44, M, (int) nc);
                        }
                    });
                }, warm, iters);

                // Baseline Wukong C-14 XOR
                const double ms_c14 = bench_ms([&]() {
                    run_mt([&](int ith, int n_t) {
                        for (int m = ith; m < M; m += n_t) {
                            quantize_row_q8_0_ref(af.data() + (size_t) m * K, q8.data() + (size_t) m * (K / QK8_0), K);
                            wukong_c14_build_lut_q8_0(q8.data() + (size_t) m * (K / QK8_0), (int) (K / QK8_0),
                                                      lut_c14.data() + (size_t) m * (K / QK_PTQ1_0) * 44);
                        }
                    });
                    run_mt([&](int ith, int n_t) {
                        const int64_t p0 = (ith * (N / 16)) / n_t;
                        const int64_t p1 = ((ith + 1) * (N / 16)) / n_t;
                        const int64_t c0 = p0 * 16;
                        const int64_t nc = (p1 - p0) * 16;
                        if (nc <= 0) return;
                        const block_ptq1_0_c14x16 * wx = (const block_ptq1_0_c14x16 *) w_c14x16.data() + (size_t) p0 * (K / QK_PTQ1_0);
                        if (M == 1) {
                            wukong_c14_xor_gemv_ptq1_0_x16((int) K, dst.data() + c0, wx, q8.data(), lut_c14.data(), (int) nc);
                        } else {
                            wukong_c14_xor_gemm_ptq1_0_x16((int) K, dst.data() + c0, (size_t) N, wx, q8.data(), (size_t) (K / QK8_0),
                                                           lut_c14.data(), (size_t) (K / QK_PTQ1_0) * 44, M, (int) nc);
                        }
                    });
                }, warm, iters);

                auto bench_vlut = [&](enum wukong_vlut_encoding enc, const std::vector<uint8_t> & wb, int B_override) {
                    const int B = (B_override > 0) ? B_override : wukong_vlut_select_tile_m(M, enc);
                    std::vector<uint8_t> act_b(wukong_vlut_act_size(WUKONG_VLUT_ACT_Q8_0, M, K, B));
                    return bench_ms([&]() {
                        run_mt([&](int ith, int n_t) {
                            wukong_vlut_quantize_act(WUKONG_VLUT_ACT_Q8_0, af.data(), (size_t) K, act_b.data(), M, K, B, ith, n_t);
                        });
                        run_mt([&](int ith, int n_t) {
                            const int64_t st0 = (ith * (N / 64)) / n_t;
                            const int64_t st1 = ((ith + 1) * (N / 64)) / n_t;
                            const int64_t c0  = st0 * 64;
                            const int64_t c1  = st1 * 64;
                            if (c0 < c1) {
                                wukong_vlut_gemm(GGML_TYPE_PTQ1_0, enc, WUKONG_VLUT_ACT_Q8_0, K,
                                                 dst.data(), (size_t) N, wb.data(), act_b.data(),
                                                 M, N, c0, c1, B, WUKONG_VLUT_SIGN_AUTO);
                            }
                        });
                    }, warm, iters);
                };

                const double ms_vc14x = bench_vlut(WUKONG_VLUT_ENC_C14_X16,   w_c14x16, 0);
                const double ms_vc27x = bench_vlut(WUKONG_VLUT_ENC_C27_X16,   w_c27x16, 0);
                const double ms_vc14t = bench_vlut(WUKONG_VLUT_ENC_C14_TILED, w_c14t,   0);
                const double ms_vc27t = bench_vlut(WUKONG_VLUT_ENC_C27_TILED, w_c27t,   0);
                const double ms_vc41t = bench_vlut(WUKONG_VLUT_ENC_C41_TILED, w_c41t,   0);
                const double ms_vi4t  = bench_vlut(WUKONG_VLUT_ENC_I4_TILED,  w_i4t,    0);

                auto fmt = [&](double ms_val) {
                    char buf[32];
                    const double gops = (ops / (ms_val * 1e6));
                    snprintf(buf, sizeof(buf), "%5.1f (%5.2f)", gops, ms_val);
                    return std::string(buf);
                };
                printf("%-5d | %-15s | %-15s | %-15s | %-15s | %-15s | %-15s | %-15s | %-15s\n",
                       M,
                       fmt(ms_c27).c_str(), fmt(ms_c14).c_str(),
                       fmt(ms_vc14x).c_str(), fmt(ms_vc27x).c_str(), fmt(ms_vc14t).c_str(),
                       fmt(ms_vc27t).c_str(), fmt(ms_vc41t).c_str(), fmt(ms_vi4t).c_str());
            }
        }
    }

    if (full_suite) {
        // Also screen TQ1_0 (Q8_K) and PQ2_0 (Strategy A vs VLUT_C16_tiled / VLUT_C16_x16) on Bonsai-2 2B_up (6144x2048)
        const int64_t N = 6144, K = 2048;
        std::vector<float> wf((size_t) N * K);
        fill_rand_f32(wf, 0xABCDu, 1.0f);

        // 1) TQ1_0
        std::vector<block_tq1_0> raw_tq((size_t) N * (K / QK_K));
        quantize_tq1_0(wf.data(), raw_tq.data(), N, K, nullptr);
        std::vector<block_tq1_0_c27x16> w_tq_c27((size_t) (N / 16) * (K / QK_K));
        wukong_vlut_pack(GGML_TYPE_TQ1_0, WUKONG_VLUT_ENC_C27_X16, raw_tq.data(), raw_tq.size() * sizeof(block_tq1_0), w_tq_c27.data(), w_tq_c27.size() * sizeof(block_tq1_0_c27x16), N, K);
        std::vector<uint8_t> w_tq_c14x(wukong_vlut_packed_size(GGML_TYPE_TQ1_0, WUKONG_VLUT_ENC_C14_X16, N, K));
        wukong_vlut_pack(GGML_TYPE_TQ1_0, WUKONG_VLUT_ENC_C14_X16, raw_tq.data(), raw_tq.size() * sizeof(block_tq1_0), w_tq_c14x.data(), w_tq_c14x.size(), N, K);
        std::vector<uint8_t> w_tq_c27x(wukong_vlut_packed_size(GGML_TYPE_TQ1_0, WUKONG_VLUT_ENC_C27_X16, N, K));
        std::memcpy(w_tq_c27x.data(), w_tq_c27.data(), w_tq_c27x.size());
        std::vector<uint8_t> w_tq_c14t(wukong_vlut_packed_size(GGML_TYPE_TQ1_0, WUKONG_VLUT_ENC_C14_TILED, N, K));
        wukong_vlut_pack(GGML_TYPE_TQ1_0, WUKONG_VLUT_ENC_C14_TILED, raw_tq.data(), raw_tq.size() * sizeof(block_tq1_0), w_tq_c14t.data(), w_tq_c14t.size(), N, K);
        std::vector<uint8_t> w_tq_c27t(wukong_vlut_packed_size(GGML_TYPE_TQ1_0, WUKONG_VLUT_ENC_C27_TILED, N, K));
        wukong_vlut_pack(GGML_TYPE_TQ1_0, WUKONG_VLUT_ENC_C27_TILED, raw_tq.data(), raw_tq.size() * sizeof(block_tq1_0), w_tq_c27t.data(), w_tq_c27t.size(), N, K);
        std::vector<uint8_t> w_tq_c41t(wukong_vlut_packed_size(GGML_TYPE_TQ1_0, WUKONG_VLUT_ENC_C41_TILED, N, K));
        wukong_vlut_pack(GGML_TYPE_TQ1_0, WUKONG_VLUT_ENC_C41_TILED, raw_tq.data(), raw_tq.size() * sizeof(block_tq1_0), w_tq_c41t.data(), w_tq_c41t.size(), N, K);

        printf("\n=== TQ1_0 (Q8_K) Bonsai2B_up (6144x2048), Threads = 1 & %d ===\n", hw_threads);
        for (int ti = 0; ti < 2; ++ti) {
            const int nth = (ti == 0) ? 1 : hw_threads;
            printf("--- Threads = %d ---\n%-5s | %-15s | %-15s | %-15s | %-15s | %-15s | %-15s\n",
                   nth, "M", "Wukong_C27_tq1", "VLUT_C14_x16", "VLUT_C27_x16", "VLUT_C14_tiled", "VLUT_C27_tiled", "VLUT_C41_tiled");
            for (int M : { 1, 4, 8, 16, 32, 64, 128 }) {
                const double ops = 2.0 * (double) M * (double) N * (double) K;
                std::vector<float> af((size_t) M * K);
                fill_rand_f32(af, 0x3333u + (uint32_t) M, 1.0f);
                std::vector<block_q8_K> q8k((size_t) M * (K / QK_K));
                std::vector<wukong_c27_triplet_lut> lut((size_t) M * (K / QK_K) * 86);
                std::vector<float> dst((size_t) M * N);
                auto run_mt = [&](auto && worker) {
                    if (nth == 1) worker(0, 1);
                    else {
                        std::vector<std::thread> ths;
                        for (int ith = 0; ith < nth; ++ith) ths.emplace_back(worker, ith, nth);
                        for (auto & t : ths) t.join();
                    }
                };
                const double ms_base = bench_ms([&]() {
                    run_mt([&](int ith, int n_t) {
                        for (int m = ith; m < M; m += n_t) {
                            quantize_row_q8_K_ref(af.data() + (size_t) m * K, q8k.data() + (size_t) m * (K / QK_K), K);
                            wukong_c27_build_lut_q8_K(q8k.data() + (size_t) m * (K / QK_K), (int) (K / QK_K), lut.data() + (size_t) m * (K / QK_K) * 86);
                        }
                    });
                    run_mt([&](int ith, int n_t) {
                        const int64_t p0 = (ith * (N / 16)) / n_t;
                        const int64_t p1 = ((ith + 1) * (N / 16)) / n_t;
                        const int64_t c0 = p0 * 16;
                        const int64_t nc = (p1 - p0) * 16;
                        if (nc <= 0) return;
                        wukong_c27_gemm_tq1_0_x16((int) K, dst.data() + c0, (size_t) N, w_tq_c27.data() + (size_t) p0 * (K / QK_K),
                                                  q8k.data(), (size_t) (K / QK_K), lut.data(), (size_t) (K / QK_K) * 86, M, (int) nc);
                    });
                }, 1, 3);
                auto bench_tq = [&](enum wukong_vlut_encoding enc, const std::vector<uint8_t> & wb) {
                    const int B = wukong_vlut_select_tile_m(M, enc);
                    std::vector<uint8_t> act_b(wukong_vlut_act_size(WUKONG_VLUT_ACT_Q8_K, M, K, B));
                    return bench_ms([&]() {
                        run_mt([&](int ith, int n_t) {
                            wukong_vlut_quantize_act(WUKONG_VLUT_ACT_Q8_K, af.data(), (size_t) K, act_b.data(), M, K, B, ith, n_t);
                        });
                        run_mt([&](int ith, int n_t) {
                            const int64_t st0 = (ith * (N / 64)) / n_t;
                            const int64_t st1 = ((ith + 1) * (N / 64)) / n_t;
                            const int64_t c0  = st0 * 64;
                            const int64_t c1  = st1 * 64;
                            if (c0 < c1) {
                                wukong_vlut_gemm(GGML_TYPE_TQ1_0, enc, WUKONG_VLUT_ACT_Q8_K, K,
                                                 dst.data(), (size_t) N, wb.data(), act_b.data(), M, N, c0, c1, B, WUKONG_VLUT_SIGN_AUTO);
                            }
                        });
                    }, 1, 3);
                };
                const double ms_c14x = bench_tq(WUKONG_VLUT_ENC_C14_X16,   w_tq_c14x);
                const double ms_c27x = bench_tq(WUKONG_VLUT_ENC_C27_X16,   w_tq_c27x);
                const double ms_c14t = bench_tq(WUKONG_VLUT_ENC_C14_TILED, w_tq_c14t);
                const double ms_c27t = bench_tq(WUKONG_VLUT_ENC_C27_TILED, w_tq_c27t);
                const double ms_c41t = bench_tq(WUKONG_VLUT_ENC_C41_TILED, w_tq_c41t);
                printf("%-5d | %5.1f (%5.2f)   | %5.1f (%5.2f)   | %5.1f (%5.2f)   | %5.1f (%5.2f)   | %5.1f (%5.2f)   | %5.1f (%5.2f)\n",
                       M, ops / (ms_base * 1e6), ms_base, ops / (ms_c14x * 1e6), ms_c14x, ops / (ms_c27x * 1e6), ms_c27x,
                       ops / (ms_c14t * 1e6), ms_c14t, ops / (ms_c27t * 1e6), ms_c27t, ops / (ms_c41t * 1e6), ms_c41t);
            }
        }

        // 2) PQ2_0 (4-valued): Wukong Strategy A 4x4 vs VLUT_C16_x16 vs VLUT_C16_tiled
        std::vector<block_pq2_0> raw_pq((size_t) N * (K / QK_PQ2_0));
        quantize_pq2_0(wf.data(), raw_pq.data(), N, K, nullptr);
        std::vector<block_pq2_0x4> w_pq_4x4((size_t) (N / 4) * (K / QK_PQ2_0));
        for (int64_t r = 0; r < N; r += 4) {
            for (int64_t b = 0; b < K / QK_PQ2_0; ++b) {
                wukong_pack_pq2_0x4(raw_pq.data() + r * (K / QK_PQ2_0) + b, K / QK_PQ2_0, w_pq_4x4.data() + (r / 4) * (K / QK_PQ2_0) + b);
            }
        }
        std::vector<uint8_t> w_pq_c16x(wukong_vlut_packed_size(GGML_TYPE_PQ2_0, WUKONG_VLUT_ENC_C16_X16, N, K));
        wukong_vlut_pack(GGML_TYPE_PQ2_0, WUKONG_VLUT_ENC_C16_X16, raw_pq.data(), raw_pq.size() * sizeof(block_pq2_0), w_pq_c16x.data(), w_pq_c16x.size(), N, K);
        std::vector<uint8_t> w_pq_c16t(wukong_vlut_packed_size(GGML_TYPE_PQ2_0, WUKONG_VLUT_ENC_C16_TILED, N, K));
        wukong_vlut_pack(GGML_TYPE_PQ2_0, WUKONG_VLUT_ENC_C16_TILED, raw_pq.data(), raw_pq.size() * sizeof(block_pq2_0), w_pq_c16t.data(), w_pq_c16t.size(), N, K);

        printf("\n=== PQ2_0 (4-valued) Bonsai2B_up (6144x2048), Threads = 1 & %d ===\n", hw_threads);
        for (int ti = 0; ti < 2; ++ti) {
            const int nth = (ti == 0) ? 1 : hw_threads;
            printf("--- Threads = %d ---\n%-5s | %-15s | %-15s | %-15s\n", nth, "M", "StrategyA_4x4", "VLUT_C16_x16", "VLUT_C16_tiled");
            for (int M : { 1, 4, 8, 16, 32, 64, 128 }) {
                const double ops = 2.0 * (double) M * (double) N * (double) K;
                std::vector<float> af((size_t) M * K);
                fill_rand_f32(af, 0x4444u + (uint32_t) M, 1.0f);
                std::vector<block_q8_0> q8((size_t) M * (K / QK8_0));
                std::vector<block_q8_0x4> q8x4((size_t) ((M + 3) / 4) * (K / QK8_0));
                std::vector<float> dst((size_t) M * N);
                auto run_mt = [&](auto && worker) {
                    if (nth == 1) worker(0, 1);
                    else {
                        std::vector<std::thread> ths;
                        for (int ith = 0; ith < nth; ++ith) ths.emplace_back(worker, ith, nth);
                        for (auto & t : ths) t.join();
                    }
                };
                const double ms_sa = bench_ms([&]() {
                    if (M == 1) {
                        quantize_row_q8_0_ref(af.data(), q8.data(), K);
                    } else {
                        run_mt([&](int ith, int n_t) {
                            for (int m4 = ith * 4; m4 < M; m4 += n_t * 4) {
                                ggml_quantize_mat_q8_0_4x4(af.data() + (size_t) m4 * K, q8x4.data() + (size_t) (m4 / 4) * (K / QK8_0), K);
                            }
                        });
                    }
                    run_mt([&](int ith, int n_t) {
                        const int64_t g0 = (ith * (N / 4)) / n_t;
                        const int64_t g1 = ((ith + 1) * (N / 4)) / n_t;
                        const int64_t c0 = g0 * 4;
                        const int64_t nc = (g1 - g0) * 4;
                        if (nc <= 0) return;
                        if (M == 1) {
                            ggml_gemv_pq2_0_4x4_q8_0((int) K, dst.data() + c0, (size_t) N, w_pq_4x4.data() + (size_t) g0 * (K / QK_PQ2_0),
                                                      q8.data(), 1, (int) nc);
                        } else {
                            ggml_gemm_pq2_0_4x4_q8_0((int) K, dst.data() + c0, (size_t) N, w_pq_4x4.data() + (size_t) g0 * (K / QK_PQ2_0),
                                                      q8x4.data(), M, (int) nc);
                        }
                    });
                }, 1, 3);
                auto bench_pq = [&](enum wukong_vlut_encoding enc, const std::vector<uint8_t> & wb) {
                    const int B = wukong_vlut_select_tile_m(M, enc);
                    std::vector<uint8_t> act_b(wukong_vlut_act_size(WUKONG_VLUT_ACT_Q8_0, M, K, B));
                    return bench_ms([&]() {
                        run_mt([&](int ith, int n_t) {
                            wukong_vlut_quantize_act(WUKONG_VLUT_ACT_Q8_0, af.data(), (size_t) K, act_b.data(), M, K, B, ith, n_t);
                        });
                        run_mt([&](int ith, int n_t) {
                            const int64_t st0 = (ith * (N / 64)) / n_t;
                            const int64_t st1 = ((ith + 1) * (N / 64)) / n_t;
                            const int64_t c0  = st0 * 64;
                            const int64_t c1  = st1 * 64;
                            if (c0 < c1) {
                                wukong_vlut_gemm(GGML_TYPE_PQ2_0, enc, WUKONG_VLUT_ACT_Q8_0, K,
                                                 dst.data(), (size_t) N, wb.data(), act_b.data(), M, N, c0, c1, B, WUKONG_VLUT_SIGN_AUTO);
                            }
                        });
                    }, 1, 3);
                };
                const double ms_c16x = bench_pq(WUKONG_VLUT_ENC_C16_X16,   w_pq_c16x);
                const double ms_c16t = bench_pq(WUKONG_VLUT_ENC_C16_TILED, w_pq_c16t);
                printf("%-5d | %5.1f (%5.2f)   | %5.1f (%5.2f)   | %5.1f (%5.2f)\n",
                       M, ops / (ms_sa * 1e6), ms_sa, ops / (ms_c16x * 1e6), ms_c16x, ops / (ms_c16t * 1e6), ms_c16t);
            }
        }
    }
}

int main(int argc, char ** argv) {
    printf("[simd] wukong-vlut kernel mode: %s\n", wukong_vlut_simd_mode());
    bool full_bench = false;
    bool skip_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) full_bench = true;
        if (std::strcmp(argv[i], "--no-bench") == 0) skip_bench = true;
    }

    if (!test_roundtrip_pack_unpack()) return 1;
    if (!test_matmul_parity()) return 1;
    if (!test_wukong_ternary_parity_and_mt()) return 1;

    if (!skip_bench) {
        run_benchmark_suite(full_bench);
    }
    printf("\nALL WUKONG VLUT TESTS PASSED.\n");
    return 0;
}
