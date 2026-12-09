#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-topology.h"
#include "llama-gdn-basis.h"
#include "wukong-gdn-comp.h"

#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

struct step_inputs {
    std::vector<float> q;
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> alpha;
    std::vector<float> beta;
};

static void normalize_vec(float * x, int32_t n) {
    double s2 = 0.0;
    for (int32_t i = 0; i < n; ++i) s2 += (double) x[i] * (double) x[i];
    const float inv = (s2 > 0.0) ? (float) (1.0 / std::sqrt(s2)) : 0.0f;
    for (int32_t i = 0; i < n; ++i) x[i] *= inv;
}

static double vec_cosine(const float * a, const float * b, int32_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        dot += (double) a[i] * (double) b[i];
        na  += (double) a[i] * (double) a[i];
        nb  += (double) b[i] * (double) b[i];
    }
    if (na <= 1e-30 || nb <= 1e-30) return 1.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

static double vec_rel_l2(const float * a, const float * b, int32_t n) {
    double diff = 0.0, ref = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        const double d = (double) a[i] - (double) b[i];
        diff += d * d;
        ref  += (double) b[i] * (double) b[i];
    }
    return ref > 1e-30 ? std::sqrt(diff / ref) : std::sqrt(diff);
}

static void make_orthonormal_frame(int32_t d, uint32_t seed, std::vector<float> & Q_col_major) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> M((size_t) d * d);
    for (int32_t j = 0; j < d; ++j) {
        double * col = M.data() + (size_t) j * d;
        for (int32_t i = 0; i < d; ++i) col[i] = nd(rng);
        for (int pass = 0; pass < 2; ++pass) {
            for (int32_t p = 0; p < j; ++p) {
                const double * pcol = M.data() + (size_t) p * d;
                double dot = 0.0;
                for (int32_t i = 0; i < d; ++i) dot += col[i] * pcol[i];
                for (int32_t i = 0; i < d; ++i) col[i] -= dot * pcol[i];
            }
        }
        double n2 = 0.0;
        for (int32_t i = 0; i < d; ++i) n2 += col[i] * col[i];
        const double inv = 1.0 / std::sqrt(n2);
        for (int32_t i = 0; i < d; ++i) col[i] *= inv;
    }
    Q_col_major.resize((size_t) d * d);
    for (size_t i = 0; i < M.size(); ++i) Q_col_major[i] = (float) M[i];
}

// Generates a structured GDN trajectory:
//   - Keys & queries are L2-normalized vectors in R^{d_k}.
//   - Values lie predominantly in a shared low-rank value subspace (first c_true columns of frame)
//     plus a drifting prompt-specific adaptive subspace (r_true columns) and small tail noise.
static step_inputs generate_structured_trajectory(
        int32_t               seq_len,
        int32_t               d_k,
        int32_t               d_v,
        const std::vector<float> & frame_dv,
        int32_t               c_true,
        int32_t               r_true,
        float                 tail_sigma,
        uint32_t              seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> alpha_dist(0.86f, 0.985f);
    std::uniform_real_distribution<float> beta_dist(0.15f, 0.65f);

    step_inputs in;
    in.q.resize((size_t) seq_len * d_k);
    in.k.resize((size_t) seq_len * d_k);
    in.v.resize((size_t) seq_len * d_v);
    in.alpha.resize((size_t) seq_len);
    in.beta.resize((size_t) seq_len);

    // Build prompt-specific adaptive directions from columns [c_true .. c_true + r_true + 4)
    const int32_t res_offset = std::min(c_true, d_v - r_true);

    for (int32_t t = 0; t < seq_len; ++t) {
        float * qt = in.q.data() + (size_t) t * d_k;
        float * kt = in.k.data() + (size_t) t * d_k;
        float * vt = in.v.data() + (size_t) t * d_v;

        for (int32_t i = 0; i < d_k; ++i) {
            qt[i] = nd(rng);
            kt[i] = nd(rng);
        }
        normalize_vec(qt, d_k);
        normalize_vec(kt, d_k);

        std::fill(vt, vt + d_v, 0.0f);

        // Shared core energy (power-law decaying amplitudes across c_true directions)
        for (int32_t j = 0; j < c_true; ++j) {
            const float amp = 1.6f / std::sqrt(1.0f + 0.45f * (float) j);
            const float coeff = nd(rng) * amp;
            const float * col = frame_dv.data() + (size_t) j * d_v;
            for (int32_t i = 0; i < d_v; ++i) vt[i] += coeff * col[i];
        }

        // Generation-adaptive residual energy (orthogonal to shared subspace, slowly rotating across sequence)
        const int32_t drift_block = (t / 512) * 2;
        for (int32_t j = 0; j < r_true; ++j) {
            const int32_t col_idx = std::min(d_v - 1, res_offset + ((j + drift_block) % std::max(1, d_v - res_offset)));
            const float amp = 0.85f / std::sqrt(1.0f + 0.35f * (float) j);
            const float coeff = nd(rng) * amp;
            const float * col = frame_dv.data() + (size_t) col_idx * d_v;
            for (int32_t i = 0; i < d_v; ++i) vt[i] += coeff * col[i];
        }

        // Small background isotropic energy across remaining directions
        if (tail_sigma > 0.0f) {
            for (int32_t i = 0; i < d_v; ++i) {
                vt[i] += nd(rng) * tail_sigma;
            }
        }

        in.alpha[t] = alpha_dist(rng);
        in.beta[t]  = beta_dist(rng);
    }

    return in;
}

static void check_orthogonality_E_U(
        const struct wukong_gdn_comp_config      * cfg,
        const struct wukong_gdn_comp_head_layout * layout,
        const void                               * head_buf,
        const float                              * E,
        int32_t                                    E_stride,
        double                                   * out_uu_err,
        double                                   * out_eu_err) {
    const int32_t r  = (cfg->update_mode == WUKONG_GDN_UPDATE_FIXED_ONLY) ? 0 : cfg->rank_res;
    const int32_t c  = cfg->rank_shared;
    const int32_t dv = cfg->d_v;
    *out_uu_err = 0.0;
    *out_eu_err = 0.0;
    if (r == 0) return;

    std::vector<float> U((size_t) r * dv);
    assert(wukong_gdn_comp_unpack_head(cfg, layout, head_buf, nullptr, 0, nullptr, 0, U.data(), dv));

    for (int32_t j0 = 0; j0 < r; ++j0) {
        const float * u0 = U.data() + (size_t) j0 * dv;
        for (int32_t j1 = j0; j1 < r; ++j1) {
            const float * u1 = U.data() + (size_t) j1 * dv;
            double dot = 0.0;
            for (int32_t i = 0; i < dv; ++i) dot += (double) u0[i] * (double) u1[i];
            *out_uu_err = std::max(*out_uu_err, std::fabs(dot - (j0 == j1 ? 1.0 : 0.0)));
        }
        if (c > 0 && E) {
            for (int32_t e = 0; e < c; ++e) {
                const float * ec = E + (size_t) e * E_stride;
                double dot = 0.0;
                for (int32_t i = 0; i < dv; ++i) dot += (double) u0[i] * (double) ec[i];
                *out_eu_err = std::max(*out_eu_err, std::fabs(dot));
            }
        }
    }
}

static const char * fmt_name(enum wukong_gdn_coeff_fmt fmt, uint32_t flags) {
    const bool u16 = (flags & WUKONG_GDN_FLAG_U_FP16) != 0;
    switch (fmt) {
        case WUKONG_GDN_COEFF_FP32:            return u16 ? "FP32+U16" : "FP32";
        case WUKONG_GDN_COEFF_FP16:            return u16 ? "FP16+U16" : "FP16";
        case WUKONG_GDN_COEFF_INT8:            return u16 ? "INT8+U16" : "INT8";
        case WUKONG_GDN_COEFF_MIXED_FP16_INT8: return u16 ? "MX_16/8+U16" : "MX_16/8";
        case WUKONG_GDN_COEFF_MIXED_INT8_FP16: return u16 ? "MX_8/16+U16" : "MX_8/16";
    }
    return "?";
}

static const char * mode_name(enum wukong_gdn_update_mode mode) {
    switch (mode) {
        case WUKONG_GDN_UPDATE_PLANE:      return "PLANE";
        case WUKONG_GDN_UPDATE_SPECTRAL:   return "SPECTRAL";
        case WUKONG_GDN_UPDATE_FIXED_ONLY: return "FIXED";
    }
    return "?";
}

// ============================================================================
// Test 1: Basis Calibration & Endpoint Fit
// ============================================================================
static void test_calibration_and_endpoint_fit() {
    printf("\n=== [1] Shared Basis Calibration & Randomized Endpoint Fit ===\n");

    const int32_t d_k = 128;
    const int32_t d_v = 128;
    const int32_t c   = 16;
    const int32_t r   = 8;

    std::vector<float> frame;
    make_orthonormal_frame(d_v, 1001u, frame);

    // Calibrate E on group-0 (3 layers, 4 heads for fast test; full 18L x 16H bank checked below)
    llama_gdn_basis_params params;
    params.n_layers    = 6;
    params.n_heads_v   = 4;
    params.n_heads_k   = 4;
    params.d_k         = d_k;
    params.d_v         = d_v;
    params.group_size  = 3;
    params.rank_shared = c;
    params.rank_res    = r;

    llama_gdn_calib_accumulator calib(params);

    // Simulate dense GDN readouts across 3 layers in group 0 and feed into accumulator
    const step_inputs traj = generate_structured_trajectory(384, d_k, d_v, frame, c, r, 0.01f, 2025u);
    std::vector<float> S_dense((size_t) d_k * d_v, 0.0f);
    std::vector<float> y_tmp((size_t) d_v);
    const float out_scale = 1.0f / std::sqrt((float) d_k);

    for (int32_t t = 0; t < 384; ++t) {
        wukong_gdn_comp_dense_step_ref(
            d_k, d_v, S_dense.data(),
            traj.q.data() + (size_t) t * d_k,
            traj.k.data() + (size_t) t * d_k,
            traj.v.data() + (size_t) t * d_v,
            traj.alpha[t], traj.beta[t], out_scale, y_tmp.data());
        for (int32_t il = 0; il < 3; ++il) {
            for (int32_t h = 0; h < params.n_heads_v; ++h) {
                calib.add_readout(il, h, y_tmp.data());
            }
        }
    }

    llama_gdn_basis_bank bank;
    assert(calib.finalize(bank));
    const double e_orth = bank.max_orthonormality_error();
    printf("Calibrated E max|E^T E - I|: %.3e\n", e_orth);
    assert(e_orth < 1e-5);

    // Test basis serialization roundtrip & corruption rejection
    std::vector<uint8_t> bank_bytes;
    assert(bank.save_bytes(bank_bytes));
    llama_gdn_basis_bank bank2;
    assert(bank2.load_bytes(bank_bytes.data(), bank_bytes.size()));
    assert(bank2.max_orthonormality_error() < 1e-5);

    std::vector<uint8_t> bad_bytes = bank_bytes;
    bad_bytes.back() ^= 0x5Au;
    assert(!bank2.load_bytes(bad_bytes.data(), bad_bytes.size()));

    // Compare Randomized Endpoint Fit vs Exact SVD Endpoint Fit on terminal S_dense
    const float * E_head = bank.get_basis_for_layer(0, 0);
    const int32_t E_str  = bank.col_stride_floats();

    std::vector<float> C_rand((size_t) c * d_k), B_rand((size_t) r * d_k), U_rand((size_t) r * d_v);
    std::vector<float> C_ex((size_t) c * d_k),   B_ex((size_t) r * d_k),   U_ex((size_t) r * d_v);

    assert(llama_gdn_fit_endpoint_randomized(
        d_k, d_v, c, r, S_dense.data(), true, E_head, E_str,
        C_rand.data(), d_k, B_rand.data(), d_k, U_rand.data(), d_v));
    assert(llama_gdn_fit_endpoint_exact(
        d_k, d_v, c, r, S_dense.data(), true, E_head, E_str,
        C_ex.data(), d_k, B_ex.data(), d_k, U_ex.data(), d_v));

    wukong_gdn_comp_config cfg{};
    cfg.d_k         = d_k;
    cfg.d_v         = d_v;
    cfg.rank_shared = c;
    cfg.rank_res    = r;
    cfg.update_mode = WUKONG_GDN_UPDATE_PLANE;
    cfg.coeff_fmt   = WUKONG_GDN_COEFF_FP32;
    cfg.flags       = WUKONG_GDN_FLAG_NONE;

    wukong_gdn_comp_head_layout layout{};
    assert(wukong_gdn_comp_compute_head_layout(&cfg, &layout));

    std::vector<uint8_t> h_rand(layout.total_bytes), h_ex(layout.total_bytes);
    assert(wukong_gdn_comp_pack_head(&cfg, &layout, h_rand.data(), C_rand.data(), d_k, B_rand.data(), d_k, U_rand.data(), d_v));
    assert(wukong_gdn_comp_pack_head(&cfg, &layout, h_ex.data(),   C_ex.data(),   d_k, B_ex.data(),   d_k, U_ex.data(),   d_v));

    double uu_err = 0.0, eu_err = 0.0;
    check_orthogonality_E_U(&cfg, &layout, h_rand.data(), E_head, E_str, &uu_err, &eu_err);
    printf("Randomized Endpoint U max|U^T U - I|=%.3e  max|E^T U|=%.3e\n", uu_err, eu_err);
    assert(uu_err < 1e-5 && eu_err < 1e-5);

    std::vector<float> S_rec_rand((size_t) d_k * d_v), S_rec_ex((size_t) d_k * d_v);
    assert(wukong_gdn_comp_reconstruct_dense(&cfg, &layout, h_rand.data(), E_head, E_str, S_rec_rand.data(), true));
    assert(wukong_gdn_comp_reconstruct_dense(&cfg, &layout, h_ex.data(),   E_head, E_str, S_rec_ex.data(),   true));

    const double err_rand = vec_rel_l2(S_rec_rand.data(), S_dense.data(), d_k * d_v);
    const double err_ex   = vec_rel_l2(S_rec_ex.data(),   S_dense.data(), d_k * d_v);
    printf("Endpoint rel_Frob_err: randomized=%.5f  exact_SVD=%.5f\n", err_rand, err_ex);
    assert(err_rand <= err_ex * 1.10 + 1e-4);
    assert(err_rand < 0.05);
}

// ============================================================================
// Test 2: Multi-Step Trajectory Sweep (seq_len=64..2048, ranks, modes, precisions)
// ============================================================================
static void test_trajectories_and_memory() {
    printf("\n=== [2] Multi-Step GDN Recurrence Trajectories & State Memory ===\n");

    const int32_t d_k       = 128;
    const int32_t d_v       = 128;
    const float   out_scale = 1.0f / std::sqrt((float) d_k);

    std::vector<float> frame;
    make_orthonormal_frame(d_v, 4242u, frame);

    // Calibrate on 256 readout samples from a separate calibration sequence
    auto run_dense_calib = [&](int32_t c_rank, std::vector<float> & E_out) {
        llama_gdn_basis_params bp;
        bp.n_layers = 3; bp.n_heads_v = 1; bp.n_heads_k = 1;
        bp.d_k = d_k; bp.d_v = d_v; bp.group_size = 3;
        bp.rank_shared = c_rank; bp.rank_res = 8;

        llama_gdn_calib_accumulator acc(bp);
        const step_inputs cal = generate_structured_trajectory(320, d_k, d_v, frame, 16, 8, 0.015f, 777u);
        std::vector<float> S((size_t) d_k * d_v, 0.0f), y((size_t) d_v);
        for (int32_t t = 0; t < 320; ++t) {
            wukong_gdn_comp_dense_step_ref(
                d_k, d_v, S.data(),
                cal.q.data() + (size_t) t * d_k,
                cal.k.data() + (size_t) t * d_k,
                cal.v.data() + (size_t) t * d_v,
                cal.alpha[t], cal.beta[t], out_scale, y.data());
            acc.add_readout(0, 0, y.data());
        }
        llama_gdn_basis_bank bank;
        assert(acc.finalize(bank));
        const float * E_src = bank.get_basis_for_group(0, 0);
        E_out.assign((size_t) c_rank * d_v, 0.0f);
        for (int32_t j = 0; j < c_rank; ++j) {
            memcpy(E_out.data() + (size_t) j * d_v,
                   E_src + (size_t) j * bank.col_stride_floats(),
                   (size_t) d_v * sizeof(float));
        }
    };

    // Print Bonsai-2 2B (18L x 16H = 18.00 MiB) & 4B (24L x 32H = 48.00 MiB) memory table
    printf("\n--- State Memory Footprint (Bonsai-2 2B: 18L x 16H, group=3, d=128; Dense FP32 = 18.00 MiB) ---\n");
    printf("%-8s %-12s %10s %10s %10s %8s | %10s\n",
           "Ranks", "Format", "Priv(MiB)", "Shar(MiB)", "Tot(MiB)", "Ratio", "B8 Ratio");
    for (auto [c_r, r_r] : { std::pair<int,int>{13, 8}, {16, 8}, {32, 8}, {48, 8}, {64, 8} }) {
        llama_gdn_basis_params p2b{18, 16, 16, 128, 128, 3, c_r, r_r};
        for (int fmt : { (int) WUKONG_GDN_COEFF_FP32, (int) WUKONG_GDN_COEFF_FP16,
                         (int) WUKONG_GDN_COEFF_MIXED_FP16_INT8, (int) WUKONG_GDN_COEFF_INT8 }) {
            const auto rep1 = llama_gdn_compute_memory_report(p2b, 1, fmt, false, false);
            const auto rep8 = llama_gdn_compute_memory_report(p2b, 8, fmt, false, false);
            printf("(%2d,%2d)  %-12s %10.3f %10.3f %10.3f %7.2fx | %9.2fx\n",
                   c_r, r_r,
                   fmt_name((wukong_gdn_coeff_fmt) fmt, 0),
                   rep1.compressed_private_bytes / (1024.0 * 1024.0),
                   rep1.compressed_shared_bytes  / (1024.0 * 1024.0),
                   rep1.compressed_total_bytes   / (1024.0 * 1024.0),
                   rep1.compression_ratio,
                   rep8.compression_ratio);
            if (c_r == 13 && r_r == 8 && fmt == WUKONG_GDN_COEFF_INT8) {
                assert(rep1.compressed_total_bytes < 3 * 1024 * 1024);
                assert(rep1.compression_ratio > 7.0);
                assert(rep8.compression_ratio > 9.0);
            }
        }
    }

    // Trajectory parity sweep for seq_len = 64, 256, 512, 2048
    printf("\n--- Trajectory Parity vs Exact FP32 Dense GDN ---\n");
    printf("%-6s %-6s %-8s %-12s %9s %9s %9s %10s %10s %10s\n",
           "SeqLen", "Ranks", "Mode", "Format", "MeanCos", "MinCos", "RelL2_y", "RelFrob_S", "Max|UU-I|", "Max|EU|");

    const step_inputs eval_2048 = generate_structured_trajectory(2048, d_k, d_v, frame, 16, 8, 0.015f, 9991u);

    // Precompute dense reference trajectory once up to 2048 steps
    std::vector<float> dense_states_at_checkpoints;
    std::vector<float> y_dense_all((size_t) 2048 * d_v);
    std::vector<float> S_ref((size_t) d_k * d_v, 0.0f);
    std::vector<float> S_ref_64, S_ref_256, S_ref_512, S_ref_2048;

    for (int32_t t = 0; t < 2048; ++t) {
        wukong_gdn_comp_dense_step_ref(
            d_k, d_v, S_ref.data(),
            eval_2048.q.data() + (size_t) t * d_k,
            eval_2048.k.data() + (size_t) t * d_k,
            eval_2048.v.data() + (size_t) t * d_v,
            eval_2048.alpha[t], eval_2048.beta[t], out_scale,
            y_dense_all.data() + (size_t) t * d_v);
        if (t == 63)   S_ref_64   = S_ref;
        if (t == 255)  S_ref_256  = S_ref;
        if (t == 511)  S_ref_512  = S_ref;
        if (t == 2047) S_ref_2048 = S_ref;
    }

    auto run_config = [&](int32_t seq_len, int32_t c_rank, int32_t r_rank,
                          enum wukong_gdn_update_mode mode, enum wukong_gdn_coeff_fmt fmt,
                          uint32_t flags, double min_expected_cos) {
        std::vector<float> E;
        if (c_rank > 0) run_dense_calib(c_rank, E);

        wukong_gdn_comp_config cfg{};
        cfg.d_k         = d_k;
        cfg.d_v         = d_v;
        cfg.rank_shared = c_rank;
        cfg.rank_res    = r_rank;
        cfg.update_mode = mode;
        cfg.coeff_fmt   = fmt;
        cfg.flags       = flags;

        wukong_gdn_comp_head_layout layout{};
        assert(wukong_gdn_comp_compute_head_layout(&cfg, &layout));

        std::vector<uint8_t> head_buf(layout.total_bytes);
        assert(wukong_gdn_comp_init_head(&cfg, &layout, head_buf.data(), c_rank > 0 ? E.data() : nullptr, d_v));

        std::vector<float> scratch(wukong_gdn_comp_scratch_floats(&cfg));
        std::vector<float> y_hat((size_t) d_v);
        wukong_gdn_comp_stats stats{};

        double sum_cos = 0.0, min_cos = 1.0, sum_rel = 0.0;
        double max_uu = 0.0, max_eu = 0.0;

        for (int32_t t = 0; t < seq_len; ++t) {
            wukong_gdn_comp_step_head(
                &cfg, &layout, head_buf.data(),
                c_rank > 0 ? E.data() : nullptr, d_v,
                eval_2048.q.data() + (size_t) t * d_k,
                eval_2048.k.data() + (size_t) t * d_k,
                eval_2048.v.data() + (size_t) t * d_v,
                eval_2048.alpha[t], eval_2048.beta[t], out_scale,
                y_hat.data(), scratch.data(), &stats);

            const float * y_ref = y_dense_all.data() + (size_t) t * d_v;
            const double cos_v  = vec_cosine(y_hat.data(), y_ref, d_v);
            const double rel_v  = vec_rel_l2(y_hat.data(), y_ref, d_v);
            sum_cos += cos_v;
            sum_rel += rel_v;
            if (cos_v < min_cos) min_cos = cos_v;

            if ((t & 63) == 63 || t == seq_len - 1) {
                double uu = 0.0, eu = 0.0;
                check_orthogonality_E_U(&cfg, &layout, head_buf.data(), c_rank > 0 ? E.data() : nullptr, d_v, &uu, &eu);
                max_uu = std::max(max_uu, uu);
                max_eu = std::max(max_eu, eu);
            }
        }

        const std::vector<float> & S_target =
            (seq_len == 64) ? S_ref_64 :
            (seq_len == 256) ? S_ref_256 :
            (seq_len == 512) ? S_ref_512 : S_ref_2048;

        std::vector<float> S_hat((size_t) d_k * d_v);
        assert(wukong_gdn_comp_reconstruct_dense(
            &cfg, &layout, head_buf.data(), c_rank > 0 ? E.data() : nullptr, d_v, S_hat.data(), true));
        const double frob_err = vec_rel_l2(S_hat.data(), S_target.data(), d_k * d_v);
        const double mean_cos = sum_cos / (double) seq_len;
        const double mean_rel = sum_rel / (double) seq_len;

        printf("%-6d (%2d,%2d) %-8s %-12s %9.6f %9.6f %9.5f %10.5f %10.2e %10.2e\n",
               seq_len, c_rank, r_rank, mode_name(mode), fmt_name(fmt, flags),
               mean_cos, min_cos, mean_rel, frob_err, max_uu, max_eu);

        assert(mean_cos >= min_expected_cos);
        if (r_rank > 0 && !(flags & WUKONG_GDN_FLAG_U_FP16)) {
            assert(max_uu < 5e-5);
            assert(max_eu < 1e-5);
        }
    };

    // Exact rank-(c+r) zero-tail subspace check:
    //   - SPECTRAL must match dense GDN to ~1e-5 FP32 precision (exact Eckart-Young rank-(16+8) recovery)!
    //   - PLANE prints its exact-subspace MeanCos & rel_Frob_S for comparison.
    for (auto mode_ex : { WUKONG_GDN_UPDATE_SPECTRAL, WUKONG_GDN_UPDATE_PLANE }) {
        std::vector<float> E16((size_t) 16 * d_v, 0.0f);
        for (int32_t j = 0; j < 16; ++j) {
            memcpy(E16.data() + (size_t) j * d_v, frame.data() + (size_t) j * d_v, (size_t) d_v * sizeof(float));
        }
        std::mt19937 rng_ex(1234u);
        std::normal_distribution<float> nd_ex(0.0f, 1.0f);
        std::uniform_real_distribution<float> ad_ex(0.88f, 0.98f), bd_ex(0.2f, 0.6f);
        std::vector<float> S_ex((size_t) d_k * d_v, 0.0f), y_ex_ref((size_t) d_v), y_ex_hat((size_t) d_v);

        wukong_gdn_comp_config cfg_ex{};
        cfg_ex.d_k = d_k; cfg_ex.d_v = d_v; cfg_ex.rank_shared = 16; cfg_ex.rank_res = 8;
        cfg_ex.update_mode = mode_ex;
        cfg_ex.coeff_fmt   = WUKONG_GDN_COEFF_FP32;
        wukong_gdn_comp_head_layout lay_ex{};
        assert(wukong_gdn_comp_compute_head_layout(&cfg_ex, &lay_ex));
        std::vector<uint8_t> buf_ex(lay_ex.total_bytes);
        assert(wukong_gdn_comp_init_head(&cfg_ex, &lay_ex, buf_ex.data(), E16.data(), d_v));
        std::vector<float> scr_ex(wukong_gdn_comp_scratch_floats(&cfg_ex));

        double max_rel_y = 0.0, sum_cos = 0.0;
        for (int32_t t = 0; t < 256; ++t) {
            std::vector<float> q(d_k), k(d_k), v(d_v, 0.0f);
            for (int32_t i = 0; i < d_k; ++i) { q[i] = nd_ex(rng_ex); k[i] = nd_ex(rng_ex); }
            normalize_vec(q.data(), d_k); normalize_vec(k.data(), d_k);
            for (int32_t j = 0; j < 24; ++j) {
                const float amp = nd_ex(rng_ex);
                const float * col = frame.data() + (size_t) j * d_v;
                for (int32_t i = 0; i < d_v; ++i) v[i] += amp * col[i];
            }
            const float a = ad_ex(rng_ex), b = bd_ex(rng_ex);
            wukong_gdn_comp_dense_step_ref(d_k, d_v, S_ex.data(), q.data(), k.data(), v.data(), a, b, out_scale, y_ex_ref.data());
            wukong_gdn_comp_step_head(&cfg_ex, &lay_ex, buf_ex.data(), E16.data(), d_v,
                                      q.data(), k.data(), v.data(), a, b, out_scale, y_ex_hat.data(), scr_ex.data(), nullptr);
            max_rel_y = std::max(max_rel_y, vec_rel_l2(y_ex_hat.data(), y_ex_ref.data(), d_v));
            sum_cos  += vec_cosine(y_ex_hat.data(), y_ex_ref.data(), d_v);
        }
        std::vector<float> S_ex_hat((size_t) d_k * d_v);
        assert(wukong_gdn_comp_reconstruct_dense(&cfg_ex, &lay_ex, buf_ex.data(), E16.data(), d_v, S_ex_hat.data(), true));
        const double ex_frob = vec_rel_l2(S_ex_hat.data(), S_ex.data(), d_k * d_v);
        printf("Exact rank-(16+8) zero-tail 256-step [%s]: mean_cos=%.7f max_rel_y=%.3e rel_Frob_S=%.3e\n",
               mode_name(mode_ex), sum_cos / 256.0, max_rel_y, ex_frob);
        if (mode_ex == WUKONG_GDN_UPDATE_SPECTRAL) {
            assert(max_rel_y < 1e-4 && ex_frob < 1e-4);
        } else {
            assert((sum_cos / 256.0) > 0.999 && ex_frob < 1e-3);
        }
    }

    // Test seq_len = 64, 256, 512, 2048
    run_config(64,   16, 8, WUKONG_GDN_UPDATE_PLANE,    WUKONG_GDN_COEFF_FP32, WUKONG_GDN_FLAG_NONE, 0.995);
    run_config(256,  16, 8, WUKONG_GDN_UPDATE_PLANE,    WUKONG_GDN_COEFF_FP32, WUKONG_GDN_FLAG_NONE, 0.995);
    run_config(512,  16, 8, WUKONG_GDN_UPDATE_PLANE,    WUKONG_GDN_COEFF_FP32, WUKONG_GDN_FLAG_NONE, 0.995);
    run_config(2048, 13, 8, WUKONG_GDN_UPDATE_PLANE,    WUKONG_GDN_COEFF_FP32, WUKONG_GDN_FLAG_NONE, 0.970);
    run_config(2048, 16, 8, WUKONG_GDN_UPDATE_PLANE,    WUKONG_GDN_COEFF_FP32, WUKONG_GDN_FLAG_NONE, 0.982);
    run_config(2048, 16, 8, WUKONG_GDN_UPDATE_PLANE,    WUKONG_GDN_COEFF_FP16, WUKONG_GDN_FLAG_NONE, 0.982);
    run_config(2048, 16, 8, WUKONG_GDN_UPDATE_PLANE,    WUKONG_GDN_COEFF_INT8, WUKONG_GDN_FLAG_NONE, 0.982);
    run_config(2048, 16, 8, WUKONG_GDN_UPDATE_PLANE,    WUKONG_GDN_COEFF_MIXED_FP16_INT8, WUKONG_GDN_FLAG_NONE, 0.982);
    run_config(2048, 16, 8, WUKONG_GDN_UPDATE_PLANE,    WUKONG_GDN_COEFF_MIXED_INT8_FP16, WUKONG_GDN_FLAG_NONE, 0.982);
    run_config(2048, 16, 8, WUKONG_GDN_UPDATE_PLANE,    WUKONG_GDN_COEFF_INT8, WUKONG_GDN_FLAG_U_FP16, 0.975);
    run_config(2048, 16, 8, WUKONG_GDN_UPDATE_SPECTRAL, WUKONG_GDN_COEFF_FP32, WUKONG_GDN_FLAG_NONE, 0.985);
    run_config(2048, 16, 8, WUKONG_GDN_UPDATE_SPECTRAL, WUKONG_GDN_COEFF_INT8, WUKONG_GDN_FLAG_NONE, 0.985);
    run_config(2048, 32, 8, WUKONG_GDN_UPDATE_PLANE,    WUKONG_GDN_COEFF_INT8, WUKONG_GDN_FLAG_NONE, 0.990);
    run_config(2048, 48, 8, WUKONG_GDN_UPDATE_PLANE,    WUKONG_GDN_COEFF_INT8, WUKONG_GDN_FLAG_NONE, 0.990);
    run_config(2048, 64, 8, WUKONG_GDN_UPDATE_PLANE,    WUKONG_GDN_COEFF_INT8, WUKONG_GDN_FLAG_NONE, 0.990);
    // Fixed-only (r=0) ablation: should still be coherent via shared core, though adaptive beats it
    run_config(2048, 16, 0, WUKONG_GDN_UPDATE_FIXED_ONLY, WUKONG_GDN_COEFF_FP32, WUKONG_GDN_FLAG_NONE, 0.700);

    // Verify Proposition 1: E^T y_hat == E^T y_ref for unquantized FP32 core + adaptive residual
    {
        std::vector<float> E16;
        run_dense_calib(16, E16);

        wukong_gdn_comp_config cfg{};
        cfg.d_k = d_k; cfg.d_v = d_v; cfg.rank_shared = 16; cfg.rank_res = 8;
        cfg.update_mode = WUKONG_GDN_UPDATE_PLANE;
        cfg.coeff_fmt   = WUKONG_GDN_COEFF_FP32;

        wukong_gdn_comp_head_layout layout{};
        assert(wukong_gdn_comp_compute_head_layout(&cfg, &layout));
        std::vector<uint8_t> head_buf(layout.total_bytes);
        assert(wukong_gdn_comp_init_head(&cfg, &layout, head_buf.data(), E16.data(), d_v));
        std::vector<float> scratch(wukong_gdn_comp_scratch_floats(&cfg));
        std::vector<float> y_hat((size_t) d_v);

        double max_proj_err = 0.0;
        for (int32_t t = 0; t < 512; ++t) {
            wukong_gdn_comp_step_head(
                &cfg, &layout, head_buf.data(), E16.data(), d_v,
                eval_2048.q.data() + (size_t) t * d_k,
                eval_2048.k.data() + (size_t) t * d_k,
                eval_2048.v.data() + (size_t) t * d_v,
                eval_2048.alpha[t], eval_2048.beta[t], out_scale,
                y_hat.data(), scratch.data(), nullptr);

            const float * y_ref = y_dense_all.data() + (size_t) t * d_v;
            for (int32_t j = 0; j < 16; ++j) {
                const float * ej = E16.data() + (size_t) j * d_v;
                double ph = 0.0, pr = 0.0;
                for (int32_t i = 0; i < d_v; ++i) {
                    ph += (double) ej[i] * (double) y_hat[i];
                    pr += (double) ej[i] * (double) y_ref[i];
                }
                max_proj_err = std::max(max_proj_err, std::fabs(ph - pr));
            }
        }
        printf("Proposition 1 max |E^T y_hat - E^T y_ref| over 512 steps: %.3e\n", max_proj_err);
        assert(max_proj_err < 1e-4);
    }
}

// ============================================================================
// Test 3: Single-Step Direct-Factored Latency vs Dense GDN Kernel
// ============================================================================
static void test_latency_benchmarks() {
    printf("\n=== [3] Single-Step Direct-Factored Latency vs Dense GDN (ISA: %s) ===\n",
           wukong_gdn_comp_active_isa_name());

    const int32_t d_k = 128;
    const int32_t d_v = 128;
    const int32_t H   = 16; // 16 heads (Bonsai-2 2B layer width)
    const int32_t N_ROUNDS = 7;
    const int32_t N_STEPS  = 1024;
    const float out_scale = 1.0f / std::sqrt((float) d_k);

    std::vector<float> frame;
    make_orthonormal_frame(d_v, 5150u, frame);
    const step_inputs in = generate_structured_trajectory(64, d_k, d_v, frame, 16, 8, 0.02f, 6161u);

    // Dense 16-head benchmark (256 KiB total across 16 heads, 16 KiB/head)
    std::vector<float> dense_states((size_t) H * d_k * d_v, 0.0f);
    std::vector<float> y_out((size_t) d_v, 0.0f);
    volatile float sink = 0.0f;

    // Warmup
    for (int32_t it = 0; it < 256; ++it) {
        const int32_t t = it & 63;
        const int32_t h = it % H;
        wukong_gdn_comp_dense_step_ref(
            d_k, d_v, dense_states.data() + (size_t) h * d_k * d_v,
            in.q.data() + (size_t) t * d_k,
            in.k.data() + (size_t) t * d_k,
            in.v.data() + (size_t) t * d_v,
            in.alpha[t], in.beta[t], out_scale, y_out.data());
    }

    std::vector<double> dense_samples(N_ROUNDS);
    for (int32_t r_idx = 0; r_idx < N_ROUNDS; ++r_idx) {
        auto t0 = std::chrono::steady_clock::now();
        for (int32_t it = 0; it < N_STEPS; ++it) {
            const int32_t t = it & 63;
            for (int32_t h = 0; h < H; ++h) {
                wukong_gdn_comp_dense_step_ref(
                    d_k, d_v, dense_states.data() + (size_t) h * d_k * d_v,
                    in.q.data() + (size_t) t * d_k,
                    in.k.data() + (size_t) t * d_k,
                    in.v.data() + (size_t) t * d_v,
                    in.alpha[t], in.beta[t], out_scale, y_out.data());
                sink += y_out[0];
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        dense_samples[r_idx] =
            std::chrono::duration<double, std::nano>(t1 - t0).count() / (double) (N_STEPS * H);
    }
    std::sort(dense_samples.begin(), dense_samples.end());
    const double dense_ns_per_head = dense_samples[0];

    printf("%-28s %10.1f ns/head | %8.2f us/layer(16H) | %6.2f ms/tok(2B) | %6.2fx speed\n",
           "Dense FP32 (128x128)", dense_ns_per_head,
           dense_ns_per_head * 16.0 / 1000.0,
           dense_ns_per_head * 288.0 / 1e6,
           1.0);

    auto bench_comp = [&](const char * label, int32_t c_r, int32_t r_r,
                          enum wukong_gdn_update_mode mode, enum wukong_gdn_coeff_fmt fmt) {
        wukong_gdn_comp_config cfg{};
        cfg.d_k = d_k; cfg.d_v = d_v; cfg.rank_shared = c_r; cfg.rank_res = r_r;
        cfg.update_mode = mode; cfg.coeff_fmt = fmt;
        cfg.flags = WUKONG_GDN_FLAG_CONFLICT_FREE_STRIDE;

        wukong_gdn_comp_head_layout layout{};
        assert(wukong_gdn_comp_compute_head_layout(&cfg, &layout));

        std::vector<float> E_bank((size_t) H * std::max(1, c_r) * d_v, 0.0f);
        for (int32_t h = 0; h < H; ++h) {
            for (int32_t j = 0; j < c_r; ++j) {
                memcpy(E_bank.data() + ((size_t) h * c_r + j) * d_v,
                       frame.data() + (size_t) j * d_v, (size_t) d_v * sizeof(float));
            }
        }

        std::vector<uint8_t> comp_states((size_t) H * layout.total_bytes);
        for (int32_t h = 0; h < H; ++h) {
            assert(wukong_gdn_comp_init_head(
                &cfg, &layout, comp_states.data() + (size_t) h * layout.total_bytes,
                c_r > 0 ? E_bank.data() + (size_t) h * c_r * d_v : nullptr, d_v));
        }

        std::vector<float> scratch(wukong_gdn_comp_scratch_floats(&cfg));

        for (int32_t it = 0; it < 256; ++it) {
            const int32_t t = it & 63;
            const int32_t h = it % H;
            wukong_gdn_comp_step_head(
                &cfg, &layout, comp_states.data() + (size_t) h * layout.total_bytes,
                c_r > 0 ? E_bank.data() + (size_t) h * c_r * d_v : nullptr, d_v,
                in.q.data() + (size_t) t * d_k,
                in.k.data() + (size_t) t * d_k,
                in.v.data() + (size_t) t * d_v,
                in.alpha[t], in.beta[t], out_scale, y_out.data(), scratch.data(), nullptr);
        }

        std::vector<double> samples(N_ROUNDS);
        for (int32_t r_idx = 0; r_idx < N_ROUNDS; ++r_idx) {
            auto c0 = std::chrono::steady_clock::now();
            for (int32_t it = 0; it < N_STEPS; ++it) {
                const int32_t t = it & 63;
                for (int32_t h = 0; h < H; ++h) {
                    wukong_gdn_comp_step_head(
                        &cfg, &layout, comp_states.data() + (size_t) h * layout.total_bytes,
                        c_r > 0 ? E_bank.data() + (size_t) h * c_r * d_v : nullptr, d_v,
                        in.q.data() + (size_t) t * d_k,
                        in.k.data() + (size_t) t * d_k,
                        in.v.data() + (size_t) t * d_v,
                        in.alpha[t], in.beta[t], out_scale, y_out.data(), scratch.data(), nullptr);
                    sink += y_out[0];
                }
            }
            auto c1 = std::chrono::steady_clock::now();
            samples[r_idx] =
                std::chrono::duration<double, std::nano>(c1 - c0).count() / (double) (N_STEPS * H);
        }
        std::sort(samples.begin(), samples.end());
        const double ns_per_head = samples[0];
        printf("%-28s %10.1f ns/head | %8.2f us/layer(16H) | %6.2f ms/tok(2B) | %6.2fx speed\n",
               label, ns_per_head,
               ns_per_head * 16.0 / 1000.0,
               ns_per_head * 288.0 / 1e6,
               dense_ns_per_head / ns_per_head);
    };

    bench_comp("Plane (13,8) FP32",          13, 8, WUKONG_GDN_UPDATE_PLANE,    WUKONG_GDN_COEFF_FP32);
    bench_comp("Plane (13,8) FP16",          13, 8, WUKONG_GDN_UPDATE_PLANE,    WUKONG_GDN_COEFF_FP16);
    bench_comp("Plane (13,8) INT8",          13, 8, WUKONG_GDN_UPDATE_PLANE,    WUKONG_GDN_COEFF_INT8);
    bench_comp("Plane (13,8) MX_16/8",       13, 8, WUKONG_GDN_UPDATE_PLANE,    WUKONG_GDN_COEFF_MIXED_FP16_INT8);
    bench_comp("Plane (13,8) MX_8/16",       13, 8, WUKONG_GDN_UPDATE_PLANE,    WUKONG_GDN_COEFF_MIXED_INT8_FP16);
    bench_comp("Plane (16,8) FP32",          16, 8, WUKONG_GDN_UPDATE_PLANE,    WUKONG_GDN_COEFF_FP32);
    bench_comp("Plane (16,8) FP16",          16, 8, WUKONG_GDN_UPDATE_PLANE,    WUKONG_GDN_COEFF_FP16);
    bench_comp("Plane (16,8) INT8",          16, 8, WUKONG_GDN_UPDATE_PLANE,    WUKONG_GDN_COEFF_INT8);
    bench_comp("Plane (32,8) FP32",          32, 8, WUKONG_GDN_UPDATE_PLANE,    WUKONG_GDN_COEFF_FP32);
    bench_comp("Plane (32,8) INT8",          32, 8, WUKONG_GDN_UPDATE_PLANE,    WUKONG_GDN_COEFF_INT8);
    bench_comp("Spectral (13,8) FP32",       13, 8, WUKONG_GDN_UPDATE_SPECTRAL, WUKONG_GDN_COEFF_FP32);
    bench_comp("Spectral (13,8) INT8",       13, 8, WUKONG_GDN_UPDATE_SPECTRAL, WUKONG_GDN_COEFF_INT8);
    bench_comp("Fixed (16,0) FP32",          16, 0, WUKONG_GDN_UPDATE_FIXED_ONLY, WUKONG_GDN_COEFF_FP32);
    (void) sink;
}

// ============================================================================
// Test 4: Checkpoint Save / Restore / Rollback Parity + Multi-Head Slice
// ============================================================================
static void test_checkpoint_rollback_and_slice() {
    printf("\n=== [4] Checkpoint Serialize / Deserialize / Rollback Parity ===\n");

    llama_gdn_basis_params bp;
    bp.n_layers    = 6;
    bp.n_heads_v   = 8;
    bp.n_heads_k   = 4;
    bp.d_k         = 128;
    bp.d_v         = 128;
    bp.group_size  = 3;
    bp.rank_shared = 16;
    bp.rank_res    = 8;

    wukong_gdn_comp_config cfg{};
    cfg.d_k         = bp.d_k;
    cfg.d_v         = bp.d_v;
    cfg.rank_shared = bp.rank_shared;
    cfg.rank_res    = bp.rank_res;
    cfg.update_mode = WUKONG_GDN_UPDATE_PLANE;
    cfg.coeff_fmt   = WUKONG_GDN_COEFF_INT8;
    cfg.flags       = WUKONG_GDN_FLAG_CONFLICT_FREE_STRIDE;

    wukong_gdn_comp_head_layout layout{};
    assert(wukong_gdn_comp_compute_head_layout(&cfg, &layout));

    std::vector<float> frame;
    make_orthonormal_frame(bp.d_v, 8080u, frame);

    llama_gdn_basis_bank bank(bp);
    for (int32_t g = 0; g < bp.n_groups(); ++g) {
        for (int32_t h = 0; h < bp.n_heads_v; ++h) {
            float * E = bank.get_basis_for_group_mut(g, h);
            for (int32_t j = 0; j < bp.rank_shared; ++j) {
                memcpy(E + (size_t) j * bank.col_stride_floats(),
                       frame.data() + (size_t) ((j + h) % bp.d_v) * bp.d_v,
                       (size_t) bp.d_v * sizeof(float));
            }
        }
    }
    assert(bank.max_orthonormality_error() < 1e-5);

    const uint32_t n_seqs   = 2;
    const uint32_t n_rs_seq = 4;

    llama_gdn_comp_checkpoint_store store;
    assert(store.init(bp, n_seqs, n_rs_seq, layout.total_bytes, layout.logical_bytes,
                      (int32_t) cfg.coeff_fmt, (int32_t) cfg.update_mode, cfg.flags));

    for (uint32_t seq = 0; seq < n_seqs; ++seq) {
        for (int32_t il = 0; il < bp.n_layers; ++il) {
            for (int32_t h = 0; h < bp.n_heads_v; ++h) {
                assert(wukong_gdn_comp_init_head(
                    &cfg, &layout,
                    store.active_head_ptr(seq, il, h),
                    bank.get_basis_for_layer(il, h),
                    bank.col_stride_floats()));
            }
        }
    }

    const step_inputs traj = generate_structured_trajectory(140, bp.d_k, bp.d_v, frame, 16, 8, 0.02f, 3030u);
    std::vector<float> scratch(wukong_gdn_comp_scratch_floats(&cfg));
    const float out_scale = 1.0f / std::sqrt((float) bp.d_k);

    auto step_seq_all_layers = [&](llama_gdn_comp_checkpoint_store & st, uint32_t seq, int32_t t, float * y_last_layer) {
        assert(st.snapshot_advance(seq));
        std::vector<float> q_all((size_t) bp.n_heads_k * bp.d_k);
        std::vector<float> k_all((size_t) bp.n_heads_k * bp.d_k);
        std::vector<float> v_all((size_t) bp.n_heads_v * bp.d_v);
        std::vector<float> g_all((size_t) bp.n_heads_v);
        std::vector<float> b_all((size_t) bp.n_heads_v);
        for (int32_t h = 0; h < bp.n_heads_k; ++h) {
            memcpy(q_all.data() + (size_t) h * bp.d_k, traj.q.data() + (size_t) t * bp.d_k, (size_t) bp.d_k * sizeof(float));
            memcpy(k_all.data() + (size_t) h * bp.d_k, traj.k.data() + (size_t) t * bp.d_k, (size_t) bp.d_k * sizeof(float));
        }
        for (int32_t h = 0; h < bp.n_heads_v; ++h) {
            memcpy(v_all.data() + (size_t) h * bp.d_v, traj.v.data() + (size_t) t * bp.d_v, (size_t) bp.d_v * sizeof(float));
            g_all[h] = std::log(traj.alpha[t]);
            b_all[h] = traj.beta[t];
        }
        for (int32_t il = 0; il < bp.n_layers; ++il) {
            wukong_gdn_comp_forward_slice(
                &cfg, &layout,
                st.active_layer_base(seq, il),
                st.layer_seq_stride_bytes(),
                st.head_stride_bytes(),
                bank.get_group_base(bp.group_for_layer(il)),
                bank.col_stride_floats(),
                bank.head_basis_stride_floats(),
                q_all.data(), (size_t) bp.n_heads_k * bp.d_k, bp.d_k, 0,
                k_all.data(), (size_t) bp.n_heads_k * bp.d_k, bp.d_k, 0,
                v_all.data(), (size_t) bp.n_heads_v * bp.d_v, bp.d_v, 0,
                g_all.data(), bp.n_heads_v, 1, 0,
                b_all.data(), bp.n_heads_v, 1, 0,
                false, nullptr, nullptr,
                y_last_layer, (size_t) bp.n_heads_v * bp.d_v, bp.d_v, 0,
                bp.n_heads_k, bp.n_heads_k, bp.n_heads_v,
                1, 0, bp.n_heads_v,
                out_scale, scratch.data(), nullptr);
        }
    };

    std::vector<float> y_buf((size_t) bp.n_heads_v * bp.d_v);

    // Run 128 steps on seq 0
    for (int32_t t = 0; t < 128; ++t) {
        step_seq_all_layers(store, 0, t, y_buf.data());
    }
    assert(store.available_rollbacks(0) == n_rs_seq);

    // Serialize seq 0 at step 128
    std::vector<uint8_t> ckpt;
    assert(store.serialize_seq(0, ckpt));
    printf("Serialized seq 0 (1 + %u rollback slots, %dL x %dH): %zu bytes (%.2f KiB)\n",
           n_rs_seq, bp.n_layers, bp.n_heads_v, ckpt.size(), ckpt.size() / 1024.0);

    // Restore into fresh store (slot 1 of store2)
    llama_gdn_comp_checkpoint_store store2;
    assert(store2.init(bp, n_seqs, n_rs_seq, layout.total_bytes, layout.logical_bytes,
                       (int32_t) cfg.coeff_fmt, (int32_t) cfg.update_mode, cfg.flags));
    assert(store2.deserialize_seq(1, ckpt.data(), ckpt.size()));
    assert(store2.available_rollbacks(1) == n_rs_seq);

    // Corruption / mismatch tests must fail closed
    std::vector<uint8_t> bad_ckpt = ckpt;
    bad_ckpt[ckpt.size() - 17] ^= 0x11u;
    assert(!store2.deserialize_seq(1, bad_ckpt.data(), bad_ckpt.size()));
    assert(!store2.deserialize_seq(1, ckpt.data(), ckpt.size() - 8));

    // Verify bit-exact state match between store(seq 0) and store2(seq 1)
    for (int32_t il = 0; il < bp.n_layers; ++il) {
        for (int32_t h = 0; h < bp.n_heads_v; ++h) {
            assert(memcmp(store.active_head_ptr(0, il, h),
                          store2.active_head_ptr(1, il, h),
                          layout.total_bytes) == 0);
        }
    }

    // Run steps 128..130 on store(seq 0) as golden trajectory
    std::vector<float> y_128((size_t) bp.n_heads_v * bp.d_v);
    std::vector<float> y_129((size_t) bp.n_heads_v * bp.d_v);
    std::vector<float> y_130((size_t) bp.n_heads_v * bp.d_v);
    step_seq_all_layers(store, 0, 128, y_128.data());
    step_seq_all_layers(store, 0, 129, y_129.data());
    step_seq_all_layers(store, 0, 130, y_130.data());

    // On restored store2(seq 1), advance 3 speculative wrong steps, roll back 3 steps,
    // and replay 128..130 -> must match golden trajectory bit-for-bit!
    std::vector<float> y_tmp((size_t) bp.n_heads_v * bp.d_v);
    step_seq_all_layers(store2, 1, 10, y_tmp.data());
    step_seq_all_layers(store2, 1, 11, y_tmp.data());
    step_seq_all_layers(store2, 1, 12, y_tmp.data());
    assert(store2.rollback(1, 3));
    assert(store2.available_rollbacks(1) == 1);

    std::vector<float> yr_128((size_t) bp.n_heads_v * bp.d_v);
    std::vector<float> yr_129((size_t) bp.n_heads_v * bp.d_v);
    std::vector<float> yr_130((size_t) bp.n_heads_v * bp.d_v);
    step_seq_all_layers(store2, 1, 128, yr_128.data());
    step_seq_all_layers(store2, 1, 129, yr_129.data());
    step_seq_all_layers(store2, 1, 130, yr_130.data());

    assert(memcmp(y_128.data(), yr_128.data(), y_128.size() * sizeof(float)) == 0);
    assert(memcmp(y_129.data(), yr_129.data(), y_129.size() * sizeof(float)) == 0);
    assert(memcmp(y_130.data(), yr_130.data(), y_130.size() * sizeof(float)) == 0);
    for (int32_t il = 0; il < bp.n_layers; ++il) {
        for (int32_t h = 0; h < bp.n_heads_v; ++h) {
            assert(memcmp(store.active_head_ptr(0, il, h),
                          store2.active_head_ptr(1, il, h),
                          layout.total_bytes) == 0);
        }
    }

    // NUMA head binding wrapper smoke check (safe no-op on single-NUMA Windows host, active on 4-NUMA Opteron)
    (void) wukong_gdn_comp_bind_numa_heads(
        store.active_layer_base(0, 0), 1, store.layer_seq_stride_bytes(),
        bp.n_heads_v, store.head_stride_bytes());

    printf("PASS checkpoint serialize/deserialize + 3-step rollback bit-exact parity!\n");
}

// ============================================================================
// Test 5: Unaligned / Non-Multiple-of-32/16/8 SIMD Tail Parity
// ============================================================================
static void test_unaligned_simd_tails() {
    printf("\n=== [5] Non-Multiple-of-32/16/8 SIMD Tail Parity (d_k=75, d_v=77, c=13, r=5) ===\n");

    const int32_t d_k = 75;
    const int32_t d_v = 77;
    const int32_t c   = 13;
    const int32_t r   = 5;
    const int32_t n_steps = 128;
    const float out_scale = 1.0f / std::sqrt((float) d_k);

    std::vector<float> frame;
    make_orthonormal_frame(d_v, 9091u, frame);
    std::vector<float> E((size_t) c * d_v);
    for (int32_t j = 0; j < c; ++j) {
        memcpy(E.data() + (size_t) j * d_v, frame.data() + (size_t) j * d_v, (size_t) d_v * sizeof(float));
    }

    const step_inputs in = generate_structured_trajectory(n_steps, d_k, d_v, frame, 13, 5, 0.01f, 9092u);
    std::vector<float> y_dense((size_t) n_steps * d_v);
    std::vector<float> S_ref((size_t) d_k * d_v, 0.0f);
    for (int32_t t = 0; t < n_steps; ++t) {
        wukong_gdn_comp_dense_step_ref(
            d_k, d_v, S_ref.data(),
            in.q.data() + (size_t) t * d_k,
            in.k.data() + (size_t) t * d_k,
            in.v.data() + (size_t) t * d_v,
            in.alpha[t], in.beta[t], out_scale,
            y_dense.data() + (size_t) t * d_v);
    }

    struct tail_case {
        wukong_gdn_update_mode mode;
        wukong_gdn_coeff_fmt   fmt;
        uint32_t               flags;
        double                 min_cos;
    };
    const tail_case cases[] = {
        { WUKONG_GDN_UPDATE_PLANE,      WUKONG_GDN_COEFF_FP32,            WUKONG_GDN_FLAG_NONE,   0.990 },
        { WUKONG_GDN_UPDATE_PLANE,      WUKONG_GDN_COEFF_FP16,            WUKONG_GDN_FLAG_NONE,   0.990 },
        { WUKONG_GDN_UPDATE_PLANE,      WUKONG_GDN_COEFF_INT8,            WUKONG_GDN_FLAG_NONE,   0.985 },
        { WUKONG_GDN_UPDATE_PLANE,      WUKONG_GDN_COEFF_MIXED_FP16_INT8, WUKONG_GDN_FLAG_NONE,   0.985 },
        { WUKONG_GDN_UPDATE_PLANE,      WUKONG_GDN_COEFF_MIXED_INT8_FP16, WUKONG_GDN_FLAG_NONE,   0.985 },
        { WUKONG_GDN_UPDATE_PLANE,      WUKONG_GDN_COEFF_INT8,            WUKONG_GDN_FLAG_U_FP16, 0.980 },
        { WUKONG_GDN_UPDATE_SPECTRAL,   WUKONG_GDN_COEFF_FP32,            WUKONG_GDN_FLAG_NONE,   0.990 },
        { WUKONG_GDN_UPDATE_SPECTRAL,   WUKONG_GDN_COEFF_INT8,            WUKONG_GDN_FLAG_NONE,   0.985 },
        { WUKONG_GDN_UPDATE_FIXED_ONLY, WUKONG_GDN_COEFF_FP32,            WUKONG_GDN_FLAG_NONE,   0.700 },
    };

    for (const auto & tc : cases) {
        wukong_gdn_comp_config cfg{};
        cfg.d_k         = d_k;
        cfg.d_v         = d_v;
        cfg.rank_shared = c;
        cfg.rank_res    = (tc.mode == WUKONG_GDN_UPDATE_FIXED_ONLY) ? 0 : r;
        cfg.update_mode = tc.mode;
        cfg.coeff_fmt   = tc.fmt;
        cfg.flags       = tc.flags;

        wukong_gdn_comp_head_layout layout{};
        assert(wukong_gdn_comp_compute_head_layout(&cfg, &layout));

        std::vector<uint8_t> head_buf(layout.total_bytes);
        assert(wukong_gdn_comp_init_head(&cfg, &layout, head_buf.data(), E.data(), d_v));

        std::vector<float> scratch(wukong_gdn_comp_scratch_floats(&cfg));
        std::vector<float> y_hat((size_t) d_v);
        double sum_cos = 0.0;
        for (int32_t t = 0; t < n_steps; ++t) {
            wukong_gdn_comp_step_head(
                &cfg, &layout, head_buf.data(), E.data(), d_v,
                in.q.data() + (size_t) t * d_k,
                in.k.data() + (size_t) t * d_k,
                in.v.data() + (size_t) t * d_v,
                in.alpha[t], in.beta[t], out_scale,
                y_hat.data(), scratch.data(), nullptr);
            sum_cos += vec_cosine(y_hat.data(), y_dense.data() + (size_t) t * d_v, d_v);
        }
        const double mean_cos = sum_cos / (double) n_steps;
        double uu_err = 0.0, eu_err = 0.0;
        check_orthogonality_E_U(&cfg, &layout, head_buf.data(), E.data(), d_v, &uu_err, &eu_err);
        if (cfg.rank_res > 0 && !(tc.flags & WUKONG_GDN_FLAG_U_FP16)) {
            assert(uu_err < 5e-5 && eu_err < 1e-5);
        }
        assert(mean_cos >= tc.min_cos);
        printf("  tail %-8s %-12s: mean_cos=%.6f max|UU-I|=%.2e max|EU|=%.2e\n",
               mode_name(tc.mode), fmt_name(tc.fmt, tc.flags), mean_cos, uu_err, eu_err);
    }

    // Also test pack/unpack INT8 & FP16 roundtrip accuracy across all 75 elements (32+32+11)
    {
        wukong_gdn_comp_config cfg{};
        cfg.d_k = d_k; cfg.d_v = d_v; cfg.rank_shared = c; cfg.rank_res = r;
        cfg.update_mode = WUKONG_GDN_UPDATE_PLANE;
        cfg.coeff_fmt   = WUKONG_GDN_COEFF_MIXED_FP16_INT8;
        cfg.flags       = WUKONG_GDN_FLAG_U_FP16;
        wukong_gdn_comp_head_layout layout{};
        assert(wukong_gdn_comp_compute_head_layout(&cfg, &layout));

        std::mt19937 rng(424242u);
        std::uniform_real_distribution<float> dist(-3.5f, 3.5f);
        std::vector<float> C_src((size_t) c * d_k), B_src((size_t) r * d_k), U_src((size_t) r * d_v);
        for (float & x : C_src) x = dist(rng);
        for (float & x : B_src) x = dist(rng);
        for (float & x : U_src) x = dist(rng);

        std::vector<uint8_t> head_buf(layout.total_bytes);
        assert(wukong_gdn_comp_pack_head(&cfg, &layout, head_buf.data(), C_src.data(), d_k, B_src.data(), d_k, U_src.data(), d_v));

        std::vector<float> C_out((size_t) c * d_k), B_out((size_t) r * d_k), U_out((size_t) r * d_v);
        assert(wukong_gdn_comp_unpack_head(&cfg, &layout, head_buf.data(), C_out.data(), d_k, B_out.data(), d_k, U_out.data(), d_v));

        assert(vec_rel_l2(C_out.data(), C_src.data(), c * d_k) < 1e-3);
        assert(vec_rel_l2(B_out.data(), B_src.data(), r * d_k) < 0.02);
        assert(vec_rel_l2(U_out.data(), U_src.data(), r * d_v) < 1e-3);
    }

    printf("PASS unaligned SIMD tail parity!\n");
}

} // namespace

int main(void) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    printf("wukong-gdn-comp test suite (ISA: %s)\n", wukong_gdn_comp_active_isa_name());
    test_calibration_and_endpoint_fit();
    test_trajectories_and_memory();
    test_latency_benchmarks();
    test_checkpoint_rollback_and_slice();
    test_unaligned_simd_tails();
    printf("\nALL test-gdn-compress CHECKS PASSED\n");
    return 0;
}
