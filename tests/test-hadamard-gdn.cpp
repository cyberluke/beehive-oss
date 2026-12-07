#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void check_close(const char * label, const std::vector<float> & got, const std::vector<float> & ref, float tol) {
    if (got.size() != ref.size()) {
        fprintf(stderr, "FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        exit(1);
    }
    float max_err = 0.0f;
    size_t max_idx = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float err = fabsf(got[i] - ref[i]);
        if (std::isnan(got[i]) || std::isnan(ref[i]) || err > max_err) {
            max_err = err;
            max_idx = i;
        }
    }
    if (std::isnan(max_err) || max_err > tol) {
        fprintf(stderr, "FAIL %s: max_err=%.6g > tol=%.6g at idx=%zu (got=%.6g ref=%.6g)\n",
                label, max_err, tol, max_idx, got[max_idx], ref[max_idx]);
        exit(1);
    }
    printf("PASS %-42s max_err=%.3e\n", label, max_err);
}

static void ref_fwht(const float * in, float * out, int n) {
    const float scale = 1.0f / sqrtf((float) n);
    for (int j = 0; j < n; ++j) {
        out[j] = in[j] * scale;
    }
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const float u = out[i + j];
                const float v = out[i + len + j];
                out[i + j] = u + v;
                out[i + len + j] = u - v;
            }
        }
    }
}

static ggml_backend_t init_cpu_backend() {
    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend) {
        fprintf(stderr, "FAIL: no CPU backend found\n");
        exit(1);
    }
    ggml_backend_cpu_set_n_threads(backend, 4);
    return backend;
}

static void test_fwht_sizes(ggml_backend_t backend) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    for (int n : {64, 128, 256, 512, 1024}) {
        const int nr = (n == 512) ? 5 : 3;
        ggml_init_params params = { 64 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * rot = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n);
        ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, nr);
        ggml_tensor * out = ggml_mul_mat(ctx, rot, x);
        ggml_mul_mat_set_hint(out, GGML_HINT_SRC0_IS_HADAMARD);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

        std::vector<float> x_data((size_t) n * nr);
        for (float & v : x_data) v = dist(rng);
        std::vector<float> rot_zero((size_t) n * n, 0.0f);
        ggml_backend_tensor_set(rot, rot_zero.data(), 0, rot_zero.size() * sizeof(float));
        ggml_backend_tensor_set(x, x_data.data(), 0, x_data.size() * sizeof(float));

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "FAIL fwht size %d compute\n", n);
            exit(1);
        }

        std::vector<float> got((size_t) n * nr);
        std::vector<float> ref((size_t) n * nr);
        ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
        for (int r = 0; r < nr; ++r) {
            ref_fwht(x_data.data() + (size_t) r * n, ref.data() + (size_t) r * n, n);
        }
        char label[64];
        snprintf(label, sizeof(label), "fwht_n%d_nr%d", n, nr);
        check_close(label, got, ref, 1e-4f);

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
}

static ggml_backend_buffer_type_t get_cpu_repack_buft(void) {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        return nullptr;
    }
    ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
    auto get_extra = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");
    if (!get_extra) {
        return nullptr;
    }
    ggml_backend_buffer_type_t * bufts = get_extra(cpu_dev);
    return (bufts && *bufts) ? *bufts : nullptr;
}

static void test_fused_sign_perm_fwht_q8(ggml_backend_t backend) {
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    for (int nth : { 1, 4, 8 }) {
        ggml_backend_cpu_set_n_threads(backend, nth);

        for (ggml_type wtype : { GGML_TYPE_PTQ1_0, GGML_TYPE_PQ2_0, GGML_TYPE_Q2_0 }) {
            for (bool grouped_perm : { false, true }) {
                const int64_t width = grouped_perm ? 4096 : 2048;
                const int64_t n_out = (nth == 8) ? 256 : 64;
                const int64_t bs    = 512;

                std::vector<float> x_data((size_t) width);
                for (float & v : x_data) v = dist(rng);

                std::vector<float> signs_data((size_t) width);
                for (int64_t i = 0; i < width; ++i) {
                    signs_data[i] = ((rng() & 1u) ? -1.0f : 1.0f);
                }

                std::vector<float> w_f32((size_t) width * n_out);
                for (float & v : w_f32) {
                    const uint32_t r = rng() % 3u;
                    v = (r == 0u) ? -0.5f : (r == 1u ? 0.0f : 0.5f);
                }
                std::vector<uint8_t> w_quant(ggml_row_size(wtype, width) * n_out);
                ggml_quantize_chunk(wtype, w_f32.data(), w_quant.data(), 0, n_out, width, nullptr);

                auto run_graph = [&](bool post_signs, bool multi_consumer) -> std::vector<float> {
                    ggml_init_params params = { 64 * 1024 * 1024, nullptr, true };
                    ggml_context * ctx = ggml_init(params);
                    ggml_tensor * rot   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, bs, bs);
                    ggml_tensor * signs = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
                    ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1);
                    ggml_tensor * w0    = ggml_new_tensor_2d(ctx, wtype, width, n_out);
                    ggml_tensor * w1    = multi_consumer ? ggml_new_tensor_2d(ctx, wtype, width, n_out) : nullptr;

                    ggml_tensor * cur = x;
                    if (grouped_perm) {
                        cur = ggml_reshape_4d(ctx, cur, 128, 16, 2, 1);
                        cur = ggml_permute(ctx, cur, 0, 2, 1, 3);
                        cur = ggml_cont(ctx, cur);
                        cur = ggml_reshape_2d(ctx, cur, width, 1);
                    }
                    if (!post_signs) {
                        cur = ggml_mul(ctx, cur, signs);
                    }
                    cur = ggml_reshape_2d(ctx, cur, bs, width / bs);
                    cur = ggml_mul_mat(ctx, rot, cur);
                    ggml_mul_mat_set_hint(cur, GGML_HINT_SRC0_IS_HADAMARD);
                    cur = ggml_reshape_2d(ctx, cur, width, 1);
                    if (post_signs) {
                        cur = ggml_mul(ctx, cur, signs);
                    }

                    ggml_tensor * y0 = ggml_mul_mat(ctx, w0, cur);
                    ggml_tensor * out = y0;
                    if (multi_consumer) {
                        ggml_tensor * y1 = ggml_mul_mat(ctx, w1, cur);
                        out = ggml_add(ctx, y0, y1);
                    }
                    ggml_set_output(out);

                    ggml_cgraph * gf = ggml_new_graph(ctx);
                    ggml_build_forward_expand(gf, out);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

                    if (signs->buffer) {
                        ggml_backend_buffer_set_usage(signs->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    }

                    std::vector<float> rot_zero((size_t) bs * bs, 0.0f);
                    ggml_backend_tensor_set(rot, rot_zero.data(), 0, rot_zero.size() * sizeof(float));
                    ggml_backend_tensor_set(signs, signs_data.data(), 0, signs_data.size() * sizeof(float));
                    ggml_backend_tensor_set(x, x_data.data(), 0, x_data.size() * sizeof(float));
                    ggml_backend_tensor_set(w0, w_quant.data(), 0, w_quant.size());
                    if (w1) {
                        ggml_backend_tensor_set(w1, w_quant.data(), 0, w_quant.size());
                    }

                    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                        fprintf(stderr, "FAIL fused hdmd->q8 compute\n");
                        exit(1);
                    }

                    std::vector<float> res((size_t) n_out);
                    ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));

                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                    return res;
                };

                // Compute exact C++ reference (permute -> signs -> fwht -> quantize_row_q8_0 -> vec_dot)
                std::vector<float> x_perm = x_data;
                if (grouped_perm) {
                    for (int ik = 0; ik < 16; ++ik) {
                        for (int ir = 0; ir < 2; ++ir) {
                            const int h_out = ik * 2 + ir;
                            const int h_src = ik + 16 * ir;
                            memcpy(x_perm.data() + h_out * 128, x_data.data() + h_src * 128, 128 * sizeof(float));
                        }
                    }
                }
                for (int64_t i = 0; i < width; ++i) x_perm[i] *= signs_data[i];
                std::vector<float> x_rot((size_t) width);
                for (int64_t b = 0; b < width / bs; ++b) {
                    ref_fwht(x_perm.data() + b * bs, x_rot.data() + b * bs, (int) bs);
                }
                const auto * traits = ggml_get_type_traits_cpu(wtype);
                const auto * q8_traits = ggml_get_type_traits_cpu(traits->vec_dot_type);
                std::vector<uint8_t> x_q8(ggml_row_size(traits->vec_dot_type, width));
                q8_traits->from_float(x_rot.data(), x_q8.data(), width);
                std::vector<float> ref((size_t) n_out);
                const size_t w_row_bytes = ggml_row_size(wtype, width);
                for (int64_t r = 0; r < n_out; ++r) {
                    traits->vec_dot((int) width, &ref[r], 0, w_quant.data() + r * w_row_bytes, 0, x_q8.data(), 0, 1);
                }

                std::vector<float> got1 = run_graph(false, false);
                std::vector<float> got2 = run_graph(false, true);
                std::vector<float> ref2 = ref;
                for (float & v : ref2) v *= 2.0f;

                char label[96];
                const float tol1 = (wtype == GGML_TYPE_Q2_0) ? 1.5e-2f : 5e-3f;
                const float tol2 = (wtype == GGML_TYPE_Q2_0) ? 3.0e-2f : 1e-2f;
                snprintf(label, sizeof(label), "fused_hdmd_q8_%s_t%d_p%d_1x", ggml_type_name(wtype), nth, grouped_perm ? 1 : 0);
                check_close(label, got1, ref, tol1);
                snprintf(label, sizeof(label), "fused_hdmd_q8_%s_t%d_p%d_2x", ggml_type_name(wtype), nth, grouped_perm ? 1 : 0);
                check_close(label, got2, ref2, tol2);
            }
        }

        // Also test RMS_NORM*w -> MUL(signs) -> FWHT-512 -> CPU_REPACK Q8_0 (single + multi-consumer)
        if (ggml_backend_buffer_type_t repack_buft = get_cpu_repack_buft()) {
            const int64_t width = 2048;
            const int64_t n_out = 256;
            const int64_t bs    = 512;

            std::vector<float> x_data((size_t) width), nw_data((size_t) width), signs_data((size_t) width);
            for (float & v : x_data) v = dist(rng);
            for (float & v : nw_data) v = 0.5f + 0.5f * dist(rng);
            for (float & v : signs_data) v = (rng() & 1u) ? -1.0f : 1.0f;

            std::vector<float> w_f32((size_t) width * n_out);
            for (float & v : w_f32) v = 0.25f * dist(rng);
            std::vector<uint8_t> w_quant(ggml_row_size(GGML_TYPE_Q8_0, width) * n_out);
            ggml_quantize_chunk(GGML_TYPE_Q8_0, w_f32.data(), w_quant.data(), 0, n_out, width, nullptr);

            ggml_init_params wparams = { 4 * 1024 * 1024, nullptr, true };
            ggml_context * wctx = ggml_init(wparams);
            ggml_tensor * w0 = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, width, n_out);
            ggml_tensor * w1 = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, width, n_out);
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, repack_buft);
            ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_tensor_set(w0, w_quant.data(), 0, w_quant.size());
            ggml_backend_tensor_set(w1, w_quant.data(), 0, w_quant.size());

            ggml_init_params params = { 64 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(params);
            ggml_tensor * rot   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, bs, bs);
            ggml_tensor * signs = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
            ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1);
            ggml_tensor * nw    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);

            ggml_tensor * cur = ggml_rms_norm(ctx, x, 1e-6f);
            cur = ggml_mul(ctx, cur, nw);
            cur = ggml_mul(ctx, cur, signs);
            cur = ggml_reshape_2d(ctx, cur, bs, width / bs);
            cur = ggml_mul_mat(ctx, rot, cur);
            ggml_mul_mat_set_hint(cur, GGML_HINT_SRC0_IS_HADAMARD);
            cur = ggml_reshape_2d(ctx, cur, width, 1);
            ggml_tensor * y0  = ggml_mul_mat(ctx, w0, cur);
            ggml_tensor * y1  = ggml_mul_mat(ctx, w1, cur);
            ggml_tensor * out = ggml_add(ctx, y0, y1);
            ggml_set_output(out);

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

            std::vector<float> rot_zero((size_t) bs * bs, 0.0f);
            ggml_backend_tensor_set(rot, rot_zero.data(), 0, rot_zero.size() * sizeof(float));
            ggml_backend_tensor_set(signs, signs_data.data(), 0, signs_data.size() * sizeof(float));
            ggml_backend_tensor_set(x, x_data.data(), 0, x_data.size() * sizeof(float));
            ggml_backend_tensor_set(nw, nw_data.data(), 0, nw_data.size() * sizeof(float));

            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "FAIL cpu_repack hdmd->q8 compute\n");
                exit(1);
            }

            std::vector<float> got((size_t) n_out);
            ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));

            double ss = 0.0;
            for (float v : x_data) ss += (double) v * (double) v;
            const float rms_s = 1.0f / sqrtf((float)(ss / width) + 1e-6f);
            std::vector<float> x_norm((size_t) width);
            for (int64_t i = 0; i < width; ++i) x_norm[i] = x_data[i] * rms_s * nw_data[i] * signs_data[i];
            std::vector<float> x_rot((size_t) width);
            for (int64_t b = 0; b < width / bs; ++b) ref_fwht(x_norm.data() + b * bs, x_rot.data() + b * bs, (int) bs);

            const auto * traits = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
            std::vector<uint8_t> x_q8(ggml_row_size(GGML_TYPE_Q8_0, width));
            traits->from_float(x_rot.data(), x_q8.data(), width);
            std::vector<float> ref((size_t) n_out);
            const size_t w_row_bytes = ggml_row_size(GGML_TYPE_Q8_0, width);
            for (int64_t r = 0; r < n_out; ++r) {
                float d = 0.0f;
                traits->vec_dot((int) width, &d, 0, w_quant.data() + r * w_row_bytes, 0, x_q8.data(), 0, 1);
                ref[r] = d * 2.0f;
            }
            char label[64];
            snprintf(label, sizeof(label), "norm_hdmd_repack_q8_0_t%d_2x", nth);
            check_close(label, got, ref, 5e-3f);

            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            ggml_backend_buffer_free(wbuf);
            ggml_free(wctx);
        }
    }

    ggml_backend_cpu_set_n_threads(backend, 4);

    // Also test inverse embedding path: FWHT -> MUL(signs)
    {
        const int64_t width = 2048;
        const int64_t bs    = 512;
        std::vector<float> x_data((size_t) width), signs_data((size_t) width);
        for (float & v : x_data) v = dist(rng);
        for (float & v : signs_data) v = (rng() & 1u) ? -1.0f : 1.0f;

        ggml_init_params params = { 32 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * rot   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, bs, bs);
        ggml_tensor * signs = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
        ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, bs, width / bs);
        ggml_tensor * f     = ggml_mul_mat(ctx, rot, x);
        ggml_mul_mat_set_hint(f, GGML_HINT_SRC0_IS_HADAMARD);
        f = ggml_reshape_2d(ctx, f, width, 1);
        ggml_tensor * out   = ggml_mul(ctx, f, signs);
        ggml_set_output(out);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

        std::vector<float> rot_zero((size_t) bs * bs, 0.0f);
        ggml_backend_tensor_set(rot, rot_zero.data(), 0, rot_zero.size() * sizeof(float));
        ggml_backend_tensor_set(signs, signs_data.data(), 0, signs_data.size() * sizeof(float));
        ggml_backend_tensor_set(x, x_data.data(), 0, x_data.size() * sizeof(float));
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "FAIL inverse fwht+signs compute\n");
            exit(1);
        }
        std::vector<float> got((size_t) width), ref((size_t) width);
        ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
        for (int64_t b = 0; b < width / bs; ++b) {
            ref_fwht(x_data.data() + b * bs, ref.data() + b * bs, (int) bs);
        }
        for (int64_t i = 0; i < width; ++i) ref[i] *= signs_data[i];
        check_close("fused_inv_fwht_post_signs", got, ref, 1e-4f);

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
}

static void ref_gdn(
        int S_v, int H_k, int H_v, int T, int B,
        const std::vector<float> & q,
        const std::vector<float> & k,
        const std::vector<float> & v,
        const std::vector<float> & raw_alpha,
        const std::vector<float> & raw_beta,
        const std::vector<float> & dt_bias,
        const std::vector<float> & ssm_a,
        const std::vector<float> & s0,
        const std::vector<int32_t> & rows,
        std::vector<float> & out_attn,
        std::vector<float> & out_state) {
    const float scale = 1.0f / sqrtf((float) S_v);
    out_attn.resize((size_t) S_v * H_v * T * B);
    out_state.resize((size_t) S_v * S_v * H_v * B);

    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H_v; ++h) {
            const int hk = h % H_k;
            const int row = rows.empty() ? b : rows[b];
            std::vector<float> s((size_t) S_v * S_v);
            memcpy(s.data(), s0.data() + ((size_t) row * H_v + h) * S_v * S_v, (size_t) S_v * S_v * sizeof(float));

            for (int t = 0; t < T; ++t) {
                const float * q_d = q.data() + (((size_t) b * T + t) * H_k + hk) * S_v;
                const float * k_d = k.data() + (((size_t) b * T + t) * H_k + hk) * S_v;
                const float * v_d = v.data() + (((size_t) b * T + t) * H_v + h) * S_v;
                const float ra = raw_alpha[((size_t) b * T + t) * H_v + h];
                const float rb = raw_beta[((size_t) b * T + t) * H_v + h];
                const float beta_val = 1.0f / (1.0f + expf(-rb));
                const float ab = ra + dt_bias[h];
                const float sp = ab > 20.0f ? ab : log1pf(expf(ab));
                const float g_exp = expf(sp * ssm_a[h]);

                for (float & x : s) x *= g_exp;
                std::vector<float> delta((size_t) S_v);
                for (int j = 0; j < S_v; ++j) {
                    double sum = 0.0;
                    for (int i = 0; i < S_v; ++i) sum += (double) s[(size_t) j * S_v + i] * (double) k_d[i];
                    delta[j] = (v_d[j] - (float) sum) * beta_val;
                }
                for (int j = 0; j < S_v; ++j) {
                    for (int i = 0; i < S_v; ++i) s[(size_t) j * S_v + i] += delta[j] * k_d[i];
                }
                float * dst_a = out_attn.data() + (((size_t) b * T + t) * H_v + h) * S_v;
                for (int j = 0; j < S_v; ++j) {
                    double sum = 0.0;
                    for (int i = 0; i < S_v; ++i) sum += (double) s[(size_t) j * S_v + i] * (double) q_d[i];
                    dst_a[j] = (float) sum * scale;
                }
            }
            memcpy(out_state.data() + ((size_t) b * H_v + h) * S_v * S_v, s.data(), (size_t) S_v * S_v * sizeof(float));
        }
    }
}

static void test_gdn_variants(ggml_backend_t backend) {
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);

    struct cfg { int S_v, H_k, H_v, T, B; bool rows, inplace; };
    const cfg cases[] = {
        { 128, 16, 16, 1, 1, false, true  }, // Bonsai 2 2B decode in-place
        { 128, 16, 32, 1, 1, false, true  }, // Bonsai 2 4B decode in-place
        { 128, 16, 32, 7, 2, true,  false }, // Bonsai 2 4B prefill rows-mode
        { 128, 16, 32, 5, 2, true,  true  }, // Bonsai 2 4B prefill rows + inplace
    };

    for (const auto & c : cases) {
        const int n_cells = c.rows ? 4 : c.B;
        std::vector<float> q((size_t) c.S_v * c.H_k * c.T * c.B);
        std::vector<float> k((size_t) c.S_v * c.H_k * c.T * c.B);
        std::vector<float> v((size_t) c.S_v * c.H_v * c.T * c.B);
        std::vector<float> ra((size_t) c.H_v * c.T * c.B);
        std::vector<float> rb((size_t) c.H_v * c.T * c.B);
        std::vector<float> dt((size_t) c.H_v);
        std::vector<float> a((size_t) c.H_v);
        std::vector<float> s0((size_t) c.S_v * c.S_v * c.H_v * n_cells);
        for (float & x : q)  x = dist(rng);
        for (float & x : k)  x = dist(rng);
        for (float & x : v)  x = dist(rng);
        for (float & x : ra) x = dist(rng);
        for (float & x : rb) x = dist(rng);
        for (float & x : dt) x = dist(rng);
        for (float & x : a)  x = -0.2f - fabsf(dist(rng));
        for (float & x : s0) x = dist(rng);

        std::vector<int32_t> rows;
        if (c.rows) {
            rows = { 3, 1 };
        }

        std::vector<float> ref_attn, ref_state;
        ref_gdn(c.S_v, c.H_k, c.H_v, c.T, c.B, q, k, v, ra, rb, dt, a, s0, rows, ref_attn, ref_state);

        ggml_init_params params = { 64 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * tq  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.H_k, c.T, c.B);
        ggml_tensor * tk  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.H_k, c.T, c.B);
        ggml_tensor * tv  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.H_v, c.T, c.B);
        ggml_tensor * tg  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, c.H_v, c.T, c.B);
        ggml_tensor * tb  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, c.H_v, c.T, c.B);
        ggml_tensor * ts  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.S_v, c.H_v, n_cells);
        ggml_tensor * tdt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.H_v);
        ggml_tensor * ta  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.H_v);
        ggml_tensor * tr  = c.rows ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, c.B) : nullptr;

        ggml_tensor * res = ggml_gated_delta_net_rows(ctx, tq, tk, tv, tg, tb, ts, tr, c.inplace);
        ggml_gated_delta_net_set_raw_gates(res, tdt, ta);
        ggml_set_output(res);
        if (c.inplace) {
            ggml_set_output(ts);
        }

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, res);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

        ggml_backend_tensor_set(tq, q.data(), 0, q.size() * sizeof(float));
        ggml_backend_tensor_set(tk, k.data(), 0, k.size() * sizeof(float));
        ggml_backend_tensor_set(tv, v.data(), 0, v.size() * sizeof(float));
        ggml_backend_tensor_set(tg, ra.data(), 0, ra.size() * sizeof(float));
        ggml_backend_tensor_set(tb, rb.data(), 0, rb.size() * sizeof(float));
        ggml_backend_tensor_set(ts, s0.data(), 0, s0.size() * sizeof(float));
        ggml_backend_tensor_set(tdt, dt.data(), 0, dt.size() * sizeof(float));
        ggml_backend_tensor_set(ta, a.data(), 0, a.size() * sizeof(float));
        if (tr) {
            ggml_backend_tensor_set(tr, rows.data(), 0, rows.size() * sizeof(int32_t));
        }

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "FAIL gdn compute\n");
            exit(1);
        }

        std::vector<float> got_full((size_t) ggml_nelements(res));
        ggml_backend_tensor_get(res, got_full.data(), 0, got_full.size() * sizeof(float));
        std::vector<float> got_attn(got_full.begin(), got_full.begin() + (ptrdiff_t) ref_attn.size());
        std::vector<float> got_state(ref_state.size());
        if (c.inplace) {
            std::vector<float> full_s(s0.size());
            ggml_backend_tensor_get(ts, full_s.data(), 0, full_s.size() * sizeof(float));
            for (int b = 0; b < c.B; ++b) {
                const int row = c.rows ? rows[b] : b;
                const size_t sz = (size_t) c.S_v * c.S_v * c.H_v;
                memcpy(got_state.data() + (size_t) b * sz, full_s.data() + (size_t) row * sz, sz * sizeof(float));
            }
        } else {
            memcpy(got_state.data(), got_full.data() + ref_attn.size(), ref_state.size() * sizeof(float));
        }

        char label[64];
        snprintf(label, sizeof(label), "gdn_attn_H%d_T%d_B%d_r%d_ip%d", c.H_v, c.T, c.B, c.rows ? 1 : 0, c.inplace ? 1 : 0);
        check_close(label, got_attn, ref_attn, 2e-4f);
        snprintf(label, sizeof(label), "gdn_state_H%d_T%d_B%d_r%d_ip%d", c.H_v, c.T, c.B, c.rows ? 1 : 0, c.inplace ? 1 : 0);
        check_close(label, got_state, ref_state, 2e-4f);

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
}

static void test_vectorized_auxiliary_ops(ggml_backend_t backend) {
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    const int n = 2051; // non-multiple of 8 to test tail
    const int nr = 3;
    std::vector<float> x((size_t) n * nr), w((size_t) n), g((size_t) n * nr);
    for (float & v : x) v = dist(rng);
    for (float & v : w) v = dist(rng);
    for (float & v : g) v = dist(rng);

    ggml_init_params params = { 32 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, nr);
    ggml_tensor * tw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor * tg = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, nr);

    ggml_tensor * t_rms    = ggml_rms_norm(ctx, tx, 1e-6f);
    ggml_tensor * t_rmsmul = ggml_mul(ctx, t_rms, tw);
    ggml_tensor * t_swiglu = ggml_swiglu_split(ctx, tg, t_rmsmul);
    ggml_tensor * t_l2     = ggml_l2_norm(ctx, tx, 1e-6f);
    ggml_tensor * t_add    = ggml_add(ctx, tx, tg);
    ggml_set_output(t_swiglu);
    ggml_set_output(t_l2);
    ggml_set_output(t_add);

    // ssm_conv nc=4, ir=6144
    const int64_t conv_ch = 6144;
    ggml_tensor * tcs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, conv_ch);
    ggml_tensor * tcc = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, conv_ch);
    ggml_tensor * t_conv = ggml_ssm_conv(ctx, tcs, tcc);
    ggml_set_output(t_conv);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t_swiglu);
    ggml_build_forward_expand(gf, t_l2);
    ggml_build_forward_expand(gf, t_add);
    ggml_build_forward_expand(gf, t_conv);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::vector<float> cs((size_t) 4 * conv_ch), cc((size_t) 4 * conv_ch);
    for (float & v : cs) v = dist(rng);
    for (float & v : cc) v = dist(rng);

    ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_tensor_set(tw, w.data(), 0, w.size() * sizeof(float));
    ggml_backend_tensor_set(tg, g.data(), 0, g.size() * sizeof(float));
    ggml_backend_tensor_set(tcs, cs.data(), 0, cs.size() * sizeof(float));
    ggml_backend_tensor_set(tcc, cc.data(), 0, cc.size() * sizeof(float));

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL aux ops compute\n");
        exit(1);
    }

    std::vector<float> got_sw((size_t) n * nr), got_l2((size_t) n * nr), got_add((size_t) n * nr), got_conv((size_t) conv_ch);
    ggml_backend_tensor_get(t_swiglu, got_sw.data(), 0, got_sw.size() * sizeof(float));
    ggml_backend_tensor_get(t_l2, got_l2.data(), 0, got_l2.size() * sizeof(float));
    ggml_backend_tensor_get(t_add, got_add.data(), 0, got_add.size() * sizeof(float));
    ggml_backend_tensor_get(t_conv, got_conv.data(), 0, got_conv.size() * sizeof(float));

    std::vector<float> ref_sw((size_t) n * nr), ref_l2((size_t) n * nr), ref_add((size_t) n * nr), ref_conv((size_t) conv_ch);
    for (int r = 0; r < nr; ++r) {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) {
            const float v = x[(size_t) r * n + i];
            ss += (double) v * (double) v;
        }
        const float rms_s = 1.0f / sqrtf((float)(ss / n) + 1e-6f);
        const float l2_s  = 1.0f / fmaxf(sqrtf((float) ss), 1e-6f);
        for (int i = 0; i < n; ++i) {
            const float xv = x[(size_t) r * n + i];
            const float gv = g[(size_t) r * n + i];
            const float norm_mul = xv * rms_s * w[i];
            const float silu_g = gv / (1.0f + expf(-gv));
            ref_sw[(size_t) r * n + i]  = silu_g * norm_mul;
            ref_l2[(size_t) r * n + i]  = xv * l2_s;
            ref_add[(size_t) r * n + i] = xv + gv;
        }
    }
    for (int64_t ch = 0; ch < conv_ch; ++ch) {
        float acc = 0.0f;
        for (int k = 0; k < 4; ++k) acc += cs[(size_t) ch * 4 + k] * cc[(size_t) ch * 4 + k];
        ref_conv[(size_t) ch] = acc;
    }

    check_close("rms_norm_mul_swiglu_split", got_sw, ref_sw, 1e-4f);
    check_close("l2_norm_f32", got_l2, ref_l2, 1e-4f);
    check_close("add_f32", got_add, ref_add, 1e-6f);
    check_close("ssm_conv_nc4_f32", got_conv, ref_conv, 1e-4f);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void set_env_local(const char * key, const char * val) {
#if defined(_WIN32)
    _putenv_s(key, val ? val : "");
#else
    if (val) {
        setenv(key, val, 1);
    } else {
        unsetenv(key);
    }
#endif
}

static void test_unfused_hdmd_q8_parity_and_barriers(ggml_backend_t backend) {
    // Regression test for P0-D.1:
    // Verify BEEHIVE_FUSED_HDMD_Q8=0 (unfused Q8_0 cache / F32 FWHT output) matches
    // BEEHIVE_FUSED_HDMD_Q8=1 and scalar reference across:
    //  1) GLU(swiglu_split, width=9216) -> MUL(signs) -> FWHT-512 -> MUL_MAT(Q8_0) (Bonsai-2 4B ffn_down)
    //  2) width=2560 (5 blocks) multi-consumer RMS_NORM*w -> MUL(signs) -> FWHT-512 -> 2x MUL_MAT(Q8_0)
    std::mt19937 rng(20261207);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    const ggml_backend_buffer_type_t repack_buft = get_cpu_repack_buft();
    const int64_t bs = 512;
    const int64_t n_out = 128;

    for (const int64_t width : { (int64_t) 2560, (int64_t) 9216 }) {
        const bool use_glu = (width == 9216);
        std::vector<float> x_data((size_t) width), g_data((size_t) width), nw_data((size_t) width), signs_data((size_t) width);
        for (float & v : x_data) v = dist(rng);
        for (float & v : g_data) v = dist(rng);
        for (float & v : nw_data) v = 0.5f + 0.25f * dist(rng);
        for (float & v : signs_data) v = (rng() & 1u) ? -1.0f : 1.0f;

        std::vector<float> w_f32((size_t) width * n_out);
        for (float & v : w_f32) v = 0.2f * dist(rng);
        std::vector<uint8_t> w_quant(ggml_row_size(GGML_TYPE_Q8_0, width) * n_out);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, w_f32.data(), w_quant.data(), 0, n_out, width, nullptr);

        // Scalar reference
        std::vector<float> pre_rot((size_t) width);
        if (use_glu) {
            for (int64_t i = 0; i < width; ++i) {
                const float gv = g_data[i];
                const float silu_g = gv / (1.0f + expf(-gv));
                pre_rot[i] = silu_g * x_data[i] * signs_data[i];
            }
        } else {
            double ss = 0.0;
            for (float v : x_data) ss += (double) v * (double) v;
            const float rms_s = 1.0f / sqrtf((float) (ss / (double) width) + 1e-6f);
            for (int64_t i = 0; i < width; ++i) {
                pre_rot[i] = x_data[i] * rms_s * nw_data[i] * signs_data[i];
            }
        }
        std::vector<float> x_rot((size_t) width);
        for (int64_t b = 0; b < width / bs; ++b) {
            ref_fwht(pre_rot.data() + b * bs, x_rot.data() + b * bs, (int) bs);
        }
        const auto * traits = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
        std::vector<uint8_t> x_q8(ggml_row_size(GGML_TYPE_Q8_0, width));
        traits->from_float(x_rot.data(), x_q8.data(), width);
        std::vector<float> ref((size_t) n_out);
        const size_t w_row_bytes = ggml_row_size(GGML_TYPE_Q8_0, width);
        for (int64_t r = 0; r < n_out; ++r) {
            float d = 0.0f;
            traits->vec_dot((int) width, &d, 0, w_quant.data() + r * w_row_bytes, 0, x_q8.data(), 0, 1);
            ref[r] = use_glu ? d : (d * 2.0f);
        }

        ggml_init_params wparams = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * wctx = ggml_init(wparams);
        ggml_tensor * w0 = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, width, n_out);
        ggml_tensor * w1 = use_glu ? nullptr : ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, width, n_out);
        ggml_backend_buffer_t wbuf = repack_buft
            ? ggml_backend_alloc_ctx_tensors_from_buft(wctx, repack_buft)
            : ggml_backend_alloc_ctx_tensors(wctx, backend);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(w0, w_quant.data(), 0, w_quant.size());
        if (w1) ggml_backend_tensor_set(w1, w_quant.data(), 0, w_quant.size());

        for (int nth : { 1, 4, 8 }) {
            ggml_backend_cpu_set_n_threads(backend, nth);
            std::vector<float> prev_got;
            for (int fused_flag : { 1, 0 }) {
                set_env_local("BEEHIVE_FUSED_HDMD_Q8", fused_flag ? "1" : "0");

                ggml_init_params params = { 64 * 1024 * 1024, nullptr, true };
                ggml_context * ctx = ggml_init(params);
                ggml_tensor * rot   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, bs, bs);
                ggml_tensor * signs = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
                ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1);
                ggml_tensor * g     = use_glu ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1) : nullptr;
                ggml_tensor * nw    = use_glu ? nullptr : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);

                ggml_tensor * cur = nullptr;
                if (use_glu) {
                    cur = ggml_swiglu_split(ctx, g, x);
                } else {
                    cur = ggml_rms_norm(ctx, x, 1e-6f);
                    cur = ggml_mul(ctx, cur, nw);
                }
                cur = ggml_mul(ctx, cur, signs);
                cur = ggml_reshape_2d(ctx, cur, bs, width / bs);
                cur = ggml_mul_mat(ctx, rot, cur);
                ggml_mul_mat_set_hint(cur, GGML_HINT_SRC0_IS_HADAMARD);
                cur = ggml_reshape_2d(ctx, cur, width, 1);

                ggml_tensor * out = ggml_mul_mat(ctx, w0, cur);
                if (!use_glu) {
                    ggml_tensor * y1 = ggml_mul_mat(ctx, w1, cur);
                    out = ggml_add(ctx, out, y1);
                }
                ggml_set_output(out);

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

                std::vector<float> rot_zero((size_t) bs * bs, 0.0f);
                ggml_backend_tensor_set(rot, rot_zero.data(), 0, rot_zero.size() * sizeof(float));
                ggml_backend_tensor_set(signs, signs_data.data(), 0, signs_data.size() * sizeof(float));
                ggml_backend_tensor_set(x, x_data.data(), 0, x_data.size() * sizeof(float));
                if (g) ggml_backend_tensor_set(g, g_data.data(), 0, g_data.size() * sizeof(float));
                if (nw) ggml_backend_tensor_set(nw, nw_data.data(), 0, nw_data.size() * sizeof(float));

                std::vector<float> got((size_t) n_out);
                for (int rep = 0; rep < 4; ++rep) {
                    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                        fprintf(stderr, "FAIL unfused_hdmd compute\n");
                        exit(1);
                    }
                    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
                    char label[64];
                    snprintf(label, sizeof(label), "hdmd_q8_%d_w%lld_t%d_r%d", fused_flag, (long long) width, nth, rep);
                    check_close(label, got, ref, 2e-2f);
                    if (fused_flag == 1 && rep == 0) {
                        prev_got = got;
                    } else if (fused_flag == 0) {
                        snprintf(label, sizeof(label), "hdmd_q8_1vs0_w%lld_t%d_r%d", (long long) width, nth, rep);
                        check_close(label, got, prev_got, 2e-2f);
                    }
                }

                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            }
        }

        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }

    set_env_local("BEEHIVE_FUSED_HDMD_Q8", "1");
    ggml_backend_cpu_set_n_threads(backend, 4);
}

int main() {
    ggml_backend_t backend = init_cpu_backend();
    test_fwht_sizes(backend);
    test_fused_sign_perm_fwht_q8(backend);
    test_unfused_hdmd_q8_parity_and_barriers(backend);
    test_gdn_variants(backend);
    test_vectorized_auxiliary_ops(backend);
    ggml_backend_free(backend);
    printf("ALL test-hadamard-gdn CHECKS PASSED\n");
    return 0;
}
