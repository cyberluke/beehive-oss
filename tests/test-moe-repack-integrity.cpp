#include "llama.h"
#include "test-model-load-mode.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static void check(bool ok, const char * msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

static ggml_backend_buffer_type_t find_cpu_repack_buft() {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        return nullptr;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(cpu_dev);
    auto get_extra_bufts = reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts"));
    if (!get_extra_bufts) {
        return nullptr;
    }
    ggml_backend_buffer_type_t * bufts = get_extra_bufts(cpu_dev);
    while (bufts && *bufts) {
        const char * name = ggml_backend_buft_name(*bufts);
        if (name && std::strcmp(name, "CPU_REPACK") == 0) {
            return *bufts;
        }
        ++bufts;
    }
    return nullptr;
}

static ggml_backend_dev_t find_first_gpu_dev() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto t = ggml_backend_dev_type(dev);
        if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            return dev;
        }
    }
    return nullptr;
}

static void fill_deterministic_f32(std::vector<float> & dst, float scale, uint32_t seed) {
    for (size_t i = 0; i < dst.size(); ++i) {
        const float x = std::sin(float(i + seed) * 0.37f) + 0.5f * std::cos(float(i * 3 + seed) * 0.13f);
        dst[i] = scale * x;
    }
}

// 1. Verify rank-3 CPU_REPACK to_native roundtrip and MUL_MAT_ID parity against native CPU.
static void test_rank3_repack_roundtrip_and_mul_mat_id(ggml_backend_buffer_type_t repack_buft) {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    check(cpu_dev != nullptr, "CPU backend device missing");
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_dev_buffer_type(cpu_dev);
    ggml_backend_t cpu_backend = ggml_backend_dev_init(cpu_dev, nullptr);
    check(cpu_backend != nullptr, "CPU backend init failed");
    ggml_backend_cpu_set_n_threads(cpu_backend, 2);

    const int64_t ne0 = 256; // k (1 Q4_K superblock, 8 Q8_0 blocks)
    const int64_t ne1 = 8;   // n per expert (multiple of 4 & 8)
    const int64_t ne2 = 4;   // n_expert
    const int64_t n_expert_used = 2;
    const int64_t n_tokens = 3;

    for (ggml_type wtype : { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 }) {
        ggml_init_params p_repack = { ggml_tensor_overhead() * 16, nullptr, true };
        ggml_init_params p_native = { ggml_tensor_overhead() * 16, nullptr, true };
        ggml_context * ctx_repack = ggml_init(p_repack);
        ggml_context * ctx_native = ggml_init(p_native);

        ggml_tensor * w_repack = ggml_new_tensor_3d(ctx_repack, wtype, ne0, ne1, ne2);
        ggml_tensor * w_native = ggml_new_tensor_3d(ctx_native, wtype, ne0, ne1, ne2);
        ggml_set_name(w_repack, "w_repack");
        ggml_set_name(w_native, "w_native");

        ggml_backend_buffer_ptr buf_repack(ggml_backend_buft_alloc_buffer(repack_buft, ggml_backend_buft_get_alloc_size(repack_buft, w_repack)));
        ggml_backend_buffer_ptr buf_native(ggml_backend_buft_alloc_buffer(cpu_buft, ggml_backend_buft_get_alloc_size(cpu_buft, w_native)));
        check(buf_repack != nullptr && buf_native != nullptr, "failed to allocate rank-3 buffers");
        check(ggml_backend_tensor_alloc(buf_repack.get(), w_repack, ggml_backend_buffer_get_base(buf_repack.get())) == GGML_STATUS_SUCCESS,
              "alloc w_repack failed");
        check(ggml_backend_tensor_alloc(buf_native.get(), w_native, ggml_backend_buffer_get_base(buf_native.get())) == GGML_STATUS_SUCCESS,
              "alloc w_native failed");

        const size_t nbytes = ggml_nbytes(w_native);
        std::vector<float> f_weights(size_t(ne0 * ne1 * ne2));
        fill_deterministic_f32(f_weights, 0.25f, wtype == GGML_TYPE_Q4_K ? 11u : 73u);
        std::vector<uint8_t> canonical(nbytes);
        const size_t qbytes = ggml_quantize_chunk(wtype, f_weights.data(), canonical.data(), 0, ne1 * ne2, ne0, nullptr);
        check(qbytes == nbytes, "quantize_chunk size mismatch");

        ggml_backend_tensor_set(w_repack, canonical.data(), 0, nbytes);
        ggml_backend_tensor_set(w_native, canonical.data(), 0, nbytes);

        check(std::strcmp(ggml_backend_buffer_name(w_repack->buffer), "CPU_REPACK") == 0,
              "expected CPU_REPACK buffer name");
        if (w_repack->extra != nullptr) {
            // Repacked storage must NOT be assumed canonical GGUF bytes.
            check(std::memcmp(w_repack->data, canonical.data(), nbytes) != 0,
                  "expected CPU_REPACK rank-3 storage to differ from canonical GGUF bytes");

            std::vector<uint8_t> roundtrip(nbytes, 0);
            ggml_backend_tensor_get(w_repack, roundtrip.data(), 0, nbytes);
            check(std::memcmp(roundtrip.data(), canonical.data(), nbytes) == 0,
                  "CPU_REPACK rank-3 to_native roundtrip mismatch");
        }

        // Compute MUL_MAT_ID with both w_repack and w_native on CPU.
        auto eval_mul_mat_id = [&](ggml_tensor * w) -> std::vector<float> {
            ggml_init_params gp = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * a = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, ne0, n_expert_used, n_tokens);
            ggml_tensor * ids = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, n_expert_used, n_tokens);
            ggml_tensor * out = ggml_mul_mat_id(gctx, w, a, ids);

            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, out);

            ggml_backend_buffer_ptr gbuf(ggml_backend_alloc_ctx_tensors(gctx, cpu_backend));
            check(gbuf != nullptr, "MUL_MAT_ID compute buffer alloc failed");

            std::vector<float> a_vals(size_t(ne0 * n_expert_used * n_tokens));
            fill_deterministic_f32(a_vals, 0.5f, 29u);
            const int32_t ids_vals[] = { 0, 2, 1, 3, 2, 0 };
            ggml_backend_tensor_set(a, a_vals.data(), 0, a_vals.size() * sizeof(float));
            ggml_backend_tensor_set(ids, ids_vals, 0, sizeof(ids_vals));

            check(ggml_backend_graph_compute(cpu_backend, gf) == GGML_STATUS_SUCCESS,
                  "CPU MUL_MAT_ID compute failed");

            std::vector<float> out_vals(size_t(ne1 * n_expert_used * n_tokens));
            ggml_backend_tensor_get(out, out_vals.data(), 0, out_vals.size() * sizeof(float));
            ggml_free(gctx);
            return out_vals;
        };

        const auto out_repack = eval_mul_mat_id(w_repack);
        const auto out_native = eval_mul_mat_id(w_native);
        float max_diff = 0.0f;
        for (size_t i = 0; i < out_repack.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(out_repack[i] - out_native[i]));
        }
        check(max_diff <= 1e-4f, "CPU_REPACK vs native CPU MUL_MAT_ID parity failed");
        std::printf("rank-3 %s CPU_REPACK roundtrip + MUL_MAT_ID parity OK (repacked=%d, max_diff=%.3e)\n",
                    ggml_type_name(wtype), w_repack->extra != nullptr ? 1 : 0, max_diff);

        ggml_free(ctx_repack);
        ggml_free(ctx_native);
    }

    ggml_backend_free(cpu_backend);
}

// 2. Build a minimal synthetic qwen2moe GGUF with both 2D Q4_K weights (shared expert + attn)
//    and rank-3 Q4_K MoE expert weights (ffn_{gate,up,down}_exps).
static void make_synthetic_qwen2moe_gguf(const std::string & path) {
    ggml_context * ctx = ggml_init({ 128 * ggml_tensor_overhead(), nullptr, true });
    gguf_context * file = gguf_init_empty();

    gguf_set_val_str(file, "general.architecture", "qwen2moe");
    gguf_set_val_str(file, "general.name", "MoE CPU_REPACK integrity fixture");

    const std::pair<const char *, uint32_t> u32_kv[] = {
        { "context_length",                    128 },
        { "embedding_length",                  256 },
        { "block_count",                       1   },
        { "feed_forward_length",               256 },
        { "attention.head_count",              4   },
        { "attention.head_count_kv",           2   },
        { "attention.key_length",              64  },
        { "attention.value_length",            64  },
        { "expert_count",                      4   },
        { "expert_used_count",                 2   },
        { "expert_feed_forward_length",        256 },
        { "expert_shared_feed_forward_length", 256 },
    };
    for (const auto & kv : u32_kv) {
        gguf_set_val_u32(file, (std::string("qwen2moe.") + kv.first).c_str(), kv.second);
    }
    gguf_set_val_f32(file, "qwen2moe.attention.layer_norm_rms_epsilon", 1e-6f);

    const char * tokens[] = {
        "<unk>", "<s>", "</s>", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
        "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "\xe2\x96\x81", "<0x0A>", "!"
    };
    float scores[32] = {};
    int32_t token_types[32];
    for (int i = 0; i < 32; ++i) {
        token_types[i] = i == 0 ? 2 : i < 3 ? 3 : i == 30 ? 6 : 1;
    }
    gguf_set_val_str(file, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(file, "tokenizer.ggml.tokens", tokens, 32);
    gguf_set_arr_data(file, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores, 32);
    gguf_set_arr_data(file, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types, 32);
    gguf_set_val_u32(file, "tokenizer.ggml.unknown_token_id", 0);
    gguf_set_val_u32(file, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(file, "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_u32(file, "tokenizer.ggml.padding_token_id", 0);
    gguf_set_val_bool(file, "tokenizer.ggml.add_space_prefix", false);

    std::vector<std::vector<uint8_t>> payloads;
    uint32_t seed = 101;
    auto add_tensor = [&](const char * name, ggml_type type, std::initializer_list<int64_t> dims, bool is_norm = false) {
        ggml_tensor * t = nullptr;
        auto it = dims.begin();
        if (dims.size() == 1) {
            t = ggml_new_tensor_1d(ctx, type, it[0]);
        } else if (dims.size() == 2) {
            t = ggml_new_tensor_2d(ctx, type, it[0], it[1]);
        } else {
            t = ggml_new_tensor_3d(ctx, type, it[0], it[1], it[2]);
        }
        ggml_set_name(t, name);
        const size_t nbytes = ggml_nbytes(t);
        payloads.emplace_back(nbytes);
        auto & data = payloads.back();

        const int64_t ne0 = t->ne[0];
        const int64_t nrows = ggml_nrows(t);
        std::vector<float> f(size_t(ne0 * nrows));
        if (is_norm) {
            std::fill(f.begin(), f.end(), 1.0f);
        } else {
            fill_deterministic_f32(f, 0.03f, seed);
            seed += 17;
        }

        if (type == GGML_TYPE_F32) {
            std::memcpy(data.data(), f.data(), nbytes);
        } else {
            const size_t q = ggml_quantize_chunk(type, f.data(), data.data(), 0, nrows, ne0, nullptr);
            check(q == nbytes, "fixture quantize_chunk size mismatch");
        }
        t->data = data.data();
        gguf_add_tensor(file, t);
    };

    add_tensor("token_embd.weight",              GGML_TYPE_F32,  { 256, 32 });
    add_tensor("output_norm.weight",             GGML_TYPE_F32,  { 256 }, true);
    add_tensor("output.weight",                  GGML_TYPE_F32,  { 256, 32 });

    add_tensor("blk.0.attn_norm.weight",         GGML_TYPE_F32,  { 256 }, true);
    add_tensor("blk.0.attn_q.weight",            GGML_TYPE_Q4_K, { 256, 256 });
    add_tensor("blk.0.attn_k.weight",            GGML_TYPE_Q4_K, { 256, 128 });
    add_tensor("blk.0.attn_v.weight",            GGML_TYPE_Q4_K, { 256, 128 });
    add_tensor("blk.0.attn_output.weight",       GGML_TYPE_Q4_K, { 256, 256 });

    add_tensor("blk.0.ffn_norm.weight",          GGML_TYPE_F32,  { 256 }, true);
    add_tensor("blk.0.ffn_gate_inp.weight",      GGML_TYPE_F32,  { 256, 4 });
    add_tensor("blk.0.ffn_gate_exps.weight",     GGML_TYPE_Q4_K, { 256, 256, 4 });
    add_tensor("blk.0.ffn_up_exps.weight",       GGML_TYPE_Q4_K, { 256, 256, 4 });
    add_tensor("blk.0.ffn_down_exps.weight",     GGML_TYPE_Q4_K, { 256, 256, 4 });

    add_tensor("blk.0.ffn_gate_inp_shexp.weight",GGML_TYPE_F32,  { 256 });
    add_tensor("blk.0.ffn_gate_shexp.weight",    GGML_TYPE_Q4_K, { 256, 256 });
    add_tensor("blk.0.ffn_up_shexp.weight",      GGML_TYPE_Q4_K, { 256, 256 });
    add_tensor("blk.0.ffn_down_shexp.weight",    GGML_TYPE_Q4_K, { 256, 256 });

    check(gguf_write_to_file(file, path.c_str(), false), "failed writing qwen2moe fixture GGUF");
    gguf_free(file);
    ggml_free(ctx);
}

struct eval_buffer_trace {
    std::map<std::string, std::string> weight_buffers;
};

static bool inspect_weight_buffers_cb(ggml_tensor * node, bool ask, void * user_data) {
    if (!ask) {
        return false;
    }
    auto * trace = static_cast<eval_buffer_trace *>(user_data);
    if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) &&
        node->src[0] != nullptr && node->src[0]->buffer != nullptr &&
        node->src[0]->name[0] != '\0') {
        trace->weight_buffers[node->src[0]->name] = ggml_backend_buffer_name(node->src[0]->buffer);
    }
    return false;
}

static std::vector<float> decode_and_get_logits(
        llama_model * model,
        int n_tokens,
        size_t moe_cache_size,
        bool op_offload,
        eval_buffer_trace * trace) {
    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = 64;
    cp.n_ubatch = 64;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    cp.moe_cache_size = moe_cache_size;
    cp.op_offload = op_offload;
    if (trace != nullptr) {
        cp.cb_eval = inspect_weight_buffers_cb;
        cp.cb_eval_user_data = trace;
    }

    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model, cp), llama_free);
    check(ctx != nullptr, "llama_init_from_model failed");

    std::vector<llama_token> tokens(static_cast<size_t>(n_tokens));
    for (int i = 0; i < n_tokens; ++i) {
        tokens[size_t(i)] = 3 + (i % 20);
    }
    llama_batch batch = llama_batch_get_one(tokens.data(), n_tokens);
    check(llama_decode(ctx.get(), batch) == 0, "llama_decode failed");

    const float * logits = llama_get_logits_ith(ctx.get(), n_tokens - 1);
    check(logits != nullptr, "llama_get_logits_ith returned null");
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    return std::vector<float>(logits, logits + n_vocab);
}

static void assert_logits_match(const std::vector<float> & got, const std::vector<float> & ref, float tol, const char * label) {
    check(got.size() == ref.size() && !got.empty(), "logit vector size mismatch");
    float max_diff = 0.0f;
    size_t got_argmax = 0;
    size_t ref_argmax = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        check(std::isfinite(got[i]), "non-finite logit detected");
        max_diff = std::max(max_diff, std::fabs(got[i] - ref[i]));
        if (got[i] > got[got_argmax]) {
            got_argmax = i;
        }
        if (ref[i] > ref[ref_argmax]) {
            ref_argmax = i;
        }
    }
    std::printf("%s: max_abs_diff=%.4e, argmax=%zu (ref=%zu)\n", label, max_diff, got_argmax, ref_argmax);
    check(max_diff <= tol, label);
    check(got_argmax == ref_argmax, "argmax token mismatch");
}

int main(int argc, char ** argv) {
    llama_backend_init();
    ggml_backend_load_all();

    std::filesystem::path dir = std::filesystem::temp_directory_path() / "moe-repack-integrity-fixtures";
    bool expect_abort_forced_repack = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--expect-abort-on-forced-repack") == 0) {
            expect_abort_forced_repack = true;
        } else {
            dir = argv[i];
        }
    }
    std::filesystem::create_directories(dir);
    const std::string model_path = (dir / "qwen2moe-repack-fixture.gguf").string();

    try {
        ggml_backend_buffer_type_t repack_buft = find_cpu_repack_buft();
        ggml_backend_dev_t gpu_dev = find_first_gpu_dev();
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        check(cpu_dev != nullptr, "CPU device missing");

        if (expect_abort_forced_repack) {
            if (!repack_buft || !gpu_dev) {
                std::puts("Skipping forced-repack abort probe (no CPU_REPACK or GPU device available)");
                llama_backend_free();
                return 77;
            }
            make_synthetic_qwen2moe_gguf(model_path);
            ggml_backend_dev_t devs[] = { gpu_dev, nullptr };
            const llama_model_tensor_buft_override overrides[] = {
                { ".*\\.ffn_gate_exps\\.weight$", repack_buft },
                { nullptr, nullptr },
            };
            auto mp = llama_model_default_params();
            mp.devices = devs;
            mp.n_gpu_layers = 0;
            mp.use_extra_bufts = true;
            mp.no_host = true;
            mp.load_mode = LLAMA_LOAD_MODE_NONE;
            mp.tensor_buft_overrides = overrides;

            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(model_path.c_str(), test_model_load_params(mp)), llama_model_free);
            check(model != nullptr, "failed loading model for forced-repack abort probe");
            // n_tokens=32 triggers GPU op_offload -> sched_copy_experts -> must GGML_ABORT
            (void) decode_and_get_logits(model.get(), 32, 0, true, nullptr);
            check(false, "expected sched_copy_experts to abort on forced CPU_REPACK expert tensor");
            return 1;
        }

        if (repack_buft) {
            test_rank3_repack_roundtrip_and_mul_mat_id(repack_buft);
        } else {
            std::puts("CPU_REPACK not available on this CPU; skipping rank-3 repack roundtrip check");
        }

        make_synthetic_qwen2moe_gguf(model_path);

        const char * expert_names[] = {
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
        };

        // Case A: Pure CPU canonical oracle (use_extra_bufts = false)
        std::vector<float> oracle_1;
        std::vector<float> oracle_32;
        {
            ggml_backend_dev_t devs[] = { nullptr };
            auto mp = llama_model_default_params();
            mp.devices = devs;
            mp.n_gpu_layers = 0;
            mp.use_extra_bufts = false;
            mp.no_host = true;
            mp.load_mode = LLAMA_LOAD_MODE_NONE;

            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(model_path.c_str(), test_model_load_params(mp)), llama_model_free);
            check(model != nullptr, "Case A oracle load failed");

            eval_buffer_trace trace;
            oracle_1 = decode_and_get_logits(model.get(), 1, 0, false, &trace);
            oracle_32 = decode_and_get_logits(model.get(), 32, 0, false, nullptr);

            for (const char * ename : expert_names) {
                check(trace.weight_buffers.count(ename) && trace.weight_buffers[ename] != "CPU_REPACK",
                      "oracle expert unexpectedly in CPU_REPACK");
            }
            check(trace.weight_buffers["blk.0.ffn_gate_shexp.weight"] != "CPU_REPACK",
                  "oracle shexp unexpectedly in CPU_REPACK");
            std::puts("Case A (canonical CPU oracle) OK");
        }

        // Case B: Pure CPU (-dev none) with use_extra_bufts = true -> both 2D & rank-3 experts may use CPU_REPACK
        {
            ggml_backend_dev_t devs[] = { nullptr };
            auto mp = llama_model_default_params();
            mp.devices = devs;
            mp.n_gpu_layers = 0;
            mp.use_extra_bufts = true;
            mp.no_host = true;
            mp.load_mode = LLAMA_LOAD_MODE_NONE;

            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(model_path.c_str(), test_model_load_params(mp)), llama_model_free);
            check(model != nullptr, "Case B pure-CPU repack load failed");

            eval_buffer_trace trace;
            const auto logits_1 = decode_and_get_logits(model.get(), 1, 0, false, &trace);
            const auto logits_32 = decode_and_get_logits(model.get(), 32, 0, false, nullptr);

            assert_logits_match(logits_1, oracle_1, 1e-3f, "Case B pure-CPU n=1");
            assert_logits_match(logits_32, oracle_32, 1e-3f, "Case B pure-CPU n=32");

            if (repack_buft && (ggml_cpu_has_avx2() || (ggml_cpu_has_xop() && ggml_cpu_has_fma4()))) {
                check(trace.weight_buffers["blk.0.ffn_gate_shexp.weight"] == "CPU_REPACK",
                      "Case B expected 2D Q4_K shexp on CPU_REPACK");
                for (const char * ename : expert_names) {
                    check(trace.weight_buffers[ename] == "CPU_REPACK",
                          "Case B expected pure-CPU rank-3 Q4_K expert on CPU_REPACK");
                }
            }
            std::printf("Case B (pure-CPU repack, shexp=%s, gate_exps=%s) OK\n",
                        trace.weight_buffers["blk.0.ffn_gate_shexp.weight"].c_str(),
                        trace.weight_buffers["blk.0.ffn_gate_exps.weight"].c_str());
        }

        if (gpu_dev) {
            // Case C: Hybrid GPU (-ngl 99) + -cmoe + --moe-cache-mib 64 + --no-host + --load-mode none
            {
                ggml_backend_dev_t devs[] = { gpu_dev, nullptr };
                const llama_model_tensor_buft_override cmoe_overrides[] = {
                    { "\\.ffn_.*_exps\\.", ggml_backend_dev_buffer_type(cpu_dev) },
                    { nullptr, nullptr },
                };
                auto mp = llama_model_default_params();
                mp.devices = devs;
                mp.n_gpu_layers = 99;
                mp.split_mode = LLAMA_SPLIT_MODE_NONE;
                mp.use_extra_bufts = true;
                mp.no_host = true;
                mp.load_mode = LLAMA_LOAD_MODE_NONE;
                mp.tensor_buft_overrides = cmoe_overrides;

                std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                    llama_model_load_from_file(model_path.c_str(), test_model_load_params(mp)), llama_model_free);
                check(model != nullptr, "Case C hybrid -cmoe load failed");

                // Inspect actual host expert tensor buffers with op_offload=false, moe_cache=0
                eval_buffer_trace trace;
                (void) decode_and_get_logits(model.get(), 1, 0, false, &trace);
                for (const char * ename : expert_names) {
                    check(trace.weight_buffers.count(ename) > 0, "Case C missing expert buffer trace");
                    check(trace.weight_buffers[ename] != "CPU_REPACK",
                          "Case C BUG: rank-3 -cmoe expert placed in CPU_REPACK with GPU device present");
                }

                // Exercise real GPU MoE cache (n=1) AND selective GPU upload (n=32)
                const auto logits_cache_1 = decode_and_get_logits(model.get(), 1, 64ULL * 1024 * 1024, true, nullptr);
                const auto logits_cache_32 = decode_and_get_logits(model.get(), 32, 64ULL * 1024 * 1024, true, nullptr);

                assert_logits_match(logits_cache_1, oracle_1, 5e-3f, "Case C hybrid -cmoe + moe_cache n=1");
                assert_logits_match(logits_cache_32, oracle_32, 5e-3f, "Case C hybrid -cmoe + selective upload n=32");
                std::printf("Case C (GPU=%s + -cmoe + moe_cache, gate_exps=%s) OK\n",
                            ggml_backend_dev_name(gpu_dev),
                            trace.weight_buffers["blk.0.ffn_gate_exps.weight"].c_str());
            }

            // Case D: GPU device attached + -ngl 0 + --no-host + --load-mode none (op_offload selective copy)
            {
                ggml_backend_dev_t devs[] = { gpu_dev, nullptr };
                auto mp = llama_model_default_params();
                mp.devices = devs;
                mp.n_gpu_layers = 0;
                mp.use_extra_bufts = true;
                mp.no_host = true;
                mp.load_mode = LLAMA_LOAD_MODE_NONE;

                std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                    llama_model_load_from_file(model_path.c_str(), test_model_load_params(mp)), llama_model_free);
                check(model != nullptr, "Case D GPU-attached -ngl 0 load failed");

                eval_buffer_trace trace;
                (void) decode_and_get_logits(model.get(), 1, 0, false, &trace);
                for (const char * ename : expert_names) {
                    check(trace.weight_buffers[ename] != "CPU_REPACK",
                          "Case D BUG: rank-3 expert placed in CPU_REPACK while GPU op_offload can upload it");
                }
                if (repack_buft && (ggml_cpu_has_avx2() || (ggml_cpu_has_xop() && ggml_cpu_has_fma4()))) {
                    check(trace.weight_buffers["blk.0.ffn_gate_shexp.weight"] == "CPU_REPACK",
                          "Case D expected 2D Q4_K shexp to remain on CPU_REPACK");
                }

                // n=32 triggers GPU op_offload -> sched_copy_experts selective upload
                const auto logits_32 = decode_and_get_logits(model.get(), 32, 0, true, nullptr);
                assert_logits_match(logits_32, oracle_32, 5e-3f, "Case D GPU-attached -ngl 0 op_offload n=32");
                std::printf("Case D (GPU=%s + -ngl 0, shexp=%s, gate_exps=%s) OK\n",
                            ggml_backend_dev_name(gpu_dev),
                            trace.weight_buffers["blk.0.ffn_gate_shexp.weight"].c_str(),
                            trace.weight_buffers["blk.0.ffn_gate_exps.weight"].c_str());
            }
        } else {
            std::puts("No GPU/iGPU device found; skipping GPU hybrid -cmoe and selective upload checks");
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        llama_backend_free();
        return 1;
    }

    llama_backend_free();
    std::puts("All MoE CPU_REPACK integrity tests passed");
    return 0;
}
