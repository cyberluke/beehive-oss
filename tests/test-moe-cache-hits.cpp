// Tests & benchmarks for llama_moe_cache:
//   1. P0.1 CPU_REPACK expert weight integrity guard (reject/skip CPU_REPACK buffers cleanly).
//   2. P1 warm-hit fast path: device-resident slot_map, pinned D2H + event sync, full-cache zero-split path.
//   3. Exact parity vs CPU reference across warm hits, cold misses/evictions, and concurrent cpu_share > 0.
//   4. Measured RTX 4090 / GPU backend latency per layer & per token on warm hits vs misses.

#include "common.h"
#include "llama.h"
#include "llama-cpp.h"
#include "llama-arch.h"
#include "llama-context.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-cache.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct test_cuda_vram_budget {
    uint32_t struct_size;
    size_t   cuda_free;
    size_t   cuda_total;
    size_t   nvml_free;
    size_t   nvml_total;
    size_t   effective_free;
    bool     nvml_valid;
    bool     vmm_supported;
    size_t   vmm_granularity;
};

struct test_cuda_moe_cache_api {
    uint32_t struct_size;
    uint32_t abi_version;
    void * (*create_group)(const void *);
    void (*destroy_group)(void *);
    const char * (*op_id)(void);
    const void * (*get_layer_ctx)(void *, int32_t);
    bool (*sync_to_host)(void *, int32_t *, int32_t *);
    bool (*sync_from_host)(void *, const int32_t *, const int32_t *);
    bool (*get_stats)(void *, void *);
    size_t (*get_cuda_graph_count)(ggml_backend_t backend);
    bool (*set_active_slots)(void *, int32_t);
    bool (*warm_refill)(void *, ggml_backend_t, int32_t, const int32_t *, const int32_t *, const int32_t *);
    void * (*create_vmm_bank)(ggml_backend_t, size_t, size_t, int32_t, int32_t, bool, void **, size_t *, bool *);
    void (*destroy_vmm_bank)(void *);
    bool (*vmm_bank_set_active_slots)(void *, int32_t, int32_t *, size_t *);
    bool (*vmm_bank_info)(void *, size_t *, size_t *, size_t *, bool *);
    ggml_backend_buffer_t (*wrap_vmm_bank_buffer)(ggml_backend_buffer_type_t, void *, size_t);
};

static size_t query_cuda_graph_count(ggml_backend_dev_t gpu_dev, llama_context * ctx) {
    ggml_backend_reg_t reg = gpu_dev ? ggml_backend_dev_backend_reg(gpu_dev) : nullptr;
    if (reg == nullptr || ctx == nullptr) {
        return 0;
    }
    using fn_t = const test_cuda_moe_cache_api * (*)(void);
    auto * fn = reinterpret_cast<fn_t>(ggml_backend_reg_get_proc_address(reg, "ggml_cuda_moe_cache_lookup_fill"));
    if (fn == nullptr) {
        return 0;
    }
    const auto * api = fn();
    if (api == nullptr || api->struct_size != sizeof(test_cuda_moe_cache_api) || api->abi_version != 2u) {
        return 0;
    }
    ggml_backend_sched_t sched = ctx->get_sched();
    size_t total = 0;
    const int n_be = ggml_backend_sched_get_n_backends(sched);
    for (int i = 0; i < n_be; ++i) {
        ggml_backend_t be = ggml_backend_sched_get_backend(sched, i);
        if (be != nullptr && ggml_backend_dev_type(ggml_backend_get_device(be)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            total += api->get_cuda_graph_count(be);
        }
    }
    return total;
}

static bool device_lru_env_disabled() {
    const char * env = std::getenv("BEEHIVE_MOE_DEVICE_LRU");
    return env != nullptr && (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0);
}

static void silent_log(enum ggml_log_level level, const char * text, void * user_data) {
    (void) user_data;
    if (level >= GGML_LOG_LEVEL_ERROR || std::strstr(text, "llama_moe_cache") != nullptr) {
        std::fprintf(stderr, "%s", text);
    }
}

static bool silent_progress(float progress, void * user_data) {
    (void) progress;
    (void) user_data;
    return true;
}

static double compute_nmse(const std::vector<float> & ref, const std::vector<float> & got) {
    GGML_ASSERT(ref.size() == got.size());
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double) ref[i] - (double) got[i];
        num += d * d;
        den += (double) ref[i] * (double) ref[i];
    }
    return den > 0.0 ? num / den : num;
}

static void fill_normal_tensor(struct ggml_tensor * tensor, void * userdata) {
    const uint64_t seed = *(const uint64_t *) userdata;
    const int64_t n = ggml_nelements(tensor);
    std::vector<float> tmp((size_t) n);

    // deterministic per-tensor seed
    uint64_t h = seed ^ 14695981039346656037ULL;
    for (const char * p = tensor->name; *p != '\0'; ++p) {
        h ^= (uint8_t) *p;
        h *= 1099511628211ULL;
    }
    std::mt19937_64 rng(h);
    std::normal_distribution<float> dist(0.0f, 0.05f);
    for (int64_t i = 0; i < n; ++i) {
        tmp[(size_t) i] = dist(rng);
    }

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp16(tmp.size());
        for (size_t i = 0; i < tmp.size(); ++i) {
            tmp16[i] = ggml_fp32_to_fp16(tmp[i]);
        }
        ggml_backend_tensor_set(tensor, tmp16.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("unsupported tensor type in synthetic test");
    }
}

static gguf_context_ptr make_qwen3moe_gguf(
        uint32_t n_vocab,
        uint32_t n_ctx,
        uint32_t n_embd,
        uint32_t n_ff,
        uint32_t n_layer,
        uint32_t n_head,
        uint32_t n_head_kv,
        uint32_t n_expert,
        uint32_t n_expert_used) {
    gguf_context_ptr ctx(gguf_init_empty());
    const llm_arch arch = LLM_ARCH_QWEN3MOE;
    auto kv = [&](enum llm_kv k) { return llama_arch_kv_name(arch, k); };

    gguf_set_val_str (ctx.get(), kv(LLM_KV_GENERAL_ARCHITECTURE).c_str(),     llama_arch_name(arch));
    gguf_set_val_u32 (ctx.get(), kv(LLM_KV_VOCAB_SIZE).c_str(),                n_vocab);
    gguf_set_val_u32 (ctx.get(), kv(LLM_KV_CONTEXT_LENGTH).c_str(),            n_ctx);
    gguf_set_val_u32 (ctx.get(), kv(LLM_KV_EMBEDDING_LENGTH).c_str(),          n_embd);
    gguf_set_val_u32 (ctx.get(), kv(LLM_KV_BLOCK_COUNT).c_str(),               n_layer);
    gguf_set_val_u32 (ctx.get(), kv(LLM_KV_FEED_FORWARD_LENGTH).c_str(),       n_ff);
    gguf_set_val_u32 (ctx.get(), kv(LLM_KV_ATTENTION_HEAD_COUNT).c_str(),      n_head);
    gguf_set_val_u32 (ctx.get(), kv(LLM_KV_ATTENTION_HEAD_COUNT_KV).c_str(),   n_head_kv);
    gguf_set_val_f32 (ctx.get(), kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS).c_str(), 1e-5f);
    gguf_set_val_u32 (ctx.get(), kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH).c_str(), n_ff);
    gguf_set_val_u32 (ctx.get(), kv(LLM_KV_EXPERT_COUNT).c_str(),              n_expert);
    gguf_set_val_u32 (ctx.get(), kv(LLM_KV_EXPERT_USED_COUNT).c_str(),         n_expert_used);
    gguf_set_val_u32 (ctx.get(), kv(LLM_KV_EXPERT_GATING_FUNC).c_str(),        2);

    std::vector<std::string> tok_list(n_vocab);
    std::vector<const char *> tok_ptrs(n_vocab);
    std::vector<float> tok_scores(n_vocab, 0.0f);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        tok_list[i] = "tok_" + std::to_string(i);
        tok_ptrs[i] = tok_list[i].c_str();
    }
    gguf_set_val_str (ctx.get(), kv(LLM_KV_TOKENIZER_MODEL).c_str(), "test");
    gguf_set_arr_str (ctx.get(), kv(LLM_KV_TOKENIZER_LIST).c_str(),  tok_ptrs.data(), tok_ptrs.size());
    gguf_set_arr_data(ctx.get(), kv(LLM_KV_TOKENIZER_SCORES).c_str(), GGUF_TYPE_FLOAT32, tok_scores.data(), tok_scores.size());

    return ctx;
}

static llama_model_ptr init_test_model(
        gguf_context * gguf,
        uint64_t seed,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_model_tensor_buft_override * overrides) {
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    std::vector<ggml_backend_dev_t> devs_null = devs;
    devs_null.push_back(nullptr);
    mp.devices = devs_null.data();
    mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
    mp.tensor_buft_overrides = overrides;

    llama_model_ptr model(llama_model_init_from_user(gguf, fill_normal_tensor, &seed, mp));
    if (!model) {
        throw std::runtime_error("failed to create synthetic qwen3moe model");
    }
    return model;
}

static llama_context_ptr init_test_context(
        llama_model * model,
        uint32_t n_ctx,
        uint32_t n_ubatch,
        size_t moe_cache_size,
        float moe_cache_cpu_share) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = n_ctx;
    cp.n_ubatch = n_ubatch;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    cp.moe_cache_size = moe_cache_size;
    cp.moe_cache_cpu_share = moe_cache_cpu_share;
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    if (!ctx) {
        throw std::runtime_error("failed to create llama_context");
    }
    return ctx;
}

static std::vector<float> decode_single(llama_context * ctx, llama_token tok, llama_pos pos, int32_t n_vocab) {
    llama_batch batch = llama_batch_init(1, 0, 1);
    batch.n_tokens = 1;
    batch.token[0] = tok;
    batch.pos[0] = pos;
    batch.n_seq_id[0] = 1;
    batch.seq_id[0][0] = 0;
    batch.logits[0] = 1;
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        throw std::runtime_error("llama_decode failed");
    }
    const float * logits = llama_get_logits_ith(ctx, 0);
    return std::vector<float>(logits, logits + n_vocab);
}

static ggml_backend_buffer_type_t find_cpu_repack_buft() {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == nullptr) {
        return nullptr;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(cpu_dev);
    auto * get_extra = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    if (get_extra == nullptr) {
        return nullptr;
    }
    ggml_backend_buffer_type_t * extra = get_extra(cpu_dev);
    if (extra == nullptr) {
        return nullptr;
    }
    for (size_t i = 0; extra[i] != nullptr; ++i) {
        if (std::strcmp(ggml_backend_buft_name(extra[i]), "CPU_REPACK") == 0) {
            return extra[i];
        }
    }
    return nullptr;
}

static bool test_cpu_repack_guard(ggml_backend_dev_t gpu_dev, ggml_backend_dev_t cpu_dev) {
    ggml_backend_buffer_type_t repack_buft = find_cpu_repack_buft();
    if (repack_buft == nullptr) {
        std::printf("  [SKIP] CPU_REPACK buffer type not registered on this CPU backend\n");
        return true;
    }

    const uint32_t n_vocab = 64, n_ctx = 64, n_embd = 64, n_ff = 64, n_layer = 2, n_head = 2, n_head_kv = 2, n_expert = 8, n_expert_used = 2;
    auto gguf = make_qwen3moe_gguf(n_vocab, n_ctx, n_embd, n_ff, n_layer, n_head, n_head_kv, n_expert, n_expert_used);

    const llama_model_tensor_buft_override overrides[] = {
        { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };
    auto model = init_test_model(gguf.get(), 42, { gpu_dev }, overrides);

    // Create a synthetic Q8_0 tensor backed by a CPU_REPACK buffer and attach it to layer 0
    ggml_init_params gp = { ggml_tensor_overhead() * 2, nullptr, true };
    ggml_context_ptr ctx(ggml_init(gp));
    ggml_tensor * repack_w = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q8_0, n_embd, n_ff, n_expert);
    ggml_set_name(repack_w, "blk.0.ffn_gate_exps.weight");
    ggml_backend_buffer_ptr repack_buf(ggml_backend_buft_alloc_buffer(repack_buft, ggml_nbytes(repack_w)));
    GGML_ASSERT(repack_buf != nullptr);
    ggml_backend_buffer_set_usage(repack_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    repack_w->buffer = repack_buf.get();
    repack_w->data   = ggml_backend_buffer_get_base(repack_buf.get());

    ggml_tensor * orig_gate = model->layers[0].ffn_gate_exps;
    model->layers[0].ffn_gate_exps = repack_w;

    ggml_backend_ptr gpu_be(ggml_backend_dev_init(gpu_dev, nullptr));
    ggml_backend_ptr cpu_be(ggml_backend_dev_init(cpu_dev, nullptr));
    std::vector<ggml_backend_t> backends = { gpu_be.get(), cpu_be.get() };
    std::vector<ggml_backend_buffer_type_t> bufts = {
        ggml_backend_dev_buffer_type(gpu_dev),
        ggml_backend_dev_buffer_type(cpu_dev),
    };

    llama_moe_cache cache(*model, /*no_alloc=*/false, backends, bufts, /*size=*/16ull * 1024 * 1024, /*cpu_share=*/0.0f);

    // Layer 0 MUST be rejected/skipped cleanly because ffn_gate_exps is in CPU_REPACK
    const bool layer0_rejected =
        cache.get_experts(repack_w) == nullptr &&
        cache.get_experts(model->layers[0].ffn_up_exps) == nullptr &&
        cache.get_experts(model->layers[0].ffn_down_exps) == nullptr;
    // Layer 1 (canonical host weights) MUST still be accepted
    const bool layer1_cached =
        cache.get_experts(model->layers[1].ffn_gate_exps) != nullptr;

    model->layers[0].ffn_gate_exps = orig_gate;

    if (!layer0_rejected || !layer1_cached) {
        std::fprintf(stderr, "  [FAIL] P0.1 CPU_REPACK guard: layer0_rejected=%d layer1_cached=%d\n",
            (int) layer0_rejected, (int) layer1_cached);
        return false;
    }
    std::printf("  [PASS] P0.1 CPU_REPACK guard rejected CPU_REPACK layer 0 and kept canonical layer 1\n");
    return true;
}

static bool test_e2e_moe_cache(ggml_backend_dev_t gpu_dev, ggml_backend_dev_t cpu_dev, bool bench_only) {
    // 8 layers * 8 experts = 64 experts * 384 KiB = 24 MiB host experts
    // 1-token working set = 8 * 2 = 16 experts (6 MiB).
    // Partial cache uses 12 MiB (~31 slots out of 64 -> ~48% capacity): warm working set fits 100% with real evictions on misses.
    const uint32_t n_vocab = 128, n_ctx = 128, n_embd = 128, n_ff = 256, n_layer = 8, n_head = 4, n_head_kv = 2, n_expert = 8, n_expert_used = 2;
    auto gguf = make_qwen3moe_gguf(n_vocab, n_ctx, n_embd, n_ff, n_layer, n_head, n_head_kv, n_expert, n_expert_used);

    const llama_model_tensor_buft_override host_overrides[] = {
        { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };

    // 1. CPU reference (no cache)
    auto model_cpu = init_test_model(gguf.get(), 777, { cpu_dev }, nullptr);
    auto ctx_cpu   = init_test_context(model_cpu.get(), n_ctx, 2, 0, 0.0f);

    std::vector<std::vector<float>> ref_seq;
    for (int p = 0; p < 12; ++p) {
        ref_seq.push_back(decode_single(ctx_cpu.get(), (llama_token) ((p * 7) % n_vocab), p, n_vocab));
    }

    // 1b. Native all-GPU reference (no MoE cache)
    auto model_gpu = init_test_model(gguf.get(), 777, { gpu_dev }, nullptr);
    auto ctx_gpu   = init_test_context(model_gpu.get(), n_ctx, 2, 0, 0.0f);

    // 2. Partial GPU MoE cache (12 MiB -> ~31 slots out of 64 -> ~48% capacity, tests warm hits + misses/evictions)
    auto model_partial = init_test_model(gguf.get(), 777, { gpu_dev }, host_overrides);
    auto ctx_partial   = init_test_context(model_partial.get(), n_ctx, 2, 12ull * 1024 * 1024, 0.0f);

    double max_nmse_partial = 0.0;
    for (int p = 0; p < 12; ++p) {
        const auto got = decode_single(ctx_partial.get(), (llama_token) ((p * 7) % n_vocab), p, n_vocab);
        max_nmse_partial = std::max(max_nmse_partial, compute_nmse(ref_seq[p], got));
    }
    if (max_nmse_partial > 1e-4) {
        std::fprintf(stderr, "  [FAIL] partial MoE cache (cpu_share=0) NMSE=%.6e > 1e-4\n", max_nmse_partial);
        return false;
    }

    // 3. Partial GPU MoE cache with concurrent CPU miss computation (cpu_share = 0.5f)
    auto model_cpu_share = init_test_model(gguf.get(), 777, { gpu_dev }, host_overrides);
    auto ctx_cpu_share   = init_test_context(model_cpu_share.get(), n_ctx, 2, 10ull * 1024 * 1024, 0.5f);

    double max_nmse_share = 0.0;
    for (int p = 0; p < 12; ++p) {
        const auto got = decode_single(ctx_cpu_share.get(), (llama_token) ((p * 7) % n_vocab), p, n_vocab);
        max_nmse_share = std::max(max_nmse_share, compute_nmse(ref_seq[p], got));
    }
    if (max_nmse_share > 1e-4) {
        std::fprintf(stderr, "  [FAIL] partial MoE cache (cpu_share=0.5) NMSE=%.6e > 1e-4\n", max_nmse_share);
        return false;
    }

    // 4. Full GPU MoE cache (36 MiB -> >= 64 slots, all experts fit) + warm all experts -> zero-split path
    auto model_full = init_test_model(gguf.get(), 777, { gpu_dev }, host_overrides);
    auto ctx_full   = init_test_context(model_full.get(), n_ctx, 2, 36ull * 1024 * 1024, 0.0f);

    // Verify correctness across same 12-token sequence
    double max_nmse_full = 0.0;
    for (int p = 0; p < 12; ++p) {
        const auto got = decode_single(ctx_full.get(), (llama_token) ((p * 7) % n_vocab), p, n_vocab);
        max_nmse_full = std::max(max_nmse_full, compute_nmse(ref_seq[p], got));
    }
    if (max_nmse_full > 1e-4) {
        std::fprintf(stderr, "  [FAIL] full MoE cache NMSE=%.6e > 1e-4\n", max_nmse_full);
        return false;
    }

    // Warm up remaining experts in ctx_full with sequential positions so experts/layer are cached, then rebuild graph
    {
        llama_memory_t mem_full = llama_get_memory(ctx_full.get());
        for (int p = 12; p < 96; ++p) {
            decode_single(ctx_full.get(), (llama_token) ((p * 13 + 3) % n_vocab), p, n_vocab);
        }
        // Also sweep single-token decodes at pos=1
        for (int t = 0; t < 128; ++t) {
            llama_memory_seq_rm(mem_full, 0, 1, -1);
            decode_single(ctx_full.get(), (llama_token) t, 1, n_vocab);
        }
        // Decode 2 tokens then 1 token to trigger graph rebuild with all_cached == true
        llama_memory_seq_rm(mem_full, 0, 1, -1);
        llama_batch b2 = llama_batch_init(2, 0, 1);
        b2.n_tokens = 2;
        b2.token[0] = 5; b2.pos[0] = 1; b2.n_seq_id[0] = 1; b2.seq_id[0][0] = 0; b2.logits[0] = 0;
        b2.token[1] = 6; b2.pos[1] = 2; b2.n_seq_id[1] = 1; b2.seq_id[1][0] = 0; b2.logits[1] = 1;
        GGML_ASSERT(llama_decode(ctx_full.get(), b2) == 0);
        llama_batch_free(b2);
    }

    // 5. Measure 100% warm-hit decode loop (repeat same token at pos=1 after clearing pos>=1)
    auto bench_warm_hits = [&](llama_context * ctx, const char * label) -> double {
        llama_memory_t mem = llama_get_memory(ctx);
        // Warm up token 5 at pos=1
        llama_memory_seq_rm(mem, 0, 1, -1);
        const auto expected = decode_single(ctx, 5, 1, n_vocab);
        for (int i = 0; i < 30; ++i) {
            llama_memory_seq_rm(mem, 0, 1, -1);
            decode_single(ctx, 5, 1, n_vocab);
        }
        const int n_splits = ggml_backend_sched_get_n_splits(ctx->get_sched());

        const int n_runs = 200;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n_runs; ++i) {
            llama_memory_seq_rm(mem, 0, 1, -1);
            const auto got = decode_single(ctx, 5, 1, n_vocab);
            if (i == n_runs - 1) {
                const double err = compute_nmse(expected, got);
                if (err > 1e-5) {
                    std::fprintf(stderr, "  [FAIL] warm hit drift on %s: NMSE=%.6e\n", label, err);
                    return -1.0;
                }
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double us_per_tok = (total_ms * 1000.0) / n_runs;
        const double us_per_layer = us_per_tok / n_layer;
        std::printf("  [BENCH] %-24s (splits=%2d): %.2f ms / %d toks = %.1f us/tok (%.1f us/layer)\n",
            label, n_splits, total_ms, n_runs, us_per_tok, us_per_layer);
        return us_per_tok;
    };

    const double gpu_us     = bench_warm_hits(ctx_gpu.get(), "all_gpu_no_cache");
    const double partial_us = bench_warm_hits(ctx_partial.get(), "partial_cache_warm_hits");
    const double share_us   = bench_warm_hits(ctx_cpu_share.get(), "cpu_share_0.5_warm_hits");
    const double full_us    = bench_warm_hits(ctx_full.get(), "full_cache_warm_hits");
    if (gpu_us < 0.0 || partial_us < 0.0 || share_us < 0.0 || full_us < 0.0) {
        return false;
    }
    const int gpu_splits     = ggml_backend_sched_get_n_splits(ctx_gpu->get_sched());
    const int partial_splits = ggml_backend_sched_get_n_splits(ctx_partial->get_sched());
    const int full_splits    = ggml_backend_sched_get_n_splits(ctx_full->get_sched());
    if (!bench_only) {
        if (!device_lru_env_disabled() && ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(gpu_dev), "ggml_cuda_moe_cache_lookup_fill") != nullptr) {
            const size_t partial_graphs = query_cuda_graph_count(gpu_dev, ctx_partial.get());
            std::printf("  [INFO] Device MoE LRU active: partial_splits=%d, full_splits=%d, gpu_splits=%d, partial_cuda_graphs=%zu\n",
                partial_splits, full_splits, gpu_splits, partial_graphs);
            if (partial_splits != gpu_splits || full_splits != gpu_splits || partial_graphs == 0) {
                std::fprintf(stderr, "  [FAIL] expected Device MoE LRU splits (%d/%d) == gpu_splits (%d) and cuda_graphs (%zu) > 0\n",
                    partial_splits, full_splits, gpu_splits, partial_graphs);
                return false;
            }
        } else if (full_splits >= partial_splits) {
            std::fprintf(stderr, "  [FAIL] expected full_cache_warm_hits splits (%d) < partial (%d)\n",
                full_splits, partial_splits);
            return false;
        }
    }

    // Also measure miss-heavy loop (cycling through 24 distinct tokens in partial 12 MiB cache)
    {
        llama_memory_t mem = llama_get_memory(ctx_partial.get());
        const int n_runs = 48;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n_runs; ++i) {
            llama_memory_seq_rm(mem, 0, 1, -1);
            decode_single(ctx_partial.get(), (llama_token) ((i * 11) % n_vocab), 1, n_vocab);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("  [BENCH] %-24s (splits=%2d): %.2f ms / %d toks = %.1f us/tok (%.1f us/layer)\n",
            "partial_cache_misses", ggml_backend_sched_get_n_splits(ctx_partial->get_sched()),
            total_ms, n_runs, (total_ms * 1000.0) / n_runs, (total_ms * 1000.0) / (n_runs * n_layer));
    }

    (void) bench_only;
    std::printf("  [PASS] E2E parity: partial NMSE=%.3e, cpu_share=0.5 NMSE=%.3e, full NMSE=%.3e\n",
        max_nmse_partial, max_nmse_share, max_nmse_full);
    return true;
}

static bool test_full_cache_zero_split_exact(ggml_backend_dev_t gpu_dev, ggml_backend_dev_t cpu_dev) {
    // 4 layers * 4 experts, n_expert_used = 4 (all experts guaranteed cached after 1 token!) -> exact zero-split match with all-GPU
    const uint32_t n_vocab = 64, n_ctx = 64, n_embd = 64, n_ff = 128, n_layer = 4, n_head = 2, n_head_kv = 2, n_expert = 4, n_expert_used = 4;
    auto gguf = make_qwen3moe_gguf(n_vocab, n_ctx, n_embd, n_ff, n_layer, n_head, n_head_kv, n_expert, n_expert_used);

    const llama_model_tensor_buft_override host_overrides[] = {
        { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };

    auto model_cpu  = init_test_model(gguf.get(), 999, { cpu_dev }, nullptr);
    auto ctx_cpu    = init_test_context(model_cpu.get(), n_ctx, 2, 0, 0.0f);
    auto model_gpu  = init_test_model(gguf.get(), 999, { gpu_dev }, nullptr);
    auto ctx_gpu    = init_test_context(model_gpu.get(), n_ctx, 2, 0, 0.0f);
    auto model_full = init_test_model(gguf.get(), 999, { gpu_dev }, host_overrides);
    auto ctx_full   = init_test_context(model_full.get(), n_ctx, 2, 16ull * 1024 * 1024, 0.0f);

    const auto ref = decode_single(ctx_cpu.get(), 3, 0, n_vocab);
    decode_single(ctx_gpu.get(), 3, 0, n_vocab);
    // Token 1 at pos=0 warms all 4 experts in all 4 layers; 2-token batch + 1-token batch rebuilds graph with all_cached=true
    const auto got0 = decode_single(ctx_full.get(), 3, 0, n_vocab);
    if (compute_nmse(ref, got0) > 1e-4) {
        std::fprintf(stderr, "  [FAIL] zero_split_exact warmup NMSE=%.6e\n", compute_nmse(ref, got0));
        return false;
    }

    llama_batch b2 = llama_batch_init(2, 0, 1);
    b2.n_tokens = 2;
    b2.token[0] = 4; b2.pos[0] = 1; b2.n_seq_id[0] = 1; b2.seq_id[0][0] = 0; b2.logits[0] = 0;
    b2.token[1] = 5; b2.pos[1] = 2; b2.n_seq_id[1] = 1; b2.seq_id[1][0] = 0; b2.logits[1] = 1;
    GGML_ASSERT(llama_decode(ctx_full.get(), b2) == 0);
    llama_batch_free(b2);

    const auto ref1 = decode_single(ctx_cpu.get(), 7, 1, n_vocab);
    const auto got1 = decode_single(ctx_full.get(), 7, 3, n_vocab);
    (void) got1;
    llama_memory_seq_rm(llama_get_memory(ctx_full.get()), 0, 1, -1);
    const auto got_check = decode_single(ctx_full.get(), 7, 1, n_vocab);
    const double nmse = compute_nmse(ref1, got_check);

    const int gpu_splits  = ggml_backend_sched_get_n_splits(ctx_gpu->get_sched());
    const int full_splits = ggml_backend_sched_get_n_splits(ctx_full->get_sched());
    if (full_splits != gpu_splits || nmse > 1e-4) {
        std::fprintf(stderr, "  [FAIL] zero_split_exact: full_splits=%d gpu_splits=%d nmse=%.6e\n",
            full_splits, gpu_splits, nmse);
        return false;
    }
    std::printf("  [PASS] full_cache_zero_split_exact: splits=%d (matches all-GPU %d), NMSE=%.3e\n",
        full_splits, gpu_splits, nmse);
    return true;
}

static std::vector<std::vector<float>> decode_batch_n(llama_context * ctx, int n_tokens, int pos_start, int tok_seed, int32_t n_vocab) {
    llama_batch batch = llama_batch_init(n_tokens, 0, 1);
    batch.n_tokens = n_tokens;
    for (int i = 0; i < n_tokens; ++i) {
        batch.token[i] = (llama_token) ((tok_seed + i * 7) % n_vocab);
        batch.pos[i] = pos_start + i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        throw std::runtime_error("llama_decode(batch) failed");
    }
    std::vector<std::vector<float>> out((size_t) n_tokens);
    for (int i = 0; i < n_tokens; ++i) {
        const float * logits = llama_get_logits_ith(ctx, i);
        out[i].assign(logits, logits + n_vocab);
    }
    return out;
}

static bool test_device_lru_graph_and_wide64(ggml_backend_dev_t gpu_dev, ggml_backend_dev_t cpu_dev) {
    if (device_lru_env_disabled()) {
        std::printf("  [SKIP] test_device_lru_graph_and_wide64 (BEEHIVE_MOE_DEVICE_LRU=0)\n");
        return true;
    }

    // 8 layers * 8 experts = 64 experts (24 MiB), partial 12 MiB cache (~31 slots) -> guaranteed misses & evictions
    const uint32_t n_vocab = 128, n_ctx = 256, n_embd = 128, n_ff = 256, n_layer = 8, n_head = 4, n_head_kv = 2, n_expert = 8, n_expert_used = 2;
    auto gguf = make_qwen3moe_gguf(n_vocab, n_ctx, n_embd, n_ff, n_layer, n_head, n_head_kv, n_expert, n_expert_used);

    const llama_model_tensor_buft_override host_overrides[] = {
        { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };

    auto model_cpu     = init_test_model(gguf.get(), 888, { cpu_dev }, nullptr);
    auto ctx_cpu       = init_test_context(model_cpu.get(), n_ctx, 80, 0, 0.0f);
    auto model_gpu     = init_test_model(gguf.get(), 888, { gpu_dev }, nullptr);
    auto ctx_gpu       = init_test_context(model_gpu.get(), n_ctx, 80, 0, 0.0f);
    auto model_partial = init_test_model(gguf.get(), 888, { gpu_dev }, host_overrides);
    auto ctx_partial   = init_test_context(model_partial.get(), n_ctx, 80, 12ull * 1024 * 1024, 0.0f);

    // Check phase-aware dynamic cpu_share policy directly on llama_moe_cache
    {
        ggml_backend_ptr gpu_be(ggml_backend_dev_init(gpu_dev, nullptr));
        ggml_backend_ptr cpu_be(ggml_backend_dev_init(cpu_dev, nullptr));
        std::vector<ggml_backend_t> backends = { gpu_be.get(), cpu_be.get() };
        std::vector<ggml_backend_buffer_type_t> bufts = {
            ggml_backend_dev_buffer_type(gpu_dev),
            ggml_backend_dev_buffer_type(cpu_dev),
        };
        llama_moe_cache cache_auto(*model_partial, /*no_alloc=*/true, backends, bufts, 12ull * 1024 * 1024, 0.0f);
        const auto st_auto = cache_auto.get_stats();
        if (st_auto.cpu_share_decode != 0.0f || st_auto.cpu_share_prefill <= 0.0f) {
            std::fprintf(stderr, "  [FAIL] phase-aware cpu_share auto invalid: decode=%.3f prefill=%.3f\n",
                st_auto.cpu_share_decode, st_auto.cpu_share_prefill);
            return false;
        }
        llama_moe_cache cache_exp(*model_partial, /*no_alloc=*/true, backends, bufts, 12ull * 1024 * 1024, 0.42f);
        const auto st_exp = cache_exp.get_stats();
        if (std::fabs(st_exp.cpu_share_decode - 0.42f) > 1e-4f || std::fabs(st_exp.cpu_share_prefill - 0.42f) > 1e-4f) {
            std::fprintf(stderr, "  [FAIL] explicit cpu_share override failed: decode=%.3f prefill=%.3f\n",
                st_exp.cpu_share_decode, st_exp.cpu_share_prefill);
            return false;
        }
    }

    // 1. Wide-64 burst (n_tokens = 64): must use MoE cache (splits == 2) and match CPU oracle <= 1e-6
    decode_batch_n(ctx_gpu.get(), 64, 0, 5, n_vocab);
    const int gpu_splits = ggml_backend_sched_get_n_splits(ctx_gpu->get_sched());

    const auto ref_w64 = decode_batch_n(ctx_cpu.get(), 64, 0, 5, n_vocab);
    const auto got_w64 = decode_batch_n(ctx_partial.get(), 64, 0, 5, n_vocab);
    const int w64_splits = ggml_backend_sched_get_n_splits(ctx_partial->get_sched());
    double max_nmse_w64 = 0.0;
    for (int i = 0; i < 64; ++i) {
        max_nmse_w64 = std::max(max_nmse_w64, compute_nmse(ref_w64[i], got_w64[i]));
    }
    if (w64_splits != gpu_splits || max_nmse_w64 > 1e-6) {
        std::fprintf(stderr, "  [FAIL] Wide-64 Device LRU: splits=%d (expected %d), NMSE=%.6e\n",
            w64_splits, gpu_splits, max_nmse_w64);
        return false;
    }

    // 2. Decode hits & evictions loop (n_tokens = 1): must keep splits == 2 AND capture/run CUDA Graphs
    double max_nmse_decode = 0.0;
    llama_memory_t mem_cpu     = llama_get_memory(ctx_cpu.get());
    llama_memory_t mem_partial = llama_get_memory(ctx_partial.get());
    for (int i = 0; i < 32; ++i) {
        llama_memory_seq_rm(mem_cpu, 0, 64, -1);
        llama_memory_seq_rm(mem_partial, 0, 64, -1);
        // Repeat tokens to exercise hits, and sweep distinct tokens to force evictions in 12 MiB partial cache
        const llama_token tok = (i % 4 == 0) ? (llama_token) 11 : (llama_token) ((i * 9 + 3) % n_vocab);
        const auto ref = decode_single(ctx_cpu.get(), tok, 64, n_vocab);
        const auto got = decode_single(ctx_partial.get(), tok, 64, n_vocab);
        max_nmse_decode = std::max(max_nmse_decode, compute_nmse(ref, got));
    }
    const int decode_splits = ggml_backend_sched_get_n_splits(ctx_partial->get_sched());
    const size_t cuda_graphs = query_cuda_graph_count(gpu_dev, ctx_partial.get());
    if (decode_splits != gpu_splits || cuda_graphs == 0 || max_nmse_decode > 1e-6) {
        std::fprintf(stderr, "  [FAIL] Device LRU decode+eviction: splits=%d (expected %d), cuda_graphs=%zu, NMSE=%.6e\n",
            decode_splits, gpu_splits, cuda_graphs, max_nmse_decode);
        return false;
    }

    // 3. Large prefill (> max_batch=64, n_tokens = 80) after Device LRU: verifies device->host sync coherence for copy_experts()
    llama_memory_t mem_gpu = llama_get_memory(ctx_gpu.get());
    llama_memory_seq_rm(mem_gpu,     0, 64, -1);
    llama_memory_seq_rm(mem_cpu,     0, 64, -1);
    llama_memory_seq_rm(mem_partial, 0, 64, -1);
    const auto ref_w80 = decode_batch_n(ctx_cpu.get(), 80, 64, 17, n_vocab);
    const auto gpu_w80 = decode_batch_n(ctx_gpu.get(), 80, 64, 17, n_vocab);
    const auto got_w80 = decode_batch_n(ctx_partial.get(), 80, 64, 17, n_vocab);
    double max_nmse_w80_cpu = 0.0;
    double max_nmse_w80_gpu = 0.0;
    for (int i = 0; i < 80; ++i) {
        max_nmse_w80_cpu = std::max(max_nmse_w80_cpu, compute_nmse(ref_w80[i], got_w80[i]));
        max_nmse_w80_gpu = std::max(max_nmse_w80_gpu, compute_nmse(gpu_w80[i], got_w80[i]));
    }
    if (max_nmse_w80_gpu > 1e-6 || max_nmse_w80_cpu > 1e-4) {
        std::fprintf(stderr, "  [FAIL] post-Device-LRU >64 batch sync coherence gpu_NMSE=%.6e cpu_NMSE=%.6e\n",
            max_nmse_w80_gpu, max_nmse_w80_cpu);
        return false;
    }

    std::printf("  [PASS] Device MoE LRU + CUDA Graph + Wide-64: splits=%d (gpu=%d), cuda_graphs=%zu, w64_NMSE=%.3e, dec_NMSE=%.3e, w80_gpu_NMSE=%.3e, w80_cpu_NMSE=%.3e\n",
        decode_splits, gpu_splits, cuda_graphs, max_nmse_w64, max_nmse_decode, max_nmse_w80_gpu, max_nmse_w80_cpu);
    return true;
}

static bool test_elastic_vmm_prefill_decode(ggml_backend_dev_t gpu_dev, ggml_backend_dev_t cpu_dev) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(gpu_dev);
    if (reg == nullptr) {
        std::printf("  [SKIP] test_elastic_vmm_prefill_decode (no backend reg)\n");
        return true;
    }

    // 1. Verify ggml_cuda_vram_budget_query and ggml_cuda_pool_trim proc_address
    using vram_query_fn_t = bool (*)(ggml_backend_dev_t, test_cuda_vram_budget *);
    using pool_trim_fn_t  = size_t (*)(ggml_backend_t);
    auto * vram_query_fn = reinterpret_cast<vram_query_fn_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_cuda_vram_budget_query"));
    auto * pool_trim_fn = reinterpret_cast<pool_trim_fn_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_cuda_pool_trim"));
    if (vram_query_fn == nullptr || pool_trim_fn == nullptr) {
        std::printf("  [SKIP] test_elastic_vmm_prefill_decode (non-CUDA backend)\n");
        return true;
    }

    test_cuda_vram_budget budget{};
    budget.struct_size = sizeof(budget);
    if (!vram_query_fn(gpu_dev, &budget)) {
        std::fprintf(stderr, "  [FAIL] ggml_cuda_vram_budget_query returned false\n");
        return false;
    }
    if (budget.cuda_free == 0 || budget.effective_free > budget.cuda_free ||
            (budget.nvml_valid && budget.effective_free > budget.nvml_free)) {
        std::fprintf(stderr, "  [FAIL] invalid budget values cuda_free=%zu nvml_free=%zu eff=%zu\n",
            budget.cuda_free, budget.nvml_free, budget.effective_free);
        return false;
    }
    std::printf("  [INFO] VRAM budget: cuda_free=%.2f MiB, nvml_free=%.2f MiB (valid=%d), eff=%.2f MiB, vmm=%d (gran=%zu KiB)\n",
        budget.cuda_free / (1024.0 * 1024.0), budget.nvml_free / (1024.0 * 1024.0),
        (int) budget.nvml_valid, budget.effective_free / (1024.0 * 1024.0),
        (int) budget.vmm_supported, budget.vmm_granularity / 1024);

    if (!budget.vmm_supported) {
        std::printf("  [SKIP] test_elastic_vmm_prefill_decode (VMM unsupported on device)\n");
        return true;
    }

    // 2. Build a model whose 3 expert banks exceed 2 MiB granularity cleanly (~32 MiB/bank host, 48 MiB cache => ~16 MiB/bank)
    const uint32_t n_vocab = 128, n_ctx = 512, n_embd = 256, n_ff = 512, n_layer = 4, n_head = 4, n_head_kv = 2, n_expert = 16, n_expert_used = 2;
    auto gguf = make_qwen3moe_gguf(n_vocab, n_ctx, n_embd, n_ff, n_layer, n_head, n_head_kv, n_expert, n_expert_used);

    const llama_model_tensor_buft_override host_overrides[] = {
        { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };

    auto model_gpu     = init_test_model(gguf.get(), 777, { gpu_dev }, nullptr);
    auto ctx_gpu       = init_test_context(model_gpu.get(), n_ctx, 128, 0, 0.0f);
    auto model_elastic = init_test_model(gguf.get(), 777, { gpu_dev }, host_overrides);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx              = n_ctx;
    cp.n_batch            = 256;
    cp.n_ubatch           = 128;
    cp.n_seq_max          = 1;
    cp.n_threads          = 4;
    cp.n_threads_batch    = 4;
    cp.flash_attn_type    = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.moe_cache_size     = 48ull * 1024 * 1024;
    cp.moe_cache_cpu_share = 0.0f;
    cp.moe_cache_elastic  = 1;
    llama_context_ptr ctx_el(llama_init_from_model(model_elastic.get(), cp));
    if (!ctx_el || ctx_el->get_moe_cache() == nullptr) {
        std::fprintf(stderr, "  [FAIL] failed to initialize elastic MoE context\n");
        return false;
    }

    llama_moe_cache * mc = ctx_el->get_moe_cache();
    if (!mc->is_elastic()) {
        std::fprintf(stderr, "  [FAIL] moe_cache->is_elastic() is false despite VMM support\n");
        return false;
    }

    // Record bank base pointers before any VMM operations
    std::vector<void *> bank_ptrs_before;
    for (int il = 0; il < (int) n_layer; ++il) {
        const auto & layer = model_elastic->layers[il];
        for (const ggml_tensor * w : { layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
            if (w != nullptr) {
                ggml_tensor * cached = mc->get_experts(w);
                if (cached == nullptr || cached->data == nullptr) {
                    std::fprintf(stderr, "  [FAIL] missing cached tensor pointer for layer %d\n", il);
                    return false;
                }
                bank_ptrs_before.push_back(cached->data);
            }
        }
    }

    // Warm up decode steps & verify CUDA graph capture + NMSE <= 1e-6
    double max_nmse_warm = 0.0;
    for (int i = 0; i < 24; ++i) {
        const llama_token tok = (llama_token) ((i * 11 + 5) % n_vocab);
        const auto ref = decode_single(ctx_gpu.get(), tok, i, n_vocab);
        const auto got = decode_single(ctx_el.get(),  tok, i, n_vocab);
        max_nmse_warm = std::max(max_nmse_warm, compute_nmse(ref, got));
    }
    const size_t cg_before = query_cuda_graph_count(gpu_dev, ctx_el.get());
    if (max_nmse_warm > 1e-6 || cg_before == 0) {
        std::fprintf(stderr, "  [FAIL] pre-shrink decode parity/graph failed: nmse=%.6e graphs=%zu\n", max_nmse_warm, cg_before);
        return false;
    }

    // 3. Shrink for prefill (unmap >= 16 MiB across banks), check pointer stability, mapped_bytes, and parity
    const auto es0 = mc->get_elastic_stats();
    const size_t freed = mc->shrink_for_prefill(16ull * 1024 * 1024);
    const auto es1 = mc->get_elastic_stats();
    if (freed == 0 || !mc->is_shrunk() || es1.active_slots >= es1.decode_slots ||
            es1.mapped_bytes >= es1.reserved_bytes || es1.shrink_count != 1) {
        std::fprintf(stderr, "  [FAIL] shrink_for_prefill failed: freed=%zu active=%d/%d mapped=%zu/%zu shrinks=%zu\n",
            freed, es1.active_slots, es1.decode_slots, es1.mapped_bytes, es1.reserved_bytes, es1.shrink_count);
        return false;
    }

    // Verify base pointers never changed
    {
        size_t idx = 0;
        for (int il = 0; il < (int) n_layer; ++il) {
            const auto & layer = model_elastic->layers[il];
            for (const ggml_tensor * w : { layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
                if (w != nullptr) {
                    if (mc->get_experts(w)->data != bank_ptrs_before[idx++]) {
                        std::fprintf(stderr, "  [FAIL] bank base pointer changed on shrink!\n");
                        return false;
                    }
                }
            }
        }
    }

    // Decode while shrunk + run >64 batch (exercises sched_copy_experts pinned staging + copy_experts D2D)
    double max_nmse_shrunk = 0.0;
    for (int i = 24; i < 32; ++i) {
        const llama_token tok = (llama_token) ((i * 7 + 3) % n_vocab);
        const auto ref = decode_single(ctx_gpu.get(), tok, i, n_vocab);
        const auto got = decode_single(ctx_el.get(),  tok, i, n_vocab);
        max_nmse_shrunk = std::max(max_nmse_shrunk, compute_nmse(ref, got));
    }
    const auto ref_b96 = decode_batch_n(ctx_gpu.get(), 96, 32, 13, n_vocab);
    const auto got_b96 = decode_batch_n(ctx_el.get(),  96, 32, 13, n_vocab);
    double max_nmse_b96 = 0.0;
    for (int i = 0; i < 96; ++i) {
        max_nmse_b96 = std::max(max_nmse_b96, compute_nmse(ref_b96[i], got_b96[i]));
    }
    if (max_nmse_shrunk > 1e-6 || max_nmse_b96 > 1e-6) {
        std::fprintf(stderr, "  [FAIL] shrunk parity failed: dec_nmse=%.6e b96_nmse=%.6e\n", max_nmse_shrunk, max_nmse_b96);
        return false;
    }

    // 4. Trim CUDA pool + Expand for decode (remaps VmmRange, async warm_refill top-256 displaced_hot, keeps CUDA Graphs)
    ggml_backend_sched_t sched_el = ctx_el->get_sched();
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched_el); ++i) {
        ggml_backend_t be = ggml_backend_sched_get_backend(sched_el, i);
        if (be != nullptr && ggml_backend_dev_type(ggml_backend_get_device(be)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            (void) pool_trim_fn(be);
        }
    }
    if (!mc->expand_for_decode(SIZE_MAX)) {
        std::fprintf(stderr, "  [FAIL] expand_for_decode returned false\n");
        return false;
    }
    const auto es2 = mc->get_elastic_stats();
    if (mc->is_shrunk() || es2.active_slots != es2.decode_slots ||
            es2.mapped_bytes != es2.reserved_bytes || es2.expand_count != 1 || es2.warm_refilled == 0) {
        std::fprintf(stderr, "  [FAIL] expand_for_decode state invalid: shrunk=%d active=%d/%d mapped=%zu/%zu expands=%zu refill=%zu\n",
            (int) mc->is_shrunk(), es2.active_slots, es2.decode_slots,
            es2.mapped_bytes, es2.reserved_bytes, es2.expand_count, es2.warm_refilled);
        return false;
    }

    // Verify bank base pointers STILL unchanged after expand
    {
        size_t idx = 0;
        for (int il = 0; il < (int) n_layer; ++il) {
            const auto & layer = model_elastic->layers[il];
            for (const ggml_tensor * w : { layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
                if (w != nullptr) {
                    if (mc->get_experts(w)->data != bank_ptrs_before[idx++]) {
                        std::fprintf(stderr, "  [FAIL] bank base pointer changed on expand!\n");
                        return false;
                    }
                }
            }
        }
    }

    // Verify post-expand decode parity (including re-using warm_refill'd experts) & CUDA Graph preservation
    double max_nmse_post = 0.0;
    for (int i = 0; i < 24; ++i) {
        const llama_token tok = (llama_token) ((i * 11 + 5) % n_vocab);
        const auto ref = decode_single(ctx_gpu.get(), tok, 128 + i, n_vocab);
        const auto got = decode_single(ctx_el.get(),  tok, 128 + i, n_vocab);
        max_nmse_post = std::max(max_nmse_post, compute_nmse(ref, got));
    }
    const size_t cg_after = query_cuda_graph_count(gpu_dev, ctx_el.get());
    if (max_nmse_post > 1e-6 || cg_after == 0) {
        std::fprintf(stderr, "  [FAIL] post-expand decode parity/graph failed: nmse=%.6e graphs=%zu\n", max_nmse_post, cg_after);
        return false;
    }

    // 5. End-to-end phase transition loop (Prefill 96 -> Decode 1 -> Prefill 96 -> Decode 1) via llama_decode
    const auto ref_p2 = decode_batch_n(ctx_gpu.get(), 96, 152, 29, n_vocab);
    const auto got_p2 = decode_batch_n(ctx_el.get(),  96, 152, 29, n_vocab);
    double max_nmse_p2 = 0.0;
    for (int i = 0; i < 96; ++i) {
        max_nmse_p2 = std::max(max_nmse_p2, compute_nmse(ref_p2[i], got_p2[i]));
    }
    const auto ref_d2 = decode_single(ctx_gpu.get(), 42, 248, n_vocab);
    const auto got_d2 = decode_single(ctx_el.get(),  42, 248, n_vocab);
    const double nmse_d2 = compute_nmse(ref_d2, got_d2);
    if (max_nmse_p2 > 1e-6 || nmse_d2 > 1e-6) {
        std::fprintf(stderr, "  [FAIL] E2E prefill->decode transition parity failed: p2=%.6e d2=%.6e\n", max_nmse_p2, nmse_d2);
        return false;
    }

    (void) cpu_dev;
    std::printf("  [PASS] Elastic CUDA VMM: slots=%d->%d->%d, freed=%.2f MiB (%.2f->%.2f->%.2f MiB), relocated=%zu, displaced=%zu, warm_refill=%zu, shrink=%.2f ms, expand=%.2f ms, graphs=%zu->%zu, NMSE=(warm %.2e, shrunk %.2e, b96 %.2e, post %.2e, p2 %.2e, d2 %.2e)\n",
        es0.decode_slots, es1.active_slots, es2.active_slots,
        freed / (1024.0 * 1024.0),
        es0.mapped_bytes / (1024.0 * 1024.0), es1.mapped_bytes / (1024.0 * 1024.0), es2.mapped_bytes / (1024.0 * 1024.0),
        es2.relocated_experts, es2.displaced_recorded, es2.warm_refilled,
        es1.last_shrink_ms, es2.last_expand_ms, cg_before, cg_after,
        max_nmse_warm, max_nmse_shrunk, max_nmse_b96, max_nmse_post, max_nmse_p2, nmse_d2);
    return true;
}

struct lw_sim_scan_result {
    size_t d2d_bytes      = 0;
    size_t h2d_bytes      = 0;
    size_t total_bytes    = 0;
    size_t admitted       = 0;
    double max_nmse       = 0.0;
};

static lw_sim_scan_result run_simulated_lw_scan(
        llama_moe_cache * mc,
        const llama_model * model,
        ggml_backend_t gpu_be,
        ggml_backend_buffer_type_t gpu_buft,
        uint32_t n_layer) {
    lw_sim_scan_result res;
    std::vector<uint8_t> got_bytes;
    std::vector<float> ref_f32;
    std::vector<float> got_f32;

    for (uint32_t il = 0; il < n_layer; ++il) {
        const auto & layer = model->layers[il];
        for (ggml_tensor * w : { layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
            if (w == nullptr) {
                continue;
            }
            ggml_init_params gp = { ggml_tensor_overhead() * 2, nullptr, true };
            ggml_context_ptr ctx_dst(ggml_init(gp));
            ggml_tensor * dst = ggml_dup_tensor(ctx_dst.get(), w);
            ggml_backend_buffer_ptr buf_dst(ggml_backend_buft_alloc_buffer(gpu_buft, ggml_nbytes(dst)));
            GGML_ASSERT(buf_dst != nullptr);
            dst->buffer = buf_dst.get();
            dst->data   = ggml_backend_buffer_get_base(buf_dst.get());
            ggml_backend_buffer_clear(buf_dst.get(), 0);

            const int64_t n_expert    = w->ne[2];
            const size_t  expert_size = w->nb[2];
            res.total_bytes += ggml_nbytes(w);

            int64_t next = 0;
            for (int64_t e = 0; e < n_expert; ) {
                size_t adm_n = 0;
                size_t adm_h2d = 0;
                const int64_t n = mc->copy_or_admit_experts(gpu_be, w, dst, e, n_expert - 1, &adm_n, &adm_h2d);
                res.admitted  += adm_n;
                res.h2d_bytes += adm_h2d;
                if (n > 0) {
                    res.d2d_bytes += (size_t) n * expert_size;
                    if (e > next) {
                        const size_t miss_bytes = (size_t) (e - next) * expert_size;
                        ggml_backend_tensor_set_async(
                                gpu_be, dst,
                                (const uint8_t *) w->data + (size_t) next * expert_size,
                                (size_t) next * expert_size,
                                miss_bytes);
                        res.h2d_bytes += miss_bytes;
                    }
                    e += n;
                    next = e;
                } else {
                    e++;
                }
            }
            if (next < n_expert) {
                const size_t miss_bytes = (size_t) (n_expert - next) * expert_size;
                ggml_backend_tensor_set_async(
                        gpu_be, dst,
                        (const uint8_t *) w->data + (size_t) next * expert_size,
                        (size_t) next * expert_size,
                        miss_bytes);
                res.h2d_bytes += miss_bytes;
            }

            ggml_backend_synchronize(gpu_be);

            const size_t nbytes = ggml_nbytes(w);
            got_bytes.resize(nbytes);
            ggml_backend_tensor_get(dst, got_bytes.data(), 0, nbytes);

            const size_t nelem = (size_t) ggml_nelements(w);
            ref_f32.resize(nelem);
            got_f32.resize(nelem);
            if (w->type == GGML_TYPE_F16) {
                const ggml_fp16_t * src16 = (const ggml_fp16_t *) w->data;
                const ggml_fp16_t * dst16 = (const ggml_fp16_t *) got_bytes.data();
                for (size_t i = 0; i < nelem; ++i) {
                    ref_f32[i] = ggml_fp16_to_fp32(src16[i]);
                    got_f32[i] = ggml_fp16_to_fp32(dst16[i]);
                }
            } else if (w->type == GGML_TYPE_F32) {
                std::memcpy(ref_f32.data(), w->data, nbytes);
                std::memcpy(got_f32.data(), got_bytes.data(), nbytes);
            } else {
                GGML_ABORT("unexpected tensor type in lw scan test");
            }
            res.max_nmse = std::max(res.max_nmse, compute_nmse(ref_f32, got_f32));
        }
    }
    return res;
}

static bool test_lw_cache_fixed(ggml_backend_dev_t gpu_dev, ggml_backend_dev_t cpu_dev) {
    (void) cpu_dev;
    // n_layers=8, n_experts=32 (256 total experts * 384 KiB = 96 MiB)
    // cache = 50 MiB -> ~128 slots < 256 total experts
    const uint32_t n_vocab = 128, n_ctx = 256, n_embd = 128, n_ff = 256, n_layer = 8, n_head = 4, n_head_kv = 2, n_expert = 32, n_expert_used = 2;
    auto gguf = make_qwen3moe_gguf(n_vocab, n_ctx, n_embd, n_ff, n_layer, n_head, n_head_kv, n_expert, n_expert_used);

    const llama_model_tensor_buft_override host_overrides[] = {
        { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };

    auto model_gpu   = init_test_model(gguf.get(), 404, { gpu_dev }, nullptr);
    auto ctx_gpu     = init_test_context(model_gpu.get(), n_ctx, 32, 0, 0.0f);
    auto model_fixed = init_test_model(gguf.get(), 404, { gpu_dev }, host_overrides);
    auto ctx_fixed   = init_test_context(model_fixed.get(), n_ctx, 32, 50ull * 1024 * 1024, 0.0f);

    llama_moe_cache * mc = ctx_fixed->get_moe_cache();
    if (mc == nullptr) {
        std::fprintf(stderr, "  [FAIL] test_lw_cache_fixed: moe_cache is null\n");
        return false;
    }

    ggml_backend_ptr gpu_be(ggml_backend_dev_init(gpu_dev, nullptr));
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev);

    // Batch 0: lw_prepare populates evenly across 8 layers without exceeding active_slots
    const size_t res0 = mc->lw_prepare(gpu_be.get(), LLAMA_LW_CACHE_FIXED);
    const auto st0 = mc->get_lw_stats();
    if (st0.active_slots == 0 || st0.active_slots >= n_layer * n_expert ||
            res0 != st0.active_slots || st0.resident_slots != st0.active_slots ||
            st0.admitted_count != st0.active_slots) {
        std::fprintf(stderr, "  [FAIL] fixed lw_prepare state invalid: res=%zu active=%zu admitted=%zu\n",
            res0, st0.active_slots, st0.admitted_count);
        return false;
    }

    uint32_t min_k = n_expert, max_k = 0;
    size_t sum_k = 0;
    for (uint32_t il = 0; il < n_layer; ++il) {
        uint32_t cnt = 0;
        for (uint32_t e = 0; e < n_expert; ++e) {
            if (mc->get_expert_slot((int32_t) il, (int32_t) e) >= 0) {
                cnt++;
            }
        }
        min_k = std::min(min_k, cnt);
        max_k = std::max(max_k, cnt);
        sum_k += cnt;
    }
    if (sum_k != st0.active_slots || (max_k - min_k) > 1) {
        std::fprintf(stderr, "  [FAIL] fixed uneven population: sum=%zu active=%zu min_k=%u max_k=%u\n",
            sum_k, st0.active_slots, min_k, max_k);
        return false;
    }

    const auto scan0 = run_simulated_lw_scan(mc, model_fixed.get(), gpu_be.get(), gpu_buft, n_layer);
    mc->lw_finish(gpu_be.get());
    if (scan0.max_nmse > 1e-6 || scan0.admitted != 0) {
        std::fprintf(stderr, "  [FAIL] fixed batch 0 scan failed: nmse=%.6e admitted=%zu\n",
            scan0.max_nmse, scan0.admitted);
        return false;
    }

    // Batch 1 & Batch 2: verify 0 prepare uploads, exact resident ratio H2D reduction, and NMSE < 1e-6
    for (int b = 1; b <= 2; ++b) {
        const size_t res_b = mc->lw_prepare(gpu_be.get(), LLAMA_LW_CACHE_FIXED);
        const auto st_b = mc->get_lw_stats();
        const auto scan_b = run_simulated_lw_scan(mc, model_fixed.get(), gpu_be.get(), gpu_buft, n_layer);
        mc->lw_finish(gpu_be.get());

        const size_t expected_h2d = scan_b.total_bytes - st_b.resident_bytes;
        if (res_b != st0.active_slots || st_b.prepare_h2d_bytes != 0 || st_b.admitted_count != 0 ||
                scan_b.max_nmse > 1e-6 || scan_b.d2d_bytes != st_b.resident_bytes ||
                scan_b.h2d_bytes != expected_h2d) {
            std::fprintf(stderr, "  [FAIL] fixed batch %d failed: res=%zu prep_h2d=%zu adm=%zu d2d=%zu (exp %zu) h2d=%zu (exp %zu) nmse=%.6e\n",
                b, res_b, st_b.prepare_h2d_bytes, st_b.admitted_count,
                scan_b.d2d_bytes, st_b.resident_bytes, scan_b.h2d_bytes, expected_h2d, scan_b.max_nmse);
            return false;
        }
    }

    // Verify real decode parity after lw_finish
    double max_dec_nmse = 0.0;
    for (int i = 0; i < 12; ++i) {
        const llama_token tok = (llama_token) ((i * 5 + 1) % n_vocab);
        const auto ref = decode_single(ctx_gpu.get(), tok, i, n_vocab);
        const auto got = decode_single(ctx_fixed.get(), tok, i, n_vocab);
        max_dec_nmse = std::max(max_dec_nmse, compute_nmse(ref, got));
    }
    if (max_dec_nmse > 1e-6) {
        std::fprintf(stderr, "  [FAIL] fixed post-lw decode NMSE=%.6e > 1e-6\n", max_dec_nmse);
        return false;
    }

    const double h2d_cut_pct = 100.0 * (1.0 - (double) (scan0.total_bytes - st0.resident_bytes) / (double) scan0.total_bytes);
    std::printf("  [PASS] LW FIXED policy: layers=%u experts=%u slots=%zu/%u (per-layer %u..%u), H2D cut=%.1f%%, scan_NMSE=%.2e, decode_NMSE=%.2e\n",
        n_layer, n_expert, st0.active_slots, n_layer * n_expert, min_k, max_k, h2d_cut_pct, scan0.max_nmse, max_dec_nmse);
    return true;
}

static bool test_lw_cache_admit(ggml_backend_dev_t gpu_dev, ggml_backend_dev_t cpu_dev) {
    (void) cpu_dev;
    // n_layers=8, n_experts=32 (256 total experts * 384 KiB = 96 MiB)
    // cache = 50 MiB -> ~128 slots < 256 total experts
    const uint32_t n_vocab = 128, n_ctx = 256, n_embd = 128, n_ff = 256, n_layer = 8, n_head = 4, n_head_kv = 2, n_expert = 32, n_expert_used = 2;
    auto gguf = make_qwen3moe_gguf(n_vocab, n_ctx, n_embd, n_ff, n_layer, n_head, n_head_kv, n_expert, n_expert_used);

    const llama_model_tensor_buft_override host_overrides[] = {
        { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };

    auto model_gpu   = init_test_model(gguf.get(), 505, { gpu_dev }, nullptr);
    auto ctx_gpu     = init_test_context(model_gpu.get(), n_ctx, 32, 0, 0.0f);
    auto model_admit = init_test_model(gguf.get(), 505, { gpu_dev }, host_overrides);
    auto ctx_admit   = init_test_context(model_admit.get(), n_ctx, 32, 50ull * 1024 * 1024, 0.0f);

    llama_moe_cache * mc = ctx_admit->get_moe_cache();
    if (mc == nullptr) {
        std::fprintf(stderr, "  [FAIL] test_lw_cache_admit: moe_cache is null\n");
        return false;
    }

    ggml_backend_ptr gpu_be(ggml_backend_dev_init(gpu_dev, nullptr));
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev);

    // 1. Warm up protected_hot experts via 4 real decode tokens before lw prefill
    double max_warm_nmse = 0.0;
    for (int i = 0; i < 4; ++i) {
        const llama_token tok = (llama_token) ((i * 7 + 3) % n_vocab);
        const auto ref = decode_single(ctx_gpu.get(), tok, i, n_vocab);
        const auto got = decode_single(ctx_admit.get(), tok, i, n_vocab);
        max_warm_nmse = std::max(max_warm_nmse, compute_nmse(ref, got));
    }
    if (max_warm_nmse > 1e-6) {
        std::fprintf(stderr, "  [FAIL] admit pre-lw decode NMSE=%.6e\n", max_warm_nmse);
        return false;
    }

    // 2. Prepare ADMIT: syncs device_lru -> host and preserves protected_hot (crf >= 1.0f)
    const size_t res_before = mc->lw_prepare(gpu_be.get(), LLAMA_LW_CACHE_ADMIT);
    const auto st_prep = mc->get_lw_stats();
    std::vector<std::pair<int32_t, int32_t>> hot_experts;
    for (uint32_t il = 0; il < n_layer; ++il) {
        for (uint32_t e = 0; e < n_expert; ++e) {
            if (mc->get_expert_slot((int32_t) il, (int32_t) e) >= 0 &&
                    mc->get_expert_crf((int32_t) il, (int32_t) e) >= 1.0f) {
                hot_experts.emplace_back((int32_t) il, (int32_t) e);
            }
        }
    }
    if (hot_experts.empty() || st_prep.active_slots >= n_layer * n_expert ||
            st_prep.admit_budget < n_expert ||
            st_prep.admit_budget != st_prep.active_slots - hot_experts.size() ||
            res_before != hot_experts.size()) {
        std::fprintf(stderr, "  [FAIL] admit lw_prepare invalid: hot=%zu res=%zu budget=%zu active=%zu\n",
            hot_experts.size(), res_before, st_prep.admit_budget, st_prep.active_slots);
        return false;
    }

    // 3. Batch 0 simulated lw_upload scan: admits misses into free slots up to admit_budget without evicting hot or self-thrashing
    const auto scan0 = run_simulated_lw_scan(mc, model_admit.get(), gpu_be.get(), gpu_buft, n_layer);
    const auto st0 = mc->get_lw_stats();
    if (scan0.max_nmse > 1e-6 || st0.admitted_count != st_prep.admit_budget || st0.resident_slots != st0.active_slots) {
        std::fprintf(stderr, "  [FAIL] admit batch 0 failed: nmse=%.6e admitted=%zu (budget=%zu) res=%zu/%zu\n",
            scan0.max_nmse, st0.admitted_count, st_prep.admit_budget, st0.resident_slots, st0.active_slots);
        return false;
    }
    // Verify ALL protected_hot experts survived Batch 0
    for (const auto & [il, e] : hot_experts) {
        if (mc->get_expert_slot(il, e) < 0) {
            std::fprintf(stderr, "  [FAIL] admit batch 0 evicted protected_hot expert (%d, %d)\n", il, e);
            return false;
        }
    }
    // Verify early-scan Layer 0 experts admitted in Batch 0 were NOT thrashed by later layers in Batch 0
    for (uint32_t e = 0; e < n_expert; ++e) {
        if (mc->get_expert_slot(0, (int32_t) e) < 0) {
            std::fprintf(stderr, "  [FAIL] admit batch 0 thrashed early-scan layer 0 expert %u\n", e);
            return false;
        }
    }
    mc->lw_finish(gpu_be.get());

    // 4. Batch 1 simulated lw_upload scan: verifies zero churn and exact H2D reduction
    mc->lw_prepare(gpu_be.get(), LLAMA_LW_CACHE_ADMIT);
    const auto scan1 = run_simulated_lw_scan(mc, model_admit.get(), gpu_be.get(), gpu_buft, n_layer);
    const auto st1 = mc->get_lw_stats();
    mc->lw_finish(gpu_be.get());

    const size_t expected_b1_h2d = scan1.total_bytes - st1.resident_bytes;
    if (scan1.max_nmse > 1e-6 || st1.admitted_count != 0 ||
            scan1.d2d_bytes != st1.resident_bytes || scan1.h2d_bytes != expected_b1_h2d) {
        std::fprintf(stderr, "  [FAIL] admit batch 1 failed: nmse=%.6e adm=%zu d2d=%zu (exp %zu) h2d=%zu (exp %zu)\n",
            scan1.max_nmse, st1.admitted_count, scan1.d2d_bytes, st1.resident_bytes, scan1.h2d_bytes, expected_b1_h2d);
        return false;
    }

    // 5. Post-lw_finish decode: verify device_lru immediately hits resident/admitted experts & NMSE < 1e-6
    const auto stats_before_dec = mc->get_stats();
    double max_dec_nmse = 0.0;
    for (int i = 0; i < 8; ++i) {
        // Use fresh tokens not in the initial 4-token warmup (tokens 40..47)
        const llama_token tok = (llama_token) (40 + i);
        const auto ref = decode_single(ctx_gpu.get(), tok, 4 + i, n_vocab);
        const auto got = decode_single(ctx_admit.get(), tok, 4 + i, n_vocab);
        max_dec_nmse = std::max(max_dec_nmse, compute_nmse(ref, got));
    }
    const auto stats_after_dec = mc->get_stats();
    const size_t dec_hits = (stats_after_dec.device_lru_hits - stats_before_dec.device_lru_hits) +
                            (stats_after_dec.hits_small      - stats_before_dec.hits_small);
    if (max_dec_nmse > 1e-6 || dec_hits == 0) {
        std::fprintf(stderr, "  [FAIL] admit post-lw_finish decode failed: nmse=%.6e dec_hits=%zu\n",
            max_dec_nmse, dec_hits);
        return false;
    }

    std::printf("  [PASS] LW ADMIT policy: hot_protected=%zu, b0_admitted=%zu/%zu, resident=%zu/%u, b1_h2d=%.2f/%.2f MiB, post_dec_hits=%zu, scan_NMSE=%.2e, dec_NMSE=%.2e\n",
        hot_experts.size(), st0.admitted_count, st_prep.admit_budget, st0.resident_slots, n_layer * n_expert,
        scan1.h2d_bytes / (1024.0 * 1024.0), scan1.total_bytes / (1024.0 * 1024.0),
        dec_hits, std::max(scan0.max_nmse, scan1.max_nmse), max_dec_nmse);
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    bool bench_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench-only") == 0) {
            bench_only = true;
        }
    }

    llama_log_set(silent_log, nullptr);
    ggml_backend_load_all();
    llama_backend_init();

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (gpu_dev == nullptr) {
        gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    }

    if (cpu_dev == nullptr || gpu_dev == nullptr) {
        std::printf("[SKIP] No GPU backend available (cpu=%p gpu=%p)\n", (void *) cpu_dev, (void *) gpu_dev);
        llama_backend_free();
        return 0;
    }

    std::printf("Using GPU backend: %s (%s)\n", ggml_backend_dev_name(gpu_dev), ggml_backend_dev_description(gpu_dev));

    bool ok = true;
    if (!bench_only) {
        ok &= test_cpu_repack_guard(gpu_dev, cpu_dev);
        ok &= test_full_cache_zero_split_exact(gpu_dev, cpu_dev);
        ok &= test_device_lru_graph_and_wide64(gpu_dev, cpu_dev);
        ok &= test_elastic_vmm_prefill_decode(gpu_dev, cpu_dev);
        ok &= test_lw_cache_fixed(gpu_dev, cpu_dev);
        ok &= test_lw_cache_admit(gpu_dev, cpu_dev);
    }
    ok &= test_e2e_moe_cache(gpu_dev, cpu_dev, bench_only);

    llama_backend_free();
    return ok ? 0 : 1;
}
