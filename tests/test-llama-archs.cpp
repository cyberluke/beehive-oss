#include "common.h"
#include "log.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "test-model-load-mode.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"

#ifdef TEST_LLAMA_ARCHS_INTERNAL
#include "speculative.h"
#include "../src/llama-context.h"
#include "../src/llama-kv-cache-kvarn.h"
#include "../src/llama-memory-hybrid.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-memory-hybrid-iswa.h"
#include "../src/llama-model.h"
#endif

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static bool arch_matches(const std::string & filter, llm_arch arch) {
    if (filter.empty()) {
        return true;
    }
    return std::regex_search(llama_arch_name(arch), std::regex(filter));
}

// normalized mean squared error = mse(a, b) / mse(a, 0)
static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;

    for (size_t i = 0; i < a.size(); i++) {
        float a_i = a[i];
        float b_i = b[i];

        mse_a_b += (a_i - b_i) * (a_i - b_i);
        mse_a_0 += a_i * a_i;
    }

    return mse_a_b / mse_a_0;
}

struct tensor_data_params {
    size_t seed;
    float  stdev;
    bool   pos_invariant; // remove the dependency on the absolute position where weights allow it
};

// fills the values of one tensor, the name carries whatever the property needs
typedef void (*tensor_filler)(std::vector<float> & dst, const char * name, const tensor_data_params & params);

// a pool of normal draws, generated once and reused for every model
static std::vector<float> g_normal_pool;
static const size_t NORMAL_POOL_SIZE = 16 * 1024 * 1024;

// fill the pool once; each tensor copies a slice of it
static void init_normal_pool(const size_t seed, const float stdev) {
    g_normal_pool.resize(NORMAL_POOL_SIZE);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, stdev);
    for (float & v : g_normal_pool) {
        v = dist(gen);
    }
}

// a normal draw keyed on a name, so that tensors which share a draw ask for the same key
static void fill_normal(std::vector<float> & dst, const char * key, const tensor_data_params &) {
    const size_t n = dst.size();
    const size_t pool_size = g_normal_pool.size();
    const size_t start = std::hash<std::string>{}(key) % pool_size;

    // copy a cyclic slice of the pool, so a tensor larger than the pool still fills
    size_t i = 0;
    size_t pos = start;
    while (i < n) {
        const size_t chunk = std::min(pool_size - pos, n - i);
        std::memcpy(dst.data() + i, g_normal_pool.data() + pos, chunk * sizeof(float));
        i += chunk;
        pos = 0;
    }
}

// Mamba A must be negative (state decay)
static void fill_ssm_a(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = -fabsf(v);
    }
}

// RoPE factors divide the frequencies, a value close to 0 gives angles too large for F32 sin/cos to stay accurate
static void fill_rope_factors(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = 1.0f + fabsf(v);
    }
}

// FFN act scales divide the activation, a value close to 0 overflows the F16 staging of the Metal mul-mat kernel
static void fill_ffn_act(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = copysignf(1.0f + fabsf(v), v);
    }
}

// a norm preserving residual gate holds alpha^2 + beta^2 == 1, and the conversion resolves both from one raw weight
// the alpha and the beta of a block share that weight, so the key drops the suffix and keeps the block
static void fill_resid_gate(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    const char * suffix = strstr(name, "_resid_");
    const bool is_beta = strstr(suffix, "_resid_beta") != nullptr;
    fill_normal(dst, std::string(name, suffix - name).c_str(), params);
    for (float & v : dst) {
        const float beta = 1.0f / (1.0f + expf(-v));
        v = is_beta ? beta : sqrtf(1.0f - beta*beta);
    }
}

// a random router bias can tie within the noise between the backends, a ramp keeps the top-k selection the same
static void fill_exp_probs_b(std::vector<float> & dst, const char *, const tensor_data_params &) {
    for (size_t i = 0; i < dst.size(); i++) {
        dst[i] = 2.0f*i;
    }
}

// SSMax scales Q by s * log(pos + 1) + b, a zero slope keeps it constant
static void fill_ssmax_s(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    if (params.pos_invariant) {
        std::fill(dst.begin(), dst.end(), 0.0f);
    } else {
        fill_normal(dst, name, params);
    }
}

// a tensor whose values hold a property of their own, matched on a substring of its name, first match wins
static const struct { const char * match; tensor_filler fill; } TENSOR_FILLERS[] = {
    { "ssmax.weight", fill_ssmax_s      },
    { "ssm_a",        fill_ssm_a        },
    { "_resid_",      fill_resid_gate   },
    { "exp_probs_b",  fill_exp_probs_b  },
    { "ffn.act",      fill_ffn_act      },
    { "rope_freqs",   fill_rope_factors },
    { "rope_factors", fill_rope_factors },
};

static void set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    const tensor_data_params & params = *(const tensor_data_params *) userdata;

    tensor_filler fill = fill_normal;
    for (const auto & filler : TENSOR_FILLERS) {
        if (strstr(tensor->name, filler.match) != nullptr) {
            fill = filler.fill;
            break;
        }
    }

    std::vector<float> tmp(ggml_nelements(tensor));
    fill(tmp, tensor->name, params);

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp16(tmp.size());
        for (size_t i = 0; i < tmp.size(); i++) {
            tmp16[i] = ggml_fp32_to_fp16(tmp[i]);
        }
        ggml_backend_tensor_set(tensor, tmp16.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("fatal error");
    }
}

static void usage(char ** argv) {
    LOG("Usage: %s [options]\n\n", argv[0]);
    LOG("Options:\n");
    LOG("  -a, --arch <arch|regex>  Run only matching LLM architectures (default: all supported)\n");
    LOG("  -s, --seed <seed>        Set the random seed for tensor initialization and token generation\n");
    LOG("  -d, --stdev <stdev>      Set the standard deviation of the tensor initialization distribution (default: 0.1f)\n");
    LOG("  -o, --out <dir>          Save generated test models to <dir> instead of running backend tests\n");
    LOG("  -v <N>                   Set log verbosity level\n");
    LOG("  -b, --backend <backend>  Run only on the given backend device\n");
#ifdef TEST_LLAMA_ARCHS_INTERNAL
    LOG("      --test-mtp-ubatch-sync   Run the Bee MTP ubatch sync regression\n");
    LOG("      --test-mtp-request-reset Run the Bee MTP request reset regression\n");
    LOG("      --test-mtp-kvarn-routing Run the Bee MTP KVarN routing regression\n");
    LOG("      --test-kvarn-state-restore Run the Bee KVarN self-contained state restore regression\n");
    LOG("      --test-hybrid-iswa-kvarn Run the Bee hybrid iSWA KVarN regression\n");
    LOG("      --test-qsa-exact-tail Run the QSA body/exact mask regression\n");
    LOG("      --test-qsa-kv-rows    Run the QSA compact kv_rows E2E parity regression\n");
    LOG("      --test-kvarn-tier     Run tiered KVarN4 vs resident KVarN4 parity/eviction/tail/checkpoint test\n");
    LOG("      --test-qsa-packed-verify Run the QSA tiered packed/verify/rollback oracle regression\n");
#endif
    LOG("  --rpc <endpoints>        Add RPC servers (comma-separated host:port), must precede -b\n");
    LOG("  --kv-shift               Check K-shift against a decode at the shifted positions (CPU only)\n");
    LOG("  -h, --help               Show this help message\n\n");
    LOG("Examples:\n");
    LOG("  %s\n", argv[0]);
    LOG("  %s -a qwen35moe\n", argv[0]);
    LOG("  %s -a deepseek4 -o tests/test-models/\n", argv[0]);
    LOG("  %s -a cohere2moe -v 5\n", argv[0]);
}

static std::vector<llama_token> get_tokens(const uint32_t n_tokens, const uint32_t n_vocab, const size_t seed){
    std::mt19937 gen(seed);
    std::uniform_int_distribution<> dis(0, n_vocab - 1);
    std::vector<llama_token> ret;
    ret.reserve(n_tokens);
    for (uint32_t i = 0; i < n_tokens; i++) {
        ret.push_back(dis(gen));
    }
    return ret;
}

// MoE archs that are also tested with the experts in host memory
static bool host_experts_test(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_DEEPSEEK2:
            return true;
        default:
            return false;
    }
}

// writes arch-resolved GGUF keys into the fixture context, the test-side equivalent of llama_model_saver
struct kv_writer {
    struct gguf_context * gguf_ctx;
    const llm_arch        arch;

    kv_writer(enum llm_arch arch, struct gguf_context * gguf_ctx) : gguf_ctx(gguf_ctx), arch(arch) {}

    void add_kv(enum llm_kv key, uint32_t     value) { gguf_set_val_u32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, int32_t      value) { gguf_set_val_i32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, uint64_t     value) { gguf_set_val_u64 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, float        value) { gguf_set_val_f32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, bool         value) { gguf_set_val_bool(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, const char * value) { gguf_set_val_str (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }

    template <typename T>
    void add_kv(enum llm_kv key, const std::vector<T> & value) {
        if (value.empty()) {
            return;
        }
        if (std::is_same<T, uint32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT32, value.data(), value.size());
        } else if (std::is_same<T, int32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_INT32, value.data(), value.size());
        } else if (std::is_same<T, uint64_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT64, value.data(), value.size());
        } else if (std::is_same<T, float>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_FLOAT32, value.data(), value.size());
        } else {
            GGML_ABORT("fatal error");
        }
    }

    void add_kv(enum llm_kv key, const std::vector<std::string> & value) {
        std::vector<const char *> tmp(value.size());
        for (size_t i = 0; i < value.size(); ++i) {
            tmp[i] = value[i].c_str();
        }
        gguf_set_arr_str(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), tmp.data(), tmp.size());
    }
};

static gguf_context_ptr get_gguf_ctx(const llm_arch arch, const bool moe, const bool mtp = false, const uint32_t n_layer_min = 0) {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer ms(arch, ret.get());
    const uint32_t n_ctx = 256;

    uint32_t n_vocab = 128;
    uint32_t n_embd  = 256;
    uint32_t n_head  = 2;
    uint32_t n_ff    = 384;
    uint32_t n_layer = 2;
    if (arch == LLM_ARCH_LLAMA4) {
        n_layer = 4; // hparams.n_no_rope_layer_step is hard-coded to 4
    } else if (arch == LLM_ARCH_MAION_CODER) {
        n_head = 4;
        n_layer = 4; // dense and MoE layers, each with local and full attention
    } else if (arch == LLM_ARCH_GEMMA4) {
        // TODO: expand coverage to both GQA and MQA (see https://github.com/ggml-org/llama.cpp/pull/31401#pullrequestreview-5710165130)
        n_head = 4;
        n_layer = 10; // last 5 layers reuse KV, both SWA and full attention
    } else if (arch == LLM_ARCH_GEMMA3N) {
        n_embd = 64;
        n_head = 1;
        n_ff   = 96;
        n_layer = 22; // hparams.n_layer_kv_from_start = 20 is hardcoded
    } else if (arch == LLM_ARCH_LFM3) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_DEEPSEEK4) {
        // head size 64 so that GPU flash attention kernels support the model
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 4;
    } else if (arch == LLM_ARCH_DEEPSEEK41) {
        // window-only, Engram, ratio-2 and ratio-1 sources, top-k reuse and a candidate-masked index layer
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 6;
    } else if (arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_LAGUNA) {
        n_embd = 160; // exercise per-head tensor split granularity with head size 80
    } else if (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_MINICPM5_MOE || arch == LLM_ARCH_RICURSIVE) {
        n_head = 4;
    } else if (arch == LLM_ARCH_LIMITE) {
        n_head  = 4;
        n_layer = 4; // dense connections on the last two layers
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_RAON1_MINI
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_HY_V4_FLASH
            || arch == LLM_ARCH_XING4_0) {
        n_embd = 128;
        n_head = 1;
        n_ff   = 192;
        if (arch == LLM_ARCH_MISTRAL_LARGE4) {
            n_layer = 4; // cover NoPE, shared indexer and KV sharing layers
        }
        if (arch == LLM_ARCH_HY_V4_FLASH) {
            n_layer = 4; // dense + MoE across both sparse and sliding attention layers
        }
    } else if (arch == LLM_ARCH_GLM5_NEXT) {
        // several heads so that -sm tensor can split them and the MLA flash attention has GQA > 1
        n_embd = 128;
        n_head = 16;
        n_ff   = 192;
    } else if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_METIS16) {
        n_layer = 4; // 2 passes over 2 physical layers, one attention and one Mamba-2
    } else if (arch == LLM_ARCH_CHAMELEON) {
        n_vocab = 10240;
    } else if (arch == LLM_ARCH_QWEN3TTS) {
        //n_vocab = 4096; // must be >= the hard-coded codec head size (3072)
        n_vocab = 3072; // TODO: should be 4096, but user code cannot get `n_vocab_out` yet [TAG_LLAMA_N_VOCAB_OUT]
    } else if (arch == LLM_ARCH_HRM_TEXT) {
        n_layer = 6; // 1 layer per stack x 2 h-cycles x (2 l-cycles + 1) cache slots
    } else if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        n_embd  = 128;
        n_head  = 4;
        n_ff    = 24;
        n_layer = 3;
    }

    uint32_t n_head_kv = n_head;
    if (arch == LLM_ARCH_QWEN3) {
        n_head_kv = 1; // MQA coverage
    } else if (arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_MAION_CODER ||
            arch == LLM_ARCH_KOLIBRI1 || arch == LLM_ARCH_LIMITE || arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_RICURSIVE ||
            arch == LLM_ARCH_ZAYA1 || arch == LLM_ARCH_MINICPM5_MOE) {
        n_head_kv = 2; // GQA coverage
    }
    if (arch == LLM_ARCH_BEAM) {
        n_head    = 4;
        n_head_kv = 2;
        n_layer   = 4;
    }
    n_layer = std::max(n_layer, n_layer_min);
    const uint32_t n_embd_head = (arch == LLM_ARCH_MINICPM5_MOE ? 2 : 1) * n_embd / n_head;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,      llama_arch_name(arch));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,            n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,          n_embd);
    ms.add_kv(LLM_KV_FEATURES_LENGTH,           n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,               n_layer);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT, uint32_t(1));
    if (mtp) {
        ms.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS, uint32_t(1));
    }

    if (arch == LLM_ARCH_K2_HORIZON) {
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_FAST, 128.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,   4.0f);
    }

    if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        std::vector<uint32_t> n_ff_per_layer;
        n_ff_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_ff_per_layer.push_back(il <= 1 ? 0 : n_ff);
        }
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff_per_layer);
    } else {
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_USE_PARALLEL_RESIDUAL,   false);
    ms.add_kv(LLM_KV_LOGIT_SCALE,             1.0f);
    ms.add_kv(LLM_KV_TIME_MIX_EXTRA_DIM,      uint32_t(64));
    ms.add_kv(LLM_KV_TIME_DECAY_EXTRA_DIM,    uint32_t(128));
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, uint32_t(2));

    if (arch == LLM_ARCH_PLAMO2 || arch == LLM_ARCH_JAMBA || arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE ||
            arch == LLM_ARCH_GRANITE_HYBRID || arch == LLM_ARCH_LFM2 || arch == LLM_ARCH_LFM2MOE || arch == LLM_ARCH_LFM3 ||
            arch == LLM_ARCH_KIMI_LINEAR || arch == LLM_ARCH_BAILINGMOE3 || arch == LLM_ARCH_KIMI_K3 || arch == LLM_ARCH_KIMI_K31 ||
            arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_HY_V4_FLASH || arch == LLM_ARCH_RAON1_MINI
            ) {
        GGML_ASSERT(n_layer >= 2);
        std::vector<uint32_t> n_head_per_layer;
        n_head_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            // hy_v4_flash: the odd layers are sliding-window, with twice the heads
            n_head_per_layer.push_back(arch == LLM_ARCH_HY_V4_FLASH
                    ? (il % 2 ? 2*n_head : n_head)
                    : (il == 1 ? 0 : n_head));
        }
        // GLM5 next KDA heads come from the uniform head count, only head_count_kv is per layer.
        if (arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_RAON1_MINI) {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
            // the MLA cache holds one latent head
            for (uint32_t & n : n_head_per_layer) {
                n = std::min(n, uint32_t(1));
            }
        } else {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head_per_layer);
        }
        if (arch == LLM_ARCH_HY_V4_FLASH) {
            // MLA-as-MQA: one latent KV head on every layer, whatever the query head count
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, uint32_t(1));
        } else {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_per_layer);
        }
    } else if (arch == LLM_ARCH_METIS16) {
        // the layer types repeat in every pass
        std::vector<uint32_t> n_head_kv_per_layer;
        n_head_kv_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_head_kv_per_layer.push_back(il % 2 == 0 ? n_head_kv : 0);
        }
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_kv_per_layer);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) ? uint32_t(1) : n_head_kv);
    }

    ms.add_kv(LLM_KV_ATTENTION_MAX_ALIBI_BIAS, 8.0f);
    if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,   n_embd_head/2);
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_RAON1_MINI
            || arch == LLM_ARCH_GLM5_NEXT
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_HY_V4_FLASH
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_XING4_0) {
        // GLM5 next MLA is nope only, the cache row is the compressed latent alone.
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(512) : uint32_t(576));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,     uint32_t(512));
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(0) : uint32_t(64));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, uint32_t(128));
        if (arch == LLM_ARCH_DOTS3NOTE) {
            // SWA layers reuse the same MLA geometry as the full layers in this fixture
            ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,       uint32_t(576));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA_SWA,   uint32_t(192));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA_SWA, uint32_t(128));
            ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,             10000.0f);
            // indexer on the full-attention layers (inverse of the swa pattern)
            std::vector<uint32_t> indexer_types;
            indexer_types.reserve(n_layer);
            for (uint32_t il = 0; il < n_layer; il++) {
                indexer_types.push_back(il % 2 ? 0 : 1);
            }
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
        }
    } else if (arch == LLM_ARCH_MINIMAX_M3) {
        // partial rotary: n_rot must not exceed the indexer key length (64)
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       uint32_t(64));
    }
    if (arch == LLM_ARCH_SENSENOVA_U1) {
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SPATIAL, 10000.0f);
    }

    if (arch == LLM_ARCH_XING4_0) {
        // Manifold-Constrained Hyper-Connections (MHC) multi-residual-stream blocks
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,               uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(20));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,             1e-6f);
    }
    ms.add_kv(LLM_KV_ATTENTION_CLAMP_KQV,              1.0f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,      1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LATENT_NORM_RMS_EPS,    1e-6f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_GROUPS,       uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,            (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) ? uint32_t(64) : uint32_t(512));
    // DFlash uses the presence of KV_LORA_RANK to select a latent DSpark
    // architecture. Dense DFlash/LiliCorr fixtures must not advertise MLA.
    if (arch != LLM_ARCH_DFLASH) {
        ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK, uint32_t(512));
    }
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT, uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,         n_ctx/8);

    if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>{1, 1, 0, 0});
    } else if (arch == LLM_ARCH_GEMMA4) {
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,      n_embd/2);
        ms.add_kv(LLM_KV_ATTENTION_SHARED_KV_LAYERS,      uint32_t(5));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,        n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,      n_embd_head);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,              10000.0f);
        // SWA pattern: every 5th layer is full attention (matches E2B layer_types)
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back((il + 1) % 5 != 0);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
    } else if (arch == LLM_ARCH_COHERE2MOE || arch == LLM_ARCH_MIMO2 || arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_SPARK2_5 ||
            arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_GRANITE_SWA || arch == LLM_ARCH_DOTS3NOTE ||
            arch == LLM_ARCH_KOLIBRI1 || arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_FLINT || arch == LLM_ARCH_AION || arch == LLM_ARCH_BEAM || arch == LLM_ARCH_ERGO || arch == LLM_ARCH_RICURSIVE || arch == LLM_ARCH_DOMYN_EDGE ||
            arch == LLM_ARCH_HY_V4_FLASH) {
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back(il % 2);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
        if (arch == LLM_ARCH_FLINT || arch == LLM_ARCH_DOMYN_EDGE) {
            ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN, pattern);
        }
        if (arch == LLM_ARCH_DOMYN_EDGE) {
            // SWA (rope) layers use a smaller head dim than the full-attention (nope) layers
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,   n_embd_head/2);
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, n_embd_head/2);
            ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT_SWA, n_embd_head/2);
        }
    } else if (arch == LLM_ARCH_LFM3) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>({0, 0, 1}));
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,               10000.0f);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(2));
    }

    if (arch == LLM_ARCH_MUSE_SPARK) {
        ms.add_kv(LLM_KV_POST_NORM_EPS,           1e-5f);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,      10000.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING, 30.0f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,         n_embd/2);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_KOLIBRI1 || arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, false);
    }

    if (arch == LLM_ARCH_RAON1_MINI) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON, 1e-5f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
    }

    // MSA requires one indexer head per GQA (KV) head, unlike the DSA archs where the
    // indexer head count is independent of the main attention head count.
    if (arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,    uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,  1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK, uint32_t(8));
        // without this the QSA layers fall back to dense and go uncovered
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, std::vector<uint32_t>(n_layer, 4));

        // has_cell_ext() needs ple_n_heads here: the indexer cache serializes no ext without it
        const uint32_t ple_ngram_size      = 3;
        const uint32_t ple_heads_per_ngram = 2;
        const uint32_t ple_n_heads         = (ple_ngram_size - 1)*ple_heads_per_ngram;
        GGML_ASSERT(n_embd % ple_n_heads == 0);
        const uint32_t ple_head_dim = n_embd/ple_n_heads;

        std::vector<uint64_t> ple_head_offsets(ple_n_heads);
        std::vector<uint64_t> ple_head_vocab_sizes(ple_n_heads, n_vocab);
        for (uint32_t h = 0; h < ple_n_heads; h++) {
            ple_head_offsets[h] = uint64_t(h)*n_vocab;
        }

        // the PLE history lives in the recurrent cache, so it must sit on a linear attention layer
        ms.add_kv(LLM_KV_PLE_LAYERS,                  std::vector<uint32_t>({ 0 }));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,              ple_ngram_size);
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,         ple_heads_per_ngram);
        ms.add_kv(LLM_KV_PLE_CONV_KERNEL,             uint32_t(4));
        ms.add_kv(LLM_KV_PLE_EOS_TOKEN_ID,            uint32_t(0));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  ple_head_dim);
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,       std::vector<uint64_t>({ 1, 3, 5 }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,            ple_head_offsets);
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,        ple_head_vocab_sizes);
    }

    // minimax-m3 keeps one indexer head per GQA head; the rest use a fixed 64 to match the fused
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,   arch == LLM_ARCH_MINIMAX_M3 ? n_head : uint32_t(64));
    // qwen4exp ropes indexer keys with the main rotary width, so its head can't be < n_rot
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,
              arch == LLM_ARCH_QWEN4EXP ? n_embd_head : uint32_t(128));

    // note: using a realistic top-k here makes the results unstable and hard to match between CPU and GPU
    //       a large value makes things deterministic since all data is selected by the indexer
    //ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(131072));

    ms.add_kv(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,   uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL,        uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, true);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS, uint32_t(1));
    // mrope sections count rope pairs; Ling 3.0 VL files carry [t, h, w] sections
    // summing to n_rot / 2 (n_rot is 64 in this fixture)
    if (arch == LLM_ARCH_BAILINGMOE3) {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({8, 12, 12, 0}));
    } else if (arch == LLM_ARCH_HY_V4_FLASH) {
        // the published files carry the VL sections, so the text model runs the M-RoPE path
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({12, 10, 10, 0}));
    } else {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({n_embd_head/4, n_embd_head/4, n_embd_head/4, n_embd_head/4}));
    }

    if (arch == LLM_ARCH_HY_V4) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,     uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,   1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,        true);
        // layer 0 must own an indexer, the odd layers share it
        std::vector<uint32_t> indexer_types;
        indexer_types.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            indexer_types.push_back(il % 2 ? 0 : 1);
        }
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
    }

    if (arch == LLM_ARCH_HY_V4_FLASH) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,     uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,   1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,        true);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,         10000.0f);
        // the indexer lives on the non-SWA layers, the even ones here
        {
            std::vector<uint32_t> indexer_types;
            indexer_types.reserve(n_layer);
            for (uint32_t il = 0; il < n_layer; il++) {
                indexer_types.push_back(il % 2 ? 0 : 1);
            }
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
        }
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(96));

        // one Engram module on layer 1, the head offsets are the running sum of the bucket counts
        {
            // the loader reads the bucket ranges as u64 arrays
            const std::vector<uint64_t> primes = {7, 11, 13, 17};
            std::vector<uint64_t> offsets;
            uint64_t base = 0;
            for (uint64_t p : primes) {
                offsets.push_back(base);
                base += p;
            }
            ms.add_kv(LLM_KV_PLE_LAYERS,                  std::vector<uint32_t>({1}));
            ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,              uint32_t(3));
            ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,         uint32_t(2));
            ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  uint32_t(32));
            // n_modules * ngram_size multipliers, odd as the reference derives them
            ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,       std::vector<uint64_t>({3, 5, 7}));
            ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,            offsets);
            ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,        primes);
            ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID,         uint32_t(1));
            std::vector<int32_t> token_map(n_vocab);
            for (uint32_t t = 0; t < n_vocab; t++) {
                token_map[t] = (int32_t) t;
            }
            ms.add_kv(LLM_KV_ENGRAM_TOKEN_MAP,            token_map);
        }
    }

    if (arch == LLM_ARCH_MISTRAL_LARGE4) {
        // layer 3 reads the KV cache of layer 2, both are NoPE
        ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN,     std::vector<uint32_t>({1, 1, 0, 0}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES,    std::vector<uint32_t>({1, 0, 1, 1}));
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_MAP,    std::vector<uint32_t>({0, 1, 2, 2}));
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,    30.0f);
    }

    if (arch == LLM_ARCH_DEEPSEEK4) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 4, 128}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
    }

    if (arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 2, 2, 1, 1}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_LAYERS,            std::vector<uint32_t>({2, 4}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_SOURCE_LAYERS,       std::vector<uint32_t>({2, 4, 5}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_SOURCE_LAYER, int32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS, uint32_t(4096));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE,   uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
        std::vector<int32_t> token_map(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) {
            token_map[i] = (int32_t) (i % 61);
        }
        ms.add_kv(LLM_KV_PLE_LAYERS,                   std::vector<uint32_t>({1, 3}));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,               uint32_t(3));
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,          uint32_t(2));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,   uint32_t(64));
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,        std::vector<uint64_t>({ 76632096046245ull, 4839876093313ull, 35959672319349ull,
                                                                               67716810739261ull, 51510806800915ull, 30921347202721ull }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,             std::vector<uint64_t>({0, 101, 204, 311, 420, 533, 660, 791}));
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,         std::vector<uint64_t>({101, 103, 107, 109, 113, 127, 131, 137}));
        ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID,          uint32_t(2));
        ms.add_kv(LLM_KV_ENGRAM_TOKEN_MAP,             token_map);
    }

    if (arch == LLM_ARCH_HRM_TEXT) {
        // 6 cache slots alias 2 physical blocks: 1 low-stack layer + 1 high-stack layer
        ms.add_kv(LLM_KV_HRM_LAYERS_PER_STACK, uint32_t(1));
        ms.add_kv(LLM_KV_HRM_H_CYCLES,         uint32_t(2));
        ms.add_kv(LLM_KV_HRM_L_CYCLES,         uint32_t(2));
    }

    if (arch == LLM_ARCH_MAPLE) {
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP, 7.0f);
    }

    if (arch == LLM_ARCH_RICURSIVE) {
        std::vector<float> swiglu_clamp;
        swiglu_clamp.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            // the random weight scales keep the FFN activations small, a small limit still clamps so the roundtrip checks the per-layer values
            swiglu_clamp.push_back(il % 3 == 1 ? 0.0f : 1e-3f);
        }
        ms.add_kv(LLM_KV_EMBEDDING_SCALE, 16.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP,    swiglu_clamp);
    }

    if (arch == LLM_ARCH_METIS16) {
        ms.add_kv(LLM_KV_METIS_PASS_COUNT,               uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,         uint32_t(4));
        ms.add_kv(LLM_KV_METIS_MEMORY_LENGTH,            uint32_t(64));
        ms.add_kv(LLM_KV_METIS_ROUTE_LENGTH,             uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_PASS_LORA_RANK,       uint32_t(8));
        ms.add_kv(LLM_KV_METIS_CONTINUATION_LOGIT_LIMIT, 4.0f);
        ms.add_kv(LLM_KV_SSM_NORM_EPS,                   1e-5f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,                n_embd/2);
    }

    if (arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_ATTENTION_SCALE,             0.1f);
        ms.add_kv(LLM_KV_ATTENTION_XSA_EPS,           1e-4f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SIGMOID_CAPPING, std::vector<float>({23.0f, 5.0f, 7.5f}));
        ms.add_kv(LLM_KV_MUDD_FEED_FORWARD_LENGTH,    uint32_t(8));
        ms.add_kv(LLM_KV_MUDD_TAP_COUNT,              uint32_t(2));
        ms.add_kv(LLM_KV_MUDD_TAP_INDICES,            std::vector<int32_t>({-1, -1, -1, -1, 0, 2, 1, 3}));
    }

    if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        const bool loop = arch == LLM_ARCH_INKLING2_LOOP;
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_LENGTH,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_EXTENT,   uint32_t(16));
        ms.add_kv(LLM_KV_ATTENTION_QK_CLIP,           0.25f);
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_CLIP,     0.1f);
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_FLOOR,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_ALPHA,   0.1f);
        ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(2));
        if (loop) {
            // prelude 0, core 1, coda 2; the loader adds slot 3 for the second pass over the core
            ms.add_kv(LLM_KV_LOOP_START,     uint32_t(1));
            ms.add_kv(LLM_KV_LOOP_END,       uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_COUNT,     uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_GATE_RANK, uint32_t(8));
            ms.add_kv(LLM_KV_LOOP_VARYING,   false);
        }
        ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(4));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab + 2);
        ms.add_kv(LLM_KV_VOCAB_SIZE_UNPADDED,         n_vocab);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        0.2f);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 0.3f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,        8.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     30.0f);
        ms.add_kv(LLM_KV_EXPERT_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,           uint32_t(2));
        std::vector<bool> pattern(n_layer);
        for (uint32_t i = 0; i < n_layer; ++i) {
            pattern[i] = i % 2 == 0;
        }
        std::vector<uint8_t> values(pattern.begin(), pattern.end());
        gguf_set_arr_data(ret.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(), GGUF_TYPE_BOOL, values.data(), values.size());
    }

    // dummy tokenizer: token ids are derived from fixed-size chunks and detokenized as hex ids
    {
        std::vector<std::string> tokenizer_list(n_vocab);
        std::vector<float>       tokenizer_scores(n_vocab, 0.0f);

        ms.add_kv(LLM_KV_TOKENIZER_MODEL,         "test");
        for (uint32_t i = 0; i < n_vocab; i++) {
            tokenizer_list[i] = "tok_" + std::to_string(i);
        }
        ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokenizer_list);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, tokenizer_scores);
    }

    // ms.add_kv(LLM_KV_DENSE_2_FEAT_OUT,     n_embd);
    // ms.add_kv(LLM_KV_DENSE_3_FEAT_IN,      n_embd);

    if (moe) {
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff / 2);  // distinct from n_ff so a saver key-clobber surfaces on reload
        // a latent width distinct from n_ff_exp catches a transposed routed_down / routed_up
        ms.add_kv(LLM_KV_EXPERT_LATENT_LENGTH,       arch == LLM_ARCH_HY_V4_FLASH ? uint32_t(64) : n_ff);
        ms.add_kv(LLM_KV_INTERLEAVE_MOE_LAYER_STEP,  uint32_t(2));
        // with more experts than a ubatch uses, the copy of the used experts in host memory skips some of them
        ms.add_kv(LLM_KV_EXPERT_COUNT,               uint32_t(host_experts_test(arch) ? 64 : arch == LLM_ARCH_CLOVER_MOE ? 4 : 2));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,          uint32_t(arch == LLM_ARCH_ZAYA1 ? 1 : 2)); // ZAYA routes top-1
        ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,        uint32_t(1));

        uint32_t gating_func = 2;
        switch (arch) {
            case LLM_ARCH_MELLUM:
                gating_func = 1;
                break;
            case LLM_ARCH_DEEPSEEK4:
            case LLM_ARCH_DEEPSEEK41:
                gating_func = 4;
                break;
            default:
                break;
        }

        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,         gating_func); // sigmoid : softmax : sqrtsoftplus
        ms.add_kv(LLM_KV_EXPERT_GROUP_SCALE,         1.0f);
        ms.add_kv(LLM_KV_EXPERTS_PER_GROUP,          uint32_t(1));
        if (arch == LLM_ARCH_FLINT) {
            ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        }
        if (arch == LLM_ARCH_K2_HORIZON) {
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_COUNT,      uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_USED_COUNT, uint32_t(2));
        }
    }

    if (arch == LLM_ARCH_MINICPM5_MOE) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 3.66f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,  true);
    }

    if (arch == LLM_ARCH_BEAM) {
        ms.add_kv(LLM_KV_EXPERT_COUNT,            uint32_t(8));
        ms.add_kv(LLM_KV_EXPERT_GROUP_COUNT,      uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_GROUP_USED_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_ERGO) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,  true);
    }

    if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE, n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, std::vector<uint32_t>{n_ff, n_ff / 2, n_ff, n_ff});
    }

    if (arch == LLM_ARCH_ZONOS3) {
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,            n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_POSNET_EMBEDDING_LENGTH,   n_embd);
    ms.add_kv(LLM_KV_POSNET_BLOCK_COUNT,        n_layer);
    ms.add_kv(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, n_embd);
    ms.add_kv(LLM_KV_CONVNEXT_BLOCK_COUNT,      n_layer);
    ms.add_kv(LLM_KV_XIELU_ALPHA_N,             1.0f);
    ms.add_kv(LLM_KV_XIELU_ALPHA_P,             1.0f);
    ms.add_kv(LLM_KV_XIELU_BETA,                1.0f);
    ms.add_kv(LLM_KV_XIELU_EPS,                 1.0e-7f);
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,            arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_CLOVER_MOE || arch == LLM_ARCH_ZONOS3 ? 256 : 2*n_embd);
    ms.add_kv(LLM_KV_ROUTER_HIDDEN_SIZE,        n_embd);
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,           uint32_t(arch == LLM_ARCH_ZAYA1 ? 2 : 4)); // ZAYA CCA convs have kernel 2
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,            uint32_t(128));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,        n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,           arch == LLM_ARCH_PLAMO2 ? 0 : uint32_t(2));
    ms.add_kv(LLM_KV_KDA_HEAD_DIM,              uint32_t(128));
    ms.add_kv(LLM_KV_KDA_SAFE_GATE,             true);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,      -5.0f);
    if (arch == LLM_ARCH_BAILINGMOE3) {
        std::vector<float> clamp_exp;
        std::vector<float> clamp_shexp;
        for (uint32_t il = 0; il < n_layer; il++) {
            clamp_exp  .push_back(il % 2 ? 4.0f : 0.0f);
            clamp_shexp.push_back(il % 2 ? 5.0f : 0.0f);
        }
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,   clamp_exp);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_SHEXP, clamp_shexp);
    }
    ms.add_kv(LLM_KV_WKV_HEAD_SIZE,               n_embd/n_head);
    ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(3));
    ms.add_kv(LLM_KV_RESIDUAL_SCALE,              3.5565588200778455f);
    // the inkling2_loop core boundaries must be multiples of the block size
    ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(arch == LLM_ARCH_INKLING2_LOOP ? 1 : 12));
    ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        4.0f);
    ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 25.0f);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,        -5.0f);

    for (uint32_t il = 0; il < n_layer; il++) {
        ggml_tensor t;
        memset(&t, 0, sizeof(ggml_tensor));
        t.type = GGML_TYPE_F16;
        ggml_format_name(&t, "conv%" PRIu32 "d.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv1.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv2.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "convnext.%" PRIu32 ".dw.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
    }
    return ret;
}

static bool silent_model_load_progress(float /*progress*/, void * /*user_data*/) {
    return true;
}

static std::string get_tmp_gguf_path() {
    static size_t id = 0;
    return (std::filesystem::temp_directory_path() / ("test-llama-archs-" + std::to_string(++id) + ".gguf")).string();
}

static llama_model_ptr get_model(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr, bool pos_invariant = false) {
    GGML_ASSERT((gguf_ctx == nullptr) != (file == nullptr));
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    std::vector<ggml_backend_dev_t> devs_copy = devs;
    devs_copy.push_back(nullptr);
    model_params.devices = devs_copy.data();
    model_params.split_mode = split_mode;
    model_params.tensor_buft_overrides = tensor_buft_overrides;

    tensor_data_params tensor_params = { seed, stdev, pos_invariant };
    llama_model_ptr model(gguf_ctx != nullptr ?
        llama_model_init_from_user(gguf_ctx, set_tensor_data, &tensor_params, model_params) :
        llama_model_load_from_file_ptr(file, test_model_load_params(model_params)));
    if (!model) {
        throw std::runtime_error("failed to create llama model");
    }
    return model;
}

static std::pair<llama_model_ptr, llama_context_ptr> get_model_and_ctx(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER, bool encode = false,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr, const size_t moe_cache_size = 0) {
    llama_model_ptr model = get_model(gguf_ctx, file, seed, stdev, devs, split_mode, tensor_buft_overrides);

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 0;
    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;
    if (!encode) {
        ctx_params.n_ubatch = 64;
    }
    if (moe_cache_size > 0) {
        // the MoE cache is only used for small ubatches
        ctx_params.moe_cache_size = moe_cache_size;
        ctx_params.n_ubatch = 2;
    }

    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    return std::make_pair(std::move(model), std::move(lctx));
}

#ifdef TEST_LLAMA_ARCHS_INTERNAL
static bool mtp_sync_test_decode(llama_model * model, uint32_t n_ubatch) {
    const int32_t n_tokens = 4;
    const int32_t n_embd   = llama_model_n_embd_out(model);

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 8;
    ctx_params.n_batch = n_tokens;
    ctx_params.n_ubatch = n_ubatch;
    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;

    llama_context_ptr ctx(llama_init_from_model(model, ctx_params));
    if (!ctx) {
        throw std::runtime_error("failed to create MTP context");
    }

    std::vector<llama_token> token(n_tokens);
    std::vector<float> embd((size_t) n_tokens * n_embd, 1.0e-2f);
    std::vector<llama_pos> pos(n_tokens);
    std::vector<int32_t> n_seq_id(n_tokens, 1);
    std::vector<llama_seq_id> seq_id_data(n_tokens, 0);
    std::vector<llama_seq_id *> seq_id(n_tokens);
    std::vector<int8_t> logits(n_tokens, 0);

    for (int32_t i = 0; i < n_tokens; ++i) {
        token[i] = i;
        pos[i] = i;
        seq_id[i] = &seq_id_data[i];
    }
    logits.back() = 1;

    llama_batch batch = {
        /*.n_tokens =*/ n_tokens,
        /*.token    =*/ token.data(),
        /*.embd     =*/ embd.data(),
        /*.pos      =*/ pos.data(),
        /*.n_seq_id =*/ n_seq_id.data(),
        /*.seq_id   =*/ seq_id.data(),
        /*.logits   =*/ logits.data(),
    };

    llama_perf_context_reset(ctx.get());
    const int32_t ret = llama_decode(ctx.get(), batch);
    if (ret != 0) {
        throw std::runtime_error("failed to decode MTP batch");
    }

    // MTP must finish and account for all queued tokens before returning,
    // regardless of whether the batch required one or multiple ubatches.
    return llama_perf_context(ctx.get()).n_p_eval >= n_tokens;
}

static int test_mtp_ubatch_sync(const size_t seed) {
    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN35, false, true);
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    model_params.load_mtp = true;

    tensor_data_params tensor_params = { seed, 0.1f };
    llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tensor_params, model_params));
    if (!model) {
        throw std::runtime_error("failed to create MTP model");
    }

    if (!mtp_sync_test_decode(model.get(), 2)) {
        fprintf(stderr, "MTP ubatches were not synchronized\n");
        return 1;
    }
    if (!mtp_sync_test_decode(model.get(), 4)) {
        fprintf(stderr, "single MTP ubatch was not synchronized\n");
        return 1;
    }

    return 0;
}

static int test_mtp_request_reset(const size_t seed) {
    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN35, false, true);
    // Two trunk layers (recurrent + attention) followed by the MTP block.
    gguf_set_val_u32(gguf_ctx.get(), "qwen35.block_count", 3);
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    model_params.load_mtp = true;

    tensor_data_params tensor_params = { seed, 0.1f };
    llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tensor_params, model_params));
    if (!model) {
        throw std::runtime_error("failed to create MTP model");
    }

    llama_context_params target_params = llama_context_default_params();
    target_params.n_ctx = 8;
    target_params.n_batch = 4;
    target_params.n_ubatch = 4;
    llama_context_ptr ctx_tgt(llama_init_from_model(model.get(), target_params));
    if (!ctx_tgt) {
        throw std::runtime_error("failed to create target context");
    }

    llama_context_params draft_params = target_params;
    draft_params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    llama_context_ptr ctx_dft(llama_init_from_model(model.get(), draft_params));
    if (!ctx_dft) {
        throw std::runtime_error("failed to create MTP context");
    }

    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    params.draft.ctx_tgt = ctx_tgt.get();
    params.draft.ctx_dft = ctx_dft.get();
    params.draft.backend_sampling = false;
    common_speculative_ptr spec(common_speculative_init(params, 1));
    if (!spec) {
        throw std::runtime_error("failed to create MTP speculative driver");
    }

    std::vector<uint8_t> state;
    if (!common_speculative_get_state(spec.get(), 0, state)) {
        throw std::runtime_error("failed to read initial MTP state");
    }

    const std::vector<uint8_t> initial_state = state;
    size_t cursor = 0;
    const auto read_u32 = [&]() {
        uint32_t value;
        std::memcpy(&value, state.data() + cursor, sizeof(value));
        cursor += sizeof(value);
        return value;
    };
    const auto read_i32 = [&]() {
        int32_t value;
        std::memcpy(&value, state.data() + cursor, sizeof(value));
        cursor += sizeof(value);
        return value;
    };
    const auto read_u64 = [&]() {
        uint64_t value;
        std::memcpy(&value, state.data() + cursor, sizeof(value));
        cursor += sizeof(value);
        return value;
    };

    const uint32_t magic = read_u32();
    const uint32_t version = read_u32();
    const uint32_t type = read_u32();
    const int32_t seq_id = read_i32();
    const uint64_t payload_size = read_u64();
    const size_t checksum_offset = cursor;
    (void) read_u64();
    const size_t payload_offset = cursor;
    if (magic != 0x43455053 || version != 1 ||
            type != COMMON_SPECULATIVE_TYPE_DRAFT_MTP || seq_id != 0 ||
            payload_offset + payload_size != state.size() || payload_size < 3*sizeof(uint32_t)) {
        throw std::runtime_error("unexpected serialized MTP state format");
    }

    uint32_t width;
    std::memcpy(&width, state.data() + payload_offset + 2*sizeof(uint32_t), sizeof(width));
    if (payload_size != 3*sizeof(uint32_t) + size_t(width)*sizeof(float)) {
        throw std::runtime_error("unexpected serialized MTP state width");
    }
    std::vector<float> stale(width, 1.0f);
    std::memcpy(state.data() + payload_offset + 3*sizeof(uint32_t), stale.data(), stale.size()*sizeof(float));

    uint64_t checksum = 1469598103934665603ULL;
    const auto hash_bytes = [&](const void * ptr, size_t size) {
        const auto * bytes = static_cast<const uint8_t *>(ptr);
        for (size_t i = 0; i < size; ++i) {
            checksum = (checksum ^ bytes[i])*1099511628211ULL;
        }
    };
    hash_bytes(&magic, sizeof(magic));
    hash_bytes(&version, sizeof(version));
    hash_bytes(&type, sizeof(type));
    hash_bytes(&seq_id, sizeof(seq_id));
    hash_bytes(&payload_size, sizeof(payload_size));
    hash_bytes(state.data() + payload_offset, payload_size);
    std::memcpy(state.data() + checksum_offset, &checksum, sizeof(checksum));

    const auto prefill = [&](const std::vector<uint8_t> & carry) {
        llama_memory_clear(llama_get_memory(ctx_tgt.get()), true);
        llama_memory_clear(llama_get_memory(ctx_dft.get()), true);
        if (!common_speculative_set_state(spec.get(), 0, carry)) {
            throw std::runtime_error("failed to initialize MTP carry state");
        }

        common_batch batch(ctx_tgt.get());
        batch.add(1, 0, 0, true);
        batch.add(2, 1, 0, true);
        const bool ok = llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0 &&
                common_speculative_process(spec.get(), batch);
        if (!ok) {
            throw std::runtime_error("failed to prefill MTP request");
        }

        std::vector<uint8_t> pending;
        if (!common_speculative_get_state(spec.get(), 0, pending)) {
            throw std::runtime_error("failed to read prefilled MTP state");
        }
        // Device-row transport replaces host extraction on qualified backends.
        // Compare against the actual final target row on either transport.
        std::vector<float> expected_row(width);
        const float * expected = llama_get_embeddings_nextn_rows(ctx_tgt.get(), 1, 1, expected_row.data())
                ? expected_row.data() : llama_get_embeddings_nextn_ith(ctx_tgt.get(), 1);
        const size_t pending_offset = payload_offset + 3*sizeof(uint32_t);
        if (!expected || std::memcmp(pending.data() + pending_offset, expected, width*sizeof(float)) != 0) {
            throw std::runtime_error("MTP prefill did not retain the final target hidden state");
        }

        // The server (and speculative-simple) calls begin AFTER prompt processing.
        common_speculative_begin(spec.get(), 0, { 1, 2 });
        std::vector<uint8_t> after_begin;
        if (!common_speculative_get_state(spec.get(), 0, after_begin) || after_begin != pending) {
            throw std::runtime_error("MTP begin erased freshly prefilled hidden state");
        }

        // A checkpoint's restored carry is also valid, not previous-request residue.
        if (!common_speculative_set_state(spec.get(), 0, state) ||
                !common_speculative_set_state(spec.get(), 0, pending)) {
            throw std::runtime_error("failed to restore MTP checkpoint carry");
        }
        common_speculative_begin(spec.get(), 0, { 1, 2 });
        if (!common_speculative_get_state(spec.get(), 0, after_begin) || after_begin != pending) {
            throw std::runtime_error("MTP begin erased restored checkpoint carry");
        }

        constexpr auto flags = LLAMA_STATE_SEQ_FLAGS_SELF_CONTAINED;
        const size_t size = llama_state_seq_get_size_ext(ctx_dft.get(), 0, flags);
        std::vector<uint8_t> cache(size);
        if (size == 0 || llama_state_seq_get_data_ext(ctx_dft.get(), cache.data(), size, 0, flags) != size) {
            throw std::runtime_error("failed to save prefilled draft cache");
        }
        return cache;
    };

    const auto fresh = prefill(initial_state);
    const auto reused = prefill(state);
    if (fresh != reused) {
        throw std::runtime_error("previous-request MTP carry contaminated the new prompt's draft cache");
    }

    // Multi-slot (n_seq=2) + depth >= 2 (n_max=3) + bounded h_history rollback + copy_state (#33673)
    {
        llama_context_params tgt2_p = llama_context_default_params();
        tgt2_p.n_ctx = 32;
        tgt2_p.n_batch = 16;
        tgt2_p.n_ubatch = 16;
        tgt2_p.n_seq_max = 2;
        llama_context_ptr ctx_tgt2(llama_init_from_model(model.get(), tgt2_p));
        llama_context_params dft2_p = tgt2_p;
        dft2_p.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        llama_context_ptr ctx_dft2(llama_init_from_model(model.get(), dft2_p));
        if (!ctx_tgt2 || !ctx_dft2) {
            throw std::runtime_error("failed to create multi-slot MTP contexts");
        }

        common_params_speculative sp2;
        sp2.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        sp2.draft.ctx_tgt = ctx_tgt2.get();
        sp2.draft.ctx_dft = ctx_dft2.get();
        sp2.draft.n_max = 3;
        sp2.draft.p_min = 0.0f;
        sp2.draft.backend_sampling = false;
        common_speculative_ptr spec2(common_speculative_init(sp2, 2));
        if (!spec2 || !common_speculative_adaptive_dm_supported(spec2.get()) ||
                common_speculative_mtp_rollback_limit(spec2.get()) == 0) {
            throw std::runtime_error("multi-slot MTP adaptive_dm or rollback_limit check failed");
        }

        // Prefill seq 0 (4 tokens, pos 0..3) and seq 1 (3 tokens, pos 0..2)
        common_batch b_pre(ctx_tgt2.get());
        for (int p = 0; p < 4; ++p) b_pre.add(1 + p, p, 0, true);
        for (int p = 0; p < 3; ++p) b_pre.add(10 + p, p, 1, true);
        if (llama_process(ctx_tgt2.get(), LLAMA_PROCESS_TYPE_DECODE, b_pre.get()) != 0 ||
                !common_speculative_process(spec2.get(), b_pre)) {
            throw std::runtime_error("multi-slot MTP prefill failed");
        }

        std::vector<uint8_t> state_at_pos2;
        // Verify pos 2 hidden row was recorded in seq 0 h_history before pos 3
        common_speculative_begin(spec2.get(), 0, { 1, 2, 3, 4 });
        common_speculative_begin(spec2.get(), 1, { 10, 11, 12 });

        llama_tokens prompt0 = { 1, 2, 3, 4 };
        llama_tokens prompt1 = { 10, 11, 12 };
        llama_tokens out0, out1;
        {
            auto & dp0 = common_speculative_get_draft_params(spec2.get(), 0);
            dp0.drafting = true; dp0.n_max = 3; dp0.pos0 = 4; dp0.id_last = 5; dp0.prompt = &prompt0; dp0.result = &out0;
            auto & dp1 = common_speculative_get_draft_params(spec2.get(), 1);
            dp1.drafting = true; dp1.n_max = 3; dp1.pos0 = 3; dp1.id_last = 13; dp1.prompt = &prompt1; dp1.result = &out1;
        }
        common_speculative_draft(spec2.get());
        if (out0.size() != 3 || out1.size() != 3) {
            throw std::runtime_error("multi-slot MTP depth>=2 draft did not emit 3 tokens per slot");
        }

        // Remove speculative draft KV before verification catch-up (like server-context)
        llama_memory_seq_rm(llama_get_memory(ctx_dft2.get()), 0, 4, -1);
        llama_memory_seq_rm(llama_get_memory(ctx_dft2.get()), 1, 3, -1);

        // Multi-slot verification batch + partial accept (seq 0 accepts 1, seq 1 accepts 2)
        common_batch b_ver(ctx_tgt2.get());
        b_ver.add(5, 4, 0, true);
        b_ver.add(out0[0], 5, 0, true);
        b_ver.add(out0[1], 6, 0, true);
        b_ver.add(13, 3, 1, true);
        b_ver.add(out1[0], 4, 1, true);
        b_ver.add(out1[1], 5, 1, true);
        if (llama_process(ctx_tgt2.get(), LLAMA_PROCESS_TYPE_DECODE, b_ver.get()) != 0 ||
                !common_speculative_process(spec2.get(), b_ver)) {
            throw std::runtime_error("multi-slot MTP verify process failed");
        }
        common_speculative_accept(spec2.get(), 0, 1);
        common_speculative_accept(spec2.get(), 1, 2);

        // Bounded suffix rollback on seq 0 back to pos 3 (keeping pos 0..2)
        if (!common_speculative_can_rollback(spec2.get(), 0, 3) ||
                !common_speculative_rollback(spec2.get(), 0, 3)) {
            throw std::runtime_error("multi-slot MTP bounded suffix rollback failed");
        }
        if (!common_speculative_get_state(spec2.get(), 0, state_at_pos2) ||
                !common_speculative_copy_state(spec2.get(), 0, 1)) {
            throw std::runtime_error("multi-slot MTP copy_state failed");
        }
        std::vector<uint8_t> state_dst;
        if (!common_speculative_get_state(spec2.get(), 1, state_dst) ||
                state_dst.size() != state_at_pos2.size() ||
                state_dst.size() <= payload_offset + 3*sizeof(uint32_t) ||
                std::memcmp(state_dst.data() + payload_offset,
                            state_at_pos2.data() + payload_offset,
                            state_dst.size() - payload_offset) != 0) {
            throw std::runtime_error("multi-slot MTP copy_state mismatch");
        }
    }

    return 0;
}

// LiliCorr carries projected target embeddings outside the draft KV cache.
// Exercise its public speculative restore transaction without a model download.
static int test_lilicorr_state(const size_t seed) {
    auto target_gguf = get_gguf_ctx(LLM_ARCH_QWEN3, false);
    auto draft_gguf = get_gguf_ctx(LLM_ARCH_DFLASH, false);
    const uint32_t target_layers[] = { 0 };
    gguf_set_arr_data(draft_gguf.get(), "dflash.target_layers", GGUF_TYPE_UINT32, target_layers, 1);
    gguf_set_val_u32(draft_gguf.get(), "dflash.block_size", 4);
    gguf_set_val_u32(draft_gguf.get(), "dflash.attention.sliding_window", 0);
    for (const auto & kv : std::vector<std::pair<const char *, uint32_t>> {
            { "lilicorr.hidden_size", 256 }, { "lilicorr.candidate_topk", 2 },
            { "lilicorr.num_heads", 2 }, { "lilicorr.num_layers", 1 },
            { "lilicorr.factor_dim", 4 }, { "lilicorr.mlp_hidden_size", 384 } }) {
        gguf_set_val_u32(draft_gguf.get(), kv.first, kv.second);
    }
    gguf_set_val_f32(draft_gguf.get(), "lilicorr.vector_eps", 1e-6f);
    gguf_set_val_f32(draft_gguf.get(), "lilicorr.logit_scale", 1.0f);
    auto mp = llama_model_default_params();
    mp.progress_callback = silent_model_load_progress;
    tensor_data_params tensor_params = { seed, 0.1f };
    llama_model_ptr target(llama_model_init_from_user(target_gguf.get(), set_tensor_data, &tensor_params, mp));
    llama_model_ptr draft(llama_model_init_from_user(draft_gguf.get(), set_tensor_data, &tensor_params, mp));
    if (!target || !draft) {
        throw std::runtime_error("failed to create synthetic LiliCorr models");
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = 64;
    cp.n_ubatch = 64;
    cp.n_seq_max = 2;
    cp.offload_kqv = false;
    llama_context_ptr ctx_tgt(llama_init_from_model(target.get(), cp));
    cp.ctx_other = ctx_tgt.get();
    llama_context_ptr ctx_dft(llama_init_from_model(draft.get(), cp));
    if (!ctx_tgt || !ctx_dft) {
        throw std::runtime_error("failed to create synthetic LiliCorr contexts");
    }
    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
    params.draft.ctx_tgt = ctx_tgt.get();
    params.draft.ctx_dft = ctx_dft.get();
    params.draft.backend_sampling = false;
    common_speculative_ptr spec(common_speculative_init(params, 2));
    if (!spec || common_speculative_adaptive_dm_supported(spec.get())) {
        throw std::runtime_error("LiliCorr must retain its fixed trained block");
    }
    const auto snapshot = [&](llama_seq_id seq) {
        std::vector<uint8_t> state;
        if (!common_speculative_get_state(spec.get(), seq, state) || state.empty()) {
            throw std::runtime_error("LiliCorr continuation state was not captured");
        }
        return state;
    };
    const auto initial = snapshot(0);
    const auto other = snapshot(1);
    auto saved = initial;
    constexpr size_t envelope = 4*sizeof(uint32_t) + 2*sizeof(uint64_t);
    constexpr size_t inner_header = 5*sizeof(uint32_t);
    uint32_t width, rows;
    std::memcpy(&width, saved.data() + envelope + 2*sizeof(uint32_t), sizeof(width));
    std::memcpy(&rows, saved.data() + envelope + 3*sizeof(uint32_t), sizeof(rows));
    if (width != 256 || rows != 5 || saved.size() != envelope + inner_header +
            rows*sizeof(llama_pos) + size_t(rows)*width*sizeof(float)) {
        throw std::runtime_error("unexpected LiliCorr continuation state dimensions");
    }
    const auto checksum = [&](std::vector<uint8_t> & data) {
        uint64_t hash = 1469598103934665603ULL;
        for (size_t i = 0; i < data.size(); ++i) {
            if (i < envelope - sizeof(uint64_t) || i >= envelope) {
                hash = (hash ^ data[i])*1099511628211ULL;
            }
        }
        std::memcpy(data.data() + envelope - sizeof(uint64_t), &hash, sizeof(hash));
    };
    for (uint32_t i = 0; i < rows; ++i) {
        const llama_pos pos = 3*rows + i;
        std::memcpy(saved.data() + envelope + inner_header + i*sizeof(pos), &pos, sizeof(pos));
    }
    for (size_t i = 0; i < size_t(rows)*width; ++i) {
        const float value = float(i + 1) / 1024;
        std::memcpy(saved.data() + envelope + inner_header + rows*sizeof(llama_pos) + i*sizeof(value), &value, sizeof(value));
    }
    checksum(saved);
    if (!common_speculative_set_state(spec.get(), 0, saved) || snapshot(0) != saved || snapshot(1) != other) {
        throw std::runtime_error("LiliCorr restore lost payload or changed another sequence");
    }
    auto * plan = common_speculative_prepare_state(spec.get(), 0, initial.data(), initial.size());
    if (!plan || snapshot(0) != saved) {
        throw std::runtime_error("LiliCorr prepare mutated continuation state");
    }
    common_speculative_state_restore_plan_free(plan);
    if (snapshot(0) != saved) {
        throw std::runtime_error("abandoned LiliCorr restore changed continuation state");
    }
    for (size_t offset : { envelope, envelope + sizeof(uint32_t), envelope + 2*sizeof(uint32_t),
                           envelope + 3*sizeof(uint32_t), envelope + 4*sizeof(uint32_t), envelope + inner_header }) {
        auto corrupt = saved;
        corrupt[offset] ^= 0x7f;
        checksum(corrupt);
        plan = common_speculative_prepare_state(spec.get(), 0, corrupt.data(), corrupt.size());
        if (plan || snapshot(0) != saved || snapshot(1) != other) {
            common_speculative_state_restore_plan_free(plan);
            throw std::runtime_error("corrupt LiliCorr state was accepted or mutated live state");
        }
    }
    if (common_speculative_prepare_state(spec.get(), 0, saved.data(), saved.size() - 1)) {
        throw std::runtime_error("truncated LiliCorr state was accepted");
    }
    for (int i = 0; i < 2; ++i) {
        plan = common_speculative_prepare_state(spec.get(), 0, initial.data(), initial.size());
        if (!plan) {
            throw std::runtime_error("repeat LiliCorr restore preparation failed");
        }
        common_speculative_state_restore_plan_commit(plan);
        common_speculative_state_restore_plan_free(plan);
        if (snapshot(0) != initial || snapshot(1) != other || !common_speculative_set_state(spec.get(), 0, saved)) {
            throw std::runtime_error("repeat LiliCorr restore changed state or another sequence");
        }
    }
    if (!common_speculative_set_state(spec.get(), 0, {}) || snapshot(0) != initial || snapshot(1) != other) {
        throw std::runtime_error("LiliCorr empty-state reset retained a stale frontier");
    }
    return 0;
}

static llama_model_ptr make_synthetic_mtp_model(llm_arch arch, bool moe, size_t seed) {
    gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe, true);
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    model_params.load_mtp = true;
    tensor_data_params tensor_params = { seed, 0.1f };
    return llama_model_ptr(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tensor_params, model_params));
}

static int test_mtp_kvarn_routing(const size_t seed) {
    struct route_case {
        llm_arch arch;
        bool moe;
    };
    for (const route_case & test : {
            route_case{ LLM_ARCH_QWEN35, false },
            route_case{ LLM_ARCH_QWEN35MOE, true } }) {
        fprintf(stderr, "checking owned MTP KVarN route for %s\n", llama_arch_name(test.arch));
        llama_model_ptr model = make_synthetic_mtp_model(test.arch, test.moe, seed);
        if (!model) {
            throw std::runtime_error(std::string("failed to create synthetic MTP model for ") + llama_arch_name(test.arch));
        }

        llama_context_params params = llama_context_default_params();
        params.n_ctx = 256;
        params.n_batch = 64;
        params.n_ubatch = 32;
        params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        params.offload_kqv = false;
        params.kvarn = llama_kvarn_params_for_type(LLAMA_KVARN_K4V2_G128);
        params.kv_tail_tokens = 0;

        llama_context_ptr ctx(llama_init_from_model(model.get(), params));
        if (!ctx) {
            fprintf(stderr, "owned MTP KVarN route rejected %s\n", llama_arch_name(test.arch));
            return 1;
        }
        if (dynamic_cast<llama_kv_cache_kvarn *>(llama_get_memory(ctx.get())) == nullptr) {
            fprintf(stderr, "owned MTP route did not construct KVarN storage for %s\n", llama_arch_name(test.arch));
            return 1;
        }
        if (ctx->get_cparams().kv_tail_tokens != 128 || llama_get_memory(ctx.get())->get_kv_tail_group_count() != 1) {
            fprintf(stderr, "owned MTP KVarN route did not retain one intrinsic 128-token exact suffix for %s\n",
                    llama_arch_name(test.arch));
            return 1;
        }
    }

    // Emulate a shared Qwen4Exp sidecar without token embeddings/output weights.
    // Context reservation must borrow both tensors and retain its QSA indexer.
    {
        auto target = make_synthetic_mtp_model(LLM_ARCH_QWEN4EXP, true, seed);
        auto draft = make_synthetic_mtp_model(LLM_ARCH_QWEN4EXP, true, seed);
        if (!target || !draft) {
            throw std::runtime_error("failed to create Qwen4Exp MTP fixtures");
        }
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 256;
        cp.n_batch = cp.n_ubatch = 32;
        cp.n_threads = cp.n_threads_batch = 2;
        cp.offload_kqv = false;
        llama_context_ptr ctx_target(llama_init_from_model(target.get(), cp));
        if (!ctx_target) {
            throw std::runtime_error("failed to create Qwen4Exp target context");
        }
        draft->tok_embd = nullptr;
        draft->output = nullptr;
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cp.ctx_other = ctx_target.get();
        cp.kvarn = llama_kvarn_params_for_type(LLAMA_KVARN_K4V2_G128);
        for (uint32_t ratio : { 4u, 0u }) {
            draft->hparams.dsv4_compress_ratios[draft->hparams.n_layer()] = ratio;
            llama_context_ptr ctx_draft(llama_init_from_model(draft.get(), cp));
            if (!ctx_draft || dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx_draft.get())) == nullptr) {
                throw std::runtime_error("Qwen4Exp shared MTP must retain hybrid/indexer memory");
            }
            // Both QSA and dense MTP heads occur in standalone GGUFs. Dense
            // heads must not upload pruned/unallocated indexer graph inputs.
            llama_token token = 1;
            std::vector<float> hidden(llama_model_n_embd_out(draft.get()), 0.01f);
            llama_pos pos[4] = {};
            int32_t count = 1;
            llama_seq_id seq = 0;
            llama_seq_id * seqs = &seq;
            int8_t logits = 1;
            llama_batch batch = { 1, &token, hidden.data(), pos, &count, &seqs, &logits };
            if (llama_decode(ctx_draft.get(), batch) != 0) {
                throw std::runtime_error("Qwen4Exp shared MTP decode failed");
            }
        }
    }

    llama_model_ptr unsupported = make_synthetic_mtp_model(LLM_ARCH_QWEN3NEXT, true, seed);
    if (!unsupported) {
        throw std::runtime_error("failed to create unsupported synthetic MTP model");
    }
    llama_context_params params = llama_context_default_params();
    params.n_ctx = 256;
    params.n_batch = 64;
    params.n_ubatch = 32;
    params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    params.offload_kqv = false;
    params.kvarn = llama_kvarn_params_for_type(LLAMA_KVARN_K4V2_G128);
    if (llama_init_from_model(unsupported.get(), params) != nullptr) {
        fprintf(stderr, "unclassified MTP architecture accepted draft KVarN\n");
        return 1;
    }

    return 0;
}

// Decodes `tokens` at positions [p0, p0 + n) of one sequence and returns the
// logits of every token, so a restored prefix is checked across a whole suffix.
static std::vector<float> kvarn_restore_decode(
        llama_context * lctx, const std::vector<llama_token> & tokens, llama_pos p0, llama_seq_id seq_id) {
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(lctx)));
    common_batch batch(lctx);
    for (size_t i = 0; i < tokens.size(); ++i) {
        batch.add(tokens[i], p0 + llama_pos(i), seq_id, true);
    }
    const int32_t ret = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (ret != 0) {
        throw std::runtime_error("KVarN restore test decode failed");
    }
    std::vector<float> result;
    result.reserve(tokens.size()*size_t(n_vocab));
    for (int32_t i = 0; i < int32_t(tokens.size()); ++i) {
        const float * logits = llama_get_logits_ith(lctx, i);
        result.insert(result.end(), logits, logits + n_vocab);
    }
    return result;
}

// Hybrid iSWA must initialize KVarN rotations and SWA ring read indices, just
// like ordinary iSWA. Exercise reservation, prefill, decode and ring rollover.
static int test_hybrid_iswa_kvarn(const size_t seed, const char * target_backend) {
    init_normal_pool(seed, 1.0e-2f);
    auto * dev = target_backend ? ggml_backend_dev_by_name(target_backend) :
            ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev) {
        throw std::runtime_error("hybrid iSWA KVarN backend is unavailable");
    }
    ggml_backend_dev_t devices[] = { dev, nullptr };
    const bool offload = ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU;
    for (const llm_arch arch : { LLM_ARCH_INKLING2, LLM_ARCH_LFM3 }) {
        auto gguf_ctx = get_gguf_ctx(arch, arch == LLM_ARCH_INKLING2);
        kv_writer ms(arch, gguf_ctx.get());
        // The ordinary Inkling2 fixture has D32 heads, outside KVarN's contract.
        const uint32_t head_dim = arch == LLM_ARCH_INKLING2 ? 64 : 128;
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH, head_dim);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, head_dim);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT, head_dim);
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW, uint32_t(160));
        auto mp = llama_model_default_params();
        mp.devices = devices;
        mp.n_gpu_layers = offload ? 99 : 0;
        mp.progress_callback = silent_model_load_progress;
        tensor_data_params data = { seed, 1.0e-2f };
        llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &data, mp));
        if (!model) {
            throw std::runtime_error("failed to create hybrid iSWA KVarN fixture");
        }
        auto cp = llama_context_default_params();
        cp.n_ctx = 1024;
        cp.n_batch = cp.n_ubatch = 32;
        cp.n_threads = cp.n_threads_batch = 2;
        cp.offload_kqv = offload;
        cp.swa_full = false;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.kvarn = llama_kvarn_params_for_type(LLAMA_KVARN_K4V4_G128);
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        if (!ctx) {
            throw std::runtime_error("failed to create hybrid iSWA KVarN context");
        }
        auto * mem = dynamic_cast<llama_memory_hybrid_iswa *>(llama_get_memory(ctx.get()));
        if (!mem) {
            throw std::runtime_error("fixture did not construct hybrid iSWA memory");
        }
        auto full = mem->init_full();
        const auto * hybrid = dynamic_cast<const llama_memory_hybrid_iswa_context *>(full.get());
        if (!hybrid ||
                !dynamic_cast<const llama_kv_cache_kvarn_context *>(hybrid->get_attn()->get_base()) ||
                !dynamic_cast<const llama_kv_cache_kvarn_context *>(hybrid->get_attn()->get_swa())) {
            throw std::runtime_error("fixture did not retain KVarN in both attention groups");
        }
        const auto tokens = get_tokens(640, llama_vocab_n_tokens(llama_model_get_vocab(model.get())), seed + 1);
        for (size_t pos = 0; pos < tokens.size();) {
            const size_t count = pos < 512 ? 32 : 1;
            const std::vector<llama_token> batch(tokens.begin() + pos, tokens.begin() + pos + count);
            const auto logits = kvarn_restore_decode(ctx.get(), batch, llama_pos(pos), 0);
            if (logits.empty() || !std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); })) {
                throw std::runtime_error("hybrid iSWA KVarN produced non-finite logits");
            }
            pos += count;
        }
        printf("%s: hybrid iSWA KVarN reservation, prefill and ring decode passed\n", llama_arch_name(arch));
    }
    return 0;
}

static int test_qsa_packed_verify_oracle(const size_t seed);
static int test_qsa_louver_fused_parity(const size_t seed);

static int test_qsa_kv_rows_e2e(const size_t seed) {
    auto gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(LLM_ARCH_QWEN4EXP, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 64);

    tensor_data_params data = { seed, 0.1f };
    const auto prefill_tokens = get_tokens(128, 128, seed + 1);
    const auto decode_tokens  = get_tokens(4,   128, seed + 2);

    struct qsa_profile {
        const char * name;
        ggml_type type;
        bool kvarn;
        uint32_t tail_tokens;
    };
    const qsa_profile profiles[] = {
        { "F16",         GGML_TYPE_F16,  false, 0  },
        { "Q8_0",        GGML_TYPE_Q8_0, false, 0  },
        { "KVarN4",      GGML_TYPE_F16,  true,  0  },
        { "KVarN4+Tail", GGML_TYPE_F16,  true,  64 },
        { "F16+Tail",    GGML_TYPE_F16,  false, 64 },
    };

    std::vector<std::pair<const char *, ggml_backend_dev_t>> targets;
    targets.push_back({ "CPU", ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) });
    if (auto * gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
        targets.push_back({ "GPU", gpu_dev });
    }

    for (const auto & [dev_label, dev] : targets) {
        if (!dev) {
            continue;
        }
        auto mp = llama_model_default_params();
        ggml_backend_dev_t devices[] = { dev, nullptr };
        mp.devices = devices;
        mp.n_gpu_layers = (dev_label[0] == 'G') ? 99 : 0;
        llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &data, mp));
        if (!model) {
            throw std::runtime_error("failed to create QSA kv_rows E2E model");
        }

        auto dev_supports_kvarn = [](ggml_backend_dev_t d) -> bool {
            if (!d || ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                return true;
            }
            ggml_init_params kp = { 8 * 1024 * 1024, nullptr, true };
            ggml_context * kctx = ggml_init(kp);
            ggml_tensor * src = ggml_new_tensor_3d(kctx, GGML_TYPE_F32, 128, 2, 16);
            ggml_tensor * idx = ggml_new_tensor_1d(kctx, GGML_TYPE_I64, 16);
            ggml_tensor * stg = ggml_new_tensor_3d(kctx, GGML_TYPE_F16, 128, 2, 256);
            ggml_tensor * rec = ggml_new_tensor_3d(kctx, GGML_TYPE_I8, 8960, 2, 1);
            ggml_tensor * op  = ggml_kvarn_store(kctx, src, idx, stg, rec, 4, 16, false, 2);
            const bool ok = ggml_backend_dev_supports_op(d, op);
            ggml_free(kctx);
            return ok;
        };
        const bool has_kvarn = dev_supports_kvarn(dev);

        for (const auto & p : profiles) {
            if (p.kvarn && !has_kvarn) {
                std::fprintf(stderr, "QSA E2E [%s %-11s] SKIP (KVarN unsupported on backend)\n", dev_label, p.name);
                continue;
            }
            std::vector<float> ref_logits;
            for (bool disable_kv_rows : { true, false }) {
#ifdef _WIN32
                _putenv_s("LLAMA_KV_ROWS_DISABLE", disable_kv_rows ? "1" : "");
#else
                if (disable_kv_rows) { setenv("LLAMA_KV_ROWS_DISABLE", "1", 1); } else { unsetenv("LLAMA_KV_ROWS_DISABLE"); }
#endif
                auto cp = llama_context_default_params();
                cp.n_ctx = 512;
                cp.n_batch = 128;
                cp.n_ubatch = 64;
                cp.n_threads = cp.n_threads_batch = 2;
                cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                cp.kv_unified = true;
                cp.offload_kqv = (dev_label[0] == 'G');
                cp.type_k = cp.type_v = p.type;
                cp.kv_tail_tokens = p.tail_tokens;
                cp.kv_tail_type = GGML_TYPE_F16;
                if (p.kvarn) {
                    cp.kvarn = llama_kvarn_params_for_type(LLAMA_KVARN_K4V4_G128);
                }

                llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
                if (!ctx) {
                    throw std::runtime_error("failed to create QSA kv_rows E2E context");
                }
                kvarn_restore_decode(ctx.get(), prefill_tokens, 0, 0);
                std::vector<float> dec_logits;
                for (size_t i = 0; i < decode_tokens.size(); ++i) {
                    auto l = kvarn_restore_decode(ctx.get(), { decode_tokens[i] }, llama_pos(128 + i), 0);
                    dec_logits.insert(dec_logits.end(), l.begin(), l.end());
                }
                if (disable_kv_rows) {
                    ref_logits = std::move(dec_logits);
                } else {
                    float max_err = 0.0f;
                    for (size_t i = 0; i < dec_logits.size(); ++i) {
                        if (!std::isfinite(dec_logits[i])) {
                            throw std::runtime_error("QSA kv_rows E2E logits are non-finite");
                        }
                        max_err = std::max(max_err, std::abs(dec_logits[i] - ref_logits[i]));
                    }
                    std::fprintf(stderr, "QSA E2E [%s %-11s] max_abs_err=%.6g NMSE=%.6g\n",
                            dev_label, p.name, max_err, nmse(ref_logits, dec_logits));
                    if (max_err > 1.0e-3f) {
                        throw std::runtime_error("QSA kv_rows E2E logits diverged > 1e-3");
                    }
                }
            }
        }
    }
#ifdef _WIN32
    _putenv_s("LLAMA_KV_ROWS_DISABLE", "");
#else
    unsetenv("LLAMA_KV_ROWS_DISABLE");
#endif
    const int rc_packed = test_qsa_packed_verify_oracle(seed);
    if (rc_packed != 0) {
        return rc_packed;
    }
    return test_qsa_louver_fused_parity(seed);
}

static int test_qsa_louver_fused_parity(const size_t seed) {
    struct env_guard {
        const char * name;
        std::string  prev;
        bool         had_prev = false;

        env_guard(const char * n, const char * val) : name(n) {
            if (const char * cur = std::getenv(n)) {
                had_prev = true;
                prev = cur;
            }
            set(val);
        }
        ~env_guard() {
            set(had_prev ? prev.c_str() : nullptr);
        }
        void set(const char * val) const {
#ifdef _WIN32
            _putenv_s(name, val ? val : "");
#else
            if (val && val[0] != '\0') { setenv(name, val, 1); } else { unsetenv(name); }
#endif
        }
    };

    ggml_backend_dev_t cuda_dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                std::strncmp(ggml_backend_dev_name(d), "CUDA", 4) == 0) {
            cuda_dev = d;
            break;
        }
    }

    if (cuda_dev != nullptr) {
        ggml_backend_t cuda_backend = ggml_backend_dev_init(cuda_dev, nullptr);
        ggml_backend_t cpu_backend  = ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr);
        if (!cuda_backend || !cpu_backend) {
            if (cuda_backend) { ggml_backend_free(cuda_backend); }
            if (cpu_backend)  { ggml_backend_free(cpu_backend);  }
            throw std::runtime_error("QSA Louver+Fused parity: failed to init backends");
        }
        ggml_backend_t backends[2] = { cuda_backend, cpu_backend };
        ggml_backend_buffer_type_t bufts[2] = {
            ggml_backend_dev_buffer_type(cuda_dev),
            ggml_backend_cpu_buffer_type()
        };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 4096, false, true);

        struct op_case {
            const char * name;
            int64_t      n_batch;
            int64_t      n_kv;
            int64_t      n_top;
            ggml_type    k_type;
            bool         clustered;
            bool         ties;
            bool         short_vis;
        };
        const op_case cases[] = {
            { "batch32_f16_4k",       32, 4096,  64, GGML_TYPE_F16,  true,  false, false },
            { "batch64_f32_8k",       64, 8192, 256, GGML_TYPE_F32,  true,  false, false },
            { "batch32_q8_4k",        32, 4096, 128, GGML_TYPE_Q8_0, true,  false, false },
            { "batch32_shortvis_4k",  32, 4096,  64, GGML_TYPE_F16,  true,  false, true  },
            { "batch16_ties_4k",      16, 4096, 128, GGML_TYPE_F16,  false, true,  false },
        };

        for (const auto & tc : cases) {
            const int64_t n_embd = 128;
            const int64_t n_head = 4;
            std::mt19937 rng((uint32_t) (seed + (size_t) tc.n_batch * 13 + (size_t) tc.n_kv));
            std::normal_distribution<float> nd(0.0f, 0.25f);

            std::vector<float> h_q((size_t) tc.n_batch * n_head * n_embd);
            std::vector<float> h_k_f32((size_t) tc.n_kv * n_embd);
            std::vector<float> h_w((size_t) tc.n_batch * n_head);
            std::vector<int32_t> h_vis_end((size_t) tc.n_batch);

            for (float & v : h_q) { v = nd(rng); }
            for (float & v : h_w) { v = 0.25f + 0.5f * std::abs(nd(rng)); }

            if (tc.ties) {
                std::vector<float> anchor(n_embd);
                for (float & v : anchor) { v = nd(rng); }
                for (int64_t kv = 0; kv < tc.n_kv; ++kv) {
                    const int64_t group_mod = (kv / 64) % 4;
                    if (group_mod == 0) {
                        std::copy(anchor.begin(), anchor.end(), h_k_f32.begin() + (size_t) kv * n_embd);
                    } else {
                        for (int64_t d = 0; d < n_embd; ++d) {
                            h_k_f32[(size_t) kv * n_embd + d] = anchor[d] * 0.1f + 0.05f * nd(rng);
                        }
                    }
                }
            } else if (tc.clustered) {
                const int64_t n_clusters = 8;
                std::vector<float> centroids((size_t) n_clusters * n_embd);
                for (float & v : centroids) { v = nd(rng) * 3.0f; }
                for (int64_t kv = 0; kv < tc.n_kv; ++kv) {
                    const int64_t c = (kv / 64) % n_clusters;
                    for (int64_t d = 0; d < n_embd; ++d) {
                        h_k_f32[(size_t) kv * n_embd + d] = centroids[(size_t) c * n_embd + d] + 0.05f * nd(rng);
                    }
                }
            } else {
                for (float & v : h_k_f32) { v = nd(rng); }
            }

            for (int64_t b = 0; b < tc.n_batch; ++b) {
                if (tc.short_vis && b < tc.n_batch / 2) {
                    h_vis_end[b] = (int32_t) (12 + b); // < n_top (exercises tau == -INF fallback)
                } else {
                    h_vis_end[b] = (int32_t) (tc.n_kv - (tc.n_batch - 1 - b) * 7);
                }
                h_vis_end[b] = std::max<int32_t>(1, std::min<int32_t>((int32_t) tc.n_kv, h_vis_end[b]));
            }

            std::vector<ggml_fp16_t> h_m((size_t) tc.n_kv * tc.n_batch);
            const ggml_fp16_t keep16 = ggml_fp32_to_fp16(0.0f);
            const ggml_fp16_t drop16 = ggml_fp32_to_fp16(-INFINITY);
            for (int64_t b = 0; b < tc.n_batch; ++b) {
                for (int64_t kv = 0; kv < tc.n_kv; ++kv) {
                    h_m[(size_t) b * tc.n_kv + kv] = (kv < h_vis_end[b]) ? keep16 : drop16;
                }
            }

            auto run_indexer_mode = [&](bool louver_on, bool implicit_mask, bool fuse_topk,
                    std::vector<int32_t> & out_topk, std::vector<float> * out_score) {
                env_guard lg("BEEHIVE_INDEXER_LOUVER", louver_on ? "1" : "0");
                ggml_backend_sched_reset(sched);

                const size_t ctx_size = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
                ggml_init_params gp = { ctx_size, nullptr, true };
                ggml_context_ptr gctx(ggml_init(gp));

                ggml_tensor * q = ggml_new_tensor_3d(gctx.get(), GGML_TYPE_F32, n_embd, n_head, tc.n_batch);
                ggml_tensor * k = ggml_new_tensor_3d(gctx.get(), tc.k_type, n_embd, 1, tc.n_kv);
                ggml_tensor * w = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, n_head, tc.n_batch);
                ggml_set_input(q);
                ggml_set_input(k);
                ggml_set_input(w);

                ggml_tensor * m_base = nullptr;
                ggml_tensor * m = nullptr;
                if (implicit_mask) {
                    m_base = ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F16, tc.n_kv + 4 * tc.n_batch);
                    ggml_set_input(m_base);
                    m = ggml_view_2d(gctx.get(), m_base, tc.n_kv, tc.n_batch, 8, 0);
                } else {
                    m = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F16, tc.n_kv, tc.n_batch);
                    ggml_set_input(m);
                }

                ggml_tensor * score = ggml_lightning_indexer(gctx.get(), q, k, w, m);
                ggml_lightning_indexer_set_top_k(score, (int32_t) tc.n_top);
                if (implicit_mask) {
                    score->op_params[1] = 1;
                }
                if (!fuse_topk) {
                    // Marking score as output prevents indexer->top_k fusion so unfused path is tested.
                    ggml_set_output(score);
                }
                ggml_tensor * topk = ggml_top_k(gctx.get(), score, tc.n_top);
                ggml_set_output(topk);

                ggml_cgraph * gf = ggml_new_graph(gctx.get());
                ggml_build_forward_expand(gf, topk);

                ggml_backend_sched_set_tensor_backend(sched, score, cuda_backend);
                ggml_backend_sched_set_tensor_backend(sched, topk,  cuda_backend);

                if (!ggml_backend_sched_alloc_graph(sched, gf)) {
                    throw std::runtime_error("QSA Louver+Fused parity: sched_alloc_graph failed");
                }

                ggml_backend_tensor_set(q, h_q.data(), 0, h_q.size() * sizeof(float));
                ggml_backend_tensor_set(w, h_w.data(), 0, h_w.size() * sizeof(float));

                if (tc.k_type == GGML_TYPE_F32) {
                    ggml_backend_tensor_set(k, h_k_f32.data(), 0, h_k_f32.size() * sizeof(float));
                } else {
                    std::vector<uint8_t> k_quant(ggml_nbytes(k));
                    ggml_quantize_chunk(tc.k_type, h_k_f32.data(), k_quant.data(), 0, tc.n_kv, n_embd, nullptr);
                    ggml_backend_tensor_set(k, k_quant.data(), 0, k_quant.size());
                }

                if (implicit_mask) {
                    std::vector<uint8_t> m_imp(ggml_nbytes(m_base), 0);
                    int32_t * rng_p = (int32_t *) m_imp.data();
                    for (int64_t b = 0; b < tc.n_batch; ++b) {
                        rng_p[b * 2 + 0] = 0;
                        rng_p[b * 2 + 1] = h_vis_end[b];
                    }
                    ggml_backend_tensor_set(m_base, m_imp.data(), 0, m_imp.size());
                } else {
                    ggml_backend_tensor_set(m, h_m.data(), 0, h_m.size() * sizeof(ggml_fp16_t));
                }

                if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("QSA Louver+Fused parity: graph_compute failed");
                }

                out_topk.resize((size_t) tc.n_batch * tc.n_top);
                ggml_backend_tensor_get(topk, out_topk.data(), 0, out_topk.size() * sizeof(int32_t));
                if (out_score != nullptr) {
                    out_score->resize((size_t) tc.n_batch * tc.n_kv);
                    ggml_backend_tensor_get(score, out_score->data(), 0, out_score->size() * sizeof(float));
                }
            };

            std::vector<int32_t> ref_topk, louv_fused_topk, louv_imp_topk;
            std::vector<float>   ref_score, imp_score;

            run_indexer_mode(false, false, false, ref_topk,        &ref_score);
            run_indexer_mode(false, true,  false, louv_imp_topk,   &imp_score);
            run_indexer_mode(true,  false, true,  louv_fused_topk, nullptr);
            run_indexer_mode(true,  true,  true,  louv_imp_topk,   nullptr);

            // Check dense implicit causal mask scores == dense explicit mask scores
            for (size_t i = 0; i < ref_score.size(); ++i) {
                const bool r_inf = std::isinf(ref_score[i]) && ref_score[i] < 0;
                const bool i_inf = std::isinf(imp_score[i]) && imp_score[i] < 0;
                if (r_inf != i_inf || (!r_inf && std::abs(ref_score[i] - imp_score[i]) > 1.0e-4f)) {
                    throw std::runtime_error(std::string(tc.name) + ": dense implicit vs explicit score mismatch");
                }
            }

            // Check exact top-k set parity (including ties) for Louver + Fused Top-K (both explicit & implicit mask)
            for (int64_t b = 0; b < tc.n_batch; ++b) {
                std::vector<int32_t> r_row(ref_topk.begin() + (size_t) b * tc.n_top, ref_topk.begin() + (size_t) (b + 1) * tc.n_top);
                std::vector<int32_t> f_row(louv_fused_topk.begin() + (size_t) b * tc.n_top, louv_fused_topk.begin() + (size_t) (b + 1) * tc.n_top);
                std::vector<int32_t> i_row(louv_imp_topk.begin() + (size_t) b * tc.n_top, louv_imp_topk.begin() + (size_t) (b + 1) * tc.n_top);
                std::sort(r_row.begin(), r_row.end());
                std::sort(f_row.begin(), f_row.end());
                std::sort(i_row.begin(), i_row.end());
                if (r_row != f_row) {
                    std::fprintf(stderr, "QSA Louver+Fused [%s] row %lld mismatch vs dense explicit top-k\n", tc.name, (long long) b);
                    throw std::runtime_error(std::string(tc.name) + ": Louver+Fused explicit parity mismatch");
                }
                if (r_row != i_row) {
                    std::fprintf(stderr, "QSA Louver+Fused+Implicit [%s] row %lld mismatch vs dense explicit top-k\n", tc.name, (long long) b);
                    throw std::runtime_error(std::string(tc.name) + ": Louver+Fused+Implicit parity mismatch");
                }
            }
            std::fprintf(stderr, "QSA Louver+Fused+Implicit op parity [%-20s] PASS\n", tc.name);
        }

        ggml_backend_sched_free(sched);
        ggml_backend_free(cuda_backend);
        ggml_backend_free(cpu_backend);
    }

    // End-to-end Qwen4Exp parity: n_batch = 64 > 8 crossing all_pools_live threshold (n_top_pool = 16 -> 64 tokens)
    ggml_backend_dev_t e2e_gpu = cuda_dev ? cuda_dev : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (e2e_gpu != nullptr) {
        auto gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
        gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(LLM_ARCH_QWEN4EXP, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 64);
        tensor_data_params data = { seed + 17, 0.1f };
        auto mp = llama_model_default_params();
        ggml_backend_dev_t devices[] = { e2e_gpu, nullptr };
        mp.devices = devices;
        mp.n_gpu_layers = 99;
        llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &data, mp));
        if (!model) {
            throw std::runtime_error("QSA Louver+Fused E2E: failed to init model");
        }

        const auto prefill_tokens = get_tokens(128, 128, seed + 21);
        const auto decode_tokens  = get_tokens(16,  128, seed + 22);

        auto run_e2e = [&](const char * louver_val, const char * imp_val) -> std::vector<float> {
            env_guard lg("BEEHIVE_INDEXER_LOUVER", louver_val);
            env_guard ig("LLAMA_QSA_IMPLICIT_MASK", imp_val);
            auto cp = llama_context_default_params();
            cp.n_ctx           = 1024;
            cp.n_batch         = 64;
            cp.n_ubatch        = 64;
            cp.n_threads       = 2;
            cp.n_threads_batch = 2;
            cp.offload_kqv     = true;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.type_k          = GGML_TYPE_F16;
            cp.type_v          = GGML_TYPE_F16;
            llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
            if (!ctx) {
                throw std::runtime_error("QSA Louver+Fused E2E: failed to init ctx");
            }
            std::vector<float> all_logits;
            for (size_t off = 0; off < prefill_tokens.size(); off += 64) {
                std::vector<llama_token> chunk(prefill_tokens.begin() + off, prefill_tokens.begin() + off + 64);
                auto l = kvarn_restore_decode(ctx.get(), chunk, llama_pos(off), 0);
                all_logits.insert(all_logits.end(), l.begin(), l.end());
            }
            for (size_t i = 0; i < decode_tokens.size(); ++i) {
                auto l = kvarn_restore_decode(ctx.get(), { decode_tokens[i] }, llama_pos(128 + i), 0);
                all_logits.insert(all_logits.end(), l.begin(), l.end());
            }
            return all_logits;
        };

        const auto ref_logits  = run_e2e("0", "0");
        const auto exp_logits  = run_e2e("1", "0");
        const auto imp_logits  = run_e2e("1", "1");

        const double e_exp = nmse(ref_logits, exp_logits);
        const double e_imp = nmse(ref_logits, imp_logits);
        std::fprintf(stderr, "QSA Louver+Fused E2E (n_ubatch=64, 128pp+16dec): exp_NMSE=%.3e imp_NMSE=%.3e\n", e_exp, e_imp);
        if (!(e_exp < 1.0e-5) || !(e_imp < 1.0e-5)) {
            throw std::runtime_error("QSA Louver+Fused E2E logit NMSE >= 1e-5");
        }
    }

    return 0;
}

static int test_qsa_packed_verify_oracle(const size_t seed) {
    struct env_guard {
        const char * name;
        std::string  prev;
        bool         had_prev = false;

        env_guard(const char * n, const char * val) : name(n) {
            if (const char * cur = std::getenv(n)) {
                had_prev = true;
                prev = cur;
            }
            set(val);
        }
        ~env_guard() {
            set(had_prev ? prev.c_str() : nullptr);
        }
        void set(const char * val) const {
#ifdef _WIN32
            _putenv_s(name, val ? val : "");
#else
            if (val && val[0] != '\0') { setenv(name, val, 1); } else { unsetenv(name); }
#endif
        }
    };

    struct qsa_rows_capture {
        bool active = false;
        std::vector<std::pair<std::string, std::pair<int64_t, std::vector<int32_t>>>> layers;
    };

    const auto qsa_rows_cb = [](struct ggml_tensor * t, bool ask, void * user_data) -> bool {
        auto * cap = (qsa_rows_capture *) user_data;
        const char * name = ggml_get_name(t);
        const bool want = cap->active && t->type == GGML_TYPE_I32 && t->op != GGML_OP_VIEW &&
                ggml_is_contiguous(t) && std::strncmp(name, "kv_rows_qsa-", 12) == 0 &&
                std::strstr(name, " (view)") == nullptr;
        if (ask) {
            return want;
        }
        if (want) {
            std::vector<int32_t> buf(ggml_nelements(t));
            ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
            auto it = std::find_if(cap->layers.begin(), cap->layers.end(),
                    [&](const auto & e) { return e.first == name; });
            if (it == cap->layers.end()) {
                cap->layers.emplace_back(name, std::make_pair(t->ne[0], std::move(buf)));
            } else {
                it->second = std::make_pair(t->ne[0], std::move(buf));
            }
        }
        return true;
    };

    const auto greedy_tok = [](const float * logits, uint32_t n_vocab) -> llama_token {
        llama_token best = 0;
        float best_val = logits[0];
        for (uint32_t v = 1; v < n_vocab; ++v) {
            if (logits[v] > best_val) {
                best_val = logits[v];
                best = llama_token(v);
            }
        }
        return best;
    };

    const auto capture_gdn_state = [](llama_context * ctx, llama_seq_id seq_id) -> std::vector<uint8_t> {
        const size_t sz = llama_state_seq_get_size_ext(ctx, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        if (sz == 0) {
            throw std::runtime_error("QSA packed verify: empty GDN partial state");
        }
        std::vector<uint8_t> buf(sz);
        const size_t got = llama_state_seq_get_data_ext(ctx, buf.data(), buf.size(), seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        if (got != sz) {
            throw std::runtime_error("QSA packed verify: GDN partial state size mismatch");
        }
        return buf;
    };

    const auto extract_kv_pos_row = [](llama_context * ctx, const std::vector<int32_t> & data, int64_t ne0, int64_t row_idx) {
        auto * hyb = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx));
        if (!hyb) {
            throw std::runtime_error("QSA packed verify: expected llama_memory_hybrid_idx");
        }
        auto * kv = dynamic_cast<llama_kv_cache *>(hyb->get_mem_attn());
        if (!kv) {
            throw std::runtime_error("QSA packed verify: expected llama_kv_cache");
        }
        const auto & cells = kv->get_cells(0);
        std::vector<llama_pos> pos_list;
        const int64_t off = row_idx * ne0;
        for (int64_t r = 0; r < ne0; ++r) {
            const int32_t cid = data[size_t(off + r)];
            if (cid >= 0) {
                pos_list.push_back(cells.pos_get(uint32_t(cid)));
            }
        }
        std::sort(pos_list.begin(), pos_list.end());
        return pos_list;
    };

    struct batch_item {
        llama_token  tok;
        llama_pos    pos;
        llama_seq_id seq;
        bool         out;
    };

    const auto run_batch = [](
            llama_context * ctx,
            const std::vector<batch_item> & items,
            uint32_t n_vocab,
            qsa_rows_capture & cap) {
        cap.layers.clear();
        cap.active = true;
        common_batch batch(ctx);
        std::vector<int32_t> out_indices;
        for (size_t i = 0; i < items.size(); ++i) {
            batch.add(items[i].tok, items[i].pos, items[i].seq, items[i].out);
            if (items[i].out) {
                out_indices.push_back(int32_t(i));
            }
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            cap.active = false;
            throw std::runtime_error("QSA packed verify: llama_process failed");
        }
        cap.active = false;
        std::vector<std::vector<float>> out_logits;
        out_logits.reserve(out_indices.size());
        for (int32_t idx : out_indices) {
            const float * l = llama_get_logits_ith(ctx, idx);
            if (!l) {
                throw std::runtime_error("QSA packed verify: missing logits");
            }
            for (uint32_t v = 0; v < n_vocab; ++v) {
                if (!std::isfinite(l[v])) {
                    throw std::runtime_error("QSA packed verify: non-finite logits");
                }
            }
            out_logits.emplace_back(l, l + n_vocab);
        }
        return out_logits;
    };

    env_guard clear_kv_rows_disable("LLAMA_KV_ROWS_DISABLE", nullptr);

    // 4-layer synthetic Qwen4Exp MoE model: layers 0,2 = GDN recurrent, layers 1,3 = QSA full attention.
    auto gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true, false, 4);
    gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(LLM_ARCH_QWEN4EXP, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 64);

    tensor_data_params data = { seed, 0.1f };

    std::vector<std::pair<const char *, ggml_backend_dev_t>> targets;
    targets.push_back({ "CPU", ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) });
    if (auto * gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
        targets.push_back({ "GPU", gpu_dev });
    }

    for (const auto & [dev_label, dev] : targets) {
        if (!dev) {
            continue;
        }
        auto mp = llama_model_default_params();
        ggml_backend_dev_t devices[] = { dev, nullptr };
        mp.devices = devices;
        mp.n_gpu_layers = (dev_label[0] == 'G') ? 99 : 0;
        llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &data, mp));
        if (!model) {
            throw std::runtime_error("QSA packed verify: failed to create model");
        }

        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        const auto prompt0 = get_tokens(160, n_vocab, seed + 11);
        const auto prompt1 = get_tokens(160, n_vocab, seed + 22);
        const auto prompt2 = get_tokens(32,  n_vocab, seed + 33);

        auto make_ctx_params = [&](uint32_t n_seq_max, uint32_t kv_resident, qsa_rows_capture * cap) {
            auto cp = llama_context_default_params();
            cp.n_ctx           = 1024;
            cp.n_batch         = 512;
            cp.n_ubatch        = 256;
            cp.n_seq_max       = n_seq_max;
            cp.n_rs_seq        = 24;
            cp.n_threads       = cp.n_threads_batch = 2;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.kv_unified      = true;
            cp.offload_kqv     = (dev_label[0] == 'G');
            cp.type_k          = GGML_TYPE_F16;
            cp.type_v          = GGML_TYPE_F16;
            cp.kv_resident     = kv_resident;
            cp.cb_eval         = qsa_rows_cb;
            cp.cb_eval_user_data = cap;
            return cp;
        };

        struct serial_ref {
            std::vector<llama_token>                     tokens;     // 36 tokens (tokens[0] from prompt tail; tokens[i] decoded at 160+i)
            std::vector<std::vector<float>>              logits;     // 35 logit vectors at pos 160..194
            std::vector<std::vector<std::vector<llama_pos>>> kv_pos; // [step][layer_idx] sorted positions
            std::vector<uint8_t>                         gdn_178;    // GDN partial state after 1-token decode at pos 177
            std::vector<uint8_t>                         gdn_194;    // GDN partial state after 1-token decode at pos 193
        };

        const auto build_serial_ref = [&](const std::vector<llama_token> & prompt) -> serial_ref {
            serial_ref ref;
            qsa_rows_capture cap;
            auto cp = make_ctx_params(1, 0, &cap);
            llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
            if (!ctx) {
                throw std::runtime_error("QSA packed verify: failed to create serial reference context");
            }
            std::vector<batch_item> pre;
            pre.reserve(prompt.size());
            for (size_t i = 0; i < prompt.size(); ++i) {
                pre.push_back({ prompt[i], llama_pos(i), 0, i + 1 == prompt.size() });
            }
            auto l_pre = run_batch(ctx.get(), pre, n_vocab, cap);
            ref.tokens.push_back(greedy_tok(l_pre[0].data(), n_vocab));

            for (int step = 0; step < 35; ++step) {
                auto l_step = run_batch(ctx.get(), {{ ref.tokens.back(), llama_pos(160 + step), 0, true }}, n_vocab, cap);
                if (cap.layers.size() != 2) {
                    throw std::runtime_error("QSA packed verify: expected 2 QSA kv_rows tensors");
                }
                std::vector<std::vector<llama_pos>> step_pos;
                for (const auto & layer : cap.layers) {
                    step_pos.push_back(extract_kv_pos_row(ctx.get(), layer.second.second, layer.second.first, 0));
                }
                ref.kv_pos.push_back(std::move(step_pos));
                ref.logits.push_back(l_step[0]);
                ref.tokens.push_back(greedy_tok(l_step[0].data(), n_vocab));
                if (160 + step == 177) {
                    ref.gdn_178 = capture_gdn_state(ctx.get(), 0);
                }
                if (160 + step == 193) {
                    ref.gdn_194 = capture_gdn_state(ctx.get(), 0);
                }
            }
            return ref;
        };

        const serial_ref ref0 = build_serial_ref(prompt0);
        const serial_ref ref1 = build_serial_ref(prompt1);

        struct pass_cfg {
            const char * name;
            uint32_t     kv_resident;
            const char * gather_rows_env;
        };
        const pass_cfg passes[] = {
            { "untiered",          0,  nullptr },
            { "kv_res=64",         64, nullptr },
            { "kv_res=64,g=2048",  64, "2048"  },
            { "kv_res=64,g=540",   64, "540"   },
        };

        struct oracle_record {
            std::vector<std::vector<std::pair<std::string, std::pair<int64_t, std::vector<int32_t>>>>> kv_rows_steps;
            std::vector<std::vector<float>> logit_steps;
            std::vector<uint8_t> gdn_post_rollback;
            std::vector<uint8_t> gdn_178;
            std::vector<uint8_t> gdn_194;
        };
        oracle_record untiered_oracle;

        for (size_t pass_idx = 0; pass_idx < sizeof(passes) / sizeof(passes[0]); ++pass_idx) {
            const auto & pc = passes[pass_idx];
            env_guard gather_env("BEEHIVE_KV_GATHER_ROWS", pc.gather_rows_env);

            qsa_rows_capture cap;
            auto cp = make_ctx_params(3, pc.kv_resident, &cap);
            llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
            if (!ctx) {
                throw std::runtime_error("QSA packed verify: failed to create test context");
            }
            llama_memory_t mem = llama_get_memory(ctx.get());

            size_t step_rec_idx = 0;
            const auto check_step_kv_rows = [&](
                    const char * tag,
                    const std::vector<std::pair<const serial_ref *, std::pair<int, int>>> & row_refs) {
                if (cap.layers.size() != 2) {
                    std::fprintf(stderr, "DEBUG %s: cap.layers.size()=%zu\n", tag, cap.layers.size());
                    for (const auto & l : cap.layers) {
                        std::fprintf(stderr, "  layer=%s ne0=%lld len=%zu\n", l.first.c_str(), (long long) l.second.first, l.second.second.size());
                    }
                    throw std::runtime_error(std::string(tag) + ": expected 2 QSA kv_rows layers");
                }
                if (pass_idx == 0) {
                    untiered_oracle.kv_rows_steps.push_back(cap.layers);
                } else {
                    const auto & ref_layers = untiered_oracle.kv_rows_steps.at(step_rec_idx);
                    if (ref_layers.size() != cap.layers.size()) {
                        throw std::runtime_error(std::string(tag) + ": QSA layer count mismatch vs untiered");
                    }
                    for (size_t li = 0; li < cap.layers.size(); ++li) {
                        if (ref_layers[li].first != cap.layers[li].first ||
                                ref_layers[li].second.first != cap.layers[li].second.first ||
                                ref_layers[li].second.second != cap.layers[li].second.second) {
                            throw std::runtime_error(std::string(tag) + ": exact kv_rows IDs mismatch vs untiered");
                        }
                    }
                }
                for (size_t ri = 0; ri < row_refs.size(); ++ri) {
                    const serial_ref * sr = row_refs[ri].first;
                    if (!sr) {
                        continue;
                    }
                    const int query_row = row_refs[ri].second.first;
                    const int ref_step  = row_refs[ri].second.second;
                    for (size_t li = 0; li < cap.layers.size(); ++li) {
                        const auto got_pos = extract_kv_pos_row(
                                ctx.get(), cap.layers[li].second.second, cap.layers[li].second.first, query_row);
                        if (got_pos != sr->kv_pos[ref_step][li]) {
                            // On GPU, n=1 serial_ref uses GEMV while n>=15 packed uses tensor-core GEMM;
                            // allow at most 1 boundary pool-block (kpool=4) tie-break swap vs serial_ref on GPU,
                            // while keeping tiered passes strictly exact against GPU untiered_oracle above.
                            if (dev_label[0] == 'G') {
                                std::vector<llama_pos> diff_buf;
                                std::set_symmetric_difference(
                                        got_pos.begin(), got_pos.end(),
                                        sr->kv_pos[ref_step][li].begin(), sr->kv_pos[ref_step][li].end(),
                                        std::back_inserter(diff_buf));
                                if (diff_buf.size() <= 8) {
                                    continue;
                                }
                            }
                            throw std::runtime_error(std::string(tag) + ": QSA kv_rows logical pos mismatch vs serial ref");
                        }
                    }
                }
                ++step_rec_idx;
            };

            size_t logit_rec_idx = 0;
            const auto check_logits = [&](
                    const char * tag,
                    const std::vector<float> & got,
                    const std::vector<float> & ref,
                    llama_token expected_greedy) {
                if (pass_idx == 0) {
                    untiered_oracle.logit_steps.push_back(got);
                } else {
                    const double eo = nmse(untiered_oracle.logit_steps.at(logit_rec_idx), got);
                    if (!(eo < 1.0e-5)) {
                        std::fprintf(stderr, "QSA packed verify [%s %s] %s vs untiered NMSE=%.6g >= 1e-5\n",
                                dev_label, pc.name, tag, eo);
                        throw std::runtime_error(std::string(tag) + ": logit NMSE vs untiered >= 1e-5");
                    }
                }
                ++logit_rec_idx;
                const double e = nmse(ref, got);
                const double tol = (dev_label[0] == 'G') ? 1.0e-3 : 1.0e-5;
                if (!(e < tol)) {
                    std::fprintf(stderr, "QSA packed verify [%s %s] %s NMSE=%.6g >= %.6g\n",
                            dev_label, pc.name, tag, e, tol);
                    throw std::runtime_error(std::string(tag) + ": logit NMSE >= tol");
                }
                if (greedy_tok(got.data(), n_vocab) != expected_greedy) {
                    throw std::runtime_error(std::string(tag) + ": greedy next token mismatch");
                }
            };

            // Phase A: prefill 3 sequences (336 active tokens > 256 resident tokens = 64 slots) + create mid-heap holes in kv_unified.
            {
                std::vector<batch_item> b0, b1, b2a, b2b;
                for (size_t i = 0; i < 15; ++i)             b2a.push_back({ prompt2[i],      llama_pos(i),      2, false });
                for (size_t i = 0; i < prompt0.size(); ++i) b0.push_back ({ prompt0[i],      llama_pos(i),      0, false });
                for (size_t i = 15; i < 32; ++i)            b2b.push_back({ prompt2[i],      llama_pos(i),      2, false });
                b2b.push_back({ prompt2[0], llama_pos(32), 2, false });
                for (size_t i = 0; i < prompt1.size(); ++i) b1.push_back ({ prompt1[i],      llama_pos(i),      1, false });
                run_batch(ctx.get(), b2a, n_vocab, cap);
                run_batch(ctx.get(), b0,  n_vocab, cap);
                run_batch(ctx.get(), b2b, n_vocab, cap);
                run_batch(ctx.get(), b1,  n_vocab, cap);
                if (!llama_memory_seq_rm(mem, 2, 16, -1)) {
                    throw std::runtime_error("QSA packed verify: Phase A seq_rm failed");
                }
            }

            // Phase B: n_tokens = 15 realized rows across 3 sequences (5 + 5 + 5), exceeding n_slots = 64 in packed batch.
            {
                std::vector<batch_item> b15;
                std::vector<std::pair<const serial_ref *, std::pair<int, int>>> refs;
                for (int k = 0; k < 5; ++k) {
                    b15.push_back({ ref0.tokens[k], llama_pos(160 + k), 0, true });
                    refs.push_back({ &ref0, { k, k } });
                }
                for (int k = 0; k < 5; ++k) {
                    b15.push_back({ ref1.tokens[k], llama_pos(160 + k), 1, true });
                    refs.push_back({ &ref1, { 5 + k, k } });
                }
                for (int k = 0; k < 5; ++k) {
                    b15.push_back({ prompt2[16 + k], llama_pos(16 + k), 2, false });
                }
                auto l15 = run_batch(ctx.get(), b15, n_vocab, cap);
                check_step_kv_rows("phaseB_n15", refs);
                for (int k = 0; k < 5; ++k) {
                    check_logits("phaseB_seq0", l15[k],     ref0.logits[k], ref0.tokens[k + 1]);
                    check_logits("phaseB_seq1", l15[5 + k], ref1.logits[k], ref1.tokens[k + 1]);
                }
            }

            // Phase C: n_tokens = 16 realized rows across seq 0 + seq 1 (8 + 8), disjoint sparse selections > n_slots = 64.
            {
                std::vector<batch_item> b16;
                std::vector<std::pair<const serial_ref *, std::pair<int, int>>> refs;
                for (int k = 0; k < 8; ++k) {
                    b16.push_back({ ref0.tokens[5 + k], llama_pos(165 + k), 0, true });
                    refs.push_back({ &ref0, { k, 5 + k } });
                }
                for (int k = 0; k < 8; ++k) {
                    b16.push_back({ ref1.tokens[5 + k], llama_pos(165 + k), 1, true });
                    refs.push_back({ &ref1, { 8 + k, 5 + k } });
                }
                auto l16 = run_batch(ctx.get(), b16, n_vocab, cap);
                check_step_kv_rows("phaseC_n16", refs);
                for (int k = 0; k < 8; ++k) {
                    check_logits("phaseC_seq0", l16[k],     ref0.logits[5 + k], ref0.tokens[6 + k]);
                    check_logits("phaseC_seq1", l16[8 + k], ref1.logits[5 + k], ref1.tokens[6 + k]);
                }
            }

            // Phase D1: n_tokens = 17 realized rows (16 -> 17 staged threshold, non-contiguous hole fill) on seq 0, reject verify 1..16 (pos 174).
            {
                std::vector<batch_item> b17;
                for (int k = 0; k < 17; ++k) {
                    const llama_token tok = (k == 0) ? ref0.tokens[13] : llama_token((ref0.tokens[13 + k] + 5) % n_vocab);
                    b17.push_back({ tok, llama_pos(173 + k), 0, k == 0 });
                }
                auto l17 = run_batch(ctx.get(), b17, n_vocab, cap);
                check_step_kv_rows("phaseD1_n17_rej1", {{ &ref0, { 0, 13 } }});
                check_logits("phaseD1_off0", l17[0], ref0.logits[13], ref0.tokens[14]);
                if (!llama_memory_seq_rm(mem, 0, 174, -1)) {
                    throw std::runtime_error("QSA packed verify: Phase D1 seq_rm(pos 174) failed");
                }
            }

            // Phase D2: 18-token batch (base 174 + 17 verify tokens 0..16) on seq 0, forced rejection at verify pos 0 (pos 175).
            {
                std::vector<batch_item> b18;
                for (int k = 0; k < 18; ++k) {
                    const llama_token tok = (k == 0) ? ref0.tokens[14] : llama_token((ref0.tokens[14 + k] + 7) % n_vocab);
                    b18.push_back({ tok, llama_pos(174 + k), 0, k == 0 });
                }
                auto l18 = run_batch(ctx.get(), b18, n_vocab, cap);
                check_step_kv_rows("phaseD2_n18_rej0", {{ &ref0, { 0, 14 } }});
                check_logits("phaseD2_off0", l18[0], ref0.logits[14], ref0.tokens[15]);
                if (!llama_memory_seq_rm(mem, 0, 175, -1)) {
                    throw std::runtime_error("QSA packed verify: Phase D2 seq_rm(pos 175) failed");
                }
            }

            // Phase D3: 17-token verify batch with own-token appends (accept 0..1 at 175..176, reject at verify pos 2 = pos 177).
            {
                std::vector<batch_item> b17;
                std::vector<std::pair<const serial_ref *, std::pair<int, int>>> refs;
                for (int k = 0; k < 17; ++k) {
                    const llama_token tok = (k < 2) ? ref0.tokens[15 + k] : llama_token((ref0.tokens[15 + k] + 9) % n_vocab);
                    b17.push_back({ tok, llama_pos(175 + k), 0, k < 2 });
                    if (k < 2) {
                        refs.push_back({ &ref0, { k, 15 + k } });
                    }
                }
                auto l17 = run_batch(ctx.get(), b17, n_vocab, cap);
                check_step_kv_rows("phaseD3_n17_rej2", refs);
                for (int k = 0; k < 2; ++k) {
                    check_logits("phaseD3_off", l17[k], ref0.logits[15 + k], ref0.tokens[16 + k]);
                }
                if (!llama_memory_seq_rm(mem, 0, 177, -1)) {
                    throw std::runtime_error("QSA packed verify: Phase D3 seq_rm(pos 177) failed");
                }
            }

            // Phase E: GDN state check + checkpoint save/restore after rollback into seq 2, then 17-token verify + reject at pos 16.
            {
                const auto gdn_post = capture_gdn_state(ctx.get(), 0);
                if (pass_idx == 0) {
                    untiered_oracle.gdn_post_rollback = gdn_post;
                } else if (gdn_post != untiered_oracle.gdn_post_rollback) {
                    throw std::runtime_error("QSA packed verify: GDN state post-rollback mismatch vs untiered");
                }

                const size_t ckpt_sz = llama_state_seq_get_size(ctx.get(), 0);
                std::vector<uint8_t> ckpt(ckpt_sz);
                if (llama_state_seq_get_data(ctx.get(), ckpt.data(), ckpt.size(), 0) != ckpt_sz) {
                    throw std::runtime_error("QSA packed verify: llama_state_seq_get_data failed");
                }

                // Clear seq 0 and seq 2, restore checkpoint into seq 2.
                llama_memory_seq_rm(mem, 0, -1, -1);
                llama_memory_seq_rm(mem, 2, -1, -1);
                if (llama_state_seq_set_data(ctx.get(), ckpt.data(), ckpt.size(), 2) != ckpt_sz) {
                    throw std::runtime_error("QSA packed verify: llama_state_seq_set_data failed");
                }

                // Flush 1 token at pos 177 on restored seq 2 and verify GDN state bytes + logits.
                auto l_177 = run_batch(ctx.get(), {{ ref0.tokens[17], 177, 2, true }}, n_vocab, cap);
                check_step_kv_rows("phaseE_restore_177", {{ &ref0, { 0, 17 } }});
                check_logits("phaseE_restore_177", l_177[0], ref0.logits[17], ref0.tokens[18]);
                const auto gdn_178 = capture_gdn_state(ctx.get(), 2);
                if (pass_idx == 0) {
                    untiered_oracle.gdn_178 = gdn_178;
                } else if (gdn_178 != untiered_oracle.gdn_178) {
                    throw std::runtime_error("QSA packed verify: GDN state at 178 mismatch vs untiered");
                }

                // Now run 17-token verify batch on restored seq 2 (pos 178..194) and reject at verify position 16 (pos 194).
                std::vector<batch_item> b17;
                std::vector<std::pair<const serial_ref *, std::pair<int, int>>> refs;
                for (int k = 0; k < 17; ++k) {
                    const llama_token tok = (k < 16) ? ref0.tokens[18 + k] : llama_token((ref0.tokens[18 + k] + 3) % n_vocab);
                    b17.push_back({ tok, llama_pos(178 + k), 2, k < 16 });
                    if (k < 16) {
                        refs.push_back({ &ref0, { k, 18 + k } });
                    }
                }
                auto l17 = run_batch(ctx.get(), b17, n_vocab, cap);
                check_step_kv_rows("phaseE_n17_rej16", refs);
                for (int k = 0; k < 16; ++k) {
                    check_logits("phaseE_off", l17[k], ref0.logits[18 + k], ref0.tokens[19 + k]);
                }
                if (!llama_memory_seq_rm(mem, 2, 194, -1)) {
                    throw std::runtime_error("QSA packed verify: Phase E seq_rm(pos 16) failed");
                }
                const auto gdn_194 = capture_gdn_state(ctx.get(), 2);
                if (pass_idx == 0) {
                    untiered_oracle.gdn_194 = gdn_194;
                } else if (gdn_194 != untiered_oracle.gdn_194) {
                    throw std::runtime_error("QSA packed verify: GDN state at 194 mismatch vs untiered");
                }
            }

            // Phase F: multi-sequence n_tokens = 18 (> 16) non-contiguous packed decode across seq 1 + seq 2.
            {
                std::vector<batch_item> b18;
                std::vector<std::pair<const serial_ref *, std::pair<int, int>>> refs;
                for (int k = 0; k < 9; ++k) {
                    b18.push_back({ ref1.tokens[13 + k], llama_pos(173 + k), 1, true });
                    refs.push_back({ &ref1, { k, 13 + k } });
                }
                for (int k = 0; k < 9; ++k) {
                    b18.push_back({ ref0.tokens[34], llama_pos(194 + k), 2, k == 0 });
                    if (k == 0) {
                        refs.push_back({ &ref0, { 9, 34 } });
                    }
                }
                auto l18 = run_batch(ctx.get(), b18, n_vocab, cap);
                check_step_kv_rows("phaseF_n18_multiseq", refs);
                for (int k = 0; k < 9; ++k) {
                    check_logits("phaseF_seq1", l18[k], ref1.logits[13 + k], ref1.tokens[14 + k]);
                }
                check_logits("phaseF_seq2", l18[9], ref0.logits[34], ref0.tokens[35]);
            }

            std::fprintf(stderr, "QSA packed verify oracle [%s %-16s] PASS (15/16/17/18 rows, rollback 0/1/3/16, ckpt restore, GDN+kv_rows exact)\n",
                    dev_label, pc.name);
        }
    }

    // Tight capacity boundary E2E oracle (capacity - 1, capacity, capacity + 1) with exact QSA tail + kv_tail_tokens on CPU and GPU.
    {
        auto gguf_cap = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true, false, 4);
        gguf_set_val_u32(gguf_cap.get(), llama_arch_kv_name(LLM_ARCH_QWEN4EXP, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 16);

        for (const auto & [dev_label, dev] : targets) {
            if (!dev) {
                continue;
            }
            auto mp = llama_model_default_params();
            ggml_backend_dev_t devices[] = { dev, nullptr };
            mp.devices = devices;
            mp.n_gpu_layers = (dev_label[0] == 'G') ? 99 : 0;
            llama_model_ptr cap_model(llama_model_init_from_user(gguf_cap.get(), set_tensor_data, &data, mp));
            if (!cap_model) {
                throw std::runtime_error("QSA capacity verify: failed to create model");
            }

            const uint32_t cap_vocab = llama_vocab_n_tokens(llama_model_get_vocab(cap_model.get()));
            // 287 = 71 * 4 + 3 -> forces 3 incomplete QSA tail tokens; +8=295, +9=304, +72=376 (376 % 4 == 0, then +3=379)
            const auto p_pre   = get_tokens(287, cap_vocab, seed + 101);
            const auto p_b8    = get_tokens(8,   cap_vocab, seed + 102);
            const auto p_b9    = get_tokens(9,   cap_vocab, seed + 103);
            const auto p_b75   = get_tokens(75,  cap_vocab, seed + 104);

            auto make_cap_cp = [&](uint32_t kv_resident, uint32_t kv_tail_tokens) {
                auto cp = llama_context_default_params();
                cp.n_ctx           = 1024;
                cp.n_batch         = 512;
                cp.n_ubatch        = 128;
                cp.n_seq_max       = 1;
                cp.n_rs_seq        = 24;
                cp.n_threads       = cp.n_threads_batch = 2;
                cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                cp.kv_unified      = true;
                cp.offload_kqv     = (dev_label[0] == 'G');
                cp.type_k          = GGML_TYPE_F16;
                cp.type_v          = GGML_TYPE_F16;
                cp.kv_resident     = kv_resident;
                cp.kv_tail_tokens  = kv_tail_tokens;
                cp.kv_tail_type    = GGML_TYPE_F16;
                return cp;
            };

            auto run_cap_seq = [&](uint32_t kv_resident, uint32_t kv_tail_tokens, const char * gather_env,
                    uint32_t expected_rows, uint32_t expected_chunk_n8, uint32_t expected_chunk_n75) {
                env_guard g_env("BEEHIVE_KV_GATHER_ROWS", gather_env);
                auto cp = make_cap_cp(kv_resident, kv_tail_tokens);
                llama_context_ptr ctx(llama_init_from_model(cap_model.get(), cp));
                if (!ctx) {
                    throw std::runtime_error("QSA capacity verify: failed to create context");
                }
                if (expected_rows > 0) {
                    auto * hyb = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx.get()));
                    auto * kv  = hyb ? dynamic_cast<llama_kv_cache *>(hyb->get_mem_attn()) : nullptr;
                    if (!kv) {
                        throw std::runtime_error("QSA capacity verify: expected llama_kv_cache");
                    }
                    const uint32_t got_rows = kv->get_kv_tier_max_gather_rows(1);
                    if (got_rows != expected_rows) {
                        throw std::runtime_error("QSA capacity verify: max_gather_rows mismatch");
                    }
                    const uint32_t c_n8  = kv->get_kv_tier_safe_gather_chunk(8,  19, false, 3, 1, 295);
                    const uint32_t c_n75 = kv->get_kv_tier_safe_gather_chunk(75, 19, true,  3, 1, 379);
                    if (c_n8 != expected_chunk_n8 || c_n75 != expected_chunk_n75) {
                        std::fprintf(stderr, "QSA capacity verify [%s g=%s]: got chunk_n8=%u (exp %u), chunk_n75=%u (exp %u)\n",
                                dev_label, gather_env ? gather_env : "null", c_n8, expected_chunk_n8, c_n75, expected_chunk_n75);
                        throw std::runtime_error("QSA capacity verify: safe gather chunk mismatch");
                    }
                }

                auto eval_vec = [&](const std::vector<llama_token> & toks, llama_pos pos0) -> std::vector<float> {
                    common_batch batch(ctx.get());
                    for (size_t i = 0; i < toks.size(); ++i) {
                        batch.add(toks[i], pos0 + llama_pos(i), 0, i + 1 == toks.size());
                    }
                    if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                        throw std::runtime_error("QSA capacity verify: llama_process failed");
                    }
                    const float * l = llama_get_logits_ith(ctx.get(), int32_t(toks.size()) - 1);
                    if (!l) {
                        throw std::runtime_error("QSA capacity verify: missing logits");
                    }
                    for (uint32_t v = 0; v < cap_vocab; ++v) {
                        if (!std::isfinite(l[v])) {
                            throw std::runtime_error("QSA capacity verify: non-finite logits");
                        }
                    }
                    return std::vector<float>(l, l + cap_vocab);
                };

                std::vector<float> all_logits;
                auto l0 = eval_vec(p_pre, 0);
                auto l1 = eval_vec(p_b8,  287);
                auto l2 = eval_vec(p_b9,  295);
                auto l3 = eval_vec(p_b75, 304);
                all_logits.insert(all_logits.end(), l0.begin(), l0.end());
                all_logits.insert(all_logits.end(), l1.begin(), l1.end());
                all_logits.insert(all_logits.end(), l2.begin(), l2.end());
                all_logits.insert(all_logits.end(), l3.begin(), l3.end());
                return all_logits;
            };

            const auto oracle_no_tail   = run_cap_seq(0, 0,  nullptr, 0, 0, 0);
            const auto oracle_with_tail = run_cap_seq(0, 64, nullptr, 0, 0, 0);

            struct cap_case {
                const char * name;
                uint32_t     kv_resident;
                uint32_t     kv_tail_tokens;
                const char * gather_env;
                uint32_t     exp_rows;
                uint32_t     exp_c8;
                uint32_t     exp_c75;
            };
            // For n_q=8, n_kv_sel=19 (unaligned): 8*19=152 pages -> cap-1=151 (608 rows, c8=7), cap=152 (612 rows, c8=8), cap+1=153 (616 rows, c8=8, splits n_q=9).
            // For g=132 (cap=32 pages): c8=32/19=1, c75=32/9=3.
            const cap_case cap_cases[] = {
                { "cap-1_g608",    256, 0,  "608", 608, 7, 16 },
                { "cap_g612",      256, 0,  "612", 612, 8, 16 },
                { "cap+1_g616",    256, 0,  "616", 616, 8, 17 },
                { "tight_g132",    256, 0,  "132", 132, 1, 3  },
                { "kv_tail64_res", 256, 64, "132", 0,   0, 0  },
            };
            for (const auto & cc : cap_cases) {
                const auto got = run_cap_seq(cc.kv_resident, cc.kv_tail_tokens, cc.gather_env,
                        cc.exp_rows, cc.exp_c8, cc.exp_c75);
                const auto & ref = (cc.kv_tail_tokens > 0) ? oracle_with_tail : oracle_no_tail;
                const double e = nmse(ref, got);
                if (!(e < 1.0e-5)) {
                    std::fprintf(stderr, "QSA capacity verify [%s %-14s] NMSE=%.6g >= 1e-5\n",
                            dev_label, cc.name, e);
                    throw std::runtime_error("QSA capacity verify: logit NMSE >= 1e-5");
                }
                for (size_t seg = 0; seg < 4; ++seg) {
                    const size_t off = seg * cap_vocab;
                    if (greedy_tok(got.data() + off, cap_vocab) != greedy_tok(ref.data() + off, cap_vocab)) {
                        throw std::runtime_error("QSA capacity verify: greedy token mismatch");
                    }
                }
                std::fprintf(stderr, "QSA capacity verify [%s %-14s] PASS (NMSE=%.3e, zero aborts)\n",
                        dev_label, cc.name, e);
            }
        }
    }

    return 0;
}

// QSA can elide the ordinary mask, but exact-tail planning still needs it.
static int test_qsa_exact_tail(const size_t seed) {
    auto gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    tensor_data_params data = { seed, 0.1f };
    auto mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
    mp.devices = devices;
    llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &data, mp));
    if (!model) {
        throw std::runtime_error("failed to create sparse QSA tail fixture");
    }
    const auto tokens = get_tokens(32, 128, seed + 1);
    std::vector<float> reference;
    for (bool tail : { false, true }) {
        auto cp = llama_context_default_params();
        cp.n_ctx = 512;
        cp.n_batch = cp.n_ubatch = 32;
        cp.n_threads = cp.n_threads_batch = 2;
        cp.offload_kqv = false;
        cp.type_k = cp.type_v = tail ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0;
        cp.kv_tail_tokens = 64;
        cp.kv_tail_type = GGML_TYPE_F16;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        if (!ctx) {
            throw std::runtime_error("failed to create sparse QSA tail context");
        }
        kvarn_restore_decode(ctx.get(), tokens, 0, 0);
        auto logits = kvarn_restore_decode(ctx.get(), get_tokens(16, 128, seed + 2), 32, 0);
        if (!tail) {
            reference = std::move(logits);
        } else {
            // Both overlays cover every visible row with identical rotations.
            // The masked body's quantization must not change exact-tail logits.
            float max_error = 0.0f;
            for (size_t i = 0; i < logits.size(); ++i) {
                max_error = std::max(max_error, std::abs(logits[i] - reference[i]));
                if (!std::isfinite(logits[i])) {
                    throw std::runtime_error("sparse QSA exact-tail logits are not finite");
                }
            }
            std::fprintf(stderr, "QSA exact-tail max error=%g NMSE=%g\n", max_error, nmse(reference, logits));
            if (max_error > 1.0e-6f) {
                throw std::runtime_error("sparse QSA exact-tail logits depend on masked body precision");
            }
        }
    }
    return 0;
}

static int test_qwen4_layerwise(const size_t seed) {
    struct lw_env_guard {
        const char * name;
        std::string  prev;
        bool         had_prev = false;

        lw_env_guard(const char * n, const char * val) : name(n) {
            if (const char * cur = std::getenv(n)) {
                had_prev = true;
                prev = cur;
            }
            set(val);
        }
        ~lw_env_guard() {
            set(had_prev ? prev.c_str() : nullptr);
        }
        void set(const char * val) const {
#ifdef _WIN32
            _putenv_s(name, val ? val : "");
#else
            if (val && val[0] != '\0') { setenv(name, val, 1); } else { unsetenv(name); }
#endif
        }
    };

    const auto greedy_tok = [](const float * logits, uint32_t n_vocab) -> llama_token {
        llama_token best = 0;
        float best_val = logits[0];
        for (uint32_t v = 1; v < n_vocab; ++v) {
            if (logits[v] > best_val) {
                best_val = logits[v];
                best = llama_token(v);
            }
        }
        return best;
    };

    // 4-layer synthetic Qwen4Exp MoE model: layers 0,2 = GDN recurrent, layers 1,3 = QSA full attention.
    auto gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true, false, 4);
    gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(LLM_ARCH_QWEN4EXP, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 64);

    tensor_data_params data = { seed, 0.1f };

    std::vector<std::pair<const char *, ggml_backend_dev_t>> targets;
    targets.push_back({ "CPU", ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) });
    if (auto * gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
        targets.push_back({ "GPU", gpu_dev });
    }

    struct arm_cfg {
        const char * name;
        uint32_t n_ctx;
        uint32_t n_batch;
        uint32_t n_ubatch;
        uint32_t n_prefill;
        uint32_t kv_resident;
        bool     host_experts;
    };
    const std::vector<arm_cfg> arms = {
        { "std_b64_ub16",            512,  64,  16, 64,  0,  false },
        { "kvres64_b64_ub16",        512,  64,  16, 64,  64, false },
        { "kvres64_b128_ub32_evict", 1024, 128, 32, 320, 64, false },
        { "gpu_host_experts",        512,  64,  16, 64,  0,  true  },
    };

    for (const auto & [dev_label, dev] : targets) {
        if (!dev) {
            continue;
        }
        for (const auto & arm : arms) {
            if (arm.host_experts && dev_label[0] != 'G') {
                continue;
            }
            auto mp = llama_model_default_params();
            ggml_backend_dev_t devices[] = { dev, nullptr };
            mp.devices = devices;
            mp.n_gpu_layers = (dev_label[0] == 'G') ? 99 : 0;
            const llama_model_tensor_buft_override host_exps[] = {
                { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() },
                { nullptr, nullptr },
            };
            if (arm.host_experts) {
                mp.tensor_buft_overrides = host_exps;
            }
            llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &data, mp));
            if (!model) {
                throw std::runtime_error("qwen4 layerwise: failed to create model");
            }

            const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
            const auto prompt = get_tokens(arm.n_prefill, n_vocab, seed + 41);

            struct run_out {
                std::vector<std::vector<float>> logits;
                std::vector<llama_token>        greedy;
                std::vector<uint8_t>            gdn_state;
            };

            const auto run_mode = [&](const char * lw_val) -> run_out {
                lw_env_guard g("LLAMA_LAYERWISE_PREFILL", lw_val);
                auto cp = llama_context_default_params();
                cp.n_ctx           = arm.n_ctx;
                cp.n_batch         = arm.n_batch;
                cp.n_ubatch        = arm.n_ubatch;
                cp.n_seq_max       = 1;
                cp.n_rs_seq        = 8;
                cp.n_threads       = cp.n_threads_batch = 2;
                cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                cp.kv_unified      = true;
                cp.offload_kqv     = (dev_label[0] == 'G');
                cp.type_k          = GGML_TYPE_F16;
                cp.type_v          = GGML_TYPE_F16;
                cp.kv_resident     = arm.kv_resident;

                llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
                if (!ctx) {
                    throw std::runtime_error("qwen4 layerwise: failed to create context");
                }

                run_out out;
                // Prefill in chunks of arm.n_batch (multiple ubatches per batch since arm.n_batch = 4 * arm.n_ubatch).
                for (uint32_t off = 0; off < arm.n_prefill; off += arm.n_batch) {
                    const uint32_t cur_n = std::min(arm.n_batch, arm.n_prefill - off);
                    common_batch batch(ctx.get());
                    std::vector<int32_t> out_idxs;
                    for (uint32_t i = 0; i < cur_n; ++i) {
                        // Request logits at every ubatch boundary so all 4 ubatches are verified.
                        const bool is_out = ((i + 1) % arm.n_ubatch == 0) || (i + 1 == cur_n);
                        batch.add(prompt[off + i], llama_pos(off + i), 0, is_out);
                        if (is_out) {
                            out_idxs.push_back(int32_t(i));
                        }
                    }
                    if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                        throw std::runtime_error("qwen4 layerwise: prefill llama_process failed");
                    }
                    for (int32_t idx : out_idxs) {
                        const float * l = llama_get_logits_ith(ctx.get(), idx);
                        if (!l) {
                            throw std::runtime_error("qwen4 layerwise: missing prefill logits");
                        }
                        for (uint32_t v = 0; v < n_vocab; ++v) {
                            if (!std::isfinite(l[v])) {
                                throw std::runtime_error("qwen4 layerwise: non-finite prefill logits");
                            }
                        }
                        out.logits.emplace_back(l, l + n_vocab);
                        out.greedy.push_back(greedy_tok(l, n_vocab));
                    }
                }

                // Follow-up 4-token decode after layer-wise prefill.
                llama_token next_tok = out.greedy.back();
                for (uint32_t step = 0; step < 4; ++step) {
                    common_batch batch(ctx.get());
                    batch.add(next_tok, llama_pos(arm.n_prefill + step), 0, true);
                    if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                        throw std::runtime_error("qwen4 layerwise: decode llama_process failed");
                    }
                    const float * l = llama_get_logits_ith(ctx.get(), 0);
                    if (!l) {
                        throw std::runtime_error("qwen4 layerwise: missing decode logits");
                    }
                    out.logits.emplace_back(l, l + n_vocab);
                    next_tok = greedy_tok(l, n_vocab);
                    out.greedy.push_back(next_tok);
                }

                const size_t gdn_sz = llama_state_seq_get_size_ext(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                if (gdn_sz == 0) {
                    throw std::runtime_error("qwen4 layerwise: empty GDN partial state");
                }
                out.gdn_state.resize(gdn_sz);
                if (llama_state_seq_get_data_ext(ctx.get(), out.gdn_state.data(), out.gdn_state.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != gdn_sz) {
                    throw std::runtime_error("qwen4 layerwise: GDN state size mismatch");
                }
                return out;
            };

            const auto ref = run_mode("0");
            const auto cand = run_mode("2");

            if (ref.logits.size() != cand.logits.size()) {
                throw std::runtime_error("qwen4 layerwise: logit step count mismatch");
            }
            double max_nmse = 0.0;
            for (size_t i = 0; i < ref.logits.size(); ++i) {
                const double e = nmse(ref.logits[i], cand.logits[i]);
                max_nmse = std::max(max_nmse, e);
                if (!(e < 1.0e-5)) {
                    std::fprintf(stderr, "qwen4 layerwise [%s %s] step=%zu NMSE=%.6g >= 1e-5\n",
                            dev_label, arm.name, i, e);
                    throw std::runtime_error("qwen4 layerwise: logit NMSE >= 1e-5");
                }
                if (ref.greedy[i] != cand.greedy[i]) {
                    std::fprintf(stderr, "qwen4 layerwise [%s %s] step=%zu greedy=%d != ref=%d\n",
                            dev_label, arm.name, i, cand.greedy[i], ref.greedy[i]);
                    throw std::runtime_error("qwen4 layerwise: greedy token mismatch");
                }
            }
            if (ref.gdn_state != cand.gdn_state) {
                // Compare float payloads if non-identical bytes exist due to FMA order; check byte equality first, then tight NMSE.
                if (ref.gdn_state.size() != cand.gdn_state.size()) {
                    throw std::runtime_error("qwen4 layerwise: GDN state byte size mismatch");
                }
                // Check raw byte parity or float parity on recurrent tensor data.
                const size_t n_f = ref.gdn_state.size() / sizeof(float);
                const auto * rf = reinterpret_cast<const float *>(ref.gdn_state.data());
                const auto * cf = reinterpret_cast<const float *>(cand.gdn_state.data());
                double num = 0.0, den = 0.0;
                for (size_t k = 0; k < n_f; ++k) {
                    if (std::isfinite(rf[k]) && std::isfinite(cf[k])) {
                        const double d = double(rf[k]) - double(cf[k]);
                        num += d * d;
                        den += double(rf[k]) * double(rf[k]);
                    }
                }
                const double gdn_nmse = den > 0.0 ? num / den : num;
                if (!(gdn_nmse < 1.0e-8)) {
                    std::fprintf(stderr, "qwen4 layerwise [%s %s] GDN state NMSE=%.6g\n",
                            dev_label, arm.name, gdn_nmse);
                    throw std::runtime_error("qwen4 layerwise: GDN state mismatch");
                }
            }

            std::fprintf(stderr, "qwen4 layerwise [%s %-22s] PASS (steps=%zu max_nmse=%.3e greedy=exact gdn=parity)\n",
                    dev_label, arm.name, ref.logits.size(), max_nmse);
        }
    }
    return 0;
}

// Regression for the ordinary --cache-ram KVarN restore bug: with one physical
// stream per sequence (-np > 1, not unified), a SELF_CONTAINED state omitted the
// F16-only stage rows (the permanent group-0 sink and an unsealed live group).
// The restore then read whatever the destination stage happened to contain, so
// it matched only when restored into the slot that produced it and still held
// that data. A restore after a data-clearing memory clear, into another
// sequence, or into a slot overwritten by unrelated work must be equivalent.
static int test_kvarn_state_restore(const size_t seed) {
    // The shared filler pool must use this fixture's low-amplitude weights.
    init_normal_pool(seed, 1.0e-2f);
    int failures = 0;
    // LLAMA isolates the KVarN attention cache; QWEN35 adds the recurrent
    // state of the hybrid architecture used by the failing server test.
    for (const llm_arch arch : { LLM_ARCH_LLAMA, LLM_ARCH_QWEN35 }) {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, false);
        llama_model_params model_params = llama_model_default_params();
        model_params.progress_callback = silent_model_load_progress;
        tensor_data_params tensor_params = { seed, 1.0e-2f };
        llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tensor_params, model_params));
        if (!model) {
            throw std::runtime_error("failed to create KVarN restore test model");
        }
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

        if (arch == LLM_ARCH_QWEN35) {
            size_t recurrent_only_size = 0;
            struct partial_profile { ggml_type type; bool kvarn; uint32_t tail; };
            // Compare the same recurrent state without an overlay against
            // ordinary low-bit and KVarN caches with overwriteable exact tails.
            for (const auto profile : {
                    partial_profile{ GGML_TYPE_F16, false, 0 },
                    partial_profile{ GGML_TYPE_Q4_0, false, 128 },
                    partial_profile{ GGML_TYPE_F16, true, 128 } }) {
                llama_context_params params = llama_context_default_params();
                params.n_ctx = 1024;
                params.n_batch = 256;
                params.n_ubatch = 64;
                params.n_seq_max = 2;
                params.kv_unified = false;
                params.n_threads = params.n_threads_batch = 2;
                params.offload_kqv = false;
                params.type_k = params.type_v = profile.type;
                params.kv_tail_tokens = profile.tail;
                if (profile.kvarn) {
                    params.kvarn = llama_kvarn_params_for_type(LLAMA_KVARN_K4V4_G128);
                }
                llama_context_ptr ctx(llama_init_from_model(model.get(), params));
                if (!ctx) {
                    throw std::runtime_error("failed to create hybrid partial-tail context");
                }
                kvarn_restore_decode(ctx.get(), get_tokens(256, n_vocab, seed + 1), 0, 0);
                constexpr auto flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
                const size_t size = llama_state_seq_get_size_ext(ctx.get(), 0, flags);
                if (profile.tail == 0) {
                    recurrent_only_size = size;
                } else if (size <= recurrent_only_size) {
                    throw std::runtime_error("hybrid partial checkpoint omitted the overwriteable exact tail");
                }
                std::vector<uint8_t> state(size);
                if (size == 0 || llama_state_seq_get_data_ext(ctx.get(), state.data(), size, 0, flags) != size ||
                        llama_state_seq_set_data_ext(ctx.get(), state.data(), size, 0, flags) != size) {
                    throw std::runtime_error("hybrid partial-tail checkpoint did not round-trip");
                }
            }
        }

        // 256 ends on a sealed record boundary (like the 1,792-token server entry);
        // 300 leaves an unsealed live group that exists only in the F16 stage.
        for (const uint32_t n_seq : { 1u, 2u }) {
            for (const uint32_t n_prefix : { 256u, 300u }) {
                // Recurrent memory has no suffix rollback snapshots in this fixture.
                // LLAMA also checks replay within and across the final group boundary.
                std::set<uint32_t> continuation_positions = { n_prefix };
                if (arch == LLM_ARCH_LLAMA) {
                    continuation_positions.insert(n_prefix - 2);
                    continuation_positions.insert(n_prefix/128*128 - 2);
                }
                for (const uint32_t n_keep : continuation_positions) {
                    llama_context_params params = llama_context_default_params();
                    params.n_ctx = 1024;
                    params.n_batch = 512;
                    params.n_ubatch = 64;
                    params.n_seq_max = n_seq;
                    params.kv_unified = false;
                    params.n_threads = 4;
                    params.n_threads_batch = 4;
                    params.offload_kqv = false;
                    params.kvarn = llama_kvarn_params_for_type(LLAMA_KVARN_K4V4_G128);
                    llama_context_ptr ctx(llama_init_from_model(model.get(), params));
                    if (!ctx) {
                        throw std::runtime_error("failed to create KVarN restore test context");
                    }
                    llama_memory_t mem = llama_get_memory(ctx.get());
                    const auto * hybrid = dynamic_cast<const llama_memory_hybrid *>(mem);
                    if (dynamic_cast<const llama_kv_cache_kvarn *>(hybrid ? hybrid->get_mem_attn() : mem) == nullptr) {
                        fprintf(stderr, "%s: KVarN restore test did not construct KVarN storage\n", llama_arch_name(arch));
                        return 1;
                    }

                    const auto prefix = get_tokens(n_prefix, n_vocab, seed + 1);
                    const auto suffix = get_tokens(24, n_vocab, seed + 2);
                    const auto unrelated = get_tokens(200, n_vocab, seed + 3);
                    const llama_pos p_suffix = llama_pos(n_keep);
                    constexpr llama_state_seq_flags flags = LLAMA_STATE_SEQ_FLAGS_SELF_CONTAINED;

                    kvarn_restore_decode(ctx.get(), prefix, 0, 0);
                    std::vector<uint8_t> state(llama_state_seq_get_size_ext(ctx.get(), 0, flags));
                    if (state.empty() ||
                            llama_state_seq_get_data_ext(ctx.get(), state.data(), state.size(), 0, flags) != state.size()) {
                        throw std::runtime_error("failed to save KVarN sequence state");
                    }
                    // Reference: trim the original live state before continuing. This
                    // includes reopening a sealed group, whose surviving F16 rows are
                    // required by both attention and re-sealing after suffix rollback.
                    if (!llama_memory_seq_rm(mem, 0, p_suffix, -1)) {
                        throw std::runtime_error("failed to trim live KVarN reference state");
                    }
                    const auto reference = kvarn_restore_decode(ctx.get(), suffix, p_suffix, 0);

                    const auto check = [&](const char * name, llama_seq_id seq_id) {
                        if (llama_state_seq_set_data_ext(ctx.get(), state.data(), state.size(), seq_id, flags) != state.size()) {
                            fprintf(stderr, "%s prefix %u %s: KVarN state restore failed\n", llama_arch_name(arch), n_prefix, name);
                            ++failures;
                            return;
                        }
                        if (!llama_memory_seq_rm(mem, seq_id, p_suffix, -1)) {
                            throw std::runtime_error("failed to trim restored KVarN state");
                        }
                        const auto restored = kvarn_restore_decode(ctx.get(), suffix, p_suffix, seq_id);
                        // The restored state and the executed graph are identical, so the
                        // continuation must be bit-exact. Before the fix a restore into the
                        // overwritten sequence differed only at ~1e-14 on this tiny model.
                        const double err = nmse(reference, restored);
                        const bool ok = reference == restored;
                        fprintf(stderr, "%-6s streams %u prefix %u keep %u %-34s nmse = %.3e %s\n",
                                llama_arch_name(arch), n_seq, n_prefix, n_keep, name, err, ok ? "OK" : "FAIL");
                        failures += ok ? 0 : 1;
                    };

                    // Another sequence has its own, never-written physical stream.
                    if (n_seq > 1) {
                        check("restore into fresh sequence 1", 1);
                        llama_memory_seq_rm(mem, 1, -1, -1);
                    }

                    // The original sequence after unrelated work has overwritten its stage.
                    llama_memory_seq_rm(mem, 0, -1, -1);
                    kvarn_restore_decode(ctx.get(), unrelated, 0, 0);
                    llama_memory_seq_rm(mem, 0, -1, -1);
                    check("restore into overwritten sequence 0", 0);

                    // The original sequence after all model memory data was zeroed.
                    llama_memory_clear(mem, true);
                    check("restore after hard memory clear", 0);
                }
            }
        }
    }

    return failures == 0 ? 0 : 1;
}

static int test_kvarn_tier_parity(const size_t seed) {
    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gpu_dev) {
        fprintf(stderr, "test_kvarn_tier_parity: no GPU device, skipping CUDA KVarN tier parity check\n");
        return 0;
    }

    init_normal_pool(seed, 1.0e-2f);
    auto gguf_ctx = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true, false, 4);
    gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(LLM_ARCH_QWEN4EXP, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 64);

    tensor_data_params data = { seed, 1.0e-2f };
    ggml_backend_dev_t devices[] = { gpu_dev, nullptr };
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = 99;
    mp.progress_callback = silent_model_load_progress;
    llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &data, mp));
    if (!model) {
        throw std::runtime_error("test_kvarn_tier_parity: failed to create model");
    }

    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const auto prefill_toks   = get_tokens(1020, n_vocab, seed + 1);
    const auto rollover_toks  = get_tokens(12,   n_vocab, seed + 2);
    const auto side_toks      = get_tokens(32,   n_vocab, seed + 3);
    const auto side_dec_toks  = get_tokens(4,    n_vocab, seed + 4);
    const auto post_side_toks = get_tokens(4,    n_vocab, seed + 5);
    const auto div_a_pre      = get_tokens(64,   n_vocab, seed + 6);
    const auto div_a_dec      = get_tokens(4,    n_vocab, seed + 7);
    const auto unrelated_toks = get_tokens(256,  n_vocab, seed + 8);
    const auto div_b_pre      = get_tokens(132,  n_vocab, seed + 9);
    const auto div_b_dec      = get_tokens(4,    n_vocab, seed + 10);

    struct kvarn_run_out {
        std::vector<float> l_prefill;
        std::vector<float> l_rollover;
        std::vector<float> l_side;
        std::vector<float> l_post_side;
        std::vector<float> l_div_a;
        std::vector<float> l_div_b;
        bool tiered = false;
        uint64_t hits = 0;
        uint64_t misses = 0;
        uint64_t evictions = 0;
    };

    auto run_arm = [&](uint32_t kv_res) -> kvarn_run_out {
        auto cp = llama_context_default_params();
        cp.n_ctx = 2048;
        cp.n_batch = 256;
        cp.n_ubatch = 128;
        cp.n_seq_max = 2;
        cp.kv_unified = true;
        cp.n_threads = cp.n_threads_batch = 2;
        cp.offload_kqv = true;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.kvarn = llama_kvarn_params_for_type(LLAMA_KVARN_K4V4_G128);
        cp.kv_tail_tokens = 128;
        cp.kv_resident = kv_res;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        if (!ctx) {
            throw std::runtime_error("test_kvarn_tier_parity: failed to create context");
        }
        llama_memory_t mem = llama_get_memory(ctx.get());
        auto * hybrid = dynamic_cast<llama_memory_hybrid *>(mem);
        auto * kvarn_cache = dynamic_cast<llama_kv_cache_kvarn *>(hybrid ? hybrid->get_mem_attn() : mem);
        if (!kvarn_cache) {
            throw std::runtime_error("test_kvarn_tier_parity: did not construct KVarN cache");
        }

        kvarn_run_out out;
        out.tiered = kvarn_cache->is_kv_tiered();
        if ((kv_res > 0) != out.tiered) {
            throw std::runtime_error("test_kvarn_tier_parity: unexpected is_kv_tiered() state");
        }

        auto run_seq = [&](const std::vector<llama_token> & toks, llama_pos pos0, llama_seq_id seq_id, bool one_by_one) {
            std::vector<float> last_logits;
            if (one_by_one) {
                for (size_t i = 0; i < toks.size(); ++i) {
                    last_logits = kvarn_restore_decode(ctx.get(), { toks[i] }, pos0 + (llama_pos) i, seq_id);
                }
            } else {
                const size_t step = llama_n_batch(ctx.get());
                for (size_t off = 0; off < toks.size(); off += step) {
                    const size_t len = std::min(step, toks.size() - off);
                    std::vector<llama_token> chunk(toks.begin() + off, toks.begin() + off + len);
                    last_logits = kvarn_restore_decode(ctx.get(), chunk, pos0 + (llama_pos) off, seq_id);
                }
            }
            return last_logits;
        };

        // 1. Prefill past resident boundary (1020 tokens across 128-token ubatches -> 8 groups > 6 resident slots)
        out.l_prefill = run_seq(prefill_toks, 0, 0, false);

        // 2. Exact-tail rollover during decode (1020 -> 1032 crossing 1024 boundary)
        out.l_rollover = run_seq(rollover_toks, 1020, 0, true);
        const llama_pos ckpt_pos = 1032;

        // 3. Interleaved side request on seq 1, then release seq 1 and continue seq 0
        run_seq(side_toks, 0, 1, false);
        out.l_side = run_seq(side_dec_toks, (llama_pos) side_toks.size(), 1, true);
        if (!llama_memory_seq_rm(mem, 1, -1, -1)) {
            throw std::runtime_error("test_kvarn_tier_parity: seq_rm(1) failed");
        }
        out.l_post_side = run_seq(post_side_toks, ckpt_pos, 0, true);

        // 4. Checkpoint save -> divergent continuation A -> overwrite -> restore -> divergent continuation B
        constexpr llama_state_seq_flags flags = LLAMA_STATE_SEQ_FLAGS_SELF_CONTAINED;
        const size_t ckpt_sz = llama_state_seq_get_size_ext(ctx.get(), 0, flags);
        std::vector<uint8_t> ckpt(ckpt_sz);
        if (ckpt_sz == 0 || llama_state_seq_get_data_ext(ctx.get(), ckpt.data(), ckpt_sz, 0, flags) != ckpt_sz) {
            throw std::runtime_error("test_kvarn_tier_parity: checkpoint save failed");
        }
        const llama_pos post_side_pos = ckpt_pos + (llama_pos) post_side_toks.size();
        run_seq(div_a_pre, post_side_pos, 0, false);
        out.l_div_a = run_seq(div_a_dec, post_side_pos + (llama_pos) div_a_pre.size(), 0, true);

        llama_memory_seq_rm(mem, 0, -1, -1);
        run_seq(unrelated_toks, 0, 0, false);
        llama_memory_seq_rm(mem, 0, -1, -1);

        if (llama_state_seq_set_data_ext(ctx.get(), ckpt.data(), ckpt_sz, 0, flags) != ckpt_sz) {
            throw std::runtime_error("test_kvarn_tier_parity: checkpoint restore failed");
        }
        run_seq(div_b_pre, post_side_pos, 0, false);
        out.l_div_b = run_seq(div_b_dec, post_side_pos + (llama_pos) div_b_pre.size(), 0, true);

        const auto stats = kvarn_cache->get_tier_stats();
        out.hits      = stats.hits;
        out.misses    = stats.misses;
        out.evictions = stats.resident_slots;
        return out;
    };

    const auto res_out  = run_arm(0);
    const auto tier_out = run_arm(512);
    fprintf(stderr, "KVarN4 Tier Stats: resident_slots_used=%llu hits=%llu misses=%llu\n",
            (unsigned long long) tier_out.evictions,
            (unsigned long long) tier_out.hits,
            (unsigned long long) tier_out.misses);
    if (tier_out.hits == 0 || tier_out.misses == 0 || tier_out.evictions == 0) {
        throw std::runtime_error("test_kvarn_tier_parity: tiered KVarN4 did not exercise real GPU hits/misses/slots");
    }

    const auto check_phase = [&](const char * label, const std::vector<float> & a, const std::vector<float> & b) {
        if (a.size() != b.size() || a.empty()) {
            throw std::runtime_error(std::string("test_kvarn_tier_parity: empty/mismatched logits at ") + label);
        }
        float max_abs = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(b[i])) {
                throw std::runtime_error(std::string("test_kvarn_tier_parity: non-finite logit at ") + label);
            }
            max_abs = std::max(max_abs, std::fabs(a[i] - b[i]));
        }
        const double err = nmse(a, b);
        const auto argmax = [](const std::vector<float> & v) {
            return std::distance(v.begin(), std::max_element(v.begin(), v.end()));
        };
        const bool tok_match = argmax(a) == argmax(b);
        fprintf(stderr, "KVarN4 Tier Parity [%-12s] nmse=%.3e max_abs=%.3e tok_match=%d\n",
                label, err, max_abs, tok_match ? 1 : 0);
        if (err > 1.0e-5 || max_abs > 2.0e-3f || !tok_match) {
            throw std::runtime_error(std::string("test_kvarn_tier_parity: parity failed at ") + label);
        }
    };

    check_phase("prefill",      res_out.l_prefill,   tier_out.l_prefill);
    check_phase("tail_rollover",res_out.l_rollover,  tier_out.l_rollover);
    check_phase("side_call",    res_out.l_side,      tier_out.l_side);
    check_phase("post_side",    res_out.l_post_side, tier_out.l_post_side);
    check_phase("div_cont_A",   res_out.l_div_a,     tier_out.l_div_a);
    check_phase("div_cont_B",   res_out.l_div_b,     tier_out.l_div_b);
    return 0;
}

#endif // TEST_LLAMA_ARCHS_INTERNAL

static std::vector<float> get_logits(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, bool encode = false) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_ctx    = llama_n_ctx(lctx);
    const uint32_t n_tokens = tokens.size();
    common_batch batch(lctx);
    GGML_ASSERT(n_tokens <= n_ctx);
    for (uint32_t pos = 0; pos < n_tokens; pos++) {
        batch.add(tokens[pos], pos, 0, true);
    }
    if (encode) {
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get())) {
            throw std::runtime_error("failed to encode batch");
        }
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> ret;
    ret.reserve(n_tokens*n_vocab);
    for (uint32_t i = 0; i < n_tokens; i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        for (uint32_t j = 0; j < n_vocab; j++) {
            ret.push_back(logits_ith[j]);
        }
    }
    return ret;
}

// entries [n/4, n/2) are embd rows, decoded either as token/embd/token chunks or as one mixed batch
// returns the llama_process() error code
static int32_t get_logits_mixed(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, const std::vector<float> & embd, bool mixed,
        std::vector<float> & ret) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_embd   = llama_model_n_embd_inp(model);
    const uint32_t n_tokens = tokens.size();
    const uint32_t i_embd_0 = n_tokens/4;
    const uint32_t i_embd_1 = n_tokens/2;

    const std::vector<uint32_t> bounds = mixed
        ? std::vector<uint32_t>{0, n_tokens}
        : std::vector<uint32_t>{0, i_embd_0, i_embd_1, n_tokens};

    llama_memory_clear(llama_get_memory(lctx), true);
    llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));

    ret.clear();
    ret.reserve(n_tokens*n_vocab);
    for (size_t c = 0; c + 1 < bounds.size(); c++) {
        llama_batch_ext_clear(batch.get());
        for (uint32_t i = bounds[c]; i < bounds[c + 1]; i++) {
            const bool is_embd = i >= i_embd_0 && i < i_embd_1;
            const int32_t idx = is_embd
                ? llama_batch_ext_add_embd(batch.get(), 0, { embd.data() + (size_t) (i - i_embd_0)*n_embd, 1, n_embd })
                : llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            GGML_ASSERT(idx >= 0);
            const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
            llama_batch_ext_set_pos(batch.get(), idx, pos);
            llama_batch_ext_set_output_logits(batch.get(), idx, true);
        }
        const int32_t err = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (err != 0) {
            return err;
        }
        for (uint32_t i = 0; i < bounds[c + 1] - bounds[c]; i++) {
            const float * logits_ith = llama_get_logits_ith(lctx, i);
            ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
        }
    }
    return 0;
}

static bool check_causal_attn_toggle(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_past   = tokens.size();
    const uint32_t n_ubatch = llama_n_ubatch(lctx);

    GGML_ASSERT(n_past + n_ubatch/2 + n_ubatch <= llama_n_ctx(lctx));

    llama_set_causal_attn(lctx, false);

    common_batch batch(lctx);

    bool ok = true;
    uint32_t pos = n_past;
    for (const uint32_t n_tokens : { n_ubatch/2, n_ubatch }) {
        batch.clear();
        for (uint32_t i = 0; i < n_tokens; i++) {
            batch.add(tokens[i], pos++, 0, true);
        }

        const int32_t rc = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            LOG_ERR("%s: n_tokens=%u: llama_process returned %d\n", __func__, n_tokens, rc);
            ok = false;
            break;
        }

        const float * logits = llama_get_logits_ith(lctx, n_tokens - 1);
        if (logits == nullptr) {
            LOG_ERR("%s: n_tokens=%u: no logits\n", __func__, n_tokens);
            ok = false;
            break;
        }
        for (uint32_t j = 0; j < n_vocab; j++) {
            if (std::isnan(logits[j])) {
                LOG_ERR("%s: n_tokens=%u: nan logit\n", __func__, n_tokens);
                ok = false;
                break;
            }
        }
    }

    return ok;
}

// speculative decoding: each step decodes a token and 0 to n_draft_max drafts, then rejects the drafts
// the logits of the token must match a decode without drafts
static double check_draft_rollback(llama_model * model, const std::vector<llama_token> & tokens, const std::vector<float> & logits_ref) {
    const uint32_t n_vocab     = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_tokens    = tokens.size();
    const uint32_t n_draft_max = 2;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx           = 0;
    ctx_params.n_threads       = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.n_ubatch        = 64;
    ctx_params.n_rs_seq        = n_draft_max;

    llama_context_ptr lctx(llama_init_from_model(model, ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }

    common_batch batch(lctx.get());
    for (uint32_t pos = 0; pos < n_tokens/2; pos++) {
        batch.add(tokens[pos], pos, 0, false);
    }
    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> logits;
    std::vector<float> ref;
    for (uint32_t pos = n_tokens/2; pos < n_tokens; pos++) {
        batch.clear();
        batch.add(tokens[pos], pos, 0, true);
        const uint32_t n_draft = pos % (n_draft_max + 1);
        for (uint32_t i = 1; i <= n_draft; i++) {
            batch.add((tokens[pos] + i) % n_vocab, pos + i, 0, true);
        }
        if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode batch");
        }

        const float * logits_ith = llama_get_logits_ith(lctx.get(), 0);
        logits.insert(logits.end(), logits_ith, logits_ith + n_vocab);
        ref.insert(ref.end(), logits_ref.begin() + (size_t) pos*n_vocab, logits_ref.begin() + (size_t) (pos + 1)*n_vocab);

        if (!llama_memory_seq_rm(llama_get_memory(lctx.get()), 0, pos + 1, -1)) {
            throw std::runtime_error("failed to reject the drafts");
        }
    }

    return nmse(ref, logits);
}

static bool moe_mandatory(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_FLINT:
        case LLM_ARCH_ZAYA1:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_MAION_CODER:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_GROK:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_CLEF_OMNI:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_CLOVER_MOE:
        case LLM_ARCH_QWEN4EXP:
        case LLM_ARCH_PHIMOE:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_XING4_0:
        case LLM_ARCH_GLM4_MOE:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_BAILINGMOE3:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_MINICPM5_MOE:
        case LLM_ARCH_BEAM:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_HY_V4:
        case LLM_ARCH_HY_V4_FLASH:
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_SMALLTHINKER:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_GROVEMOE:
        case LLM_ARCH_MINIMAX_01:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_MINIMAX_M3:
        case LLM_ARCH_RND1:
        case LLM_ARCH_PADDLEOCR:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_KIMI_LINEAR:
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_KIMI_K31:
        case LLM_ARCH_RAON1_MINI:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_MISTRAL_LARGE4:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_MAPLE:
        case LLM_ARCH_MUSE_SPARK:
        case LLM_ARCH_KOLIBRI1:
        case LLM_ARCH_METIS16:
        case LLM_ARCH_ZONOS3:
        case LLM_ARCH_INKLING2:
        case LLM_ARCH_INKLING2_LOOP:
        case LLM_ARCH_ERGO:
            return true;
        default:
            return false;
    }
}

static bool moe_implemented(const llm_arch arch) {
    if (moe_mandatory(arch)) {
        return true;
    }
    switch (arch) {
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_GEMMA4:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_K2_HORIZON:
            return true;
        default:
            return false;
    }
}

static bool arch_supported(const llm_arch arch) {
    if (arch == LLM_ARCH_CLIP || arch == LLM_ARCH_GPTJ || arch == LLM_ARCH_UNKNOWN) {
        return false; // These models don't have usable implementations.
    }
    if (arch == LLM_ARCH_CHAMELEON) {
        return false; // Only half-implemented and to be removed in the future.
    }
    if (arch == LLM_ARCH_WAVTOKENIZER_DEC) {
        return false; // FIXME CUDA backend crashes.
    }
    if (arch == LLM_ARCH_GRANITE_SWITCH) {
        return false; // FIXME adapter fixture
    }
    if (arch == LLM_ARCH_LLAMA_EMBED || arch == LLM_ARCH_GEMMA_EMBEDDING || arch == LLM_ARCH_GEMMA_EMBEDDING2 || arch == LLM_ARCH_T5ENCODER) {
        return false; // FIXME Embedding (?) models produce inconsistent results.
    }
    if (arch == LLM_ARCH_RWKV6 || arch == LLM_ARCH_RWKV6QWEN2 || arch == LLM_ARCH_RWKV7 || arch == LLM_ARCH_ARWKV7) {
        return false; // FIXME RWKV models hang indefinitely.
    }
    if (arch == LLM_ARCH_BERT || arch == LLM_ARCH_MODERN_BERT || arch == LLM_ARCH_NOMIC_BERT || arch == LLM_ARCH_NOMIC_BERT_MOE ||
            arch == LLM_ARCH_NEO_BERT || arch == LLM_ARCH_JINA_BERT_V2 || arch == LLM_ARCH_JINA_BERT_V3 || arch == LLM_ARCH_EUROBERT) {
        return false; // TODO vocab
    }
    if (arch == LLM_ARCH_KOKORO || arch == LLM_ARCH_TINY_VOCA) {
        return false; // TODO encoder without memory, a sequence must fit in one ubatch
    }
    if (arch == LLM_ARCH_PLM) {
        return false; // TODO tensor shapes
    }
    if (arch == LLM_ARCH_CLEF || arch == LLM_ARCH_CLEF_OMNI || arch == LLM_ARCH_VLLM_DECISION2) {
        return false; // TODO decision head tensors
    }
    if (arch == LLM_ARCH_DEEPSEEK2OCR) {
        return false;
    }
    // FIXME: these hit scheduler/view-backed-output issues with WebGPU on CI.
#ifdef GGML_USE_WEBGPU
    if (arch == LLM_ARCH_DEEPSEEK32 || arch == LLM_ARCH_GLM_DSA || arch == LLM_ARCH_DOTS3NOTE || arch == LLM_ARCH_QWEN4EXP ||
            arch == LLM_ARCH_HY_V4 || arch == LLM_ARCH_HY_V4_FLASH) {
        return false;
    }
#endif // GGML_USE_WEBGPU

    // FIXME: jamba produces incorrect output (~0.55 NMSE vs CPU) on the HIP
    // backend on RDNA3.5 (gfx1151); the SSM kernels need investigation.
#ifdef GGML_USE_HIP
    if (arch == LLM_ARCH_JAMBA) {
        return false;
    }
#endif // GGML_USE_HIP

    return true;
}

static int save_models(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const std::string & dir) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            if (!llama_arch_supports_save(arch) || !arch_supported(arch)) {
                LOG_INF("%s: %s model (%s) is unsupported, skipping\n", __func__, llama_arch_name(arch), moe ? "MoE" : "dense");
                continue;
            }
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            const std::string path = dir + "/" + llama_arch_name(arch) + (moe ? "-moe.gguf" : "-dense.gguf");
            LOG_INF("%s: '%s %s' -> %s ...", __func__, llama_arch_name(arch), moe ? "MoE" : "dense", path.c_str());
            llama_model_save_to_file(model.get(), path.c_str());
            const std::uintmax_t size = std::filesystem::file_size(path);
            LOG_CNT(" (%.2f MB)\n", (double) size / (1024.0 * 1024.0));
        }
    }
    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return 0;
}

// the CPU and the GPU of an Apple SoC carry the same description, the name tells them apart (CPU, MTL0)
static std::string get_device_label(ggml_backend_dev_t dev) {
    const char * desc = ggml_backend_dev_description(dev);
    const char * name = ggml_backend_dev_name(dev);

    if (strcmp(desc, name) == 0) {
        return desc;
    }

    return std::string(desc) + " (" + name + ")";
}

static int test_backends(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const char * target_backend) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);

    struct device_config {
        std::vector<ggml_backend_dev_t> devs;
        std::string                     label;
        llama_split_mode                split_mode;
        bool                            host_experts; // keep the experts in host memory, see host_experts_test
        size_t                          moe_cache_size;

        device_config(std::vector<ggml_backend_dev_t> devs, std::string name, llama_split_mode split_mode, bool host_experts = false, size_t moe_cache_size = 0)
            : devs(std::move(devs)), label(std::move(name)), split_mode(split_mode), host_experts(host_experts), moe_cache_size(moe_cache_size) {}
    };

    const llama_model_tensor_buft_override host_experts_overrides[] = {
        { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };

    std::vector<device_config> dev_configs;
    size_t max_device_label_length = 4;
    {
        std::vector<ggml_backend_dev_t> devices_meta;
        {
            const size_t device_count = ggml_backend_dev_count();
            for (size_t i = 0; i < device_count; i++) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                if (target_backend != nullptr && strcmp(target_backend, ggml_backend_dev_name(dev)) != 0) {
                    continue;
                }
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{dev}, get_device_label(dev), LLAMA_SPLIT_MODE_LAYER);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());

                // cpu-based devices cannot be used in tensor split mode
                if (ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) {
                    devices_meta.push_back(dev);
                }
            }
        }

        if (target_backend == nullptr) {
            dev_configs.emplace_back(devices_meta, "Meta", LLAMA_SPLIT_MODE_TENSOR);
        }

        // the ops that use the experts are offloaded to the first device and the scheduler copies the used experts
        if (!devices_meta.empty()) {
            dev_configs.emplace_back(devices_meta, "Host experts", LLAMA_SPLIT_MODE_LAYER, true);
            max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
        }

        // the ops that use the host experts run on a GPU and read the experts from a cache
        // the cache has only a few slots (4 for 288 KiB experts), so the experts are evicted and uploaded again
        if (!devices_meta.empty()) {
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(devices_meta[0]);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache", LLAMA_SPLIT_MODE_LAYER, true, 1536*1024);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // each GPU caches the layers assigned to it
                if (devices_meta.size() > 1) {
                    dev_configs.emplace_back(devices_meta, "MoE cache, layer split", LLAMA_SPLIT_MODE_LAYER, true, 1536*1024);
                    max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                }
            }
        }
    }

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }

    const std::string template_header  = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|%15s|%9s|%15s|\n";
    const std::string template_row_cfg = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|";
    const std::string template_row_res = "%15s %10s|%20s|%15s %10s|\n";

    bool all_ok = true;
    size_t n_tests = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_header.c_str(), "Model arch.", "Device", "Config", "NMSE vs. CPU", "Roundtrip", "Mixed batch");
    LOG("|");
    for (size_t i = 0; i < max_arch_name_length; i++) {
        LOG("-");
    }
    LOG("|");
    for (size_t i = 0; i < max_device_label_length; i++) {
        LOG("-");
    }
    LOG("|------|---------------|---------|---------------|\n");
    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }

        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const std::string config_name = moe ? "MoE" : "Dense";
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }
            std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_cpu;
            std::vector<float> logits_cpu;
            for (device_config & dc : dev_configs) {
                if (dc.host_experts && (!moe || !host_experts_test(arch))) {
                    continue;
                }
                const llama_model_tensor_buft_override * overrides = dc.host_experts ? host_experts_overrides : nullptr;

                // print test config first; should anything fail during model loading or inference, at least we know which test case caused it
                LOG(template_row_cfg.c_str(), llama_arch_name(arch), dc.label.c_str(), config_name.c_str());
                fflush(stdout);

                std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_dev;
                std::vector<float> logits_dev;
                std::string status_nmse      = "\033[1;33mSKIP\033[0m";
                std::string status_roundtrip = "\033[1;33mSKIP\033[0m";
                std::string status_mixed     = "\033[1;33mSKIP\033[0m";
                char nmse_str[12] = {0};
                char mixed_str[12] = {0};

                bool skip = !arch_supported(arch) || (dc.split_mode == LLAMA_SPLIT_MODE_TENSOR && dc.devs.empty());
                bool test_executed = false;
                bool test_ok = true;
                if (!skip) {
                    if (logits_cpu.empty()) {
                        model_and_ctx_cpu = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, encode);
                        logits_cpu = get_logits(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, encode);
                    }
                    // Keep qwen4exp tensor mode exercised even if its support guard regresses.
                    if (dc.split_mode != LLAMA_SPLIT_MODE_TENSOR || llama_arch_supports_sm_tensor(arch) || arch == LLM_ARCH_QWEN4EXP) {
                        test_executed = true;
                        model_and_ctx_dev = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size);
                        logits_dev = get_logits(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens, encode);
                        const double nmse_val = nmse(logits_cpu, logits_dev);
                        snprintf(nmse_str, sizeof(nmse_str), "(%.2e)", nmse_val);
                        status_nmse = "\033[1;32mOK\033[0m";
                        // hrm_text repeats its stacks, which accumulates rounding error
                        const double nmse_max = arch == LLM_ARCH_HRM_TEXT ? 5e-4 : 1e-4;
                        if (nmse_val > nmse_max) {
                            test_ok = false;
                            status_nmse = "\033[1;31mFAIL\033[0m";
                        }

                        // chunked decode matches a single batch only with causal attention over a memory
                        llama_context * lctx_dev = model_and_ctx_dev.second.get();
                        if (!encode && llama_get_memory(lctx_dev) != nullptr) {
                            std::vector<float> embd_mixed((size_t) llama_model_n_embd_inp(model_and_ctx_dev.first.get())*tokens.size()/4);
                            std::mt19937 gen(seed);
                            std::normal_distribution<float> dis(0.0f, stdev);
                            for (float & v : embd_mixed) {
                                v = dis(gen);
                            }
                            std::vector<float> logits_mixed;
                            std::vector<float> logits_chunks;
                            if (llama_arch_supports_mixed_batch(arch)) {
                                if (get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, false, logits_chunks) != 0 ||
                                    get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, true,  logits_mixed)  != 0) {
                                    throw std::runtime_error("failed to decode mixed batch");
                                }
                                const double nmse_mixed = nmse(logits_chunks, logits_mixed);
                                snprintf(mixed_str, sizeof(mixed_str), "(%.2e)", nmse_mixed);
                                status_mixed = "\033[1;32mOK\033[0m";
                                if (nmse_mixed > 1e-4) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            } else {
                                // must be rejected as an invalid batch, mute the expected error log
                                ud.verbosity = LOG_LEVEL_OUTPUT;
                                const int32_t err = get_logits_mixed(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, embd_mixed, true, logits_mixed);
                                ud.verbosity = verbosity;
                                if (err != -1) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            }
                        }

                        // runs after the mixed batch check, as it leaves the context with non-causal attention
                        if (!encode && !check_causal_attn_toggle(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens)) {
                            if (test_ok) {
                                status_nmse = "\033[1;31mFAIL\033[0m (toggle)";
                            }
                            test_ok = false;
                        }

                        // the k-pool layout is updated in place when drafts are rejected
                        // TODO: the meta backend aborts with n_rs_seq > 0 (view of permuted tensor not implemented)
                        if ((arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT) && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                            const double nmse_rollback = check_draft_rollback(model_and_ctx_dev.first.get(), tokens, logits_dev);
                            if (!(nmse_rollback <= 1e-4)) {
                                if (test_ok) {
                                    status_nmse = "\033[1;31mFAIL\033[0m (rollback)";
                                }
                                test_ok = false;
                            }
                        }
                    }

                    if (llama_arch_supports_save(arch) && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                        test_executed = true;
                        GGML_ASSERT(model_and_ctx_dev.first && model_and_ctx_dev.second);
                        // FIXME: when adding a tensor to a gguf_context a copy is made, this changes the pointer which the meta backend
                        //     in turn uses to map the tensors to their simple equivalents - this is fundamentally incompatible
                        const std::string path = get_tmp_gguf_path();
                        llama_model_save_to_file(model_and_ctx_dev.first.get(), path.c_str());
                        FILE * file = fopen(path.c_str(), "rb");
                        GGML_ASSERT(file != nullptr);

                        {
                            auto model_and_ctx_roundtrip = get_model_and_ctx(nullptr, file, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size);
                            const std::vector<float> logits_roundtrip = get_logits(
                                model_and_ctx_roundtrip.first.get(), model_and_ctx_roundtrip.second.get(), tokens, encode);
                            status_roundtrip = "\033[1;32mOK\033[0m";
                            GGML_ASSERT(logits_roundtrip.size() == logits_dev.size());
                            for (size_t i = 0; i < logits_roundtrip.size(); i++) {
                                if (logits_roundtrip[i] != logits_dev[i]) {
                                    test_ok = false;
                                    status_roundtrip = "\033[1;31mFAIL\033[0m";
                                    break;
                                }
                            }
                        }

                        fclose(file);
                        std::filesystem::remove(path);
                    }
                }

                if (test_executed) {
                    n_tests++;
                    if (!test_ok) {
                        n_failed++;
                        all_ok = false;
                    }
                }

                // log the results for this test case
                LOG(template_row_res.c_str(), status_nmse.c_str(), nmse_str, status_roundtrip.c_str(), status_mixed.c_str(), mixed_str);
            }
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return all_ok ? 0 : 1;
}

struct kv_shift_move {
    llama_pos p0;
    llama_pos p1;
    llama_pos delta;
};

static void decode_range(llama_context * lctx, const llama_token * tokens, uint32_t n_tokens, llama_pos pos0, llama_seq_id seq_id, bool output) {
    common_batch batch(lctx);
    for (uint32_t i = 0; i < n_tokens; i++) {
        batch.add(tokens[i], pos0 + i, seq_id, output || i == n_tokens - 1);
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }
}

// the raw attention scores of each layer are linear in K, unlike the logits they do not depend on how sharp the attention is
struct kq_capture {
    bool active = false;
    std::vector<std::pair<std::string, std::vector<float>>> data;
};

// the scores are compared cell by cell, so the cells of the probe must match: prefix and probe fit in the SWA window,
// otherwise the probe can reuse a masked SWA cell in one run and not in the other
static bool kq_capture_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    kq_capture * cap = (kq_capture *) user_data;
    const char * name = ggml_get_name(t);
    const bool want = cap->active && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
        (strncmp(name, "kq-", 3) == 0 || strncmp(name, "indexer_kq-", 11) == 0 || strncmp(name, "indexer_score-", 14) == 0);
    if (ask) {
        return want;
    }
    if (want) {
        std::vector<float> buf(ggml_nelements(t));
        ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
        auto it = std::find_if(cap->data.begin(), cap->data.end(), [&](const auto & e) { return e.first == name; });
        if (it == cap->data.end()) {
            cap->data.emplace_back(name, std::move(buf));
        } else {
            it->second = std::move(buf);
        }
    }
    return true;
}

struct kq_diff {
    double      worst = 0.0;
    std::string first_bad; // first tensor above the threshold, later layers can inherit its error through Q
    std::string bad;       // all tensors above the threshold, with their nmse
};

static kq_diff compare_kq(const std::vector<std::pair<std::string, std::vector<float>>> & ref,
                          const std::vector<std::pair<std::string, std::vector<float>>> & cur, double thold) {
    if (ref.size() != cur.size()) {
        throw std::runtime_error("kq tensor count mismatch");
    }
    kq_diff res;
    for (size_t i = 0; i < ref.size(); i++) {
        if (ref[i].first != cur[i].first || ref[i].second.size() != cur[i].second.size()) {
            throw std::runtime_error("kq tensor mismatch: " + ref[i].first);
        }
        double mse_a_b = 0.0;
        double mse_a_0 = 0.0;
        for (size_t j = 0; j < ref[i].second.size(); j++) {
            const double a = ref[i].second[j];
            const double b = cur[i].second[j];
            // masked rows may hold -inf in both
            if (!std::isfinite(a) && a == b) {
                continue;
            }
            mse_a_b += (a - b)*(a - b);
            mse_a_0 += a*a;
        }
        const double val = mse_a_b == 0.0 ? 0.0 : mse_a_0 == 0.0 ? INFINITY : mse_a_b/mse_a_0;
        res.worst = std::max(res.worst, std::isnan(val) ? INFINITY : val);
        if (!(val <= thold)) {
            if (res.first_bad.empty()) {
                res.first_bad = ref[i].first;
            }
            char buf[64];
            snprintf(buf, sizeof(buf), " %s=%.1e", ref[i].first.c_str(), val);
            res.bad += buf;
        }
    }
    return res;
}

// decodes the prefix at pos_prefix, applies each step of moves with its own K-shift and returns the logits of the probe at pos_probe
static std::vector<float> get_logits_kv_shift(
        llama_model * model, llama_context * lctx, kq_capture & cap, const std::vector<llama_token> & prefix, const std::vector<llama_token> & probe,
        llama_pos pos_prefix, const std::vector<std::vector<kv_shift_move>> & steps, llama_pos pos_probe) {
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_memory_t mem = llama_get_memory(lctx);

    cap.data.clear();
    llama_memory_clear(mem, true);
    decode_range(lctx, prefix.data(), prefix.size(), pos_prefix, 0, false);

    for (size_t i = 0; i < steps.size(); i++) {
        for (const kv_shift_move & mv : steps[i]) {
            llama_memory_seq_add(mem, 0, mv.p0, mv.p1, mv.delta);
        }
        // there is no public API to apply a pending shift, a decode of a throwaway token in seq 1 does it
        if (i + 1 < steps.size()) {
            decode_range(lctx, probe.data(), 1, 0, 1, false);
            llama_memory_seq_rm(mem, 1, -1, -1);
        }
    }

    cap.active = true;
    decode_range(lctx, probe.data(), probe.size(), pos_probe, 0, true);
    cap.active = false;

    std::vector<float> ret;
    ret.reserve(probe.size()*n_vocab);
    for (uint32_t i = 0; i < probe.size(); i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
    }
    return ret;
}

// a K-shift is correct if decoding at [d, d+n) and shifting by -d gives the same probe logits as decoding at [0, n)
static int test_kv_shift(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    // n_prefix + n_probe stays below the fixture SWA window (n_ctx/8 = 32)
    const uint32_t  n_prefix = 20;
    const uint32_t  n_probe  = 8;
    const llama_pos d        = 64;
    const llama_pos gap      = 4;

    const std::vector<llama_token> tokens = get_tokens(n_prefix + n_probe, 128, seed);
    const std::vector<llama_token> prefix(tokens.begin(), tokens.begin() + n_prefix);
    const std::vector<llama_token> probe (tokens.begin() + n_prefix, tokens.end());

    const std::vector<std::vector<kv_shift_move>> steps_shift  = { { { d, d + (llama_pos) n_prefix, -d } } };
    const std::vector<std::vector<kv_shift_move>> steps_shift2 = { { { d, d + (llama_pos) n_prefix, -d/2 } }, { { d/2, d/2 + (llama_pos) n_prefix, -d/2 } } };
    // control: the second half of the prefix ends up gap positions too far, which tells if the probe is sensitive to K positions at all
    const std::vector<std::vector<kv_shift_move>> steps_ctrl   = { {
        { d,                           d + (llama_pos) n_prefix/2, -d       },
        { d + (llama_pos) n_prefix/2,  d + (llama_pos) n_prefix,   -d + gap },
    } };

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }
    const std::string template_row = "|%" + std::to_string(max_arch_name_length) + "s|%6s|%10s|%10s|%10s|%10s|%s\n";

    size_t n_tests  = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_row.c_str(), "Model arch.", "Config", "Shift kq", "Shift2 kq", "Logits", "Control kq", "Status");

    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN || !arch_matches(arch_filter, arch) || !arch_supported(arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }
        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        if (encode) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const char * config_name = moe ? "MoE" : "Dense";

            // the hidden states of the prefix depend on the absolute position:
            // hunyuan/maincoder apply q/k norm weights after RoPE
            // mistral-large4 SSMax is made constant via pos_invariant, so it uses the strict threshold
            const bool pos_dependent = arch == LLM_ARCH_HUNYUAN_MOE || arch == LLM_ARCH_HUNYUAN_DENSE || arch == LLM_ARCH_MAINCODER;
            const double thold = pos_dependent ? 1e-4 : 1e-6;

            // at least 4 layers, so that "every 4th layer" patterns (NoPE, full attention) are covered
            // exaone4 is SWA only with 64 layers, smallthinker always ropes with 4
            const uint32_t n_layer_min = arch == LLM_ARCH_EXAONE4 ? 64 : arch == LLM_ARCH_SMALLTHINKER ? 8 : 4;
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe, false, n_layer_min);
            // different bases, so that a shift using the wrong one is caught
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE).c_str(),     20000.0f);
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE_SWA).c_str(), 10000.0f);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }

            llama_model_ptr model;
            try {
                model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, nullptr, true);
            } catch (const std::exception & err) {
                LOG(template_row.c_str(), llama_arch_name(arch), config_name, "", "", "", "", "\033[1;31mERROR\033[0m (model load)");
                n_tests++;
                n_failed++;
                continue;
            }
            // absolute position embeddings are not translation invariant, the comparison does not hold
            if (llama_model_rope_type(model.get()) == LLAMA_ROPE_TYPE_NONE) {
                LOG(template_row.c_str(), llama_arch_name(arch), config_name, "", "", "", "", "\033[1;33mSKIP\033[0m (no rope)");
                continue;
            }

            LOG("|%*s|%6s|", (int) max_arch_name_length, llama_arch_name(arch), config_name);
            fflush(stdout);

            llama_context_params ctx_params = llama_context_default_params();
            ctx_params.n_ctx           = 0;
            ctx_params.n_threads       = 4;
            ctx_params.n_threads_batch = 4;
            ctx_params.n_seq_max       = 2;
            ctx_params.kv_unified      = true;
            ctx_params.type_k          = GGML_TYPE_F32;
            ctx_params.type_v          = GGML_TYPE_F32;
            ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            // differs from the SWA default, so that a shift using the wrong scale is caught
            ctx_params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_LINEAR;
            ctx_params.rope_freq_scale   = 0.5f;
            kq_capture cap;
            ctx_params.cb_eval           = kq_capture_cb;
            ctx_params.cb_eval_user_data = &cap;

            ud.verbosity = LOG_LEVEL_OUTPUT;
            llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
            ud.verbosity = verbosity;
            if (!lctx) {
                LOG("%10s|%10s|%10s|%10s|\033[1;33mSKIP\033[0m (context)\n", "", "", "", "");
                continue;
            }
            llama_memory_t mem = llama_get_memory(lctx.get());
            if (mem == nullptr || !llama_memory_can_shift(mem)) {
                LOG("%10s|%10s|%10s|%10s|\033[1;33mSKIP\033[0m (no shift)\n", "", "", "", "");
                continue;
            }

            std::string status;
            char shift_str[16]  = "";
            char shift2_str[16] = "";
            char logits_str[16] = "";
            char ctrl_str[16]   = "";
            n_tests++;
            try {
                const std::vector<float> logits_ref = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, 0, {}, n_prefix);
                const auto kq_ref = cap.data;
                if (verbosity >= LOG_LEVEL_INFO) {
                    for (const auto & e : kq_ref) {
                        LOG("[%s: %zu] ", e.first.c_str(), e.second.size());
                    }
                }
                const std::vector<float> logits_shift = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_shift, n_prefix);
                const kq_diff diff_shift = compare_kq(kq_ref, cap.data, thold);
                get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_shift2, n_prefix);
                const kq_diff diff_shift2 = compare_kq(kq_ref, cap.data, thold);
                const std::vector<float> logits_ctrl = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_ctrl, n_prefix + gap);
                const kq_diff diff_ctrl = compare_kq(kq_ref, cap.data, thold);

                const double nmse_logits = nmse(logits_ref, logits_shift);
                snprintf(shift_str,  sizeof(shift_str),  "%.2e", diff_shift.worst);
                snprintf(shift2_str, sizeof(shift2_str), "%.2e", diff_shift2.worst);
                snprintf(logits_str, sizeof(logits_str), "%.2e", nmse_logits);
                snprintf(ctrl_str,   sizeof(ctrl_str),   "%.2e", diff_ctrl.worst);

                if (kq_ref.empty()) {
                    status = "\033[1;33mSKIP\033[0m (no kq captured)";
                } else if (!diff_shift.first_bad.empty() || !diff_shift2.first_bad.empty()) {
                    n_failed++;
                    status = "\033[1;31mFAIL\033[0m" + (diff_shift.bad.empty() ? " x2:" + diff_shift2.bad : diff_shift.bad);
                } else if (!(diff_ctrl.worst > 10*thold)) {
                    status = "\033[1;33mOK\033[0m (low sensitivity)";
                } else {
                    status = "\033[1;32mOK\033[0m";
                }
            } catch (const std::exception & err) {
                n_failed++;
                status = std::string("\033[1;31mERROR\033[0m (") + err.what() + ")";
            }
            LOG("%10s|%10s|%10s|%10s|%s\n", shift_str, shift2_str, logits_str, ctrl_str, status.c_str());
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_failed == 0 ? 0 : 1;
}

static bool add_rpc_devices(const std::string & endpoints) {
    ggml_backend_reg_t rpc_reg = ggml_backend_reg_by_name("RPC");
    if (rpc_reg == nullptr) {
        LOG_ERR("%s: RPC backend not available\n", __func__);
        return false;
    }
    typedef ggml_backend_reg_t (*add_server_t)(const char * endpoint);
    auto add_server = (add_server_t) ggml_backend_reg_get_proc_address(rpc_reg, "ggml_backend_rpc_add_server");
    if (add_server == nullptr) {
        LOG_ERR("%s: RPC backend has no ggml_backend_rpc_add_server\n", __func__);
        return false;
    }
    std::stringstream ss(endpoints);
    std::string endpoint;
    while (std::getline(ss, endpoint, ',')) {
        ggml_backend_reg_t reg = add_server(endpoint.c_str());
        if (reg == nullptr) {
            LOG_ERR("%s: failed to connect to RPC server %s\n", __func__, endpoint.c_str());
            return false;
        }
        ggml_backend_register(reg);
    }
    return true;
}

int main(int argc, char ** argv) {
    // init the logger at max verbosity. filter with a custom callback respecting the user-configure verbosity
    common_log_set_verbosity_thold(LOG_LEVEL_DEBUG);
    common_init();
    llama_backend_init();

    std::random_device rd;

    std::string arch_filter;
    size_t seed = rd();
    float stdev = 0.1f;
    std::string out;
    const char * target_backend = nullptr;
#ifdef TEST_LLAMA_ARCHS_INTERNAL
    bool test_lilicorr = false;
    bool test_mtp_sync = false;
    bool test_mtp_reset = false;
    bool test_mtp_kvarn = false;
    bool test_kvarn_restore = false;
    bool test_hybrid_kvarn = false;
    bool test_qsa_tail = false;
    bool test_qsa_kv_rows = false;
    bool test_kvarn_tier = false;
    bool test_qsa_packed_verify = false;
    bool test_qwen4_lw = false;
#endif
    bool kv_shift = false;

    int verbosity = LOG_LEVEL_ERROR;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv);
            return 0;
        } else if (strcmp(argv[i], "-a") == 0 || strcmp(argv[i], "--arch") == 0) {
            if (i + 1 < argc) {
                const std::string arch_name = argv[++i];
                if (llama_arch_from_string(arch_name) != LLM_ARCH_UNKNOWN) {
                    // exact architecture name
                    arch_filter = "^" + arch_name + "$";
                } else {
                    try {
                        std::regex re(arch_name);
                        arch_filter = arch_name;
                    } catch (const std::regex_error & err) {
                        LOG_ERR("%s: invalid architecture regex: %s (%s)\n", __func__, arch_name.c_str(), err.what());
                        return 1;
                    }
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--seed") == 0) {
            if (i + 1 < argc) {
                seed = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--stdev") == 0) {
            if (i + 1 < argc) {
                stdev = std::stof(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-v") == 0) {
            if (i + 1 < argc) {
                verbosity = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) {
            if (i + 1 < argc) {
                out = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-b") == 0 || strcmp(argv[i], "--backend") == 0) {
            if (i + 1 < argc) {
                const char * backend_name = argv[++i];
                ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name);
                if (dev == nullptr) {
                    LOG_ERR("%s: unknown backend device: %s\n", __func__, backend_name);
                    return 1;
                }
                target_backend = ggml_backend_dev_name(dev);
            } else {
                usage(argv);
                return 1;
            }
#ifdef TEST_LLAMA_ARCHS_INTERNAL
        } else if (strcmp(argv[i], "--test-lilicorr-state") == 0) {
            test_lilicorr = true;
        } else if (strcmp(argv[i], "--test-mtp-ubatch-sync") == 0) {
            test_mtp_sync = true;
        } else if (strcmp(argv[i], "--test-mtp-request-reset") == 0) {
            test_mtp_reset = true;
        } else if (strcmp(argv[i], "--test-mtp-kvarn-routing") == 0) {
            test_mtp_kvarn = true;
        } else if (strcmp(argv[i], "--test-kvarn-state-restore") == 0) {
            test_kvarn_restore = true;
        } else if (strcmp(argv[i], "--test-hybrid-iswa-kvarn") == 0) {
            test_hybrid_kvarn = true;
        } else if (strcmp(argv[i], "--test-qsa-exact-tail") == 0) {
            test_qsa_tail = true;
        } else if (strcmp(argv[i], "--test-qsa-kv-rows") == 0) {
            test_qsa_kv_rows = true;
        } else if (strcmp(argv[i], "--test-kvarn-tier") == 0) {
            test_kvarn_tier = true;
        } else if (strcmp(argv[i], "--test-qsa-packed-verify") == 0) {
            test_qsa_packed_verify = true;
        } else if (strcmp(argv[i], "--test-qwen4-layerwise") == 0) {
            test_qwen4_lw = true;
#endif
        } else if (strcmp(argv[i], "--rpc") == 0) {
            if (i + 1 < argc) {
                // must precede -b so that the RPC devices can be selected by name
                if (!add_rpc_devices(argv[++i])) {
                    return 1;
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--kv-shift") == 0) {
            kv_shift = true;
        } else {
            LOG_ERR("%s: unknown argument: %s\n", __func__, argv[i]);
            usage(argv);
            return 1;
        }
    }
    if (stdev <= 0.0f) {
        LOG_ERR("%s: stdev must be > 0\n", __func__);
        return 1;
    }
    LOG_INF("%s: using seed %zu, stdev %f\n", __func__, seed, stdev);

    init_normal_pool(seed, stdev);

    try {
#ifdef TEST_LLAMA_ARCHS_INTERNAL
        if (test_lilicorr) {
            return test_lilicorr_state(seed);
        }
        if (test_mtp_sync) {
            return test_mtp_ubatch_sync(seed);
        }
        if (test_mtp_reset) {
            return test_mtp_request_reset(seed);
        }
        if (test_mtp_kvarn) {
            return test_mtp_kvarn_routing(seed);
        }
        if (test_kvarn_restore) {
            return test_kvarn_state_restore(seed);
        }
        if (test_hybrid_kvarn) {
            return test_hybrid_iswa_kvarn(seed, target_backend);
        }
        if (test_qsa_tail) {
            return test_qsa_exact_tail(seed);
        }
        if (test_qsa_kv_rows) {
            return test_qsa_kv_rows_e2e(seed);
        }
        if (test_kvarn_tier) {
            return test_kvarn_tier_parity(seed);
        }
        if (test_qsa_packed_verify) {
            return test_qsa_packed_verify_oracle(seed);
        }
        if (test_qwen4_lw) {
            return test_qwen4_layerwise(seed);
        }
#endif
        if (!out.empty()) {
            return save_models(arch_filter, seed, stdev, verbosity, out);
        }
        if (kv_shift) {
            return test_kv_shift(arch_filter, seed, stdev, verbosity);
        }
        const int rc = test_backends(arch_filter, seed, stdev, verbosity, target_backend);
#ifdef TEST_LLAMA_ARCHS_INTERNAL
        if (rc == 0 && !arch_filter.empty() && std::regex_search(llama_arch_name(LLM_ARCH_QWEN4EXP), std::regex(arch_filter))) {
            return test_qwen4_layerwise(seed);
        }
#endif
        return rc;
    } catch (const std::exception & err) {
        fprintf(stderr, "encountered runtime error: %s\n", err.what());
        return -1;
    }
}
