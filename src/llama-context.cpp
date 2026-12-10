#include "llama-context.h"

#include "ggml.h"
#include "ggml-topology.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-hybrid-cpu.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-io-write-host.h"
#include "llama-kv-cache-kvarn.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-tail.h"
#include "llama-kv-cache.h"
#include "llama-kv-tail-request.h"
#include "llama-kvarn.h"
#include "llama-memory.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-recurrent.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <dxgi1_4.h>
#endif

#if defined(__has_include)
#  if __has_include(<nvtx3/nvToolsExt.h>)
#    include <nvtx3/nvToolsExt.h>
#    define BEEHIVE_HAVE_NVTX3_HEADER 1
#  endif
#endif

#if !defined(BEEHIVE_HAVE_NVTX3_HEADER) && !defined(_WIN32)
#  include <dlfcn.h>
#endif

namespace {

bool beehive_env_flag(const char * name) {
    const char * v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

bool beehive_nvtx_enabled() {
    static const bool enabled = beehive_env_flag("BEEHIVE_NVTX");
    return enabled;
}

bool beehive_vram_ledger_enabled() {
    static const bool enabled = beehive_env_flag("BEEHIVE_VRAM_LEDGER");
    return enabled;
}

bool beehive_expert_trace_enabled() {
    static const bool enabled = beehive_env_flag("BEEHIVE_EXPERT_TRACE");
    return enabled;
}

#if !defined(BEEHIVE_HAVE_NVTX3_HEADER)
#  if defined(_WIN32)
#    define BEE_NVTX_API __stdcall
#  else
#    define BEE_NVTX_API
#  endif

using bee_nvtx_fn_ptr = void (*)(void);
using bee_nvtx_fn_table = bee_nvtx_fn_ptr **;
using bee_nvtx_range_push_a_fn = int (BEE_NVTX_API *)(const char *);
using bee_nvtx_range_pop_fn = int (BEE_NVTX_API *)(void);

struct bee_nvtx_export_callbacks {
    size_t struct_size;
    int (BEE_NVTX_API *get_module_fn_table)(uint32_t module, bee_nvtx_fn_table * out_table, unsigned int * out_size);
};

struct bee_nvtx_export_version {
    size_t struct_size;
    uint32_t version;
    uint32_t reserved0;
    void (BEE_NVTX_API *set_injection_nvtx_version)(uint32_t version);
};

bee_nvtx_range_push_a_fn g_bee_nvtx_push_a = nullptr;
bee_nvtx_range_pop_fn    g_bee_nvtx_pop    = nullptr;

bee_nvtx_fn_ptr * g_bee_nvtx_core_table[17] = {
    nullptr, nullptr, nullptr, nullptr, nullptr,
    nullptr, nullptr, nullptr, nullptr,
    reinterpret_cast<bee_nvtx_fn_ptr *>(&g_bee_nvtx_push_a), // NVTX_CBID_CORE_RangePushA = 9
    nullptr,
    reinterpret_cast<bee_nvtx_fn_ptr *>(&g_bee_nvtx_pop),    // NVTX_CBID_CORE_RangePop   = 11
    nullptr, nullptr, nullptr, nullptr, nullptr
};

int BEE_NVTX_API bee_nvtx_get_module_fn_table(uint32_t module, bee_nvtx_fn_table * out_table, unsigned int * out_size) {
    if (module == 1u) { // NVTX_CB_MODULE_CORE
        if (out_size) {
            *out_size = 16u;
        }
        if (out_table) {
            *out_table = g_bee_nvtx_core_table;
        }
        return 1;
    }
    return 0;
}

void BEE_NVTX_API bee_nvtx_set_version(uint32_t) {}

const void * BEE_NVTX_API bee_nvtx_get_export_table(uint32_t export_table_id) {
    static const bee_nvtx_export_callbacks kCallbacks = { sizeof(bee_nvtx_export_callbacks), bee_nvtx_get_module_fn_table };
    static const bee_nvtx_export_version   kVersion   = { sizeof(bee_nvtx_export_version), 3u, 0u, bee_nvtx_set_version };
    if (export_table_id == 1u) { // NVTX_ETID_CALLBACKS
        return &kCallbacks;
    }
    if (export_table_id == 3u) { // NVTX_ETID_VERSIONINFO
        return &kVersion;
    }
    return nullptr;
}

void bee_nvtx_init_once() {
    static std::once_flag once;
    std::call_once(once, []() {
        using init_fn_t = int (BEE_NVTX_API *)(const void * (BEE_NVTX_API *)(uint32_t));
#if defined(_WIN32)
        const wchar_t * var_name = (sizeof(void *) == 4) ? L"NVTX_INJECTION32_PATH" : L"NVTX_INJECTION64_PATH";
        wchar_t path_buf[4096] = {};
        const DWORD len = GetEnvironmentVariableW(var_name, path_buf, 4096);
        if (len > 0 && len < 4096) {
            HMODULE hmod = LoadLibraryW(path_buf);
            if (hmod) {
                auto * init_fn = reinterpret_cast<init_fn_t>(GetProcAddress(hmod, "InitializeInjectionNvtx2"));
                if (!init_fn || init_fn(bee_nvtx_get_export_table) == 0) {
                    g_bee_nvtx_push_a = nullptr;
                    g_bee_nvtx_pop = nullptr;
                    FreeLibrary(hmod);
                }
            }
        }
        if (!g_bee_nvtx_push_a) {
            const wchar_t * fallback_dll = (sizeof(void *) == 4) ? L"nvToolsExt32_1.dll" : L"nvToolsExt64_1.dll";
            HMODULE hmod = LoadLibraryW(fallback_dll);
            if (hmod) {
                g_bee_nvtx_push_a = reinterpret_cast<bee_nvtx_range_push_a_fn>(GetProcAddress(hmod, "nvtxRangePushA"));
                g_bee_nvtx_pop    = reinterpret_cast<bee_nvtx_range_pop_fn>(GetProcAddress(hmod, "nvtxRangePop"));
            }
        }
#else
        const char * var_name = (sizeof(void *) == 4) ? "NVTX_INJECTION32_PATH" : "NVTX_INJECTION64_PATH";
        const char * path = std::getenv(var_name);
        if (path && path[0]) {
            void * handle = dlopen(path, RTLD_LAZY);
            if (handle) {
                auto * init_fn = reinterpret_cast<init_fn_t>(dlsym(handle, "InitializeInjectionNvtx2"));
                if (!init_fn || init_fn(bee_nvtx_get_export_table) == 0) {
                    g_bee_nvtx_push_a = nullptr;
                    g_bee_nvtx_pop = nullptr;
                    dlclose(handle);
                }
            }
        }
#endif
    });
}
#endif // !BEEHIVE_HAVE_NVTX3_HEADER

struct beehive_nvtx_scope {
    bool active = false;
    explicit beehive_nvtx_scope(const char * label) {
        if (label == nullptr || !beehive_nvtx_enabled()) {
            return;
        }
#if defined(BEEHIVE_HAVE_NVTX3_HEADER)
        nvtxRangePushA(label);
        active = true;
#else
        bee_nvtx_init_once();
        if (g_bee_nvtx_push_a && g_bee_nvtx_pop) {
            g_bee_nvtx_push_a(label);
            active = true;
        }
#endif
    }
    ~beehive_nvtx_scope() {
        if (!active) {
            return;
        }
#if defined(BEEHIVE_HAVE_NVTX3_HEADER)
        nvtxRangePop();
#else
        if (g_bee_nvtx_pop) {
            g_bee_nvtx_pop();
        }
#endif
    }
    beehive_nvtx_scope(const beehive_nvtx_scope &) = delete;
    beehive_nvtx_scope & operator=(const beehive_nvtx_scope &) = delete;
};

struct beehive_expert_trace_counters {
    size_t  n_calls           = 0;
    int64_t ids_sync_us       = 0;
    int64_t h2d_stage_us      = 0;
    size_t  h2d_bytes         = 0;
    int64_t moe_cache_copy_us = 0;
};

struct beehive_lw_trace_counters {
    size_t  lw_batches          = 0;
    size_t  lw_passes           = 0;
    int64_t lw_pass_compute_us  = 0;
    int64_t lw_upload_d2d_us    = 0;
    size_t  lw_upload_d2d_bytes = 0;
    int64_t lw_upload_h2d_us    = 0;
    size_t  lw_upload_h2d_bytes = 0;
    int64_t lw_ev_wait_us       = 0;
    int64_t lw_drain_us         = 0;
};

struct beehive_expert_trace_state {
    beehive_expert_trace_counters total;
    beehive_expert_trace_counters decode_cur;
    beehive_lw_trace_counters     lw_total;
    beehive_lw_trace_counters     lw_decode_cur;
};

std::mutex & beehive_expert_trace_mutex() {
    static std::mutex mtx;
    return mtx;
}

std::unordered_map<const llama_context *, beehive_expert_trace_state> & beehive_expert_trace_map() {
    static std::unordered_map<const llama_context *, beehive_expert_trace_state> map;
    return map;
}

void beehive_expert_trace_record(
        const llama_context * ctx,
        size_t  n_calls,
        int64_t ids_sync_us,
        int64_t h2d_stage_us,
        size_t  h2d_bytes,
        int64_t moe_cache_copy_us) {
    if (!beehive_expert_trace_enabled() || ctx == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(beehive_expert_trace_mutex());
    auto & st = beehive_expert_trace_map()[ctx];
    st.total.n_calls           += n_calls;
    st.total.ids_sync_us       += ids_sync_us;
    st.total.h2d_stage_us      += h2d_stage_us;
    st.total.h2d_bytes         += h2d_bytes;
    st.total.moe_cache_copy_us += moe_cache_copy_us;
    st.decode_cur.n_calls           += n_calls;
    st.decode_cur.ids_sync_us       += ids_sync_us;
    st.decode_cur.h2d_stage_us      += h2d_stage_us;
    st.decode_cur.h2d_bytes         += h2d_bytes;
    st.decode_cur.moe_cache_copy_us += moe_cache_copy_us;
}

void beehive_lw_trace_record(
        const llama_context * ctx,
        const beehive_lw_trace_counters & delta) {
    if (!beehive_expert_trace_enabled() || ctx == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(beehive_expert_trace_mutex());
    auto & st = beehive_expert_trace_map()[ctx];
    auto add_into = [&](beehive_lw_trace_counters & dst) {
        dst.lw_batches          += delta.lw_batches;
        dst.lw_passes           += delta.lw_passes;
        dst.lw_pass_compute_us  += delta.lw_pass_compute_us;
        dst.lw_upload_d2d_us    += delta.lw_upload_d2d_us;
        dst.lw_upload_d2d_bytes += delta.lw_upload_d2d_bytes;
        dst.lw_upload_h2d_us    += delta.lw_upload_h2d_us;
        dst.lw_upload_h2d_bytes += delta.lw_upload_h2d_bytes;
        dst.lw_ev_wait_us       += delta.lw_ev_wait_us;
        dst.lw_drain_us         += delta.lw_drain_us;
    };
    add_into(st.lw_total);
    add_into(st.lw_decode_cur);
}

struct beehive_expert_trace_decode_guard {
    const llama_context * ctx = nullptr;
    explicit beehive_expert_trace_decode_guard(const llama_context * c) : ctx(c) {
        if (!beehive_expert_trace_enabled() || ctx == nullptr) {
            ctx = nullptr;
            return;
        }
        std::lock_guard<std::mutex> lock(beehive_expert_trace_mutex());
        auto & st = beehive_expert_trace_map()[ctx];
        st.decode_cur    = {};
        st.lw_decode_cur = {};
    }
    ~beehive_expert_trace_decode_guard() {
        if (ctx == nullptr) {
            return;
        }
        beehive_expert_trace_counters d{};
        beehive_lw_trace_counters     lw_d{};
        {
            std::lock_guard<std::mutex> lock(beehive_expert_trace_mutex());
            auto it = beehive_expert_trace_map().find(ctx);
            if (it == beehive_expert_trace_map().end()) {
                return;
            }
            d    = it->second.decode_cur;
            lw_d = it->second.lw_decode_cur;
            it->second.decode_cur    = {};
            it->second.lw_decode_cur = {};
        }
        if (d.n_calls > 0) {
            LLAMA_LOG_INFO("[BEEHIVE_EXPERT_TRACE] decode n_calls=%zu ids_sync_us=%" PRId64 " h2d_stage_us=%" PRId64 " h2d_bytes=%zu moe_cache_copy_us=%" PRId64 "\n",
                    d.n_calls, d.ids_sync_us, d.h2d_stage_us, d.h2d_bytes, d.moe_cache_copy_us);
        }
        if (lw_d.lw_batches > 0 || lw_d.lw_passes > 0) {
            LLAMA_LOG_INFO("[BEEHIVE_LW_TRACE] batch lw_batches=%zu lw_passes=%zu lw_pass_compute_us=%" PRId64 " lw_upload_d2d_us=%" PRId64 " lw_upload_d2d_bytes=%zu lw_upload_h2d_us=%" PRId64 " lw_upload_h2d_bytes=%zu lw_ev_wait_us=%" PRId64 " lw_drain_us=%" PRId64 "\n",
                    lw_d.lw_batches, lw_d.lw_passes, lw_d.lw_pass_compute_us,
                    lw_d.lw_upload_d2d_us, lw_d.lw_upload_d2d_bytes,
                    lw_d.lw_upload_h2d_us, lw_d.lw_upload_h2d_bytes,
                    lw_d.lw_ev_wait_us, lw_d.lw_drain_us);
        }
    }
    beehive_expert_trace_decode_guard(const beehive_expert_trace_decode_guard &) = delete;
    beehive_expert_trace_decode_guard & operator=(const beehive_expert_trace_decode_guard &) = delete;
};

void beehive_expert_trace_flush_dtor(const llama_context * ctx, const llama_model & model) {
    if (!beehive_expert_trace_enabled() || ctx == nullptr) {
        return;
    }
    beehive_expert_trace_counters tot{};
    beehive_lw_trace_counters     lw_tot{};
    {
        std::lock_guard<std::mutex> lock(beehive_expert_trace_mutex());
        auto it = beehive_expert_trace_map().find(ctx);
        if (it != beehive_expert_trace_map().end()) {
            tot    = it->second.total;
            lw_tot = it->second.lw_total;
            beehive_expert_trace_map().erase(it);
        }
    }
    LLAMA_LOG_INFO("[BEEHIVE_EXPERT_TRACE] total arch=%s n_calls=%zu ids_sync_us=%" PRId64 " h2d_stage_us=%" PRId64 " h2d_bytes=%zu moe_cache_copy_us=%" PRId64 "\n",
            model.arch_name().c_str(), tot.n_calls, tot.ids_sync_us, tot.h2d_stage_us, tot.h2d_bytes, tot.moe_cache_copy_us);
    if (lw_tot.lw_batches > 0 || lw_tot.lw_passes > 0) {
        LLAMA_LOG_INFO("[BEEHIVE_LW_TRACE] total arch=%s lw_batches=%zu lw_passes=%zu lw_pass_compute_us=%" PRId64 " lw_upload_d2d_us=%" PRId64 " lw_upload_d2d_bytes=%zu lw_upload_h2d_us=%" PRId64 " lw_upload_h2d_bytes=%zu lw_ev_wait_us=%" PRId64 " lw_drain_us=%" PRId64 "\n",
                model.arch_name().c_str(), lw_tot.lw_batches, lw_tot.lw_passes, lw_tot.lw_pass_compute_us,
                lw_tot.lw_upload_d2d_us, lw_tot.lw_upload_d2d_bytes,
                lw_tot.lw_upload_h2d_us, lw_tot.lw_upload_h2d_bytes,
                lw_tot.lw_ev_wait_us, lw_tot.lw_drain_us);
    }
}

struct ledger_buckets {
    size_t cuda0     = 0;
    size_t cuda_host = 0;
    size_t cpu       = 0;
    size_t other     = 0;

    void add(ggml_backend_buffer_type_t buft, size_t bytes) {
        if (bytes == 0) {
            return;
        }
        const char * bname = buft ? ggml_backend_buft_name(buft) : nullptr;
        if (bname != nullptr && std::strstr(bname, "CUDA") != nullptr && std::strstr(bname, "_Host") != nullptr) {
            cuda_host += bytes;
        } else if (bname != nullptr && std::strcmp(bname, "CUDA0") == 0) {
            cuda0 += bytes;
        } else if (bname != nullptr && std::strncmp(bname, "CUDA", 4) == 0) {
            // multi-GPU CUDA devices grouped into other unless CUDA0
            other += bytes;
        } else if (bname != nullptr && (std::strncmp(bname, "CPU", 3) == 0 || ggml_backend_buft_is_host(buft))) {
            cpu += bytes;
        } else if (buft != nullptr && ggml_backend_buft_is_host(buft)) {
            cpu += bytes;
        } else {
            other += bytes;
        }
    }

    void add_map(const std::map<ggml_backend_buffer_type_t, size_t> & m) {
        for (const auto & [buft, sz] : m) {
            add(buft, sz);
        }
    }
};

const char * ledger_ctx_type_name(const llama_cparams & cparams) {
    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        return "mtp";
    }
    if (cparams.ctx_other != nullptr) {
        return "draft";
    }
    return "target";
}

void log_vram_ledger(
        const llama_model & model,
        const llama_cparams & cparams,
        const llama_memory_i * memory,
        const llama_moe_cache * moe_cache,
        ggml_backend_sched_t sched,
        const std::vector<ggml_backend_t> & backend_ptrs,
        const std::vector<ggml_backend_buffer_type_t> & backend_buft,
        const std::vector<size_t> & backend_buf_exp_size,
        const std::vector<size_t> & backend_kvarn_workspace_y_size,
        const std::vector<size_t> & backend_kvarn_workspace_split_k_size,
        const ggml_backend_buffer_ptr & buf_output,
        const ggml_backend_buffer_ptr & buf_layer_inp_dev,
        const ggml_backend_buffer_ptr & buf_h_nextn_dev,
        const ggml_backend_buffer_ptr & buf_lw_resid,
        const std::array<ggml_backend_buffer_ptr, 2> & buf_lw_slot,
        bool lw_ready,
        uint32_t n_tokens_res) {
    if (!beehive_vram_ledger_enabled()) {
        return;
    }

    ledger_buckets token_embd_output;
    ledger_buckets trunk_attn_gdn_dense;
    ledger_buckets trunk_experts_resident;
    ledger_buckets ple_per_layer_embd;
    ledger_buckets moe_cache_vmm;
    ledger_buckets qsa_kv;
    ledger_buckets mem_idx;
    ledger_buckets mem_recurrent;
    ledger_buckets compute_scratch;
    ledger_buckets lw_resid;
    ledger_buckets lw_staging;

    struct cuda0_tensor_entry {
        std::string name;
        const ggml_tensor * t;
        size_t bytes;
    };
    std::vector<cuda0_tensor_entry> cuda0_tensors;
    std::unordered_set<const ggml_tensor *> seen_tensors;
    size_t  expert_tensor_count = 0;
    int64_t expert_slice_count  = 0;

    for (const auto & [name, t] : model.tensors_by_name) {
        if (t == nullptr || !seen_tensors.insert(t).second) {
            continue;
        }
        ggml_backend_buffer_type_t buft = t->buffer ? ggml_backend_buffer_get_type(t->buffer) : nullptr;
        const size_t bytes = ggml_nbytes(t);
        const char * bname = buft ? ggml_backend_buft_name(buft) : nullptr;
        if (bname != nullptr && std::strcmp(bname, "CUDA0") == 0) {
            cuda0_tensors.push_back({ name, t, bytes });
        }

        if (name.find("per_layer_token_embd") != std::string::npos ||
            name.find("per_layer_model_proj") != std::string::npos) {
            ple_per_layer_embd.add(buft, bytes);
        } else if (name.find("_exps") != std::string::npos) {
            trunk_experts_resident.add(buft, bytes);
            ++expert_tensor_count;
            if (t->ne[2] > 1) {
                expert_slice_count += t->ne[2];
            } else {
                ++expert_slice_count;
            }
        } else if (name.rfind("token_embd", 0) == 0 ||
                   name.rfind("output", 0) == 0 ||
                   name.rfind("rope_freqs", 0) == 0) {
            token_embd_output.add(buft, bytes);
        } else {
            trunk_attn_gdn_dense.add(buft, bytes);
        }
    }

    if (moe_cache != nullptr) {
        moe_cache_vmm.add_map(moe_cache->memory_breakdown());
    }

    if (memory != nullptr) {
        if (const auto * h_idx = dynamic_cast<const llama_memory_hybrid_idx *>(memory)) {
            if (const auto * ma = h_idx->get_mem_attn()) {
                qsa_kv.add_map(ma->memory_breakdown());
            }
            if (const auto * mr = h_idx->get_mem_recr()) {
                mem_recurrent.add_map(mr->memory_breakdown());
            }
            // total hybrid_idx minus attn and recurrent = mem_idx + raw_bufs
            std::map<ggml_backend_buffer_type_t, size_t> idx_rem = h_idx->memory_breakdown();
            if (const auto * ma = h_idx->get_mem_attn()) {
                for (const auto & [buft, sz] : ma->memory_breakdown()) {
                    idx_rem[buft] = idx_rem[buft] >= sz ? idx_rem[buft] - sz : 0;
                }
            }
            if (const auto * mr = h_idx->get_mem_recr()) {
                for (const auto & [buft, sz] : mr->memory_breakdown()) {
                    idx_rem[buft] = idx_rem[buft] >= sz ? idx_rem[buft] - sz : 0;
                }
            }
            mem_idx.add_map(idx_rem);
        } else if (const auto * h_iswa = dynamic_cast<const llama_memory_hybrid_iswa *>(memory)) {
            if (const auto * ma = h_iswa->get_mem_attn()) {
                qsa_kv.add_map(ma->memory_breakdown());
            }
            if (const auto * mr = h_iswa->get_mem_recr()) {
                mem_recurrent.add_map(mr->memory_breakdown());
            }
        } else if (const auto * h = dynamic_cast<const llama_memory_hybrid *>(memory)) {
            if (const auto * ma = h->get_mem_attn()) {
                qsa_kv.add_map(ma->memory_breakdown());
            }
            if (const auto * mr = h->get_mem_recr()) {
                mem_recurrent.add_map(mr->memory_breakdown());
            }
        } else if (const auto * rec = dynamic_cast<const llama_memory_recurrent *>(memory)) {
            mem_recurrent.add_map(rec->memory_breakdown());
        } else {
            qsa_kv.add_map(memory->memory_breakdown());
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        size_t sz = model.no_alloc()
            ? backend_buf_exp_size[i]
            : (sched ? ggml_backend_sched_get_buffer_size(sched, backend_ptrs[i]) : backend_buf_exp_size[i]);
        if (i < backend_kvarn_workspace_y_size.size()) {
            sz += backend_kvarn_workspace_y_size[i];
        }
        if (i < backend_kvarn_workspace_split_k_size.size()) {
            sz += backend_kvarn_workspace_split_k_size[i];
        }
        ggml_backend_buffer_type_t buft = sched
            ? ggml_backend_sched_get_buffer_type(sched, backend_ptrs[i])
            : backend_buft[i];
        compute_scratch.add(buft, sz);
    }
    for (const auto * bptr : { &buf_output, &buf_layer_inp_dev, &buf_h_nextn_dev }) {
        if (*bptr) {
            compute_scratch.add(ggml_backend_buffer_get_type(bptr->get()), ggml_backend_buffer_get_size(bptr->get()));
        }
    }
    if (lw_ready) {
        if (buf_lw_resid) {
            lw_resid.add(ggml_backend_buffer_get_type(buf_lw_resid.get()), ggml_backend_buffer_get_size(buf_lw_resid.get()));
        }
        for (const auto & sb : buf_lw_slot) {
            if (sb) {
                lw_staging.add(ggml_backend_buffer_get_type(sb.get()), ggml_backend_buffer_get_size(sb.get()));
            }
        }
    }

    constexpr double kMiB = 1024.0 * 1024.0;
    const bool vmm_active = moe_cache != nullptr && moe_cache->get_elastic_stats().vmm_active;
    LLAMA_LOG_INFO("[BEEHIVE_VRAM_LEDGER] context=%s arch=%s n_ctx=%u n_ubatch=%u n_tokens_res=%u moe_cache_vmm=%d\n",
            ledger_ctx_type_name(cparams), model.arch_name().c_str(),
            cparams.n_ctx, cparams.n_ubatch, n_tokens_res, vmm_active ? 1 : 0);

    const auto log_row = [&](const char * cat, const ledger_buckets & b) {
        LLAMA_LOG_INFO("[BEEHIVE_VRAM_LEDGER] category=%-23s CUDA0=%9.2f MiB  CUDA_Host=%9.2f MiB  CPU=%9.2f MiB  other=%8.2f MiB\n",
                cat, b.cuda0 / kMiB, b.cuda_host / kMiB, b.cpu / kMiB, b.other / kMiB);
    };

    log_row("token_embd/output",      token_embd_output);
    log_row("trunk_attn_gdn_dense",   trunk_attn_gdn_dense);
    log_row("trunk_experts_resident", trunk_experts_resident);
    log_row("moe_cache_vmm",          moe_cache_vmm);
    log_row("ple_per_layer_embd",     ple_per_layer_embd);
    log_row("qsa_kv",                 qsa_kv);
    log_row("mem_idx",                mem_idx);
    log_row("mem_recurrent",          mem_recurrent);
    log_row("compute_scratch",        compute_scratch);
    if (lw_ready) {
        log_row("lw_resid",           lw_resid);
        log_row("lw_staging",         lw_staging);
    }

    ledger_buckets total;
    for (const auto * b : { &token_embd_output, &trunk_attn_gdn_dense, &trunk_experts_resident,
                            &moe_cache_vmm, &ple_per_layer_embd, &qsa_kv, &mem_idx, &mem_recurrent, &compute_scratch,
                            &lw_resid, &lw_staging }) {
        total.cuda0     += b->cuda0;
        total.cuda_host += b->cuda_host;
        total.cpu       += b->cpu;
        total.other     += b->other;
    }
    log_row("TOTAL", total);

    const size_t exp_total_bytes = trunk_experts_resident.cuda0 + trunk_experts_resident.cuda_host +
                                   trunk_experts_resident.cpu + trunk_experts_resident.other;
    LLAMA_LOG_INFO("[BEEHIVE_VRAM_LEDGER] experts: tensors=%zu slices=%" PRId64 " total=%.2f MiB (CUDA0=%.2f MiB, CUDA_Host=%.2f MiB, CPU=%.2f MiB)\n",
            expert_tensor_count, expert_slice_count, exp_total_bytes / kMiB,
            trunk_experts_resident.cuda0 / kMiB, trunk_experts_resident.cuda_host / kMiB, trunk_experts_resident.cpu / kMiB);

    for (ggml_backend_t b : backend_ptrs) {
        ggml_backend_dev_t dev = ggml_backend_get_device(b);
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            size_t dev_free = 0, dev_total = 0;
            ggml_backend_dev_memory(dev, &dev_free, &dev_total);
            LLAMA_LOG_INFO("[BEEHIVE_VRAM_LEDGER] device=%s free=%.2f MiB total=%.2f MiB\n",
                    ggml_backend_dev_name(dev), dev_free / kMiB, dev_total / kMiB);
        }
    }

    std::sort(cuda0_tensors.begin(), cuda0_tensors.end(), [](const cuda0_tensor_entry & a, const cuda0_tensor_entry & b) {
        return a.bytes > b.bytes;
    });
    const size_t top_n = std::min<size_t>(10, cuda0_tensors.size());
    for (size_t i = 0; i < top_n; ++i) {
        const auto & e = cuda0_tensors[i];
        LLAMA_LOG_INFO("[BEEHIVE_VRAM_LEDGER] top_cuda0[%zu]: name=%s type=%s shape=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] size_mib=%.2f\n",
                i, e.name.c_str(), ggml_type_name(e.t->type),
                e.t->ne[0], e.t->ne[1], e.t->ne[2], e.t->ne[3], e.bytes / kMiB);
    }
}

struct beehive_dxgi_ctx_state {
    bool prefill_peak_logged = false;
    bool decode_logged       = false;
    bool draft_logged        = false;
    bool last_was_prefill    = false;
};

std::mutex & beehive_dxgi_state_mutex() {
    static std::mutex mtx;
    return mtx;
}

std::unordered_map<const llama_context *, beehive_dxgi_ctx_state> & beehive_dxgi_state_map() {
    static std::unordered_map<const llama_context *, beehive_dxgi_ctx_state> map;
    return map;
}

void beehive_dxgi_ctx_erase(const llama_context * ctx) {
    if (ctx == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(beehive_dxgi_state_mutex());
    beehive_dxgi_state_map().erase(ctx);
}

#if defined(_WIN32)
void beehive_log_dxgi_vram(
        const char * phase,
        const std::vector<ggml_backend_t> & backend_ptrs) {
    if (!beehive_vram_ledger_enabled() || phase == nullptr) {
        return;
    }

    bool has_gpu = false;
    std::string gpu_desc;
    for (ggml_backend_t b : backend_ptrs) {
        ggml_backend_dev_t dev = ggml_backend_get_device(b);
        if (!dev) {
            continue;
        }
        const auto dt = ggml_backend_dev_type(dev);
        if (dt == GGML_BACKEND_DEVICE_TYPE_GPU || dt == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            has_gpu = true;
            if (dt == GGML_BACKEND_DEVICE_TYPE_GPU && gpu_desc.empty()) {
                ggml_backend_dev_props props{};
                ggml_backend_dev_get_props(dev, &props);
                if (props.description != nullptr) {
                    gpu_desc = props.description;
                }
            }
        }
    }
    if (!has_gpu) {
        return;
    }

    using create_dxgi_factory1_fn = HRESULT (WINAPI *)(REFIID, void **);
    static HMODULE s_dxgi_mod = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (s_dxgi_mod == nullptr) {
        return;
    }
    static auto s_create_factory1 = reinterpret_cast<create_dxgi_factory1_fn>(
            GetProcAddress(s_dxgi_mod, "CreateDXGIFactory1"));
    if (s_create_factory1 == nullptr) {
        return;
    }

    static const GUID kIID_IDXGIFactory1 =
        { 0x770aae78, 0xf26f, 0x4dba, { 0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87 } };
    static const GUID kIID_IDXGIAdapter3 =
        { 0x645967a4, 0x1392, 0x4310, { 0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd } };

    IDXGIFactory1 * factory = nullptr;
    if (FAILED(s_create_factory1(kIID_IDXGIFactory1, reinterpret_cast<void **>(&factory))) || factory == nullptr) {
        return;
    }

    IDXGIAdapter3 * best_adapter = nullptr;
    int             best_score   = -1;
    SIZE_T          best_vram    = 0;

    for (UINT idx = 0; ; ++idx) {
        IDXGIAdapter1 * adapter1 = nullptr;
        if (factory->EnumAdapters1(idx, &adapter1) == DXGI_ERROR_NOT_FOUND) {
            break;
        }
        if (adapter1 == nullptr) {
            continue;
        }
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter1->GetDesc1(&desc)) && (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0) {
            IDXGIAdapter3 * adapter3 = nullptr;
            if (SUCCEEDED(adapter1->QueryInterface(kIID_IDXGIAdapter3, reinterpret_cast<void **>(&adapter3))) && adapter3 != nullptr) {
                int score = 0;
                if (desc.VendorId == 0x10DEu) {
                    score += 10;
                }
                if (!gpu_desc.empty()) {
                    char desc_utf8[256] = {};
                    const int n = WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, desc_utf8, sizeof(desc_utf8), nullptr, nullptr);
                    if (n > 0 && (gpu_desc.find(desc_utf8) != std::string::npos ||
                                  std::string(desc_utf8).find(gpu_desc) != std::string::npos)) {
                        score += 100;
                    }
                }
                if (score > best_score || (score == best_score && desc.DedicatedVideoMemory > best_vram)) {
                    if (best_adapter != nullptr) {
                        best_adapter->Release();
                    }
                    best_adapter = adapter3;
                    best_score   = score;
                    best_vram    = desc.DedicatedVideoMemory;
                } else {
                    adapter3->Release();
                }
            }
        }
        adapter1->Release();
    }

    if (best_adapter != nullptr) {
        DXGI_QUERY_VIDEO_MEMORY_INFO local_info{};
        DXGI_QUERY_VIDEO_MEMORY_INFO nonlocal_info{};
        const HRESULT hr_local    = best_adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local_info);
        const HRESULT hr_nonlocal = best_adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nonlocal_info);
        if (SUCCEEDED(hr_local) && SUCCEEDED(hr_nonlocal)) {
            constexpr double kMiB = 1024.0 * 1024.0;
            LLAMA_LOG_INFO("[BEEHIVE_DXGI] phase=%s local_budget_mib=%.2f local_usage_mib=%.2f local_avail_res_mib=%.2f nonlocal_budget_mib=%.2f nonlocal_usage_mib=%.2f\n",
                    phase,
                    local_info.Budget / kMiB,
                    local_info.CurrentUsage / kMiB,
                    local_info.AvailableForReservation / kMiB,
                    nonlocal_info.Budget / kMiB,
                    nonlocal_info.CurrentUsage / kMiB);
        }
        best_adapter->Release();
    }
    factory->Release();
}
#else
void beehive_log_dxgi_vram(const char *, const std::vector<ggml_backend_t> &) {}
#endif

enum scratch_audit_bucket {
    SCRATCH_BUCKET_SCORE = 0,
    SCRATCH_BUCKET_TOP_K,
    SCRATCH_BUCKET_QSA,
    SCRATCH_BUCKET_PLE,
    SCRATCH_BUCKET_LOGITS,
    SCRATCH_BUCKET_ATTN,
    SCRATCH_BUCKET_FFN,
    SCRATCH_BUCKET_LW,
    SCRATCH_BUCKET_OTHER,
    SCRATCH_BUCKET_COUNT
};

const char * scratch_audit_bucket_name(scratch_audit_bucket b) {
    switch (b) {
        case SCRATCH_BUCKET_SCORE:  return "score";
        case SCRATCH_BUCKET_TOP_K:  return "top_k";
        case SCRATCH_BUCKET_QSA:    return "qsa";
        case SCRATCH_BUCKET_PLE:    return "ple";
        case SCRATCH_BUCKET_LOGITS: return "logits";
        case SCRATCH_BUCKET_ATTN:   return "attn";
        case SCRATCH_BUCKET_FFN:    return "ffn";
        case SCRATCH_BUCKET_LW:     return "lw";
        case SCRATCH_BUCKET_OTHER:  return "other";
        case SCRATCH_BUCKET_COUNT:  return "other";
    }
    return "other";
}

scratch_audit_bucket classify_scratch_tensor(const ggml_tensor * t) {
    const char * name = t ? t->name : "";
    auto has = [name](const char * needle) {
        return std::strstr(name, needle) != nullptr;
    };
    if (t->op == GGML_OP_TOP_K || t->op == GGML_OP_TOP_K_MASK || has("top_k") || has("topk")) {
        return SCRATCH_BUCKET_TOP_K;
    }
    if (t->op == GGML_OP_LIGHTNING_INDEXER || has("score")) {
        return SCRATCH_BUCKET_SCORE;
    }
    if (has("qsa") || has("indexer") || has("kpool") || has("kv_rows")) {
        return SCRATCH_BUCKET_QSA;
    }
    if (has("ple") || has("per_layer")) {
        return SCRATCH_BUCKET_PLE;
    }
    if (has("logits") || has("result_output") || has("result_norm")) {
        return SCRATCH_BUCKET_LOGITS;
    }
    if (has("lw_")) {
        return SCRATCH_BUCKET_LW;
    }
    if (t->op == GGML_OP_FLASH_ATTN_EXT || t->op == GGML_OP_GATED_DELTA_NET ||
            has("attn") || has("Qcur") || has("Kcur") || has("Vcur") ||
            has("wqkv") || has("kqv") || has("gdn") || has("ssm")) {
        return SCRATCH_BUCKET_ATTN;
    }
    if (t->op == GGML_OP_MUL_MAT_ID || has("ffn") || has("moe") || has("hc_") || has("norm") || has("l_last")) {
        return SCRATCH_BUCKET_FFN;
    }
    return SCRATCH_BUCKET_OTHER;
}

void beehive_audit_scratch(
        ggml_backend_sched_t sched,
        ggml_cgraph * gf_pp,
        const std::vector<ggml_backend_t> & backend_ptrs,
        const std::vector<ggml_backend_buffer_type_t> & backend_buft,
        const std::vector<size_t> & pp_sizes,
        const std::vector<size_t> & tg_sizes,
        const std::vector<size_t> & alloc_sizes,
        uint32_t n_tokens_pp,
        uint32_t n_seqs,
        bool no_alloc) {
    if (!beehive_vram_ledger_enabled()) {
        return;
    }

    constexpr double kMiB = 1024.0 * 1024.0;
    if (!pp_sizes.empty() || !tg_sizes.empty() || !alloc_sizes.empty()) {
        ledger_buckets pp_b, tg_b, res_b;
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_buffer_type_t buft = sched ? ggml_backend_sched_get_buffer_type(sched, backend_ptrs[i]) : backend_buft[i];
            if (i < pp_sizes.size()) {
                pp_b.add(buft, pp_sizes[i]);
            }
            if (i < tg_sizes.size()) {
                tg_b.add(buft, tg_sizes[i]);
            }
            if (i < alloc_sizes.size()) {
                res_b.add(buft, alloc_sizes[i]);
            }
        }

        LLAMA_LOG_INFO("[BEEHIVE_SCRATCH_AUDIT] sched_sizes n_tokens_pp=%u n_seqs=%u pp_CUDA0=%.2f MiB pp_CUDA_Host=%.2f MiB | tg_CUDA0=%.2f MiB tg_CUDA_Host=%.2f MiB | reserved_CUDA0=%.2f MiB reserved_CUDA_Host=%.2f MiB\n",
                n_tokens_pp, n_seqs,
                pp_b.cuda0 / kMiB, pp_b.cuda_host / kMiB,
                tg_b.cuda0 / kMiB, tg_b.cuda_host / kMiB,
                res_b.cuda0 / kMiB, res_b.cuda_host / kMiB);
    }

    if (no_alloc || sched == nullptr || gf_pp == nullptr) {
        return;
    }

    struct scratch_tensor_entry {
        const ggml_tensor * t;
        ggml_backend_buffer_t buf;
        const char * buft_name;
        scratch_audit_bucket bucket;
        size_t alloc_bytes;
        uintptr_t addr_start;
        uintptr_t addr_end;
        bool is_cuda0;
        bool is_cuda_host;
    };

    struct buf_range_key {
        ggml_backend_buffer_t buf;
        uintptr_t start;
        uintptr_t end;
        bool operator<(const buf_range_key & o) const {
            if (buf != o.buf) {
                return buf < o.buf;
            }
            if (start != o.start) {
                return start < o.start;
            }
            return end < o.end;
        }
    };

    struct buf_start_key {
        ggml_backend_buffer_t buf;
        uintptr_t start;
        bool operator<(const buf_start_key & o) const {
            if (buf != o.buf) {
                return buf < o.buf;
            }
            return start < o.start;
        }
    };

    std::vector<scratch_tensor_entry> entries;
    std::unordered_set<const ggml_tensor *> seen;
    std::map<buf_start_key, size_t> addr_shares;

    auto collect_tensor = [&](const ggml_tensor * t) {
        if (t == nullptr || !seen.insert(t).second) {
            return;
        }
        if (t->view_src != nullptr || t->buffer == nullptr || t->data == nullptr) {
            return;
        }
        if (ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            return;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
        const char * bname = buft ? ggml_backend_buft_name(buft) : "unknown";
        const size_t alloc_bytes = buft ? ggml_backend_buft_get_alloc_size(buft, t) : ggml_nbytes(t);
        const uintptr_t addr_start = reinterpret_cast<uintptr_t>(t->data);
        const uintptr_t addr_end   = addr_start + alloc_bytes;
        const bool is_cuda_host = bname != nullptr && std::strstr(bname, "CUDA") != nullptr && std::strstr(bname, "_Host") != nullptr;
        const bool is_cuda0     = !is_cuda_host && bname != nullptr && std::strcmp(bname, "CUDA0") == 0;

        entries.push_back({
            t,
            t->buffer,
            bname ? bname : "unknown",
            classify_scratch_tensor(t),
            alloc_bytes,
            addr_start,
            addr_end,
            is_cuda0,
            is_cuda_host,
        });
        addr_shares[{ t->buffer, addr_start }] += 1;
    };

    for (int i = 0; i < ggml_graph_n_nodes(gf_pp); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf_pp, i);
        collect_tensor(node);
        if (node != nullptr) {
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (node->src[j] == nullptr) {
                    break;
                }
                collect_tensor(node->src[j]);
            }
            if (node->view_src != nullptr) {
                collect_tensor(node->view_src);
            }
        }
    }

    auto compute_union_bytes = [](std::map<ggml_backend_buffer_t, std::vector<std::pair<uintptr_t, uintptr_t>>> & by_buf) -> size_t {
        size_t total = 0;
        for (auto & [buf, segs] : by_buf) {
            if (segs.empty()) {
                continue;
            }
            std::sort(segs.begin(), segs.end());
            uintptr_t cur_s = segs[0].first;
            uintptr_t cur_e = segs[0].second;
            for (size_t k = 1; k < segs.size(); ++k) {
                if (segs[k].first <= cur_e) {
                    cur_e = std::max(cur_e, segs[k].second);
                } else {
                    total += (size_t)(cur_e - cur_s);
                    cur_s = segs[k].first;
                    cur_e = segs[k].second;
                }
            }
            total += (size_t)(cur_e - cur_s);
        }
        return total;
    };

    struct bucket_stats {
        size_t count = 0;
        size_t sum_bytes = 0;
        size_t cuda0_sum = 0;
        size_t cuda_host_sum = 0;
        std::set<buf_range_key> unique_ranges;
        std::map<ggml_backend_buffer_t, std::vector<std::pair<uintptr_t, uintptr_t>>> intervals_all;
        std::map<ggml_backend_buffer_t, std::vector<std::pair<uintptr_t, uintptr_t>>> intervals_cuda0;
    };

    std::array<bucket_stats, SCRATCH_BUCKET_COUNT> bstats;
    bucket_stats tot;
    for (const auto & e : entries) {
        auto add_to = [&](bucket_stats & st) {
            st.count += 1;
            st.sum_bytes += e.alloc_bytes;
            if (e.is_cuda0) {
                st.cuda0_sum += e.alloc_bytes;
                st.intervals_cuda0[e.buf].push_back({ e.addr_start, e.addr_end });
            } else if (e.is_cuda_host) {
                st.cuda_host_sum += e.alloc_bytes;
            }
            st.unique_ranges.insert({ e.buf, e.addr_start, e.addr_end });
            st.intervals_all[e.buf].push_back({ e.addr_start, e.addr_end });
        };
        add_to(bstats[e.bucket]);
        add_to(tot);
    }

    for (int bi = 0; bi < SCRATCH_BUCKET_COUNT; ++bi) {
        auto & st = bstats[bi];
        if (bi == SCRATCH_BUCKET_OTHER && st.count == 0) {
            continue;
        }
        const size_t unique_n = st.unique_ranges.size();
        const size_t reuse_n  = st.count > unique_n ? st.count - unique_n : 0;
        const size_t u_all    = compute_union_bytes(st.intervals_all);
        const size_t u_cuda0  = compute_union_bytes(st.intervals_cuda0);
        LLAMA_LOG_INFO("[BEEHIVE_SCRATCH_AUDIT] bucket=%-7s count=%4zu unique_tbuf=%4zu reuse=%4zu sum_mib=%8.2f union_mib=%8.2f (CUDA0_sum=%8.2f CUDA0_union=%8.2f CUDA_Host_sum=%7.2f)\n",
                scratch_audit_bucket_name((scratch_audit_bucket) bi),
                st.count, unique_n, reuse_n,
                st.sum_bytes / kMiB, u_all / kMiB,
                st.cuda0_sum / kMiB, u_cuda0 / kMiB, st.cuda_host_sum / kMiB);
    }

    {
        const size_t unique_n = tot.unique_ranges.size();
        const size_t reuse_n  = tot.count > unique_n ? tot.count - unique_n : 0;
        const size_t u_all    = compute_union_bytes(tot.intervals_all);
        const size_t u_cuda0  = compute_union_bytes(tot.intervals_cuda0);
        LLAMA_LOG_INFO("[BEEHIVE_SCRATCH_AUDIT] total_pp tensors=%zu unique_tbuf=%zu reuse=%zu sum_mib=%.2f union_mib=%.2f (CUDA0_sum=%.2f CUDA0_union=%.2f)\n",
                tot.count, unique_n, reuse_n, tot.sum_bytes / kMiB, u_all / kMiB,
                tot.cuda0_sum / kMiB, u_cuda0 / kMiB);
    }

    std::sort(entries.begin(), entries.end(), [](const scratch_tensor_entry & a, const scratch_tensor_entry & b) {
        return a.alloc_bytes > b.alloc_bytes;
    });
    const size_t top_scratch_n = std::min<size_t>(15, entries.size());
    for (size_t i = 0; i < top_scratch_n; ++i) {
        const auto & e = entries[i];
        const size_t shares = addr_shares[{ e.buf, e.addr_start }];
        LLAMA_LOG_INFO("[BEEHIVE_SCRATCH_AUDIT] top_scratch[%2zu]: name=%-26s op=%-18s bucket=%-6s buft=%-9s shape=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] size_mib=%7.2f t_buf=%p[0x%" PRIxPTR "..0x%" PRIxPTR ") addr_shares=%zu\n",
                i, e.t->name, ggml_op_name(e.t->op),
                scratch_audit_bucket_name(e.bucket), e.buft_name,
                e.t->ne[0], e.t->ne[1], e.t->ne[2], e.t->ne[3],
                e.alloc_bytes / kMiB, (const void *) e.buf, e.addr_start, e.addr_end, shares);
    }
}

} // namespace

struct llama_kv_tail_config {
    struct group {
        std::string id;
        std::string role;
        uint32_t lowest_layer;
        uint32_t effective_window;
        std::vector<int32_t> layers;
        uint32_t n_tokens = 0;
        bool assigned = false;
    };

    const llama_model * model = nullptr;
    std::vector<group> groups;
    std::string error;
    bool automatic = false;
};

llama_kv_tail_config * llama_kv_tail_config_init(const llama_model * model) {
    if (!model) {
        return nullptr;
    }
    auto * result = new llama_kv_tail_config;
    result->model = model;

    llama_kv_tail_config::group full { "", "full", UINT32_MAX, model->hparams.n_ctx_train, {} };
    llama_kv_tail_config::group swa  { "", "swa",  UINT32_MAX, model->hparams.n_swa, {} };
    for (uint32_t il = 0; il < model->hparams.n_layer_all; ++il) {
        if (!model->hparams.has_kv(il) || model->hparams.is_recr(il)) {
            continue;
        }
        auto & group = model->hparams.is_swa(il) ? swa : full;
        group.lowest_layer = std::min(group.lowest_layer, il);
        group.layers.push_back(int32_t(il));
    }
    for (auto * group : { &full, &swa }) {
        if (!group->layers.empty()) {
            group->id = group->role + "@l" + std::to_string(group->lowest_layer);
            result->groups.push_back(std::move(*group));
        }
    }
    std::sort(result->groups.begin(), result->groups.end(), [](const auto & a, const auto & b) {
        return a.lowest_layer < b.lowest_layer;
    });
    return result;
}

void llama_kv_tail_config_free(llama_kv_tail_config * config) {
    delete config;
}

int32_t llama_kv_tail_config_group_count(const llama_kv_tail_config * config) {
    return config ? int32_t(config->groups.size()) : -1;
}

bool llama_kv_tail_config_get_group_info(
        const llama_kv_tail_config * config, int32_t group_index, llama_kv_tail_group_info * out) {
    if (!config || !out || group_index < 0 || size_t(group_index) >= config->groups.size()) {
        return false;
    }
    const auto & group = config->groups[size_t(group_index)];
    *out = { group.id.c_str(), group.role.c_str(), group.lowest_layer,
            uint32_t(group.layers.size()), group.effective_window };
    return true;
}

int32_t llama_kv_tail_config_group_layer(
        const llama_kv_tail_config * config, int32_t group_index, int32_t layer_index) {
    if (!config || group_index < 0 || size_t(group_index) >= config->groups.size() ||
            layer_index < 0 || size_t(layer_index) >= config->groups[size_t(group_index)].layers.size()) {
        return -1;
    }
    return config->groups[size_t(group_index)].layers[size_t(layer_index)];
}

bool llama_kv_tail_config_set_auto(llama_kv_tail_config * config) {
    if (!config) {
        return false;
    }
    config->automatic = true;
    config->error.clear();
    for (auto & group : config->groups) {
        group.assigned = false;
        group.n_tokens = 0;
    }
    return true;
}

bool llama_kv_tail_config_set_group(
        llama_kv_tail_config * config, const char * group_id, uint32_t n_tokens) {
    if (!config || !group_id) {
        return false;
    }
    config->automatic = false;
    std::vector<llama_kv_tail_config::group *> matches;
    for (auto & group : config->groups) {
        if (group.id == group_id || group.role == group_id) {
            matches.push_back(&group);
        }
    }
    if (matches.size() != 1) {
        config->error = matches.empty() ? "unknown KV tail group: " + std::string(group_id) :
                "ambiguous KV tail group alias: " + std::string(group_id);
        return false;
    }
    if (matches[0]->assigned) {
        config->error = "duplicate KV tail group assignment: " + matches[0]->id;
        return false;
    }
    matches[0]->n_tokens = n_tokens;
    matches[0]->assigned = true;
    config->error.clear();
    return true;
}

const char * llama_kv_tail_config_last_error(const llama_kv_tail_config * config) {
    return config ? config->error.c_str() : "null KV tail config";
}

bool llama_kv_tail_get_coverage(
        const llama_context * ctx,
        llama_seq_id seq_id,
        uint32_t group_index,
        llama_kv_tail_coverage_info * out) {
    if (!ctx || !out) {
        return false;
    }
    const llama_memory_t memory = ctx->get_memory();
    return memory && group_index < memory->get_kv_tail_group_count() &&
            memory->get_kv_tail_coverage(group_index, seq_id, *out);
}

bool llama_kv_tail_get_coverage_aggregate(
        const llama_context * ctx,
        llama_seq_id seq_id,
        llama_kv_tail_coverage_aggregate * out) {
    if (!ctx || !out) {
        return false;
    }

    *out = {};
    const llama_memory_t memory = ctx->get_memory();
    if (!memory) {
        return false;
    }
    const uint32_t n_groups = memory->get_kv_tail_group_count();
    for (uint32_t group = 0; group < n_groups; ++group) {
        llama_kv_tail_coverage_info info;
        if (!memory->get_kv_tail_coverage(group, seq_id, info)) {
            return false;
        }
        ++out->groups;
        out->requested += info.requested;
        out->exact += info.exact;
        out->degradation_flags |= info.degradation_flags;
        switch (info.state) {
            case LLAMA_KV_TAIL_COVERAGE_COMPLETE: ++out->complete_groups; break;
            case LLAMA_KV_TAIL_COVERAGE_PARTIAL:  ++out->partial_groups;  break;
            case LLAMA_KV_TAIL_COVERAGE_NONE:     ++out->none_groups;     break;
        }
    }
    return true;
}

void llama_kv_tail_planner_timing_reset(llama_context * ctx) {
    if (ctx && ctx->get_memory()) {
        ctx->get_memory()->reset_kv_tail_planner_timing();
    }
}

uint64_t llama_kv_tail_planner_timing_ns(const llama_context * ctx) {
    return ctx && ctx->get_memory() ? ctx->get_memory()->get_kv_tail_planner_timing_ns() : 0;
}

//
// llama_context
//

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache) {
    // the MoE cache gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (const ggml_tensor * cached = moe_cache ? moe_cache->get_experts(w) : nullptr) {
            forward.emplace(cached, t);
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_flash_attn_kv_rows_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    /*.name             =*/ "Flash Attention over K/V rows",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

// Whether `dev` provides a NATIVE KV-tail attention kernel.
//
// Only the presence of the entry point is checked, not whether it accepts a
// particular type pair: the per-layer planner in llama-kv-cache.cpp already
// asks that finer question. This answers the coarser one -- can this device
// ever serve a precision tail natively -- so that a backend which implements
// no tail attention at all can be recognised before the cache is built.
static bool kv_tail_device_has_native_attention(ggml_backend_dev_t dev) {
    if (dev == nullptr) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }
    if (dev && ggml_backend_dev_is_meta(dev)) {
        const size_t count = ggml_backend_meta_device_count(dev);
        for (size_t i = 0; i < count; ++i) {
            if (kv_tail_device_has_native_attention(ggml_backend_meta_device_get(dev, i))) {
                return true;
            }
        }
        return false;
    }
    const auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg) {
        return false;
    }
    return ggml_backend_reg_get_proc_address(
                   reg, "ggml_backend_kv_tail_segmented_attention_supported") != nullptr ||
           ggml_backend_reg_get_proc_address(
                   reg, "ggml_backend_kv_tail_attention_supported") != nullptr ||
           ggml_backend_reg_get_proc_address(
                   reg, "ggml_backend_kvarn_tail_attention_supported") != nullptr;
}

static const llm_fused_op_probe llm_fused_op_top_k_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_TOP_K_MASK,
    /*.name             =*/ "fused top-k mask",
    /*.n_tokens_per_seq =*/ 1,
};

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                model.arch == LLM_ARCH_DFLASH,
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.kv_tail_rollback_tokens = params.n_rs_seq;
    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    // delta-net rollback keeps one state and the inputs of the last ubatch; the gdn op replays the kept tokens before the new ones
    cparams.rs_replay = cparams.n_rs_seq > 0 && (
            model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP ||
            model.arch == LLM_ARCH_CLOVER_MOE ||
            // KDA
            model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_KIMI_K31 || model.arch == LLM_ARCH_GLM5_NEXT ||
            model.arch == LLM_ARCH_BAILINGMOE3 || model.arch == LLM_ARCH_RAON1_MINI);

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    cparams.embeddings_layer_inp_dev = false;
    cparams.embeddings_nextn_dev     = false;
    cparams.ctx_state_src            = nullptr;
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;
    if (params.kvarn.window_chunk > uint32_t(std::numeric_limits<int32_t>::max())) {
        throw std::invalid_argument("KVarN window chunk exceeds the supported range");
    }
    cparams.kvarn             = params.kvarn;
    cparams.kv_tail_tokens    = std::min(params.kv_tail_tokens, cparams.n_ctx);
    cparams.kv_tail_tokens_swa = std::min(params.kv_tail_tokens,
            std::min(cparams.n_ctx, hparams.n_swa > 0 ? hparams.n_swa : cparams.n_ctx));
    cparams.kv_tail_tokens_requested = params.kv_tail_tokens;
    cparams.kv_tail_tokens_swa_requested = params.kv_tail_tokens;
    if (params.kv_tail_type != GGML_TYPE_COUNT &&
            params.kv_tail_type != GGML_TYPE_F16 && params.kv_tail_type != GGML_TYPE_BF16) {
        throw std::invalid_argument("KV tail type must be F16, BF16, or the cache-family default");
    }
    cparams.kv_tail_type = params.kv_tail_type;
    cparams.kv_resident  = params.kv_resident;
    if (cparams.kv_resident == 0) {
        if (const char * env = std::getenv("BEEHIVE_KV_RESIDENT")) {
            char * end = nullptr;
            const unsigned long val = std::strtoul(env, &end, 10);
            if (end != env && val > 0 && val <= UINT32_MAX) {
                cparams.kv_resident = (uint32_t) val;
            }
        }
    }
    cparams.moe_cache_elastic = params.moe_cache_elastic;
    if (cparams.moe_cache_elastic == -1) {
        if (const char * env = std::getenv("BEEHIVE_MOE_CACHE_ELASTIC")) {
            if (std::strcmp(env, "1") == 0 || std::strcmp(env, "on") == 0 || std::strcmp(env, "true") == 0) {
                cparams.moe_cache_elastic = 1;
            } else if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0) {
                cparams.moe_cache_elastic = 0;
            }
        }
    }
    if (params.vram_headroom_mib > 0) {
        cparams.vram_headroom_mib = params.vram_headroom_mib;
    } else if (const char * env = std::getenv("BEEHIVE_VRAM_HEADROOM_MIB")) {
        char * end = nullptr;
        const unsigned long val = std::strtoul(env, &end, 10);
        if (end != env && *end == '\0' && val <= UINT32_MAX) {
            cparams.vram_headroom_mib = (uint32_t) val;
        }
    }
    bool tail_request_resolved = false;
    if (params.kv_tail_request && params.kv_tail_config) {
        throw std::invalid_argument("KV tail request and model-bound config are mutually exclusive");
    }
    if (params.kv_tail_request) {
        std::unique_ptr<llama_kv_tail_config, decltype(&llama_kv_tail_config_free)> manifest(
                llama_kv_tail_config_init(&model), llama_kv_tail_config_free);
        if (!manifest) {
            throw std::runtime_error("failed to build model-bound KV tail group manifest");
        }
        std::vector<llama_kv_tail_request_group> groups;
        groups.reserve(manifest->groups.size());
        for (const auto & group : manifest->groups) {
            groups.push_back({ group.id, group.role,
                    std::min(group.effective_window, cparams.n_ctx),
                    model.arch != LLM_ARCH_DEEPSEEK4 && model.arch != LLM_ARCH_DEEPSEEK41 });
        }
        const auto resolution = llama_kv_tail_request_resolve(
                *params.kv_tail_request, groups,
                params.kvarn.type != LLAMA_KVARN_TYPE_DISABLED);
        if (!resolution.valid) {
            throw std::invalid_argument("invalid model-bound KV tail request: " + resolution.error);
        }
        cparams.kv_tail_tokens = 0;
        cparams.kv_tail_tokens_swa = 0;
        cparams.kv_tail_tokens_requested = 0;
        cparams.kv_tail_tokens_swa_requested = 0;
        for (const auto & group : resolution.groups) {
            if (group.role == "swa") {
                cparams.kv_tail_tokens_swa_requested = group.requested_tokens;
                cparams.kv_tail_tokens_swa = group.effective_tokens;
                cparams.kv_tail_native_exact_swa = group.native_exact;
            } else {
                cparams.kv_tail_tokens_requested = group.requested_tokens;
                cparams.kv_tail_tokens = group.effective_tokens;
                cparams.kv_tail_native_exact = group.native_exact;
            }
            cparams.kv_tail_type = group.exact_type;
            LLAMA_LOG_INFO("KV tail: group=%s raw=%u requested=%u effective=%u type=%s representation=%s\n",
                    group.id.c_str(), group.raw_requested_tokens, group.requested_tokens,
                    group.effective_tokens, ggml_type_name(group.exact_type),
                    group.native_exact ? "native_exact" : "overlay");
        }
        tail_request_resolved = true;
    } else if (params.kv_tail_config) {
        const auto & config = *params.kv_tail_config;
        if (config.model != &model) {
            throw std::invalid_argument("KV tail config was created for a different model");
        }
        cparams.kv_tail_tokens = 0;
        cparams.kv_tail_tokens_swa = 0;
        cparams.kv_tail_tokens_requested = 0;
        cparams.kv_tail_tokens_swa_requested = 0;
        const bool explicit_complete = !std::any_of(config.groups.begin(), config.groups.end(), [](const auto & group) {
            return !group.assigned;
        });
        const bool automatic_standard = params.kvarn.type == LLAMA_KVARN_TYPE_DISABLED &&
                model.arch != LLM_ARCH_DEEPSEEK4 && model.arch != LLM_ARCH_DEEPSEEK41;
        std::vector<llama_kv_tail_group_request> requests;
        requests.reserve(config.groups.size());
        for (const auto & group : config.groups) {
            requests.push_back({ group.n_tokens, std::min(group.effective_window, cparams.n_ctx),
                    config.automatic ? automatic_standard : true });
        }
        const auto resolution = llama_kv_tail_resolve_groups(
                config.automatic, explicit_complete, requests);
        if (!resolution.valid) {
            LLAMA_LOG_WARN("%s: incomplete KV tail group configuration; resolving all groups to zero\n", __func__);
        } else {
            for (size_t i = 0; i < config.groups.size(); ++i) {
                const auto & group = config.groups[i];
                const uint32_t requested = config.automatic ? 1024 : group.n_tokens;
                const uint32_t resolved = resolution.tokens[i];
                if (group.role == "swa") {
                    cparams.kv_tail_tokens_swa_requested = requested;
                    cparams.kv_tail_tokens_swa = resolved;
                } else {
                    cparams.kv_tail_tokens_requested = requested;
                    cparams.kv_tail_tokens = resolved;
                }
                LLAMA_LOG_INFO("KV tail: group=%s layers=%u requested=%u effective=%u\n",
                        group.id.c_str(), uint32_t(group.layers.size()), requested, resolved);
            }
        }
    }

    // A KV precision tail is only a win where some device can serve it with NATIVE
    // tail attention. Where none can, planning still SUCCEEDS: every layer falls back
    // to the generic tail route, which llama-kv-cache.cpp itself logs as "catastrophic
    // generic attention". That is not a quality/size trade, it is a large throughput
    // loss for a feature the user asked for expecting the opposite -- and the Metal
    // backend exports no tail-attention entry point at all, so every Metal build pays
    // it in full. Measured on an M1 Max, Qwen3.8-27B IQ4_XS at 100k ctx, k=v=q5_0:
    // prompt 39 -> 112 tok/s and decode 5.8 -> 9.0 tok/s simply by dropping
    // --kv-tail-tokens.
    //
    // So decline the tail here, the same way KVarN declines itself just below when its
    // requirements do not hold. LLAMA_KV_TAIL_ALLOW_GENERIC=1 keeps the old behaviour
    // for anyone who wants the exact tail regardless of what it costs.
    if (cparams.kv_tail_tokens > 0 || cparams.kv_tail_tokens_swa > 0) {
        bool any_native = false;
        if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT && params.ctx_other != nullptr) {
            const auto & shared_cparams = params.ctx_other->get_cparams();
            // Shared Gemma MTP reads the target cache's representation, so preserve
            // the target context's already-resolved tail decision.
            any_native = shared_cparams.kv_tail_tokens > 0 ||
                    shared_cparams.kv_tail_tokens_swa > 0;
        } else {
            const uint32_t layer_begin = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ?
                    hparams.n_layer() : 0;
            const uint32_t layer_end = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ?
                    hparams.n_layer_all : hparams.n_layer();
            for (uint32_t il = layer_begin; il < layer_end; ++il) {
                if (!hparams.has_kv(il)) {
                    continue;
                }
                if (kv_tail_device_has_native_attention(
                            cparams.offload_kqv ? model.dev_layer(il) : nullptr)) {
                    any_native = true;
                    break;
                }
            }
        }

        if (!any_native) {
            const uint32_t requested = std::max(cparams.kv_tail_tokens, cparams.kv_tail_tokens_swa);
            const char * allow_generic = getenv("LLAMA_KV_TAIL_ALLOW_GENERIC");
            if (allow_generic && allow_generic[0] != '\0' && strcmp(allow_generic, "0") != 0) {
                LLAMA_LOG_WARN("%s: no device provides native KV tail attention, but "
                        "LLAMA_KV_TAIL_ALLOW_GENERIC is set; keeping the %u-token precision "
                        "tail on the generic route, which is much slower\n", __func__, requested);
            } else {
                LLAMA_LOG_WARN("%s: no device provides native KV tail attention; disabling the "
                        "%u-token KV precision tail. The generic tail route costs several times "
                        "more than plain quantized attention, so it is not enabled by default. "
                        "Set LLAMA_KV_TAIL_ALLOW_GENERIC=1 to keep it anyway.\n",
                        __func__, requested);
                cparams.kv_tail_tokens = 0;
                cparams.kv_tail_tokens_swa = 0;
                cparams.kv_tail_tokens_requested = 0;
                cparams.kv_tail_tokens_swa_requested = 0;
                cparams.kv_tail_native_exact = false;
                cparams.kv_tail_native_exact_swa = false;
                if (params.kvarn.type != LLAMA_KVARN_TYPE_DISABLED) {
                    // Reapply KVarN's zero-request policy below so its intrinsic
                    // exact suffix and native-exact state remain consistent.
                    tail_request_resolved = false;
                }
            }
        }
    }

    if (params.kvarn.type != LLAMA_KVARN_TYPE_DISABLED && !tail_request_resolved) {
        const uint32_t full_window = cparams.n_ctx;
        const uint32_t swa_window = std::min(cparams.n_ctx,
                hparams.n_swa > 0 ? hparams.n_swa : cparams.n_ctx);
        const uint32_t raw_full = cparams.kv_tail_tokens_requested;
        const uint32_t raw_swa = cparams.kv_tail_tokens_swa_requested;
        const auto full_policy = llama_kvarn_tail_policy_for(raw_full, full_window);
        const auto swa_policy = llama_kvarn_tail_policy_for(raw_swa, swa_window);
        cparams.kv_tail_tokens = full_policy.effective_tokens;
        cparams.kv_tail_tokens_swa = swa_policy.effective_tokens;
        cparams.kv_tail_tokens_requested = full_policy.requested_tokens;
        cparams.kv_tail_tokens_swa_requested = swa_policy.requested_tokens;
        cparams.kv_tail_native_exact = full_policy.native_exact;
        cparams.kv_tail_native_exact_swa = swa_policy.native_exact;
        LLAMA_LOG_INFO("KVarN exact tail: group=full raw=%u requested=%u effective=%u window=%u representation=%s\n",
                raw_full, full_policy.requested_tokens, full_policy.effective_tokens, full_window,
                full_policy.native_exact ? "native_exact" : "overlay");
        if (hparams.n_swa > 0) {
            LLAMA_LOG_INFO("KVarN exact tail: group=swa raw=%u requested=%u effective=%u window=%u representation=%s\n",
                    raw_swa, swa_policy.requested_tokens, swa_policy.effective_tokens, swa_window,
                    swa_policy.native_exact ? "native_exact" : "overlay");
        }
    }
    if ((cparams.kv_tail_tokens > 0 || cparams.kv_tail_tokens_swa > 0) &&
            cparams.kv_tail_rollback_tokens == 0) {
        // The common capability probe removes one suffix token. Compact
        // transformer caches retain that row explicitly instead of relying on
        // the active ubatch as accidental rollback storage.
        cparams.kv_tail_rollback_tokens = 1;
    }

    cparams.ctx_other = nullptr;

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH || model.arch == LLM_ARCH_QWEN4EXP) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        } else if (model.arch == LLM_ARCH_DFLASH) {
            // used to read the target's layer input device buffer
            cparams.ctx_other = params.ctx_other;
        }
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    cparams.yarn_attn_factor = model.get_yarn_attn_factor(cparams);
    if (cparams.yarn_ext_factor != 0) {
        const float factor = 1.0f / cparams.rope_freq_scale;
        // ggml re-applies mscale * (1 + 0.1f * logf(1.0f / freq_scale)) when ext_factor != 0, so cancel it here
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }
    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // the KV cache is shared with ctx_other, so follow its flash attention setting instead of resolving it here:
    // the probe disables it when the layers and the shared KV are on different devices, which breaks a quantized V cache
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // only the indexer models build this mask, skip the probe for the others
    cparams.fused_top_k_mask = true;
    cparams.auto_ftkm        = hparams.indexer_top_k > 0;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload     = params.op_offload;
    cparams.kv_unified     = params.kv_unified;
    cparams.kv_quantized   = ggml_is_quantized(params.type_k) || ggml_is_quantized(params.type_v);

    // the Hy4 flash pools gather their members from a single KV stream
    if (model.arch == LLM_ARCH_HY_V4_FLASH && !cparams.kv_unified && cparams.n_seq_max > 1) {
        LLAMA_LOG_WARN("%s: %s needs a unified KV cache, the sequences share n_ctx\n", __func__, llm_arch_name(model.arch));
        cparams.kv_unified = true;
    }

    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;

    // resolved after flash attention, see resolve_fused_ops()
    {
        cparams.fused_kv_rows = false;

        const char * LLAMA_KV_ROWS_DISABLE = getenv("LLAMA_KV_ROWS_DISABLE");
        if (!LLAMA_KV_ROWS_DISABLE) {
            cparams.auto_fkvr = cparams.kv_unified;
        } else {
            LLAMA_LOG_INFO("%s: LLAMA_KV_ROWS_DISABLE set, disabling kv_rows\n", __func__);
            cparams.auto_fkvr = false;
        }
    }

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    {
        const char * LLAMA_MOE_RANDOM_ROUTING = getenv("LLAMA_MOE_RANDOM_ROUTING");
        cparams.moe_random_routing = LLAMA_MOE_RANDOM_ROUTING ? (atoi(LLAMA_MOE_RANDOM_ROUTING) != 0) : false;

        if (cparams.moe_random_routing && hparams.n_expert > 0) {
            LLAMA_LOG_WARN("%s: MoE random routing enabled - the output is not valid, use for benchmarks only\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: rs_replay             = %s\n",   __func__, cparams.rs_replay ? "true" : "false");
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    {
        const int64_t max_nodes = graph_max_nodes();

        gf_res_reserve = std::make_unique<llm_graph_result>(max_nodes);
        for (auto & res : gf_res_prev) {
            res = std::make_unique<llm_graph_result>(max_nodes);
        }
    }

    if (!hparams.vocab_only) {
        // GPU backends
        std::vector<ggml_backend_dev_t> initialized_devices;
        auto add_device_backend = [&](const llama_device & dev) {
            if (std::find(initialized_devices.begin(), initialized_devices.end(), dev.dev) !=
                    initialized_devices.end()) {
                return;
            }
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
            initialized_devices.push_back(dev.dev);
        };
        for (const auto & dev : model.devices) {
            add_device_backend(dev);
        }

        // EAGLE3, DFlash, and assistant contexts borrow target-model tensors.
        // Their scheduler must therefore know the owning target devices in
        // addition to the devices that hold the auxiliary model itself.  This
        // is normally invisible when both models use the same simple backend,
        // but a tensor-split target owns its weights through a distinct meta
        // device.  Adding only missing devices keeps auxiliary layers on their
        // requested device while borrowed projections execute where they are
        // physically resident.
        if (cparams.ctx_other != nullptr) {
            const llama_model * model_other = llama_get_model(cparams.ctx_other);
            GGML_ASSERT(model_other != nullptr);
            for (const auto & dev : model_other->devices) {
                add_device_backend(dev);
            }
        }

        // tensors of ctx_other (e.g. a shared KV cache) can be on devices that this model does not use
        if (cparams.ctx_other) {
            for (const auto & dev_other : llama_get_model(cparams.ctx_other)->devices) {
                const bool found = std::any_of(model.devices.begin(), model.devices.end(),
                        [&](const llama_device & dev) { return dev.dev == dev_other.dev; });
                if (found) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(dev_other.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev_other.dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        llama_memory_params params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.kvarn     =*/ cparams.kvarn,
            /*.kv_tail_tokens =*/ cparams.kv_tail_tokens,
            /*.kv_tail_tokens_swa =*/ cparams.kv_tail_tokens_swa,
            /*.kv_tail_tokens_requested =*/ cparams.kv_tail_tokens_requested,
            /*.kv_tail_tokens_swa_requested =*/ cparams.kv_tail_tokens_swa_requested,
            /*.kv_tail_native_exact =*/ cparams.kv_tail_native_exact,
            /*.kv_tail_native_exact_swa =*/ cparams.kv_tail_native_exact_swa,
            /*.kv_tail_rollback_tokens =*/ cparams.kv_tail_rollback_tokens,
            /*.kv_tail_type   =*/ cparams.kv_tail_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
            /*.no_alloc  =*/ model.no_alloc(),
        };

        const bool force_disable_tier = (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP || cparams.ctx_other != nullptr);
        llama_kv_resident_scope kv_resident_scope(
                force_disable_tier ? 0u : cparams.kv_resident, force_disable_tier);
        memory.reset(model.create_memory(params_mem, cparams));
        if (memory) {
            if (lw_group_val() > 0) {
                if (auto * h_idx = dynamic_cast<llama_memory_hybrid_idx *>(memory.get())) {
                    h_idx->ensure_raw_ring_for_batch(cparams.n_batch);
                }
            }
            const ggml_type actual_tail_type = memory->get_kv_tail_type();
            if ((cparams.kv_tail_tokens > 0 || cparams.kv_tail_tokens_swa > 0) &&
                    actual_tail_type == GGML_TYPE_COUNT) {
                throw std::runtime_error("KV tail cache did not report its resolved storage type");
            }
            if (actual_tail_type != GGML_TYPE_COUNT) {
                cparams.kv_tail_type = actual_tail_type;
            }
        } else if (cparams.kv_tail_tokens > 0 || cparams.kv_tail_tokens_swa > 0) {
            throw std::runtime_error("KV tail cache requested for a model without cache memory");
        }
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();
        backend_kvarn_workspace_y_size.clear();
        backend_kvarn_workspace_split_k_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
            backend_kvarn_workspace_y_size.push_back(0);
            backend_kvarn_workspace_split_k_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > (uint32_t) model.n_layer_offload() &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides() &&
            cparams.moe_cache_size == 0; // not supported by the MoE cache

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        if (cparams.moe_cache_size == LLAMA_MOE_CACHE_SIZE_AUTO) {
            if (model.no_alloc()) {
                cparams.moe_cache_size = 0;
                sched_reserve();
            } else {
                sched_reserve();
                const size_t auto_bytes = compute_auto_moe_cache_bytes();
                if (auto_bytes > 0) {
                    cparams.moe_cache_size = auto_bytes;
                    try {
                        moe_cache = std::make_unique<llama_moe_cache>(
                            model, model.no_alloc(), backend_ptrs, backend_buft,
                            cparams.moe_cache_size, cparams.moe_cache_cpu_share,
                            cparams.moe_cache_elastic);
                        sched_need_reserve = true;
                        sched_reserve();
                    } catch (const std::exception & e) {
                        LLAMA_LOG_WARN("%s: auto MoE cache disabled (%s)\n", __func__, e.what());
                        moe_cache.reset();
                        cparams.moe_cache_size = 0;
                    }
                } else {
                    cparams.moe_cache_size = 0;
                }
            }
        } else {
            if (cparams.moe_cache_size > 0) {
                moe_cache = std::make_unique<llama_moe_cache>(
                    model, model.no_alloc(), backend_ptrs, backend_buft,
                    cparams.moe_cache_size, cparams.moe_cache_cpu_share,
                    cparams.moe_cache_elastic);
            }
            sched_reserve();
        }

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }
}

llama_context::~llama_context() {
    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();
    if (beehive_expert_trace_enabled() && moe_cache && lw_decode_window.active && !lw_decode_window.emitted && lw_decode_window.tokens > 0) {
        emit_lw_decode_window();
    }
    beehive_expert_trace_flush_dtor(this, model);
    beehive_dxgi_ctx_erase(this);
    copy_experts.release();
    lw_free();

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.no_alloc() && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            if (device_fused != device_layer) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
    }

    // the fallback attends to the whole unified cache with a dense mask
    if (cparams.auto_fkvr) {
        cparams.fused_kv_rows = cparams.flash_attn;
        resolve(llm_fused_op_flash_attn_kv_rows_probe, cparams.fused_kv_rows);
        cparams.auto_fkvr = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (cparams.auto_ftkm) {
        LLAMA_LOG_INFO("%s: resolving fused top-k mask support:\n", func);
        resolve(llm_fused_op_top_k_mask_probe, cparams.fused_top_k_mask);
        cparams.auto_ftkm = false;
    }
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

void llama_context::sched_new(const sched_params & params) {
    // reusing the scheduler avoids reallocating its buffers (incl. the compute buffers)
    if (sched && params.can_reuse(sched_params_cur)) {
        LLAMA_LOG_DEBUG("%s: reusing scheduler: max_nodes = %zu (current max_nodes = %zu)\n",
                __func__, params.max_nodes, sched_params_cur.max_nodes);
        return;
    }

    sched.reset(ggml_backend_sched_new(
            backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload));

    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);

    sched_params_cur = params;
}

void llama_context::sched_reserve() {
    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    const uint32_t n_tokens = (sched_phase_max_tokens > 0 && !cparams.embeddings && !cparams.training)
        ? std::min({ cparams.n_ctx, cparams.n_ubatch, sched_phase_max_tokens })
        : std::min(cparams.n_ctx, cparams.n_ubatch);

    const size_t max_nodes = this->graph_max_nodes();

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    std::fill(backend_kvarn_workspace_y_size.begin(),
            backend_kvarn_workspace_y_size.end(), 0);
    std::fill(backend_kvarn_workspace_split_k_size.begin(),
            backend_kvarn_workspace_split_k_size.end(), 0);
    gf_res_prev_active = nullptr;

    gf_res_reserve->set_max_nodes(max_nodes);
    gf_res_reserve->reset();
    for (auto & res : gf_res_prev) {
        res->set_max_nodes(max_nodes);
        res->reset();
    }

    sched_new({
        /*.max_nodes  =*/ max_nodes,
        /*.parallel   =*/ cparams.pipeline_parallel,
        /*.op_offload =*/ cparams.op_offload,
    });

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    resolve_fused_ops(mctx.get(), n_seqs);

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const uint32_t n_outputs_pp = (!cparams.embeddings && !cparams.logits_all_flag)
        ? std::min({ n_tokens, cparams.n_outputs_max, std::max<uint32_t>(n_seqs, 64u) })
        : std::min(n_tokens, cparams.n_outputs_max);

    const bool do_scratch_audit = beehive_vram_ledger_enabled();
    std::vector<size_t> audit_pp_sizes;
    std::vector<size_t> audit_tg_sizes;
    ggml_cgraph * audit_gf_pp = nullptr;
    if (do_scratch_audit) {
        audit_pp_sizes.assign(backend_ptrs.size(), 0);
        audit_tg_sizes.assign(backend_ptrs.size(), 0);
    }

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        const uint32_t n_seqs_pp_first = (model.arch == LLM_ARCH_KIMI_LINEAR ||
                model.arch == LLM_ARCH_MINIMAX_01 ||
                model.arch == LLM_ARCH_QWEN4EXP) ? 1u : n_seqs;
        auto * gf = graph_reserve(n_tokens, n_seqs_pp_first, n_outputs_pp, mctx.get(),
                model.no_alloc(), model.no_alloc() ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched_new({
                    /*.max_nodes  =*/ max_nodes,
                    /*.parallel   =*/ false,
                    /*.op_offload =*/ cparams.op_offload,
                });
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }
        record_backend_private_workspace(gf);

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;

        graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.no_alloc());
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }
        record_backend_private_workspace(gf);

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;

        if (do_scratch_audit) {
            if (model.no_alloc()) {
                graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), true, audit_tg_sizes.data());
            } else {
                for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                    audit_tg_sizes[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
                }
            }
        }
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        uint32_t n_seqs_pp_final = n_seqs;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
            case LLM_ARCH_QWEN4EXP:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                // For Qwen4Exp, `n_seqs == 1` matches live single-stream prefill (implicit pool mask)
                // and avoids reserving multi-hundred-MiB dense `[n_pool, n_tokens]` masks at 512K/1M.
                n_seqs_pp_final = 1;
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), model.no_alloc());
                break;
            default:
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc());
        };

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
        record_backend_private_workspace(gf);
        audit_gf_pp = nullptr;
        if (do_scratch_audit) {
            if (model.no_alloc()) {
                graph_reserve(n_tokens, n_seqs_pp_final, n_outputs_pp, mctx.get(), true, audit_pp_sizes.data());
            } else {
                for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                    audit_pp_sizes[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
                }
            }
            if (cparams.training) {
                audit_tg_sizes = audit_pp_sizes;
            }
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.no_alloc()) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
        const size_t private_size = backend_kvarn_workspace_y_size[i] +
                backend_kvarn_workspace_split_k_size[i];
        if (private_size > 0) {
            LLAMA_LOG_INFO("%s: %10s KVarN backend workspace = %8.2f MiB "
                    "(y %.2f MiB, split-k %.2f MiB)\n", __func__,
                    ggml_backend_buft_name(buft), private_size / 1024.0 / 1024.0,
                    backend_kvarn_workspace_y_size[i] / 1024.0 / 1024.0,
                    backend_kvarn_workspace_split_k_size[i] / 1024.0 / 1024.0);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    const int64_t t_end_us = ggml_time_us();

    if (!model.no_alloc()) {
        size_t gpu_compute_bytes = 0;
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend_ptrs[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                gpu_compute_bytes += backend_buf_exp_size[i];
            }
        }
        if (n_tokens > 64u) {
            sched_prefill_gpu_bytes = gpu_compute_bytes;
        } else {
            sched_decode_gpu_bytes = gpu_compute_bytes;
        }
    }

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));

    if (beehive_vram_ledger_enabled()) {
        log_vram_ledger(
                model, cparams, memory.get(), moe_cache.get(), sched.get(),
                backend_ptrs, backend_buft, backend_buf_exp_size,
                backend_kvarn_workspace_y_size, backend_kvarn_workspace_split_k_size,
                buf_output, buf_layer_inp_dev, buf_h_nextn_dev,
                lw.buf_resid, lw.buf_slot, lw.ready, n_tokens);
        beehive_audit_scratch(
                sched.get(), audit_gf_pp,
                backend_ptrs, backend_buft,
                audit_pp_sizes, audit_tg_sizes, backend_buf_exp_size,
                n_tokens, n_seqs, model.no_alloc());
        beehive_log_dxgi_vram("reserve", backend_ptrs);
    }
}

namespace {

struct ctx_cuda_vram_budget_mirror {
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

static size_t query_gpu_effective_free_sum(const std::vector<ggml_backend_t> & backend_ptrs) {
    using query_fn_t = bool (*)(ggml_backend_dev_t, ctx_cuda_vram_budget_mirror *);
    size_t total_free = 0;
    for (ggml_backend_t b : backend_ptrs) {
        ggml_backend_dev_t dev = ggml_backend_get_device(b);
        const auto dt = ggml_backend_dev_type(dev);
        if (dt != GGML_BACKEND_DEVICE_TYPE_GPU && dt != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        size_t dev_free = 0;
        size_t dev_total = 0;
        bool queried = false;
        if (ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev)) {
            if (auto * qfn = reinterpret_cast<query_fn_t>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_cuda_vram_budget_query"))) {
                ctx_cuda_vram_budget_mirror budget{};
                budget.struct_size = sizeof(budget);
                if (qfn(dev, &budget)) {
                    dev_free = budget.effective_free;
                    queried = true;
                }
            }
        }
        if (!queried) {
            ggml_backend_dev_memory(dev, &dev_free, &dev_total);
        }
        total_free += dev_free;
    }
    return total_free;
}

} // namespace

size_t llama_context::compute_auto_moe_cache_bytes() const {
    const size_t headroom_bytes = size_t(cparams.vram_headroom_mib) * 1024u * 1024u;
    const size_t prefill_slack  = size_t(256u) * 1024u * 1024u;
    const size_t lw_reserve     = lw_is_eligible() ? lw_reserved_vram_bytes() : 0;
    const size_t total_free = query_gpu_effective_free_sum(backend_ptrs);
    if (total_free <= headroom_bytes + prefill_slack + lw_reserve) {
        return 0;
    }
    const size_t avail = total_free - headroom_bytes - prefill_slack - lw_reserve;

    size_t host_moe_bytes = 0;
    for (const auto & layer : model.layers) {
        for (const ggml_tensor * w : { layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps, layer.ffn_gate_up_exps }) {
            if (w == nullptr || w->buffer == nullptr) {
                continue;
            }
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(w->buffer);
            if (buft != nullptr && std::strcmp(ggml_backend_buft_name(buft), "CPU_REPACK") == 0) {
                continue;
            }
            if (ggml_backend_buffer_is_host(w->buffer)) {
                host_moe_bytes += ggml_nbytes(w);
            }
        }
    }
    if (host_moe_bytes == 0) {
        return 0;
    }
    const size_t cap = host_moe_bytes + size_t(64u) * 1024u * 1024u;
    const size_t chosen = std::min(avail, cap);
    if (chosen < size_t(64u) * 1024u * 1024u) {
        return 0;
    }
    LLAMA_LOG_INFO("%s: auto MoE cache sizing: effective_free = %.2f MiB, headroom = %u MiB, chosen = %.2f MiB (host MoE = %.2f MiB)\n",
        __func__, total_free / (1024.0 * 1024.0), cparams.vram_headroom_mib,
        chosen / (1024.0 * 1024.0), host_moe_bytes / (1024.0 * 1024.0));
    return chosen;
}

void llama_context::rebalance_vram_for_phase(bool is_prefill, uint32_t max_ubatch_tokens) {
    GGML_UNUSED(max_ubatch_tokens);
    if (moe_cache == nullptr || !moe_cache->is_elastic() || model.no_alloc() || cparams.embeddings || cparams.training) {
        return;
    }

    const vram_phase target_phase = is_prefill ? VRAM_PHASE_PREFILL : VRAM_PHASE_DECODE;
    if (target_phase == cur_vram_phase) {
        return;
    }

    beehive_nvtx_scope nvtx_rebal("rebalance_vram_for_phase");

    const size_t headroom_bytes = size_t(cparams.vram_headroom_mib) * 1024u * 1024u;

    if (is_prefill) {
        const size_t total_free = query_gpu_effective_free_sum(backend_ptrs);
        const size_t sched_delta = (sched_phase_max_tokens > 0 && sched_phase_max_tokens <= 64u && sched_prefill_gpu_bytes > sched_decode_gpu_bytes)
            ? (sched_prefill_gpu_bytes - sched_decode_gpu_bytes)
            : 0;
        const size_t prefill_slack = size_t(256u) * 1024u * 1024u;
        const size_t lw_extra = (!lw.ready && lw_is_eligible()) ? lw_reserved_vram_bytes() : 0;
        const size_t target_free = headroom_bytes + sched_delta + prefill_slack + lw_extra;
        if (total_free < target_free) {
            const size_t freed = moe_cache->shrink_for_prefill(target_free - total_free);
            LLAMA_LOG_INFO("%s: prefill phase shrunk MoE cache by %.2f MiB (free=%.2f MiB < target=%.2f MiB)\n",
                __func__, freed / (1024.0 * 1024.0), total_free / (1024.0 * 1024.0), target_free / (1024.0 * 1024.0));
        }
        if (sched_phase_max_tokens > 0 && sched_phase_max_tokens < cparams.n_ubatch) {
            sched_phase_max_tokens = cparams.n_ubatch;
            sched_need_reserve = true;
        }
        cur_vram_phase = VRAM_PHASE_PREFILL;
        beehive_log_dxgi_vram("prefill", backend_ptrs);
        return;
    }

    // PREFILL -> DECODE transition: shrink sched prefill compute, trim CUDA pools, then expand MoE cache
    if (cur_vram_phase == VRAM_PHASE_PREFILL || moe_cache->is_shrunk()) {
        const uint32_t dec_tokens = std::min<uint32_t>(cparams.n_ubatch, 64u);
        if (dec_tokens < cparams.n_ubatch && (sched_phase_max_tokens == 0 || sched_phase_max_tokens > dec_tokens)) {
            sched_phase_max_tokens = dec_tokens;
            sched_need_reserve = true;
            sched_reserve();
        }

        using pool_trim_fn_t = size_t (*)(ggml_backend_t);
        size_t trimmed_total = 0;
        for (ggml_backend_t b : backend_ptrs) {
            ggml_backend_dev_t dev = ggml_backend_get_device(b);
            const auto dt = ggml_backend_dev_type(dev);
            if (dt != GGML_BACKEND_DEVICE_TYPE_GPU && dt != GGML_BACKEND_DEVICE_TYPE_IGPU) {
                continue;
            }
            if (ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev)) {
                if (auto * trim_fn = reinterpret_cast<pool_trim_fn_t>(
                        ggml_backend_reg_get_proc_address(reg, "ggml_cuda_pool_trim"))) {
                    trimmed_total += trim_fn(b);
                }
            }
        }

        if (moe_cache->is_shrunk()) {
            const size_t total_free = query_gpu_effective_free_sum(backend_ptrs);
            const size_t max_avail  = total_free > headroom_bytes ? (total_free - headroom_bytes) : 0;
            moe_cache->expand_for_decode(max_avail);
            LLAMA_LOG_INFO("%s: decode phase trimmed pool %.2f MiB and expanded MoE cache (avail=%.2f MiB)\n",
                __func__, trimmed_total / (1024.0 * 1024.0), max_avail / (1024.0 * 1024.0));
        }
    }
    cur_vram_phase = VRAM_PHASE_DECODE;
    if (beehive_vram_ledger_enabled()) {
        {
            std::lock_guard<std::mutex> lock(beehive_dxgi_state_mutex());
            auto & dxgi_st = beehive_dxgi_state_map()[this];
            dxgi_st.decode_logged    = true;
            dxgi_st.last_was_prefill = false;
        }
        beehive_log_dxgi_vram("decode", backend_ptrs);
    }
}

void llama_context::record_backend_private_workspace(ggml_cgraph * gf) {
    using workspace_size_fn = size_t (*)(ggml_backend_dev_t, const ggml_tensor *);
    if (gf == nullptr) {
        return;
    }
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), node);
        const auto found = std::find(backend_ptrs.begin(), backend_ptrs.end(), backend);
        if (found == backend_ptrs.end()) {
            continue;
        }
        const size_t index = size_t(found - backend_ptrs.begin());
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg == nullptr) {
            continue;
        }
        auto * y_fn = (workspace_size_fn) ggml_backend_reg_get_proc_address(
                reg, "ggml_backend_kvarn_workspace_y_size");
        auto * split_fn = (workspace_size_fn) ggml_backend_reg_get_proc_address(
                reg, "ggml_backend_kvarn_workspace_split_k_size");
        if (y_fn) {
            const size_t size = y_fn(dev, node);
            backend_kvarn_workspace_y_size[index] = std::max(
                    backend_kvarn_workspace_y_size[index], size);
            if (size > 0) {
                LLAMA_LOG_DEBUG("%s: backend=%s op=%s KVarN y workspace=%.2f MiB\n",
                        __func__, ggml_backend_dev_name(dev), ggml_op_name(node->op),
                        size / 1024.0 / 1024.0);
            }
        }
        if (split_fn) {
            const size_t size = split_fn(dev, node);
            backend_kvarn_workspace_split_k_size[index] = std::max(
                    backend_kvarn_workspace_split_k_size[index], size);
            if (size > 0) {
                LLAMA_LOG_DEBUG("%s: backend=%s op=%s KVarN split-k workspace=%.2f MiB\n",
                        __func__, ggml_backend_dev_name(dev), ggml_op_name(node->op),
                        size / 1024.0 / 1024.0);
            }
        }
    }
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    ggml_backend_sched_synchronize(sched.get());

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

llama_memory_status llama_context::memory_update(bool optimize) {
    if (!memory) {
        return LLAMA_MEMORY_STATUS_NO_UPDATE;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        if (!mctx) {
            LLAMA_LOG_ERROR("%s: failed to initialize memory update\n", __func__);
            return LLAMA_MEMORY_STATUS_FAILED_PREPARE;
        }
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return LLAMA_MEMORY_STATUS_NO_UPDATE;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return mctx->get_status();
                }
        }

        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        for (auto & res : gf_res_prev) {
            res->reset();
        }
        gf_res_prev_active = nullptr;

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
            const auto status = mctx->get_status();
            return llama_memory_status_is_fail(status) ? status : LLAMA_MEMORY_STATUS_FAILED_COMPUTE;
        }
        if (mctx->get_status() == LLAMA_MEMORY_STATUS_NO_UPDATE) {
            return LLAMA_MEMORY_STATUS_NO_UPDATE;
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            LLAMA_LOG_ERROR("%s: failed to initialize full memory context\n", __func__);
            return LLAMA_MEMORY_STATUS_FAILED_PREPARE;
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = (sched_phase_max_tokens > 0 && !cparams.embeddings && !cparams.training)
            ? std::min({ cparams.n_ctx, cparams.n_ubatch, sched_phase_max_tokens })
            : std::min(cparams.n_ctx, cparams.n_ubatch);

        const uint32_t n_outputs_max = (!cparams.embeddings && !cparams.logits_all_flag)
            ? std::min({ n_tokens, cparams.n_outputs_max, std::max<uint32_t>(n_seqs, 64u) })
            : std::min(n_tokens, cparams.n_outputs_max);

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
            return LLAMA_MEMORY_STATUS_FAILED_PREPARE;
        }
    }

    return LLAMA_MEMORY_STATUS_SUCCESS;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    materialize_greedy_logits();
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    materialize_greedy_logits();
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

llama_token llama_context::get_compact_greedy_ith(int32_t i) const {
    if (!greedy_device_logits || i < 0 || (uint32_t) i >= n_outputs) {
        return LLAMA_TOKEN_NULL;
    }
    static_assert(sizeof(llama_token) == sizeof(float));
    llama_token id;
    memcpy(&id, logits.data + i, sizeof(id));
    return id;
}

void llama_context::materialize_greedy_logits() {
    if (!greedy_device_logits) {
        return;
    }
    // No other target decode has run and the ubatch's outputs were in input order.
    ggml_backend_tensor_get_async(greedy_logits_backend, greedy_device_logits, logits.data, 0,
            n_outputs * model.vocab.n_tokens() * sizeof(float));
    ggml_backend_synchronize(greedy_logits_backend);
    greedy_device_logits = nullptr;
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_span(int32_t span) {
    auto it = embd_span.find(span);
    if (it == embd_span.end()) {
        return nullptr;
    }

    return it->second.data();
}

void llama_context::output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span) {
    ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd_span);
    GGML_ASSERT(backend_embd != nullptr);

    const auto spans = llama_ubatch_get_spans(ubatch);
    GGML_ASSERT((int64_t) spans.size() <= t_embd_span->ne[1]);

    const size_t n_row = t_embd_span->ne[0];
    for (size_t s = 0; s < spans.size(); ++s) {
        auto & out = embd_span[spans[s].id];
        out.resize(n_row);
        ggml_backend_tensor_get_async(backend_embd, t_embd_span, out.data(), s*n_row*sizeof(float), n_row*sizeof(float));
    }
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_out();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the toggle changes the graph shape (pooled: logits only; pooling NONE: the reserve graph outputs all tokens,
    // which crashed ggml_gallocr on the first /completion), so re-reserve on every toggle
    if (cparams.embeddings != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    // the device rows are batch rows of the unmasked extraction
    if (cparams.embeddings_nextn_dev && (!value || masked)) {
        cparams.embeddings_nextn_dev = false;
        h_nextn_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;

    if (cparams.embeddings_layer_inp_dev) {
        layer_inp_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.embeddings_layer_inp_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_dev = value;

    layer_inp_dev_alloc();
}

bool llama_context::copy_layer_input_row(int32_t src_row, int32_t dst_row) {
    if (!layer_inp_dev || !layer_inp_backend || !ev_layer_inp_written || !ev_layer_inp_read ||
            src_row < 0 || dst_row < 0 || src_row == dst_row ||
            src_row >= layer_inp_dev->ne[1] || dst_row >= layer_inp_dev->ne[1]) {
        return false;
    }

    ggml_tensor src = *layer_inp_dev;
    src.ne[1] = 1;
    src.data = static_cast<char *>(layer_inp_dev->data) + src_row * layer_inp_dev->nb[1];
    ggml_tensor dst = src;
    dst.data = static_cast<char *>(layer_inp_dev->data) + dst_row * layer_inp_dev->nb[1];
    ggml_backend_tensor_copy_async(layer_inp_backend, layer_inp_backend, &src, &dst);
    ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
    return true;
}

bool llama_context::supports_embd_row() const {
    // the DFlash/DSpark decoder graphs read the device buffer
    if (model.arch != LLM_ARCH_DFLASH) {
        return false;
    }

    const ggml_tensor * src = cparams.ctx_other ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    if (src == nullptr) {
        return false;
    }

    // one of our backends must be able to read the buffer, e.g. not a draft on another GPU than the target output
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

ggml_backend_t llama_context::backend_from_dev(ggml_backend_dev_t dev) const {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

void llama_context::layer_inp_dev_alloc() {
    synchronize();

    layer_inp_dev     = nullptr;
    layer_inp_dev_dev = nullptr;
    layer_inp_backend = nullptr;
    buf_layer_inp_dev.reset();
    ctx_layer_inp_dev.reset();

    if (!cparams.embeddings_layer_inp_dev) {
        return;
    }

    int64_t n_layer_inp = 0;
    for (bool enabled : cparams.embeddings_layer_inp) {
        n_layer_inp += enabled ? 1 : 0;
    }
    if (n_layer_inp == 0) {
        return;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_layer_inp_dev.reset(ggml_init(params));

    layer_inp_dev = ggml_new_tensor_2d(ctx_layer_inp_dev.get(), GGML_TYPE_F32, n_layer_inp*model.hparams.n_embd, cparams.n_batch);
    ggml_set_name(layer_inp_dev, "layer_inp_dev");

    layer_inp_dev_dev = model.dev_output();
    auto * buft = layer_inp_dev_dev ? ggml_backend_dev_buffer_type(layer_inp_dev_dev) : ggml_backend_cpu_buffer_type();

    buf_layer_inp_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_layer_inp_dev.get(), buft));
    if (!buf_layer_inp_dev) {
        // e.g. a large n_batch that does not fit next to the model, keep the host copies
        LLAMA_LOG_WARN("%s: failed to allocate the layer input device buffer, using host copies\n", __func__);
        cparams.embeddings_layer_inp_dev = false;
        layer_inp_dev     = nullptr;
        layer_inp_dev_dev = nullptr;
        ctx_layer_inp_dev.reset();
        return;
    }

    LLAMA_LOG_INFO("%s: %10s layer input buffer size = %8.2f MiB (%d layers)\n", __func__,
            ggml_backend_buffer_name(buf_layer_inp_dev.get()), ggml_backend_buffer_get_size(buf_layer_inp_dev.get())/1024.0/1024.0, (int) n_layer_inp);

    layer_inp_backend = layer_inp_dev_dev ? backend_from_dev(layer_inp_dev_dev) : nullptr;
    if (layer_inp_backend && !ev_layer_inp_written) {
        ev_layer_inp_written.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read_recorded = false;
    }
}

bool llama_context::h_nextn_dev_alloc() {
    synchronize();

    auto reset = [&]() {
        h_nextn_dev     = nullptr;
        h_nextn_dev_dev = nullptr;
        h_nextn_backend = nullptr;
        buf_h_nextn_dev.reset();
        ctx_h_nextn_dev.reset();
        ev_h_nextn_written_recorded = false;
        ev_h_nextn_read_recorded    = false;
    };

    // __func__ inside the lambda would be "operator()"
    const char * func = __func__;
    auto fail = [&](const char * why) {
        LLAMA_LOG_WARN("%s: %s, extracting the h_nextn rows to host memory\n", func, why);
        cparams.embeddings_nextn_dev = false;
        reset();
        return false;
    };

    reset();

    if (!cparams.embeddings_nextn_dev) {
        return true;
    }

    h_nextn_dev_dev = model.dev_output();
    h_nextn_backend = h_nextn_dev_dev ? backend_from_dev(h_nextn_dev_dev) : nullptr;
    if (h_nextn_backend == nullptr) {
        return fail("no device backend for the model output");
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_h_nextn_dev.reset(ggml_init(params));

    h_nextn_dev = ggml_new_tensor_2d(ctx_h_nextn_dev.get(), GGML_TYPE_F32, model.hparams.n_embd_out(), cparams.n_batch + cparams.n_seq_max);
    ggml_set_name(h_nextn_dev, "h_nextn_dev");

    buf_h_nextn_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_nextn_dev.get(), ggml_backend_dev_buffer_type(h_nextn_dev_dev)));
    if (!buf_h_nextn_dev) {
        return fail("failed to allocate the h_nextn device buffer");
    }

    if (!ev_h_nextn_written) {
        ev_h_nextn_written.reset(ggml_backend_event_new(h_nextn_dev_dev));
        ev_h_nextn_read.reset(ggml_backend_event_new(h_nextn_dev_dev));
    }
    if (!ev_h_nextn_written || !ev_h_nextn_read) {
        return fail("the device has no events");
    }

    LLAMA_LOG_INFO("%s: %10s h_nextn buffer size = %8.2f MiB\n", __func__,
            ggml_backend_buffer_name(buf_h_nextn_dev.get()), ggml_backend_buffer_get_size(buf_h_nextn_dev.get())/1024.0/1024.0);

    return true;
}

bool llama_context::set_embeddings_nextn_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the device rows are batch rows, so the extraction must not be masked
    if (value && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
        return false;
    }

    if (cparams.embeddings_nextn_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn_dev = value;

    return h_nextn_dev_alloc() && cparams.embeddings_nextn_dev == value;
}

bool llama_context::get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    if (ev_h_nextn_written_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_written.get());
    } else {
        synchronize();
    }
    ggml_backend_tensor_get(h_nextn_dev, out, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    // a reader may still read these rows
    if (ev_h_nextn_read_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_read.get());
    }
    ggml_backend_tensor_set(h_nextn_dev, data, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_ctx_state_src(llama_context * ctx_src) {
    if (cparams.ctx_state_src != ctx_src) {
        sched_need_reserve = true;
    }
    cparams.ctx_state_src = ctx_src;
    return supports_state_row();
}

bool llama_context::supports_state_row() const {
    // the MTP graphs read the rows, see llm_graph_context::build_inp_embd_state()
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        return false;
    }

    // the rows replace the host state rows, so they must have the width the graph takes for those
    const ggml_tensor * src = cparams.ctx_state_src ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
    if (src == nullptr || src->ne[0] != (int64_t) llama_batch_ext_select_n_embd_state(cparams.ctx_type, model.hparams)) {
        return false;
    }

    // one of our backends must be able to read the buffer
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph

    cparams.causal_attn = value;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        sched_need_reserve = true;

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    sched_need_reserve = true;

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    auto * res = get_gf_res_prev();
    auto * gf  = res->get_gf();

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    const auto gparams = graph_params(res, ubatch, mctx, gtype);

    if (!graph_reuse_disable && gf_res_prev_active == res && res->can_reuse(gparams)) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        n_reused++;
    } else {
        gf_res_prev_active = nullptr;
        res->reset();

        ggml_backend_sched_reset(sched.get());
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

        //const auto t_start_us = ggml_time_us();

        gf = model.build_graph(gparams);

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            if (mctx) {
                mctx->graph_compute_finish(ret);
            }
            return nullptr;
        }

        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            if (mctx) {
                mctx->graph_compute_finish(ret);
            }
            return nullptr;
        }

        if (beehive_vram_ledger_enabled() && ubatch.n_tokens > 64) {
            static std::unordered_set<const llama_context *> audited_ctx_graphs;
            if (audited_ctx_graphs.insert(this).second) {
                beehive_audit_scratch(
                        sched.get(), gf,
                        backend_ptrs, backend_buft,
                        {}, {}, {},
                        ubatch.n_tokens, ubatch.n_seqs, model.no_alloc());
            }
        }

        gf_res_prev_active = res;
    }

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        res->set_inputs(&ubatch);

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    if (mctx) {
        mctx->graph_compute_start();
    }
    const bool use_sparse_logits =
        !sparse_vocab_mask.empty() &&
        sparse_allowed_count > 0 &&
        sparse_allowed_count <= 16384 &&
        ubatch.n_tokens == 1 &&
        n_outputs == 1 &&
        res->get_logits() != nullptr &&
        !cparams.embeddings &&
        !cparams.embeddings_nextn &&
        res->get_logits()->op == GGML_OP_MUL_MAT;
    if (use_sparse_logits) {
        ggml_topology_set_sparse_row_mask(
            res->get_logits(),
            sparse_vocab_mask.data(),
            (int64_t) model.vocab.n_tokens());
    }
    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    if (use_sparse_logits) {
        ggml_topology_set_sparse_row_mask(nullptr, nullptr, 0);
    }
    sparse_vocab_mask.clear();
    sparse_allowed_count = 0;
    if (mctx) {
        mctx->graph_compute_finish(status);
    }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    greedy_device_logits = nullptr;
    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    if (!batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0) {
        LLAMA_LOG_ERROR("%s: embd row batches are not supported by encode\n", __func__);
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we skip position continuity checks and output all tokens
    //       a decoder without memory (see decode()) outputs the marked tokens, unless it extracts embeddings
    if (!balloc->init(batch_inp, model.vocab, memory || cparams.embeddings)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    if (llm_graph_pools_spans(cparams) && balloc->get_n_spans() > LLAMA_MAX_POOL_SPANS) {
        LLAMA_LOG_ERROR("%s: too many spans to pool, n_spans = %u > %d\n", __func__, balloc->get_n_spans(), LLAMA_MAX_POOL_SPANS);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    if (n_tokens > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: the encoder reads the batch in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens, cparams.n_ubatch);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (!cparams.embeddings && !cparams.logits_all_flag) {
        const uint32_t n_tok_res = std::min(cparams.n_ctx, cparams.n_ubatch);
        const uint32_t n_pp_cap  = std::min({ n_tok_res, cparams.n_outputs_max, std::max<uint32_t>(cparams.n_seq_max, 64u) });
        if (n_outputs_all > n_pp_cap && n_pp_cap < std::min(n_tok_res, cparams.n_outputs_max)) {
            cparams.logits_all_flag = true;
            sched_need_reserve      = true;
        }
    }

    sched_reserve();

    if (beehive_vram_ledger_enabled() && (cparams.ctx_other != nullptr || cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP)) {
        bool log_draft = false;
        {
            std::lock_guard<std::mutex> lock(beehive_dxgi_state_mutex());
            auto & dxgi_st = beehive_dxgi_state_map()[this];
            if (!dxgi_st.draft_logged) {
                dxgi_st.draft_logged = true;
                log_draft = true;
            }
        }
        if (log_draft) {
            beehive_log_dxgi_vram("draft", backend_ptrs);
        }
    }

    n_queued_tokens += n_tokens;

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_outputs_all);
        return -2;
    };

    const auto & out_ids = balloc->get_out_ids();
    for (uint32_t i = 0; i < n_outputs_all; ++i) {
        output_ids[out_ids[i]] = i;
    }

    n_outputs = n_outputs_all;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    auto * t_embd_span = ubatch.span ? res->get_embd_span() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_outputs*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd_span) {
        output_embd_spans(ubatch, t_embd_span);
    } else if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_outputs*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_outputs*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_out();
        GGML_ASSERT(n_outputs*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_outputs*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

int llama_context::decode(const llama_batch_ext & batch_inp, bool compact_greedy) {
    beehive_expert_trace_decode_guard expert_trace_guard(this);
    greedy_device_logits = nullptr;
    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const bool has_embd_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0;
    if (has_embd_row && !supports_embd_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read embd rows (needs a DFlash/DSpark decoder and a layer input device buffer in ctx_other)\n", __func__);
        return -1;
    }

    const bool has_state_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].state_row >= 0;
    if (has_state_row && !supports_state_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read state rows (needs an MTP context and an h_nextn device buffer in ctx_state_src)\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!balloc->init(batch_inp, vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);

    if (llm_graph_pools_spans(cparams) && balloc->get_n_spans() > LLAMA_MAX_POOL_SPANS) {
        LLAMA_LOG_ERROR("%s: too many spans to pool, n_spans = %u > %d\n", __func__, balloc->get_n_spans(), LLAMA_MAX_POOL_SPANS);
        return -1;
    }

    // a span cannot be split over two ubatches
    if (output_all && balloc->has_spans() && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: a batch with spans is read in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens_all, cparams.n_ubatch);
        return -1;
    }

    if (!cparams.causal_attn && cparams.n_ubatch < n_tokens_all) {
        LLAMA_LOG_ERROR("%s: non-causal attention requires n_ubatch >= n_tokens (n_ubatch = %u, n_tokens = %u)\n",
                __func__, cparams.n_ubatch, n_tokens_all);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();

    if (!cparams.embeddings && !cparams.logits_all_flag) {
        const uint32_t n_tok_res = std::min(cparams.n_ctx, cparams.n_ubatch);
        const uint32_t n_pp_cap  = std::min({ n_tok_res, cparams.n_outputs_max, std::max<uint32_t>(cparams.n_seq_max, 64u) });
        if (n_outputs_all > n_pp_cap && n_pp_cap < std::min(n_tok_res, cparams.n_outputs_max)) {
            cparams.logits_all_flag = true;
            sched_need_reserve      = true;
        }
    }

    {
        const uint32_t max_ub_tokens = std::min(n_tokens_all, cparams.n_ubatch);
        rebalance_vram_for_phase(max_ub_tokens > 64u, max_ub_tokens);
    }

    sched_reserve();

    bool did_optimize = false;

    // handle any pending shifts/copies
    if (llama_memory_status_is_fail(memory_update(false))) {
        LLAMA_LOG_ERROR("%s: failed to apply pending memory update\n", __func__);
        return -2;
    }

    llama_memory_context_ptr mctx;

    while (true) {
        mctx = memory->init_batch(*balloc, cparams.n_ubatch, embd_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true) == LLAMA_MEMORY_STATUS_SUCCESS) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    mctx.reset();
                    if (grow_dflash_swa()) {
                        continue;
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    bool has_next_ubatch = false;
    // ordering for the layer input device buffer
    llama_context * inject_src     = has_embd_row ? cparams.ctx_other : nullptr;
    ggml_backend_t  inject_backend = nullptr;
    if (inject_src) {
        inject_backend = inject_src->ev_layer_inp_written ? backend_from_dev(inject_src->layer_inp_dev_dev) : nullptr;
        if (inject_backend) {
            // wait on the host: a device-side wait would stall our queue for the whole target batch,
            // which trips the Metal command buffer timeout on long prompts
            ggml_backend_event_synchronize(inject_src->ev_layer_inp_written.get());
        } else {
            inject_src->synchronize();
        }
    }
    if (layer_inp_dev && ev_layer_inp_read && ev_layer_inp_read_recorded) {
        // do not overwrite rows the reader has not consumed yet
        ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
    }

    // ordering for the h_nextn device buffer, as for the layer input buffer
    llama_context * state_src     = has_state_row ? cparams.ctx_state_src : nullptr;
    ggml_backend_t  state_backend = nullptr;
    if (state_src) {
        state_backend = backend_from_dev(state_src->h_nextn_dev_dev);
        if (state_src->ev_h_nextn_written_recorded) {
            ggml_backend_event_synchronize(state_src->ev_h_nextn_written.get());
        } else {
            state_src->synchronize();
        }
    }
    const bool write_h_nextn = cparams.embeddings_nextn_dev && h_nextn_dev != nullptr;
    if (write_h_nextn && ev_h_nextn_read_recorded) {
        ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
    }

    const bool lw_on = lw_enabled(n_tokens_all);
    const int32_t n_pass = lw_on ? (int32_t) ((model.hparams.n_layer() + lw.group - 1) / lw.group) : 1;
    const bool expert_trace = beehive_expert_trace_enabled();

    if (beehive_vram_ledger_enabled() &&
            (cparams.ctx_other != nullptr || cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP || has_embd_row || has_state_row)) {
        bool log_draft = false;
        {
            std::lock_guard<std::mutex> lock(beehive_dxgi_state_mutex());
            auto & dxgi_st = beehive_dxgi_state_map()[this];
            if (!dxgi_st.draft_logged) {
                dxgi_st.draft_logged = true;
                log_draft = true;
            }
        }
        if (log_draft) {
            beehive_log_dxgi_vram("draft", backend_ptrs);
        }
    }

    llama_pos lw_pos0[LLAMA_MAX_SEQ];
    llama_pos lw_seq_max_before[LLAMA_MAX_SEQ];
    if (lw_on) {
        if (expert_trace) {
            beehive_lw_trace_counters b_delta{};
            b_delta.lw_batches = 1;
            beehive_lw_trace_record(this, b_delta);
        }
        lw.batch_d2d_bytes = 0;
        lw.batch_h2d_bytes = 0;
        if (moe_cache) {
            if (expert_trace && lw_decode_window.active && !lw_decode_window.emitted && lw_decode_window.tokens > 0) {
                emit_lw_decode_window();
            }
            moe_cache->lw_prepare(lw.backend_copy.get(), moe_cache->get_lw_policy());
            const auto lw_prep_st = moe_cache->get_lw_stats();
            lw.batch_h2d_bytes += lw_prep_st.prepare_h2d_bytes;
            if (expert_trace && lw_prep_st.prepare_h2d_bytes > 0) {
                beehive_lw_trace_counters prep_delta{};
                prep_delta.lw_upload_h2d_bytes = lw_prep_st.prepare_h2d_bytes;
                beehive_lw_trace_record(this, prep_delta);
            }
        }
        mctx->set_layerwise(true);
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            lw_pos0[s] = std::numeric_limits<llama_pos>::max();
            lw_seq_max_before[s] = memory->seq_pos_max(s);
        }
        lw_upload(0, n_pass);
        lw_upload(1, n_pass);
    }

    for (int32_t pass = 0; pass < n_pass; ++pass) {
    const bool last_pass = (pass == n_pass - 1);
    if (lw_on) {
        if (pass > 0) {
            beehive_nvtx_scope nvtx_drain("lw_kv_drain");
            const int64_t t_drain_0 = expert_trace ? ggml_time_us() : 0;
            GGML_ASSERT(mctx->rewind());
            if (expert_trace) {
                beehive_lw_trace_counters d_delta{};
                d_delta.lw_drain_us = ggml_time_us() - t_drain_0;
                beehive_lw_trace_record(this, d_delta);
            }
            n_outputs_prev = 0;
            n_tokens_prev  = 0;
        }
        lw.slot = pass % 2;
        lw.il0  = pass * lw.group;
        lw.il1  = last_pass ? -1 : (pass + 1) * lw.group;
        if (lw.has_gpu && lw.slot_size > 0) {
            beehive_nvtx_scope nvtx_wait("lw_pass_sync");
            const int64_t t_wait_0 = expert_trace ? ggml_time_us() : 0;
            ggml_backend_event_wait(lw.backend, lw.ev_up[lw.slot].get());
            if (expert_trace) {
                beehive_lw_trace_counters w_delta{};
                w_delta.lw_ev_wait_us = ggml_time_us() - t_wait_0;
                beehive_lw_trace_record(this, w_delta);
            }
        }
    }

    {
        struct lw_pass_trace_guard {
            const llama_context * ctx;
            bool    active;
            int64_t t0;
            ~lw_pass_trace_guard() {
                if (active) {
                    beehive_lw_trace_counters p_delta{};
                    p_delta.lw_passes          = 1;
                    p_delta.lw_pass_compute_us = ggml_time_us() - t0;
                    beehive_lw_trace_record(ctx, p_delta);
                }
            }
        } lw_pass_guard { this, lw_on && expert_trace, (lw_on && expert_trace) ? ggml_time_us() : 0 };
        beehive_nvtx_scope nvtx_pass(lw_on ? "lw_pass_compute" : nullptr);

    do {
        const auto & ubatch = mctx->get_ubatch();

        if (lw_on && pass == 0) {
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
                    const llama_seq_id seq_id = ubatch.seq_id[i][j];
                    if (seq_id >= 0 && seq_id < LLAMA_MAX_SEQ) {
                        if (lw_seq_max_before[seq_id] < 0) {
                            lw_pos0[seq_id] = 0;
                        } else {
                            lw_pos0[seq_id] = std::min(lw_pos0[seq_id], ubatch.pos[i]);
                        }
                    }
                }
            }
        }

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        if (lw_on) {
            lw.i0 = (int32_t) n_tokens_prev;
        }

        ggml_status status;

        const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);

        if (!res) {
            if (lw_on) {
                lw.il0  = 0;
                lw.il1  = -1;
                lw.slot = -1;
                lw.i0   = 0;
                if (lw.has_gpu) {
                    if (lw.backend_copy) {
                        ggml_backend_synchronize(lw.backend_copy.get());
                    }
                    if (lw.backend) {
                        ggml_backend_synchronize(lw.backend);
                    }
                    lw.done_recorded = { false, false };
                }
                for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                    if (lw_pos0[s] == std::numeric_limits<llama_pos>::max()) {
                        continue;
                    }
                    LLAMA_LOG_WARN("%s: rolling back layer-wise batch for seq_id = %d, pos = [%d, +inf)\n",
                            __func__, s, lw_pos0[s]);
                    if (!memory->seq_rm(s, lw_pos0[s], -1)) {
                        LLAMA_LOG_WARN("%s: failed to roll back memory entries for seq_id = %d, pos = [%d, +inf)\n",
                                __func__, s, lw_pos0[s]);
                    }
                }
            } else {
                // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
                llama_pos pos_min[LLAMA_MAX_SEQ];
                for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                    pos_min[s] = std::numeric_limits<llama_pos>::max();
                }

                for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                    const auto & seq_id = ubatch.seq_id[i][0];

                    pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
                }

                for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                    if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                        continue;
                    }

                    LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                    memory->seq_rm(s, pos_min[s], -1);
                }
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        if (last_pass) {
            // plot the computation graph in dot format (for debugging purposes)
            //if (n_past%100 == 0) {
            //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
            //}

            auto * t_logits  = res->get_logits();
            auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
            auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

            if (t_embd && res->get_embd_pooled()) {
                t_embd = res->get_embd_pooled();
            }

            auto * t_embd_span = cparams.embeddings && ubatch.span ? res->get_embd_span() : nullptr;

            // extract logits
            if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
                ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
                GGML_ASSERT(backend_res != nullptr);
                GGML_ASSERT(logits.data != nullptr);

                float * logits_out = logits.data + n_outputs_prev*n_vocab;

                if (n_outputs) {
                    GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                    GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                    if (compact_greedy && n_outputs == n_tokens_all && ubatch.n_tokens == n_tokens_all &&
                            n_outputs_prev == 0 && std::is_sorted(balloc->get_out_ids().begin(), balloc->get_out_ids().end()) &&
                            !has_samplers) {
                        const auto dev = ggml_backend_get_device(backend_res);
                        const auto reg = ggml_backend_dev_backend_reg(dev);
                        using greedy_ids_async = bool (*)(ggml_backend_t, const ggml_tensor *, void *);
                        const auto compact = reinterpret_cast<greedy_ids_async>(
                                ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_greedy_ids_async"));
                        if (compact && compact(backend_res, t_logits, logits_out)) {
                            greedy_device_logits = t_logits;
                            greedy_logits_backend = backend_res;
                        }
                    }
                    if (!greedy_device_logits) {
                        ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
                    }
                }
            }

            // extract embeddings
            if (embd.data && t_embd_span) {
                output_embd_spans(ubatch, t_embd_span);
            } else if (embd.data && t_embd && n_outputs > 0) {
                ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
                GGML_ASSERT(backend_embd != nullptr);

                switch (cparams.pooling_type) {
                    case LLAMA_POOLING_TYPE_NONE:
                        {
                            // extract token embeddings
                            GGML_ASSERT(embd.data != nullptr);
                            const uint32_t n_embd_out = hparams.n_embd_out();
                            float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                            if (n_outputs) {
                                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                                GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                                ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                            }
                        } break;
                    case LLAMA_POOLING_TYPE_MEAN:
                    case LLAMA_POOLING_TYPE_CLS:
                    case LLAMA_POOLING_TYPE_LAST:
                        {
                            // extract sequence embeddings (cleared before processing each batch)
                            auto & embd_seq_out = embd_seq;

                            // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                            // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                            const uint32_t n_embd_out = hparams.n_embd_out();

                            for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                                const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                                const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                                embd_seq_out[seq_id].resize(n_embd_out);
                                ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                            }
                        } break;
                    case LLAMA_POOLING_TYPE_RANK:
                        {
                            // extract the rerank score - n_cls_out floats per sequence
                            auto & embd_seq_out = embd_seq;

                            const uint32_t n_cls_out = hparams.n_cls_out;

                            for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                                const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                                const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                                embd_seq_out[seq_id].resize(n_cls_out);
                                ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                            }
                        } break;
                    case LLAMA_POOLING_TYPE_UNSPECIFIED:
                        {
                            GGML_ABORT("unknown pooling type");
                        }
                }
            }

            // [TAG_EXTRACT_TARGET_EMBEDDINGS]
            bool extract_all_idxs = extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);

            // extract nextn embeddings before
            // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
            {
                const bool masked    = cparams.embeddings_nextn_masked;
                const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
                const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

                // the device buffer replaces the host extraction, see build_h_nextn_dev()
                if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE && !write_h_nextn) {
                    ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                    GGML_ASSERT(backend_h != nullptr);

                    const uint32_t n_embd  = hparams.n_embd_out();
                    float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                    GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                    ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                    extract_all_idxs = extract_all_idxs || !masked;
                }
            }

            if (extract_all_idxs) {
                GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
                GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
                const auto & batch_idxs = ubatch.data->batch_idxs;
                embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
            }

            if (has_samplers) {
                const auto stride = n_vocab;

                // async copy the sampling data from the backend to the host
                copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched.get());
                copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched.get(), &sampling.logits_count);
                copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched.get(), &sampling.probs_count);
                copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched.get(), &sampling.candidates_count);
            }

            n_outputs_prev += n_outputs;
        }

        n_tokens_prev  += ubatch.n_tokens;

        has_next_ubatch = mctx->next();

        // MTP ubatches update the same KV cache and must complete in order.
        // The final ubatch must also finish before draft state can be inspected or checkpointed.
        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
            synchronize();
        }
    } while (has_next_ubatch);
    } // lw_pass_compute scope

    if (lw_on && lw.has_gpu && lw.slot_size > 0) {
        ggml_backend_event_record(lw.ev_done[lw.slot].get(), lw.backend);
        lw.done_recorded[lw.slot] = true;
        if (!last_pass) {
            lw_upload(pass + 2, n_pass);
        }
    }
    }

    if (lw_on) {
        lw.il0  = 0;
        lw.il1  = -1;
        lw.slot = -1;
        lw.i0   = 0;
        if (moe_cache) {
            moe_cache->lw_finish(lw.backend_copy.get());
        }
        if (expert_trace) {
            const auto lw_st = moe_cache ? moe_cache->get_lw_stats() : llama_moe_cache_lw_stats{};
            LLAMA_LOG_INFO("[BEEHIVE_LW_BATCH] batch=%zu tokens=%d passes=%d d2d_mib=%.2f h2d_mib=%.2f admitted=%zu resident_slots=%zu resident_mib=%.2f\n",
                    lw.batch_idx,
                    (int) n_tokens_all,
                    (int) n_pass,
                    lw.batch_d2d_bytes / (1024.0 * 1024.0),
                    lw.batch_h2d_bytes / (1024.0 * 1024.0),
                    lw_st.admitted_count,
                    lw_st.resident_slots,
                    lw_st.resident_bytes / (1024.0 * 1024.0));
            lw_decode_window.active     = true;
            lw_decode_window.emitted    = false;
            lw_decode_window.tokens     = 0;
            lw_decode_window.base_stats = moe_cache ? moe_cache->get_stats() : llama_moe_cache_stats{};
        }
        lw.batch_idx++;
    }

    if (layer_inp_dev && ev_layer_inp_written) {
        ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
    }
    if (write_h_nextn) {
        ggml_backend_event_record(ev_h_nextn_written.get(), h_nextn_backend);
        ev_h_nextn_written_recorded = true;
    }
    if (state_src) {
        if (state_backend) {
            ggml_backend_event_record(state_src->ev_h_nextn_read.get(), state_backend);
            state_src->ev_h_nextn_read_recorded = true;
        } else {
            synchronize();
        }
    }
    if (inject_src) {
        if (inject_backend) {
            ggml_backend_event_record(inject_src->ev_layer_inp_read.get(), inject_backend);
            inject_src->ev_layer_inp_read_recorded = true;
        } else {
            synchronize();
        }
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    if (beehive_vram_ledger_enabled()) {
        const char * dxgi_phase = nullptr;
        {
            std::lock_guard<std::mutex> lock(beehive_dxgi_state_mutex());
            auto & dxgi_st = beehive_dxgi_state_map()[this];
            if (n_tokens_all > 64u) {
                dxgi_st.last_was_prefill = true;
                if (!dxgi_st.prefill_peak_logged) {
                    dxgi_st.prefill_peak_logged = true;
                    dxgi_phase = "prefill";
                }
            } else {
                if (!dxgi_st.decode_logged || dxgi_st.last_was_prefill) {
                    dxgi_st.decode_logged    = true;
                    dxgi_st.last_was_prefill = false;
                    dxgi_phase = "decode";
                }
            }
        }
        if (dxgi_phase != nullptr) {
            beehive_log_dxgi_vram(dxgi_phase, backend_ptrs);
        }
    }

    if (!lw_on && expert_trace && moe_cache && lw_decode_window.active && !lw_decode_window.emitted) {
        if (n_tokens_all <= 8u) {
            lw_decode_window.tokens += (size_t) n_tokens_all;
            if (lw_decode_window.tokens >= 128u) {
                emit_lw_decode_window();
            }
        } else if (lw_decode_window.tokens == 0) {
            lw_decode_window.base_stats = moe_cache->get_stats();
        }
    }

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out = hparams.n_embd_out();

    bool has_logits     = !cparams.embeddings || graph_has_logits;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_out*n_outputs_max  : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_out * n_batch;
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il] && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    bool extracted = false;
    if (cparams.embeddings_layer_inp_dev) {
        return extracted;
    }
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd_nextn.data[i0*n_embd_out + k], embd_nextn.data[i1*n_embd_out + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_out; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_out + k], embd_nextn.data[j*n_embd_out + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes() const {
    // A generic precision-tail oracle can add compact-current staging, two
    // indexed gathers, body/tail score branches, and ordered tail writes per
    // attention layer. Keep this feature-only graph allowance independent of
    // the upstream base heuristic. Upstream's post-v0.4.3 attention graph adds
    // more per-layer staging nodes; 64 nodes per layer no longer contains the
    // complete compact route exercised by state restore.
    const uint32_t tail_nodes = (cparams.kv_tail_tokens > 0 || cparams.kv_tail_tokens_swa > 0) ?
            96u*model.hparams.n_layer_all : 0;

    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }

    // the MoE cache adds a lookup to each MoE layer, and a second expert path with a CPU share (up to ~16 tensors per layer),
    // which the per-tensor estimates above do not cover for models with few tensors per layer
    if (cparams.moe_cache_size > 0) {
        res += 32u*model.hparams.n_layer_all;
    }

    res += tail_nodes;
    // a quantized KV cache may rotate Q and K (K cache) and V and the attention output (V cache) of each layer,
    // 3 nodes per rotation plus the rotation matrices, which the per-tensor estimate above does not cover for
    // models with few tensors per layer (e.g. fused QKV)
    if (cparams.kv_quantized) {
        res += 16u*model.hparams.n_layer_all;
    }

    // every sampler builds n_outputs_max_per_seq chains, see llm_graph_context::build_sampling
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llm_graph_result * llama_context::get_gf_res_prev() {
    return gf_res_prev[n_outputs > 0].get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    for (auto & res : gf_res_prev) {
        res->reset();
    }
    gf_res_prev_active = nullptr;

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    auto * gf = model.build_graph(gparams);

    // check the graph before scheduling: cross-backend copies break the producer chain that the check follows
    if (!hadamard_verified && gf && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, model.hdmd.rot, model.hdmd.inv, moe_cache.get());
        hadamard_verified = true;
    }

    this->n_input_tensors = llama_graph_n_input_tensors(gf);
    this->n_outputs = save_n_outputs;

    // let devices preprocess the graph (e.g. remote devices prefetch supports_op results)
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto * graph_preprocess_fn = reg ? (ggml_backend_dev_graph_preprocess_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_graph_preprocess") : nullptr;
        if (graph_preprocess_fn) {
            graph_preprocess_fn(dev, gf);
        }
    }

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        return nullptr;
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    return {
        /*.model       =*/ &model,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched.get(),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.moe_cache   =*/ moe_cache.get(),
        /*.sinq_scales =*/ model.sinq_scales.empty() ? nullptr : &model.sinq_scales,
        /*.layer_inp_dev =*/ layer_inp_dev,
        /*.layer_inp_src =*/ supports_embd_row() ? cparams.ctx_other->get_layer_inp_dev() : nullptr,
        /*.h_nextn_dev   =*/ cparams.embeddings_nextn_dev ? h_nextn_dev : nullptr,
        /*.h_nextn_src   =*/ supports_state_row() ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr,
        /*.w_scales    =*/ &model.w_scales,
        /*.lw_il0      =*/ lw.il0,
        /*.lw_il1      =*/ lw.il1,
        /*.lw_resid    =*/ (lw.il0 != 0 || lw.il1 >= 0) ? lw.resid : nullptr,
        /*.lw_weights  =*/ (lw.slot >= 0 && !lw.weights[lw.slot].empty()) ? &lw.weights[lw.slot] : nullptr,
        /*.lw_i0       =*/ lw.i0,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
    };
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    auto * lctx = static_cast<llama_context *>(user_data);

    if (graph_size_changed) {
        lctx->n_reallocs_diff++;
    } else {
        lctx->n_reallocs_same++;
    }

    LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    beehive_nvtx_scope nvtx_gc("graph_compute");
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    decltype(ggml_threadpool_pause) * pause_fn = nullptr;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
        pause_fn = (decltype(ggml_threadpool_pause) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_pause");
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    copy_experts.reset();

    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // stop polling while the other backends wrap up
    if (tp != nullptr && pause_fn != nullptr && ggml_backend_sched_get_n_splits(sched.get()) > 1) {
        pause_fn(tp);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    const bool expert_trace = beehive_expert_trace_enabled();
    int64_t tr_ids_sync_us       = 0;
    int64_t tr_h2d_stage_us      = 0;
    size_t  tr_h2d_bytes         = 0;
    int64_t tr_moe_cache_copy_us = 0;

    struct expert_trace_call_flush {
        const llama_context * ctx;
        bool      enabled;
        int64_t & ids_sync_us;
        int64_t & h2d_stage_us;
        size_t  & h2d_bytes;
        int64_t & moe_cache_copy_us;
        ~expert_trace_call_flush() {
            if (enabled) {
                beehive_expert_trace_record(ctx, 1, ids_sync_us, h2d_stage_us, h2d_bytes, moe_cache_copy_us);
            }
        }
    } tr_flush { lctx, expert_trace, tr_ids_sync_us, tr_h2d_stage_us, tr_h2d_bytes, tr_moe_cache_copy_us };

    // the slot maps of the MoE cache
    if (lctx->moe_cache) {
        beehive_nvtx_scope nvtx_mc("moe_cache_copy");
        const int64_t t0 = expert_trace ? ggml_time_us() : 0;
        const bool handled = lctx->moe_cache->copy(backend, src, dst, graph);
        if (expert_trace) {
            tr_moe_cache_copy_us += ggml_time_us() - t0;
        }
        if (handled) {
            return true;
        }
    }

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered
    const ggml_tensor * node = ggml_graph_n_nodes(graph) > 0 ? ggml_graph_node(graph, 0) : nullptr;
    const bool is_mul_mat_id_copy = (node != nullptr && node->op == GGML_OP_MUL_MAT_ID && node->src[0] == dst);

    if (src->buffer != nullptr &&
        std::strcmp(ggml_backend_buffer_name(src->buffer), "CPU_REPACK") == 0) {
        if (is_mul_mat_id_copy || src->ne[2] > 1) {
            // Fail closed if a host MoE expert tensor was forced into CPU_REPACK:
            // CPU_REPACK stores interleaved CPU blocks, not canonical GGUF bytes,
            // and cannot be sliced or uploaded directly to GPU buffers.
            GGML_ABORT("%s: cannot selectively upload CPU_REPACK tensor '%s' as canonical GGUF bytes",
                       __func__, src->name);
        }
        // For non-MoE 2D host weights in CPU_REPACK offloaded to GPU (op_offload=true),
        // ggml_backend_tensor_copy would copy raw repacked bytes directly because
        // CPU_REPACK reports is_host=true. Unpack canonical GGUF bytes via get_tensor
        // (which also fails closed for layouts without a to_native inverse) and upload.
        const size_t nbytes = ggml_nbytes(src);
        std::vector<uint8_t> canonical(nbytes);
        ggml_backend_tensor_get(src, canonical.data(), 0, nbytes);
        ggml_backend_tensor_set(dst, canonical.data(), 0, nbytes);
        return true;
    }

    if (!is_mul_mat_id_copy) {
        return false;
    }

    // Later loop passes can select different experts from the same device copy.
    // TODO: copy only the experts needed by each pass (see #32807 and #32809).
    if (lctx->model.arch == LLM_ARCH_INKLING2_LOOP) {
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    auto & bstate = st.backend_states[backend];
    if (!bstate.probed) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        ggml_backend_dev_props props{};
        if (dev != nullptr) {
            ggml_backend_dev_get_props(dev, &props);
            if (props.caps.host_buffer) {
                bstate.host_buft = ggml_backend_dev_host_buffer_type(dev);
            }
            if (props.caps.events) {
                bstate.ids_event.reset(ggml_backend_event_new(dev));
                for (size_t s = 0; s < copy_experts_backend_state::kRingSlots; ++s) {
                    bstate.stage_events[s].reset(ggml_backend_event_new(dev));
                }
            }
        }
        bstate.probed = true;
    }

    auto stage_h2d_copy = [&](size_t offset, size_t size) {
        if (size == 0) {
            return;
        }
        beehive_nvtx_scope nvtx_h2d("h2d_stage_copy");
        const int64_t t_h2d_0 = expert_trace ? ggml_time_us() : 0;
        if (bstate.host_buft == nullptr ||
                (src->buffer != nullptr && ggml_backend_buffer_get_type(src->buffer) == bstate.host_buft)) {
            ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
            if (expert_trace) {
                tr_h2d_stage_us += ggml_time_us() - t_h2d_0;
                tr_h2d_bytes    += size;
            }
            return;
        }
        if (bstate.stage_ptr == nullptr) {
            const size_t total_stage = copy_experts_backend_state::kRingSlots * copy_experts_backend_state::kChunkBytes;
            bstate.stage_buf.reset(ggml_backend_buft_alloc_buffer(bstate.host_buft, total_stage));
            if (bstate.stage_buf) {
                bstate.stage_ptr = (uint8_t *) ggml_backend_buffer_get_base(bstate.stage_buf.get());
                bstate.stage_cap = total_stage;
            }
        }
        if (bstate.stage_ptr == nullptr) {
            ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
            if (expert_trace) {
                tr_h2d_stage_us += ggml_time_us() - t_h2d_0;
                tr_h2d_bytes    += size;
            }
            return;
        }

        size_t pos = 0;
        while (pos < size) {
            const size_t chunk = std::min(size - pos, copy_experts_backend_state::kChunkBytes);
            const size_t slot  = bstate.ring_cursor;
            bstate.ring_cursor = (slot + 1) % copy_experts_backend_state::kRingSlots;
            if (bstate.stage_recorded[slot] && bstate.stage_events[slot]) {
                ggml_backend_event_synchronize(bstate.stage_events[slot].get());
                bstate.stage_recorded[slot] = false;
            }
            uint8_t * slot_ptr = bstate.stage_ptr + slot * copy_experts_backend_state::kChunkBytes;
            std::memcpy(slot_ptr, (const uint8_t *) src->data + offset + pos, chunk);
            ggml_backend_tensor_set_async(backend, dst, slot_ptr, offset + pos, chunk);
            if (bstate.stage_events[slot]) {
                ggml_backend_event_record(bstate.stage_events[slot].get(), backend);
                bstate.stage_recorded[slot] = true;
            } else {
                ggml_backend_synchronize(backend);
            }
            pos += chunk;
        }
        if (expert_trace) {
            tr_h2d_stage_us += ggml_time_us() - t_h2d_0;
            tr_h2d_bytes    += size;
        }
    };

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        beehive_nvtx_scope nvtx_ids("router_sync_ids");
        const int64_t t_ids_0 = expert_trace ? ggml_time_us() : 0;
        const size_t row_bytes = (size_t) ids->ne[0] * sizeof(int32_t);
        const bool   packed_2d =
            ids->nb[0] == sizeof(int32_t) &&
            (ids->ne[1] <= 1 || ids->nb[1] >= row_bytes) &&
            ids->ne[2] == 1 && ids->ne[3] == 1;
        const size_t active_count = (size_t) ids->ne[0] * (size_t) ids->ne[1];
        const size_t ids_bytes    = packed_2d ? active_count * sizeof(int32_t) : ggml_nbytes(ids);
        const size_t ids_count    = ids_bytes / sizeof(int32_t);
        int32_t * ids_ptr = nullptr;
        if (bstate.host_buft != nullptr) {
            if (ids_count > bstate.ids_host_cap) {
                const size_t new_cap = std::max<size_t>(ids_count, std::max<size_t>(4096u, bstate.ids_host_cap * 2));
                ggml_backend_buffer_ptr new_buf(ggml_backend_buft_alloc_buffer(bstate.host_buft, new_cap * sizeof(int32_t)));
                if (new_buf) {
                    bstate.ids_host_buf = std::move(new_buf);
                    bstate.ids_host     = (int32_t *) ggml_backend_buffer_get_base(bstate.ids_host_buf.get());
                    bstate.ids_host_cap = new_cap;
                }
            }
            ids_ptr = bstate.ids_host;
        }
        if (ids_ptr == nullptr) {
            st.ids_data.resize(ids_count);
            ids_ptr = st.ids_data.data();
        }

        if (packed_2d && ids->ne[1] > 1 && ids->nb[1] > row_bytes) {
            ggml_backend_tensor_get_2d_async(backend, ids, ids_ptr, 0, row_bytes, (size_t) ids->ne[1], ids->nb[1], row_bytes);
        } else {
            ggml_backend_tensor_get_async(backend, ids, ids_ptr, 0, ids_bytes);
        }
        if (bstate.ids_event) {
            ggml_backend_event_record(bstate.ids_event.get(), backend);
            ggml_backend_event_synchronize(bstate.ids_event.get());
        } else {
            ggml_backend_synchronize(backend);
        }

        st.used.assign(n_expert, false);
        if (packed_2d) {
            for (size_t idx = 0; idx < active_count; ++idx) {
                const int32_t id = ids_ptr[idx];
                GGML_ASSERT(id >= 0 && id < n_expert);
                st.used[id] = true;
            }
        } else {
            for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
                for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                    const int32_t id = ids_ptr[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                    GGML_ASSERT(id >= 0 && id < n_expert);
                    st.used[id] = true;
                }
            }
        }

        st.ids = ids;
        if (expert_trace) {
            tr_ids_sync_us += ggml_time_us() - t_ids_0;
        }
    }

    // group consecutive experts and copy them together
    for (int64_t first = 0; first < n_expert; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && st.used[last + 1]) {
            last++;
        }

        // the experts in the MoE cache are copied from device memory, the others are uploaded via persistent pinned staging
        int64_t next = first;
        for (int64_t e = first; e <= last && lctx->moe_cache; ) {
            int64_t n = 0;
            {
                beehive_nvtx_scope nvtx_ce("moe_cache_copy");
                const int64_t t_ce_0 = expert_trace ? ggml_time_us() : 0;
                n = lctx->moe_cache->copy_experts(backend, src, dst, e, last);
                if (expert_trace) {
                    tr_moe_cache_copy_us += ggml_time_us() - t_ce_0;
                }
            }
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e) {
                stage_h2d_copy(next * expert_size, (e - next) * expert_size);
            }
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        if (next <= last) {
            const size_t offset = next * expert_size;
            const size_t size   = (last + 1 - next) * expert_size + padding;
            stage_h2d_copy(offset, size);
        } else if (padding > 0) {
            stage_h2d_copy((last + 1) * expert_size, padding);
        }

        first = last + 1;
    }

    return true;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // DFlash2 requires a global vocabulary top-k. Tensor-parallel output
        // logits are vocabulary-axis split, so gather them through the CPU
        // scheduler boundary before selecting candidates.
        if (backend_cpu != nullptr && strcmp(name, "dflash2_logits_global") == 0) {
            ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend_cpu);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > (uint32_t) model.n_layer_offload();
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        cancel();
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        rinfos.push_back({tensor, ptr, {}, size, offset, false});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void stage_tensor_set(ggml_tensor * tensor, const void * src, size_t offset, size_t size) override {
        read_info info { tensor, nullptr, {}, size, offset, false };
        info.owned.resize(size);
        memcpy(info.owned.data(), src, size);
        rinfos.push_back(std::move(info));
    }

    void stage_tensor_clear(ggml_tensor * tensor, size_t offset, size_t size) override {
        rinfos.push_back({ tensor, nullptr, {}, size, offset, true });
    }

    void on_commit(std::function<void()> callback) override {
        callbacks.push_back(std::move(callback));
    }

    void commit() override {
        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets, sizes, data_offsets;
        const auto flush = [&] {
            if (!tensors.empty()) {
                ggml_backend_tensor_set_n(tensors.data(), base_ptr, offsets.data(), sizes.data(),
                        data_offsets.data(), tensors.size());
                tensors.clear();
                offsets.clear();
                sizes.clear();
                data_offsets.clear();
            }
        };
        for (const auto & rinfo : rinfos) {
            if (!rinfo.clear && rinfo.owned.empty()) {
                tensors.push_back(rinfo.tensor);
                offsets.push_back(rinfo.offset);
                sizes.push_back(rinfo.size);
                data_offsets.push_back(size_t(rinfo.ptr - base_ptr));
            } else {
                // Preserve staging order around owned payloads and clears.
                flush();
                if (rinfo.clear) {
                    ggml_backend_tensor_memset(rinfo.tensor, 0, rinfo.offset, rinfo.size);
                } else {
                    ggml_backend_tensor_set(rinfo.tensor, rinfo.owned.data(), rinfo.offset, rinfo.size);
                }
            }
        }
        flush();
        for (auto & callback : callbacks) {
            callback();
        }
        cancel();
    }

    void cancel() override {
        rinfos.clear();
        callbacks.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    const uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        std::vector<uint8_t> owned;
        size_t size;
        size_t offset;
        bool clear;
    };
    std::vector<read_info> rinfos;
    std::vector<std::function<void()>> callbacks;
};

bool llama_context::grow_dflash_swa() {
    if (model.arch != LLM_ARCH_DFLASH) {
        return false;
    }
    auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(memory.get());
    if (!iswa) {
        return false;
    }
    synchronize();
    ggml_backend_sched_reset(sched.get());
    for (auto & res : gf_res_prev) {
        if (res) {
            res->reset();
        }
    }
    gf_res_prev_active = nullptr;
    try {
        return iswa->grow_swa([](llama_memory_i & source, llama_memory_i & destination) {
            llama_io_write_dummy sizing(false);
            source.state_write(sizing, -1, 0);
            std::vector<uint8_t> state(sizing.n_bytes());
            {
                llama_io_write_host writer(state.data(), state.size());
                source.state_write(writer, -1, 0);
                if (writer.n_bytes() != state.size()) {
                    throw std::runtime_error("DFlash SWA growth state size changed");
                }
            }
            llama_io_read_host reader(state.data(), state.size());
            destination.state_read(reader, -1, 0);
            if (reader.n_bytes() != state.size()) {
                throw std::runtime_error("DFlash SWA growth state was not fully consumed");
            }
            reader.commit();
        });
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: could not grow DFlash SWA cache: %s\n", __func__, err.what());
        return false;
    }
}

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    ~llama_io_read_file() {
        cancel();
    }

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        read_info info { tensor, {}, size, offset, false };
        info.data.resize(size);
        read(info.data.data(), size);
        rinfos.push_back(std::move(info));
    }

    void stage_tensor_set(ggml_tensor * tensor, const void * src, size_t offset, size_t size) override {
        read_info info { tensor, {}, size, offset, false };
        info.data.resize(size);
        memcpy(info.data.data(), src, size);
        rinfos.push_back(std::move(info));
    }

    void stage_tensor_clear(ggml_tensor * tensor, size_t offset, size_t size) override {
        rinfos.push_back({ tensor, {}, size, offset, true });
    }

    void on_commit(std::function<void()> callback) override {
        callbacks.push_back(std::move(callback));
    }

    void commit() override {
        for (const auto & rinfo : rinfos) {
            if (rinfo.clear) {
                ggml_backend_tensor_memset(rinfo.tensor, 0, rinfo.offset, rinfo.size);
            } else {
                ggml_backend_tensor_set(rinfo.tensor, rinfo.data.data(), rinfo.offset, rinfo.size);
            }
        }
        for (auto & callback : callbacks) {
            callback();
        }
        cancel();
    }

    void cancel() override {
        rinfos.clear();
        callbacks.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        std::vector<uint8_t> data;
        size_t size;
        size_t offset;
        bool clear;
    };
    std::vector<read_info> rinfos;
    std::vector<std::function<void()>> callbacks;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            GGML_ASSERT(winfo.size % ggml_type_size(winfo.tensor->type) == 0);
            const int64_t n = (winfo.size/ggml_type_size(winfo.tensor->type))*ggml_blck_size(winfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            std::vector<const ggml_tensor *> srcs(mbuf_cur.org.begin(), mbuf_cur.org.end());
            std::vector<ggml_tensor *> dsts(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
            ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.org.size());
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        cancel();
    }

    void commit() override {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            GGML_ASSERT(rinfo.size % ggml_type_size(rinfo.tensor->type) == 0);
            const int64_t n = (rinfo.size/ggml_type_size(rinfo.tensor->type))*ggml_blck_size(rinfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    std::vector<const ggml_tensor *> srcs(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                    std::vector<ggml_tensor *> dsts(mbuf.org.begin(), mbuf.org.end());
                    ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.cpy.size());
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            std::vector<const ggml_tensor *> chunk_srcs;
            std::vector<ggml_tensor *> chunk_dsts;
            chunk_srcs.reserve(mbuf_cur.cpy.size() + mbuf.org.size());
            chunk_dsts.reserve(mbuf_cur.cpy.size() + mbuf.org.size());

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                GGML_ASSERT(n_copy % ggml_type_size(src_t->type) == 0);
                const int64_t n_el = n_copy / ggml_type_size(src_t->type) * ggml_blck_size(src_t->type);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                chunk_srcs.push_back(src_v);
                chunk_dsts.push_back(dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_backend_tensor_copy_n(chunk_srcs.data(), chunk_dsts.data(), chunk_srcs.size());

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);

        for (const auto & operation : host_operations) {
            if (operation.clear) {
                ggml_backend_tensor_memset(operation.tensor, 0, operation.offset, operation.size);
            } else {
                ggml_backend_tensor_set(operation.tensor, operation.data.data(), operation.offset, operation.size);
            }
        }
        for (auto & callback : callbacks) {
            callback();
        }
        cancel();
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void stage_tensor_set(ggml_tensor * tensor, const void * src, size_t offset, size_t size) override {
        host_operation operation { tensor, {}, size, offset, false };
        operation.data.resize(size);
        memcpy(operation.data.data(), src, size);
        host_operations.push_back(std::move(operation));
    }

    void stage_tensor_clear(ggml_tensor * tensor, size_t offset, size_t size) override {
        host_operations.push_back({ tensor, {}, size, offset, true });
    }

    void on_commit(std::function<void()> callback) override {
        callbacks.push_back(std::move(callback));
    }

    void cancel() override {
        rinfos.clear();
        host_operations.clear();
        callbacks.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    struct host_operation {
        ggml_tensor * tensor;
        std::vector<uint8_t> data;
        size_t size;
        size_t offset;
        bool clear;
    };
    std::vector<host_operation> host_operations;
    std::vector<std::function<void()>> callbacks;

    const llama_memory_buffers & mbufs;
};

struct llama_state_seq_restore_plan {
    std::unique_ptr<llama_file> file;
    std::unique_ptr<llama_io_read_i> io;
    size_t bytes = 0;
};

size_t llama_context::state_get_size(llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        return state_write_data(io, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        LLAMA_LOG_ERROR("%s: on-device full-context state is not supported\n", __func__);
        return 0;
    }
    if (llama_memory_status_is_fail(memory_update(false))) {
        return 0;
    }
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        LLAMA_LOG_ERROR("%s: on-device full-context state is not supported\n", __func__);
        return 0;
    }
    GGML_UNUSED(flags);
    llama_io_read_host io(src, size);
    try {
        const size_t nread = state_read_data(io);
        io.commit();
        return nread;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    // A context without sequence memory (e.g. diffusion architectures) still
    // exposes upstream's valid header-only sequence state; the shared-stream
    // guard only applies when a memory to share exists.
    if (seq_id < 0 || uint32_t(seq_id) >= cparams.n_seq_max || (memory && !memory->state_seq_can_save(seq_id, flags))) {
        static std::atomic_flag warned = ATOMIC_FLAG_INIT;
        if (!warned.test_and_set()) {
            LLAMA_LOG_WARN("%s: sequence %d cannot be saved while its physical KV stream is shared\n", __func__, seq_id);
        }
        return 0;
    }
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    if (seq_id < 0 || uint32_t(seq_id) >= cparams.n_seq_max || (memory && !memory->state_seq_can_save(seq_id, flags))) {
        static std::atomic_flag warned = ATOMIC_FLAG_INIT;
        if (!warned.test_and_set()) {
            LLAMA_LOG_WARN("%s: sequence %d cannot be saved while its physical KV stream is shared\n", __func__, seq_id);
        }
        return 0;
    }
    if (llama_memory_status_is_fail(memory_update(false))) {
        return 0;
    }
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    if (seq_id < 0 || uint32_t(seq_id) >= cparams.n_seq_max || (memory && !memory->state_seq_can_restore(seq_id, flags))) {
        static std::atomic_flag warned = ATOMIC_FLAG_INIT;
        if (!warned.test_and_set()) {
            LLAMA_LOG_WARN("%s: sequence %d cannot be restored while its physical KV stream is shared\n", __func__, seq_id);
        }
        return 0;
    }
    try {
        std::unique_ptr<llama_io_read_i> io;
        if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
            // Read the host header first to select the matching device storage.
            llama_io_read_host header(src, size);
            uint32_t magic_read;
            header.read(&magic_read, sizeof(magic_read));
            if (io_magic != magic_read) {
                throw std::runtime_error("wrong sequence state magic");
            }

            llama_seq_id seq_id_read;
            header.read(&seq_id_read, sizeof(seq_id_read));
            const auto it = mem_storage.find(seq_id_read);
            if (it == mem_storage.end()) {
                throw std::runtime_error(format("no device state stored for seq_id %d", seq_id_read));
            }
            io = std::make_unique<llama_io_read_device>(src, size, it->second);
        } else {
            io = std::make_unique<llama_io_read_host>(src, size);
        }

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        const size_t nread = state_seq_read_data(*io, seq_id, flags);
        io->commit();
        return nread;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        return 0;
    }
}

llama_state_seq_restore_plan * llama_context::state_seq_prepare_data(
        llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    if (src == nullptr || size == 0 ||
            (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) != 0 ||
            seq_id < 0 || uint32_t(seq_id) >= cparams.n_seq_max ||
            !memory || !memory->state_seq_can_restore(seq_id, flags)) {
        return nullptr;
    }

    try {
        auto plan = std::make_unique<llama_state_seq_restore_plan>();
        plan->io = std::make_unique<llama_io_read_host>(src, size);

        uint32_t magic_read;
        plan->io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        plan->io->read(&seq_id_read, sizeof(seq_id_read));
        GGML_UNUSED(seq_id_read);

        plan->bytes = state_seq_read_data(*plan->io, seq_id, flags);
        if (plan->bytes != size) {
            throw std::runtime_error("sequence state contains trailing or missing bytes");
        }
        return plan.release();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error preparing state: %s\n", __func__, err.what());
        return nullptr;
    }
}

llama_state_seq_restore_plan * llama_context::state_seq_prepare_file(
        llama_seq_id seq_id, const char * filepath, llama_token * tokens_out,
        size_t n_token_capacity, size_t * n_token_count_out, size_t * n_bytes_out) {
    if (!filepath || !tokens_out || !n_token_count_out || !n_bytes_out ||
            seq_id < 0 || uint32_t(seq_id) >= cparams.n_seq_max ||
            (memory && !memory->state_seq_can_restore(seq_id, 0))) {
        return nullptr;
    }
    try {
        auto plan = std::make_unique<llama_state_seq_restore_plan>();
        plan->file = std::make_unique<llama_file>(filepath, "rb");
        auto & file = *plan->file;
        const uint32_t magic = file.read_u32();
        const uint32_t version = file.read_u32();
        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            throw std::runtime_error("unknown sequence state file version");
        }
        const uint32_t count = file.read_u32();
        if (count > n_token_capacity || count > (file.size() - file.tell()) / sizeof(llama_token)) {
            throw std::runtime_error("sequence state token count exceeds capacity or file size");
        }
        std::vector<llama_token> tokens(count);
        file.read_raw(tokens.data(), sizeof(llama_token) * count);
        plan->io = std::make_unique<llama_io_read_file>(&file);
        if (!state_seq_read_data(*plan->io, seq_id, 0)) {
            throw std::runtime_error("unable to prepare sequence state file");
        }
        plan->bytes = file.tell();
        std::copy(tokens.begin(), tokens.end(), tokens_out);
        *n_token_count_out = count;
        *n_bytes_out = plan->bytes;
        return plan.release();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error preparing state file: %s\n", __func__, err.what());
        return nullptr;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
        io.commit();
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    if (llama_memory_status_is_fail(memory_update(false))) {
        return false;
    }
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
        io.commit();
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    if (llama_memory_status_is_fail(memory_update(false))) {
        return 0;
    }
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io, llama_state_seq_flags flags) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io, -1, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.no_alloc()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i] +
                    backend_kvarn_workspace_y_size[i] +
                    backend_kvarn_workspace_split_k_size[i];
        }
    } else {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend) +
                    backend_kvarn_workspace_y_size[i] +
                    backend_kvarn_workspace_split_k_size[i];
        }
    }
    if (lw.ready) {
        if (lw.buf_resid) {
            ret[ggml_backend_buffer_get_type(lw.buf_resid.get())].compute += ggml_backend_buffer_get_size(lw.buf_resid.get());
        }
        for (int s = 0; s < 2; ++s) {
            if (lw.buf_slot[s]) {
                ret[ggml_backend_buffer_get_type(lw.buf_slot[s].get())].compute += ggml_backend_buffer_get_size(lw.buf_slot[s].get());
            }
        }
    }
    return ret;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch_ext                & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.clear();
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            const int32_t   idx = batch.add_token(0);
            const llama_pos pos = pos_ctx + pos_batch;
            if (idx < 0 || !batch.set_token_id(idx, tokens[pos_ctx + pos_batch])) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
            batch.set_token_pos(idx, &pos);
            batch.set_output(idx, true);
        }

        if (!balloc->init(batch, model.vocab, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = get_gf_res_prev();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_prev_active = nullptr;
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    llama_batch_ext batch(this);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ llama_cpu_default_n_threads_impl(),
        /*.n_threads_batch             =*/ llama_cpu_default_n_threads_impl(),
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.kvarn                       =*/ llama_kvarn_default_params(),
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
        /*.kv_tail_tokens              =*/ 0,
        /*.kv_tail_type                =*/ GGML_TYPE_COUNT,
        /*.kv_tail_config              =*/ nullptr,
        /*.kv_tail_request             =*/ nullptr,
        /*.kv_resident                 =*/ 0,
        /*.moe_cache_elastic           =*/ -1,
        /*.vram_headroom_mib           =*/ 0,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.kvarn.type != LLAMA_KVARN_TYPE_DISABLED) {
        const llama_kvarn_context_route route = llama_kvarn_context_route_for({
            params.ctx_type,
            model->arch,
            params.ctx_other != nullptr,
            model->dspark_markov_w1 != nullptr,
            model->hparams.dflash_selector_top_k > 0,
        });
        if (route != LLAMA_KVARN_CONTEXT_ROUTE_OWNED) {
            const std::string reason = route == LLAMA_KVARN_CONTEXT_ROUTE_SHARED_TARGET
                ? "this MTP topology shares target K/V and has no independent draft KV representation; "
                  "configure target --cache-type-k/v kvarn* instead"
                : format("context type %d for architecture %s is not an audited draft-owned KVarN route; "
                         "choose an ordinary draft cache type",
                         int(params.ctx_type), llm_arch_name(model->arch));
            if (params.kvarn.fail_if_unsupported) {
                LLAMA_LOG_ERROR("%s: cannot enable %s: %s\n",
                        __func__, llama_kvarn_type_name(params.kvarn.type), reason.c_str());
                return nullptr;
            }
            LLAMA_LOG_WARN("%s: cannot enable %s: %s; falling back to the normal KV cache\n",
                    __func__, llama_kvarn_type_name(params.kvarn.type), reason.c_str());
            params.kvarn = llama_kvarn_default_params();
        } else {
            const uint32_t layer_begin = params.ctx_type == LLAMA_CONTEXT_TYPE_MTP
                ? model->hparams.n_layer()
                : 0;
            const uint32_t layer_end = params.ctx_type == LLAMA_CONTEXT_TYPE_MTP
                ? model->hparams.n_layer_all
                : model->hparams.n_layer();
            uint32_t cached_layer_count = 0;
            bool head_dims_supported = true;
            bool backend_ops_supported = true;
            for (uint32_t il = layer_begin; il < layer_end; ++il) {
                if (!model->hparams.has_kv(il) || model->hparams.is_recr(il)) {
                    continue;
                }

                ++cached_layer_count;
                head_dims_supported = head_dims_supported &&
                    llama_kvarn_head_dim_supported(model->hparams.n_embd_head_k(il)) &&
                    llama_kvarn_head_dim_supported(model->hparams.n_embd_head_v(il));

                auto * kvarn_dev = params.offload_kqv ? model->dev_layer(il) : nullptr;
                backend_ops_supported = backend_ops_supported &&
                    llama_kvarn_backend_supports_ops(kvarn_dev, model->hparams.n_embd_head_k(il)) &&
                    llama_kvarn_backend_supports_ops(kvarn_dev, model->hparams.n_embd_head_v(il));
            }

            const bool causal_attn =
                params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED
                    ? model->hparams.causal_attn
                    : params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
            const bool owned_dflash =
                model->arch == LLM_ARCH_DFLASH &&
                route == LLAMA_KVARN_CONTEXT_ROUTE_OWNED;
            const bool attention_supported =
                (causal_attn || owned_dflash) &&
                cached_layer_count > 0 &&
                !model->hparams.is_mla() &&
                !llm_arch_is_recurrent(model->arch) &&
                model->arch != LLM_ARCH_DEEPSEEK32;
            const llama_kvarn_runtime_requirements requirements = {
                /*.attention_supported      =*/ attention_supported,
                /*.head_dims_supported      =*/ head_dims_supported,
                /*.backend_ops_supported    =*/ backend_ops_supported,
                /*.n_seq_max                =*/ std::max(1u, params.n_seq_max),
                /*.kv_unified               =*/ params.kv_unified,
            };

            if (const char * reason = llama_kvarn_validate_runtime(params.kvarn, requirements)) {
                if (params.kvarn.fail_if_unsupported) {
                    LLAMA_LOG_ERROR("%s: cannot enable %s: %s\n",
                            __func__, llama_kvarn_type_name(params.kvarn.type), reason);
                    return nullptr;
                }

                LLAMA_LOG_WARN("%s: cannot enable %s: %s; falling back to the normal KV cache\n",
                        __func__, llama_kvarn_type_name(params.kvarn.type), reason);
                params.kvarn = llama_kvarn_default_params();
            } else {
                if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
                    LLAMA_LOG_WARN("%s: KVarN requires Flash Attention; enabling it\n", __func__);
                    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                }

                const char * context_label = params.ctx_type == LLAMA_CONTEXT_TYPE_MTP
                    ? "draft MTP"
                    : owned_dflash ? "draft DFlash" : "target";
                LLAMA_LOG_INFO("%s: enabling structured KVarN cache type %s for %s layers [%u, %u)\n",
                        __func__, llama_kvarn_type_name(params.kvarn.type),
                        context_label, layer_begin, layer_end);
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    const bool fp8_cache = params.type_k == GGML_TYPE_F8_E4M3 || params.type_v == GGML_TYPE_F8_E4M3;
    // Direct cache consumers do not use the shared attention scaling helpers.
    if (fp8_cache && (model->hparams.is_mla() ||
            model->arch == LLM_ARCH_DEEPSEEK32 ||
            model->arch == LLM_ARCH_DEEPSEEK4 ||
            model->arch == LLM_ARCH_DEEPSEEK41 ||
            model->arch == LLM_ARCH_GLM_DSA ||
            model->arch == LLM_ARCH_GLM5_NEXT ||
            model->arch == LLM_ARCH_DOTS3NOTE ||
            model->arch == LLM_ARCH_MISTRAL_LARGE4 ||
            model->arch == LLM_ARCH_HY_V4 ||
            model->arch == LLM_ARCH_MINIMAX_M3 ||
            model->arch == LLM_ARCH_DFLASH)) {
        LLAMA_LOG_ERROR("%s: FP8 cache is not supported for architecture '%s'\n", __func__, llm_arch_name(model->arch));
        return nullptr;
    }

    if (fp8_cache) {
        for (uint32_t il = 0; il < model->hparams.n_layer_all; ++il) {
            if (!model->hparams.has_kv(il)) {
                continue;
            }

            for (ggml_tensor * scale : { model->layers[il].k_cache_s, model->layers[il].v_cache_s }) {
                if (!scale || !scale->data) {
                    continue;
                }

                float value;
                ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
                if (!std::isfinite(value) || value == 0.0f) {
                    LLAMA_LOG_ERROR("%s: FP8 cache scale '%s' must be finite and nonzero\n", __func__, ggml_get_name(scale));
                    return nullptr;
                }
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

void llama_context::set_sparse_vocab_mask(const uint32_t * mask, size_t n_words, uint32_t allowed_count) {
    if (!mask || n_words == 0 || allowed_count == 0) {
        sparse_vocab_mask.clear();
        sparse_allowed_count = 0;
        return;
    }
    const size_t expected_words = ((size_t) model.vocab.n_tokens() + 31) / 32;
    if (n_words < expected_words) {
        sparse_vocab_mask.clear();
        sparse_allowed_count = 0;
        return;
    }
    sparse_vocab_mask.assign(mask, mask + expected_words);
    sparse_allowed_count = allowed_count;
}

void llama_set_sparse_vocab_mask(llama_context * ctx, const uint32_t * mask, size_t n_words, uint32_t allowed_count) {
    ctx->set_sparse_vocab_mask(mask, n_words, allowed_count);
}

float * llama_get_embeddings_pool_span(llama_context * ctx, int32_t span) {
    ctx->synchronize();

    return ctx->get_embeddings_span(span);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

bool llama_set_embeddings_nextn_dev(llama_context * ctx, bool value) {
    return ctx->set_embeddings_nextn_dev(value);
}

bool llama_get_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, float * out) {
    return ctx->get_h_nextn_rows(row0, n_rows, out);
}

bool llama_set_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, const float * data) {
    return ctx->set_h_nextn_rows(row0, n_rows, data);
}

bool llama_set_ctx_state_src(llama_context * ctx, llama_context * ctx_src) {
    return ctx->set_ctx_state_src(ctx_src);
}

void llama_set_embeddings_layer_inp_dev(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_dev(value);
}

bool llama_supports_embd_row(const llama_context * ctx) {
    return ctx->supports_embd_row();
}

bool llama_copy_layer_input_row(llama_context * ctx, int32_t src_row, int32_t dst_row) {
    return ctx->copy_layer_input_row(src_row, dst_row);
}

int32_t llama_decode_compact_greedy(llama_context * ctx, const llama_batch_ext * batch) {
    return ctx->decode(*batch, true);
}

llama_token llama_get_compact_greedy_ith(llama_context * ctx, int32_t i) {
    // The verifier already synchronizes the target after decoding.
    return ctx->get_compact_greedy_ith(i);
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_can_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    return mem == nullptr || mem->can_seq_rm(seq_id, p0, p1);
}

llama_memory_seq_rm_capability llama_memory_get_seq_rm_capability(llama_memory_t mem) {
    if (!mem) {
        return { false, false, 0 };
    }
    const auto capability = mem->get_seq_rm_capability();
    return {
        capability.full_clear,
        capability.arbitrary_ranges,
        capability.suffix_rollback_tokens,
    };
}

bool llama_memory_seq_rm_plan(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos * planned_p0,
             llama_pos * planned_p1) {
    if (planned_p0 == nullptr || planned_p1 == nullptr) {
        return false;
    }
    if (mem == nullptr) {
        *planned_p0 = p0;
        *planned_p1 = p1;
        return true;
    }
    return mem->seq_rm_plan(seq_id, p0, p1, *planned_p0, *planned_p1);
}

bool llama_memory_state_seq_can_save(llama_memory_t mem, llama_seq_id seq_id) {
    return mem != nullptr && mem->state_seq_can_save(seq_id);
}

bool llama_memory_state_seq_can_restore(llama_memory_t mem, llama_seq_id seq_id) {
    return mem != nullptr && mem->state_seq_can_restore(seq_id);
}

bool llama_memory_state_seq_can_save_ext(
        llama_memory_t mem, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return mem != nullptr && mem->state_seq_can_save(seq_id, flags);
}

bool llama_memory_state_seq_can_restore_ext(
        llama_memory_t mem, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return mem != nullptr && mem->state_seq_can_restore(seq_id, flags);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return llama_state_get_size_ext(ctx, 0);
}

size_t llama_state_get_size_ext(llama_context * ctx, llama_state_seq_flags flags) {
    return ctx->state_get_size(flags);
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    return llama_state_get_data_ext(ctx, dst, size, 0);
}

size_t llama_state_get_data_ext(
        llama_context * ctx, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size, flags);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    return llama_state_set_data_ext(ctx, src, size, 0);
}

size_t llama_state_set_data_ext(
        llama_context * ctx, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_set_data(src, size, flags);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

llama_state_seq_restore_plan * llama_state_seq_prepare_data_ext(
        llama_context * ctx,
        const uint8_t * src,
        size_t size,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) {
    if (ctx == nullptr) {
        return nullptr;
    }

    ctx->synchronize();
    return ctx->state_seq_prepare_data(seq_id, src, size, flags);
}

llama_state_seq_restore_plan * llama_state_seq_prepare_file(
        llama_context * ctx, const char * filepath, llama_seq_id seq_id,
        llama_token * tokens_out, size_t n_token_capacity,
        size_t * n_token_count_out, size_t * n_bytes_out) {
    if (!ctx) {
        return nullptr;
    }
    ctx->synchronize();
    return ctx->state_seq_prepare_file(
            seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out, n_bytes_out);
}

size_t llama_state_seq_restore_plan_commit(llama_state_seq_restore_plan * plan) {
    if (plan == nullptr || !plan->io) {
        return 0;
    }
    plan->io->commit();
    plan->io.reset();
    return plan->bytes;
}

void llama_state_seq_restore_plan_free(llama_state_seq_restore_plan * plan) {
    delete plan;
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

llama_kv_memory_stats llama_get_kv_memory_stats(const struct llama_context * ctx) {
    llama_memory_t memory = ctx ? ctx->get_memory() : nullptr;
    return memory ? memory->kv_memory_stats() : llama_kv_memory_stats{};
}

bool llama_context_get_kv_memory_map(const struct llama_context * ctx, struct llama_kv_memory_map * out) {
    if (!ctx || !out) {
        return false;
    }
    const llama_kv_memory_stats s = ctx->get_memory()
        ? ctx->get_memory()->kv_memory_stats() : llama_kv_memory_stats{};
    out->global_resident_bytes   = s.global.resident_bytes();
    out->global_capacity_tokens  = s.global.allocated_capacity_tokens;
    out->swa_resident_bytes      = s.swa.resident_bytes();
    out->swa_capacity_tokens     = s.swa.allocated_capacity_tokens;
    out->total_resident_bytes    = s.resident_bytes();
    return true;
}

bool llama_context_get_memory_map(const struct llama_context * ctx, struct llama_memory_map * out) {
    if (!ctx || !out) {
        return false;
    }
    llama_memory_breakdown bd = ctx->memory_breakdown();
    uint64_t model = 0, compute = 0, context = 0, total = 0;
    for (const auto & [buft, mb] : bd) {
        model   += mb.model;
        compute += mb.compute;
        context += mb.context;
        total   += mb.total();
    }
    out->model_bytes   = model;
    out->compute_bytes = compute;
    out->context_bytes = context;
    out->total_bytes   = total;
    return true;
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}

int32_t llama_context::lw_group_val() const {
    if (lw.group < 0) {
        const char * env = std::getenv("LLAMA_LAYERWISE_PREFILL");
        const int val = env ? std::atoi(env) : 0;
        lw.group = val > 0 ? val : 0;
    }
    return lw.group;
}

bool llama_context::lw_is_eligible() const {
    const int32_t g = lw_group_val();
    if (g <= 0) {
        return false;
    }
    if (model.arch != LLM_ARCH_QWEN4EXP) {
        return false;
    }
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT) {
        return false;
    }
    if (cparams.embeddings || cparams.embeddings_layer_inp_dev || layer_inp_dev != nullptr || cparams.embeddings_nextn_dev) {
        return false;
    }
    if (std::find(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), true) != cparams.embeddings_layer_inp.end()) {
        return false;
    }
    if (cparams.ctx_other != nullptr || cparams.ctx_state_src != nullptr) {
        return false;
    }
    if (cparams.kvarn.type != LLAMA_KVARN_TYPE_DISABLED) {
        return false;
    }
    if (cparams.kv_tail_tokens > 0 || cparams.kv_tail_tokens_swa > 0) {
        return false;
    }
    if (!cparams.causal_attn || cparams.training || model.no_alloc()) {
        return false;
    }
    if (model.hparams.n_layer() <= (uint32_t) g) {
        return false;
    }
    return true;
}

bool llama_context::lw_compute_budget(
        size_t & resid_bytes,
        size_t & slot_bytes,
        bool   & has_gpu,
        ggml_backend_t & out_backend,
        std::vector<std::vector<ggml_tensor *>> * out_experts,
        size_t * out_max_tensors) const {
    resid_bytes = 0;
    slot_bytes  = 0;
    has_gpu     = false;
    out_backend = nullptr;
    if (out_max_tensors) {
        *out_max_tensors = 0;
    }

    for (const auto & b : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(b.get());
        if (dev) {
            const auto dt = ggml_backend_dev_type(dev);
            if (dt == GGML_BACKEND_DEVICE_TYPE_GPU || dt == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                out_backend = b.get();
                has_gpu = true;
                break;
            }
        }
    }
    if (!out_backend) {
        out_backend = backend_cpu;
        has_gpu = false;
    }
    if (!out_backend) {
        return false;
    }

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(out_backend);
    if (!buft) {
        return false;
    }

    const size_t align = std::max<size_t>(1, ggml_backend_buft_get_alignment(buft));
    const uint32_t n_layer = model.hparams.n_layer();
    const int64_t n_embd_hc = int64_t(model.hparams.n_embd) * std::max<uint32_t>(1u, model.hparams.dsv4_hc_mult);
    resid_bytes = GGML_PAD(size_t(n_embd_hc) * size_t(cparams.n_batch) * sizeof(float), align);

    if (!has_gpu) {
        if (out_experts) {
            out_experts->clear();
        }
        return true;
    }

    std::vector<std::vector<ggml_tensor *>> experts(n_layer);
    for (uint32_t il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        for (ggml_tensor * w : { layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps, layer.ffn_gate_up_exps }) {
            if (w == nullptr || w->buffer == nullptr || !ggml_backend_buffer_is_host(w->buffer)) {
                continue;
            }
            ggml_backend_buffer_type_t w_buft = ggml_backend_buffer_get_type(w->buffer);
            if (w_buft != nullptr && std::strcmp(ggml_backend_buft_name(w_buft), "CPU_REPACK") == 0) {
                continue;
            }
            experts[il].push_back(w);
        }
    }

    const int32_t g = lw_group_val();
    size_t max_tens = 0;
    for (uint32_t il0 = 0; il0 < n_layer; il0 += (uint32_t) g) {
        size_t gbytes = 0;
        size_t gtens  = 0;
        const uint32_t il1 = std::min<uint32_t>(il0 + (uint32_t) g, n_layer);
        for (uint32_t il = il0; il < il1; ++il) {
            for (const ggml_tensor * w : experts[il]) {
                gbytes += GGML_PAD(ggml_nbytes(w), align);
                gtens  += 1;
            }
        }
        slot_bytes = std::max(slot_bytes, gbytes);
        max_tens   = std::max(max_tens, gtens);
    }
    if (slot_bytes > 0) {
        slot_bytes += align;
    }
    if (out_max_tensors) {
        *out_max_tensors = max_tens;
    }
    if (out_experts) {
        *out_experts = std::move(experts);
    }
    return true;
}

size_t llama_context::lw_reserved_vram_bytes() const {
    if (lw.ready) {
        size_t bytes = lw.buf_resid ? ggml_backend_buffer_get_size(lw.buf_resid.get()) : 0;
        for (int s = 0; s < 2; ++s) {
            if (lw.buf_slot[s]) {
                bytes += ggml_backend_buffer_get_size(lw.buf_slot[s].get());
            }
        }
        return bytes;
    }
    if (!lw_is_eligible()) {
        return 0;
    }
    size_t resid_bytes = 0;
    size_t slot_bytes  = 0;
    bool   has_gpu     = false;
    ggml_backend_t b   = nullptr;
    if (!lw_compute_budget(resid_bytes, slot_bytes, has_gpu, b) || !has_gpu) {
        return 0;
    }
    return resid_bytes + 2 * slot_bytes;
}

void llama_context::lw_free() {
    if (lw.has_gpu) {
        if (lw.backend_copy) {
            ggml_backend_synchronize(lw.backend_copy.get());
        }
        if (lw.backend) {
            ggml_backend_synchronize(lw.backend);
        }
    }
    lw.weights[0].clear();
    lw.weights[1].clear();
    lw.host_experts.clear();
    lw.buf_slot[0].reset();
    lw.buf_slot[1].reset();
    lw.ctx_slot[0].reset();
    lw.ctx_slot[1].reset();
    lw.ev_done[0].reset();
    lw.ev_done[1].reset();
    lw.ev_up[0].reset();
    lw.ev_up[1].reset();
    lw.done_recorded = { false, false };
    lw.buf_resid.reset();
    lw.ctx_resid.reset();
    lw.resid = nullptr;
    lw.backend_copy.reset();
    lw.backend     = nullptr;
    lw.slot_size   = 0;
    lw.max_tensors = 0;
    lw.il0         = 0;
    lw.il1         = -1;
    lw.slot        = -1;
    lw.i0          = 0;
    lw.ready       = false;
    lw.has_gpu     = false;
}

bool llama_context::lw_init() {
    if (lw.ready) {
        return true;
    }
    if (!lw_is_eligible()) {
        return false;
    }

    beehive_nvtx_scope nvtx_lw_init("lw_init");

    size_t resid_bytes = 0;
    size_t slot_bytes  = 0;
    bool   has_gpu     = false;
    ggml_backend_t b   = nullptr;
    std::vector<std::vector<ggml_tensor *>> experts;
    size_t max_tens    = 0;
    if (!lw_compute_budget(resid_bytes, slot_bytes, has_gpu, b, &experts, &max_tens)) {
        return false;
    }

    lw.backend     = b;
    lw.has_gpu     = has_gpu;
    lw.slot_size   = slot_bytes;
    lw.max_tensors = max_tens;
    lw.host_experts = std::move(experts);

    if (lw.has_gpu && moe_cache && moe_cache->is_elastic()) {
        const size_t headroom_bytes = size_t(cparams.vram_headroom_mib) * 1024u * 1024u;
        const size_t needed = resid_bytes + 2 * slot_bytes + headroom_bytes;
        const size_t total_free = query_gpu_effective_free_sum(backend_ptrs);
        if (total_free < needed) {
            const size_t freed = moe_cache->shrink_for_prefill(needed - total_free);
            LLAMA_LOG_INFO("%s: layer-wise prefill shrunk MoE cache by %.2f MiB (free=%.2f MiB < needed=%.2f MiB)\n",
                    __func__, freed / (1024.0 * 1024.0), total_free / (1024.0 * 1024.0), needed / (1024.0 * 1024.0));
        }
    }

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(lw.backend);
    lw.ctx_resid.reset(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
    if (!lw.ctx_resid) {
        lw_free();
        lw.group = 0;
        return false;
    }
    const int64_t n_embd_hc = int64_t(model.hparams.n_embd) * std::max<uint32_t>(1u, model.hparams.dsv4_hc_mult);
    lw.resid = ggml_new_tensor_2d(lw.ctx_resid.get(), GGML_TYPE_F32, n_embd_hc, cparams.n_batch);
    ggml_set_name(lw.resid, "lw_resid");
    const size_t resid_alloc_size = ggml_backend_buft_get_alloc_size(buft, lw.resid);
    lw.buf_resid.reset(ggml_backend_buft_alloc_buffer(buft, resid_alloc_size));
    if (!lw.buf_resid) {
        LLAMA_LOG_WARN("%s: failed to allocate layer-wise residual buffer (%.2f MiB), disabling layer-wise prefill\n",
                __func__, resid_alloc_size / (1024.0 * 1024.0));
        lw_free();
        lw.group = 0;
        return false;
    }
    {
        ggml_tallocr alloc = ggml_tallocr_new(lw.buf_resid.get());
        ggml_tallocr_alloc(&alloc, lw.resid);
    }

    if (lw.has_gpu && lw.slot_size > 0) {
        ggml_backend_dev_t dev = ggml_backend_get_device(lw.backend);
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.events) {
            LLAMA_LOG_WARN("%s: backend %s lacks event support for double-buffered staging, disabling staging\n",
                    __func__, ggml_backend_dev_name(dev));
            lw.slot_size = 0;
            lw.host_experts.clear();
        } else {
            lw.backend_copy.reset(ggml_backend_dev_init(dev, nullptr));
            if (!lw.backend_copy) {
                LLAMA_LOG_WARN("%s: failed to init copy stream on %s, disabling layer-wise prefill\n",
                        __func__, ggml_backend_dev_name(dev));
                lw_free();
                lw.group = 0;
                return false;
            }
            for (int s = 0; s < 2; ++s) {
                lw.ev_up[s].reset(ggml_backend_event_new(dev));
                lw.ev_done[s].reset(ggml_backend_event_new(dev));
                lw.ctx_slot[s].reset(ggml_init({ std::max<size_t>(1, lw.max_tensors) * ggml_tensor_overhead(), nullptr, true }));
                lw.buf_slot[s].reset(ggml_backend_buft_alloc_buffer(buft, lw.slot_size));
                if (!lw.ev_up[s] || !lw.ev_done[s] || !lw.ctx_slot[s] || !lw.buf_slot[s]) {
                    LLAMA_LOG_WARN("%s: failed to allocate layer-wise staging slot %d (%.2f MiB), disabling layer-wise prefill\n",
                            __func__, s, lw.slot_size / (1024.0 * 1024.0));
                    lw_free();
                    lw.group = 0;
                    return false;
                }
            }
        }
    }

    if (auto * h_idx = dynamic_cast<llama_memory_hybrid_idx *>(memory.get())) {
        h_idx->ensure_raw_ring_for_batch(cparams.n_batch);
    }

    lw.ready = true;
    LLAMA_LOG_INFO("%s: layer-wise prefill enabled: group=%d, backend=%s, resid=%.2f MiB, staging=2x%.2f MiB\n",
            __func__, lw.group, ggml_backend_name(lw.backend),
            ggml_backend_buffer_get_size(lw.buf_resid.get()) / (1024.0 * 1024.0),
            lw.slot_size / (1024.0 * 1024.0));

    if (beehive_vram_ledger_enabled()) {
        const double r_mib = ggml_backend_buffer_get_size(lw.buf_resid.get()) / (1024.0 * 1024.0);
        const double s_mib = ((lw.buf_slot[0] ? ggml_backend_buffer_get_size(lw.buf_slot[0].get()) : 0) +
                              (lw.buf_slot[1] ? ggml_backend_buffer_get_size(lw.buf_slot[1].get()) : 0)) / (1024.0 * 1024.0);
        LLAMA_LOG_INFO("[BEEHIVE_VRAM_LEDGER] lw_resid=%.2f MiB  lw_staging=%.2f MiB  group=%d\n",
                r_mib, s_mib, lw.group);
    }

    return true;
}

bool llama_context::lw_enabled(uint32_t n_tokens) {
    if (n_tokens <= cparams.n_ubatch) {
        return false;
    }
    if (!memory || !lw_is_eligible()) {
        return false;
    }
    return lw_init();
}

void llama_context::lw_upload(int32_t pass, int32_t n_pass) {
    if (pass >= n_pass || !lw.has_gpu || lw.slot_size == 0) {
        return;
    }

    beehive_nvtx_scope nvtx_lw_up("lw_upload");
    const bool expert_trace = beehive_expert_trace_enabled();
    beehive_lw_trace_counters tr_delta{};

    const int32_t s = pass % 2;
    const int32_t il0 = pass * lw.group;
    const int32_t il1 = std::min<int32_t>((pass + 1) * lw.group, (int32_t) model.layers.size());
    ggml_backend_t bc = lw.backend_copy.get();

    if (lw.done_recorded[s]) {
        beehive_nvtx_scope nvtx_wait("lw_pass_sync");
        const int64_t t_wait_0 = expert_trace ? ggml_time_us() : 0;
        ggml_backend_event_wait(bc, lw.ev_done[s].get());
        if (expert_trace) {
            tr_delta.lw_ev_wait_us += ggml_time_us() - t_wait_0;
        }
    }

    ggml_reset(lw.ctx_slot[s].get());
    lw.weights[s].clear();
    ggml_tallocr alloc = ggml_tallocr_new(lw.buf_slot[s].get());

    for (int32_t il = il0; il < il1; ++il) {
        for (ggml_tensor * w : lw.host_experts[il]) {
            ggml_tensor * t = ggml_dup_tensor(lw.ctx_slot[s].get(), w);
            ggml_set_name(t, w->name);
            ggml_tallocr_alloc(&alloc, t);
            lw.weights[s][w] = t;

            const int64_t n_expert = w->ne[2];
            const size_t  expert_size = w->nb[2];
            int64_t next = 0;
            for (int64_t e = 0; e < n_expert; ) {
                int64_t n = 0;
                if (moe_cache) {
                    beehive_nvtx_scope nvtx_d2d("lw_d2d_cache_copy");
                    size_t admitted_n   = 0;
                    size_t admitted_h2d = 0;
                    const int64_t t_d2d_0 = expert_trace ? ggml_time_us() : 0;
                    n = moe_cache->copy_or_admit_experts(bc, w, t, e, n_expert - 1, &admitted_n, &admitted_h2d);
                    if (admitted_h2d > 0) {
                        lw.batch_h2d_bytes += admitted_h2d;
                    }
                    if (n > 0) {
                        lw.batch_d2d_bytes += (size_t) n * expert_size;
                    }
                    if (expert_trace) {
                        const int64_t dt = ggml_time_us() - t_d2d_0;
                        if (admitted_h2d > 0) {
                            tr_delta.lw_upload_h2d_us    += dt;
                            tr_delta.lw_upload_h2d_bytes += admitted_h2d;
                        } else {
                            tr_delta.lw_upload_d2d_us += dt;
                        }
                        if (n > 0) {
                            tr_delta.lw_upload_d2d_bytes += (size_t) n * expert_size;
                        }
                    }
                }
                if (n > 0) {
                    if (e > next) {
                        const size_t miss_bytes = (size_t) (e - next) * expert_size;
                        beehive_nvtx_scope nvtx_h2d("lw_h2d_miss_copy");
                        const int64_t t_h2d_0 = expert_trace ? ggml_time_us() : 0;
                        ggml_backend_tensor_set_async(bc, t,
                                (const uint8_t *) w->data + (size_t) next * expert_size,
                                (size_t) next * expert_size,
                                miss_bytes);
                        lw.batch_h2d_bytes += miss_bytes;
                        if (expert_trace) {
                            tr_delta.lw_upload_h2d_us    += ggml_time_us() - t_h2d_0;
                            tr_delta.lw_upload_h2d_bytes += miss_bytes;
                        }
                    }
                    e += n;
                    next = e;
                } else {
                    e++;
                }
            }
            if (next < n_expert) {
                const size_t miss_bytes = (size_t) (n_expert - next) * expert_size;
                beehive_nvtx_scope nvtx_h2d("lw_h2d_miss_copy");
                const int64_t t_h2d_0 = expert_trace ? ggml_time_us() : 0;
                ggml_backend_tensor_set_async(bc, t,
                        (const uint8_t *) w->data + (size_t) next * expert_size,
                        (size_t) next * expert_size,
                        miss_bytes);
                lw.batch_h2d_bytes += miss_bytes;
                if (expert_trace) {
                    tr_delta.lw_upload_h2d_us    += ggml_time_us() - t_h2d_0;
                    tr_delta.lw_upload_h2d_bytes += miss_bytes;
                }
            }
        }
    }

    ggml_backend_event_record(lw.ev_up[s].get(), bc);
    if (expert_trace) {
        beehive_lw_trace_record(this, tr_delta);
    }
}

void llama_context::emit_lw_decode_window() {
    if (!moe_cache || !lw_decode_window.active || lw_decode_window.emitted || lw_decode_window.tokens == 0) {
        return;
    }
    synchronize();
    const auto cur = moe_cache->get_stats();
    const auto & base = lw_decode_window.base_stats;
    const size_t d_hits_small  = cur.hits_small       >= base.hits_small       ? (cur.hits_small       - base.hits_small)       : 0;
    const size_t d_miss_small  = cur.misses_small     >= base.misses_small     ? (cur.misses_small     - base.misses_small)     : 0;
    const size_t d_bytes_small = cur.bytes_small      >= base.bytes_small      ? (cur.bytes_small      - base.bytes_small)      : 0;
    const size_t d_hits_dev    = cur.device_lru_hits  >= base.device_lru_hits  ? (cur.device_lru_hits  - base.device_lru_hits)  : 0;
    const size_t d_miss_dev    = cur.device_lru_misses>= base.device_lru_misses? (cur.device_lru_misses- base.device_lru_misses): 0;
    const size_t d_bytes_dev   = cur.device_lru_bytes >= base.device_lru_bytes ? (cur.device_lru_bytes - base.device_lru_bytes) : 0;
    const size_t hits         = d_hits_small + d_hits_dev;
    const size_t misses       = d_miss_small + d_miss_dev;
    const size_t lookups      = hits + misses;
    const double hit_rate     = lookups > 0 ? (double) hits / (double) lookups : 0.0;
    const double uploaded_mib = (double) (d_bytes_small + d_bytes_dev) / (1024.0 * 1024.0);
    LLAMA_LOG_INFO("[BEEHIVE_DECODE_WINDOW] tokens=%zu lookups=%zu hits=%zu misses=%zu hit_rate=%.4f uploaded_mib=%.2f\n",
            lw_decode_window.tokens, lookups, hits, misses, hit_rate, uploaded_mib);
    lw_decode_window.emitted = true;
    lw_decode_window.active  = false;
}
