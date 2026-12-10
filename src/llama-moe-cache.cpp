#include "llama-moe-cache.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (from >= 0) {
            if (prev[s] >= 0) {
                next[prev[s]] = next[s];
            } else {
                head[from] = next[s];
            }
            if (next[s] >= 0) {
                prev[next[s]] = prev[s];
            } else {
                tail[from] = prev[s];
            }
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    void unlink(int32_t s) {
        const int from = list_of[s];
        if (from < 0) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }
        prev[s] = -1;
        next[s] = -1;
        list_of[s] = -1;
    }

    void relink_head(int32_t s, int c) {
        if (list_of[s] >= 0) {
            unlink(s);
        }
        prev[s] = -1;
        next[s] = head[c];
        if (head[c] >= 0) {
            prev[head[c]] = s;
        } else {
            tail[c] = s;
        }
        head[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor; cold prefill slots (crf < 1) map to class 0
    int class_of(int32_t key) const {
        if (key < 0 || (size_t) key >= crf.size() || crf[key] < 1.0f) {
            return 0;
        }
        return std::max(0, std::min(n_class - 1, (int) std::log2(crf[key])));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F, typename E>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu, E && on_evict,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit, bool & slot_map_changed) {
        fills.clear();
        cpu.clear();
        n_hit = 0;
        slot_map_changed = false;

        int32_t * slots = slot_map[il];

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        bool all_hits = true;
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
                if (slots[ids[i]] >= n_slots) {
                    all_hits = false;
                }
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        if (all_hits) {
            for (int32_t e : uniq) {
                const int32_t key = make_key(il, e);
                use(il, key);
                move(slots[e], class_of(key));
            }
            n_hit = uniq.size();
            clock[il] += n_tokens;
            return true;
        }

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                if (slots[e] != empty + z) {
                    slots[e] = empty + z;
                    slot_map_changed = true;
                }
                cpu.push_back({ e, empty + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                const int32_t ev_il = key_layer(key_of[s]);
                slot_map[ev_il][key_expert(key_of[s])] = empty;
                on_evict(ev_il);
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
            slot_map_changed = true;
        }
        clock[il] += n_tokens;
        return true;
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_cpu_repack(const ggml_tensor * t) {
    if (t == nullptr || t->buffer == nullptr) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
    return buft != nullptr && std::strcmp(ggml_backend_buft_name(buft), "CPU_REPACK") == 0;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        !llama_moe_cache_is_cpu_repack(t) &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// Clean-room ABI mirror of ggml/src/ggml-cuda/moe-cache-cuda.cuh
constexpr uint32_t kCudaMoeCacheAbiVersion = 2u;

struct cuda_moe_cache_copy_desc {
    const void * host_ptr;
    size_t       item_bytes;
    void       * dev_bank;
    void       * host_buf_base;
    size_t       host_buf_size;
    bool         allow_stage;
};

struct cuda_moe_cache_layer_init {
    int32_t layer_in_group;
    int32_t n_descs;
    const cuda_moe_cache_copy_desc * descs;
};

struct cuda_moe_cache_group_init {
    uint32_t struct_size;
    uint32_t abi_version;
    ggml_backend_t backend;
    int32_t n_layers;
    int32_t n_expert;
    int32_t n_slots;
    int32_t max_batch;
    int32_t n_expert_used;
    const cuda_moe_cache_layer_init * layers;
};

struct cuda_moe_cache_stats {
    uint64_t hits;
    uint64_t misses;
    uint64_t bytes_uploaded;
};

struct cuda_moe_cache_api {
    uint32_t struct_size;
    uint32_t abi_version;
    void * (*create_group)(const cuda_moe_cache_group_init * init);
    void (*destroy_group)(void * group_handle);
    const char * (*op_id)(void);
    const void * (*get_layer_ctx)(void * group_handle, int32_t layer_in_group);
    bool (*sync_to_host)(void * group_handle, int32_t * out_key_to_slot, int32_t * out_slot_to_key);
    bool (*sync_from_host)(void * group_handle, const int32_t * key_to_slot, const int32_t * slot_to_key);
    bool (*get_stats)(void * group_handle, cuda_moe_cache_stats * out_stats);
    size_t (*get_cuda_graph_count)(ggml_backend_t backend);
    bool (*set_active_slots)(void * group_handle, int32_t active_slots);
    bool (*warm_refill)(void * group_handle, ggml_backend_t backend, int32_t n_items,
            const int32_t * layer_in_group, const int32_t * expert, const int32_t * slot);
    void * (*create_vmm_bank)(ggml_backend_t backend, size_t total_bytes, size_t slot_bytes,
            int32_t decode_slots, int32_t guard_slots, bool allow_vmm,
            void ** out_dev_ptr, size_t * out_granularity, bool * out_uses_vmm);
    void (*destroy_vmm_bank)(void * bank_handle);
    bool (*vmm_bank_set_active_slots)(void * bank_handle, int32_t active_slots,
            int32_t * out_achieved_slots, size_t * out_mapped_bytes);
    bool (*vmm_bank_info)(void * bank_handle, size_t * out_reserved_bytes,
            size_t * out_mapped_bytes, size_t * out_granularity, bool * out_uses_vmm);
    ggml_backend_buffer_t (*wrap_vmm_bank_buffer)(ggml_backend_buffer_type_t buft, void * dev_ptr, size_t size);
};

using cuda_moe_cache_lookup_fill_fn_t = const cuda_moe_cache_api * (*)(void);

static const cuda_moe_cache_api * query_cuda_moe_cache_api(ggml_backend_t backend) {
    if (backend == nullptr) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return nullptr;
    }
    auto * fn = reinterpret_cast<cuda_moe_cache_lookup_fill_fn_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_cuda_moe_cache_lookup_fill"));
    if (fn == nullptr) {
        return nullptr;
    }
    const cuda_moe_cache_api * api = fn();
    if (api == nullptr ||
        api->struct_size != sizeof(cuda_moe_cache_api) ||
        api->abi_version != kCudaMoeCacheAbiVersion) {
        return nullptr;
    }
    return api;
}

enum moe_device_lru_mode {
    MOE_DEVICE_LRU_OFF  = 0,
    MOE_DEVICE_LRU_AUTO = 1,
    MOE_DEVICE_LRU_ON   = 2,
};

static moe_device_lru_mode parse_device_lru_mode() {
    const char * env = std::getenv("BEEHIVE_MOE_DEVICE_LRU");
    if (env == nullptr || *env == '\0' || std::strcmp(env, "auto") == 0) {
        return MOE_DEVICE_LRU_AUTO;
    }
    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0) {
        return MOE_DEVICE_LRU_OFF;
    }
    return MOE_DEVICE_LRU_ON;
}

static llama_lw_cache_policy parse_lw_cache_policy() {
    const char * env = std::getenv("BEEHIVE_LW_CACHE_POLICY");
    if (env == nullptr || *env == '\0' || std::strcmp(env, "auto") == 0 ||
            std::strcmp(env, "2") == 0 || std::strcmp(env, "admit") == 0) {
        return LLAMA_LW_CACHE_ADMIT;
    }
    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0) {
        return LLAMA_LW_CACHE_OFF;
    }
    if (std::strcmp(env, "1") == 0 || std::strcmp(env, "fixed") == 0) {
        return LLAMA_LW_CACHE_FIXED;
    }
    LLAMA_LOG_WARN("%s: unknown BEEHIVE_LW_CACHE_POLICY='%s', defaulting to admit\n", __func__, env);
    return LLAMA_LW_CACHE_ADMIT;
}

static bool parse_env_bool_default(const char * name, bool def) {
    const char * env = std::getenv(name);
    if (env == nullptr || *env == '\0' || std::strcmp(env, "auto") == 0) {
        return def;
    }
    return !(std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0);
}

static double parse_env_double_default(const char * name, double def) {
    const char * env = std::getenv(name);
    if (env == nullptr || *env == '\0') {
        return def;
    }
    char * end = nullptr;
    const double val = std::strtod(env, &end);
    return (end != env && std::isfinite(val)) ? val : def;
}

// Clean-room PCIe share model: link / (link + k(R)*R)
// Returns the CPU miss share (1 - link_share) when PCIe link is saturated.
static double pcie_pool_k(double r_gbps, bool k_rule) {
    if (!k_rule || r_gbps >= 30.0) {
        return 1.85;
    }
    if (r_gbps <= 12.0) {
        return 0.8;
    }
    return 0.8 + (r_gbps - 12.0) / 18.0 * (1.85 - 0.8);
}

static float pcie_cpu_share_for(double link_gbps, double r_gbps, double ceiling, bool k_rule) {
    if (link_gbps <= 0.0 || r_gbps <= 0.0) {
        return 0.0f;
    }
    const double raw_link_share = link_gbps / (link_gbps + pcie_pool_k(r_gbps, k_rule) * r_gbps);
    const double link_share = std::min(ceiling, std::max(0.10, std::round(raw_link_share * 20.0) / 20.0));
    return (float) std::clamp(1.0 - link_share, 0.0, 0.90);
}

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;

        // targeted sync event and pinned staging buffer for selected_experts D2H
        ggml_backend_event_ptr sync_event;
        ggml_backend_buffer_ptr ids_host_buf;
        int32_t * ids_host = nullptr;
        size_t ids_host_cap = 0;

        const cuda_moe_cache_api * cuda_api = nullptr;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t decode_slots = 0;
        int32_t active_slots = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;
        void * device_lru = nullptr;
        bool device_lru_dirty = false;
        bool host_lru_dirty_for_device = false;

        std::vector<void *> vmm_banks;
        std::vector<ggml_backend_buffer_ptr> vmm_bank_bufs;
        std::vector<size_t> bank_slot_bytes;
        size_t total_slot_bytes = 0;
        size_t vmm_granularity = 0;
        bool vmm_active = false;

        struct displaced_entry {
            int32_t layer_in_group;
            int32_t expert;
            float   crf_score;
        };
        std::vector<displaced_entry> displaced_hot;

        // layer-wise prefill retention state
        std::vector<uint8_t> lw_resident;
        bool                 has_lw_resident = false;
        std::vector<int32_t> lw_admit_slots;
        size_t               lw_admit_cursor      = 0;
        size_t               lw_admit_budget      = 0;
        size_t               lw_admitted          = 0;
        size_t               lw_total_admitted    = 0;
        size_t               lw_prepare_h2d_bytes = 0;
        size_t               lw_batch_d2d_bytes   = 0;
        size_t               lw_batch_h2d_bytes   = 0;
    };

    struct layer {
        int32_t ig = -1;                         // -1 if the layer is not cached
        int32_t idx_in_group = -1;               // index in groups[ig].layers
        ggml_tensor * slot_map        = nullptr; // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu    = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * device_slot_map = nullptr; // I32 [1, n_expert] persistent on the cache device
        ggml_tensor * cpu_map         = nullptr; // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;        // experts set in cpu_map
        uint32_t cpu_acc = 0;                    // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                      // experts selected per token by the graph, set by build_lookup
        int32_t n_cached_experts = 0;            // number of experts of this layer currently resident in device slots
        bool slot_map_dirty = false;             // true when host slot_map differs from device_slot_map
        float ema_miss_rate = 0.0f;              // rolling miss fraction for phase-aware HeteroMoE
        std::vector<ggml_tensor *> experts;      // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    struct io_stats {
        size_t sync_calls         = 0;
        size_t d2h_sel_bytes      = 0;
        size_t h2d_slot_map_bytes = 0;
        size_t d2d_slot_map_bytes = 0;
        size_t zero_split_lookups = 0;
        size_t device_lru_lookups = 0;
        size_t wide64_lookups     = 0;
    };

    static constexpr int64_t max_batch = 64;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches
    mutable io_stats stats_io;

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share         = 0.0f;
    float    cpu_share_decode  = 0.0f;
    float    cpu_share_prefill = 0.0f;
    mutable float last_cpu_share = 0.0f;
    bool     cpu_share_explicit = false;
    bool     dynamic_cpu_share  = false;
    int32_t  elastic_mode       = -1;
    bool     elastic_enabled    = false;
    moe_device_lru_mode device_lru_mode = MOE_DEVICE_LRU_AUTO;
    llama_lw_cache_policy lw_policy = LLAMA_LW_CACHE_OFF;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    struct elastic_counters {
        size_t shrink_count       = 0;
        size_t expand_count       = 0;
        size_t relocated_experts  = 0;
        size_t displaced_recorded = 0;
        size_t warm_refilled      = 0;
        double last_shrink_ms     = 0.0;
        double last_expand_ms     = 0.0;
    } elastic_stats;

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, int32_t elastic_mode_in) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)), elastic_mode(elastic_mode_in) {
        device_lru_mode = parse_device_lru_mode();
        lw_policy       = parse_lw_cache_policy();
        const bool auto_env_on = parse_env_bool_default("BEEHIVE_MOE_CPU_SHARE_AUTO", true);
        const char * auto_env_raw = std::getenv("BEEHIVE_MOE_CPU_SHARE_AUTO");
        const bool force_auto = auto_env_raw != nullptr &&
            (std::strcmp(auto_env_raw, "1") == 0 || std::strcmp(auto_env_raw, "on") == 0 || std::strcmp(auto_env_raw, "true") == 0);
        cpu_share_explicit = (this->cpu_share > 0.0f) && !force_auto;
        dynamic_cpu_share  = !cpu_share_explicit && auto_env_on;

        if (cpu_share_explicit) {
            cpu_share_decode  = this->cpu_share;
            cpu_share_prefill = this->cpu_share;
        } else if (dynamic_cpu_share) {
            const double link_gbps = parse_env_double_default("BEEHIVE_MOE_PCIE_GBPS", 25.0);
            const double cpu_gbps  = parse_env_double_default("BEEHIVE_MOE_CPU_GBPS",  40.0);
            const float rule_share = pcie_cpu_share_for(link_gbps, cpu_gbps, 0.95, true);
            cpu_share_decode  = (float) std::clamp(parse_env_double_default("BEEHIVE_MOE_CPU_SHARE_DECODE",  0.0), 0.0, 1.0);
            cpu_share_prefill = (float) std::clamp(parse_env_double_default("BEEHIVE_MOE_CPU_SHARE_PREFILL", (double) rule_share), 0.0, 1.0);
        }
        last_cpu_share = cpu_share_decode;

        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend  = backends[i];
                d.buft     = bufts[i];
                d.cuda_api = query_cuda_moe_cache_api(d.backend);
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their canonical host experts on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty()) {
                continue;
            }
            const auto it_repack = std::find_if(experts.begin(), experts.end(), llama_moe_cache_is_cpu_repack);
            if (it_repack != experts.end()) {
                LLAMA_LOG_WARN("%s: skipping layer %zu (%s) in CPU_REPACK buffer; MoE cache requires canonical host weights\n",
                    __func__, il, (*it_repack)->name);
                continue;
            }
            if (!std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = scales[ip][k];
                    if (s != nullptr) {
                        GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
                        if (ggml_nelements(s) > 1) {
                            GGML_ASSERT((s->ne[0] == experts[ip]->ne[2] && s->ne[1] == 1) ||
                                        (s->ne[0] == experts[ip]->ne[1] && s->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(s)/experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows; });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }
            it->layers.push_back(il);
            it->n_scalar += n_scalar;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                const size_t bytes = ggml_nbytes(experts[ip]) + (scale_rows[ip][0] + scale_rows[ip][1])*experts[ip]->ne[2]*sizeof(float);
                it->host_bytes         += bytes;
                devices[id].host_bytes += bytes;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        const bool want_cpu_maps = (cpu_share_explicit && this->cpu_share > 0.0f) ||
            (dynamic_cpu_share && std::max(cpu_share_decode, cpu_share_prefill) > 0.0f);
        n_zero = want_cpu_maps ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots, int32_t zero_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + zero_slots + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + zero_slots + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            res += g.layers.size()*GGML_PAD(sizeof(int32_t)*g.ref[0]->ne[2], alignment);
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(this->cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        // If dynamic cpu_share was speculative (explicit cpu_share == 0) and a group's budget is tight, drop n_zero rather than starving slots
        if (!cpu_share_explicit && n_zero > 0) {
            for (const group & g : groups) {
                const device & d = devices[g.id];
                const size_t budget = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
                if (alloc_size(g, 2*n_expert_used, n_zero) > budget && alloc_size(g, n_expert_used, 0) <= budget) {
                    n_zero = 0;
                    break;
                }
            }
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1, n_zero) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.decode_slots = g.n_slots;
            g.active_slots = g.n_slots;
            g.lw_resident.assign((size_t) g.n_slots, 0);
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar + g.layers.size();
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            device & d = devices[g.id];
            const bool want_vmm_bank = !no_alloc && elastic_mode != 0 &&
                d.cuda_api != nullptr && d.cuda_api->create_vmm_bank != nullptr &&
                d.cuda_api->wrap_vmm_bank_buffer != nullptr;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.decode_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                g.bank_slot_bytes.push_back(bank->nb[2]);
                g.total_slot_bytes += bank->nb[2];

                if (want_vmm_bank) {
                    const size_t bank_alloc_bytes = ggml_backend_buft_get_alloc_size(d.buft, bank);
                    void * dev_ptr = nullptr;
                    size_t gran = 0;
                    bool uses_vmm = false;
                    void * vmm_handle = d.cuda_api->create_vmm_bank(
                        d.backend, bank_alloc_bytes, bank->nb[2],
                        g.decode_slots, n_zero + 1, /*allow_vmm=*/true,
                        &dev_ptr, &gran, &uses_vmm);
                    if (vmm_handle != nullptr && dev_ptr != nullptr) {
                        ggml_backend_buffer_ptr bank_buf(d.cuda_api->wrap_vmm_bank_buffer(d.buft, dev_ptr, bank_alloc_bytes));
                        if (bank_buf) {
                            bank->buffer = bank_buf.get();
                            bank->data   = dev_ptr;
                            ggml_backend_buffer_set_usage(bank_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                            ggml_backend_buffer_clear(bank_buf.get(), 0);
                            g.vmm_banks.push_back(vmm_handle);
                            g.vmm_bank_bufs.push_back(std::move(bank_buf));
                            if (gran > g.vmm_granularity) {
                                g.vmm_granularity = gran;
                            }
                            if (uses_vmm) {
                                g.vmm_active = true;
                                elastic_enabled = true;
                            }
                        } else {
                            d.cuda_api->destroy_vmm_bank(vmm_handle);
                        }
                    }
                }

                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            for (size_t li = 0; li < g.layers.size(); ++li) {
                const int32_t il = g.layers[li];
                layer & l = layers[il];
                l.ig           = (int32_t) ig;
                l.idx_in_group = (int32_t) li;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, bound };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                l.device_slot_map = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.device_slot_map, "moe_cache.device_slot_map-%d", il);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots, n_zero);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (size_t id = 0; id < devices.size(); ++id) {
            device & d = devices[id];
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                recompute_device_buf_size((int32_t) id);
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            // zero and unfilled slots keep a unit input scale: activations are divided by it
            for (group & g : groups) {
                for (const auto & banks : g.scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                        if (layers[il].device_slot_map != nullptr) {
                            ggml_backend_tensor_set(layers[il].device_slot_map, slots, 0, ggml_nbytes(layers[il].device_slot_map));
                        }
                    }
                }
            }

            for (device & d : devices) {
                if (!d.ctx) {
                    continue;
                }
                ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
                ggml_backend_dev_props props{};
                ggml_backend_dev_get_props(dev, &props);
                if (props.caps.events) {
                    d.sync_event.reset(ggml_backend_event_new(dev));
                }
                if (props.caps.host_buffer) {
                    ggml_backend_buffer_type_t hbuft = ggml_backend_dev_host_buffer_type(dev);
                    if (hbuft != nullptr) {
                        const size_t cap = (size_t) max_batch * (size_t) n_expert_used;
                        const size_t nbytes = GGML_PAD(cap * sizeof(int32_t), ggml_backend_buft_get_alignment(hbuft));
                        ggml_backend_buffer_ptr hbuf(ggml_backend_buft_alloc_buffer(hbuft, nbytes));
                        if (hbuf) {
                            d.ids_host     = (int32_t *) ggml_backend_buffer_get_base(hbuf.get());
                            d.ids_host_cap = cap;
                            d.ids_host_buf = std::move(hbuf);
                        }
                    }
                }
            }

            // Initialize in-graph Device MoE LRU + pinned/mapped host pointers when CUDA proc is available
            if (device_lru_mode != MOE_DEVICE_LRU_OFF && trace == nullptr) {
                for (group & g : groups) {
                    if (g.n_slots <= 0) {
                        continue;
                    }
                    const device & d = devices[g.id];
                    if (d.cuda_api == nullptr) {
                        continue;
                    }
                    const int32_t n_expert = (int32_t) g.ref[0]->ne[2];
                    std::vector<std::vector<cuda_moe_cache_copy_desc>> per_layer_descs(g.layers.size());
                    std::vector<cuda_moe_cache_layer_init> layer_inits(g.layers.size());
                    bool can_build_descs = true;

                    for (size_t li = 0; li < g.layers.size() && can_build_descs; ++li) {
                        const int32_t il = g.layers[li];
                        const layer & l = layers[il];
                        auto & descs = per_layer_descs[li];
                        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                            const ggml_tensor * w = l.experts[ip];
                            if (llama_moe_cache_is_cpu_repack(w) || w->data == nullptr) {
                                can_build_descs = false;
                                break;
                            }
                            cuda_moe_cache_copy_desc ed{};
                            ed.host_ptr      = w->data;
                            ed.item_bytes    = w->nb[2];
                            ed.dev_bank      = g.banks[ip]->data;
                            ed.host_buf_base = w->buffer ? ggml_backend_buffer_get_base(w->buffer) : nullptr;
                            ed.host_buf_size = w->buffer ? ggml_backend_buffer_get_size(w->buffer) : 0;
                            ed.allow_stage   = false;
                            descs.push_back(ed);

                            for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                                if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                                    cuda_moe_cache_copy_desc sd{};
                                    sd.host_ptr      = l.scales[ip][k].data();
                                    sd.item_bytes    = (size_t) g.scale_rows[ip][k] * sizeof(float);
                                    sd.dev_bank      = scale_bank->data;
                                    sd.host_buf_base = nullptr;
                                    sd.host_buf_size = 0;
                                    sd.allow_stage   = true;
                                    descs.push_back(sd);
                                }
                            }
                        }
                        layer_inits[li] = { (int32_t) li, (int32_t) descs.size(), descs.data() };
                    }

                    if (can_build_descs) {
                        cuda_moe_cache_group_init ginit{};
                        ginit.struct_size   = sizeof(ginit);
                        ginit.abi_version   = kCudaMoeCacheAbiVersion;
                        ginit.backend       = d.backend;
                        ginit.n_layers      = (int32_t) g.layers.size();
                        ginit.n_expert      = n_expert;
                        ginit.n_slots       = g.n_slots;
                        ginit.max_batch     = (int32_t) max_batch;
                        ginit.n_expert_used = n_expert_used;
                        ginit.layers        = layer_inits.data();
                        g.device_lru = d.cuda_api->create_group(&ginit);
                    }
                }
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            size_t n_dev_lru_groups = 0;
            size_t n_groups_on_dev  = 0;
            for (const group & g : groups) {
                if (g.id == (int32_t) id && g.n_slots > 0) {
                    n_groups_on_dev++;
                    if (g.device_lru != nullptr) {
                        n_dev_lru_groups++;
                    }
                }
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, cpu_share(decode=%.0f%%, prefill=%.0f%%, %s), device_lru=%zu/%zu\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0,
                100.0*cpu_share_decode, 100.0*cpu_share_prefill,
                cpu_share_explicit ? "explicit" : (dynamic_cpu_share ? "auto" : "off"),
                n_dev_lru_groups, n_groups_on_dev);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        log_stats();
        for (group & g : groups) {
            if (g.device_lru != nullptr && devices[g.id].cuda_api != nullptr) {
                devices[g.id].cuda_api->destroy_group(g.device_lru);
                g.device_lru = nullptr;
            }
            g.vmm_bank_bufs.clear();
            if (devices[g.id].cuda_api != nullptr && devices[g.id].cuda_api->destroy_vmm_bank != nullptr) {
                for (void * vb : g.vmm_banks) {
                    if (vb != nullptr) {
                        devices[g.id].cuda_api->destroy_vmm_bank(vb);
                    }
                }
            }
            g.vmm_banks.clear();
        }
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    void recompute_device_buf_size(int32_t id) {
        if (id < 0 || id >= (int32_t) devices.size()) {
            return;
        }
        device & d = devices[id];
        size_t total = d.buf ? ggml_backend_buffer_get_size(d.buf.get()) : 0;
        for (const group & g : groups) {
            if (g.id != id || d.cuda_api == nullptr || d.cuda_api->vmm_bank_info == nullptr) {
                continue;
            }
            for (void * vb : g.vmm_banks) {
                size_t mapped = 0;
                if (vb != nullptr && d.cuda_api->vmm_bank_info(vb, nullptr, &mapped, nullptr, nullptr)) {
                    total += mapped;
                }
            }
        }
        d.buf_size = total;
    }

    float effective_cpu_share(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return 0.0f;
        }
        if (cpu_share_explicit) {
            last_cpu_share = cpu_share;
            return cpu_share;
        }
        if (!dynamic_cpu_share) {
            last_cpu_share = 0.0f;
            return 0.0f;
        }
        const layer & l = layers[il];
        const group & g = groups[l.ig];
        float res = 0.0f;
        if (n_tokens <= 8) {
            if (elastic_enabled) {
                res = cpu_share_decode;
            } else if (g.device_lru != nullptr && l.ema_miss_rate < 0.65f) {
                res = 0.0f;
            } else if (g.device_lru == nullptr && l.ema_miss_rate >= 0.50f) {
                const float scale = std::clamp((l.ema_miss_rate - 0.35f) / 0.50f, 0.0f, 1.0f);
                res = std::clamp(cpu_share_prefill * scale, 0.0f, cpu_share_prefill);
            } else {
                res = cpu_share_decode;
            }
        } else if (n_tokens <= 32) {
            if (g.device_lru != nullptr && l.ema_miss_rate < 0.50f) {
                res = 0.0f;
            } else {
                const float scale = std::clamp((l.ema_miss_rate - 0.30f) / 0.50f, 0.25f, 1.0f);
                res = std::clamp(cpu_share_prefill * scale, 0.0f, cpu_share_prefill);
            }
        } else {
            res = cpu_share_prefill;
        }
        last_cpu_share = res;
        return res;
    }

    bool can_use_device_lru(int32_t il, int64_t n_tokens, int64_t n_used, bool has_cpu_map) const {
        if (trace != nullptr || il < 0 || il >= (int32_t) layers.size()) {
            return false;
        }
        const layer & l = layers[il];
        if (l.ig < 0 || has_cpu_map) {
            return false;
        }
        const group & g = groups[l.ig];
        if (g.device_lru == nullptr || devices[g.id].cuda_api == nullptr) {
            return false;
        }
        if (n_tokens <= 0 || n_tokens > max_batch || std::min(n_tokens*n_used, l.slot_map->ne[1]) > g.n_slots) {
            return false;
        }
        return true;
    }

    void sync_device_to_host(int32_t ig) {
        group & g = groups[ig];
        if (!g.device_lru_dirty || g.device_lru == nullptr) {
            return;
        }
        const device & d = devices[g.id];
        if (d.cuda_api == nullptr) {
            return;
        }
        const int32_t n_expert = (int32_t) g.ref[0]->ne[2];
        std::vector<int32_t> k2s(g.layers.size() * (size_t) n_expert, -1);
        std::vector<int32_t> s2k((size_t) g.decode_slots, -1);
        if (!d.cuda_api->sync_to_host(g.device_lru, k2s.data(), s2k.data())) {
            return;
        }

        for (int c = 0; c < moe_cache_lru::n_class; ++c) {
            g.lru.head[c] = -1;
            g.lru.tail[c] = -1;
        }
        std::fill(g.lru.prev.begin(), g.lru.prev.end(), -1);
        std::fill(g.lru.next.begin(), g.lru.next.end(), -1);
        std::fill(g.lru.list_of.begin(), g.lru.list_of.end(), -1);
        g.lru.key_of.assign((size_t) g.decode_slots, -1);
        g.lru.n_filled = 0;

        for (size_t li = 0; li < g.layers.size(); ++li) {
            const int32_t il = g.layers[li];
            layer & l = layers[il];
            int32_t cached_cnt = 0;
            for (int32_t e = 0; e < n_expert; ++e) {
                const int32_t prev_s = g.lru.slot_map[il][e];
                const int32_t s = k2s[li * (size_t) n_expert + (size_t) e];
                if (s >= 0 && s < g.active_slots) {
                    g.lru.slot_map[il][e] = s;
                    const int32_t key = g.lru.make_key(il, e);
                    g.lru.key_of[s] = key;
                    // Only mark newly device-admitted slots as decode-hot (crf >= 1.0f);
                    // prefill-placed cold slots sitting unchanged at prev_s keep their existing crf.
                    if (prev_s != s && g.lru.crf[key] < 1.0f) {
                        g.lru.crf[key] = 1.0f;
                    }
                    if (g.lru.last_use[key] < 0) {
                        g.lru.last_use[key] = g.lru.clock[il];
                    }
                    cached_cnt++;
                    g.lru.n_filled++;
                } else {
                    g.lru.slot_map[il][e] = g.lru.empty;
                }
            }
            l.n_cached_experts = cached_cnt;
            l.slot_map_dirty   = true;
        }

        auto append_slot = [&](int32_t s, int c) {
            g.lru.prev[s] = g.lru.tail[c];
            g.lru.next[s] = -1;
            if (g.lru.tail[c] >= 0) {
                g.lru.next[g.lru.tail[c]] = s;
            } else {
                g.lru.head[c] = s;
            }
            g.lru.tail[c] = s;
            g.lru.list_of[s] = (int8_t) c;
        };
        for (int32_t s = 0; s < g.active_slots; ++s) {
            if (g.lru.key_of[s] < 0) {
                append_slot(s, 0);
            }
        }
        for (int32_t s = 0; s < g.active_slots; ++s) {
            if (g.lru.key_of[s] >= 0) {
                append_slot(s, g.lru.class_of(g.lru.key_of[s]));
            }
        }
        g.device_lru_dirty = false;
        g.host_lru_dirty_for_device = false;
    }

    void sync_host_to_device(int32_t ig) {
        group & g = groups[ig];
        if (!g.host_lru_dirty_for_device || g.device_lru == nullptr) {
            return;
        }
        const device & d = devices[g.id];
        if (d.cuda_api == nullptr) {
            return;
        }
        const int32_t n_expert = (int32_t) g.ref[0]->ne[2];
        std::vector<int32_t> k2s(g.layers.size() * (size_t) n_expert, -1);
        std::vector<int32_t> s2k((size_t) g.decode_slots, -1);
        for (size_t li = 0; li < g.layers.size(); ++li) {
            const int32_t il = g.layers[li];
            const int32_t * slots = g.lru.slot_map[il];
            if (slots == nullptr) {
                continue;
            }
            for (int32_t e = 0; e < n_expert; ++e) {
                const int32_t s = slots[e];
                if (s >= 0 && s < g.active_slots) {
                    k2s[li * (size_t) n_expert + (size_t) e] = s;
                    s2k[s] = (int32_t) li * n_expert + e;
                }
            }
        }
        if (d.cuda_api->sync_from_host(g.device_lru, k2s.data(), s2k.data())) {
            g.host_lru_dirty_for_device = false;
        }
    }

    // true when all experts of layer il are permanently resident in device slots and eviction is impossible
    bool is_all_cached(int32_t il) const {
        if (trace != nullptr || il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return false;
        }
        const layer & l = layers[il];
        const group & g = groups[l.ig];
        const int32_t n_expert = (int32_t) g.ref[0]->ne[2];
        return g.active_slots >= (int32_t) g.layers.size() * n_expert &&
            l.n_cached_experts == n_expert &&
            !l.slot_map_dirty &&
            l.cpu_experts.empty() &&
            l.device_slot_map != nullptr;
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        if (is_all_cached(il)) {
            return l.device_slot_map;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.scales[kind] : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        if (llama_moe_cache_is_cpu_repack(w)) {
            GGML_ABORT("llama_moe_cache: refusing to copy CPU_REPACK expert tensor %s", w->name);
        }
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const int32_t ig = layers[b.il].ig;
        group & g = groups[ig];
        if (ggml_backend_get_device(backend) != ggml_backend_get_device(devices[g.id].backend)) {
            return 0;
        }

        if (g.device_lru_dirty) {
            sync_device_to_host(ig);
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] < 0 || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] >= 0 && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    size_t upload_runs_to_banks(
            group & g,
            const layer & l,
            ggml_backend_t copy_be,
            const std::vector<moe_cache_lru::fill> & runs) {
        size_t bytes = 0;
        if (runs.empty()) {
            return bytes;
        }
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w = l.experts[ip];
            if (llama_moe_cache_is_cpu_repack(w)) {
                GGML_ABORT("llama_moe_cache: refusing to read repacked bytes from CPU_REPACK expert tensor %s", w->name);
            }
            ggml_tensor * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            for (size_t i = 0; i < runs.size(); ) {
                size_t n = 1;
                while (i + n < runs.size() &&
                        runs[i + n].expert == runs[i].expert + (int32_t) n &&
                        runs[i + n].slot   == runs[i].slot   + (int32_t) n) {
                    n++;
                }
                ggml_backend_tensor_set_async(
                        copy_be, bank,
                        (const uint8_t *) w->data + (size_t) runs[i].expert * expert_size,
                        (size_t) runs[i].slot * expert_size,
                        n * expert_size);
                bytes += n * expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = (size_t) rows * sizeof(float);
                        ggml_backend_tensor_set_async(
                                copy_be, scale_bank,
                                l.scales[ip][k].data() + (size_t) runs[i].expert * (size_t) rows,
                                (size_t) runs[i].slot * scale_size,
                                n * scale_size);
                        bytes += n * scale_size;
                    }
                }
                i += n;
            }
        }
        return bytes;
    }

    size_t lw_prepare(ggml_backend_t bc, llama_lw_cache_policy policy) {
        lw_policy = policy;
        size_t total_resident = 0;

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            g.lw_admit_slots.clear();
            g.lw_admit_cursor      = 0;
            g.lw_admit_budget      = 0;
            g.lw_admitted          = 0;
            g.lw_prepare_h2d_bytes = 0;
            g.lw_batch_d2d_bytes   = 0;
            g.lw_batch_h2d_bytes   = 0;

            if (g.active_slots <= 0 || g.layers.empty()) {
                continue;
            }

            if (g.device_lru_dirty) {
                sync_device_to_host((int32_t) ig);
            }

            device & d = devices[g.id];
            ggml_backend_t copy_be = (bc != nullptr && ggml_backend_get_device(bc) == ggml_backend_get_device(d.backend))
                ? bc
                : d.backend;

            if (policy != LLAMA_LW_CACHE_OFF && copy_be != d.backend) {
                if (d.sync_event) {
                    ggml_backend_event_record(d.sync_event.get(), d.backend);
                    ggml_backend_event_wait(copy_be, d.sync_event.get());
                } else {
                    ggml_backend_synchronize(d.backend);
                }
            }

            if (policy == LLAMA_LW_CACHE_FIXED) {
                const int32_t n_layers = (int32_t) g.layers.size();
                const int32_t n_expert = (int32_t) g.ref[0]->ne[2];
                const int32_t base     = g.active_slots / n_layers;
                const int32_t rem      = g.active_slots % n_layers;

                std::vector<int32_t> target_k(n_layers);
                for (int32_t li = 0; li < n_layers; ++li) {
                    target_k[li] = std::min<int32_t>(n_expert, base + (li < rem ? 1 : 0));
                }

                std::vector<int32_t> free_slots;
                std::vector<int32_t> reclaim_slots;
                std::vector<int32_t> kept_per_layer(n_layers, 0);
                for (int32_t s = 0; s < g.active_slots; ++s) {
                    const int32_t key = g.lru.key_of[s];
                    if (key < 0) {
                        free_slots.push_back(s);
                    } else {
                        const int32_t il = g.lru.key_layer(key);
                        const int32_t ex = g.lru.key_expert(key);
                        const int32_t li = layers[il].idx_in_group;
                        if (g.lru.crf[key] >= 1.0f) {
                            if (li >= 0 && li < n_layers) {
                                kept_per_layer[li]++;
                            }
                            g.lw_resident[s] = 1;
                            g.has_lw_resident = true;
                        } else if (li >= 0 && li < n_layers && ex < target_k[li]) {
                            kept_per_layer[li]++;
                            g.lw_resident[s] = 1;
                            g.has_lw_resident = true;
                        } else {
                            reclaim_slots.push_back(s);
                        }
                    }
                }

                std::vector<int32_t> avail_slots;
                avail_slots.reserve(free_slots.size() + reclaim_slots.size());
                avail_slots.insert(avail_slots.end(), free_slots.begin(), free_slots.end());
                avail_slots.insert(avail_slots.end(), reclaim_slots.begin(), reclaim_slots.end());

                std::vector<std::vector<int32_t>> missing_per_layer(n_layers);
                size_t total_missing = 0;
                for (int32_t li = 0; li < n_layers; ++li) {
                    const int32_t il = g.layers[li];
                    for (int32_t e = 0; e < target_k[li]; ++e) {
                        const int32_t cur_s = g.lru.slot_map[il][e];
                        if (cur_s < 0 || cur_s >= g.active_slots) {
                            missing_per_layer[li].push_back(e);
                            total_missing++;
                        }
                    }
                }

                // If decode-hot slots skewed a layer above target_k[li], balance total resident count per layer
                while (total_missing > avail_slots.size()) {
                    int32_t best_li    = -1;
                    int32_t best_total = -1;
                    for (int32_t li = 0; li < n_layers; ++li) {
                        if (missing_per_layer[li].empty()) {
                            continue;
                        }
                        const int32_t tot = kept_per_layer[li] + (int32_t) missing_per_layer[li].size();
                        if (tot > best_total) {
                            best_total = tot;
                            best_li    = li;
                        }
                    }
                    if (best_li < 0) {
                        break;
                    }
                    missing_per_layer[best_li].pop_back();
                    total_missing--;
                }

                size_t cursor = 0;
                for (int32_t li = 0; li < n_layers; ++li) {
                    const int32_t il = g.layers[li];
                    layer & l = layers[il];
                    const auto & miss = missing_per_layer[li];
                    if (miss.empty()) {
                        continue;
                    }
                    std::vector<moe_cache_lru::fill> batch_fills;
                    batch_fills.reserve(miss.size());
                    for (int32_t e : miss) {
                        GGML_ASSERT(cursor < avail_slots.size());
                        const int32_t s = avail_slots[cursor++];
                        const int32_t old_key = g.lru.key_of[s];
                        if (old_key >= 0) {
                            const int32_t ev_il = g.lru.key_layer(old_key);
                            const int32_t ev_ex = g.lru.key_expert(old_key);
                            g.lru.slot_map[ev_il][ev_ex] = g.lru.empty;
                            layers[ev_il].n_cached_experts--;
                            layers[ev_il].slot_map_dirty = true;
                        } else {
                            g.lru.n_filled++;
                        }
                        const int32_t new_key = g.lru.make_key(il, e);
                        g.lru.key_of[s]        = new_key;
                        g.lru.slot_map[il][e]  = s;
                        g.lru.move(s, g.lru.crf[new_key] >= 1.0f ? g.lru.class_of(new_key) : 0);
                        g.lw_resident[s]       = 1;
                        g.has_lw_resident      = true;
                        l.n_cached_experts++;
                        l.slot_map_dirty       = true;
                        g.host_lru_dirty_for_device = true;
                        batch_fills.push_back({ e, s });
                    }
                    const size_t h2d_b = upload_runs_to_banks(g, l, copy_be, batch_fills);
                    g.lw_prepare_h2d_bytes += h2d_b;
                    g.lw_batch_h2d_bytes   += h2d_b;
                    g.lw_admitted          += batch_fills.size();
                    g.lw_total_admitted    += batch_fills.size();
                }
            } else if (policy == LLAMA_LW_CACHE_ADMIT) {
                std::vector<int32_t> cold_slots;
                for (int32_t s = 0; s < g.active_slots; ++s) {
                    const int32_t key = g.lru.key_of[s];
                    if (key < 0) {
                        g.lw_admit_slots.push_back(s);
                    } else if (g.lru.crf[key] < 1.0f && !g.lw_resident[s]) {
                        cold_slots.push_back(s);
                    }
                }
                g.lw_admit_slots.insert(g.lw_admit_slots.end(), cold_slots.begin(), cold_slots.end());
                g.lw_admit_budget = g.lw_admit_slots.size();
                g.lw_admit_cursor = 0;
            }

            total_resident += (size_t) std::max<int32_t>(0, g.lru.n_filled);
        }

        return total_resident;
    }

    int64_t copy_or_admit_experts(
            ggml_backend_t backend,
            const ggml_tensor * w,
            ggml_tensor * dst,
            int64_t e,
            int64_t last,
            size_t * out_admitted,
            size_t * out_h2d_bytes) {
        if (out_admitted) {
            *out_admitted = 0;
        }
        if (out_h2d_bytes) {
            *out_h2d_bytes = 0;
        }
        if (llama_moe_cache_is_cpu_repack(w)) {
            GGML_ABORT("llama_moe_cache: refusing to copy CPU_REPACK expert tensor %s", w->name);
        }
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        layer & l = layers[b.il];
        const int32_t ig = l.ig;
        group & g = groups[ig];
        if (ggml_backend_get_device(backend) != ggml_backend_get_device(devices[g.id].backend)) {
            return 0;
        }

        if (g.device_lru_dirty) {
            sync_device_to_host(ig);
        }

        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || g.active_slots <= 0) {
            return 0;
        }

        // 1. Cache hit path: copy contiguous cached experts D2D to dst
        if (slots[e] >= 0 && slots[e] < g.active_slots) {
            int64_t n = 1;
            if (lw_policy != LLAMA_LW_CACHE_OFF) {
                g.lw_resident[slots[e]] = 1;
                g.has_lw_resident = true;
            }
            while (e + n <= last && slots[e + n] >= 0 && slots[e + n] < g.active_slots && slots[e + n] == slots[e] + n) {
                if (lw_policy != LLAMA_LW_CACHE_OFF) {
                    g.lw_resident[slots[e + n]] = 1;
                }
                n++;
            }

            ggml_tensor * bank = g.banks[b.ip];
            ggml_reset(ctx_views.get());
            ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
            ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
            ggml_backend_view_init(src_view);
            ggml_backend_view_init(dst_view);
            ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

            const size_t d2d_b = ggml_nbytes(src_view);
            stats_copy.hits      += (size_t) n;
            stats_copy.bytes     += d2d_b;
            g.lw_batch_d2d_bytes += d2d_b;
            return n;
        }

        // 2. Admission miss path under LLAMA_LW_CACHE_ADMIT while admit_budget remains
        if (lw_policy != LLAMA_LW_CACHE_ADMIT || g.lw_admit_cursor >= g.lw_admit_budget) {
            return 0;
        }

        const size_t rem_budget = g.lw_admit_budget - g.lw_admit_cursor;
        const int32_t s0 = g.lw_admit_slots[g.lw_admit_cursor];
        int64_t n = 1;
        while (n < (int64_t) rem_budget &&
                e + n <= last &&
                (slots[e + n] < 0 || slots[e + n] >= g.active_slots) &&
                g.lw_admit_slots[g.lw_admit_cursor + (size_t) n] == s0 + (int32_t) n) {
            n++;
        }

        std::vector<moe_cache_lru::fill> fills_run;
        fills_run.reserve((size_t) n);
        for (int64_t k = 0; k < n; ++k) {
            const int32_t ex = (int32_t) (e + k);
            const int32_t s  = s0 + (int32_t) k;
            const int32_t old_key = g.lru.key_of[s];
            if (old_key >= 0) {
                const int32_t ev_il = g.lru.key_layer(old_key);
                const int32_t ev_ex = g.lru.key_expert(old_key);
                g.lru.slot_map[ev_il][ev_ex] = g.lru.empty;
                layers[ev_il].n_cached_experts--;
                layers[ev_il].slot_map_dirty = true;
            } else {
                g.lru.n_filled++;
            }
            const int32_t new_key = g.lru.make_key(b.il, ex);
            g.lru.key_of[s]       = new_key;
            g.lru.slot_map[b.il][ex] = s;
            g.lru.move(s, g.lru.crf[new_key] >= 1.0f ? g.lru.class_of(new_key) : 0);
            g.lw_resident[s]      = 1;
            g.has_lw_resident     = true;
            l.n_cached_experts++;
            l.slot_map_dirty      = true;
            g.host_lru_dirty_for_device = true;
            fills_run.push_back({ ex, s });
        }

        g.lw_admit_cursor   += (size_t) n;
        g.lw_admitted       += (size_t) n;
        g.lw_total_admitted += (size_t) n;

        // Populate all expert banks & scale banks for [e .. e+n) into [s0 .. s0+n), then D2D -> dst
        const size_t h2d_b = upload_runs_to_banks(g, l, backend, fills_run);
        g.lw_batch_h2d_bytes += h2d_b;

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], (size_t) s0 * bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  (size_t) e  * dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        const size_t d2d_b = ggml_nbytes(src_view);
        stats_copy.hits      += (size_t) n;
        stats_copy.bytes     += d2d_b;
        g.lw_batch_d2d_bytes += d2d_b;

        if (out_admitted) {
            *out_admitted = (size_t) n;
        }
        if (out_h2d_bytes) {
            *out_h2d_bytes = h2d_b;
        }
        return n;
    }

    void lw_finish(ggml_backend_t bc) {
        bool any_dirty = false;
        for (const group & g : groups) {
            if (g.active_slots <= 0) {
                continue;
            }
            if (g.host_lru_dirty_for_device) {
                any_dirty = true;
                break;
            }
            for (int32_t il : g.layers) {
                if (layers[il].slot_map_dirty) {
                    any_dirty = true;
                    break;
                }
            }
            if (any_dirty) {
                break;
            }
        }
        if (!any_dirty && lw_policy == LLAMA_LW_CACHE_OFF) {
            return;
        }
        if (bc != nullptr) {
            ggml_backend_synchronize(bc);
        }
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.active_slots <= 0) {
                continue;
            }
            const device & d = devices[g.id];
            if (bc == nullptr || ggml_backend_get_device(bc) != ggml_backend_get_device(d.backend)) {
                ggml_backend_synchronize(d.backend);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                if (l.device_slot_map != nullptr && l.slot_map_dirty) {
                    ggml_backend_tensor_set_async(d.backend, l.device_slot_map, l.slot_map->data, 0, ggml_nbytes(l.device_slot_map));
                    l.slot_map_dirty = false;
                    stats_io.h2d_slot_map_bytes += ggml_nbytes(l.slot_map);
                }
            }
            if (g.device_lru != nullptr && g.host_lru_dirty_for_device) {
                sync_host_to_device((int32_t) ig);
            }
        }
    }

    llama_moe_cache_lw_stats get_lw_stats() const {
        llama_moe_cache_lw_stats out;
        out.policy = lw_policy;
        for (const group & g : groups) {
            const size_t res = (size_t) std::max<int32_t>(0, g.lru.n_filled);
            out.resident_slots       += res;
            out.resident_bytes       += res * g.total_slot_bytes;
            out.admitted_count       += g.lw_admitted;
            out.total_admitted_count += g.lw_total_admitted;
            out.active_slots         += (size_t) std::max<int32_t>(0, g.active_slots);
            out.admit_budget         += g.lw_admit_budget;
            out.prepare_h2d_bytes    += g.lw_prepare_h2d_bytes;
            out.batch_d2d_bytes      += g.lw_batch_d2d_bytes;
            out.batch_h2d_bytes      += g.lw_batch_h2d_bytes;
        }
        return out;
    }

    int32_t get_expert_slot(int32_t il, int32_t e) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return -1;
        }
        const group & g = groups[layers[il].ig];
        if (g.device_lru_dirty) {
            const_cast<impl *>(this)->sync_device_to_host(layers[il].ig);
        }
        const int32_t * slots = g.lru.slot_map[il];
        if (slots == nullptr || e < 0 || e >= g.lru.n_expert) {
            return -1;
        }
        const int32_t s = slots[e];
        return (s >= 0 && s < g.active_slots) ? s : -1;
    }

    float get_expert_crf(int32_t il, int32_t e) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return 0.0f;
        }
        const group & g = groups[layers[il].ig];
        if (g.device_lru_dirty) {
            const_cast<impl *>(this)->sync_device_to_host(layers[il].ig);
        }
        if (e < 0 || e >= g.lru.n_expert) {
            return 0.0f;
        }
        return g.lru.crf[g.lru.make_key(il, e)];
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const size_t  n_ids      = (size_t) ggml_nelements(sel);
        const int64_t n_tokens   = (int64_t) (n_ids / n_used);
        const size_t  nbytes_sel = ggml_nbytes(sel);

        device & dev = devices[g.id];
        int32_t * ids_ptr = nullptr;
        if (dev.ids_host != nullptr && n_ids <= dev.ids_host_cap) {
            ids_ptr = dev.ids_host;
        } else {
            ids.resize(n_ids);
            ids_ptr = ids.data();
        }

        ggml_backend_tensor_get_async(backend, sel, ids_ptr, 0, nbytes_sel);
        if (dev.sync_event) {
            ggml_backend_event_record(dev.sync_event.get(), backend);
            ggml_backend_event_synchronize(dev.sync_event.get());
        } else {
            ggml_backend_synchronize(backend);
        }
        stats_io.sync_calls++;
        stats_io.d2h_sel_bytes += nbytes_sel;

        if (trace != nullptr) {
            if (ids_ptr != ids.data()) {
                ids.assign(ids_ptr, ids_ptr + n_ids);
            }
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const float eff_share = has_cpu ? effective_cpu_share(il, n_tokens) : 0.0f;
        const uint32_t eff_share_q = (uint32_t) std::lround(eff_share * 65536.0f);
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? eff_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        auto on_evict = [&](int32_t ev_il) {
            layers[ev_il].n_cached_experts--;
            layers[ev_il].slot_map_dirty = true;
        };
        size_t n_hit = 0;
        bool slot_map_changed = false;
        if (!g.lru.plan(il, ids_ptr, n_ids, n_tokens, n_used, n_zero, n_cpu, on_evict, fills, cpu, n_hit, slot_map_changed)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        l.n_cached_experts += (int32_t) fills.size();
        if (slot_map_changed) {
            l.slot_map_dirty = true;
        }
        if (slot_map_changed || !fills.empty() || !cpu.empty()) {
            g.host_lru_dirty_for_device = true;
        }
        {
            const size_t total_uniq = n_hit + fills.size() + cpu.size();
            if (total_uniq > 0) {
                const float batch_miss = (float) (fills.size() + cpu.size()) / (float) total_uniq;
                l.ema_miss_rate = 0.7f * l.ema_miss_rate + 0.3f * batch_miss;
            }
        }

        if (has_cpu && (!l.cpu_experts.empty() || !cpu.empty())) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        if (!fills.empty()) {
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w    = l.experts[ip];
                if (llama_moe_cache_is_cpu_repack(w)) {
                    GGML_ABORT("llama_moe_cache: refusing to read repacked bytes from CPU_REPACK expert tensor %s", w->name);
                }
                ggml_tensor       * bank = g.banks[ip];
                const size_t expert_size = w->nb[2];
                for (size_t i = 0; i < fills.size();) {
                    size_t n = 1;
                    while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                        n++;
                    }
                    ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size);
                    bytes += n*expert_size;
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                            const int64_t rows = g.scale_rows[ip][k];
                            const size_t scale_size = rows*sizeof(float);
                            ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fills[i].expert*rows, fills[i].slot*scale_size, n*scale_size);
                            bytes += n*scale_size;
                        }
                    }
                    i += n;
                }
            }
        }

        stats & st = n_ids <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        // on warm hits (!slot_map_dirty), device_slot_map is already current: copy D2D to dst with zero H2D transfer
        if (l.device_slot_map != nullptr) {
            if (l.slot_map_dirty) {
                ggml_backend_tensor_set_async(backend, l.device_slot_map, l.slot_map->data, 0, ggml_nbytes(l.slot_map));
                l.slot_map_dirty = false;
                stats_io.h2d_slot_map_bytes += ggml_nbytes(l.slot_map);
            }
            ggml_backend_tensor_copy_async(backend, backend, l.device_slot_map, dst);
            stats_io.d2d_slot_map_bytes += ggml_nbytes(dst);
        } else {
            ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));
            stats_io.h2d_slot_map_bytes += ggml_nbytes(l.slot_map);
        }

        return true;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_io.device_lru_lookups > 0) {
            size_t dev_hits = 0, dev_misses = 0, dev_bytes = 0;
            for (const group & g : groups) {
                if (g.device_lru != nullptr && devices[g.id].cuda_api != nullptr) {
                    cuda_moe_cache_stats st{};
                    if (devices[g.id].cuda_api->get_stats(g.device_lru, &st)) {
                        dev_hits   += (size_t) st.hits;
                        dev_misses += (size_t) st.misses;
                        dev_bytes  += (size_t) st.bytes_uploaded;
                    }
                }
            }
            const size_t n = dev_hits + dev_misses;
            if (n > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: device_lru: lookups = %zu, hits = %zu, misses = %zu, hit rate = %.2f%%, uploaded = %.2f MiB\n",
                    stats_io.device_lru_lookups, dev_hits, dev_misses, 100.0*dev_hits/n, dev_bytes/1024.0/1024.0);
            }
        }
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (elastic_stats.shrink_count > 0 || elastic_stats.expand_count > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: elastic VMM: shrinks=%zu, expands=%zu, relocated=%zu, displaced=%zu, warm_refilled=%zu\n",
                elastic_stats.shrink_count, elastic_stats.expand_count,
                elastic_stats.relocated_experts, elastic_stats.displaced_recorded, elastic_stats.warm_refilled);
        }
    }

    bool is_elastic() const {
        return elastic_enabled;
    }

    bool is_shrunk() const {
        for (const group & g : groups) {
            if (g.vmm_active && g.active_slots < g.decode_slots) {
                return true;
            }
        }
        return false;
    }

    static size_t group_unmappable_bytes_for_target(const group & g, int32_t target_slots, int32_t from_slots) {
        if (target_slots >= from_slots || g.vmm_granularity == 0) {
            return 0;
        }
        const size_t G = g.vmm_granularity;
        size_t freed = 0;
        for (size_t ip = 0; ip < g.bank_slot_bytes.size(); ++ip) {
            const size_t sb = g.bank_slot_bytes[ip];
            const size_t c_guard_begin = ((size_t) g.decode_slots * sb) / G;
            const size_t c_from_end    = std::min(c_guard_begin, (((size_t) from_slots * sb) + G - 1) / G);
            const size_t c_targ_end    = std::min(c_guard_begin, (((size_t) target_slots * sb) + G - 1) / G);
            if (c_from_end > c_targ_end) {
                freed += (c_from_end - c_targ_end) * G;
            }
        }
        return freed;
    }

    size_t shrink_for_prefill(size_t bytes_needed) {
        if (!elastic_enabled || bytes_needed == 0) {
            return 0;
        }
        const auto t0 = std::chrono::steady_clock::now();
        size_t total_freed = 0;
        size_t remaining = bytes_needed;

        for (size_t ig = 0; ig < groups.size() && remaining > 0; ++ig) {
            group & g = groups[ig];
            if (!g.vmm_active || g.vmm_banks.size() != g.banks.size()) {
                continue;
            }
            device & d = devices[g.id];
            if (d.cuda_api == nullptr || d.cuda_api->vmm_bank_set_active_slots == nullptr) {
                continue;
            }
            if (g.device_lru_dirty) {
                sync_device_to_host((int32_t) ig);
            }

            const int32_t min_slots = std::min<int32_t>(g.decode_slots, std::max<int32_t>(1, n_expert_used));
            if (g.active_slots <= min_slots) {
                continue;
            }

            const int32_t old_active = g.active_slots;
            int32_t lo = min_slots;
            int32_t hi = old_active - 1;
            int32_t target_slots = min_slots;
            if (group_unmappable_bytes_for_target(g, min_slots, old_active) >= remaining) {
                while (lo <= hi) {
                    const int32_t mid = lo + (hi - lo) / 2;
                    if (group_unmappable_bytes_for_target(g, mid, old_active) >= remaining) {
                        target_slots = mid;
                        lo = mid + 1; // keep as many slots as possible while still freeing >= remaining
                    } else {
                        hi = mid - 1;
                    }
                }
            }
            if (target_slots >= old_active) {
                continue;
            }

            // Score surviving [0, target_slots) ascending and tail [target_slots, old_active) descending
            auto score_slot = [&](int32_t s) -> float {
                const int32_t key = g.lru.key_of[s];
                if (key < 0) {
                    return -1.0f;
                }
                const int32_t il = g.lru.key_layer(key);
                return g.lru.decayed_crf(il, key);
            };
            struct slot_score {
                int32_t s;
                float   score;
            };
            std::vector<slot_score> surv;
            surv.reserve((size_t) target_slots);
            for (int32_t s = 0; s < target_slots; ++s) {
                surv.push_back({ s, score_slot(s) });
            }
            std::sort(surv.begin(), surv.end(), [](const slot_score & a, const slot_score & b) {
                return a.score != b.score ? a.score < b.score : a.s < b.s;
            });

            std::vector<slot_score> tail;
            for (int32_t s = target_slots; s < old_active; ++s) {
                if (g.lru.key_of[s] >= 0) {
                    tail.push_back({ s, score_slot(s) });
                }
            }
            std::sort(tail.begin(), tail.end(), [](const slot_score & a, const slot_score & b) {
                return a.score != b.score ? a.score > b.score : a.s < b.s;
            });

            auto record_displaced = [&](int32_t key, float sc) {
                if (key < 0) {
                    return;
                }
                const int32_t il = g.lru.key_layer(key);
                const int32_t ex = g.lru.key_expert(key);
                g.displaced_hot.push_back({ layers[il].idx_in_group, ex, sc });
                elastic_stats.displaced_recorded++;
            };

            size_t si = 0;
            size_t ti = 0;
            while (ti < tail.size() && si < surv.size()) {
                if (surv[si].score >= 0.0f && tail[ti].score <= surv[si].score) {
                    break;
                }
                const int32_t s_surv   = surv[si].s;
                const int32_t s_tail   = tail[ti].s;
                const int32_t old_key  = g.lru.key_of[s_surv];
                const int32_t tail_key = g.lru.key_of[s_tail];

                if (old_key >= 0) {
                    record_displaced(old_key, surv[si].score);
                    const int32_t old_il = g.lru.key_layer(old_key);
                    const int32_t old_ex = g.lru.key_expert(old_key);
                    g.lru.slot_map[old_il][old_ex] = g.lru.empty;
                    layers[old_il].n_cached_experts--;
                    layers[old_il].slot_map_dirty = true;
                    g.lru.n_filled--;
                }

                // D2D relocate tail slot -> surviving slot across all banks and scale banks
                for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                    ggml_tensor * bank = g.banks[ip];
                    ggml_reset(ctx_views.get());
                    ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], 1, bank->nb[1], bank->nb[2], (size_t) s_tail * bank->nb[2]);
                    ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], 1, bank->nb[1], bank->nb[2], (size_t) s_surv * bank->nb[2]);
                    ggml_backend_view_init(src_view);
                    ggml_backend_view_init(dst_view);
                    ggml_backend_tensor_copy_async(d.backend, d.backend, src_view, dst_view);

                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (ggml_tensor * sbank = g.scale_banks[ip][k]) {
                            ggml_reset(ctx_views.get());
                            ggml_tensor * s_src = ggml_view_2d(ctx_views.get(), sbank, sbank->ne[0], 1, sbank->nb[1], (size_t) s_tail * sbank->nb[1]);
                            ggml_tensor * s_dst = ggml_view_2d(ctx_views.get(), sbank, sbank->ne[0], 1, sbank->nb[1], (size_t) s_surv * sbank->nb[1]);
                            ggml_backend_view_init(s_src);
                            ggml_backend_view_init(s_dst);
                            ggml_backend_tensor_copy_async(d.backend, d.backend, s_src, s_dst);
                        }
                    }
                }

                const int32_t tail_il = g.lru.key_layer(tail_key);
                const int32_t tail_ex = g.lru.key_expert(tail_key);
                g.lru.key_of[s_surv] = tail_key;
                g.lru.key_of[s_tail] = -1;
                g.lw_resident[s_surv] = g.lw_resident[s_tail];
                g.lw_resident[s_tail] = 0;
                g.lru.slot_map[tail_il][tail_ex] = s_surv;
                layers[tail_il].slot_map_dirty = true;
                g.lru.move(s_surv, g.lru.class_of(tail_key));
                elastic_stats.relocated_experts++;

                si++;
                ti++;
            }

            // Evict remaining occupied tail slots
            for (; ti < tail.size(); ++ti) {
                const int32_t s_tail   = tail[ti].s;
                const int32_t tail_key = g.lru.key_of[s_tail];
                if (tail_key >= 0) {
                    record_displaced(tail_key, tail[ti].score);
                    const int32_t tail_il = g.lru.key_layer(tail_key);
                    const int32_t tail_ex = g.lru.key_expert(tail_key);
                    g.lru.slot_map[tail_il][tail_ex] = g.lru.empty;
                    layers[tail_il].n_cached_experts--;
                    layers[tail_il].slot_map_dirty = true;
                    g.lru.key_of[s_tail] = -1;
                    g.lw_resident[s_tail] = 0;
                    g.lru.n_filled--;
                }
            }

            // Unlink tail slots [target_slots, old_active) from LRU lists
            for (int32_t s = target_slots; s < old_active; ++s) {
                g.lru.unlink(s);
            }
            g.lru.n_slots  = target_slots;
            g.active_slots = target_slots;
            g.n_slots      = target_slots;

            // Keep displaced_hot deduplicated (max crf per expert) and bounded
            if (!g.displaced_hot.empty()) {
                std::sort(g.displaced_hot.begin(), g.displaced_hot.end(), [](const group::displaced_entry & a, const group::displaced_entry & b) {
                    if (a.layer_in_group != b.layer_in_group) return a.layer_in_group < b.layer_in_group;
                    if (a.expert != b.expert) return a.expert < b.expert;
                    return a.crf_score > b.crf_score;
                });
                size_t w = 0;
                for (size_t r = 0; r < g.displaced_hot.size(); ++r) {
                    if (w == 0 || g.displaced_hot[r].layer_in_group != g.displaced_hot[w - 1].layer_in_group ||
                            g.displaced_hot[r].expert != g.displaced_hot[w - 1].expert) {
                        g.displaced_hot[w++] = g.displaced_hot[r];
                    }
                }
                g.displaced_hot.resize(w);
                std::sort(g.displaced_hot.begin(), g.displaced_hot.end(), [](const group::displaced_entry & a, const group::displaced_entry & b) {
                    return a.crf_score > b.crf_score;
                });
                if (g.displaced_hot.size() > 512) {
                    g.displaced_hot.resize(512);
                }
            }

            // Sync slot maps and device_lru before unmapping physical pages
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                if (l.device_slot_map != nullptr && l.slot_map_dirty) {
                    ggml_backend_tensor_set_async(d.backend, l.device_slot_map, l.slot_map->data, 0, ggml_nbytes(l.slot_map));
                    l.slot_map_dirty = false;
                }
            }
            if (g.device_lru != nullptr && d.cuda_api->set_active_slots != nullptr) {
                d.cuda_api->set_active_slots(g.device_lru, target_slots);
                g.host_lru_dirty_for_device = true;
                sync_host_to_device((int32_t) ig);
            }

            ggml_backend_synchronize(d.backend);

            size_t before_mapped = 0;
            size_t after_mapped  = 0;
            for (size_t ip = 0; ip < g.vmm_banks.size(); ++ip) {
                size_t m0 = 0;
                if (d.cuda_api->vmm_bank_info != nullptr) {
                    d.cuda_api->vmm_bank_info(g.vmm_banks[ip], nullptr, &m0, nullptr, nullptr);
                }
                before_mapped += m0;
                int32_t achieved = target_slots;
                size_t m1 = 0;
                d.cuda_api->vmm_bank_set_active_slots(g.vmm_banks[ip], target_slots, &achieved, &m1);
                after_mapped += m1;
            }
            recompute_device_buf_size(g.id);

            const size_t freed = before_mapped > after_mapped ? before_mapped - after_mapped : 0;
            total_freed += freed;
            remaining = remaining > freed ? remaining - freed : 0;
            elastic_stats.shrink_count++;
        }

        const auto t1 = std::chrono::steady_clock::now();
        elastic_stats.last_shrink_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return total_freed;
    }

    bool expand_for_decode(size_t max_bytes_avail) {
        if (!elastic_enabled) {
            return true;
        }
        const auto t0 = std::chrono::steady_clock::now();
        bool all_full = true;
        size_t avail_rem = max_bytes_avail;

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (!g.vmm_active || g.vmm_banks.size() != g.banks.size() || g.active_slots >= g.decode_slots) {
                continue;
            }
            device & d = devices[g.id];
            if (d.cuda_api == nullptr || d.cuda_api->vmm_bank_set_active_slots == nullptr) {
                continue;
            }
            if (g.device_lru_dirty) {
                sync_device_to_host((int32_t) ig);
            }

            const int32_t old_active = g.active_slots;
            int32_t target_slots = g.decode_slots;
            if (max_bytes_avail != SIZE_MAX) {
                // Binary search largest target_slots whose extra mapped bytes fit in avail_rem
                int32_t lo = old_active;
                int32_t hi = g.decode_slots;
                target_slots = old_active;
                while (lo <= hi) {
                    const int32_t mid = lo + (hi - lo) / 2;
                    const size_t needed = group_unmappable_bytes_for_target(g, old_active, mid);
                    if (needed <= avail_rem) {
                        target_slots = mid;
                        lo = mid + 1;
                    } else {
                        hi = mid - 1;
                    }
                }
            }
            if (target_slots <= old_active) {
                all_full = false;
                continue;
            }

            size_t before_mapped = 0;
            int32_t min_achieved = target_slots;
            for (size_t ip = 0; ip < g.vmm_banks.size(); ++ip) {
                size_t m0 = 0;
                if (d.cuda_api->vmm_bank_info != nullptr) {
                    d.cuda_api->vmm_bank_info(g.vmm_banks[ip], nullptr, &m0, nullptr, nullptr);
                }
                before_mapped += m0;
                int32_t achieved = target_slots;
                size_t m1 = 0;
                d.cuda_api->vmm_bank_set_active_slots(g.vmm_banks[ip], target_slots, &achieved, &m1);
                min_achieved = std::min(min_achieved, achieved);
            }
            if (min_achieved < target_slots) {
                for (size_t ip = 0; ip < g.vmm_banks.size(); ++ip) {
                    int32_t achieved = min_achieved;
                    size_t m1 = 0;
                    d.cuda_api->vmm_bank_set_active_slots(g.vmm_banks[ip], min_achieved, &achieved, &m1);
                }
            }

            size_t after_mapped = 0;
            for (size_t ip = 0; ip < g.vmm_banks.size(); ++ip) {
                size_t m1 = 0;
                if (d.cuda_api->vmm_bank_info != nullptr) {
                    d.cuda_api->vmm_bank_info(g.vmm_banks[ip], nullptr, &m1, nullptr, nullptr);
                }
                after_mapped += m1;
            }
            if (avail_rem != SIZE_MAX) {
                const size_t consumed = after_mapped > before_mapped ? after_mapped - before_mapped : 0;
                avail_rem = avail_rem > consumed ? avail_rem - consumed : 0;
            }
            recompute_device_buf_size(g.id);

            if (min_achieved < g.decode_slots) {
                all_full = false;
            }
            if (min_achieved <= old_active) {
                continue;
            }

            for (int32_t s = old_active; s < min_achieved; ++s) {
                g.lru.key_of[s] = -1;
                g.lru.relink_head(s, 0);
            }
            g.lru.n_slots  = min_achieved;
            g.active_slots = min_achieved;
            g.n_slots      = min_achieved;

            if (g.device_lru != nullptr && d.cuda_api->set_active_slots != nullptr) {
                d.cuda_api->set_active_slots(g.device_lru, min_achieved);
            }

            // Async warm-refill top-256 displaced hot experts into newly mapped slots
            std::vector<int32_t> refill_li;
            std::vector<int32_t> refill_ex;
            std::vector<int32_t> refill_sl;
            constexpr size_t kMaxWarmRefill = 256;
            std::sort(g.displaced_hot.begin(), g.displaced_hot.end(), [](const group::displaced_entry & a, const group::displaced_entry & b) {
                return a.crf_score > b.crf_score;
            });

            size_t popped = 0;
            for (size_t di = 0; di < g.displaced_hot.size() && refill_li.size() < kMaxWarmRefill; ++di) {
                const auto & ent = g.displaced_hot[di];
                popped = di + 1;
                if (ent.layer_in_group < 0 || ent.layer_in_group >= (int32_t) g.layers.size()) {
                    continue;
                }
                const int32_t il = g.layers[ent.layer_in_group];
                const int32_t n_expert = (int32_t) g.ref[0]->ne[2];
                if (ent.expert < 0 || ent.expert >= n_expert) {
                    continue;
                }
                if (g.lru.slot_map[il][ent.expert] < g.active_slots) {
                    continue; // already resident
                }
                const int32_t free_s = g.lru.head[0];
                if (free_s < 0 || g.lru.key_of[free_s] >= 0) {
                    break; // no more empty slots
                }
                const int32_t key = g.lru.make_key(il, ent.expert);
                g.lru.key_of[free_s] = key;
                g.lru.slot_map[il][ent.expert] = free_s;
                if (g.lru.crf[key] < ent.crf_score) {
                    g.lru.crf[key] = ent.crf_score;
                }
                g.lru.last_use[key] = g.lru.clock[il];
                g.lru.n_filled++;
                layers[il].n_cached_experts++;
                layers[il].slot_map_dirty = true;
                g.lru.move(free_s, g.lru.class_of(key));

                refill_li.push_back(ent.layer_in_group);
                refill_ex.push_back(ent.expert);
                refill_sl.push_back(free_s);
            }
            if (popped > 0) {
                g.displaced_hot.erase(g.displaced_hot.begin(), g.displaced_hot.begin() + popped);
            }

            for (int32_t il : g.layers) {
                layer & l = layers[il];
                if (l.device_slot_map != nullptr && l.slot_map_dirty) {
                    ggml_backend_tensor_set_async(d.backend, l.device_slot_map, l.slot_map->data, 0, ggml_nbytes(l.slot_map));
                    l.slot_map_dirty = false;
                }
            }
            if (g.device_lru != nullptr) {
                g.host_lru_dirty_for_device = true;
                sync_host_to_device((int32_t) ig);
            }

            if (!refill_li.empty()) {
                if (g.device_lru != nullptr && d.cuda_api->warm_refill != nullptr) {
                    d.cuda_api->warm_refill(g.device_lru, d.backend, (int32_t) refill_li.size(),
                        refill_li.data(), refill_ex.data(), refill_sl.data());
                } else {
                    for (size_t ri = 0; ri < refill_li.size(); ++ri) {
                        const int32_t il = g.layers[refill_li[ri]];
                        const int32_t ex = refill_ex[ri];
                        const int32_t sl = refill_sl[ri];
                        const layer & l = layers[il];
                        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                            const ggml_tensor * w = l.experts[ip];
                            const size_t expert_size = w->nb[2];
                            ggml_backend_tensor_set_async(d.backend, g.banks[ip],
                                (const uint8_t *) w->data + (size_t) ex * expert_size,
                                (size_t) sl * expert_size, expert_size);
                            for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                                if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                                    const int64_t rows = g.scale_rows[ip][k];
                                    const size_t scale_size = (size_t) rows * sizeof(float);
                                    ggml_backend_tensor_set_async(d.backend, scale_bank,
                                        l.scales[ip][k].data() + (size_t) ex * rows,
                                        (size_t) sl * scale_size, scale_size);
                                }
                            }
                        }
                    }
                }
                elastic_stats.warm_refilled += refill_li.size();
            }
            elastic_stats.expand_count++;
        }

        const auto t1 = std::chrono::steady_clock::now();
        elastic_stats.last_expand_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return all_full;
    }

    llama_moe_cache_elastic_stats get_elastic_stats() const {
        llama_moe_cache_elastic_stats out;
        out.elastic_enabled    = elastic_enabled;
        out.shrink_count       = elastic_stats.shrink_count;
        out.expand_count       = elastic_stats.expand_count;
        out.relocated_experts  = elastic_stats.relocated_experts;
        out.displaced_recorded = elastic_stats.displaced_recorded;
        out.warm_refilled      = elastic_stats.warm_refilled;
        out.last_shrink_ms     = elastic_stats.last_shrink_ms;
        out.last_expand_ms     = elastic_stats.last_expand_ms;
        for (const group & g : groups) {
            out.decode_slots += g.decode_slots;
            out.active_slots += g.active_slots;
            if (g.vmm_active) {
                out.vmm_active = true;
                if (g.vmm_granularity > out.vmm_granularity) {
                    out.vmm_granularity = g.vmm_granularity;
                }
            }
            const device & d = devices[g.id];
            if (d.cuda_api != nullptr && d.cuda_api->vmm_bank_info != nullptr) {
                for (void * vb : g.vmm_banks) {
                    size_t res_b = 0;
                    size_t map_b = 0;
                    if (vb != nullptr && d.cuda_api->vmm_bank_info(vb, &res_b, &map_b, nullptr, nullptr)) {
                        out.reserved_bytes += res_b;
                        out.mapped_bytes   += map_b;
                    }
                }
            }
        }
        return out;
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, int32_t elastic_mode) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share, elastic_mode)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    const int64_t n_tokens = selected_experts->ne[1];
    const int64_t n_used   = selected_experts->ne[0];
    const bool all_cached  = pimpl->is_all_cached(il);
    const float eff_share  = cpu_part ? pimpl->effective_cpu_share(il, n_tokens) : 0.0f;
    ggml_tensor * cpu_map  = (!all_cached && cpu_part && eff_share > 0.0f) ? pimpl->get_cpu_map(il, n_tokens) : nullptr;

    const bool use_device_lru = !all_cached && pimpl->can_use_device_lru(il, n_tokens, n_used, cpu_map != nullptr);
    ggml_tensor * slot_map = use_device_lru ? nullptr : pimpl->get_slot_map(il, n_tokens, n_used, cpu_map != nullptr);
    if (!use_device_lru && slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    if (n_tokens <= impl::max_batch) {
        auto & gr = const_cast<impl *>(pimpl.get())->groups[pimpl->layers[il].ig];
        if (gr.has_lw_resident) {
            std::fill(gr.lw_resident.begin(), gr.lw_resident.end(), 0);
            gr.has_lw_resident = false;
        }
    }
    if (n_tokens > 32) {
        pimpl->stats_io.wide64_lookups++;
    }

    if (use_device_lru) {
        const auto & l  = pimpl->layers[il];
        const auto & gr = pimpl->groups[l.ig];
        const auto * api = pimpl->devices[gr.id].cuda_api;
        if (gr.host_lru_dirty_for_device) {
            const_cast<impl *>(pimpl.get())->sync_host_to_device(l.ig);
        }
        const void * layer_ctx = api->get_layer_ctx(gr.device_lru, l.idx_in_group);
        const char * op_id     = api->op_id();
        if (layer_ctx != nullptr && op_id != nullptr) {
            ggml_tensor * slots = ggml_custom_4d(
                ctx0, GGML_TYPE_I32,
                1, ggml_nelements(ids), 1, 1,
                &ids, 1,
                /*fun=*/nullptr, 1, const_cast<char *>(op_id));
            static_assert(sizeof(layer_ctx) <= (GGML_MAX_OP_PARAMS - GGML_INTERNAL_OP_PARAMS * sizeof(int32_t)),
                "layer_ctx does not fit in GGML_INTERNAL_OP_PARAMS");
            std::memcpy(&slots->op_params[GGML_INTERNAL_OP_PARAMS], &layer_ctx, sizeof(layer_ctx));
            if (ggml_backend_supports_op(pimpl->backend(il), slots)) {
                ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
                g.cb(slots, "ffn_moe_slots", il);
                pimpl->layers[il].n_used = (int32_t) n_used;
                const_cast<impl *>(pimpl.get())->groups[l.ig].device_lru_dirty = true;
                pimpl->stats_io.device_lru_lookups++;
                pimpl->stats_io.zero_split_lookups++;
                ggml_build_forward_expand(g.gf, slots);
                return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), nullptr };
            }
        }
        // Fallback to host slot_map if custom op is unsupported
        slot_map = pimpl->get_slot_map(il, n_tokens, n_used, cpu_map != nullptr);
        if (slot_map == nullptr) {
            return {};
        }
    }

    if (!all_cached && pimpl->groups[pimpl->layers[il].ig].device_lru_dirty) {
        const_cast<impl *>(pimpl.get())->sync_device_to_host(pimpl->layers[il].ig);
        slot_map = pimpl->get_slot_map(il, n_tokens, n_used, cpu_map != nullptr);
        if (slot_map == nullptr) {
            return {};
        }
    }

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) n_used;
    if (all_cached) {
        pimpl->stats_io.zero_split_lookups++;
    }

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
    return pimpl->get_scales(w, kind);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

void llama_moe_cache::set_lw_policy(llama_lw_cache_policy policy) {
    pimpl->lw_policy = policy;
}

llama_lw_cache_policy llama_moe_cache::get_lw_policy() const {
    return pimpl->lw_policy;
}

size_t llama_moe_cache::lw_prepare(ggml_backend_t bc, llama_lw_cache_policy policy) {
    return pimpl->lw_prepare(bc, policy);
}

int64_t llama_moe_cache::copy_or_admit_experts(
        ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst,
        int64_t e, int64_t last, size_t * out_admitted, size_t * out_h2d_bytes) {
    return pimpl->copy_or_admit_experts(backend, w, dst, e, last, out_admitted, out_h2d_bytes);
}

void llama_moe_cache::lw_finish(ggml_backend_t bc) {
    pimpl->lw_finish(bc);
}

llama_moe_cache_lw_stats llama_moe_cache::get_lw_stats() const {
    return pimpl->get_lw_stats();
}

int32_t llama_moe_cache::get_expert_slot(int32_t il, int32_t e) const {
    return pimpl->get_expert_slot(il, e);
}

float llama_moe_cache::get_expert_crf(int32_t il, int32_t e) const {
    return pimpl->get_expert_crf(il, e);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}

llama_moe_cache_stats llama_moe_cache::get_stats() const {
    llama_moe_cache_stats out;
    out.hits_small         = pimpl->stats_small.hits;
    out.misses_small       = pimpl->stats_small.misses;
    out.cpu_small          = pimpl->stats_small.cpu;
    out.bytes_small        = pimpl->stats_small.bytes;
    out.hits_large         = pimpl->stats_large.hits;
    out.misses_large       = pimpl->stats_large.misses;
    out.cpu_large          = pimpl->stats_large.cpu;
    out.bytes_large        = pimpl->stats_large.bytes;
    out.copy_hits          = pimpl->stats_copy.hits;
    out.copy_bytes         = pimpl->stats_copy.bytes;
    out.sync_calls         = pimpl->stats_io.sync_calls;
    out.d2h_sel_bytes      = pimpl->stats_io.d2h_sel_bytes;
    out.h2d_slot_map_bytes = pimpl->stats_io.h2d_slot_map_bytes;
    out.d2d_slot_map_bytes = pimpl->stats_io.d2d_slot_map_bytes;
    out.zero_split_lookups = pimpl->stats_io.zero_split_lookups;
    out.device_lru_lookups = pimpl->stats_io.device_lru_lookups;
    out.wide64_lookups     = pimpl->stats_io.wide64_lookups;
    out.cpu_share_prefill  = pimpl->cpu_share_prefill;
    out.cpu_share_decode   = pimpl->cpu_share_decode;
    out.last_cpu_share     = pimpl->last_cpu_share;
    for (const auto & g : pimpl->groups) {
        if (g.device_lru != nullptr && pimpl->devices[g.id].cuda_api != nullptr) {
            cuda_moe_cache_stats st{};
            if (pimpl->devices[g.id].cuda_api->get_stats(g.device_lru, &st)) {
                out.device_lru_hits   += (size_t) st.hits;
                out.device_lru_misses += (size_t) st.misses;
                out.device_lru_bytes  += (size_t) st.bytes_uploaded;
            }
        }
    }
    for (const auto & d : pimpl->devices) {
        if (d.cuda_api != nullptr) {
            out.cuda_graphs += d.cuda_api->get_cuda_graph_count(d.backend);
        }
    }
    return out;
}

bool llama_moe_cache::is_elastic() const {
    return pimpl->is_elastic();
}

bool llama_moe_cache::is_shrunk() const {
    return pimpl->is_shrunk();
}

size_t llama_moe_cache::shrink_for_prefill(size_t bytes_needed) {
    return pimpl->shrink_for_prefill(bytes_needed);
}

bool llama_moe_cache::expand_for_decode(size_t max_bytes_avail) {
    return pimpl->expand_for_decode(max_bytes_avail);
}

llama_moe_cache_elastic_stats llama_moe_cache::get_elastic_stats() const {
    return pimpl->get_elastic_stats();
}
