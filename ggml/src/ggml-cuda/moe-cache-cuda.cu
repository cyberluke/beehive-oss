#include "moe-cache-cuda.cuh"
#include "ggml-backend-impl.h"
#include "graph.cuh"

#include <algorithm>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace {

constexpr int32_t kMaxDeviceExperts = 4096;
constexpr int32_t kMaxDeviceUniq    = 2048;

struct MoeLruMissPair {
    int32_t expert;
    int32_t slot;
};

struct MoeLruCopyDescDevice {
    const uint8_t * host_dev_ptr;
    uint8_t       * dev_bank;
    size_t          item_bytes;
};

struct MoeLruLayerCtx;

struct MoeLruGroupState {
    int32_t device = 0;
    int32_t fill_ctas = 64;
    int32_t n_layers = 0;
    int32_t n_expert = 0;
    int32_t max_slots = 0;
    int32_t n_slots = 0;
    int32_t max_unique = 0;

    int32_t  * d_key_to_slot = nullptr; // [n_layers * n_expert]
    int32_t  * d_slot_to_key = nullptr; // [max_slots]
    uint64_t * d_slot_stamp  = nullptr; // [max_slots]
    uint64_t * d_clock       = nullptr; // [1]
    int32_t  * d_n_slots     = nullptr; // [1] live active_slots for CUDA Graph compatibility
    MoeLruMissPair * d_miss_pairs = nullptr; // [max_unique]
    int32_t  * d_n_miss      = nullptr; // [1]
    ggml_cuda_moe_cache_stats * d_stats = nullptr; // [1]
    MoeLruCopyDescDevice * d_descs = nullptr;

    MoeLruMissPair * d_refill_pairs = nullptr;
    MoeLruMissPair * h_refill_pairs = nullptr;
    int32_t refill_cap = 0;

    std::vector<MoeLruLayerCtx> layer_ctxs;
    std::vector<void *> registered_host_ptrs;
    std::vector<void *> staged_host_ptrs;
};

struct MoeLruLayerCtx {
    MoeLruGroupState * group = nullptr;
    int32_t layer_in_group = 0;
    int32_t n_descs = 0;
    uint64_t expert_total_bytes = 0;
    const MoeLruCopyDescDevice * d_layer_descs = nullptr;
};

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Single-CTA CUDA-Graph-safe in-graph LRU admission & slot output kernel.
// Deduplicates `ids[0..n_ids-1]`, stamps active hits so none are evicted,
// selects LRU victims across [0..n_slots-1] using cooperative 256-thread min reduction,
// updates device_slot_map tables, emits miss pairs, and writes `slots_out[0..n_ids-1]`.
__global__ void __launch_bounds__(256) k_moe_lru_admit(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ slots_out,
        int32_t layer_in_group,
        int32_t n_expert,
        const int32_t * __restrict__ d_n_slots,
        int32_t n_ids,
        int32_t max_unique,
        uint64_t expert_total_bytes,
        int32_t * __restrict__ d_key_to_slot,
        int32_t * __restrict__ d_slot_to_key,
        uint64_t * __restrict__ d_slot_stamp,
        uint64_t * __restrict__ d_clock,
        MoeLruMissPair * __restrict__ d_miss_pairs,
        int32_t * __restrict__ d_n_miss,
        ggml_cuda_moe_cache_stats * __restrict__ d_stats) {
    const int32_t n_slots = *d_n_slots;
    __shared__ uint32_t s_seen_bits[kMaxDeviceExperts / 32];
    __shared__ int32_t  s_uniq[kMaxDeviceUniq];
    __shared__ uint64_t s_red_ts[8];
    __shared__ int32_t  s_red_s[8];
    __shared__ uint64_t s_step_stamp;
    __shared__ int32_t  s_n_uniq;
    __shared__ int32_t  s_n_miss;
    __shared__ int32_t  s_n_hit;

    const int tid = threadIdx.x;
    for (int i = tid; i < kMaxDeviceExperts / 32; i += 256) {
        s_seen_bits[i] = 0;
    }
    if (tid == 0) {
        s_n_uniq = 0;
        s_n_miss = 0;
        s_n_hit  = 0;
        *d_n_miss = 0;
    }
    __syncthreads();

    if (n_ids <= 0) {
        return;
    }

    for (int i = tid; i < n_ids; i += 256) {
        const int32_t e = ids[i];
        if (e >= 0 && e < n_expert && e < kMaxDeviceExperts) {
            atomicOr(&s_seen_bits[e >> 5], 1u << (e & 31));
        }
    }
    __syncthreads();

    const int32_t layer_base = layer_in_group * n_expert;

    if (tid == 0) {
        int32_t nu = 0;
        const int32_t n_words = (min(n_expert, kMaxDeviceExperts) + 31) >> 5;
        for (int32_t w = 0; w < n_words; ++w) {
            uint32_t bits = s_seen_bits[w];
            while (bits != 0u) {
                const int32_t b = __ffs(bits) - 1;
                bits &= (bits - 1u);
                const int32_t e = (w << 5) + b;
                if (e < n_expert && nu < kMaxDeviceUniq) {
                    s_uniq[nu++] = e;
                }
            }
        }
        s_n_uniq = nu;

        const uint64_t step_stamp = ++(*d_clock);
        s_step_stamp = step_stamp;

        // Pass 1: touch all hits before victim search so no expert in this layer+batch can be evicted
        int32_t hits = 0;
        for (int32_t u = 0; u < nu; ++u) {
            const int32_t k  = layer_base + s_uniq[u];
            const int32_t sl = d_key_to_slot[k];
            if (sl >= 0) {
                d_slot_stamp[sl] = step_stamp;
                hits++;
            }
        }
        s_n_hit = hits;
    }
    __syncthreads();

    const int32_t  nu         = s_n_uniq;
    const uint64_t step_stamp = s_step_stamp;

    // Pass 2: admit misses into LRU victim slots using cooperative 256-thread min-(stamp, slot) reduction
    for (int32_t u = 0; u < nu; ++u) {
        const int32_t e = s_uniq[u];
        const int32_t k = layer_base + e;
        const bool is_miss = (d_key_to_slot[k] < 0);

        if (is_miss) {
            uint64_t best_ts = 0xFFFFFFFFFFFFFFFFull;
            int32_t  best_s  = -1;
            for (int32_t s = tid; s < n_slots; s += 256) {
                const uint64_t ts = d_slot_stamp[s];
                if (ts < step_stamp) {
                    if (ts < best_ts || (ts == best_ts && (best_s < 0 || s < best_s))) {
                        best_ts = ts;
                        best_s  = s;
                    }
                }
            }

            for (int offset = 16; offset > 0; offset >>= 1) {
                const uint64_t o_ts = __shfl_down_sync(0xFFFFFFFFu, best_ts, offset);
                const int32_t  o_s  = __shfl_down_sync(0xFFFFFFFFu, best_s,  offset);
                if (o_s >= 0 && (o_ts < best_ts || (o_ts == best_ts && (best_s < 0 || o_s < best_s)))) {
                    best_ts = o_ts;
                    best_s  = o_s;
                }
            }

            const int warp_id = tid >> 5;
            const int lane_id = tid & 31;
            if (lane_id == 0) {
                s_red_ts[warp_id] = best_ts;
                s_red_s[warp_id]  = best_s;
            }
            __syncthreads();

            if (tid == 0) {
                uint64_t g_ts = 0xFFFFFFFFFFFFFFFFull;
                int32_t  g_s  = -1;
                for (int w = 0; w < 8; ++w) {
                    const uint64_t w_ts = s_red_ts[w];
                    const int32_t  w_s  = s_red_s[w];
                    if (w_s >= 0 && (w_ts < g_ts || (w_ts == g_ts && (g_s < 0 || w_s < g_s)))) {
                        g_ts = w_ts;
                        g_s  = w_s;
                    }
                }
                if (g_s >= 0) {
                    const int32_t old_k = d_slot_to_key[g_s];
                    if (old_k >= 0) {
                        d_key_to_slot[old_k] = -1;
                    }
                    d_slot_to_key[g_s] = k;
                    d_key_to_slot[k]   = g_s;
                    d_slot_stamp[g_s]  = step_stamp;
                    if (s_n_miss < max_unique) {
                        const int32_t m_idx = s_n_miss++;
                        d_miss_pairs[m_idx] = { e, g_s };
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        *d_n_miss = s_n_miss;
        if (d_stats != nullptr) {
            if (s_n_hit > 0) {
                atomicAdd((unsigned long long *) &d_stats->hits, (unsigned long long) s_n_hit);
            }
            if (s_n_miss > 0) {
                atomicAdd((unsigned long long *) &d_stats->misses, (unsigned long long) s_n_miss);
                atomicAdd((unsigned long long *) &d_stats->bytes_uploaded,
                          (unsigned long long) s_n_miss * (unsigned long long) expert_total_bytes);
            }
        }
    }

    for (int i = tid; i < n_ids; i += 256) {
        const int32_t e = ids[i];
        int32_t sl = 0;
        if (e >= 0 && e < n_expert) {
            sl = d_key_to_slot[layer_base + e];
            if (sl < 0) {
                sl = 0;
            }
        }
        slots_out[i] = sl;
    }
    ggml_cuda_pdl_lc();
}

// Persistent PCIe coalesced uint4 filler: fast-exits when *d_n_miss == 0 (~1 us inside CUDA Graph).
__global__ void __launch_bounds__(256, 4) k_moe_pcie_fill(
        const MoeLruMissPair * __restrict__ miss_pairs,
        const int32_t * __restrict__ d_n_miss,
        const MoeLruCopyDescDevice * __restrict__ descs,
        int32_t n_descs) {
    ggml_cuda_pdl_sync();
    const int32_t n_miss = *d_n_miss;
    if (n_miss <= 0) {
        return;
    }

    const size_t stride = (size_t) gridDim.x * blockDim.x;
    const size_t tid_g  = (size_t) blockIdx.x * blockDim.x + threadIdx.x;

    for (int32_t m = 0; m < n_miss; ++m) {
        const MoeLruMissPair mp = miss_pairs[m];
        for (int32_t d = 0; d < n_descs; ++d) {
            const MoeLruCopyDescDevice desc = descs[d];
            const uint8_t * src_b = desc.host_dev_ptr + (size_t) mp.expert * desc.item_bytes;
            uint8_t       * dst_b = desc.dev_bank     + (size_t) mp.slot   * desc.item_bytes;
            const size_t nbytes = desc.item_bytes;

            if ((((uintptr_t) src_b | (uintptr_t) dst_b) & 15u) == 0u) {
                const size_t nvec  = nbytes >> 4;
                const uint4 * src_v = (const uint4 *) src_b;
                uint4       * dst_v = (uint4 *) dst_b;
                for (size_t v = tid_g; v < nvec; v += stride) {
                    dst_v[v] = __ldcs(src_v + v);
                }
                const size_t tail0 = nvec << 4;
                for (size_t i = tail0 + tid_g; i < nbytes; i += stride) {
                    dst_b[i] = src_b[i];
                }
            } else if ((((uintptr_t) src_b | (uintptr_t) dst_b) & 3u) == 0u) {
                const size_t nvec     = nbytes >> 2;
                const uint32_t * src_v = (const uint32_t *) src_b;
                uint32_t       * dst_v = (uint32_t *) dst_b;
                for (size_t v = tid_g; v < nvec; v += stride) {
                    dst_v[v] = __ldcs(src_v + v);
                }
                const size_t tail0 = nvec << 2;
                for (size_t i = tail0 + tid_g; i < nbytes; i += stride) {
                    dst_b[i] = src_b[i];
                }
            } else {
                for (size_t i = tid_g; i < nbytes; i += stride) {
                    dst_b[i] = src_b[i];
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_pcie_fill_slice(
        const MoeLruMissPair * __restrict__ miss_pairs,
        int32_t n_miss,
        const MoeLruCopyDescDevice * __restrict__ descs,
        int32_t n_descs) {
    if (n_miss <= 0) {
        return;
    }

    const size_t stride = (size_t) gridDim.x * blockDim.x;
    const size_t tid_g  = (size_t) blockIdx.x * blockDim.x + threadIdx.x;

    for (int32_t m = 0; m < n_miss; ++m) {
        const MoeLruMissPair mp = miss_pairs[m];
        for (int32_t d = 0; d < n_descs; ++d) {
            const MoeLruCopyDescDevice desc = descs[d];
            const uint8_t * src_b = desc.host_dev_ptr + (size_t) mp.expert * desc.item_bytes;
            uint8_t       * dst_b = desc.dev_bank     + (size_t) mp.slot   * desc.item_bytes;
            const size_t nbytes = desc.item_bytes;

            if ((((uintptr_t) src_b | (uintptr_t) dst_b) & 15u) == 0u) {
                const size_t nvec  = nbytes >> 4;
                const uint4 * src_v = (const uint4 *) src_b;
                uint4       * dst_v = (uint4 *) dst_b;
                for (size_t v = tid_g; v < nvec; v += stride) {
                    dst_v[v] = __ldcs(src_v + v);
                }
                const size_t tail0 = nvec << 4;
                for (size_t i = tail0 + tid_g; i < nbytes; i += stride) {
                    dst_b[i] = src_b[i];
                }
            } else if ((((uintptr_t) src_b | (uintptr_t) dst_b) & 3u) == 0u) {
                const size_t nvec     = nbytes >> 2;
                const uint32_t * src_v = (const uint32_t *) src_b;
                uint32_t       * dst_v = (uint32_t *) dst_b;
                for (size_t v = tid_g; v < nvec; v += stride) {
                    dst_v[v] = __ldcs(src_v + v);
                }
                const size_t tail0 = nvec << 2;
                for (size_t i = tail0 + tid_g; i < nbytes; i += stride) {
                    dst_b[i] = src_b[i];
                }
            } else {
                for (size_t i = tid_g; i < nbytes; i += stride) {
                    dst_b[i] = src_b[i];
                }
            }
        }
    }
}

struct VmmRange {
    int device = 0;
    int physical_device = 0;
    bool uses_vmm = false;
    size_t granularity = 2u << 20;
    size_t total_bytes = 0;
    size_t reserved_bytes = 0;
    size_t slot_bytes = 0;
    int32_t decode_slots = 0;
    int32_t guard_slots = 0;
    int32_t active_slots = 0;
    size_t mapped_bytes = 0;
    CUdeviceptr base_va = 0;
    void * fallback_ptr = nullptr;
    std::vector<uint8_t> chunk_mapped;
    std::vector<CUmemAccessDesc> access_descs;

    bool map_chunk_run(size_t c0, size_t c1) {
        if (c0 >= c1) {
            return true;
        }
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = physical_device;

        size_t mapped_end = c0;
        for (size_t c = c0; c < c1; ++c) {
            CUmemGenericAllocationHandle handle = 0;
            if (cuMemCreate(&handle, granularity, &prop, 0) != CUDA_SUCCESS) {
                break;
            }
            const CUdeviceptr ptr = (CUdeviceptr)((char *) base_va + c * granularity);
            if (cuMemMap(ptr, granularity, 0, handle, 0) != CUDA_SUCCESS) {
                (void) cuMemRelease(handle);
                break;
            }
            (void) cuMemRelease(handle);
            mapped_end = c + 1;
        }
        if (mapped_end > c0) {
            const CUdeviceptr run_ptr = (CUdeviceptr)((char *) base_va + c0 * granularity);
            const size_t run_bytes = (mapped_end - c0) * granularity;
            if (cuMemSetAccess(run_ptr, run_bytes, access_descs.data(), access_descs.size()) != CUDA_SUCCESS) {
                for (size_t c = c0; c < mapped_end; ++c) {
                    (void) cuMemUnmap((CUdeviceptr)((char *) base_va + c * granularity), granularity);
                }
                return false;
            }
            for (size_t c = c0; c < mapped_end; ++c) {
                chunk_mapped[c] = 1;
            }
            mapped_bytes += run_bytes;
        }
        return mapped_end == c1;
    }

    bool init(int dev, size_t bytes, size_t slot_b, int32_t dec_slots, int32_t grd_slots, bool allow_vmm) {
        const auto & info = ggml_cuda_info();
        device          = dev;
        physical_device = info.devices[dev].physical_device;
        total_bytes     = bytes;
        slot_bytes      = slot_b;
        decode_slots    = dec_slots;
        guard_slots     = grd_slots;
        ggml_cuda_set_device(device);

#if defined(GGML_USE_VMM)
        if (allow_vmm && info.devices[dev].vmm) {
            granularity    = std::max<size_t>(info.devices[dev].vmm_granularity, 1u);
            reserved_bytes = granularity * ((total_bytes + granularity - 1) / granularity);
            if (cuMemAddressReserve(&base_va, reserved_bytes, granularity, 0, 0) == CUDA_SUCCESS) {
                uses_vmm = true;
                chunk_mapped.assign(reserved_bytes / granularity, 0);

                bool use_peer_access = (std::getenv("GGML_CUDA_P2P") != nullptr);
#if defined(GGML_USE_NCCL)
                use_peer_access = true;
#endif
                if (use_peer_access) {
                    bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                    for (int id = 0; id < info.device_count; ++id) {
                        const int id_phys = info.devices[id].physical_device;
                        if (id_phys != physical_device) {
                            int can_access = 0;
                            if (cudaDeviceCanAccessPeer(&can_access, id_phys, physical_device) != cudaSuccess || !can_access) {
                                (void) cudaGetLastError();
                                continue;
                            }
                        }
                        if (physical_seen[id_phys]) {
                            continue;
                        }
                        physical_seen[id_phys] = true;
                        CUmemAccessDesc acc = {};
                        acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                        acc.location.id   = id_phys;
                        acc.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                        access_descs.push_back(acc);
                    }
                }
                if (access_descs.empty()) {
                    CUmemAccessDesc acc = {};
                    acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    acc.location.id   = physical_device;
                    acc.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(acc);
                }

                if (!map_chunk_run(0, chunk_mapped.size())) {
                    destroy();
                    return false;
                }
                active_slots = decode_slots;
                return true;
            }
        }
#else
        GGML_UNUSED(allow_vmm);
        GGML_UNUSED(info);
#endif
        uses_vmm = false;
        reserved_bytes = total_bytes;
        if (cudaMalloc(&fallback_ptr, total_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            fallback_ptr = nullptr;
            return false;
        }
        mapped_bytes = total_bytes;
        active_slots = decode_slots;
        return true;
    }

    void * data_ptr() const {
        return uses_vmm ? reinterpret_cast<void *>(base_va) : fallback_ptr;
    }

    void destroy() {
        ggml_cuda_set_device(device);
        if (uses_vmm) {
            if (base_va != 0) {
                (void) cudaDeviceSynchronize();
                for (size_t c = 0; c < chunk_mapped.size(); ++c) {
                    if (chunk_mapped[c]) {
                        (void) cuMemUnmap((CUdeviceptr)((char *) base_va + c * granularity), granularity);
                        chunk_mapped[c] = 0;
                    }
                }
                (void) cuMemAddressFree(base_va, reserved_bytes);
                base_va = 0;
            }
            chunk_mapped.clear();
            mapped_bytes = 0;
        } else if (fallback_ptr != nullptr) {
            (void) cudaFree(fallback_ptr);
            fallback_ptr = nullptr;
            mapped_bytes = 0;
        }
    }

    bool set_active_slots(int32_t target_slots, int32_t * out_achieved_slots, size_t * out_mapped_bytes) {
        target_slots = std::clamp<int32_t>(target_slots, 0, decode_slots);
        if (!uses_vmm) {
            active_slots = target_slots;
            if (out_achieved_slots) *out_achieved_slots = active_slots;
            if (out_mapped_bytes)   *out_mapped_bytes   = mapped_bytes;
            return true;
        }

        ggml_cuda_set_device(device);
        const size_t G = granularity;
        const size_t n_chunks = chunk_mapped.size();
        const size_t active_bytes = (size_t) target_slots * slot_bytes;
        const size_t guard_start_bytes = (size_t) decode_slots * slot_bytes;
        const size_t c_active_end  = std::min(n_chunks, (active_bytes + G - 1) / G);
        const size_t c_guard_begin = std::min(n_chunks, guard_start_bytes / G);

        // 1. Unmap any mapped chunks in [c_active_end, c_guard_begin)
        if (c_active_end < c_guard_begin) {
            bool any_to_unmap = false;
            for (size_t c = c_active_end; c < c_guard_begin; ++c) {
                if (chunk_mapped[c]) {
                    any_to_unmap = true;
                    break;
                }
            }
            if (any_to_unmap) {
                CUDA_CHECK(cudaDeviceSynchronize());
                for (size_t c = c_active_end; c < c_guard_begin; ++c) {
                    if (chunk_mapped[c]) {
                        CU_CHECK(cuMemUnmap((CUdeviceptr)((char *) base_va + c * G), G));
                        chunk_mapped[c] = 0;
                        mapped_bytes -= G;
                    }
                }
            }
        }

        // 2. Ensure [0, c_active_end) and [c_guard_begin, n_chunks) are mapped
        int32_t achieved = target_slots;
        auto ensure_mapped = [&](size_t r0, size_t r1, bool clamp_on_oom) -> bool {
            size_t c = r0;
            while (c < r1) {
                if (chunk_mapped[c]) {
                    c++;
                    continue;
                }
                size_t c_end = c + 1;
                while (c_end < r1 && !chunk_mapped[c_end]) {
                    c_end++;
                }
                if (!map_chunk_run(c, c_end)) {
                    if (clamp_on_oom) {
                        size_t first_unmapped = c;
                        while (first_unmapped < c_end && chunk_mapped[first_unmapped]) {
                            first_unmapped++;
                        }
                        const size_t max_bytes = first_unmapped * G;
                        achieved = slot_bytes > 0
                            ? std::min<int32_t>(target_slots, (int32_t) (max_bytes / slot_bytes))
                            : 0;
                    }
                    return false;
                }
                c = c_end;
            }
            return true;
        };

        const bool ok_guard  = ensure_mapped(c_guard_begin, n_chunks, false);
        const bool ok_active = ensure_mapped(0, c_active_end, true);
        active_slots = achieved;
        if (out_achieved_slots) *out_achieved_slots = active_slots;
        if (out_mapped_bytes)   *out_mapped_bytes   = mapped_bytes;
        return ok_guard && ok_active && (achieved == target_slots);
    }
};

static bool resolve_host_device_ptr(
        const ggml_cuda_moe_cache_copy_desc & desc,
        int32_t n_expert,
        std::unordered_map<const void *, void *> & buf_dev_cache,
        MoeLruGroupState * st,
        const uint8_t ** out_dev_ptr) {
    *out_dev_ptr = nullptr;
    if (desc.host_ptr == nullptr || desc.item_bytes == 0) {
        return false;
    }
    const size_t total_bytes = (size_t) n_expert * desc.item_bytes;

    // 1. Check if pointer is already pinned / device-accessible
    {
        cudaPointerAttributes attr{};
        cudaError_t err = cudaPointerGetAttributes(&attr, desc.host_ptr);
        if (err == cudaSuccess) {
            if ((attr.type == cudaMemoryTypeHost || attr.type == cudaMemoryTypeManaged) && attr.devicePointer != nullptr) {
                *out_dev_ptr = (const uint8_t *) attr.devicePointer;
                return true;
            }
        } else {
            (void) cudaGetLastError();
        }
    }

    // 2. For small auxiliary buffers (e.g. scales), stage in dedicated pinned host memory to avoid heap page-overlap
    if (desc.allow_stage && total_bytes <= (64ull << 20)) {
        void * staged_host = nullptr;
        if (cudaHostAlloc(&staged_host, total_bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
            std::memcpy(staged_host, desc.host_ptr, total_bytes);
            void * dev_ptr = nullptr;
            if (cudaHostGetDevicePointer(&dev_ptr, staged_host, 0) == cudaSuccess && dev_ptr != nullptr) {
                st->staged_host_ptrs.push_back(staged_host);
                *out_dev_ptr = (const uint8_t *) dev_ptr;
                return true;
            }
            (void) cudaGetLastError();
            (void) cudaFreeHost(staged_host);
        } else {
            (void) cudaGetLastError();
        }
    }

    // 3. Try registering the owning ggml_backend_buffer once (covers all expert tensors in that buffer cleanly)
    if (desc.host_buf_base != nullptr && desc.host_buf_size > 0) {
        auto it = buf_dev_cache.find(desc.host_buf_base);
        if (it == buf_dev_cache.end()) {
            void * base_dev = nullptr;
            cudaError_t reg_err = cudaHostRegister(
                desc.host_buf_base, desc.host_buf_size,
                cudaHostRegisterMapped | cudaHostRegisterPortable | cudaHostRegisterReadOnly);
            if (reg_err == cudaSuccess) {
                st->registered_host_ptrs.push_back(desc.host_buf_base);
            } else {
                (void) cudaGetLastError();
            }
            if (reg_err == cudaSuccess || reg_err == cudaErrorHostMemoryAlreadyRegistered) {
                if (cudaHostGetDevicePointer(&base_dev, desc.host_buf_base, 0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    base_dev = nullptr;
                }
            }
            it = buf_dev_cache.emplace(desc.host_buf_base, base_dev).first;
        }
        if (it->second != nullptr) {
            const ptrdiff_t off = (const uint8_t *) desc.host_ptr - (const uint8_t *) desc.host_buf_base;
            if (off >= 0 && (size_t) off + total_bytes <= desc.host_buf_size) {
                *out_dev_ptr = (const uint8_t *) it->second + off;
                return true;
            }
        }
    }

    // 4. Fallback: page-aligned per-tensor registration
    {
        const uintptr_t addr   = (uintptr_t) desc.host_ptr;
        const uintptr_t p0     = addr & ~uintptr_t(4095);
        const uintptr_t p1     = (addr + total_bytes + 4095) & ~uintptr_t(4095);
        const size_t    p_size = (size_t) (p1 - p0);
        cudaError_t reg_err = cudaHostRegister(
            (void *) p0, p_size,
            cudaHostRegisterMapped | cudaHostRegisterPortable | cudaHostRegisterReadOnly);
        if (reg_err == cudaSuccess) {
            st->registered_host_ptrs.push_back((void *) p0);
        } else {
            (void) cudaGetLastError();
        }
        if (reg_err == cudaSuccess || reg_err == cudaErrorHostMemoryAlreadyRegistered) {
            void * dev_ptr = nullptr;
            if (cudaHostGetDevicePointer(&dev_ptr, const_cast<void *>(desc.host_ptr), 0) == cudaSuccess && dev_ptr != nullptr) {
                *out_dev_ptr = (const uint8_t *) dev_ptr;
                return true;
            }
            (void) cudaGetLastError();
        }
    }

    return false;
}

static void moe_cache_destroy_group(void * group_handle) {
    if (group_handle == nullptr) {
        return;
    }
    auto * st = static_cast<MoeLruGroupState *>(group_handle);
    ggml_cuda_set_device(st->device);
    if (st->d_key_to_slot) (void) cudaFree(st->d_key_to_slot);
    if (st->d_slot_to_key) (void) cudaFree(st->d_slot_to_key);
    if (st->d_slot_stamp)  (void) cudaFree(st->d_slot_stamp);
    if (st->d_clock)       (void) cudaFree(st->d_clock);
    if (st->d_n_slots)     (void) cudaFree(st->d_n_slots);
    if (st->d_miss_pairs)  (void) cudaFree(st->d_miss_pairs);
    if (st->d_n_miss)      (void) cudaFree(st->d_n_miss);
    if (st->d_stats)       (void) cudaFree(st->d_stats);
    if (st->d_descs)       (void) cudaFree(st->d_descs);
    if (st->d_refill_pairs) (void) cudaFree(st->d_refill_pairs);
    if (st->h_refill_pairs) (void) cudaFreeHost(st->h_refill_pairs);
    for (void * p : st->registered_host_ptrs) {
        if (cudaHostUnregister(p) != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
    for (void * p : st->staged_host_ptrs) {
        if (cudaFreeHost(p) != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
    delete st;
}

static void * moe_cache_create_group(const ggml_cuda_moe_cache_group_init * init) {
    if (init == nullptr ||
        init->struct_size != sizeof(*init) ||
        init->abi_version != GGML_CUDA_MOE_CACHE_ABI_VERSION ||
        init->backend == nullptr ||
        init->n_layers <= 0 ||
        init->n_expert <= 0 ||
        init->n_expert > kMaxDeviceExperts ||
        init->n_slots <= 0 ||
        init->layers == nullptr) {
        return nullptr;
    }

    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(init->backend->context);
    if (cuda_ctx == nullptr) {
        return nullptr;
    }
    const int device = cuda_ctx->device;
    ggml_cuda_set_device(device);

    const auto & info = ggml_cuda_info().devices[device];
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, info.physical_device) != cudaSuccess || !prop.canMapHostMemory) {
        (void) cudaGetLastError();
        return nullptr;
    }

    auto * st = new MoeLruGroupState();
    st->device     = device;
    st->fill_ctas  = std::max(64, 2 * info.nsm);
    st->n_layers   = init->n_layers;
    st->n_expert   = init->n_expert;
    st->max_slots  = init->n_slots;
    st->n_slots    = init->n_slots;
    st->max_unique = std::min<int32_t>(
        init->n_expert,
        std::min<int32_t>(kMaxDeviceUniq, std::max<int32_t>(256, init->max_batch * init->n_expert_used)));

    std::unordered_map<const void *, void *> buf_dev_cache;
    std::vector<MoeLruCopyDescDevice> host_descs;
    std::vector<int32_t> layer_desc_offsets(init->n_layers, 0);
    st->layer_ctxs.resize(init->n_layers);

    for (int32_t li = 0; li < init->n_layers; ++li) {
        const auto & lin = init->layers[li];
        if (lin.layer_in_group < 0 || lin.layer_in_group >= init->n_layers || lin.n_descs <= 0 || lin.descs == nullptr) {
            moe_cache_destroy_group(st);
            return nullptr;
        }
        layer_desc_offsets[lin.layer_in_group] = (int32_t) host_descs.size();
        uint64_t total_expert_bytes = 0;
        for (int32_t di = 0; di < lin.n_descs; ++di) {
            const auto & cd = lin.descs[di];
            const uint8_t * dev_host_ptr = nullptr;
            if (!resolve_host_device_ptr(cd, init->n_expert, buf_dev_cache, st, &dev_host_ptr)) {
                moe_cache_destroy_group(st);
                return nullptr;
            }
            host_descs.push_back({ dev_host_ptr, (uint8_t *) cd.dev_bank, cd.item_bytes });
            total_expert_bytes += (uint64_t) cd.item_bytes;
        }
        auto & lctx = st->layer_ctxs[lin.layer_in_group];
        lctx.group              = st;
        lctx.layer_in_group     = lin.layer_in_group;
        lctx.n_descs            = lin.n_descs;
        lctx.expert_total_bytes = total_expert_bytes;
    }

    const size_t total_keys = (size_t) st->n_layers * (size_t) st->n_expert;
    auto alloc = [](auto ** ptr, size_t bytes) -> bool {
        return cudaMalloc((void **) ptr, bytes) == cudaSuccess;
    };

    const bool ok =
        alloc(&st->d_key_to_slot, total_keys * sizeof(int32_t)) &&
        alloc(&st->d_slot_to_key, (size_t) st->n_slots * sizeof(int32_t)) &&
        alloc(&st->d_slot_stamp,  (size_t) st->n_slots * sizeof(uint64_t)) &&
        alloc(&st->d_clock,       sizeof(uint64_t)) &&
        alloc(&st->d_n_slots,     sizeof(int32_t)) &&
        alloc(&st->d_miss_pairs,  (size_t) st->max_unique * sizeof(MoeLruMissPair)) &&
        alloc(&st->d_n_miss,      sizeof(int32_t)) &&
        alloc(&st->d_stats,       sizeof(ggml_cuda_moe_cache_stats)) &&
        alloc(&st->d_descs,       host_descs.size() * sizeof(MoeLruCopyDescDevice));

    if (!ok) {
        (void) cudaGetLastError();
        moe_cache_destroy_group(st);
        return nullptr;
    }

    std::vector<int32_t> neg_keys(total_keys, -1);
    std::vector<int32_t> neg_slots((size_t) st->n_slots, -1);
    const uint64_t init_clock = 1;

    const bool copy_ok =
        cudaMemcpy(st->d_key_to_slot, neg_keys.data(), total_keys * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(st->d_slot_to_key, neg_slots.data(), (size_t) st->n_slots * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemset(st->d_slot_stamp,  0, (size_t) st->n_slots * sizeof(uint64_t)) == cudaSuccess &&
        cudaMemcpy(st->d_clock,       &init_clock, sizeof(uint64_t), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(st->d_n_slots,     &st->n_slots, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemset(st->d_n_miss,      0, sizeof(int32_t)) == cudaSuccess &&
        cudaMemset(st->d_stats,       0, sizeof(ggml_cuda_moe_cache_stats)) == cudaSuccess &&
        cudaMemcpy(st->d_descs,       host_descs.data(), host_descs.size() * sizeof(MoeLruCopyDescDevice), cudaMemcpyHostToDevice) == cudaSuccess;

    if (!copy_ok) {
        (void) cudaGetLastError();
        moe_cache_destroy_group(st);
        return nullptr;
    }

    for (int32_t li = 0; li < st->n_layers; ++li) {
        st->layer_ctxs[li].d_layer_descs = st->d_descs + layer_desc_offsets[li];
    }

    return st;
}

static const char * moe_cache_op_id() {
    return GGML_CUDA_MOE_CACHE_OP_ID;
}

static const void * moe_cache_get_layer_ctx(void * group_handle, int32_t layer_in_group) {
    if (group_handle == nullptr) {
        return nullptr;
    }
    const auto * st = static_cast<const MoeLruGroupState *>(group_handle);
    if (layer_in_group < 0 || layer_in_group >= st->n_layers) {
        return nullptr;
    }
    return &st->layer_ctxs[layer_in_group];
}

static bool moe_cache_sync_to_host(void * group_handle, int32_t * out_key_to_slot, int32_t * out_slot_to_key) {
    if (group_handle == nullptr || out_key_to_slot == nullptr || out_slot_to_key == nullptr) {
        return false;
    }
    const auto * st = static_cast<const MoeLruGroupState *>(group_handle);
    ggml_cuda_set_device(st->device);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const size_t total_keys = (size_t) st->n_layers * (size_t) st->n_expert;
    if (cudaMemcpy(out_key_to_slot, st->d_key_to_slot, total_keys * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out_slot_to_key, st->d_slot_to_key, (size_t) st->max_slots * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

static bool moe_cache_sync_from_host(void * group_handle, const int32_t * key_to_slot, const int32_t * slot_to_key) {
    if (group_handle == nullptr || key_to_slot == nullptr || slot_to_key == nullptr) {
        return false;
    }
    auto * st = static_cast<MoeLruGroupState *>(group_handle);
    ggml_cuda_set_device(st->device);
    const size_t total_keys = (size_t) st->n_layers * (size_t) st->n_expert;
    std::vector<uint64_t> stamps((size_t) st->max_slots, 0);
    for (int32_t s = 0; s < st->n_slots; ++s) {
        stamps[s] = slot_to_key[s] >= 0 ? 1ull : 0ull;
    }
    const uint64_t init_clock = 2;
    if (cudaMemcpy(st->d_key_to_slot, key_to_slot, total_keys * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(st->d_slot_to_key, slot_to_key, (size_t) st->max_slots * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(st->d_slot_stamp, stamps.data(), (size_t) st->max_slots * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(st->d_clock, &init_clock, sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

static bool moe_cache_set_active_slots(void * group_handle, int32_t active_slots) {
    if (group_handle == nullptr) {
        return false;
    }
    auto * st = static_cast<MoeLruGroupState *>(group_handle);
    if (active_slots <= 0 || active_slots > st->max_slots) {
        return false;
    }
    ggml_cuda_set_device(st->device);
    if (st->d_n_slots != nullptr &&
            cudaMemcpy(st->d_n_slots, &active_slots, sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    st->n_slots = active_slots;
    return true;
}

static bool moe_cache_warm_refill(
        void * group_handle,
        ggml_backend_t backend,
        int32_t n_items,
        const int32_t * layer_in_group,
        const int32_t * expert,
        const int32_t * slot) {
    if (group_handle == nullptr || backend == nullptr || backend->context == nullptr) {
        return false;
    }
    if (n_items <= 0) {
        return true;
    }
    if (layer_in_group == nullptr || expert == nullptr || slot == nullptr) {
        return false;
    }
    auto * st = static_cast<MoeLruGroupState *>(group_handle);
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(st->device);

    if (n_items > st->refill_cap) {
        const int32_t new_cap = std::max<int32_t>(256, n_items);
        MoeLruMissPair * new_d = nullptr;
        MoeLruMissPair * new_h = nullptr;
        if (cudaMalloc((void **) &new_d, (size_t) new_cap * sizeof(MoeLruMissPair)) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (cudaMallocHost((void **) &new_h, (size_t) new_cap * sizeof(MoeLruMissPair)) != cudaSuccess) {
            (void) cudaGetLastError();
            (void) cudaFree(new_d);
            return false;
        }
        if (st->d_refill_pairs) (void) cudaFree(st->d_refill_pairs);
        if (st->h_refill_pairs) (void) cudaFreeHost(st->h_refill_pairs);
        st->d_refill_pairs = new_d;
        st->h_refill_pairs = new_h;
        st->refill_cap     = new_cap;
    }

    struct refill_item {
        int32_t li;
        int32_t expert;
        int32_t slot;
    };
    std::vector<refill_item> items;
    items.reserve((size_t) n_items);
    for (int32_t i = 0; i < n_items; ++i) {
        const int32_t li = layer_in_group[i];
        const int32_t ex = expert[i];
        const int32_t sl = slot[i];
        if (li < 0 || li >= st->n_layers || ex < 0 || ex >= st->n_expert || sl < 0 || sl >= st->n_slots) {
            continue;
        }
        items.push_back({ li, ex, sl });
    }
    if (items.empty()) {
        return true;
    }
    std::sort(items.begin(), items.end(), [](const refill_item & a, const refill_item & b) {
        return a.li < b.li;
    });

    const int32_t valid_n = (int32_t) items.size();
    for (int32_t i = 0; i < valid_n; ++i) {
        st->h_refill_pairs[i] = { items[i].expert, items[i].slot };
    }

    cudaStream_t stream = cuda_ctx->stream();
    if (cudaMemcpyAsync(st->d_refill_pairs, st->h_refill_pairs,
            (size_t) valid_n * sizeof(MoeLruMissPair), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }

    int32_t idx = 0;
    while (idx < valid_n) {
        const int32_t li = items[idx].li;
        int32_t end = idx + 1;
        while (end < valid_n && items[end].li == li) {
            end++;
        }
        const int32_t count = end - idx;
        k_moe_pcie_fill_slice<<<st->fill_ctas, 256, 0, stream>>>(
            st->d_refill_pairs + idx,
            count,
            st->layer_ctxs[li].d_layer_descs,
            st->layer_ctxs[li].n_descs);
        idx = end;
    }
    return true;
}

static void * moe_cache_create_vmm_bank(
        ggml_backend_t backend,
        size_t total_bytes,
        size_t slot_bytes,
        int32_t decode_slots,
        int32_t guard_slots,
        bool allow_vmm,
        void ** out_dev_ptr,
        size_t * out_granularity,
        bool * out_uses_vmm) {
    if (backend == nullptr || backend->context == nullptr || total_bytes == 0 || slot_bytes == 0 || decode_slots <= 0) {
        return nullptr;
    }
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    auto * rng = new VmmRange();
    if (!rng->init(cuda_ctx->device, total_bytes, slot_bytes, decode_slots, guard_slots, allow_vmm)) {
        delete rng;
        return nullptr;
    }
    if (out_dev_ptr)     *out_dev_ptr     = rng->data_ptr();
    if (out_granularity) *out_granularity = rng->granularity;
    if (out_uses_vmm)    *out_uses_vmm    = rng->uses_vmm;
    return rng;
}

static void moe_cache_destroy_vmm_bank(void * bank_handle) {
    if (bank_handle == nullptr) {
        return;
    }
    auto * rng = static_cast<VmmRange *>(bank_handle);
    rng->destroy();
    delete rng;
}

static bool moe_cache_vmm_bank_set_active_slots(
        void * bank_handle,
        int32_t active_slots,
        int32_t * out_achieved_slots,
        size_t * out_mapped_bytes) {
    if (bank_handle == nullptr) {
        return false;
    }
    auto * rng = static_cast<VmmRange *>(bank_handle);
    return rng->set_active_slots(active_slots, out_achieved_slots, out_mapped_bytes);
}

static bool moe_cache_vmm_bank_info(
        void * bank_handle,
        size_t * out_reserved_bytes,
        size_t * out_mapped_bytes,
        size_t * out_granularity,
        bool * out_uses_vmm) {
    if (bank_handle == nullptr) {
        return false;
    }
    const auto * rng = static_cast<const VmmRange *>(bank_handle);
    if (out_reserved_bytes) *out_reserved_bytes = rng->reserved_bytes;
    if (out_mapped_bytes)   *out_mapped_bytes   = rng->mapped_bytes;
    if (out_granularity)    *out_granularity    = rng->granularity;
    if (out_uses_vmm)       *out_uses_vmm       = rng->uses_vmm;
    return true;
}

static ggml_backend_buffer_t moe_cache_wrap_vmm_bank_buffer(ggml_backend_buffer_type_t buft, void * dev_ptr, size_t size) {
    return ggml_cuda_wrap_vmm_bank_buffer(buft, dev_ptr, size);
}

static bool moe_cache_get_stats(void * group_handle, ggml_cuda_moe_cache_stats * out_stats) {
    if (group_handle == nullptr || out_stats == nullptr) {
        return false;
    }
    const auto * st = static_cast<const MoeLruGroupState *>(group_handle);
    ggml_cuda_set_device(st->device);
    if (cudaMemcpy(out_stats, st->d_stats, sizeof(*out_stats), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

static size_t moe_cache_get_cuda_graph_count(ggml_backend_t backend) {
#ifdef USE_CUDA_GRAPH
    if (backend == nullptr || backend->context == nullptr) {
        return 0;
    }
    const auto * cuda_ctx = static_cast<const ggml_backend_cuda_context *>(backend->context);
    size_t count = 0;
    for (const auto & kv : cuda_ctx->cuda_graphs) {
        if (kv.second && !kv.second->instances.empty()) {
            count += kv.second->instances.size();
        }
    }
    return count;
#else
    GGML_UNUSED(backend);
    return 0;
#endif
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

} // namespace

const ggml_cuda_moe_cache_api * ggml_cuda_moe_cache_lookup_fill() {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static const ggml_cuda_moe_cache_api api = {
        /* .struct_size                = */ sizeof(ggml_cuda_moe_cache_api),
        /* .abi_version                = */ GGML_CUDA_MOE_CACHE_ABI_VERSION,
        /* .create_group               = */ moe_cache_create_group,
        /* .destroy_group              = */ moe_cache_destroy_group,
        /* .op_id                      = */ moe_cache_op_id,
        /* .get_layer_ctx              = */ moe_cache_get_layer_ctx,
        /* .sync_to_host               = */ moe_cache_sync_to_host,
        /* .sync_from_host             = */ moe_cache_sync_from_host,
        /* .get_stats                  = */ moe_cache_get_stats,
        /* .get_cuda_graph_count       = */ moe_cache_get_cuda_graph_count,
        /* .set_active_slots           = */ moe_cache_set_active_slots,
        /* .warm_refill                = */ moe_cache_warm_refill,
        /* .create_vmm_bank            = */ moe_cache_create_vmm_bank,
        /* .destroy_vmm_bank           = */ moe_cache_destroy_vmm_bank,
        /* .vmm_bank_set_active_slots  = */ moe_cache_vmm_bank_set_active_slots,
        /* .vmm_bank_info              = */ moe_cache_vmm_bank_info,
        /* .wrap_vmm_bank_buffer       = */ moe_cache_wrap_vmm_bank_buffer,
    };
    return &api;
#else
    return nullptr;
#endif
}

bool ggml_cuda_moe_cache_op_supported(const ggml_tensor * op) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (op == nullptr || op->op != GGML_OP_CUSTOM) {
        return false;
    }
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr || std::strcmp(id, GGML_CUDA_MOE_CACHE_OP_ID) != 0) {
        return false;
    }
    if (op->type != GGML_TYPE_I32 || op->src[0] == nullptr || op->src[0]->type != GGML_TYPE_I32) {
        return false;
    }
    if (!ggml_is_contiguous(op->src[0]) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (ggml_nelements(op) != ggml_nelements(op->src[0])) {
        return false;
    }
    const MoeLruLayerCtx * layer_ctx = nullptr;
    std::memcpy(&layer_ctx, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(layer_ctx));
    return layer_ctx != nullptr && layer_ctx->group != nullptr;
#else
    GGML_UNUSED(op);
    return false;
#endif
}

void ggml_cuda_moe_cache_op_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const MoeLruLayerCtx * layer_ctx = nullptr;
    std::memcpy(&layer_ctx, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(layer_ctx));
    GGML_ASSERT(layer_ctx != nullptr && layer_ctx->group != nullptr);

    MoeLruGroupState * st = layer_ctx->group;
    const ggml_tensor * ids = dst->src[0];
    const int32_t n_ids = (int32_t) ggml_nelements(ids);
    GGML_ASSERT(n_ids == (int32_t) ggml_nelements(dst));

    cudaStream_t stream = ctx.stream();
    k_moe_lru_admit<<<1, 256, 0, stream>>>(
        (const int32_t *) ids->data,
        (int32_t *) dst->data,
        layer_ctx->layer_in_group,
        st->n_expert,
        st->d_n_slots,
        n_ids,
        st->max_unique,
        layer_ctx->expert_total_bytes,
        st->d_key_to_slot,
        st->d_slot_to_key,
        st->d_slot_stamp,
        st->d_clock,
        st->d_miss_pairs,
        st->d_n_miss,
        st->d_stats);

    k_moe_pcie_fill<<<st->fill_ctas, 256, 0, stream>>>(
        st->d_miss_pairs,
        st->d_n_miss,
        layer_ctx->d_layer_descs,
        layer_ctx->n_descs);
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("MoE cache device LRU is not supported on HIP/MUSA");
#endif
}
