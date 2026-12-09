#include "ggml-topology.h"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32)
#    include <sys/mman.h>
#endif

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#    if defined(_MSC_VER)
#        include <intrin.h>
#    elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#        include <cpuid.h>
#    endif
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#    include <cpuid.h>
#endif

#include <hwloc.h>
#ifdef min
#    undef min
#endif
#ifdef max
#    undef max
#endif

namespace {

bool is_env_false(const char * val) {
    if (!val || !*val) {
        return false;
    }
    std::string s(val);
    for (char & c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s == "0" || s == "false" || s == "off" || s == "no";
}

bool p_core_pinning_disabled() {
    return is_env_false(std::getenv("BEEHIVE_PIN_P_CORES")) ||
           is_env_false(std::getenv("LLAMA_PIN_P_CORES"));
}

bool piledriver_policy_disabled() {
    return is_env_false(std::getenv("BEEHIVE_PILEDRIVER_CMT")) ||
           is_env_false(std::getenv("GGML_PILEDRIVER_CMT"));
}

#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
void do_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t out[4]) {
#if defined(_MSC_VER)
    int regs[4] = { 0, 0, 0, 0 };
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    out[0] = static_cast<uint32_t>(regs[0]);
    out[1] = static_cast<uint32_t>(regs[1]);
    out[2] = static_cast<uint32_t>(regs[2]);
    out[3] = static_cast<uint32_t>(regs[3]);
#elif defined(__GNUC__) || defined(__clang__)
    __cpuid_count(leaf, subleaf, out[0], out[1], out[2], out[3]);
#else
    out[0] = out[1] = out[2] = out[3] = 0;
#endif
}

uint64_t do_xgetbv0() {
#if defined(_MSC_VER)
    return _xgetbv(0);
#elif defined(__GNUC__) || defined(__clang__)
    uint32_t eax = 0, edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<uint64_t>(edx) << 32) | eax;
#else
    return 0;
#endif
}
#endif

struct ggml_topology_isa_caps probe_isa_caps_host() {
    struct ggml_topology_isa_caps caps = {};
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    caps.has_cpuid = true;
    uint32_t r[4] = { 0, 0, 0, 0 };
    do_cpuid(0, 0, r);
    caps.max_basic_leaf = r[0];
    std::memcpy(caps.vendor + 0, &r[1], 4);
    std::memcpy(caps.vendor + 4, &r[3], 4);
    std::memcpy(caps.vendor + 8, &r[2], 4);
    caps.vendor[12] = '\0';

    if (caps.max_basic_leaf >= 1) {
        do_cpuid(1, 0, r);
        const uint32_t base_family = (r[0] >> 8) & 0xFu;
        const uint32_t ext_family  = (r[0] >> 20) & 0xFFu;
        const uint32_t base_model  = (r[0] >> 4) & 0xFu;
        const uint32_t ext_model   = (r[0] >> 16) & 0xFu;

        caps.family   = (base_family == 0xFu) ? (base_family + ext_family) : base_family;
        caps.model    = (base_family == 0x6u || base_family == 0xFu) ? (base_model + (ext_model << 4)) : base_model;
        caps.stepping = r[0] & 0xFu;

        caps.sse3    = (r[2] & (1u << 0))  != 0;
        caps.ssse3   = (r[2] & (1u << 9))  != 0;
        caps.sse41   = (r[2] & (1u << 19)) != 0;
        caps.sse42   = (r[2] & (1u << 20)) != 0;
        caps.popcnt  = (r[2] & (1u << 23)) != 0;
        caps.osxsave = (r[2] & (1u << 27)) != 0;

        if (caps.osxsave) {
            caps.xcr0 = do_xgetbv0();
        }
        const bool ymm_ok = caps.osxsave && ((caps.xcr0 & 0x6ULL) == 0x6ULL);
        const bool zmm_ok = ymm_ok && ((caps.xcr0 & 0xE6ULL) == 0xE6ULL);
        const bool amx_ok = caps.osxsave && ((caps.xcr0 & (3ULL << 17)) == (3ULL << 17));

        caps.avx  = ymm_ok && ((r[2] & (1u << 28)) != 0);
        caps.fma  = ymm_ok && ((r[2] & (1u << 12)) != 0);
        caps.f16c = ymm_ok && ((r[2] & (1u << 29)) != 0);

        if (caps.max_basic_leaf >= 7) {
            uint32_t r7[4] = { 0, 0, 0, 0 };
            do_cpuid(7, 0, r7);
            caps.bmi1        = (r7[1] & (1u << 3))  != 0;
            caps.avx2        = ymm_ok && ((r7[1] & (1u << 5))  != 0);
            caps.bmi2        = (r7[1] & (1u << 8))  != 0;
            caps.avx512f     = zmm_ok && ((r7[1] & (1u << 16)) != 0);
            caps.avx512_vbmi = zmm_ok && caps.avx512f && ((r7[2] & (1u << 1))  != 0);
            caps.avx512_vnni = zmm_ok && caps.avx512f && ((r7[2] & (1u << 11)) != 0);
            caps.amx_tile    = amx_ok && ((r7[3] & (1u << 24)) != 0);
            caps.amx_int8    = amx_ok && ((r7[3] & (1u << 25)) != 0);

            uint32_t r7_1[4] = { 0, 0, 0, 0 };
            do_cpuid(7, 1, r7_1);
            caps.avx_vnni    = ymm_ok && ((r7_1[0] & (1u << 4)) != 0);
            caps.avx512_bf16 = zmm_ok && caps.avx512f && ((r7_1[0] & (1u << 5)) != 0);
        }
    }

    do_cpuid(0x80000000u, 0, r);
    caps.max_ext_leaf = r[0];
    if (caps.max_ext_leaf >= 0x80000001u) {
        const bool ymm_ok = caps.osxsave && ((caps.xcr0 & 0x6ULL) == 0x6ULL);
        do_cpuid(0x80000001u, 0, r);
        caps.sse4a   = (r[2] & (1u << 6))  != 0;
        caps.xop     = ymm_ok && ((r[2] & (1u << 11)) != 0);
        caps.fma4    = ymm_ok && ((r[2] & (1u << 16)) != 0);
        caps.tbm     = (r[2] & (1u << 21)) != 0;
        caps.topoext = (r[2] & (1u << 22)) != 0;
    }
#endif
    return caps;
}

bool is_amd_piledriver_model(const struct ggml_topology_isa_caps & isa) {
    if (std::strcmp(isa.vendor, "AuthenticAMD") != 0) {
        return false;
    }
    if (isa.family != 0x15u) {
        return false;
    }
    // AMD Family 15h models:
    //   0x00..0x01: Bulldozer (Zambezi / Interlagos / Valencia)
    //   0x02:       Piledriver (Vishera / Abu Dhabi Opteron 6300 / Seoul / Delhi)
    //   0x10..0x1F: Piledriver APU/SoC (Trinity / Richland)
    //   0x30..0x3F: Steamroller
    //   0x60..0x7F: Excavator
    return isa.model == 0x02u || (isa.model >= 0x10u && isa.model <= 0x1Fu);
}

void hwloc_to_cpuset(hwloc_const_cpuset_t hset, struct ggml_topology_cpuset * out) {
    ggml_topology_cpuset_zero(out);
    if (!hset) {
        return;
    }
    int idx = -1;
    hwloc_bitmap_foreach_begin(idx, hset) {
        if (idx >= 0 && idx < GGML_TOPO_MAX_PUS) {
            ggml_topology_cpuset_set(out, idx);
        }
    } hwloc_bitmap_foreach_end();
}

void cpuset_to_hwloc(const struct ggml_topology_cpuset * src, hwloc_cpuset_t dst) {
    hwloc_bitmap_zero(dst);
    if (!src) {
        return;
    }
    for (int w = 0; w < GGML_TOPO_MASK_WORDS; ++w) {
        uint64_t word = src->words[w];
        while (word) {
#if defined(_MSC_VER)
            unsigned long bit = 0;
            _BitScanForward64(&bit, word);
            hwloc_bitmap_set(dst, static_cast<unsigned int>(w * 64 + static_cast<int>(bit)));
            word &= (word - 1);
#else
            int bit = __builtin_ctzll(word);
            hwloc_bitmap_set(dst, static_cast<unsigned int>(w * 64 + bit));
            word &= (word - 1);
#endif
        }
    }
}

int find_ancestor_os_or_gp_index(hwloc_obj_t obj, hwloc_obj_type_t type, bool use_gp) {
    for (hwloc_obj_t cur = obj; cur; cur = cur->parent) {
        if (cur->type == type) {
            return use_gp ? static_cast<int>(cur->gp_index)
                          : (cur->os_index != (unsigned)-1 ? static_cast<int>(cur->os_index) : static_cast<int>(cur->logical_index));
        }
    }
    return -1;
}

int find_numa_node_for_pu(hwloc_topology_t topo, hwloc_obj_t pu) {
    if (!topo || !pu || !pu->nodeset) {
        return -1;
    }
    int best_node = -1;
    int best_weight = 0x7FFFFFFF;
    hwloc_obj_t node = nullptr;
    while ((node = hwloc_get_next_obj_by_type(topo, HWLOC_OBJ_NUMANODE, node)) != nullptr) {
        if (node->cpuset && hwloc_bitmap_isset(node->cpuset, pu->os_index)) {
            int w = hwloc_bitmap_weight(node->cpuset);
            if (w > 0 && w < best_weight) {
                best_weight = w;
                best_node   = (node->os_index != (unsigned)-1)
                                ? static_cast<int>(node->os_index)
                                : static_cast<int>(node->logical_index);
            }
        }
    }
    return best_node;
}

struct cu_key {
    int32_t pkg;
    int32_t node;
    int32_t local_cu;
    bool operator==(const cu_key & o) const {
        return pkg == o.pkg && node == o.node && local_cu == o.local_cu;
    }
};

bool populate_snapshot_from_hwloc(
        hwloc_topology_t                      topo,
        bool                                  live_host,
        const struct ggml_topology_isa_caps & isa,
        struct ggml_topology_snapshot       * snap) {
    std::memset(snap, 0, sizeof(*snap));
    snap->initialized  = true;
    snap->hwloc_loaded = true;
    snap->isa          = isa;

    const struct hwloc_topology_support * sup = hwloc_topology_get_support(topo);
    if (sup) {
        snap->support_proc_cpubind     = sup->cpubind && sup->cpubind->set_thisproc_cpubind;
        snap->support_thread_cpubind   = sup->cpubind && sup->cpubind->set_thisthread_cpubind;
        snap->support_thread_membind   = sup->membind && sup->membind->set_thisthread_membind;
        snap->support_alloc_membind      = sup->membind && sup->membind->alloc_membind;
        snap->support_interleave_membind = sup->membind && sup->membind->interleave_membind;
    }

    snap->n_packages       = std::max(1, hwloc_get_nbobjs_by_type(topo, HWLOC_OBJ_PACKAGE));
    snap->n_numa_nodes     = std::max(0, hwloc_get_nbobjs_by_type(topo, HWLOC_OBJ_NUMANODE));
    snap->n_physical_cores = std::max(0, hwloc_get_nbobjs_by_type(topo, HWLOC_OBJ_CORE));
    snap->n_l2_domains     = std::max(0, hwloc_get_nbobjs_by_type(topo, HWLOC_OBJ_L2CACHE));
    snap->n_l3_domains     = std::max(0, hwloc_get_nbobjs_by_type(topo, HWLOC_OBJ_L3CACHE));

    hwloc_const_cpuset_t allowed = hwloc_topology_get_allowed_cpuset(topo);
    hwloc_to_cpuset(allowed, &snap->allowed_mask);

    hwloc_cpuset_t inherited = hwloc_bitmap_alloc();
    if (inherited) {
        bool got_bind = false;
        if (live_host) {
            if (hwloc_get_cpubind(topo, inherited, HWLOC_CPUBIND_PROCESS) == 0 && !hwloc_bitmap_iszero(inherited)) {
                got_bind = true;
            } else if (hwloc_get_cpubind(topo, inherited, HWLOC_CPUBIND_THREAD) == 0 && !hwloc_bitmap_iszero(inherited)) {
                got_bind = true;
            }
        }
        if (got_bind && allowed) {
            hwloc_bitmap_and(inherited, inherited, allowed);
        }
        if (!got_bind || hwloc_bitmap_iszero(inherited)) {
            if (allowed) {
                hwloc_bitmap_copy(inherited, allowed);
            }
        }
        hwloc_to_cpuset(inherited, &snap->inherited_mask);
        hwloc_bitmap_free(inherited);
    } else {
        snap->inherited_mask = snap->allowed_mask;
    }

    // Check hwloc cpukinds (heterogeneous P/E core classes).
    const int n_kinds = hwloc_cpukinds_get_nr(topo, 0);
    std::vector<hwloc_cpuset_t> kind_sets;
    std::vector<int> kind_eff;
    int max_kind_eff = -1;
    int min_kind_eff = 0x7FFFFFFF;
    if (n_kinds > 1) {
        for (int k = 0; k < n_kinds; ++k) {
            hwloc_cpuset_t ks = hwloc_bitmap_alloc();
            int eff = 0;
            unsigned nr_infos = 0;
            struct hwloc_info_s * infos = nullptr;
            if (ks && hwloc_cpukinds_get_info(topo, k, ks, &eff, &nr_infos, &infos, 0) == 0) {
                kind_sets.push_back(ks);
                kind_eff.push_back(eff);
                max_kind_eff = std::max(max_kind_eff, eff);
                min_kind_eff = std::min(min_kind_eff, eff);
            } else if (ks) {
                hwloc_bitmap_free(ks);
            }
        }
    }

    // Enumerate PUs.
    hwloc_obj_t pu = nullptr;
    while ((pu = hwloc_get_next_obj_by_type(topo, HWLOC_OBJ_PU, pu)) != nullptr) {
        if (snap->n_pus >= GGML_TOPO_MAX_PUS) {
            break;
        }
        const int os_idx = static_cast<int>(pu->os_index);
        if (os_idx < 0 || os_idx >= GGML_TOPO_MAX_PUS) {
            continue;
        }
        struct ggml_topology_pu & p = snap->pus[snap->n_pus++];
        p.os_index     = os_idx;
        p.package_id   = std::max(0, find_ancestor_os_or_gp_index(pu, HWLOC_OBJ_PACKAGE, false));
        p.numa_node_id = find_numa_node_for_pu(topo, pu);
        p.l2_id        = find_ancestor_os_or_gp_index(pu, HWLOC_OBJ_L2CACHE, true);
        p.l3_id        = find_ancestor_os_or_gp_index(pu, HWLOC_OBJ_L3CACHE, true);
        p.core_id      = find_ancestor_os_or_gp_index(pu, HWLOC_OBJ_CORE, true);
        p.cu_id        = -1;
        p.node_id_cpuid = -1;
        p.cores_per_cu = 1;
        p.perf_class   = -1;
        p.allowed      = ggml_topology_cpuset_isset(&snap->allowed_mask, os_idx);
        p.inherited    = ggml_topology_cpuset_isset(&snap->inherited_mask, os_idx);

        for (size_t k = 0; k < kind_sets.size(); ++k) {
            if (hwloc_bitmap_isset(kind_sets[k], static_cast<unsigned>(os_idx))) {
                p.perf_class = kind_eff[k];
                if (max_kind_eff > min_kind_eff) {
                    p.is_p_core = (kind_eff[k] == max_kind_eff);
                    p.is_e_core = !p.is_p_core;
                }
                break;
            }
        }
    }
    for (hwloc_cpuset_t ks : kind_sets) {
        hwloc_bitmap_free(ks);
    }

    // On live x86 hosts, also probe Intel hybrid CPUID 0x1A or AMD Family 15h 0x8000001E per PU
    // by temporarily pinning the probing thread to each accessible PU and immediately restoring.
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    const bool want_intel_1a = live_host &&
        std::strcmp(isa.vendor, "GenuineIntel") == 0 &&
        isa.max_basic_leaf >= 0x1Au;
    const bool want_amd_1e = live_host &&
        is_amd_piledriver_model(isa) &&
        isa.topoext &&
        isa.max_ext_leaf >= 0x8000001Eu;

    if ((want_intel_1a || want_amd_1e) && snap->support_thread_cpubind) {
        hwloc_cpuset_t prev_bind = hwloc_bitmap_alloc();
        hwloc_cpuset_t single_pu = hwloc_bitmap_alloc();
        bool have_prev = (prev_bind && hwloc_get_cpubind(topo, prev_bind, HWLOC_CPUBIND_THREAD) == 0);
        if (prev_bind && single_pu) {
            for (int i = 0; i < snap->n_pus; ++i) {
                auto & p = snap->pus[i];
                if (!p.allowed || !p.inherited) {
                    continue;
                }
                hwloc_bitmap_only(single_pu, static_cast<unsigned>(p.os_index));
                if (hwloc_set_cpubind(topo, single_pu, HWLOC_CPUBIND_THREAD) == 0) {
                    uint32_t r[4] = { 0, 0, 0, 0 };
                    if (want_intel_1a) {
                        do_cpuid(0x1Au, 0, r);
                        const uint8_t ct = static_cast<uint8_t>((r[0] >> 24) & 0xFFu);
                        if (ct == 0x40u) {
                            p.is_p_core  = true;
                            p.is_e_core  = false;
                            p.perf_class = 1;
                        } else if (ct == 0x20u) {
                            p.is_p_core  = false;
                            p.is_e_core  = true;
                            p.perf_class = 0;
                        }
                    }
                    if (want_amd_1e) {
                        do_cpuid(0x8000001Eu, 0, r);
                        p.cu_id         = static_cast<int32_t>(r[1] & 0xFFu);
                        p.cores_per_cu  = static_cast<int32_t>(((r[1] >> 8) & 0x3u) + 1u);
                        p.node_id_cpuid = static_cast<int32_t>(r[2] & 0xFFu);
                    }
                }
            }
            if (have_prev) {
                hwloc_set_cpubind(topo, prev_bind, HWLOC_CPUBIND_THREAD);
            }
        }
        if (prev_bind) hwloc_bitmap_free(prev_bind);
        if (single_pu) hwloc_bitmap_free(single_pu);
    }
#endif

    // Check Windows EfficiencyClass fallback via Win32 if hybrid was not yet tagged by hwloc cpukinds/CPUID 0x1A.
#if defined(_WIN32)
    if (live_host) {
        bool any_p = false, any_e = false;
        for (int i = 0; i < snap->n_pus; ++i) {
            any_p |= snap->pus[i].is_p_core;
            any_e |= snap->pus[i].is_e_core;
        }
        if (!(any_p && any_e)) {
            DWORD bsz = 0;
            GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bsz);
            if (bsz > 0) {
                std::vector<char> buf(bsz);
                if (GetLogicalProcessorInformationEx(
                        RelationProcessorCore,
                        reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                        &bsz)) {
                    const DWORD hdr = FIELD_OFFSET(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor);
                    uint8_t min_eff = 255, max_eff = 0;
                    std::vector<std::pair<int, uint8_t>> pu_eff;
                    DWORD off = 0;
                    while (off + hdr <= bsz) {
                        auto * info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
                        if (info->Size < hdr || off + info->Size > bsz) break;
                        if (info->Relationship == RelationProcessorCore &&
                            info->Size >= hdr + sizeof(PROCESSOR_RELATIONSHIP)) {
                            uint8_t eff = info->Processor.EfficiencyClass;
                            min_eff = std::min(min_eff, eff);
                            max_eff = std::max(max_eff, eff);
                            for (WORD g = 0; g < info->Processor.GroupCount; ++g) {
                                uint64_t m = static_cast<uint64_t>(info->Processor.GroupMask[g].Mask);
                                for (int b = 0; b < 64; ++b) {
                                    if (m & (1ULL << b)) {
                                        pu_eff.emplace_back(static_cast<int>(info->Processor.GroupMask[g].Group) * 64 + b, eff);
                                    }
                                }
                            }
                        }
                        off += info->Size;
                    }
                    if (max_eff > min_eff) {
                        for (auto & kv : pu_eff) {
                            for (int i = 0; i < snap->n_pus; ++i) {
                                if (snap->pus[i].os_index == kv.first) {
                                    snap->pus[i].perf_class = kv.second;
                                    snap->pus[i].is_p_core  = (kv.second == max_eff);
                                    snap->pus[i].is_e_core  = !snap->pus[i].is_p_core;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
#endif

    // Classify Intel/heterogeneous hybrid vs AMD Piledriver CMT vs homogeneous.
    bool has_p = false, has_e = false;
    std::set<int32_t> p_core_ids, e_core_ids;
    for (int i = 0; i < snap->n_pus; ++i) {
        const auto & p = snap->pus[i];
        if (p.is_p_core) {
            has_p = true;
            snap->p_cores_logical++;
            p_core_ids.insert((p.package_id << 16) ^ p.core_id);
            ggml_topology_cpuset_set(&snap->p_core_mask, p.os_index);
        } else if (p.is_e_core) {
            has_e = true;
            snap->e_cores_logical++;
            e_core_ids.insert((p.package_id << 16) ^ p.core_id);
        }
    }
    snap->p_cores_physical = static_cast<int32_t>(p_core_ids.size());
    snap->e_cores_physical = static_cast<int32_t>(e_core_ids.size());

    if (has_p && has_e) {
        snap->policy = GGML_CPU_ARCH_POLICY_HETEROGENEOUS_HYBRID;
        std::snprintf(snap->microarch, sizeof(snap->microarch), "Hybrid-P/E");
        return true;
    }

    // Check AMD Family 15h Piledriver CMT Compute Units.
    if (is_amd_piledriver_model(isa)) {
        std::snprintf(snap->microarch, sizeof(snap->microarch), "Piledriver");

        // Validate CPUID 0x8000001E consistency when available; otherwise validate L2-shared cores on Family 15h.
        bool any_cpuid_cu = false;
        bool inconsistent = false;
        for (int i = 0; i < snap->n_pus; ++i) {
            if (snap->pus[i].cu_id >= 0) {
                any_cpuid_cu = true;
                if (snap->pus[i].cores_per_cu < 2) {
                    // Virtualized or single-core-per-CU topology.
                    inconsistent = true;
                }
            }
        }

        // Cross-reference CPUID 0x8000001E with hwloc shared L2 domain.
        std::vector<cu_key> keys;
        for (int i = 0; i < snap->n_pus; ++i) {
            const auto & p = snap->pus[i];
            if (!p.allowed || !p.inherited) {
                continue;
            }
            cu_key k = {};
            if (any_cpuid_cu && !inconsistent && p.cu_id >= 0) {
                k.pkg      = p.package_id;
                k.node     = (p.node_id_cpuid >= 0) ? p.node_id_cpuid : p.numa_node_id;
                k.local_cu = p.cu_id;
            } else if (!live_host && p.l2_id >= 0) {
                // Synthetic XML fixture path: group by shared L2 domain when cores share L2 on Family 15h Piledriver.
                k.pkg      = p.package_id;
                k.node     = p.numa_node_id;
                k.local_cu = p.l2_id;
            } else {
                continue;
            }

            int cu_idx = -1;
            for (int c = 0; c < snap->n_cus; ++c) {
                if (keys[static_cast<size_t>(c)] == k) {
                    cu_idx = c;
                    break;
                }
            }
            if (cu_idx < 0) {
                if (snap->n_cus >= GGML_TOPO_MAX_CUS) {
                    continue;
                }
                cu_idx = snap->n_cus++;
                keys.push_back(k);
                auto & cu = snap->cus[cu_idx];
                cu.composite_index = cu_idx;
                cu.package_id      = p.package_id;
                cu.numa_node_id    = p.numa_node_id;
                cu.local_cu_id     = k.local_cu;
                cu.l2_id           = p.l2_id;
                cu.n_pus           = 0;
                cu.accessible      = true;
            } else {
                // Verify two PUs in the same CPUID CU also share the same hwloc L2 when L2 info is present.
                if (snap->cus[cu_idx].l2_id >= 0 && p.l2_id >= 0 && snap->cus[cu_idx].l2_id != p.l2_id) {
                    inconsistent = true;
                }
            }
            auto & cu = snap->cus[cu_idx];
            if (cu.n_pus < 16) {
                cu.pu_indices[cu.n_pus++] = i;
            }
        }

        // Count true multi-core shared CUs (at least one CU with >= 2 cores, or all CUs valid under restricted affinity).
        int multi_core_cus = 0;
        for (int c = 0; c < snap->n_cus; ++c) {
            if (snap->cus[c].n_pus >= 2) {
                multi_core_cus++;
            }
        }
        // Note: under restricted affinity (missing sibling core), a CU may have 1 accessible PU even though
        // CPUID reported cores_per_cu == 2! So check `any_cpuid_cu` OR `multi_core_cus > 0`.
        const bool valid_cmt = !inconsistent && snap->n_cus > 0 && (any_cpuid_cu || multi_core_cus > 0);
        if (valid_cmt) {
            snap->n_accessible_cus = snap->n_cus;
            snap->policy = GGML_CPU_ARCH_POLICY_AMD_CMT_PILEDRIVER;
            return true;
        }
        snap->n_cus = 0;
        snap->n_accessible_cus = 0;
        snap->virtualized_or_inconsistent = inconsistent || !isa.topoext;
    } else if (std::strcmp(isa.vendor, "AuthenticAMD") == 0) {
        std::snprintf(snap->microarch, sizeof(snap->microarch), "AMD-Fam0x%X-Mod0x%X", isa.family, isa.model);
    } else if (std::strcmp(isa.vendor, "GenuineIntel") == 0) {
        std::snprintf(snap->microarch, sizeof(snap->microarch), "Intel-Fam0x%X-Mod0x%X", isa.family, isa.model);
    } else {
        std::snprintf(snap->microarch, sizeof(snap->microarch), "Generic");
    }

    snap->policy = GGML_CPU_ARCH_POLICY_HOMOGENEOUS;
    return true;
}

struct host_topology_singleton {
    std::mutex                    mtx;
    std::atomic<bool>             ready             { false };
    bool                          initialized       = false;
    hwloc_topology_t              topo              = nullptr;
    struct ggml_topology_snapshot snap              = {};
    bool                          pinned_p_cores    = false;
    hwloc_cpuset_t                saved_proc_cpuset = nullptr;
    uint64_t                      active_proc_mask  = 0;

    ~host_topology_singleton() {
        if (saved_proc_cpuset) {
            hwloc_bitmap_free(saved_proc_cpuset);
            saved_proc_cpuset = nullptr;
        }
        if (topo) {
            hwloc_topology_destroy(topo);
            topo = nullptr;
        }
    }
};

host_topology_singleton & get_host_singleton() {
    static host_topology_singleton s;
    return s;
}

void ensure_initialized_locked(host_topology_singleton & s) {
    if (s.initialized) {
        return;
    }
    s.initialized = true;
    const struct ggml_topology_isa_caps isa = probe_isa_caps_host();
    if (hwloc_topology_init(&s.topo) == 0 && hwloc_topology_load(s.topo) == 0) {
        populate_snapshot_from_hwloc(s.topo, true, isa, &s.snap);
    } else {
        if (s.topo) {
            hwloc_topology_destroy(s.topo);
            s.topo = nullptr;
        }
        s.snap.initialized = true;
        s.snap.isa = isa;
        s.snap.policy = GGML_CPU_ARCH_POLICY_HOMOGENEOUS;
        std::snprintf(s.snap.microarch, sizeof(s.snap.microarch), "Fallback");
    }
    s.active_proc_mask = s.snap.inherited_mask.words[0];
    s.ready.store(true, std::memory_order_release);
}

int first_set_bit(const struct ggml_topology_cpuset * s) {
    for (int w = 0; w < GGML_TOPO_MASK_WORDS; ++w) {
        uint64_t word = s->words[w];
        if (word) {
#if defined(_MSC_VER)
            unsigned long bit = 0;
            _BitScanForward64(&bit, word);
            return w * 64 + static_cast<int>(bit);
#else
            return w * 64 + __builtin_ctzll(word);
#endif
        }
    }
    return -1;
}

} // namespace

void ggml_topology_cpuset_zero(struct ggml_topology_cpuset * s) {
    if (s) {
        std::memset(s, 0, sizeof(*s));
    }
}

void ggml_topology_cpuset_set(struct ggml_topology_cpuset * s, int32_t cpu) {
    if (s && cpu >= 0 && cpu < GGML_TOPO_MAX_PUS) {
        s->words[cpu / 64] |= (1ULL << (cpu % 64));
    }
}

bool ggml_topology_cpuset_isset(const struct ggml_topology_cpuset * s, int32_t cpu) {
    if (!s || cpu < 0 || cpu >= GGML_TOPO_MAX_PUS) {
        return false;
    }
    return (s->words[cpu / 64] & (1ULL << (cpu % 64))) != 0;
}

int32_t ggml_topology_cpuset_count(const struct ggml_topology_cpuset * s) {
    if (!s) {
        return 0;
    }
    int32_t total = 0;
    for (int w = 0; w < GGML_TOPO_MASK_WORDS; ++w) {
        uint64_t x = s->words[w];
        while (x) {
            x &= (x - 1);
            ++total;
        }
    }
    return total;
}

void ggml_topology_cpuset_and(
        struct ggml_topology_cpuset       * dst,
        const struct ggml_topology_cpuset * a,
        const struct ggml_topology_cpuset * b) {
    if (!dst || !a || !b) {
        return;
    }
    for (int w = 0; w < GGML_TOPO_MASK_WORDS; ++w) {
        dst->words[w] = a->words[w] & b->words[w];
    }
}

struct ggml_topology_isa_caps ggml_topology_get_isa_caps(void) {
    auto & s = get_host_singleton();
    if (!s.ready.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(s.mtx);
        ensure_initialized_locked(s);
    }
    return s.snap.isa;
}

const struct ggml_topology_snapshot * ggml_topology_get_snapshot(void) {
    auto & s = get_host_singleton();
    if (!s.ready.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(s.mtx);
        ensure_initialized_locked(s);
    }
    return &s.snap;
}

int32_t ggml_topology_default_math_workers(void) {
    auto & s = get_host_singleton();
    if (!s.ready.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(s.mtx);
        ensure_initialized_locked(s);
    }
    const auto & snap = s.snap;
    if (snap.policy == GGML_CPU_ARCH_POLICY_AMD_CMT_PILEDRIVER && !piledriver_policy_disabled() && snap.n_accessible_cus > 0) {
        return snap.n_accessible_cus;
    }
    if (snap.policy == GGML_CPU_ARCH_POLICY_HETEROGENEOUS_HYBRID && !p_core_pinning_disabled() && snap.p_cores_logical > 0) {
        struct ggml_topology_cpuset eff;
        ggml_topology_cpuset_and(&eff, &snap.allowed_mask, &snap.inherited_mask);
        ggml_topology_cpuset_and(&eff, &eff, &snap.p_core_mask);
        const int32_t cnt = ggml_topology_cpuset_count(&eff);
        return cnt > 0 ? cnt : snap.p_cores_logical;
    }
    struct ggml_topology_cpuset eff;
    ggml_topology_cpuset_and(&eff, &snap.allowed_mask, &snap.inherited_mask);
    const int32_t cnt = ggml_topology_cpuset_count(&eff);
    if (cnt > 0) {
        return cnt;
    }
    const unsigned int hw = std::thread::hardware_concurrency();
    return hw > 0 ? static_cast<int32_t>(hw) : 1;
}

int32_t ggml_topology_default_physical_cores(void) {
    auto & s = get_host_singleton();
    std::lock_guard<std::mutex> lock(s.mtx);
    ensure_initialized_locked(s);
    const auto & snap = s.snap;
    if (snap.policy == GGML_CPU_ARCH_POLICY_AMD_CMT_PILEDRIVER && !piledriver_policy_disabled() && snap.n_accessible_cus > 0) {
        return snap.n_accessible_cus;
    }
    if (snap.policy == GGML_CPU_ARCH_POLICY_HETEROGENEOUS_HYBRID && !p_core_pinning_disabled() && snap.p_cores_physical > 0) {
        return snap.p_cores_physical;
    }
    if (snap.n_physical_cores > 0) {
        return snap.n_physical_cores;
    }
    const unsigned int hw = std::thread::hardware_concurrency();
    return hw > 0 ? static_cast<int32_t>(hw) : 1;
}

uint32_t ggml_topology_default_poll(void) {
    auto & s = get_host_singleton();
    std::lock_guard<std::mutex> lock(s.mtx);
    ensure_initialized_locked(s);
    if (s.snap.policy == GGML_CPU_ARCH_POLICY_AMD_CMT_PILEDRIVER && !piledriver_policy_disabled()) {
        return 0;
    }
    return 50;
}

bool ggml_topology_compute_plan(
        const struct ggml_topology_snapshot * snap,
        int32_t                               requested_workers,
        const struct ggml_topology_cpuset   * user_mask,
        bool                                  user_mask_valid,
        bool                                  strict_cpu,
        int32_t                               numa_strategy,
        struct ggml_topology_worker_plan    * out_plan) {
    if (!snap || !out_plan) {
        return false;
    }
    std::memset(out_plan, 0, sizeof(*out_plan));
    out_plan->policy = snap->policy;
    out_plan->used_explicit_user_mask = user_mask_valid;

    // 1. Compose base eligible mask = allowed_mask ∩ inherited_mask (never broaden inherited).
    struct ggml_topology_cpuset base_mask;
    ggml_topology_cpuset_and(&base_mask, &snap->allowed_mask, &snap->inherited_mask);
    if (ggml_topology_cpuset_count(&base_mask) == 0) {
        base_mask = snap->allowed_mask;
    }

    // Apply explicit user mask intersection (never violate external restrictions).
    struct ggml_topology_cpuset effective = base_mask;
    if (user_mask_valid && user_mask) {
        struct ggml_topology_cpuset intersected;
        ggml_topology_cpuset_and(&intersected, &base_mask, user_mask);
        if (ggml_topology_cpuset_count(&intersected) > 0) {
            effective = intersected;
        }
    }

    // Policy name & default workers.
    if (snap->policy == GGML_CPU_ARCH_POLICY_AMD_CMT_PILEDRIVER && !piledriver_policy_disabled() && snap->n_accessible_cus > 0) {
        std::snprintf(out_plan->policy_name, sizeof(out_plan->policy_name), "cmt_spread");
        out_plan->default_workers = snap->n_accessible_cus;
    } else if (snap->policy == GGML_CPU_ARCH_POLICY_HETEROGENEOUS_HYBRID && !p_core_pinning_disabled() && snap->p_cores_logical > 0) {
        std::snprintf(out_plan->policy_name, sizeof(out_plan->policy_name), "hybrid_p_cores");
        if (!user_mask_valid) {
            struct ggml_topology_cpuset p_eff;
            ggml_topology_cpuset_and(&p_eff, &effective, &snap->p_core_mask);
            if (ggml_topology_cpuset_count(&p_eff) > 0) {
                effective = p_eff;
            }
        }
        out_plan->default_workers = std::max(1, ggml_topology_cpuset_count(&effective));
    } else {
        std::snprintf(out_plan->policy_name, sizeof(out_plan->policy_name), "homogeneous");
        out_plan->default_workers = std::max(1, ggml_topology_cpuset_count(&effective));
    }

    const int32_t n_workers = std::clamp(
        requested_workers > 0 ? requested_workers : out_plan->default_workers,
        1,
        GGML_TOPO_MAX_PUS);
    out_plan->n_workers = n_workers;

    // 2. Piledriver CMT placement (unless user forced non-Piledriver unrestricted OS scheduling).
    if (snap->policy == GGML_CPU_ARCH_POLICY_AMD_CMT_PILEDRIVER &&
        !piledriver_policy_disabled() &&
        snap->n_cus > 0) {
        // Collect CUs that have at least 1 PU in `effective`, grouped by (package, numa_node).
        struct pu_candidate {
            int32_t pu_os;
            int32_t cu_idx;
            int32_t numa_node;
            int32_t package_id;
        };
        struct cu_bucket {
            int32_t cu_idx;
            int32_t numa_node;
            int32_t package_id;
            std::vector<int32_t> pus;
        };
        std::vector<cu_bucket> active_cus;
        for (int c = 0; c < snap->n_cus; ++c) {
            const auto & cu = snap->cus[c];
            cu_bucket b;
            b.cu_idx     = cu.composite_index;
            b.numa_node  = cu.numa_node_id;
            b.package_id = cu.package_id;
            for (int k = 0; k < cu.n_pus; ++k) {
                const int pu_i = cu.pu_indices[k];
                const int os_i = snap->pus[pu_i].os_index;
                if (ggml_topology_cpuset_isset(&effective, os_i)) {
                    b.pus.push_back(os_i);
                }
            }
            if (!b.pus.empty()) {
                std::sort(b.pus.begin(), b.pus.end());
                active_cus.push_back(std::move(b));
            }
        }

        if (!active_cus.empty()) {
            // Order CUs round-robin across distinct (package_id, numa_node) buckets for balanced
            // memory-controller / HyperTransport utilization, unless user chose NUMA ISOLATE.
            std::vector<std::pair<int32_t, int32_t>> domains;
            for (const auto & b : active_cus) {
                std::pair<int32_t, int32_t> d = { b.package_id, b.numa_node };
                if (std::find(domains.begin(), domains.end(), d) == domains.end()) {
                    domains.push_back(d);
                }
            }
            std::sort(domains.begin(), domains.end());

            std::vector<cu_bucket> ordered_cus;
            ordered_cus.reserve(active_cus.size());
            if (numa_strategy == 2 /* GGML_NUMA_STRATEGY_ISOLATE */) {
                // Keep socket/node 0 locality together when isolating.
                for (const auto & d : domains) {
                    for (const auto & b : active_cus) {
                        if (b.package_id == d.first && b.numa_node == d.second) {
                            ordered_cus.push_back(b);
                        }
                    }
                }
            } else {
                // Round-robin across (package, numa_node) domains: e.g. node0, node1, node2, node3, then 2nd CU per node.
                std::vector<std::vector<cu_bucket>> by_domain(domains.size());
                size_t max_depth = 0;
                for (size_t di = 0; di < domains.size(); ++di) {
                    for (const auto & b : active_cus) {
                        if (b.package_id == domains[di].first && b.numa_node == domains[di].second) {
                            by_domain[di].push_back(b);
                        }
                    }
                    max_depth = std::max(max_depth, by_domain[di].size());
                }
                for (size_t round = 0; round < max_depth; ++round) {
                    for (size_t di = 0; di < domains.size(); ++di) {
                        if (round < by_domain[di].size()) {
                            ordered_cus.push_back(by_domain[di][round]);
                        }
                    }
                }
            }

            // Build pass-ordered candidate PUs:
            // Pass 0 picks 1st PU of every distinct CU first (0..n_cus-1);
            // Pass 1+ picks 2nd sibling PU of each CU (only reached when n_workers > accessible CUs).
            std::vector<pu_candidate> slots;
            size_t max_pu_per_cu = 0;
            for (const auto & b : ordered_cus) {
                max_pu_per_cu = std::max(max_pu_per_cu, b.pus.size());
            }
            for (size_t pass = 0; pass < max_pu_per_cu; ++pass) {
                for (const auto & b : ordered_cus) {
                    if (pass < b.pus.size()) {
                        slots.push_back({ b.pus[pass], b.cu_idx, b.numa_node, b.package_id });
                    }
                }
            }

            out_plan->pin_threads = true;
            std::vector<int32_t> cu_counts(static_cast<size_t>(snap->n_cus), 0);
            for (int32_t w = 0; w < n_workers; ++w) {
                auto & wa = out_plan->workers[w];
                const auto & chosen = slots[static_cast<size_t>(w) % slots.size()];
                wa.target_pu        = chosen.pu_os;
                wa.target_cu        = chosen.cu_idx;
                wa.numa_node_id     = chosen.numa_node;
                wa.package_id       = chosen.package_id;
                wa.strict_single_pu = true;
                ggml_topology_cpuset_zero(&wa.mask);
                ggml_topology_cpuset_set(&wa.mask, chosen.pu_os);
                if (chosen.cu_idx >= 0 && chosen.cu_idx < snap->n_cus) {
                    cu_counts[static_cast<size_t>(chosen.cu_idx)]++;
                    out_plan->workers_per_cu_max = std::max(
                        out_plan->workers_per_cu_max,
                        cu_counts[static_cast<size_t>(chosen.cu_idx)]);
                }
            }
            return true;
        }
    }

    // 3. Generic / Hybrid placement across `effective`.
    std::vector<int32_t> eligible_pus;
    for (int i = 0; i < snap->n_pus; ++i) {
        if (ggml_topology_cpuset_isset(&effective, snap->pus[i].os_index)) {
            eligible_pus.push_back(snap->pus[i].os_index);
        }
    }
    if (eligible_pus.empty()) {
        const int first = first_set_bit(&effective);
        if (first >= 0) {
            eligible_pus.push_back(first);
        }
    }

    const bool hybrid_p_pin = (snap->policy == GGML_CPU_ARCH_POLICY_HETEROGENEOUS_HYBRID &&
                               !p_core_pinning_disabled() &&
                               snap->p_cores_logical > 0);
    out_plan->pin_threads = user_mask_valid || strict_cpu || hybrid_p_pin;
    for (int32_t w = 0; w < n_workers; ++w) {
        auto & wa = out_plan->workers[w];
        if ((user_mask_valid && strict_cpu) || (strict_cpu && !eligible_pus.empty())) {
            const int32_t pu_os = eligible_pus[static_cast<size_t>(w) % eligible_pus.size()];
            wa.target_pu        = pu_os;
            wa.target_cu        = -1;
            wa.strict_single_pu = true;
            ggml_topology_cpuset_zero(&wa.mask);
            ggml_topology_cpuset_set(&wa.mask, pu_os);
        } else {
            wa.target_pu        = -1;
            wa.target_cu        = -1;
            wa.strict_single_pu = false;
            wa.mask             = effective;
        }
        wa.numa_node_id = -1;
        wa.package_id   = -1;
        for (int i = 0; i < snap->n_pus; ++i) {
            if (snap->pus[i].os_index == wa.target_pu) {
                wa.numa_node_id = snap->pus[i].numa_node_id;
                wa.package_id   = snap->pus[i].package_id;
                break;
            }
        }
    }
    return true;
}

bool ggml_topology_pin_process_hybrid_p_cores(void) {
    auto & s = get_host_singleton();
    std::lock_guard<std::mutex> lock(s.mtx);
    ensure_initialized_locked(s);

    if (p_core_pinning_disabled() ||
        s.snap.policy != GGML_CPU_ARCH_POLICY_HETEROGENEOUS_HYBRID ||
        !s.topo) {
        return false;
    }
    if (s.pinned_p_cores) {
        return true;
    }

    hwloc_cpuset_t pset = hwloc_bitmap_alloc();
    hwloc_cpuset_t cur  = hwloc_bitmap_alloc();
    if (!pset || !cur) {
        if (pset) hwloc_bitmap_free(pset);
        if (cur)  hwloc_bitmap_free(cur);
        return false;
    }
    cpuset_to_hwloc(&s.snap.p_core_mask, pset);
    cpuset_to_hwloc(&s.snap.inherited_mask, cur);
    hwloc_bitmap_and(pset, pset, cur);

    bool ok = false;
    if (!hwloc_bitmap_iszero(pset)) {
        if (!s.saved_proc_cpuset) {
            s.saved_proc_cpuset = hwloc_bitmap_dup(cur);
        }
        if (hwloc_set_cpubind(s.topo, pset, HWLOC_CPUBIND_PROCESS) == 0) {
            ok = true;
            s.pinned_p_cores   = true;
            struct ggml_topology_cpuset active_cs;
            hwloc_to_cpuset(pset, &active_cs);
            s.active_proc_mask = active_cs.words[0];

#if defined(_WIN32)
            struct {
                ULONG Version;
                ULONG ControlMask;
                ULONG StateMask;
            } pts = { 1, 0x1, 0 };
            SetProcessInformation(GetCurrentProcess(), static_cast<PROCESS_INFORMATION_CLASS>(4), &pts, sizeof(pts));
#endif
        }
    }
    hwloc_bitmap_free(pset);
    hwloc_bitmap_free(cur);
    return ok;
}

void ggml_topology_restore_process_affinity(void) {
    auto & s = get_host_singleton();
    std::lock_guard<std::mutex> lock(s.mtx);
    if (!s.initialized || !s.topo || !s.pinned_p_cores || !s.saved_proc_cpuset) {
        return;
    }
    if (hwloc_set_cpubind(s.topo, s.saved_proc_cpuset, HWLOC_CPUBIND_PROCESS) == 0) {
        s.pinned_p_cores = false;
        struct ggml_topology_cpuset restored;
        hwloc_to_cpuset(s.saved_proc_cpuset, &restored);
        s.active_proc_mask = restored.words[0];
    }
}

bool ggml_topology_is_process_pinned_p_cores(void) {
    auto & s = get_host_singleton();
    std::lock_guard<std::mutex> lock(s.mtx);
    ensure_initialized_locked(s);
    return s.pinned_p_cores;
}

uint64_t ggml_topology_get_active_process_mask_u64(void) {
    auto & s = get_host_singleton();
    std::lock_guard<std::mutex> lock(s.mtx);
    ensure_initialized_locked(s);
    return s.active_proc_mask;
}

bool ggml_topology_bind_thread_cpuset(const struct ggml_topology_cpuset * req_mask) {
    if (!req_mask) {
        return false;
    }
    auto & s = get_host_singleton();
    std::lock_guard<std::mutex> lock(s.mtx);
    ensure_initialized_locked(s);
    if (!s.topo || !s.snap.support_thread_cpubind) {
        return false;
    }

    // Compose with allowed ∩ inherited so we never broaden external restrictions or pass empty mask.
    struct ggml_topology_cpuset base;
    ggml_topology_cpuset_and(&base, &s.snap.allowed_mask, &s.snap.inherited_mask);
    struct ggml_topology_cpuset eff;
    ggml_topology_cpuset_and(&eff, &base, req_mask);
    if (ggml_topology_cpuset_count(&eff) == 0) {
        return false;
    }

    hwloc_cpuset_t hset = hwloc_bitmap_alloc();
    if (!hset) {
        return false;
    }
    cpuset_to_hwloc(&eff, hset);
    const int rc = hwloc_set_cpubind(s.topo, hset, HWLOC_CPUBIND_THREAD);
    hwloc_bitmap_free(hset);
    if (rc != 0) {
        GGML_LOG_WARN("%s: hwloc_set_cpubind(THREAD) failed (rc=%d)\n", __func__, rc);
        return false;
    }
    return true;
}

bool ggml_topology_bind_thread_pu(int32_t pu_os_index) {
    if (pu_os_index < 0 || pu_os_index >= GGML_TOPO_MAX_PUS) {
        return false;
    }
    struct ggml_topology_cpuset mask;
    ggml_topology_cpuset_zero(&mask);
    ggml_topology_cpuset_set(&mask, pu_os_index);
    return ggml_topology_bind_thread_cpuset(&mask);
}

bool ggml_topology_get_thread_cpuset(struct ggml_topology_cpuset * out_mask) {
    if (!out_mask) {
        return false;
    }
    ggml_topology_cpuset_zero(out_mask);
    auto & s = get_host_singleton();
    std::lock_guard<std::mutex> lock(s.mtx);
    ensure_initialized_locked(s);
    if (!s.topo) {
        return false;
    }
    hwloc_cpuset_t hset = hwloc_bitmap_alloc();
    if (!hset) {
        return false;
    }
    const int rc = hwloc_get_cpubind(s.topo, hset, HWLOC_CPUBIND_THREAD);
    if (rc == 0) {
        hwloc_to_cpuset(hset, out_mask);
    }
    hwloc_bitmap_free(hset);
    return rc == 0;
}

bool ggml_topology_compose_and_bind_numa(
        const struct ggml_topology_cpuset * pre_numa_mask,
        int32_t                             numa_node_id,
        bool                                isolate_to_node) {
    auto & s = get_host_singleton();
    std::lock_guard<std::mutex> lock(s.mtx);
    ensure_initialized_locked(s);
    if (!s.topo || s.snap.n_numa_nodes <= 1 || numa_node_id < 0) {
        return false;
    }

    hwloc_obj_t node = hwloc_get_numanode_obj_by_os_index(s.topo, static_cast<unsigned>(numa_node_id));
    if (!node || !node->cpuset) {
        return false;
    }

    struct ggml_topology_cpuset node_cpuset;
    hwloc_to_cpuset(node->cpuset, &node_cpuset);

    struct ggml_topology_cpuset base;
    ggml_topology_cpuset_and(&base, &s.snap.allowed_mask, &s.snap.inherited_mask);

    struct ggml_topology_cpuset worker_base = (pre_numa_mask && ggml_topology_cpuset_count(pre_numa_mask) > 0)
                                              ? *pre_numa_mask
                                              : base;
    struct ggml_topology_cpuset composed;
    ggml_topology_cpuset_and(&composed, &worker_base, &node_cpuset);

    if (ggml_topology_cpuset_count(&composed) == 0) {
        // Composition is empty (e.g., worker is already strictly pinned to a CU on another NUMA node).
        // Never overwrite/destroy existing worker placement with an unpinned or cross-CU mask unless
        // isolate_to_node is explicitly requested and node intersects `base`.
        if (!isolate_to_node) {
            return false;
        }
        ggml_topology_cpuset_and(&composed, &base, &node_cpuset);
        if (ggml_topology_cpuset_count(&composed) == 0) {
            return false;
        }
    }

    hwloc_cpuset_t target = hwloc_bitmap_alloc();
    if (!target) {
        return false;
    }
    cpuset_to_hwloc(&composed, target);
    const int cpu_rc = s.snap.support_thread_cpubind
                         ? hwloc_set_cpubind(s.topo, target, HWLOC_CPUBIND_THREAD)
                         : 0;
    hwloc_bitmap_free(target);

    if (s.snap.support_thread_membind && node->nodeset) {
        hwloc_set_membind(s.topo, node->nodeset, HWLOC_MEMBIND_BIND, HWLOC_MEMBIND_THREAD | HWLOC_MEMBIND_BYNODESET);
    }
    return cpu_rc == 0;
}

bool ggml_topology_interleave_memory(void * ptr, size_t bytes) {
    if (!ptr || bytes == 0) {
        return false;
    }
    auto & s = get_host_singleton();
    std::lock_guard<std::mutex> lock(s.mtx);
    ensure_initialized_locked(s);
    if (!s.topo || s.snap.n_numa_nodes <= 1 || !s.snap.support_interleave_membind) {
        return false;
    }
    hwloc_const_nodeset_t nodeset = hwloc_topology_get_allowed_nodeset(s.topo);
    if (!nodeset || hwloc_bitmap_weight(nodeset) <= 1) {
        return false;
    }
    const int rc = hwloc_set_area_membind(
        s.topo, ptr, bytes, nodeset, HWLOC_MEMBIND_INTERLEAVE, HWLOC_MEMBIND_BYNODESET);
    return rc == 0;
}

bool ggml_topology_bind_memory_to_node(void * ptr, size_t bytes, int32_t numa_node_id) {
    if (!ptr || bytes == 0 || numa_node_id < 0) {
        return false;
    }
    auto & s = get_host_singleton();
    std::lock_guard<std::mutex> lock(s.mtx);
    ensure_initialized_locked(s);
    if (!s.topo || s.snap.n_numa_nodes <= 1) {
        return false;
    }
    hwloc_obj_t node = hwloc_get_numanode_obj_by_os_index(s.topo, static_cast<unsigned>(numa_node_id));
    if (!node || !node->nodeset) {
        return false;
    }
    int rc = hwloc_set_area_membind(
        s.topo, ptr, bytes, node->nodeset, HWLOC_MEMBIND_BIND, HWLOC_MEMBIND_BYNODESET | HWLOC_MEMBIND_MIGRATE);
    if (rc != 0) {
        rc = hwloc_set_area_membind(
            s.topo, ptr, bytes, node->nodeset, HWLOC_MEMBIND_BIND, HWLOC_MEMBIND_BYNODESET);
    }
    return rc == 0;
}

bool ggml_topology_numa_shard_enabled(void) {
    if (is_env_false(std::getenv("BEEHIVE_NUMA_SHARD"))) {
        return false;
    }
    const auto * snap = ggml_topology_get_snapshot();
    return snap && snap->n_numa_nodes > 1 && snap->support_thread_membind;
}

bool ggml_topology_bind_tensor_numa_shards_ex(
        void    * base,
        int64_t   nr0,
        size_t    row_bytes,
        int64_t   col_align,
        int64_t   super_tile_rows) {
    if (!base || nr0 <= 0 || row_bytes == 0 || col_align <= 0) {
        return false;
    }
    if (!ggml_topology_numa_shard_enabled()) {
        return false;
    }
    const int64_t eff_align = super_tile_rows > col_align ? super_tile_rows : col_align;
    const auto * snap = ggml_topology_get_snapshot();
    const int32_t nth = ggml_topology_default_math_workers();
    if (nth <= 1 || nr0 < nth * eff_align) {
        return ggml_topology_interleave_memory(base, (size_t)nr0 * row_bytes);
    }

    struct ggml_topology_worker_plan plan;
    if (!ggml_topology_compute_plan(snap, nth, nullptr, false, false, 0, &plan) || plan.n_workers != nth) {
        return ggml_topology_interleave_memory(base, (size_t)nr0 * row_bytes);
    }

    struct ggml_topology_phys_alloc_info ainfo {};
    const bool have_ainfo = ggml_topology_phys_query(base, &ainfo);
    const size_t backing_page = have_ainfo ? ainfo.backing_page_bytes : 4096;
    const bool is_hugetlb = have_ainfo && ainfo.used_hugetlb;
    const bool is_thp     = have_ainfo && ainfo.used_thp;

    if (is_hugetlb && backing_page >= 2 * 1024 * 1024) {
        const size_t total_bytes = static_cast<size_t>(nr0) * row_bytes;
        const size_t min_sharded_bytes = static_cast<size_t>(std::max<uint32_t>(2, snap ? snap->n_numa_nodes : 2)) * backing_page;
        if (total_bytes < min_sharded_bytes) {
            return ggml_topology_interleave_memory(base, total_bytes);
        }
    }

    const int64_t dr0 = (nr0 + nth - 1) / nth;
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(base);
    constexpr size_t k_small_page = 4096;
    constexpr size_t k_huge_page  = 2 * 1024 * 1024;
    bool any_bound = false;

    for (int32_t ith = 0; ith < nth; ++ith) {
        const int32_t node_id = plan.workers[ith].numa_node_id;
        if (node_id < 0) {
            continue;
        }
        int64_t s0 = dr0 * ith;
        int64_t e0 = std::min<int64_t>(s0 + dr0, nr0);
        if (eff_align > 1) {
            s0 = (s0 % eff_align) ? s0 + eff_align - (s0 % eff_align) : s0;
            e0 = (e0 % eff_align) ? e0 + eff_align - (e0 % eff_align) : e0;
            e0 = std::min<int64_t>(e0, nr0);
        }
        if (s0 >= e0) {
            continue;
        }
        const uintptr_t raw_start = base_addr + static_cast<size_t>(s0) * row_bytes;
        const uintptr_t raw_end   = base_addr + static_cast<size_t>(e0) * row_bytes;
        if (is_hugetlb && backing_page >= k_huge_page) {
            const uintptr_t h_start = (raw_start + backing_page - 1) & ~(static_cast<uintptr_t>(backing_page - 1));
            const uintptr_t h_end   = raw_end & ~(static_cast<uintptr_t>(backing_page - 1));
            if (h_end > h_start) {
                if (ggml_topology_bind_memory_to_node(reinterpret_cast<void *>(h_start), static_cast<size_t>(h_end - h_start), node_id)) {
                    any_bound = true;
                }
            }
            continue;
        }

        // Align strictly inside [raw_start, raw_end) so neighboring workers' slices never share a bound page.
        const uintptr_t p_start = (raw_start + k_small_page - 1) & ~(static_cast<uintptr_t>(k_small_page - 1));
        const uintptr_t p_end   = raw_end & ~(static_cast<uintptr_t>(k_small_page - 1));
        if (p_end <= p_start) {
            continue;
        }
        const size_t span = static_cast<size_t>(p_end - p_start);
#if !defined(_WIN32) && defined(MADV_NOHUGEPAGE)
        if (is_thp && span < k_huge_page) {
            // Sub-2 MiB shard on THP-enabled VMA: keep 4 KiB pages so khugepaged doesn't merge across nodes.
            (void) madvise(reinterpret_cast<void *>(p_start), span, MADV_NOHUGEPAGE);
        } else if (is_thp && span >= k_huge_page) {
            const uintptr_t h_start = (p_start + k_huge_page - 1) & ~(static_cast<uintptr_t>(k_huge_page - 1));
            const uintptr_t h_end   = p_end & ~(static_cast<uintptr_t>(k_huge_page - 1));
            if (h_start > p_start) {
                (void) madvise(reinterpret_cast<void *>(p_start), static_cast<size_t>(h_start - p_start), MADV_NOHUGEPAGE);
            }
            if (p_end > h_end) {
                (void) madvise(reinterpret_cast<void *>(h_end), static_cast<size_t>(p_end - h_end), MADV_NOHUGEPAGE);
            }
        }
#else
        GGML_UNUSED(is_thp);
        GGML_UNUSED(k_huge_page);
        GGML_UNUSED(span);
#endif
        if (ggml_topology_bind_memory_to_node(reinterpret_cast<void *>(p_start), static_cast<size_t>(p_end - p_start), node_id)) {
            any_bound = true;
        }
    }
    return any_bound;
}

bool ggml_topology_bind_tensor_numa_shards(
        void    * base,
        int64_t   nr0,
        size_t    row_bytes,
        int64_t   col_align) {
    return ggml_topology_bind_tensor_numa_shards_ex(base, nr0, row_bytes, col_align, 1);
}

int64_t ggml_topology_kv_stripe_rows(void) {
    if (is_env_false(std::getenv("BEEHIVE_KV_NUMA_STRIPE"))) {
        return 0;
    }
    if (!ggml_topology_numa_shard_enabled()) {
        return 0;
    }
    const char * env = std::getenv("BEEHIVE_KV_STRIPE_ROWS");
    if (env && env[0]) {
        const int64_t v = std::atoi(env);
        if (v >= 64 && (v % 64) == 0) {
            return v;
        }
    }
    return 64;
}

bool ggml_topology_bind_kv_numa_stripes(
        void    * base,
        int64_t   n_rows,
        size_t    row_bytes,
        int64_t   stripe_rows) {
    if (!base || n_rows <= 0 || row_bytes == 0 || stripe_rows <= 0) {
        return false;
    }
    if (!ggml_topology_numa_shard_enabled()) {
        return false;
    }
    const auto * snap = ggml_topology_get_snapshot();
    const int32_t nth = ggml_topology_default_math_workers();
    if (!snap || snap->n_numa_nodes <= 1 || nth <= 1 || n_rows < stripe_rows * 2) {
        return ggml_topology_interleave_memory(base, (size_t)n_rows * row_bytes);
    }

    struct ggml_topology_worker_plan plan;
    if (!ggml_topology_compute_plan(snap, nth, nullptr, false, false, 0, &plan) || plan.n_workers != nth) {
        return ggml_topology_interleave_memory(base, (size_t)n_rows * row_bytes);
    }

    int32_t node_ids[GGML_TOPO_MAX_NODES] = {};
    int32_t n_active = 0;
    for (int32_t i = 0; i < nth; ++i) {
        const int32_t nid = plan.workers[i].numa_node_id;
        if (nid < 0) continue;
        bool seen = false;
        for (int32_t k = 0; k < n_active; ++k) {
            if (node_ids[k] == nid) { seen = true; break; }
        }
        if (!seen && n_active < GGML_TOPO_MAX_NODES) {
            node_ids[n_active++] = nid;
        }
    }
    if (n_active <= 1) {
        return ggml_topology_interleave_memory(base, (size_t)n_rows * row_bytes);
    }

    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(base);
    struct ggml_topology_phys_alloc_info ainfo {};
    const bool have_ainfo = ggml_topology_phys_query(base, &ainfo);
    const bool is_hugetlb = have_ainfo && ainfo.used_hugetlb;
    const bool is_thp     = have_ainfo && ainfo.used_thp;
    const size_t page_sz  = (is_hugetlb && ainfo.backing_page_bytes >= 2 * 1024 * 1024) ? ainfo.backing_page_bytes : 4096;
    bool any_bound = false;
    int64_t stripe_idx = 0;
    for (int64_t r0 = 0; r0 < n_rows; r0 += stripe_rows, ++stripe_idx) {
        const int64_t r1 = std::min<int64_t>(r0 + stripe_rows, n_rows);
        const int32_t nid = node_ids[stripe_idx % n_active];
        const uintptr_t raw_start = base_addr + static_cast<size_t>(r0) * row_bytes;
        const uintptr_t raw_end   = base_addr + static_cast<size_t>(r1) * row_bytes;
        const uintptr_t p_start = (raw_start + page_sz - 1) & ~(static_cast<uintptr_t>(page_sz - 1));
        const uintptr_t p_end   = raw_end & ~(static_cast<uintptr_t>(page_sz - 1));
        if (p_end > p_start) {
#if !defined(_WIN32) && defined(MADV_NOHUGEPAGE)
            if (is_thp && !is_hugetlb && static_cast<size_t>(p_end - p_start) < 2 * 1024 * 1024) {
                (void) madvise(reinterpret_cast<void *>(p_start), static_cast<size_t>(p_end - p_start), MADV_NOHUGEPAGE);
            }
#else
            GGML_UNUSED(is_thp);
#endif
            if (ggml_topology_bind_memory_to_node(reinterpret_cast<void *>(p_start), static_cast<size_t>(p_end - p_start), nid)) {
                any_bound = true;
            }
        }
    }
    if (!any_bound) {
        return ggml_topology_interleave_memory(base, (size_t)n_rows * row_bytes);
    }
    return true;
}

bool ggml_topology_bind_recurrent_numa_heads(
        void    * base,
        int64_t   n_rows,
        size_t    row_bytes,
        int64_t   n_heads,
        size_t    head_bytes) {
    if (!base || n_rows <= 0 || row_bytes == 0 || n_heads <= 0 || head_bytes == 0) {
        return false;
    }
    if (!ggml_topology_numa_shard_enabled()) {
        return false;
    }
    const auto * snap = ggml_topology_get_snapshot();
    const int32_t nth = ggml_topology_default_math_workers();
    if (!snap || snap->n_numa_nodes <= 1 || nth <= 1 || n_heads < nth) {
        return ggml_topology_interleave_memory(base, (size_t)n_rows * row_bytes);
    }

    struct ggml_topology_worker_plan plan;
    if (!ggml_topology_compute_plan(snap, nth, nullptr, false, false, 0, &plan) || plan.n_workers != nth) {
        return ggml_topology_interleave_memory(base, (size_t)n_rows * row_bytes);
    }

    const int64_t dr = (n_heads + nth - 1) / nth;
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(base);
    struct ggml_topology_phys_alloc_info ainfo {};
    const bool have_ainfo = ggml_topology_phys_query(base, &ainfo);
    const bool is_hugetlb = have_ainfo && ainfo.used_hugetlb;
    const bool is_thp     = have_ainfo && ainfo.used_thp;
    const size_t page_sz  = (is_hugetlb && ainfo.backing_page_bytes >= 2 * 1024 * 1024) ? ainfo.backing_page_bytes : 4096;
    bool any_bound = false;

    for (int64_t row = 0; row < n_rows; ++row) {
        const uintptr_t row_addr = base_addr + static_cast<size_t>(row) * row_bytes;
        for (int32_t ith = 0; ith < nth; ++ith) {
            const int32_t node_id = plan.workers[ith].numa_node_id;
            if (node_id < 0) {
                continue;
            }
            const int64_t h0 = dr * ith;
            const int64_t h1 = std::min<int64_t>(h0 + dr, n_heads);
            if (h0 >= h1) {
                continue;
            }
            const uintptr_t raw_start = row_addr + static_cast<size_t>(h0) * head_bytes;
            const uintptr_t raw_end   = row_addr + static_cast<size_t>(h1) * head_bytes;
            // Align strictly inside [raw_start, raw_end) so adjacent NUMA slices never share a bound page.
            const uintptr_t p_start = (raw_start + page_sz - 1) & ~(static_cast<uintptr_t>(page_sz - 1));
            const uintptr_t p_end   = raw_end & ~(static_cast<uintptr_t>(page_sz - 1));
            if (p_end > p_start) {
#if !defined(_WIN32) && defined(MADV_NOHUGEPAGE)
                if (is_thp && !is_hugetlb && static_cast<size_t>(p_end - p_start) < 2 * 1024 * 1024) {
                    (void) madvise(reinterpret_cast<void *>(p_start), static_cast<size_t>(p_end - p_start), MADV_NOHUGEPAGE);
                }
#else
                GGML_UNUSED(is_thp);
#endif
                if (ggml_topology_bind_memory_to_node(reinterpret_cast<void *>(p_start), static_cast<size_t>(p_end - p_start), node_id)) {
                    any_bound = true;
                }
            }
        }
    }
    if (!any_bound) {
        return ggml_topology_interleave_memory(base, (size_t)n_rows * row_bytes);
    }
    return true;
}

int32_t ggml_topology_find_cu_sibling_pu(
        const struct ggml_topology_snapshot * snap,
        int32_t                               primary_pu_os_index) {
    if (!snap || primary_pu_os_index < 0 || snap->policy != GGML_CPU_ARCH_POLICY_AMD_CMT_PILEDRIVER) {
        return -1;
    }
    for (int32_t c = 0; c < snap->n_cus; ++c) {
        const auto & cu = snap->cus[c];
        if (!cu.accessible || cu.n_pus < 2) {
            continue;
        }
        bool found_primary = false;
        int32_t sibling_os = -1;
        for (int32_t k = 0; k < cu.n_pus; ++k) {
            const int32_t pidx = cu.pu_indices[k];
            if (pidx < 0 || pidx >= snap->n_pus) {
                continue;
            }
            const auto & pu = snap->pus[pidx];
            if (!pu.allowed || !pu.inherited) {
                continue;
            }
            if (pu.os_index == primary_pu_os_index) {
                found_primary = true;
            } else if (sibling_os < 0) {
                sibling_os = pu.os_index;
            }
        }
        if (found_primary) {
            return sibling_os;
        }
    }
    return -1;
}

void ggml_topology_format_diagnostics(char * buf, size_t buf_size) {
    if (!buf || buf_size == 0) {
        return;
    }
    const auto * snap = ggml_topology_get_snapshot();
    const int32_t def_workers = ggml_topology_default_math_workers();
    const char * policy_str = "homogeneous";
    if (snap->policy == GGML_CPU_ARCH_POLICY_AMD_CMT_PILEDRIVER) {
        policy_str = "cmt_spread";
    } else if (snap->policy == GGML_CPU_ARCH_POLICY_HETEROGENEOUS_HYBRID) {
        policy_str = "hybrid_p_cores";
    }
    std::snprintf(buf, buf_size,
        "cpu.vendor=%s cpu.family=0x%x cpu.model=0x%x cpu.microarchitecture=%s "
        "cpu.packages=%d cpu.numa_nodes=%d cpu.cores=%d cpu.pus=%d cpu.compute_units=%d(accessible=%d) "
        "cpu.avx=%s cpu.avx2=%s cpu.fma=%s cpu.fma4=%s cpu.f16c=%s cpu.xop=%s cpu.sse4a=%s "
        "scheduler.policy=%s scheduler.default_workers=%d hwloc=%s",
        snap->isa.vendor[0] ? snap->isa.vendor : "unknown",
        snap->isa.family,
        snap->isa.model,
        snap->microarch,
        snap->n_packages,
        snap->n_numa_nodes,
        snap->n_physical_cores,
        snap->n_pus,
        snap->n_cus,
        snap->n_accessible_cus,
        snap->isa.avx ? "true" : "false",
        snap->isa.avx2 ? "true" : "false",
        snap->isa.fma ? "true" : "false",
        snap->isa.fma4 ? "true" : "false",
        snap->isa.f16c ? "true" : "false",
        snap->isa.xop ? "true" : "false",
        snap->isa.sse4a ? "true" : "false",
        policy_str,
        def_workers,
        snap->hwloc_loaded ? "2.16.0" : "fallback");
}

bool ggml_topology_probe_synthetic_for_test(
        const char                          * synthetic_desc,
        const struct ggml_topology_isa_caps * override_isa,
        struct ggml_topology_snapshot       * out_snap) {
    if (!synthetic_desc || !*synthetic_desc || !out_snap) {
        return false;
    }
    hwloc_topology_t topo = nullptr;
    if (hwloc_topology_init(&topo) != 0) {
        return false;
    }
    if (hwloc_topology_set_synthetic(topo, synthetic_desc) != 0 ||
        hwloc_topology_load(topo) != 0) {
        hwloc_topology_destroy(topo);
        return false;
    }
    const struct ggml_topology_isa_caps isa = override_isa ? *override_isa : probe_isa_caps_host();
    const bool ok = populate_snapshot_from_hwloc(topo, false, isa, out_snap);
    hwloc_topology_destroy(topo);
    return ok;
}

namespace {
struct sparse_row_mask_hint {
    std::atomic<const void *>     target_op { nullptr };
    std::atomic<const uint32_t *> row_mask  { nullptr };
    std::atomic<int64_t>          n_rows    { 0 };
};
sparse_row_mask_hint & get_sparse_hint() {
    static sparse_row_mask_hint h;
    return h;
}
} // namespace

void ggml_topology_set_sparse_row_mask(const void * target_op, const uint32_t * row_mask, int64_t n_rows) {
    auto & h = get_sparse_hint();
    if (!target_op || !row_mask || n_rows <= 0) {
        h.target_op.store(nullptr, std::memory_order_release);
        h.row_mask.store(nullptr, std::memory_order_release);
        h.n_rows.store(0, std::memory_order_release);
        return;
    }
    h.row_mask.store(row_mask, std::memory_order_relaxed);
    h.n_rows.store(n_rows, std::memory_order_relaxed);
    h.target_op.store(target_op, std::memory_order_release);
}

const uint32_t * ggml_topology_get_sparse_row_mask(const void * op, int64_t * out_n_rows) {
    const auto & h = get_sparse_hint();
    if (!op || h.target_op.load(std::memory_order_acquire) != op) {
        return nullptr;
    }
    if (out_n_rows) {
        *out_n_rows = h.n_rows.load(std::memory_order_relaxed);
    }
    return h.row_mask.load(std::memory_order_relaxed);
}

// ============================================================================
// Hardware Memory Hierarchy, Hugepage / Page-Colored Allocator, & N-D Layout
// ============================================================================

namespace {

struct phys_policy_state {
    std::mutex mtx;
    bool initialized = false;
    uint32_t layout_flags = GGML_TOPO_PHYS_ALL;
    enum ggml_topology_hugepage_mode hugepage_mode = GGML_TOPO_HUGEPAGE_AUTO;
    bool page_color_enabled = true;
    bool lmhead_stream_enabled = true;
    bool panel_supertile_enabled = true;
    bool gdn_stride_pad_enabled = true;
};

phys_policy_state & get_phys_policy_state() {
    static phys_policy_state st;
    return st;
}

std::string lower_str(const char * s) {
    std::string out(s ? s : "");
    for (char & c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

bool parse_bool_override(const char * env_val, bool fallback) {
    if (!env_val || !*env_val) {
        return fallback;
    }
    const std::string s = lower_str(env_val);
    if (s == "0" || s == "off" || s == "false" || s == "no" || s == "none") {
        return false;
    }
    if (s == "1" || s == "on" || s == "true" || s == "yes") {
        return true;
    }
    return fallback;
}

void ensure_phys_policy_locked(phys_policy_state & st) {
    if (st.initialized) {
        return;
    }
    // RW2 Round 2 empirical ablation on Opteron 6328 proved panel/stream/kv deliver
    // consistent gains while transient mmap+MADV_HUGEPAGE (pages) regresses dense Aion
    // decode by 25-34%. Keep auto on (PANEL | STREAM | KV_REC); keep pages opt-in via
    // BEEHIVE_PHYS_LAYOUT=pages/all or BEEHIVE_HUGEPAGES / BEEHIVE_PAGE_COLOR.
    constexpr uint32_t k_auto_default_flags =
        GGML_TOPO_PHYS_PANEL | GGML_TOPO_PHYS_STREAM | GGML_TOPO_PHYS_KV_REC;
    uint32_t flags = k_auto_default_flags;
    const char * layout_env = std::getenv("BEEHIVE_PHYS_LAYOUT");
    if (layout_env && *layout_env) {
        const std::string v = lower_str(layout_env);
        if (v == "off" || v == "0" || v == "false" || v == "none" || v == "native") {
            flags = GGML_TOPO_PHYS_NONE;
        } else if (v == "auto" || v == "1" || v == "on" || v == "nd") {
            flags = k_auto_default_flags;
        } else if (v == "all") {
            flags = GGML_TOPO_PHYS_ALL;
        } else {
            flags = GGML_TOPO_PHYS_NONE;
            size_t start = 0;
            while (start < v.size()) {
                size_t sep = v.find_first_of(",+:| ", start);
                if (sep == std::string::npos) {
                    sep = v.size();
                }
                const std::string tok = v.substr(start, sep - start);
                if (tok == "pages" || tok == "hugepage" || tok == "hugepages" || tok == "color") {
                    flags |= GGML_TOPO_PHYS_PAGES;
                } else if (tok == "panel" || tok == "panels" || tok == "supertile" || tok == "tile") {
                    flags |= GGML_TOPO_PHYS_PANEL;
                } else if (tok == "stream" || tok == "lmhead") {
                    flags |= GGML_TOPO_PHYS_STREAM;
                } else if (tok == "kv" || tok == "kvarn" || tok == "gdn" || tok == "lut" || tok == "conflict") {
                    flags |= GGML_TOPO_PHYS_KV_REC;
                } else if (tok == "all" || tok == "auto" || tok == "nd") {
                    flags |= GGML_TOPO_PHYS_ALL;
                }
                start = sep + 1;
            }
        }
    }

    enum ggml_topology_hugepage_mode hp_mode = (flags & GGML_TOPO_PHYS_PAGES) ? GGML_TOPO_HUGEPAGE_AUTO : GGML_TOPO_HUGEPAGE_OFF;
    const char * hp_env = std::getenv("BEEHIVE_HUGEPAGES");
    if (hp_env && *hp_env) {
        const std::string hv = lower_str(hp_env);
        if (hv == "0" || hv == "off" || hv == "false" || hv == "no" || hv == "none") {
            hp_mode = GGML_TOPO_HUGEPAGE_OFF;
        } else if (hv == "thp" || hv == "madv" || hv == "madvise") {
            hp_mode = GGML_TOPO_HUGEPAGE_THP;
        } else if (hv == "hugetlb" || hv == "2m" || hv == "map_hugetlb" || hv == "strict") {
            hp_mode = GGML_TOPO_HUGEPAGE_HUGETLB;
        } else if (hv == "auto" || hv == "1" || hv == "on") {
            hp_mode = GGML_TOPO_HUGEPAGE_AUTO;
        }
    }

    const bool page_color = parse_bool_override(std::getenv("BEEHIVE_PAGE_COLOR"), (flags & GGML_TOPO_PHYS_PAGES) != 0);
    const bool lmhead_stream = parse_bool_override(std::getenv("BEEHIVE_LMHEAD_STREAM"), (flags & GGML_TOPO_PHYS_STREAM) != 0);
    const bool panel_supertile = parse_bool_override(std::getenv("BEEHIVE_PANEL_SUPERTILE"), (flags & GGML_TOPO_PHYS_PANEL) != 0);
    const bool gdn_stride_pad = parse_bool_override(std::getenv("BEEHIVE_GDN_STRIDE_PAD"), (flags & GGML_TOPO_PHYS_KV_REC) != 0);

    if (!page_color && hp_mode == GGML_TOPO_HUGEPAGE_OFF) {
        flags &= ~GGML_TOPO_PHYS_PAGES;
    }
    if (!panel_supertile) {
        flags &= ~GGML_TOPO_PHYS_PANEL;
    } else {
        flags |= GGML_TOPO_PHYS_PANEL;
    }
    if (!lmhead_stream) {
        flags &= ~GGML_TOPO_PHYS_STREAM;
    } else {
        flags |= GGML_TOPO_PHYS_STREAM;
    }
    if (!gdn_stride_pad) {
        flags &= ~GGML_TOPO_PHYS_KV_REC;
    } else {
        flags |= GGML_TOPO_PHYS_KV_REC;
    }

    st.layout_flags = flags;
    st.hugepage_mode = hp_mode;
    st.page_color_enabled = page_color;
    st.lmhead_stream_enabled = lmhead_stream;
    st.panel_supertile_enabled = panel_supertile;
    st.gdn_stride_pad_enabled = gdn_stride_pad;
    st.initialized = true;
}

enum phys_alloc_backing {
    PHYS_BACKING_ALIGNED = 0,
    PHYS_BACKING_MMAP    = 1,
    PHYS_BACKING_WIN_LP  = 2,
};

struct phys_alloc_record {
    void * map_base;
    size_t map_size;
    struct ggml_topology_phys_alloc_info info;
    enum phys_alloc_backing backing;
};

struct phys_alloc_registry {
    std::mutex mtx;
    std::unordered_map<uintptr_t, phys_alloc_record> map;
    std::atomic<uint64_t> next_seq { 1 };
};

phys_alloc_registry & get_phys_registry() {
    static phys_alloc_registry reg;
    return reg;
}

#if !defined(_WIN32)
size_t read_linux_free_hugepages_2m() {
    FILE * f = std::fopen("/sys/kernel/mm/hugepages/hugepages-2048kB/free_hugepages", "r");
    if (!f) {
        return 0;
    }
    unsigned long long val = 0;
    const int n = std::fscanf(f, "%llu", &val);
    std::fclose(f);
    return n == 1 ? static_cast<size_t>(val) : 0;
}
#endif

} // namespace

void ggml_topology_get_mem_hierarchy(struct ggml_topology_mem_hierarchy * out) {
    if (!out) {
        return;
    }
    const auto * snap = ggml_topology_get_snapshot();
    const bool is_bdver2 = snap && (snap->policy == GGML_CPU_ARCH_POLICY_AMD_CMT_PILEDRIVER || (snap->isa.xop && snap->isa.fma4));
    const uint32_t n_nodes = snap && snap->n_numa_nodes > 0 ? static_cast<uint32_t>(snap->n_numa_nodes) : 1u;

    out->cache_line_bytes      = 64u;
    out->l1d_bytes             = is_bdver2 ? 16384u : 32768u;
    out->l1d_ways              = is_bdver2 ? 4u : 8u;
    out->l1d_bank_stride_bytes = 256u;
    out->l2_bytes              = is_bdver2 ? 2097152u : 1048576u;
    out->l2_ways               = 16u;
    out->l3_bytes_per_node     = is_bdver2 ? 6291456u : 16777216u;
    out->l3_ways               = is_bdver2 ? 48u : 16u;
    out->small_page_bytes      = 4096u;
    out->huge_page_bytes       = 2097152u;
    out->dct_channels_per_node = is_bdver2 ? 2u : 1u;
    out->dram_banks_per_rank   = 8u;
    out->dram_row_buffer_bytes = is_bdver2 ? 16384u : 8192u;
    out->n_numa_nodes          = n_nodes;
    out->is_opteron_bdver2     = is_bdver2;
}

uint32_t ggml_topology_phys_layout_flags(void) {
    auto & st = get_phys_policy_state();
    std::lock_guard<std::mutex> lock(st.mtx);
    ensure_phys_policy_locked(st);
    return st.layout_flags;
}

enum ggml_topology_hugepage_mode ggml_topology_hugepage_mode_get(void) {
    auto & st = get_phys_policy_state();
    std::lock_guard<std::mutex> lock(st.mtx);
    ensure_phys_policy_locked(st);
    return st.hugepage_mode;
}

bool ggml_topology_page_coloring_enabled(void) {
    auto & st = get_phys_policy_state();
    std::lock_guard<std::mutex> lock(st.mtx);
    ensure_phys_policy_locked(st);
    return st.page_color_enabled;
}

bool ggml_topology_lmhead_stream_enabled(void) {
    auto & st = get_phys_policy_state();
    std::lock_guard<std::mutex> lock(st.mtx);
    ensure_phys_policy_locked(st);
    return st.lmhead_stream_enabled;
}

bool ggml_topology_panel_supertile_enabled(void) {
    auto & st = get_phys_policy_state();
    std::lock_guard<std::mutex> lock(st.mtx);
    ensure_phys_policy_locked(st);
    return st.panel_supertile_enabled;
}

bool ggml_topology_gdn_stride_pad_enabled(void) {
    auto & st = get_phys_policy_state();
    std::lock_guard<std::mutex> lock(st.mtx);
    ensure_phys_policy_locked(st);
    return st.gdn_stride_pad_enabled;
}

void ggml_topology_reset_phys_policy_for_test(void) {
    auto & st = get_phys_policy_state();
    std::lock_guard<std::mutex> lock(st.mtx);
    st.initialized = false;
}

size_t ggml_topology_compute_color_offset(uint64_t tag, size_t min_align, size_t max_slack) {
    const size_t align = std::max<size_t>(64, min_align);
    if (max_slack < align) {
        return 0;
    }
    // Stagger across 256B L1D banks (64B steps) and 4 KiB L1D/L2 page colors:
    //   low color:  (tag & 3) * 64 -> hits all 4 64B slots of a 256B bank group
    //   page color: ((tag >> 2) & 15) * 4096 -> spreads consecutive buffers across 64 KiB / 16 L2 colors
    const size_t bank_phase = static_cast<size_t>(tag & 3u) * 64u;
    const size_t page_phase = (max_slack >= 4096u * 2u)
        ? (static_cast<size_t>((tag >> 2) & 15u) * 4096u)
        : 0u;
    size_t off = ((page_phase + bank_phase) + align - 1u) & ~(align - 1u);
    if (off > max_slack) {
        off = (bank_phase + align - 1u) & ~(align - 1u);
        if (off > max_slack) {
            off = 0;
        }
    }
    return off;
}

size_t ggml_topology_conflict_free_stride(size_t raw_bytes, size_t align_bytes) {
    const size_t align = std::max<size_t>(1, align_bytes);
    size_t padded = ((raw_bytes + align - 1u) / align) * align;
    // Avoid 0x100 (256B L1D bank) and 0x1000 (4 KiB L1D-way / L2 set) aliasing by adding
    // an odd cache-line offset (320B = 5 * 64B) rounded up to align_bytes.
    if ((padded & 0x3FFu) == 0u || (padded & 0xFFu) == 0u) {
        const size_t pad_target = 320u;
        const size_t delta = ((pad_target + align - 1u) / align) * align;
        padded += delta;
        if ((padded & 0xFFu) == 0u) {
            padded += align;
        }
    }
    return padded;
}

void * ggml_topology_phys_alloc(
        size_t                                 size,
        size_t                                 min_align,
        int32_t                                numa_node_id,
        uint32_t                               alloc_flags,
        uint64_t                               color_tag,
        struct ggml_topology_phys_alloc_info * out_info) {
    if (out_info) {
        std::memset(out_info, 0, sizeof(*out_info));
        out_info->numa_node_id = numa_node_id;
    }
    if (size == 0) {
        return nullptr;
    }

    const size_t align = std::max<size_t>(64, min_align);
    const auto hp_mode = ggml_topology_hugepage_mode_get();
    const bool want_color = (alloc_flags & GGML_TOPO_ALLOC_COLORED) != 0 && ggml_topology_page_coloring_enabled();
    const bool force_no_hp = (alloc_flags & GGML_TOPO_ALLOC_NOHUGEPAGE) != 0 || hp_mode == GGML_TOPO_HUGEPAGE_OFF;
    const bool want_hp = !force_no_hp && ((alloc_flags & GGML_TOPO_ALLOC_HUGEPAGE) != 0) && (size >= 2u * 1024u * 1024u);

    auto & reg = get_phys_registry();
    const uint64_t seq = (color_tag != 0) ? color_tag : reg.next_seq.fetch_add(1, std::memory_order_relaxed);
    // Keep coloring slack tiny relative to allocation size:
    //   <= 256B bank-color for small buffers, up to 64 KiB for >= 2 MiB buffers.
    size_t max_slack = 0;
    if (want_color) {
        if (size >= 2u * 1024u * 1024u) {
            max_slack = 65536u;
        } else if (size >= 65536u) {
            max_slack = 4096u;
        } else if (size >= 4096u) {
            max_slack = 256u;
        }
    }
    const size_t color_off = want_color ? ggml_topology_compute_color_offset(seq, align, max_slack) : 0u;
    const size_t req_bytes = size + color_off;

    void * map_base = nullptr;
    size_t map_size = 0;
    size_t backing_page = 4096u;
    bool used_hugetlb = false;
    bool used_thp = false;
    enum phys_alloc_backing backing = PHYS_BACKING_ALIGNED;

#if !defined(_WIN32)
    constexpr size_t k_huge_2m = 2u * 1024u * 1024u;
    if (want_hp && (hp_mode == GGML_TOPO_HUGEPAGE_HUGETLB || hp_mode == GGML_TOPO_HUGEPAGE_AUTO)) {
#    if defined(MAP_HUGETLB)
        const size_t huge_sz = ((req_bytes + k_huge_2m - 1u) / k_huge_2m) * k_huge_2m;
        const size_t need_pages = huge_sz / k_huge_2m;
        const bool pool_ok = (hp_mode == GGML_TOPO_HUGEPAGE_HUGETLB) || (read_linux_free_hugepages_2m() >= need_pages);
        if (pool_ok) {
            void * p = mmap(nullptr, huge_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
            if (p != MAP_FAILED) {
                map_base = p;
                map_size = huge_sz;
                backing_page = k_huge_2m;
                used_hugetlb = true;
                backing = PHYS_BACKING_MMAP;
            }
        }
#    endif
    }

    if (!map_base && size >= 4096u) {
        const size_t anon_sz = ((req_bytes + 4095u) / 4096u) * 4096u;
        void * p = mmap(nullptr, anon_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
            map_base = p;
            map_size = anon_sz;
            backing = PHYS_BACKING_MMAP;
            if (want_hp) {
#    if defined(MADV_HUGEPAGE)
                if (madvise(map_base, map_size, MADV_HUGEPAGE) == 0) {
                    used_thp = true;
                }
#    endif
            } else if (force_no_hp) {
#    if defined(MADV_NOHUGEPAGE)
                (void) madvise(map_base, map_size, MADV_NOHUGEPAGE);
#    endif
            }
        }
    }
#else
    if (want_hp && hp_mode == GGML_TOPO_HUGEPAGE_HUGETLB) {
        const SIZE_T lp_min = GetLargePageMinimum();
        if (lp_min > 0) {
            const size_t lp_sz = ((req_bytes + lp_min - 1u) / lp_min) * lp_min;
            void * p = VirtualAlloc(nullptr, lp_sz, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE);
            if (p) {
                map_base = p;
                map_size = lp_sz;
                backing_page = static_cast<size_t>(lp_min);
                used_hugetlb = true;
                backing = PHYS_BACKING_WIN_LP;
            }
        }
    }
#endif

    if (!map_base) {
#if defined(_WIN32)
        map_base = _aligned_malloc(req_bytes, align);
#else
        if (posix_memalign(&map_base, align, req_bytes) != 0) {
            map_base = nullptr;
        }
#endif
        if (!map_base) {
            return nullptr;
        }
        map_size = req_bytes;
        backing = PHYS_BACKING_ALIGNED;
    }

    const uintptr_t base_u = reinterpret_cast<uintptr_t>(map_base);
    const uintptr_t usable_u = ((base_u + color_off + align - 1u) & ~(align - 1u));
    void * usable_ptr = reinterpret_cast<void *>(usable_u);

    if ((alloc_flags & GGML_TOPO_ALLOC_BIND_NODE) != 0 && numa_node_id >= 0) {
        ggml_topology_bind_memory_to_node(map_base, map_size, numa_node_id);
    } else if ((alloc_flags & GGML_TOPO_ALLOC_INTERLEAVE) != 0 && map_size >= 65536u) {
        ggml_topology_interleave_memory(map_base, map_size);
    }

    struct ggml_topology_phys_alloc_info info {};
    info.usable_ptr         = usable_ptr;
    info.usable_size        = size;
    info.mapped_size        = map_size;
    info.backing_page_bytes = backing_page;
    info.color_offset_bytes = static_cast<uint32_t>(usable_u - base_u);
    info.numa_node_id       = numa_node_id;
    info.used_hugetlb       = used_hugetlb;
    info.used_thp           = used_thp;

    {
        std::lock_guard<std::mutex> lock(reg.mtx);
        reg.map[usable_u] = phys_alloc_record{ map_base, map_size, info, backing };
    }

    if (out_info) {
        *out_info = info;
    }
    return usable_ptr;
}

void ggml_topology_phys_free(void * ptr, size_t size) {
    if (!ptr) {
        return;
    }
    phys_alloc_record rec {};
    bool found = false;
    {
        auto & reg = get_phys_registry();
        std::lock_guard<std::mutex> lock(reg.mtx);
        auto it = reg.map.find(reinterpret_cast<uintptr_t>(ptr));
        if (it != reg.map.end()) {
            rec = it->second;
            reg.map.erase(it);
            found = true;
        }
    }
    if (!found) {
        ggml_aligned_free(ptr, size);
        return;
    }
    switch (rec.backing) {
        case PHYS_BACKING_MMAP:
#if !defined(_WIN32)
            munmap(rec.map_base, rec.map_size);
#endif
            break;
        case PHYS_BACKING_WIN_LP:
#if defined(_WIN32)
            VirtualFree(rec.map_base, 0, MEM_RELEASE);
#endif
            break;
        case PHYS_BACKING_ALIGNED:
        default:
#if defined(_WIN32)
            _aligned_free(rec.map_base);
#else
            std::free(rec.map_base);
#endif
            break;
    }
}

bool ggml_topology_phys_query(const void * ptr, struct ggml_topology_phys_alloc_info * out_info) {
    if (!ptr || !out_info) {
        return false;
    }
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    auto & reg = get_phys_registry();
    std::lock_guard<std::mutex> lock(reg.mtx);
    auto it = reg.map.find(p);
    if (it != reg.map.end()) {
        *out_info = it->second.info;
        return true;
    }
    for (const auto & kv : reg.map) {
        const uintptr_t base = kv.first;
        const size_t    sz   = kv.second.info.usable_size;
        if (p >= base && p < base + sz) {
            *out_info = kv.second.info;
            return true;
        }
    }
    return false;
}

size_t ggml_topology_phys_backing_page_size(const void * ptr) {
    struct ggml_topology_phys_alloc_info info {};
    if (ggml_topology_phys_query(ptr, &info)) {
        return info.backing_page_bytes;
    }
    return 4096u;
}

void ggml_topology_build_nd_layout_desc(
        int64_t                               ne00,
        int64_t                               ne01,
        int64_t                               nb_cols,
        int64_t                               super_tile_panels,
        int64_t                               k_blocks,
        size_t                                block_bytes,
        bool                                  k_major_supertile,
        struct ggml_topology_nd_layout_desc * out_desc) {
    if (!out_desc) {
        return;
    }
    GGML_UNUSED(ne00);
    struct ggml_topology_mem_hierarchy mh {};
    ggml_topology_get_mem_hierarchy(&mh);
    const uint32_t flags = ggml_topology_phys_layout_flags();
    const int64_t st_panels = std::max<int64_t>(1, super_tile_panels);
    const size_t subtile_bytes = static_cast<size_t>(st_panels) * block_bytes;

    out_desc->phys_flags          = flags;
    out_desc->n_nodes             = static_cast<int64_t>(mh.n_numa_nodes);
    out_desc->n_channels_per_node = static_cast<int64_t>(mh.dct_channels_per_node);
    out_desc->super_tile_panels   = st_panels;
    out_desc->nb_cols             = nb_cols;
    out_desc->k_blocks            = k_blocks;
    out_desc->block_bytes         = block_bytes;
    out_desc->subtile_stride_bytes = subtile_bytes;
    out_desc->supertile_bytes     = static_cast<size_t>(k_blocks) * subtile_bytes;
    out_desc->is_lm_head_stream   = (flags & GGML_TOPO_PHYS_STREAM) != 0 && ne01 >= 32768;
    out_desc->is_k_major_supertile = k_major_supertile && (flags & GGML_TOPO_PHYS_PANEL) != 0 && st_panels > 1;
}

static std::mutex & kv_epoch_mutex() {
    static std::mutex mu;
    return mu;
}

static std::unordered_map<uintptr_t, uint64_t> & kv_epoch_map() {
    static std::unordered_map<uintptr_t, uint64_t> m;
    return m;
}

void ggml_topology_bump_kv_epoch(const void * k_ptr) {
    if (!k_ptr) {
        return;
    }
    std::lock_guard<std::mutex> lk(kv_epoch_mutex());
    auto & m = kv_epoch_map();
    m[reinterpret_cast<uintptr_t>(k_ptr)] += 1ull;
}

uint64_t ggml_topology_get_kv_epoch(const void * k_ptr) {
    if (!k_ptr) {
        return 0;
    }
    std::lock_guard<std::mutex> lk(kv_epoch_mutex());
    auto & m = kv_epoch_map();
    auto it = m.find(reinterpret_cast<uintptr_t>(k_ptr));
    return it == m.end() ? 0ull : it->second;
}
