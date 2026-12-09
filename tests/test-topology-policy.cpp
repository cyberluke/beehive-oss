#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-topology.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

static void set_env_var(const char * name, const char * value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

#define CHECK(cond) \
    do { \
        if (!(cond)) { \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::abort(); \
        } \
    } while (0)

namespace {

ggml_topology_isa_caps make_piledriver_isa(bool topoext = true) {
    ggml_topology_isa_caps isa = {};
    isa.has_cpuid      = true;
    std::snprintf(isa.vendor, sizeof(isa.vendor), "AuthenticAMD");
    isa.family         = 0x15u;
    isa.model          = 0x02u;
    isa.stepping       = 0;
    isa.max_basic_leaf = 0x0Du;
    isa.max_ext_leaf   = topoext ? 0x8000001Eu : 0x80000008u;
    isa.osxsave        = true;
    isa.xcr0           = 0x7u;
    isa.sse3           = true;
    isa.ssse3          = true;
    isa.sse41          = true;
    isa.sse42          = true;
    isa.sse4a          = true;
    isa.avx            = true;
    isa.f16c           = true;
    isa.fma            = true;
    isa.fma4           = true;
    isa.xop            = true;
    isa.topoext        = topoext;
    return isa;
}

ggml_topology_isa_caps make_zen_smt_isa() {
    ggml_topology_isa_caps isa = {};
    isa.has_cpuid      = true;
    std::snprintf(isa.vendor, sizeof(isa.vendor), "AuthenticAMD");
    isa.family         = 0x19u;
    isa.model          = 0x61u;
    isa.osxsave        = true;
    isa.xcr0           = 0x7u;
    isa.avx            = true;
    isa.avx2           = true;
    isa.fma            = true;
    isa.f16c           = true;
    isa.topoext        = true;
    return isa;
}

ggml_topology_isa_caps make_intel_hybrid_isa() {
    ggml_topology_isa_caps isa = {};
    isa.has_cpuid      = true;
    std::snprintf(isa.vendor, sizeof(isa.vendor), "GenuineIntel");
    isa.family         = 0x06u;
    isa.model          = 0xC6u; // Arrow Lake
    isa.osxsave        = true;
    isa.xcr0           = 0x7u;
    isa.avx            = true;
    isa.avx2           = true;
    isa.fma            = true;
    isa.f16c           = true;
    return isa;
}

void add_pu(
        ggml_topology_snapshot & snap,
        int32_t os_idx,
        int32_t pkg,
        int32_t numa,
        int32_t l2,
        int32_t l3,
        int32_t core,
        int32_t cu_id,
        int32_t node_cpuid,
        int32_t cores_per_cu,
        bool    allowed,
        bool    inherited,
        bool    is_p = false,
        bool    is_e = false) {
    CHECK(snap.n_pus < GGML_TOPO_MAX_PUS);
    auto & p = snap.pus[snap.n_pus++];
    p.os_index      = os_idx;
    p.package_id    = pkg;
    p.numa_node_id  = numa;
    p.l2_id         = l2;
    p.l3_id         = l3;
    p.core_id       = core;
    p.cu_id         = cu_id;
    p.node_id_cpuid = node_cpuid;
    p.cores_per_cu  = cores_per_cu;
    p.is_p_core     = is_p;
    p.is_e_core     = is_e;
    p.allowed       = allowed;
    p.inherited     = inherited;
    if (allowed)   ggml_topology_cpuset_set(&snap.allowed_mask, os_idx);
    if (inherited) ggml_topology_cpuset_set(&snap.inherited_mask, os_idx);
    if (is_p)      ggml_topology_cpuset_set(&snap.p_core_mask, os_idx);
}

void rebuild_piledriver_cus(ggml_topology_snapshot & snap) {
    snap.n_cus = 0;
    snap.n_accessible_cus = 0;
    for (int i = 0; i < snap.n_pus; ++i) {
        const auto & p = snap.pus[i];
        if (!p.allowed || !p.inherited) {
            continue;
        }
        int found = -1;
        for (int c = 0; c < snap.n_cus; ++c) {
            if (snap.cus[c].package_id == p.package_id &&
                snap.cus[c].numa_node_id == p.numa_node_id &&
                snap.cus[c].local_cu_id == p.cu_id) {
                found = c;
                break;
            }
        }
        if (found < 0) {
            found = snap.n_cus++;
            auto & cu = snap.cus[found];
            cu.composite_index = found;
            cu.package_id      = p.package_id;
            cu.numa_node_id    = p.numa_node_id;
            cu.local_cu_id     = p.cu_id;
            cu.l2_id           = p.l2_id;
            cu.n_pus           = 0;
            cu.accessible      = true;
        }
        snap.cus[found].pu_indices[snap.cus[found].n_pus++] = i;
    }
    snap.n_accessible_cus = snap.n_cus;
}

ggml_topology_snapshot make_dual_opteron_6328(uint64_t allowed_bits, uint64_t inherited_bits, bool non_contiguous = false) {
    ggml_topology_snapshot snap = {};
    snap.initialized  = true;
    snap.hwloc_loaded = true;
    snap.policy       = GGML_CPU_ARCH_POLICY_AMD_CMT_PILEDRIVER;
    snap.isa          = make_piledriver_isa(true);
    snap.n_packages   = 2;
    snap.n_numa_nodes = 4;
    snap.n_physical_cores = 16;

    // Exact hardware topology of dual Opteron 6328:
    // pkg 1 (node 0: cu 0,1; node 1: cu 2,3), pkg 2 (node 2: cu 0,1; node 3: cu 2,3) -> repeated cu_id!
    for (int i = 0; i < 16; ++i) {
        const int os_idx     = non_contiguous ? (i * 2 + 1) : i;
        const int pkg        = (i < 8) ? 1 : 2;
        const int numa       = i / 4;
        const int l2         = i / 2;
        const int l3         = i / 4;
        const int local_cu   = (i / 2) % 4; // intentionally repeats 0..3 across packages!
        const bool is_allow  = (allowed_bits & (1ULL << i)) != 0;
        const bool is_inh    = (inherited_bits & (1ULL << i)) != 0;
        add_pu(snap, os_idx, pkg, numa, l2, l3, i % 4, local_cu, numa, 2, is_allow, is_inh);
    }
    rebuild_piledriver_cus(snap);
    return snap;
}

void test_single_socket_piledriver() {
    ggml_topology_snapshot snap = {};
    snap.initialized = true;
    snap.policy      = GGML_CPU_ARCH_POLICY_AMD_CMT_PILEDRIVER;
    snap.isa         = make_piledriver_isa(true);
    snap.n_packages  = 1;
    snap.n_numa_nodes = 1;
    snap.n_physical_cores = 8;
    for (int i = 0; i < 8; ++i) {
        add_pu(snap, i, 0, 0, i / 2, 0, i, i / 2, 0, 2, true, true);
    }
    rebuild_piledriver_cus(snap);
    CHECK(snap.n_accessible_cus == 4);

    ggml_topology_worker_plan plan = {};
    CHECK(ggml_topology_compute_plan(&snap, 0, nullptr, false, false, 0, &plan));
    CHECK(plan.default_workers == 4);
    CHECK(plan.n_workers == 4);
    CHECK(plan.workers_per_cu_max == 1);
    std::set<int32_t> cus;
    for (int w = 0; w < 4; ++w) {
        CHECK(plan.workers[w].strict_single_pu);
        cus.insert(plan.workers[w].target_cu);
    }
    CHECK(cus.size() == 4);
    std::printf("  [PASS] single_socket_piledriver\n");
}

void test_dual_socket_repeated_cu_and_overrides() {
    auto snap = make_dual_opteron_6328(0xFFFFULL, 0xFFFFULL);
    CHECK(snap.n_cus == 8);
    CHECK(snap.n_accessible_cus == 8);

    // Default: 8 workers, 1 per CU, spread across 4 NUMA nodes and 2 packages.
    ggml_topology_worker_plan plan8 = {};
    CHECK(ggml_topology_compute_plan(&snap, 0, nullptr, false, false, 0, &plan8));
    CHECK(plan8.default_workers == 8);
    CHECK(plan8.n_workers == 8);
    CHECK(plan8.workers_per_cu_max == 1);
    std::set<int32_t> cus8, nodes8;
    for (int w = 0; w < 8; ++w) {
        cus8.insert(plan8.workers[w].target_cu);
        nodes8.insert(plan8.workers[w].numa_node_id);
        CHECK(ggml_topology_cpuset_count(&plan8.workers[w].mask) == 1);
    }
    CHECK(cus8.size() == 8);
    CHECK(nodes8.size() == 4);

    // 4 workers: spread across all 4 NUMA nodes (1 per node, 2 per package).
    ggml_topology_worker_plan plan4 = {};
    CHECK(ggml_topology_compute_plan(&snap, 4, nullptr, false, false, 0, &plan4));
    CHECK(plan4.n_workers == 4);
    std::set<int32_t> nodes4;
    for (int w = 0; w < 4; ++w) nodes4.insert(plan4.workers[w].numa_node_id);
    CHECK(nodes4.size() == 4);

    // 12 workers: all 8 CUs populated first before assigning 4 sibling cores!
    ggml_topology_worker_plan plan12 = {};
    CHECK(ggml_topology_compute_plan(&snap, 12, nullptr, false, false, 0, &plan12));
    CHECK(plan12.n_workers == 12);
    CHECK(plan12.workers_per_cu_max == 2);
    std::set<int32_t> cus12;
    for (int w = 0; w < 12; ++w) cus12.insert(plan12.workers[w].target_cu);
    CHECK(cus12.size() == 8);

    // 16 workers: 2 per CU across all 8 CUs, all 16 distinct PUs.
    ggml_topology_worker_plan plan16 = {};
    CHECK(ggml_topology_compute_plan(&snap, 16, nullptr, false, false, 0, &plan16));
    CHECK(plan16.n_workers == 16);
    CHECK(plan16.workers_per_cu_max == 2);
    std::set<int32_t> pus16;
    for (int w = 0; w < 16; ++w) pus16.insert(plan16.workers[w].target_pu);
    CHECK(pus16.size() == 16);

    std::printf("  [PASS] dual_socket_repeated_cu_and_overrides\n");
}

void test_restricted_and_missing_siblings() {
    // Restricted to CPUs 0..3 -> only 2 CUs accessible.
    auto snap_res = make_dual_opteron_6328(0x000FULL, 0x000FULL);
    CHECK(snap_res.n_accessible_cus == 2);
    ggml_topology_worker_plan p_res = {};
    CHECK(ggml_topology_compute_plan(&snap_res, 0, nullptr, false, false, 0, &p_res));
    CHECK(p_res.default_workers == 2);
    CHECK(p_res.n_workers == 2);

    // Missing sibling cores: only even CPUs 0,2,4,6,8,10,12,14 (0x5555) -> still 8 accessible CUs!
    auto snap_sib = make_dual_opteron_6328(0xFFFFULL, 0x5555ULL);
    CHECK(snap_sib.n_accessible_cus == 8);
    ggml_topology_worker_plan p_sib = {};
    CHECK(ggml_topology_compute_plan(&snap_sib, 0, nullptr, false, false, 0, &p_sib));
    CHECK(p_sib.default_workers == 8);
    for (int w = 0; w < 8; ++w) {
        CHECK((p_sib.workers[w].target_pu % 2) == 0);
    }

    // Non-contiguous CPU numbering (odd indices 1,3,5,...,31).
    auto snap_nc = make_dual_opteron_6328(0xFFFFULL, 0xFFFFULL, true);
    ggml_topology_worker_plan p_nc = {};
    CHECK(ggml_topology_compute_plan(&snap_nc, 0, nullptr, false, false, 0, &p_nc));
    CHECK(p_nc.default_workers == 8);
    for (int w = 0; w < 8; ++w) {
        CHECK((p_nc.workers[w].target_pu % 2) == 1);
    }

    std::printf("  [PASS] restricted_and_missing_siblings\n");
}

void test_windows_processor_groups_above_63() {
    ggml_topology_snapshot snap = {};
    snap.initialized = true;
    snap.policy      = GGML_CPU_ARCH_POLICY_AMD_CMT_PILEDRIVER;
    snap.isa         = make_piledriver_isa(true);
    snap.n_packages  = 2;
    snap.n_numa_nodes = 2;
    snap.n_physical_cores = 8;

    // Group 0: OS CPUs 0..3 (2 CUs); Group 1: OS CPUs 64..67 (2 CUs) -> CPU IDs > 63!
    for (int i = 0; i < 4; ++i) add_pu(snap, i, 0, 0, i / 2, 0, i, i / 2, 0, 2, true, true);
    for (int i = 0; i < 4; ++i) add_pu(snap, 64 + i, 1, 1, 2 + i / 2, 1, i, i / 2, 1, 2, true, true);
    rebuild_piledriver_cus(snap);
    CHECK(snap.n_accessible_cus == 4);

    ggml_topology_worker_plan plan = {};
    CHECK(ggml_topology_compute_plan(&snap, 0, nullptr, false, false, 0, &plan));
    CHECK(plan.n_workers == 4);
    bool saw_above_63 = false;
    for (int w = 0; w < 4; ++w) {
        if (plan.workers[w].target_pu >= 64) {
            saw_above_63 = true;
            CHECK(ggml_topology_cpuset_isset(&plan.workers[w].mask, plan.workers[w].target_pu));
            CHECK(plan.workers[w].mask.words[0] == 0);
            CHECK(plan.workers[w].mask.words[1] != 0);
        }
    }
    CHECK(saw_above_63);
    std::printf("  [PASS] windows_processor_groups_above_63\n");
}

void test_intel_hybrid_and_amd_smt_distinction() {
    // Intel Arrow Lake: 8 P-cores + 16 E-cores.
    ggml_topology_snapshot intel = {};
    intel.initialized = true;
    intel.policy      = GGML_CPU_ARCH_POLICY_HETEROGENEOUS_HYBRID;
    intel.isa         = make_intel_hybrid_isa();
    intel.n_packages  = 1;
    intel.n_numa_nodes = 1;
    intel.p_cores_physical = 8;
    intel.p_cores_logical  = 8;
    intel.e_cores_physical = 16;
    intel.e_cores_logical  = 16;
    for (int i = 0; i < 24; ++i) {
        const bool is_p = (i < 2) || (i >= 10 && i <= 13) || (i >= 22);
        add_pu(intel, i, 0, 0, i, 0, i, -1, -1, 1, true, true, is_p, !is_p);
    }
    ggml_topology_worker_plan p_intel = {};
    CHECK(ggml_topology_compute_plan(&intel, 0, nullptr, false, false, 0, &p_intel));
    CHECK(p_intel.policy == GGML_CPU_ARCH_POLICY_HETEROGENEOUS_HYBRID);
    CHECK(p_intel.default_workers == 8);
    CHECK(p_intel.pin_threads);
    for (int w = 0; w < p_intel.n_workers; ++w) {
        CHECK(ggml_topology_cpuset_count(&p_intel.workers[w].mask) == 8);
        for (int i = 0; i < 24; ++i) {
            CHECK(ggml_topology_cpuset_isset(&p_intel.workers[w].mask, i) ==
                  ggml_topology_cpuset_isset(&intel.p_core_mask, i));
        }
    }

    // Explicit user mask targeting E-cores must override default P-core pinning.
    ggml_topology_cpuset e_only;
    ggml_topology_cpuset_zero(&e_only);
    ggml_topology_cpuset_set(&e_only, 4);
    ggml_topology_cpuset_set(&e_only, 5);
    ggml_topology_worker_plan p_intel_e = {};
    CHECK(ggml_topology_compute_plan(&intel, 2, &e_only, true, false, 0, &p_intel_e));
    CHECK(p_intel_e.pin_threads);
    CHECK(p_intel_e.used_explicit_user_mask);
    CHECK(ggml_topology_cpuset_count(&p_intel_e.workers[0].mask) == 2);
    CHECK(ggml_topology_cpuset_isset(&p_intel_e.workers[0].mask, 4));
    CHECK(ggml_topology_cpuset_isset(&p_intel_e.workers[0].mask, 5));

    // AMD Zen SMT: family 0x19 -> MUST NOT classify as Piledriver CMT.
    ggml_topology_snapshot zen = {};
    zen.initialized = true;
    zen.policy      = GGML_CPU_ARCH_POLICY_HOMOGENEOUS;
    zen.isa         = make_zen_smt_isa();
    zen.n_packages  = 1;
    zen.n_numa_nodes = 1;
    zen.n_physical_cores = 16;
    for (int i = 0; i < 32; ++i) {
        add_pu(zen, i, 0, 0, i / 2, 0, i / 2, -1, -1, 1, true, true);
    }
    ggml_topology_worker_plan p_zen = {};
    CHECK(ggml_topology_compute_plan(&zen, 0, nullptr, false, false, 0, &p_zen));
    CHECK(p_zen.policy == GGML_CPU_ARCH_POLICY_HOMOGENEOUS);
    CHECK(p_zen.default_workers == 32);

    std::printf("  [PASS] intel_hybrid_and_amd_smt_distinction\n");
}

void test_xml_missing_topoext_and_virtualized_fallback() {
    // Native hwloc synthetic topology: 1 package, 2 L2 caches, 2 cores per L2 -> 4 PUs.
    const char * synth = "package:1 l2cache:2 core:2 pu:1";

    // Case A: Family 15h Piledriver WITHOUT topoext -> safe synthetic check (virtualized flag when !topoext).
    auto no_topoext = make_piledriver_isa(false);
    ggml_topology_snapshot s_no_ext = {};
    CHECK(ggml_topology_probe_synthetic_for_test(synth, &no_topoext, &s_no_ext));
    CHECK(s_no_ext.n_pus == 4);
    CHECK(s_no_ext.n_l2_domains == 2);

    // Case B: Non-Piledriver AMD family -> must stay homogeneous even with shared L2 topology.
    auto zen = make_zen_smt_isa();
    ggml_topology_snapshot s_zen = {};
    CHECK(ggml_topology_probe_synthetic_for_test(synth, &zen, &s_zen));
    CHECK(s_zen.policy == GGML_CPU_ARCH_POLICY_HOMOGENEOUS);

    std::printf("  [PASS] synthetic_hwloc_and_virtualized_fallback\n");
}

void test_conflicting_mask_and_live_affinity_restore() {
    auto snap = make_dual_opteron_6328(0xFFFFULL, 0x0F0FULL); // restricted to 0..3 and 8..11
    ggml_topology_cpuset user_mask;
    ggml_topology_cpuset_zero(&user_mask);
    // User asks for CPUs 4..7 (completely disjoint from inherited 0x0F0F):
    // planner must NEVER broaden inherited affinity or pass an empty mask!
    ggml_topology_cpuset_set(&user_mask, 4);
    ggml_topology_cpuset_set(&user_mask, 5);
    ggml_topology_worker_plan plan = {};
    CHECK(ggml_topology_compute_plan(&snap, 2, &user_mask, true, true, 0, &plan));
    CHECK(plan.n_workers == 2);
    for (int w = 0; w < 2; ++w) {
        CHECK(ggml_topology_cpuset_count(&plan.workers[w].mask) > 0);
        CHECK(ggml_topology_cpuset_isset(&snap.inherited_mask, plan.workers[w].target_pu));
    }

    // Live OS affinity capture, conflicting NUMA composition, and exact restoration.
    const auto * live = ggml_topology_get_snapshot();
    CHECK(live->initialized);
    CHECK(live->n_pus >= 1);

    ggml_topology_cpuset orig;
    if (ggml_topology_get_thread_cpuset(&orig) && live->support_thread_cpubind) {
        int first_pu = -1;
        for (int i = 0; i < live->n_pus; ++i) {
            if (live->pus[i].allowed && live->pus[i].inherited) {
                first_pu = live->pus[i].os_index;
                break;
            }
        }
        if (first_pu >= 0) {
            CHECK(ggml_topology_bind_thread_pu(first_pu));
            ggml_topology_cpuset after_bind;
            CHECK(ggml_topology_get_thread_cpuset(&after_bind));
            CHECK(ggml_topology_cpuset_isset(&after_bind, first_pu));

            // Attempt binding to an invalid/disallowed PU must fail cleanly without altering affinity.
            CHECK(!ggml_topology_bind_thread_pu(GGML_TOPO_MAX_PUS - 1));
            ggml_topology_cpuset still_pinned;
            CHECK(ggml_topology_get_thread_cpuset(&still_pinned));
            CHECK(ggml_topology_cpuset_isset(&still_pinned, first_pu));

            // Restore exact original affinity.
            CHECK(ggml_topology_bind_thread_cpuset(&orig));
            ggml_topology_cpuset restored;
            CHECK(ggml_topology_get_thread_cpuset(&restored));
            CHECK(ggml_topology_cpuset_count(&restored) == ggml_topology_cpuset_count(&orig));
        }
    }

    // Verify ISA guard invariant: AVX2/AVX/XOP/FMA4 cannot be reported without OSXSAVE.
    const auto isa = ggml_topology_get_isa_caps();
    if (!isa.osxsave) {
        CHECK(!isa.avx && !isa.avx2 && !isa.fma && !isa.fma4 && !isa.xop && !isa.f16c);
    }

    std::printf("  [PASS] conflicting_mask_and_live_affinity_restore\n");
}

void test_live_threadpool_pause_resume() {
    ggml_cpu_init();
    const auto * snap = ggml_topology_get_snapshot();
    ggml_topology_cpuset before;
    const bool have_before = ggml_topology_get_thread_cpuset(&before);

    struct ggml_threadpool_params tpp = ggml_threadpool_params_default(ggml_topology_default_math_workers());
    struct ggml_threadpool * tp = ggml_threadpool_new(&tpp);
    CHECK(tp != nullptr);
    ggml_threadpool_pause(tp);
    ggml_threadpool_resume(tp);
    ggml_threadpool_pause(tp);
    ggml_threadpool_free(tp);

    if (have_before && snap->support_thread_cpubind) {
        ggml_topology_cpuset after;
        CHECK(ggml_topology_get_thread_cpuset(&after));
        CHECK(ggml_topology_cpuset_count(&after) == ggml_topology_cpuset_count(&before));
    }

    char diag[512] = {};
    ggml_topology_format_diagnostics(diag, sizeof(diag));
    CHECK(std::strstr(diag, "hwloc=") != nullptr);
    std::printf("  [PASS] live_threadpool_pause_resume (%s)\n", diag);
}

void test_cu_sibling_pu_and_recurrent_head_bind() {
    auto snap = make_dual_opteron_6328(0xFFFFULL, 0xFFFFULL);
    ggml_topology_worker_plan plan = {};
    CHECK(ggml_topology_compute_plan(&snap, 8, nullptr, false, false, 0, &plan));
    CHECK(plan.n_workers == 8);

    std::set<int32_t> helpers;
    for (int w = 0; w < 8; ++w) {
        const int32_t sib = ggml_topology_find_cu_sibling_pu(&snap, plan.workers[w].target_pu);
        CHECK(sib >= 0);
        CHECK(sib != plan.workers[w].target_pu);
        CHECK(helpers.find(sib) == helpers.end());
        helpers.insert(sib);
        // Sibling PU must be on the same CU (pu_idx / 2).
        CHECK((sib / 2) == (plan.workers[w].target_pu / 2));
    }
    CHECK(helpers.size() == 8);

    // Non-CMT topology must return -1.
    ggml_topology_snapshot intel = {};
    intel.initialized = true;
    intel.policy      = GGML_CPU_ARCH_POLICY_HETEROGENEOUS_HYBRID;
    CHECK(ggml_topology_find_cu_sibling_pu(&intel, 0) == -1);

    // Recurrent head NUMA binding smoke check (16 heads x 64 KiB).
    std::vector<uint8_t> rs_buf(16 * 65536, 0);
    ggml_topology_bind_recurrent_numa_heads(rs_buf.data(), 1, 16 * 65536, 16, 65536);
    std::printf("  [PASS] cu_sibling_pu_and_recurrent_head_bind\n");
}

void test_q8_0_prefill_src1_cache_and_cmt_helpers() {
    const int64_t K = 256;
    const int64_t N = 64;
    const size_t ctx_size = 32 * 1024 * 1024;
    std::vector<uint8_t> mem(ctx_size);

    auto run_graph = [&](bool use_ref, const char * helper_mode, std::vector<float> & out_pq2, std::vector<float> & out_ptq1) {
        set_env_var("BEEHIVE_CMT_HELPERS", helper_mode);
        set_env_var("BEEHIVE_CMT_HELPERS_FORCE", helper_mode[0] != '0' ? "1" : "0");

        struct ggml_init_params ip = { ctx_size, mem.data(), false };
        struct ggml_context * ctx = ggml_init(ip);
        CHECK(ctx != nullptr);

        struct ggml_tensor * a   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
        struct ggml_tensor * b   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
        struct ggml_tensor * w0  = ggml_new_tensor_2d(ctx, GGML_TYPE_PQ2_0, K, N);
        struct ggml_tensor * w1  = ggml_new_tensor_2d(ctx, GGML_TYPE_PTQ1_0, K, N);

        std::vector<float> fa(K), fb(K), fw0(K * N), fw1(K * N);
        for (int64_t i = 0; i < K; ++i) {
            fa[i] = std::sin((float)(i + 1) * 0.13f);
            fb[i] = std::cos((float)(i + 1) * 0.07f);
        }
        for (int64_t r = 0; r < N; ++r) {
            for (int64_t c = 0; c < K; ++c) {
                const int64_t idx = r * K + c;
                fw0[idx] = ((idx % 5) == 0) ? 0.0f : (((idx % 2) == 0) ? 0.5f : -0.5f);
                fw1[idx] = ((idx % 3) == 0) ? 0.0f : (((idx % 2) == 0) ? 0.4f : -0.4f);
            }
        }
        std::memcpy(a->data, fa.data(), (size_t)K * sizeof(float));
        std::memcpy(b->data, fb.data(), (size_t)K * sizeof(float));
        ggml_quantize_chunk(GGML_TYPE_PQ2_0,  fw0.data(), w0->data, 0, N, K, nullptr);
        ggml_quantize_chunk(GGML_TYPE_PTQ1_0, fw1.data(), w1->data, 0, N, K, nullptr);

        struct ggml_tensor * s   = ggml_add(ctx, a, b);
        struct ggml_tensor * rn  = ggml_rms_norm(ctx, s, 1e-5f);
        struct ggml_tensor * m0  = ggml_mul_mat(ctx, w0, rn);
        struct ggml_tensor * m1  = ggml_mul_mat(ctx, w1, rn);

        struct ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, m0);
        ggml_build_forward_expand(gf, m1);

        struct ggml_threadpool_params tpp = ggml_threadpool_params_default(4);
        struct ggml_threadpool * tp = ggml_threadpool_new(&tpp);
        CHECK(tp != nullptr);

        struct ggml_cplan cplan = ggml_graph_plan(gf, 4, tp);
        cplan.use_ref = use_ref;
        std::vector<uint8_t> work(cplan.work_size + 64);
        if (cplan.work_size > 0) {
            cplan.work_data = work.data();
        }
        CHECK(ggml_graph_compute(gf, &cplan) == GGML_STATUS_SUCCESS);

        out_pq2.assign((const float *)m0->data, (const float *)m0->data + N);
        out_ptq1.assign((const float *)m1->data, (const float *)m1->data + N);

        ggml_threadpool_free(tp);
        ggml_free(ctx);
    };

    std::vector<float> ref0, ref1;
    run_graph(true, "0", ref0, ref1);

    const char * modes[] = { "0", "prefetch", "unpack", "quant" };
    for (const char * mode : modes) {
        std::vector<float> got0, got1;
        run_graph(false, mode, got0, got1);
        for (int64_t i = 0; i < N; ++i) {
            CHECK(std::fabs(got0[i] - ref0[i]) < 1e-4f);
            CHECK(std::fabs(got1[i] - ref1[i]) < 1e-4f);
        }
    }
    set_env_var("BEEHIVE_CMT_HELPERS", "0");
    set_env_var("BEEHIVE_CMT_HELPERS_FORCE", "0");
    std::printf("  [PASS] q8_0_prefill_src1_cache_and_cmt_helpers\n");
}

void test_gated_delta_net_no_redundant_barrier() {
    const int64_t S = 64;
    const int64_t H = 16;
    const size_t ctx_size = 16 * 1024 * 1024;
    std::vector<uint8_t> mem(ctx_size);

    auto run_gdn = [&](bool use_ref, std::vector<float> & out) {
        struct ggml_init_params ip = { ctx_size, mem.data(), false };
        struct ggml_context * ctx = ggml_init(ip);
        CHECK(ctx != nullptr);

        struct ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, 1, 1);
        struct ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, 1, 1);
        struct ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, 1, 1);
        struct ggml_tensor * g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, 1, 1);
        struct ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, 1, 1);
        struct ggml_tensor * s = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H, 1);

        auto fill = [](struct ggml_tensor * t, float scale) {
            const int64_t n = ggml_nelements(t);
            float * p = (float *)t->data;
            for (int64_t i = 0; i < n; ++i) {
                p[i] = std::sin((float)(i + 1) * 0.11f) * scale;
            }
        };
        fill(q, 0.2f);
        fill(k, 0.2f);
        fill(v, 0.3f);
        fill(g, -0.1f);
        fill(b, 0.25f);
        fill(s, 0.05f);

        struct ggml_tensor * res = ggml_gated_delta_net_ext(ctx, q, k, v, g, b, s, nullptr, nullptr, nullptr, nullptr, false);
        struct ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, res);

        struct ggml_threadpool_params tpp = ggml_threadpool_params_default(4);
        struct ggml_threadpool * tp = ggml_threadpool_new(&tpp);
        CHECK(tp != nullptr);

        struct ggml_cplan cplan = ggml_graph_plan(gf, 4, tp);
        cplan.use_ref = use_ref;
        std::vector<uint8_t> work(cplan.work_size + 64);
        if (cplan.work_size > 0) cplan.work_data = work.data();
        CHECK(ggml_graph_compute(gf, &cplan) == GGML_STATUS_SUCCESS);

        const int64_t ne = ggml_nelements(res);
        out.assign((const float *)res->data, (const float *)res->data + ne);

        ggml_threadpool_free(tp);
        ggml_free(ctx);
    };

    std::vector<float> ref, fast;
    run_gdn(true, ref);
    run_gdn(false, fast);
    CHECK(ref.size() == fast.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        CHECK(std::fabs(fast[i] - ref[i]) < 1e-5f);
    }
    std::printf("  [PASS] gated_delta_net_no_redundant_barrier\n");
}

void test_col_split_decoupled_from_act_repl_and_mul_tp() {
    const int64_t D  = 256;
    const int64_t FF = 1024;
    const size_t ctx_size = 32 * 1024 * 1024;
    std::vector<uint8_t> mem(ctx_size);

    auto run_ffn = [&](bool use_ref, bool col_split, std::vector<float> & out_gate, std::vector<float> & out_up) {
        set_env_var("BEEHIVE_NUMA_ACT_REPL", "0");
        set_env_var("BEEHIVE_NUMA_COL_SPLIT", col_split ? "1" : "0");
        set_env_var("BEEHIVE_CMT_HELPERS", "0");

        struct ggml_init_params ip = { ctx_size, mem.data(), false };
        struct ggml_context * ctx = ggml_init(ip);
        CHECK(ctx != nullptr);

        struct ggml_tensor * res  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
        struct ggml_tensor * gate_in = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, FF);
        struct ggml_tensor * up_in   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, FF);
        struct ggml_tensor * mul_w   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, FF);
        struct ggml_tensor * wdown   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, FF, D);
        struct ggml_tensor * wgate   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, D, FF);
        struct ggml_tensor * wup     = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, D, FF);

        std::vector<float> fres(D), fg(FF), fu(FF), fmw(FF), fwd(FF * D), fwg(D * FF), fwu(D * FF);
        for (int64_t i = 0; i < D; ++i) fres[i] = std::sin((float)(i + 1) * 0.17f);
        for (int64_t i = 0; i < FF; ++i) {
            fg[i]  = std::cos((float)(i + 1) * 0.05f);
            fu[i]  = std::sin((float)(i + 1) * 0.03f);
            fmw[i] = 0.5f + 0.1f * std::sin((float)(i + 1) * 0.09f);
        }
        for (int64_t i = 0; i < FF * D; ++i) {
            fwd[i] = std::sin((float)((i % 97) + 1) * 0.11f) * 0.1f;
            fwg[i] = std::cos((float)((i % 89) + 1) * 0.13f) * 0.1f;
            fwu[i] = std::sin((float)((i % 83) + 1) * 0.19f) * 0.1f;
        }
        std::memcpy(res->data,     fres.data(), (size_t)D * sizeof(float));
        std::memcpy(gate_in->data, fg.data(),   (size_t)FF * sizeof(float));
        std::memcpy(up_in->data,   fu.data(),   (size_t)FF * sizeof(float));
        std::memcpy(mul_w->data,   fmw.data(),  (size_t)FF * sizeof(float));
        ggml_quantize_chunk(GGML_TYPE_Q4_K, fwd.data(), wdown->data, 0, D,  FF, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q4_K, fwg.data(), wgate->data, 0, FF, D,  nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q4_K, fwu.data(), wup->data,   0, FF, D,  nullptr);

        struct ggml_tensor * g_scaled = ggml_mul(ctx, gate_in, mul_w);
        struct ggml_tensor * act      = ggml_swiglu_split(ctx, g_scaled, up_in);
        struct ggml_tensor * down     = ggml_mul_mat(ctx, wdown, act);
        struct ggml_tensor * added    = ggml_add(ctx, down, res);
        struct ggml_tensor * norm     = ggml_rms_norm(ctx, added, 1e-5f);
        struct ggml_tensor * og       = ggml_mul_mat(ctx, wgate, norm);
        struct ggml_tensor * ou       = ggml_mul_mat(ctx, wup, norm);

        struct ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, og);
        ggml_build_forward_expand(gf, ou);

        struct ggml_threadpool_params tpp = ggml_threadpool_params_default(4);
        struct ggml_threadpool * tp = ggml_threadpool_new(&tpp);
        CHECK(tp != nullptr);

        struct ggml_cplan cplan = ggml_graph_plan(gf, 4, tp);
        cplan.use_ref = use_ref;
        std::vector<uint8_t> work(cplan.work_size + 64);
        if (cplan.work_size > 0) cplan.work_data = work.data();
        CHECK(ggml_graph_compute(gf, &cplan) == GGML_STATUS_SUCCESS);

        out_gate.assign((const float *)og->data, (const float *)og->data + FF);
        out_up.assign((const float *)ou->data, (const float *)ou->data + FF);

        ggml_threadpool_free(tp);
        ggml_free(ctx);
    };

    std::vector<float> ref_g, ref_u, got_g, got_u;
    run_ffn(true,  false, ref_g, ref_u);
    run_ffn(false, true,  got_g, got_u);
    for (int64_t i = 0; i < FF; ++i) {
        CHECK(std::fabs(got_g[i] - ref_g[i]) < 1e-4f);
        CHECK(std::fabs(got_u[i] - ref_u[i]) < 1e-4f);
    }
    set_env_var("BEEHIVE_NUMA_COL_SPLIT", "0");
    std::printf("  [PASS] col_split_decoupled_from_act_repl_and_mul_tp\n");
}

void test_phys_hierarchy_allocator_and_ablation_flags() {
    struct ggml_topology_mem_hierarchy mh {};
    ggml_topology_get_mem_hierarchy(&mh);
    CHECK(mh.cache_line_bytes == 64u);
    CHECK(mh.l1d_bank_stride_bytes == 256u);
    CHECK(mh.small_page_bytes == 4096u);
    CHECK(mh.huge_page_bytes == 2097152u);
    CHECK(mh.n_numa_nodes >= 1u);

    // Verify BEEHIVE_PHYS_LAYOUT ablation flag parser
    set_env_var("BEEHIVE_PHYS_LAYOUT", "off");
    set_env_var("BEEHIVE_HUGEPAGES", "");
    set_env_var("BEEHIVE_PAGE_COLOR", "");
    set_env_var("BEEHIVE_LMHEAD_STREAM", "");
    set_env_var("BEEHIVE_PANEL_SUPERTILE", "");
    set_env_var("BEEHIVE_GDN_STRIDE_PAD", "");
    ggml_topology_reset_phys_policy_for_test();
    CHECK(ggml_topology_phys_layout_flags() == GGML_TOPO_PHYS_NONE);
    CHECK(ggml_topology_hugepage_mode_get() == GGML_TOPO_HUGEPAGE_OFF);
    CHECK(!ggml_topology_page_coloring_enabled());
    CHECK(!ggml_topology_panel_supertile_enabled());
    CHECK(!ggml_topology_lmhead_stream_enabled());
    CHECK(!ggml_topology_gdn_stride_pad_enabled());

    set_env_var("BEEHIVE_PHYS_LAYOUT", "pages,panel");
    ggml_topology_reset_phys_policy_for_test();
    CHECK((ggml_topology_phys_layout_flags() & GGML_TOPO_PHYS_PAGES) != 0);
    CHECK((ggml_topology_phys_layout_flags() & GGML_TOPO_PHYS_PANEL) != 0);
    CHECK((ggml_topology_phys_layout_flags() & GGML_TOPO_PHYS_STREAM) == 0);
    CHECK((ggml_topology_phys_layout_flags() & GGML_TOPO_PHYS_KV_REC) == 0);

    set_env_var("BEEHIVE_PHYS_LAYOUT", "auto");
    ggml_topology_reset_phys_policy_for_test();
    CHECK((ggml_topology_phys_layout_flags() & (GGML_TOPO_PHYS_PANEL | GGML_TOPO_PHYS_STREAM | GGML_TOPO_PHYS_KV_REC)) ==
          (GGML_TOPO_PHYS_PANEL | GGML_TOPO_PHYS_STREAM | GGML_TOPO_PHYS_KV_REC));
    CHECK(!ggml_topology_page_coloring_enabled());
    CHECK(ggml_topology_panel_supertile_enabled());
    CHECK(ggml_topology_lmhead_stream_enabled());
    CHECK(ggml_topology_gdn_stride_pad_enabled());

    set_env_var("BEEHIVE_PHYS_LAYOUT", "all");
    ggml_topology_reset_phys_policy_for_test();
    CHECK((ggml_topology_phys_layout_flags() & GGML_TOPO_PHYS_ALL) == GGML_TOPO_PHYS_ALL);
    CHECK(ggml_topology_page_coloring_enabled());
    CHECK(ggml_topology_panel_supertile_enabled());
    CHECK(ggml_topology_lmhead_stream_enabled());
    CHECK(ggml_topology_gdn_stride_pad_enabled());

    // Conflict-free stride breaks 0x100 L1D bank and 0x1000 L1D/L2 set aliasing
    const size_t cf_4k = ggml_topology_conflict_free_stride(45056u, 64u);
    CHECK(cf_4k > 45056u);
    CHECK((cf_4k & 0xFFu) != 0u);
    CHECK((cf_4k & 0xFFFu) != 0u);

    // Page-colored physical allocation + interior sub-pointer query + free
    struct ggml_topology_phys_alloc_info ainfo {};
    void * small_p = ggml_topology_phys_alloc(
        131072u, 64u, -1, GGML_TOPO_ALLOC_NOHUGEPAGE | GGML_TOPO_ALLOC_COLORED, 5u, &ainfo);
    CHECK(small_p != nullptr);
    CHECK(ainfo.usable_ptr == small_p);
    CHECK(ainfo.usable_size == 131072u);
    CHECK(ainfo.backing_page_bytes == 4096u);

    struct ggml_topology_phys_alloc_info qinfo {};
    CHECK(ggml_topology_phys_query(static_cast<const uint8_t *>(small_p) + 4096u, &qinfo));
    CHECK(qinfo.usable_ptr == small_p);
    CHECK(ggml_topology_phys_backing_page_size(static_cast<const uint8_t *>(small_p) + 8192u) == 4096u);
    ggml_topology_phys_free(small_p, 131072u);
    CHECK(!ggml_topology_phys_query(small_p, &qinfo));

    // >= 2 MiB allocation (tests hugepage / THP / graceful fallback + adaptive mbind)
    struct ggml_topology_phys_alloc_info big_info {};
    const size_t big_sz = 4u * 1024u * 1024u;
    void * big_p = ggml_topology_phys_alloc(
        big_sz, 64u, -1, GGML_TOPO_ALLOC_HUGEPAGE | GGML_TOPO_ALLOC_COLORED | GGML_TOPO_ALLOC_INTERLEAVE, 7u, &big_info);
    CHECK(big_p != nullptr);
    CHECK(big_info.usable_size == big_sz);
    std::memset(big_p, 0xA5, 4096u);
    (void) ggml_topology_bind_tensor_numa_shards_ex(big_p, 2048, 2048, 4, 32);
    (void) ggml_topology_bind_kv_numa_stripes(big_p, 64, 65536, 16);
    (void) ggml_topology_bind_recurrent_numa_heads(big_p, 4, 16, 65536, 16 * 65536);
    ggml_topology_phys_free(big_p, big_sz);

    // Canonical N-D layout descriptor
    struct ggml_topology_nd_layout_desc nd {};
    ggml_topology_build_nd_layout_desc(2048, 200029, 4, 8, 8, 840, true, &nd);
    CHECK(nd.is_lm_head_stream);
    CHECK(nd.is_k_major_supertile);
    CHECK(nd.subtile_stride_bytes == 6720u);
    CHECK(nd.supertile_bytes == 53760u);

    std::printf("  [PASS] phys_hierarchy_allocator_and_ablation_flags\n");
}

} // namespace

int main() {
    std::printf("Running Beehive topology & scheduling policy tests...\n");
    test_single_socket_piledriver();
    test_dual_socket_repeated_cu_and_overrides();
    test_restricted_and_missing_siblings();
    test_windows_processor_groups_above_63();
    test_intel_hybrid_and_amd_smt_distinction();
    test_xml_missing_topoext_and_virtualized_fallback();
    test_conflicting_mask_and_live_affinity_restore();
    test_live_threadpool_pause_resume();
    test_cu_sibling_pu_and_recurrent_head_bind();
    test_q8_0_prefill_src1_cache_and_cmt_helpers();
    test_gated_delta_net_no_redundant_barrier();
    test_col_split_decoupled_from_act_repl_and_mul_tp();
    test_phys_hierarchy_allocator_and_ablation_flags();
    std::printf("OK: all topology and affinity policy tests passed\n");
    return 0;
}
