#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_TOPO_MAX_PUS   1024
#define GGML_TOPO_MASK_WORDS (GGML_TOPO_MAX_PUS / 64)
#define GGML_TOPO_MAX_CUS   512
#define GGML_TOPO_MAX_NODES 64

enum ggml_cpu_arch_policy {
    GGML_CPU_ARCH_POLICY_HOMOGENEOUS          = 0,
    GGML_CPU_ARCH_POLICY_HETEROGENEOUS_HYBRID = 1,
    GGML_CPU_ARCH_POLICY_AMD_CMT_PILEDRIVER   = 2,
};

struct ggml_topology_isa_caps {
    bool     has_cpuid;
    char     vendor[16];
    uint32_t family;
    uint32_t model;
    uint32_t stepping;
    uint32_t max_basic_leaf;
    uint32_t max_ext_leaf;
    bool     osxsave;
    uint64_t xcr0;

    bool     sse3;
    bool     ssse3;
    bool     sse41;
    bool     sse42;
    bool     sse4a;
    bool     popcnt;
    bool     avx;
    bool     f16c;
    bool     fma;
    bool     fma4;
    bool     xop;
    bool     tbm;
    bool     bmi1;
    bool     bmi2;
    bool     avx2;
    bool     avx_vnni;
    bool     avx512f;
    bool     avx512_vbmi;
    bool     avx512_vnni;
    bool     avx512_bf16;
    bool     amx_tile;
    bool     amx_int8;
    bool     topoext;
};

struct ggml_topology_cpuset {
    uint64_t words[GGML_TOPO_MASK_WORDS];
};

struct ggml_topology_pu {
    int32_t  os_index;      // OS PU index (may be non-contiguous, >= 64, etc.)
    int32_t  package_id;    // physical package index
    int32_t  numa_node_id;  // NUMA node OS index (-1 if none)
    int32_t  l2_id;         // hwloc L2 cache domain index (-1 if unknown)
    int32_t  l3_id;         // hwloc L3 cache domain index (-1 if unknown)
    int32_t  core_id;       // hwloc physical core index
    int32_t  cu_id;         // local AMD 0x8000001E CU id (or -1)
    int32_t  node_id_cpuid; // AMD 0x8000001E node id (or -1)
    int32_t  cores_per_cu;  // AMD 0x8000001E cores_per_cu (or 1)
    int32_t  perf_class;    // hwloc cpukinds / CPUID 0x1A: >0 higher perf, 0 base, -1 unknown
    bool     is_p_core;
    bool     is_e_core;
    bool     allowed;       // present in hwloc allowed_cpuset
    bool     inherited;     // present in initial process/inherited cpuset
};

struct ggml_topology_cu {
    int32_t  composite_index; // unique 0..n_cus-1
    int32_t  package_id;
    int32_t  numa_node_id;
    int32_t  local_cu_id;     // CPUID 0x8000001E EBX[7:0] (or L2 domain fallback)
    int32_t  l2_id;
    int32_t  n_pus;
    int32_t  pu_indices[16];  // indices into snapshot.pus[]
    bool     accessible;      // >= 1 PU is both allowed and inherited
};

struct ggml_topology_snapshot {
    bool                          initialized;
    bool                          hwloc_loaded;
    bool                          virtualized_or_inconsistent;
    enum ggml_cpu_arch_policy     policy;
    char                          microarch[48];
    struct ggml_topology_isa_caps isa;

    int32_t n_packages;
    int32_t n_numa_nodes;
    int32_t n_physical_cores;
    int32_t n_l2_domains;
    int32_t n_l3_domains;
    int32_t n_pus;
    int32_t n_cus;
    int32_t n_accessible_cus;

    int32_t p_cores_physical;
    int32_t p_cores_logical;
    int32_t e_cores_physical;
    int32_t e_cores_logical;

    bool    support_proc_cpubind;
    bool    support_thread_cpubind;
    bool    support_thread_membind;
    bool    support_alloc_membind;
    bool    support_interleave_membind;

    struct ggml_topology_cpuset allowed_mask;
    struct ggml_topology_cpuset inherited_mask;
    struct ggml_topology_cpuset p_core_mask;

    struct ggml_topology_pu pus[GGML_TOPO_MAX_PUS];
    struct ggml_topology_cu cus[GGML_TOPO_MAX_CUS];
};

struct ggml_topology_worker_assignment {
    int32_t target_pu;     // primary OS PU index (-1 if mask-wide)
    int32_t target_cu;     // composite CU index (-1 if N/A)
    int32_t numa_node_id;  // NUMA node of target_pu (-1 if N/A)
    int32_t package_id;    // package of target_pu (-1 if N/A)
    bool    strict_single_pu;
    struct ggml_topology_cpuset mask;
};

struct ggml_topology_worker_plan {
    enum ggml_cpu_arch_policy policy;
    char     policy_name[48];
    int32_t  default_workers;
    int32_t  n_workers;
    int32_t  workers_per_cu_max;
    bool     used_explicit_user_mask;
    bool     pin_threads;
    struct ggml_topology_worker_assignment workers[GGML_TOPO_MAX_PUS];
};

// Initialize / query the single shared hwloc-backed host topology snapshot.
GGML_API const struct ggml_topology_snapshot * ggml_topology_get_snapshot(void);

// Separate ISA capability probe (validates OSXSAVE + XGETBV(0) before AVX/FMA/F16C/XOP/FMA4).
GGML_API struct ggml_topology_isa_caps ggml_topology_get_isa_caps(void);

// Default math worker count derived from accessible topology (e.g., 8 CUs on dual Opteron 6328;
// P-cores on hybrid Intel; logical hw concurrency on homogeneous).
GGML_API int32_t ggml_topology_default_math_workers(void);
GGML_API int32_t ggml_topology_default_physical_cores(void);
GGML_API uint32_t ggml_topology_default_poll(void);

// Pure policy planner (also callable directly on synthetic topology fixtures in tests).
GGML_API bool ggml_topology_compute_plan(
        const struct ggml_topology_snapshot * snap,
        int32_t                               requested_workers,
        const struct ggml_topology_cpuset   * user_mask,
        bool                                  user_mask_valid,
        bool                                  strict_cpu,
        int32_t                               numa_strategy,
        struct ggml_topology_worker_plan    * out_plan);

// Process affinity management (used for heterogeneous P-core process pinning).
GGML_API bool ggml_topology_pin_process_hybrid_p_cores(void);
GGML_API void ggml_topology_restore_process_affinity(void);
GGML_API bool ggml_topology_is_process_pinned_p_cores(void);
GGML_API uint64_t ggml_topology_get_active_process_mask_u64(void);

// Thread affinity composition, binding, capture and exact restoration using hwloc.
GGML_API bool ggml_topology_bind_thread_cpuset(const struct ggml_topology_cpuset * req_mask);
GGML_API bool ggml_topology_bind_thread_pu(int32_t pu_os_index);
GGML_API bool ggml_topology_get_thread_cpuset(struct ggml_topology_cpuset * out_mask);
GGML_API bool ggml_topology_compose_and_bind_numa(
        const struct ggml_topology_cpuset * pre_numa_mask,
        int32_t                             numa_node_id,
        bool                                isolate_to_node);

// NUMA memory placement helpers backed by hwloc (graceful no-op when unsupported).
GGML_API bool ggml_topology_interleave_memory(void * ptr, size_t bytes);
GGML_API bool ggml_topology_bind_memory_to_node(void * ptr, size_t bytes, int32_t numa_node_id);
GGML_API bool ggml_topology_numa_shard_enabled(void);
GGML_API bool ggml_topology_bind_tensor_numa_shards(
        void    * base,
        int64_t   nr0,
        size_t    row_bytes,
        int64_t   col_align);
GGML_API int64_t ggml_topology_kv_stripe_rows(void);
GGML_API bool ggml_topology_bind_kv_numa_stripes(
        void    * base,
        int64_t   n_rows,
        size_t    row_bytes,
        int64_t   stripe_rows);
GGML_API bool ggml_topology_bind_recurrent_numa_heads(
        void    * base,
        int64_t   n_rows,
        size_t    row_bytes,
        int64_t   n_heads,
        size_t    head_bytes);
GGML_API int32_t ggml_topology_find_cu_sibling_pu(
        const struct ggml_topology_snapshot * snap,
        int32_t                               primary_pu_os_index);

// Diagnostics formatter (single-shot initialization summary).
GGML_API void ggml_topology_format_diagnostics(char * buf, size_t buf_size);

// Optional sparse row mask hint for single-token LM-head MUL_MAT projection.
GGML_API void ggml_topology_set_sparse_row_mask(const void * target_op, const uint32_t * row_mask, int64_t n_rows);
GGML_API const uint32_t * ggml_topology_get_sparse_row_mask(const void * op, int64_t * out_n_rows);

// Bitset helpers for callers.
GGML_API void ggml_topology_cpuset_zero(struct ggml_topology_cpuset * s);
GGML_API void ggml_topology_cpuset_set(struct ggml_topology_cpuset * s, int32_t cpu);
GGML_API bool ggml_topology_cpuset_isset(const struct ggml_topology_cpuset * s, int32_t cpu);
GGML_API int32_t ggml_topology_cpuset_count(const struct ggml_topology_cpuset * s);
GGML_API void ggml_topology_cpuset_and(
        struct ggml_topology_cpuset       * dst,
        const struct ggml_topology_cpuset * a,
        const struct ggml_topology_cpuset * b);

// Test helper: load a synthetic hwloc topology description (e.g. "package:2 node:2 l2cache:2 core:2 pu:1")
// into a temporary snapshot without mutating live singleton.
GGML_API bool ggml_topology_probe_synthetic_for_test(
        const char                          * synthetic_desc,
        const struct ggml_topology_isa_caps * override_isa,
        struct ggml_topology_snapshot       * out_snap);

// ============================================================================
// Hardware Memory Hierarchy, Hugepage / Page-Colored Allocator, & N-D Layout
// ============================================================================

enum ggml_topology_hugepage_mode {
    GGML_TOPO_HUGEPAGE_OFF     = 0,
    GGML_TOPO_HUGEPAGE_AUTO    = 1, // THP (MADV_HUGEPAGE) + MAP_HUGETLB when free pool covers >=2 MiB
    GGML_TOPO_HUGEPAGE_THP     = 2, // Force MADV_HUGEPAGE, skip MAP_HUGETLB
    GGML_TOPO_HUGEPAGE_HUGETLB = 3, // Prefer MAP_HUGETLB, graceful fallback to THP / 4 KiB
};

enum ggml_topology_phys_layout_flags {
    GGML_TOPO_PHYS_NONE   = 0,
    GGML_TOPO_PHYS_PAGES  = 1u << 0, // Hugepage / THP + page-colored allocation + 2M/4K mbind
    GGML_TOPO_PHYS_PANEL  = 1u << 1, // N-D panel super-tiling & sub-channel interleaving
    GGML_TOPO_PHYS_STREAM = 1u << 2, // LM-head 4-node / 8-DCT streaming + NTA prefetch
    GGML_TOPO_PHYS_KV_REC = 1u << 3, // KVarN4 / GDN s_l/r_l / LUT 0x100 bank & set-conflict avoidance
    GGML_TOPO_PHYS_ALL    = GGML_TOPO_PHYS_PAGES | GGML_TOPO_PHYS_PANEL | GGML_TOPO_PHYS_STREAM | GGML_TOPO_PHYS_KV_REC,
};

enum ggml_topology_phys_alloc_flags {
    GGML_TOPO_ALLOC_HUGEPAGE   = 1u << 0,
    GGML_TOPO_ALLOC_NOHUGEPAGE = 1u << 1,
    GGML_TOPO_ALLOC_COLORED    = 1u << 2,
    GGML_TOPO_ALLOC_INTERLEAVE = 1u << 3,
    GGML_TOPO_ALLOC_BIND_NODE  = 1u << 4,
};

struct ggml_topology_mem_hierarchy {
    uint32_t cache_line_bytes;
    uint32_t l1d_bytes;
    uint32_t l1d_ways;
    uint32_t l1d_bank_stride_bytes; // 0x100 (256B) on Piledriver bdver2
    uint32_t l2_bytes;
    uint32_t l2_ways;
    uint32_t l3_bytes_per_node;
    uint32_t l3_ways;
    uint32_t small_page_bytes;
    uint32_t huge_page_bytes;
    uint32_t dct_channels_per_node; // 2 DCTs/die on Opteron 6328 H8DG6/H8DGi
    uint32_t dram_banks_per_rank;
    uint32_t dram_row_buffer_bytes;
    uint32_t n_numa_nodes;
    bool     is_opteron_bdver2;
};

struct ggml_topology_phys_alloc_info {
    void   * usable_ptr;
    size_t   usable_size;
    size_t   mapped_size;
    size_t   backing_page_bytes;
    uint32_t color_offset_bytes;
    int32_t  numa_node_id;
    bool     used_hugetlb;
    bool     used_thp;
};

// Canonical N-D physical tensor layout descriptor:
//   W[node][channel][rank][bank][row][tile][lane]
struct ggml_topology_nd_layout_desc {
    uint32_t phys_flags;
    int64_t  n_nodes;
    int64_t  n_channels_per_node;
    int64_t  super_tile_panels;     // panels per super-tile (4 for x16 -> 64 rows, 8 for 4x4 -> 32 rows)
    int64_t  nb_cols;               // lanes per panel (4, 8, or 16)
    int64_t  k_blocks;
    size_t   block_bytes;
    size_t   subtile_stride_bytes;  // super_tile_panels * block_bytes (cache-line & odd-set aligned)
    size_t   supertile_bytes;       // k_blocks * subtile_stride_bytes
    bool     is_lm_head_stream;
    bool     is_k_major_supertile;
};

GGML_API void ggml_topology_get_mem_hierarchy(struct ggml_topology_mem_hierarchy * out);
GGML_API uint32_t ggml_topology_phys_layout_flags(void);
GGML_API enum ggml_topology_hugepage_mode ggml_topology_hugepage_mode_get(void);
GGML_API bool ggml_topology_page_coloring_enabled(void);
GGML_API bool ggml_topology_lmhead_stream_enabled(void);
GGML_API bool ggml_topology_panel_supertile_enabled(void);
GGML_API bool ggml_topology_gdn_stride_pad_enabled(void);
GGML_API void ggml_topology_reset_phys_policy_for_test(void);

GGML_API size_t ggml_topology_compute_color_offset(uint64_t tag, size_t min_align, size_t max_slack);
GGML_API size_t ggml_topology_conflict_free_stride(size_t raw_bytes, size_t align_bytes);

GGML_API void * ggml_topology_phys_alloc(
        size_t                                 size,
        size_t                                 min_align,
        int32_t                                numa_node_id,
        uint32_t                               alloc_flags,
        uint64_t                               color_tag,
        struct ggml_topology_phys_alloc_info * out_info);
GGML_API void ggml_topology_phys_free(void * ptr, size_t size);
GGML_API bool ggml_topology_phys_query(const void * ptr, struct ggml_topology_phys_alloc_info * out_info);
GGML_API size_t ggml_topology_phys_backing_page_size(const void * ptr);

GGML_API bool ggml_topology_bind_tensor_numa_shards_ex(
        void    * base,
        int64_t   nr0,
        size_t    row_bytes,
        int64_t   col_align,
        int64_t   super_tile_rows);

GGML_API void ggml_topology_build_nd_layout_desc(
        int64_t                               ne00,
        int64_t                               ne01,
        int64_t                               nb_cols,
        int64_t                               super_tile_panels,
        int64_t                               k_blocks,
        size_t                                block_bytes,
        bool                                  k_major_supertile,
        struct ggml_topology_nd_layout_desc * out_desc);

GGML_API void     ggml_topology_bump_kv_epoch(const void * k_ptr);
GGML_API uint64_t ggml_topology_get_kv_epoch(const void * k_ptr);

#ifdef __cplusplus
}
#endif
