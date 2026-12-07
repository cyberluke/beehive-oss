#pragma once

#include "ggml-topology.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if defined(__linux__)
#    include <dirent.h>
#    include <errno.h>
#    include <fcntl.h>
#    include <sched.h>
#    include <sys/mman.h>
#    include <sys/stat.h>
#    include <unistd.h>
#    if defined(__x86_64__) || defined(_M_AMD64)
#        include <cpuid.h>
#    endif
#endif

namespace dram_probe {

struct probe_opts {
    bool             info_only    = false;
    bool             json         = false;
    int              page_mode    = 2;     // 0 = 4k only, 1 = 2m only, 2 = both
    int              bit_lo       = 6;
    int              bit_hi       = 20;    // 2 MiB boundary = bit 20; expanded if pagemap PFN visible
    int              base_samples = 12;
    int              outer_iters  = 16;
    int              inner_iters  = 4;
    size_t           alloc_mb     = 8;
    std::vector<int> nodes;                // empty = all accessible NUMA nodes
};

struct cache_level_info {
    int         level     = 0;
    std::string type;
    uint64_t    size_kb   = 0;
    uint64_t    line_size = 0;
    uint64_t    sets      = 0;
    uint64_t    ways      = 0;
    std::string shared_cpu_list;
};

struct numa_node_inventory {
    int32_t              node_id        = -1;
    std::string          cpulist;
    std::vector<int32_t> pus;
    std::vector<int32_t> distances;
    std::vector<int32_t> mem_block_indices;
    uint64_t             mem_total_kb   = 0;
    uint64_t             mem_free_kb    = 0;
    uint64_t             hp_2m_total    = 0;
    uint64_t             hp_2m_free     = 0;
    uint64_t             hp_1g_total    = 0;
    uint64_t             hp_1g_free     = 0;
};

struct f15_pci_node_decode {
    int      node_id           = 0;
    bool     f0_present        = false;
    uint32_t pci_vendor_f0     = 0;
    uint32_t pci_device_f0     = 0;
    uint32_t pci_device_f1     = 0;
    uint32_t pci_device_f2     = 0;
    uint32_t pci_device_f3     = 0;
    int      pci_numa_node     = -1;
    int64_t  f1_config_bytes   = 0;
    int64_t  f2_config_bytes   = 0;
    bool     f1_extended_ok    = false;
    bool     f2_extended_ok    = false;
    uint32_t f1_dram_base[8]   = {};
    uint32_t f1_dram_limit[8]  = {};
    uint32_t f1_dhar           = 0;
    uint32_t f2_dct_sel_lo     = 0;
    uint32_t f2_dct_sel_hi     = 0;
    uint32_t f2_dct0_bank_addr = 0;
    uint32_t f2_dct0_cfg_hi    = 0;
    uint32_t f2_dct1_bank_addr = 0;
    uint32_t f2_dct1_cfg_hi    = 0;
};

struct acpi_table_audit {
    bool srat_present  = false;
    bool srat_readable = false;
    bool slit_present  = false;
    bool slit_readable = false;
    bool mcfg_present  = false;
    bool mcfg_readable = false;
};

struct verified_inventory {
    // CPU / ISA
    std::string vendor;
    uint32_t    family            = 0;
    uint32_t    model             = 0;
    uint32_t    stepping          = 0;
    uint32_t    phys_addr_bits    = 0;
    uint32_t    virt_addr_bits    = 0;
    bool        has_rdtscp        = false;
    bool        has_invariant_tsc = false;
    double      tsc_ghz           = 0.0;

    // DMI
    std::string board_vendor;
    std::string board_name;
    std::string board_version;
    std::string bios_vendor;
    std::string bios_version;
    std::string bios_date;

    // Caches
    std::vector<cache_level_info> caches;
    uint64_t l1d_set_mask = 0;

    // NUMA, sysfs memory blocks & Hugepages
    std::vector<numa_node_inventory> nodes;
    uint64_t    mem_block_size_bytes = 0;
    std::string thp_enabled;
    std::string thp_defrag;
    uint64_t    hpage_pmd_bytes = 0;
    int         numa_balancing  = -1;

    // Non-root privilege / kernel visibility audit
    bool pagemap_open_ok       = false;
    bool pagemap_pfn_visible   = false;
    bool pci_f1x_f2x_readable  = false;
    bool edac_mc_present       = false;
    bool edac_amd64_loaded     = false;
    bool edac_mce_amd_loaded   = false;
    bool iomem_addrs_visible   = false;
    acpi_table_audit acpi;
    std::vector<f15_pci_node_decode> f15_pci_nodes;
};

#if defined(__linux__)

namespace detail {

inline std::string read_trimmed_file(const std::string & path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return "";
    }
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    while (!content.empty() && (content.back() == '\n' || content.back() == '\r' || content.back() == ' ')) {
        content.pop_back();
    }
    return content;
}

inline uint64_t parse_size_kb(const std::string & s) {
    if (s.empty()) return 0;
    char * endp = nullptr;
    uint64_t v = std::strtoull(s.c_str(), &endp, 10);
    if (endp && (*endp == 'K' || *endp == 'k')) return v;
    if (endp && (*endp == 'M' || *endp == 'm')) return v * 1024ULL;
    if (endp && (*endp == 'G' || *endp == 'g')) return v * 1024ULL * 1024ULL;
    return v;
}

inline uint64_t mono_ns() {
    struct timespec ts {};
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ULL + (uint64_t) ts.tv_nsec;
}

inline uint64_t rdtsc_begin() {
#if defined(__x86_64__) || defined(_M_AMD64)
    uint32_t a = 0, d = 0;
    __asm__ volatile(
        "xor %%eax, %%eax\n\t"
        "cpuid\n\t"
        "rdtsc\n\t"
        : "=a"(a), "=d"(d)
        :
        : "rbx", "rcx");
    return ((uint64_t) d << 32) | a;
#else
    return mono_ns();
#endif
}

inline uint64_t rdtsc_end() {
#if defined(__x86_64__) || defined(_M_AMD64)
    uint32_t a = 0, d = 0;
    __asm__ volatile(
        "rdtscp\n\t"
        "mov %%eax, %0\n\t"
        "mov %%edx, %1\n\t"
        "xor %%eax, %%eax\n\t"
        "cpuid\n\t"
        : "=r"(a), "=r"(d)
        :
        : "rax", "rbx", "rcx", "rdx");
    return ((uint64_t) d << 32) | a;
#else
    return mono_ns();
#endif
}

inline void clflush_line(volatile const void * p) {
#if defined(__x86_64__) || defined(_M_AMD64)
    __asm__ volatile("clflush (%0)" : : "r"(p) : "memory");
#else
    (void) p;
#endif
}

inline double measure_tsc_ghz() {
    const uint64_t t0 = mono_ns();
    const uint64_t c0 = rdtsc_begin();
    while ((mono_ns() - t0) < 20000000ULL) {
        sched_yield();
    }
    const uint64_t c1 = rdtsc_end();
    const uint64_t t1 = mono_ns();
    const double dt = (double) (t1 - t0);
    return (dt > 0.0) ? ((double) (c1 - c0) / dt) : 0.0;
}

inline bool test_pagemap_pfn(bool & open_ok, bool & pfn_visible) {
    open_ok = false;
    pfn_visible = false;
    const size_t pgsz = (size_t) sysconf(_SC_PAGESIZE);
    void * m = mmap(nullptr, pgsz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) {
        return false;
    }
    volatile uint8_t * vp = static_cast<volatile uint8_t *>(m);
    vp[0] = 0x5A;

    int fd = open("/proc/self/pagemap", O_RDONLY);
    if (fd >= 0) {
        open_ok = true;
        uint64_t entry = 0;
        const off_t off = (off_t) ((reinterpret_cast<uintptr_t>(m) / pgsz) * sizeof(uint64_t));
        if (pread(fd, &entry, sizeof(entry), off) == sizeof(entry)) {
            const uint64_t pfn = entry & ((1ULL << 55) - 1);
            const bool present = (entry & (1ULL << 63)) != 0;
            if (present && pfn != 0) {
                pfn_visible = true;
            }
        }
        close(fd);
    }
    munmap(m, pgsz);
    return true;
}

inline bool query_pagemap_pa(int pagemap_fd, uintptr_t va, size_t pgsz, uint64_t & pa_out) {
    if (pagemap_fd < 0) return false;
    uint64_t entry = 0;
    const off_t off = (off_t) ((va / pgsz) * sizeof(uint64_t));
    if (pread(pagemap_fd, &entry, sizeof(entry), off) != sizeof(entry)) {
        return false;
    }
    if ((entry & (1ULL << 63)) == 0) {
        return false;
    }
    const uint64_t pfn = entry & ((1ULL << 55) - 1);
    if (pfn == 0) {
        return false;
    }
    pa_out = (pfn * pgsz) | (va & (pgsz - 1));
    return true;
}

inline bool read_pci_config_dword(const std::string & dev_bdf, int offset, uint32_t & val_out) {
    const std::string path = "/sys/bus/pci/devices/" + dev_bdf + "/config";
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    uint32_t val = 0;
    ssize_t n = pread(fd, &val, sizeof(val), offset);
    close(fd);
    if (n != sizeof(val)) return false;
    val_out = val;
    return true;
}

inline int64_t probe_pci_config_readable_bytes(const std::string & dev_bdf) {
    const std::string path = "/sys/bus/pci/devices/" + dev_bdf + "/config";
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return -1;
    uint8_t buf[4096];
    ssize_t n = pread(fd, buf, sizeof(buf), 0);
    close(fd);
    return n;
}

inline uint32_t read_hex_sysfs(const std::string & path) {
    const std::string s = read_trimmed_file(path);
    if (s.empty()) return 0;
    return (uint32_t) std::strtoul(s.c_str(), nullptr, 16);
}

inline uint64_t read_hex64_sysfs(const std::string & path) {
    const std::string s = read_trimmed_file(path);
    if (s.empty()) return 0;
    return (uint64_t) std::strtoull(s.c_str(), nullptr, 16);
}

inline void audit_acpi_table(const std::string & name, bool & present, bool & readable) {
    const std::string path = "/sys/firmware/acpi/tables/" + name;
    struct stat st {};
    present = (stat(path.c_str(), &st) == 0);
    readable = false;
    if (present) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd >= 0) {
            uint8_t b = 0;
            readable = (read(fd, &b, 1) == 1);
            close(fd);
        }
    }
}

inline void audit_edac_modules(bool & amd64_loaded, bool & mce_amd_loaded) {
    amd64_loaded = false;
    mce_amd_loaded = false;
    std::ifstream ifs("/proc/modules");
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("amd64_edac", 0) == 0) amd64_loaded = true;
        if (line.rfind("edac_mce_amd", 0) == 0) mce_amd_loaded = true;
    }
}

inline std::vector<int32_t> read_node_mem_blocks(int nid) {
    std::vector<int32_t> blocks;
    const std::string np = "/sys/devices/system/node/node" + std::to_string(nid);
    DIR * d = opendir(np.c_str());
    if (!d) return blocks;
    struct dirent * ent = nullptr;
    while ((ent = readdir(d)) != nullptr) {
        if (std::strncmp(ent->d_name, "memory", 6) == 0 && std::isdigit((unsigned char) ent->d_name[6])) {
            blocks.push_back((int32_t) std::atoi(ent->d_name + 6));
        }
    }
    closedir(d);
    std::sort(blocks.begin(), blocks.end());
    return blocks;
}

inline bool check_edac_mc_present() {
    DIR * d = opendir("/sys/devices/system/edac/mc");
    if (!d) return false;
    bool found = false;
    struct dirent * ent = nullptr;
    while ((ent = readdir(d)) != nullptr) {
        if (std::strncmp(ent->d_name, "mc", 2) == 0 && ent->d_name[2] >= '0' && ent->d_name[2] <= '9') {
            found = true;
            break;
        }
    }
    closedir(d);
    return found;
}

inline bool check_iomem_visible() {
    std::ifstream ifs("/proc/iomem");
    if (!ifs.is_open()) return false;
    std::string line;
    int checked = 0;
    while (std::getline(ifs, line) && checked < 16) {
        ++checked;
        if (line.rfind("00000000-00000000", 0) != 0 && line.find("System RAM") != std::string::npos) {
            return true;
        }
    }
    return false;
}

struct alloc_region {
    void *      raw_ptr          = nullptr;
    size_t      raw_bytes        = 0;
    uint8_t *   base             = nullptr;
    size_t      bytes            = 0;
    int32_t     requested_node   = -1;
    std::string requested_kind;  // "4k" or "2m"
    std::string actual_backing;  // "hugetlb_2m", "thp_2m", "4k_pages"
    uint64_t    smaps_anon_kb    = 0;
    uint64_t    smaps_thp_kb     = 0;
    uint64_t    smaps_hugetlb_kb = 0;
    uint64_t    smaps_kpage_kb   = 0;
    uint64_t    numa_node_pages[8] = {};
    uint64_t    numa_total_pages   = 0;
};

inline void inspect_region_proc_maps(alloc_region & reg) {
    const uintptr_t target = reinterpret_cast<uintptr_t>(reg.base);
    {
        std::ifstream ifs("/proc/self/smaps");
        std::string line;
        bool in_vma = false;
        while (std::getline(ifs, line)) {
            if (line.find('-') != std::string::npos && !line.empty() && std::isxdigit((unsigned char) line[0])) {
                unsigned long long lo = 0, hi = 0;
                if (std::sscanf(line.c_str(), "%llx-%llx", &lo, &hi) == 2) {
                    in_vma = (target >= lo && target < hi);
                } else {
                    in_vma = false;
                }
            } else if (in_vma) {
                unsigned long long v = 0;
                if (std::sscanf(line.c_str(), "Anonymous: %llu kB", &v) == 1) reg.smaps_anon_kb = v;
                else if (std::sscanf(line.c_str(), "AnonHugePages: %llu kB", &v) == 1) reg.smaps_thp_kb = v;
                else if (std::sscanf(line.c_str(), "Private_Hugetlb: %llu kB", &v) == 1) reg.smaps_hugetlb_kb = v;
                else if (std::sscanf(line.c_str(), "KernelPageSize: %llu kB", &v) == 1) reg.smaps_kpage_kb = v;
            }
        }
    }
    {
        std::ifstream ifs("/proc/self/numa_maps");
        std::string line;
        while (std::getline(ifs, line)) {
            unsigned long long lo = 0;
            if (std::sscanf(line.c_str(), "%llx", &lo) == 1) {
                // Match VMA start or raw_ptr start
                const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(reg.raw_ptr);
                if (lo == raw_addr || lo == target) {
                    std::istringstream iss(line);
                    std::string tok;
                    while (iss >> tok) {
                        int nid = -1;
                        unsigned long long cnt = 0;
                        if (std::sscanf(tok.c_str(), "N%d=%llu", &nid, &cnt) == 2 && nid >= 0 && nid < 8) {
                            reg.numa_node_pages[nid] += cnt;
                            reg.numa_total_pages += cnt;
                        }
                    }
                    break;
                }
            }
        }
    }
    if (reg.smaps_hugetlb_kb >= 2048 || reg.smaps_kpage_kb >= 2048) {
        reg.actual_backing = "hugetlb_2m";
    } else if (reg.smaps_thp_kb >= 2048) {
        reg.actual_backing = "thp_2m";
    } else {
        reg.actual_backing = "4k_pages";
    }
}

inline bool alloc_probe_region(alloc_region & reg, size_t bytes, int32_t node_id, int32_t touch_pu, bool want_2m) {
    reg = {};
    reg.bytes = bytes;
    reg.requested_node = node_id;
    reg.requested_kind = want_2m ? "2m" : "4k";

    const size_t align_2m = 2ULL << 20;
    if (want_2m) {
        // Try explicit MAP_HUGETLB first (only succeeds if admin preallocated 2M hugetlbfs pages)
        void * p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
        if (p != MAP_FAILED) {
            reg.raw_ptr = p;
            reg.raw_bytes = bytes;
            reg.base = static_cast<uint8_t *>(p);
            if (node_id >= 0) {
                ggml_topology_bind_memory_to_node(reg.raw_ptr, reg.raw_bytes, node_id);
            }
            ggml_topology_cpuset orig;
            const bool have_orig = ggml_topology_get_thread_cpuset(&orig);
            if (touch_pu >= 0) ggml_topology_bind_thread_pu(touch_pu);
            for (size_t off = 0; off < bytes; off += 4096) {
                reg.base[off] = static_cast<uint8_t>((off >> 12) ^ 0xA5);
            }
            if (have_orig) ggml_topology_bind_thread_cpuset(&orig);
            inspect_region_proc_maps(reg);
            return true;
        }
    }

    // Over-allocate by 2 MiB so reg.base is guaranteed 2 MiB aligned in VA
    reg.raw_bytes = bytes + align_2m;
    reg.raw_ptr = mmap(nullptr, reg.raw_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (reg.raw_ptr == MAP_FAILED) {
        reg.raw_ptr = nullptr;
        return false;
    }
    const uintptr_t raw_u = reinterpret_cast<uintptr_t>(reg.raw_ptr);
    const uintptr_t aligned_u = (raw_u + align_2m - 1) & ~(align_2m - 1);
    reg.base = reinterpret_cast<uint8_t *>(aligned_u);

    madvise(reg.raw_ptr, reg.raw_bytes, want_2m ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    if (node_id >= 0) {
        ggml_topology_bind_memory_to_node(reg.raw_ptr, reg.raw_bytes, node_id);
    }

    ggml_topology_cpuset orig;
    const bool have_orig = ggml_topology_get_thread_cpuset(&orig);
    if (touch_pu >= 0) ggml_topology_bind_thread_pu(touch_pu);
    for (size_t off = 0; off < bytes; off += 4096) {
        reg.base[off] = static_cast<uint8_t>((off >> 12) ^ 0x5A);
    }
    if (have_orig) ggml_topology_bind_thread_cpuset(&orig);

    inspect_region_proc_maps(reg);
    return true;
}

inline void free_probe_region(alloc_region & reg) {
    if (reg.raw_ptr) {
        munmap(reg.raw_ptr, reg.raw_bytes);
        reg.raw_ptr = nullptr;
        reg.base = nullptr;
    }
}

struct pair_timing {
    double min_cyc = 0.0;
    double med_cyc = 0.0;
    double p90_cyc = 0.0;
    double iqr_cyc = 0.0;
};

inline pair_timing measure_pair_cycles(const uint8_t * a, const uint8_t * b, int outer_iters, int inner_iters) {
    volatile const uint64_t * pa = reinterpret_cast<volatile const uint64_t *>(a);
    volatile const uint64_t * pb = reinterpret_cast<volatile const uint64_t *>(b);
    std::vector<double> samples;
    samples.reserve((size_t) outer_iters);

    // Warmup + flush
    (void) *pa;
    (void) *pb;
    clflush_line(pa);
    clflush_line(pb);

    for (int o = 0; o < outer_iters; ++o) {
        clflush_line(pa);
        clflush_line(pb);
        const uint64_t c0 = rdtsc_begin();
        for (int in = 0; in < inner_iters; ++in) {
            (void) *pa;
            (void) *pb;
            clflush_line(pa);
            clflush_line(pb);
        }
        const uint64_t c1 = rdtsc_end();
        const double cyc_per_pair = (double) (c1 - c0) / (double) std::max(1, inner_iters);
        samples.push_back(cyc_per_pair);
    }
    std::sort(samples.begin(), samples.end());
    pair_timing pt;
    const size_t n = samples.size();
    auto pct = [&](double p) -> double {
        if (n == 0) return 0.0;
        if (n == 1) return samples[0];
        const double idx = p * (double) (n - 1);
        const size_t lo = (size_t) idx;
        const size_t hi = std::min(lo + 1, n - 1);
        const double f = idx - (double) lo;
        return samples[lo] * (1.0 - f) + samples[hi] * f;
    };
    pt.min_cyc = samples.front();
    pt.med_cyc = pct(0.50);
    pt.p90_cyc = pct(0.90);
    pt.iqr_cyc = pct(0.75) - pct(0.25);
    return pt;
}

inline double compute_kmeans_threshold(const std::vector<double> & vals) {
    if (vals.empty()) return 0.0;
    double c1 = *std::min_element(vals.begin(), vals.end());
    double c2 = *std::max_element(vals.begin(), vals.end());
    if (c2 - c1 < 10.0) return 0.5 * (c1 + c2);
    for (int it = 0; it < 200; ++it) {
        double s1 = 0.0, s2 = 0.0;
        size_t n1 = 0, n2 = 0;
        for (double v : vals) {
            if (std::abs(v - c1) <= std::abs(v - c2)) {
                s1 += v;
                ++n1;
            } else {
                s2 += v;
                ++n2;
            }
        }
        const double nc1 = n1 ? (s1 / (double) n1) : c1;
        const double nc2 = n2 ? (s2 / (double) n2) : c2;
        if (std::abs(nc1 - c1) < 1e-4 && std::abs(nc2 - c2) < 1e-4) break;
        c1 = nc1;
        c2 = nc2;
    }
    if (c1 > c2) std::swap(c1, c2);
    return c2 - (c2 - c1) * 0.25; // match drama-pp biased upper-cluster threshold
}

} // namespace detail

inline verified_inventory collect_verified_inventory() {
    verified_inventory inv;
    inv.tsc_ghz = detail::measure_tsc_ghz();

#if defined(__x86_64__) || defined(_M_AMD64)
    {
        uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
        __cpuid(0, eax, ebx, ecx, edx);
        char v[13] = {};
        std::memcpy(v + 0, &ebx, 4);
        std::memcpy(v + 4, &edx, 4);
        std::memcpy(v + 8, &ecx, 4);
        inv.vendor = v;

        __cpuid(1, eax, ebx, ecx, edx);
        const uint32_t bf = (eax >> 8) & 0xFu;
        const uint32_t ef = (eax >> 20) & 0xFFu;
        const uint32_t bm = (eax >> 4) & 0xFu;
        const uint32_t em = (eax >> 16) & 0xFu;
        inv.family   = (bf == 0xFu) ? (bf + ef) : bf;
        inv.model    = (bf == 0x6u || bf == 0xFu) ? (bm + (em << 4)) : bm;
        inv.stepping = eax & 0xFu;

        __cpuid(0x80000000u, eax, ebx, ecx, edx);
        const uint32_t max_ext = eax;
        if (max_ext >= 0x80000001u) {
            __cpuid(0x80000001u, eax, ebx, ecx, edx);
            inv.has_rdtscp = (edx & (1u << 27)) != 0;
        }
        if (max_ext >= 0x80000007u) {
            __cpuid(0x80000007u, eax, ebx, ecx, edx);
            inv.has_invariant_tsc = (edx & (1u << 8)) != 0;
        }
        if (max_ext >= 0x80000008u) {
            __cpuid(0x80000008u, eax, ebx, ecx, edx);
            inv.phys_addr_bits = eax & 0xFFu;
            inv.virt_addr_bits = (eax >> 8) & 0xFFu;
        }
    }
#endif

    // DMI
    inv.board_vendor  = detail::read_trimmed_file("/sys/class/dmi/id/board_vendor");
    inv.board_name    = detail::read_trimmed_file("/sys/class/dmi/id/board_name");
    inv.board_version = detail::read_trimmed_file("/sys/class/dmi/id/board_version");
    inv.bios_vendor   = detail::read_trimmed_file("/sys/class/dmi/id/bios_vendor");
    inv.bios_version  = detail::read_trimmed_file("/sys/class/dmi/id/bios_version");
    inv.bios_date     = detail::read_trimmed_file("/sys/class/dmi/id/bios_date");

    // Caches from cpu0
    for (int idx = 0; idx < 8; ++idx) {
        const std::string p = "/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(idx) + "/";
        const std::string lvl_s = detail::read_trimmed_file(p + "level");
        if (lvl_s.empty()) break;
        cache_level_info ci;
        ci.level           = std::atoi(lvl_s.c_str());
        ci.type            = detail::read_trimmed_file(p + "type");
        ci.size_kb         = detail::parse_size_kb(detail::read_trimmed_file(p + "size"));
        ci.line_size       = std::strtoull(detail::read_trimmed_file(p + "coherency_line_size").c_str(), nullptr, 10);
        ci.sets            = std::strtoull(detail::read_trimmed_file(p + "number_of_sets").c_str(), nullptr, 10);
        ci.ways            = std::strtoull(detail::read_trimmed_file(p + "ways_of_associativity").c_str(), nullptr, 10);
        ci.shared_cpu_list = detail::read_trimmed_file(p + "shared_cpu_list");
        if (ci.level == 1 && (ci.type == "Data" || ci.type == "Unified") && ci.line_size > 0 && ci.sets > 0) {
            inv.l1d_set_mask = (ci.sets - 1) * ci.line_size;
        }
        inv.caches.push_back(std::move(ci));
    }

    // Hugepages, memory block size & NUMA balancing
    inv.mem_block_size_bytes = detail::read_hex64_sysfs("/sys/devices/system/memory/block_size_bytes");
    inv.thp_enabled     = detail::read_trimmed_file("/sys/kernel/mm/transparent_hugepage/enabled");
    inv.thp_defrag      = detail::read_trimmed_file("/sys/kernel/mm/transparent_hugepage/defrag");
    inv.hpage_pmd_bytes = std::strtoull(detail::read_trimmed_file("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size").c_str(), nullptr, 10);
    {
        const std::string nb = detail::read_trimmed_file("/proc/sys/kernel/numa_balancing");
        if (!nb.empty()) inv.numa_balancing = std::atoi(nb.c_str());
    }

    // Per-node sysfs
    const auto * snap = ggml_topology_get_snapshot();
    for (int nid = 0; nid < 64; ++nid) {
        const std::string np = "/sys/devices/system/node/node" + std::to_string(nid) + "/";
        const std::string cpulist = detail::read_trimmed_file(np + "cpulist");
        if (cpulist.empty()) continue;

        numa_node_inventory ni;
        ni.node_id = nid;
        ni.cpulist = cpulist;
        ni.mem_block_indices = detail::read_node_mem_blocks(nid);
        {
            std::istringstream iss(detail::read_trimmed_file(np + "distance"));
            int d = 0;
            while (iss >> d) ni.distances.push_back(d);
        }
        {
            std::ifstream mfs(np + "meminfo");
            std::string line;
            while (std::getline(mfs, line)) {
                unsigned long long kb = 0;
                if (line.find("MemTotal:") != std::string::npos && std::sscanf(line.c_str(), "%*s %*d MemTotal: %llu", &kb) == 1) {
                    ni.mem_total_kb = kb;
                } else if (line.find("MemFree:") != std::string::npos && std::sscanf(line.c_str(), "%*s %*d MemFree: %llu", &kb) == 1) {
                    ni.mem_free_kb = kb;
                }
            }
        }
        ni.hp_2m_total = std::strtoull(detail::read_trimmed_file(np + "hugepages/hugepages-2048kB/nr_hugepages").c_str(), nullptr, 10);
        ni.hp_2m_free  = std::strtoull(detail::read_trimmed_file(np + "hugepages/hugepages-2048kB/free_hugepages").c_str(), nullptr, 10);
        ni.hp_1g_total = std::strtoull(detail::read_trimmed_file(np + "hugepages/hugepages-1048576kB/nr_hugepages").c_str(), nullptr, 10);
        ni.hp_1g_free  = std::strtoull(detail::read_trimmed_file(np + "hugepages/hugepages-1048576kB/free_hugepages").c_str(), nullptr, 10);
        if (snap) {
            for (int i = 0; i < snap->n_pus; ++i) {
                if (snap->pus[i].allowed && snap->pus[i].inherited && snap->pus[i].numa_node_id == nid) {
                    ni.pus.push_back(snap->pus[i].os_index);
                }
            }
        }
        inv.nodes.push_back(std::move(ni));
    }

    // Visibility checks (non-mutating)
    detail::test_pagemap_pfn(inv.pagemap_open_ok, inv.pagemap_pfn_visible);
    inv.edac_mc_present = detail::check_edac_mc_present();
    detail::audit_edac_modules(inv.edac_amd64_loaded, inv.edac_mce_amd_loaded);
    inv.iomem_addrs_visible = detail::check_iomem_visible();
    detail::audit_acpi_table("SRAT", inv.acpi.srat_present, inv.acpi.srat_readable);
    detail::audit_acpi_table("SLIT", inv.acpi.slit_present, inv.acpi.slit_readable);
    detail::audit_acpi_table("MCFG", inv.acpi.mcfg_present, inv.acpi.mcfg_readable);

    // Check PCI F0..F3 standard 64B header + F1x/F2x extended config readability for bus 00 device 0x18 + nid
    bool any_pci_ext = false;
    for (size_t idx = 0; idx < inv.nodes.size(); ++idx) {
        char bdf_f0[32] = {}, bdf_f1[32] = {}, bdf_f2[32] = {}, bdf_f3[32] = {};
        const int dev = 0x18 + (int) idx;
        std::snprintf(bdf_f0, sizeof(bdf_f0), "0000:00:%02x.0", dev);
        std::snprintf(bdf_f1, sizeof(bdf_f1), "0000:00:%02x.1", dev);
        std::snprintf(bdf_f2, sizeof(bdf_f2), "0000:00:%02x.2", dev);
        std::snprintf(bdf_f3, sizeof(bdf_f3), "0000:00:%02x.3", dev);

        f15_pci_node_decode dec;
        dec.node_id = (int) idx;
        dec.pci_vendor_f0 = detail::read_hex_sysfs(std::string("/sys/bus/pci/devices/") + bdf_f0 + "/vendor");
        dec.pci_device_f0 = detail::read_hex_sysfs(std::string("/sys/bus/pci/devices/") + bdf_f0 + "/device");
        dec.pci_device_f1 = detail::read_hex_sysfs(std::string("/sys/bus/pci/devices/") + bdf_f1 + "/device");
        dec.pci_device_f2 = detail::read_hex_sysfs(std::string("/sys/bus/pci/devices/") + bdf_f2 + "/device");
        dec.pci_device_f3 = detail::read_hex_sysfs(std::string("/sys/bus/pci/devices/") + bdf_f3 + "/device");
        dec.f0_present    = (dec.pci_vendor_f0 != 0);
        {
            const std::string nn = detail::read_trimmed_file(std::string("/sys/bus/pci/devices/") + bdf_f0 + "/numa_node");
            if (!nn.empty()) dec.pci_numa_node = std::atoi(nn.c_str());
        }
        dec.f1_config_bytes = detail::probe_pci_config_readable_bytes(bdf_f1);
        dec.f2_config_bytes = detail::probe_pci_config_readable_bytes(bdf_f2);

        uint32_t probe_val = 0;
        dec.f1_extended_ok = detail::read_pci_config_dword(bdf_f1, 0x40, probe_val);
        dec.f2_extended_ok = detail::read_pci_config_dword(bdf_f2, 0x110, probe_val);
        if (dec.f1_extended_ok) {
            any_pci_ext = true;
            for (int r = 0; r < 8; ++r) {
                detail::read_pci_config_dword(bdf_f1, 0x40 + r * 8, dec.f1_dram_base[r]);
                detail::read_pci_config_dword(bdf_f1, 0x44 + r * 8, dec.f1_dram_limit[r]);
            }
            detail::read_pci_config_dword(bdf_f1, 0xF0, dec.f1_dhar);
        }
        if (dec.f2_extended_ok) {
            any_pci_ext = true;
            detail::read_pci_config_dword(bdf_f2, 0x110, dec.f2_dct_sel_lo);
            detail::read_pci_config_dword(bdf_f2, 0x114, dec.f2_dct_sel_hi);
            detail::read_pci_config_dword(bdf_f2, 0x80, dec.f2_dct0_bank_addr);
            detail::read_pci_config_dword(bdf_f2, 0x94, dec.f2_dct0_cfg_hi);
            detail::read_pci_config_dword(bdf_f2, 0x180, dec.f2_dct1_bank_addr);
            detail::read_pci_config_dword(bdf_f2, 0x194, dec.f2_dct1_cfg_hi);
        }
        inv.f15_pci_nodes.push_back(dec);
    }
    inv.pci_f1x_f2x_readable = any_pci_ext;
    return inv;
}

inline void print_verified_inventory_text(const verified_inventory & inv) {
    std::printf("=== [TIER 1: VERIFIED HARDWARE & SYSFS FACTS] (Read-Only, Non-Root) ===\n");
    std::printf("  Board / BIOS  : %s %s rev %s | BIOS %s %s (%s)\n",
                inv.board_vendor.c_str(), inv.board_name.c_str(), inv.board_version.c_str(),
                inv.bios_vendor.c_str(), inv.bios_version.c_str(), inv.bios_date.c_str());
    std::printf("  CPU / ISA     : %s Family=0x%x Model=0x%x Stepping=%u | PA=%u-bit VA=%u-bit | RDTSCP=%s InvariantTSC=%s (%.3f GHz)\n",
                inv.vendor.c_str(), inv.family, inv.model, inv.stepping,
                inv.phys_addr_bits, inv.virt_addr_bits,
                inv.has_rdtscp ? "yes" : "no", inv.has_invariant_tsc ? "yes" : "no", inv.tsc_ghz);
    for (const auto & c : inv.caches) {
        std::printf("  Cache L%d %-11s: %5llu KiB | %llu-way | line=%llu B | sets=%llu | shared_cpus=%s\n",
                    c.level, c.type.c_str(), (unsigned long long) c.size_kb,
                    (unsigned long long) c.ways, (unsigned long long) c.line_size,
                    (unsigned long long) c.sets, c.shared_cpu_list.c_str());
    }
    std::printf("  L1D Set Mask  : 0x%llx\n", (unsigned long long) inv.l1d_set_mask);
    std::printf("  Sysfs MemBlk  : block_size=%llu MiB\n",
                (unsigned long long) (inv.mem_block_size_bytes / (1024ULL * 1024ULL)));
    for (const auto & n : inv.nodes) {
        std::printf("  Node %d        : cpus=%s | total=%llu MiB free=%llu MiB | 2M_hp=%llu/%llu 1G_hp=%llu/%llu | dist=",
                    n.node_id, n.cpulist.c_str(),
                    (unsigned long long) (n.mem_total_kb / 1024ULL),
                    (unsigned long long) (n.mem_free_kb / 1024ULL),
                    (unsigned long long) n.hp_2m_free, (unsigned long long) n.hp_2m_total,
                    (unsigned long long) n.hp_1g_free, (unsigned long long) n.hp_1g_total);
        for (size_t i = 0; i < n.distances.size(); ++i) {
            std::printf("%s%d", i ? "," : "", n.distances[i]);
        }
        if (!n.mem_block_indices.empty()) {
            std::printf(" | blocks=[%d..%d](%zu)",
                        n.mem_block_indices.front(), n.mem_block_indices.back(), n.mem_block_indices.size());
        }
        std::printf("\n");
    }
    for (const auto & p : inv.f15_pci_nodes) {
        if (p.f0_present) {
            std::printf("  PCI NB Node %d : 0000:00:%02x.{0..3} vendor=0x%04x dev={0x%04x,0x%04x,0x%04x,0x%04x} numa_node=%d config_readable={F1:%zdB,F2:%zdB}\n",
                        p.node_id, 0x18 + p.node_id, p.pci_vendor_f0,
                        p.pci_device_f0, p.pci_device_f1, p.pci_device_f2, p.pci_device_f3,
                        p.pci_numa_node, p.f1_config_bytes, p.f2_config_bytes);
        }
    }

    std::printf("\n=== [TIER 2: VIRTUAL / OS HEURISTICS] ===\n");
    std::printf("  THP / NUMA    : thp_enabled=%s | thp_defrag=%s | hpage_pmd=%llu B | numa_balancing=%d\n",
                inv.thp_enabled.c_str(), inv.thp_defrag.c_str(),
                (unsigned long long) inv.hpage_pmd_bytes, inv.numa_balancing);

    std::printf("\n=== [TIER 3: ROOT-BLOCKED / UNAVAILABLE NON-ROOT REGISTERS] ===\n");
    std::printf("  Pagemap PFN   : open=%s | pfn=%s\n",
                inv.pagemap_open_ok ? "yes" : "no",
                inv.pagemap_pfn_visible ? "VERIFIED_VISIBLE" : "ROOT_BLOCKED(masked_zero)");
    std::printf("  PCI F1x/F2x   : %s (F1x40..7C DRAM Base/Limit, F1xF0 DHAR, F2x110/114 DctSel, F2x[1,0]80 BankAddr, F2x[1,0]94 BankSwizzleMode)\n",
                inv.pci_f1x_f2x_readable ? "VERIFIED_READABLE" : "ROOT_BLOCKED(truncated_to_64B_std_header)");
    std::printf("  ACPI Tables   : SRAT=%s | SLIT=%s | MCFG=%s\n",
                inv.acpi.srat_present ? (inv.acpi.srat_readable ? "READABLE" : "ROOT_BLOCKED(0400)") : "absent",
                inv.acpi.slit_present ? (inv.acpi.slit_readable ? "READABLE" : "ROOT_BLOCKED(0400)") : "absent",
                inv.acpi.mcfg_present ? (inv.acpi.mcfg_readable ? "READABLE" : "ROOT_BLOCKED(0400)") : "absent");
    std::printf("  /proc/iomem   : %s\n", inv.iomem_addrs_visible ? "VERIFIED_VISIBLE" : "ROOT_BLOCKED(masked_zero)");
    std::printf("  EDAC Driver   : mc_sysfs=%s | amd64_edac=%s | edac_mce_amd=%s\n",
                inv.edac_mc_present ? "present" : "absent",
                inv.edac_amd64_loaded ? "loaded" : "not_loaded",
                inv.edac_mce_amd_loaded ? "loaded" : "not_loaded");
    if (inv.pci_f1x_f2x_readable) {
        for (const auto & p : inv.f15_pci_nodes) {
            std::printf("  [VERIFIED PCI EXT] Node %d: F1xF0(DHAR)=0x%08x | F2x110(DctSelLo)=0x%08x (IntLvEn=%u IntLvAddr=%u) F2x114=0x%08x | F2x80=0x%08x F2x94[Swizzle=%u]\n",
                        p.node_id, p.f1_dhar, p.f2_dct_sel_lo,
                        (p.f2_dct_sel_lo >> 2) & 1u, (p.f2_dct_sel_lo >> 6) & 3u,
                        p.f2_dct_sel_hi, p.f2_dct0_bank_addr, (p.f2_dct0_cfg_hi >> 22) & 1u);
        }
    }
}

struct node_empirical_result {
    int32_t     node_id = -1;
    int32_t     cpu_pu  = -1;
    std::string backing_2m;
    std::string backing_4k;
    bool        node_local_2m = false;
    bool        node_local_4k = false;
    double      row_hit_min_cyc_2m = 0.0;
    double      row_hit_med_cyc_2m = 0.0;
    double      row_hit_min_cyc_4k = 0.0;
    double      conflict_threshold_cyc_2m = 0.0;

    int bit_lo = 6;
    int bit_hi = 20;
    std::vector<double> single_bit_min_2m;
    std::vector<double> single_bit_med_2m;
    std::vector<double> single_bit_min_4k;
    std::vector<double> pair_matrix_min_2m; // (bit_hi - bit_lo + 1)^2
    std::vector<std::string> candidate_xor_pairs;
    std::vector<std::string> high_conflict_single_bits;

    // Hypothesis scores for AMD F15h channel interleave inside [20:6]
    double hyp_a6_diff_cyc     = 0.0;
    double hyp_a12_diff_cyc    = 0.0;
    double hyp_hash6_diff_cyc  = 0.0;
    double hyp_hash9_diff_cyc  = 0.0;
    int    hist_bins_2m[16]    = {}; // [0..25), [25..50), ..., [375+)
};

inline int run_dram_probe(const probe_opts & opts) {
    const verified_inventory inv = collect_verified_inventory();

    if (!opts.json) {
        print_verified_inventory_text(inv);
    }

    if (opts.info_only) {
        if (opts.json) {
            std::printf("{\n  \"mode\": \"verified_info_only\",\n");
            std::printf("  \"verified_hw_sysfs\": {\n");
            std::printf("    \"board\": \"%s %s\",\n", inv.board_vendor.c_str(), inv.board_name.c_str());
            std::printf("    \"bios\": \"%s\",\n", inv.bios_version.c_str());
            std::printf("    \"family\": \"0x%x\", \"model\": \"0x%x\", \"stepping\": %u,\n", inv.family, inv.model, inv.stepping);
            std::printf("    \"tsc_ghz\": %.6f,\n", inv.tsc_ghz);
            std::printf("    \"l1d_set_mask\": \"0x%llx\",\n", (unsigned long long) inv.l1d_set_mask);
            std::printf("    \"mem_block_size_bytes\": %llu,\n", (unsigned long long) inv.mem_block_size_bytes);
            std::printf("    \"nodes\": %zu,\n", inv.nodes.size());
            std::printf("    \"pci_nb_count\": %zu\n  },\n", inv.f15_pci_nodes.size());
            std::printf("  \"virtual_os_heuristics\": {\n");
            std::printf("    \"thp_enabled\": \"%s\",\n", inv.thp_enabled.c_str());
            std::printf("    \"hpage_pmd_bytes\": %llu,\n", (unsigned long long) inv.hpage_pmd_bytes);
            std::printf("    \"numa_balancing\": %d\n  },\n", inv.numa_balancing);
            std::printf("  \"root_blocked_registers\": {\n");
            std::printf("    \"pagemap_pfn_visible\": %s,\n", inv.pagemap_pfn_visible ? "true" : "false");
            std::printf("    \"pci_f1x_f2x_readable\": %s,\n", inv.pci_f1x_f2x_readable ? "true" : "false");
            std::printf("    \"acpi_srat_readable\": %s, \"acpi_slit_readable\": %s, \"acpi_mcfg_readable\": %s,\n",
                        inv.acpi.srat_readable ? "true" : "false",
                        inv.acpi.slit_readable ? "true" : "false",
                        inv.acpi.mcfg_readable ? "true" : "false");
            std::printf("    \"edac_mc_present\": %s, \"edac_amd64_loaded\": %s,\n",
                        inv.edac_mc_present ? "true" : "false",
                        inv.edac_amd64_loaded ? "true" : "false");
            std::printf("    \"iomem_addrs_visible\": %s\n  }\n}\n", inv.iomem_addrs_visible ? "true" : "false");
        }
        return 0;
    }

    std::vector<int> target_nodes = opts.nodes;
    if (target_nodes.empty()) {
        for (const auto & n : inv.nodes) {
            if (!n.pus.empty()) target_nodes.push_back(n.node_id);
        }
    }

    const int effective_bit_hi = inv.pagemap_pfn_visible ? std::max(opts.bit_hi, 20) : std::min(opts.bit_hi, 20);
    const int n_bits = effective_bit_hi - opts.bit_lo + 1;
    const size_t alloc_bytes = std::max<size_t>(4ULL << 20, opts.alloc_mb * (1ULL << 20));

    std::vector<node_empirical_result> results;
    for (int nid : target_nodes) {
        const numa_node_inventory * ninv = nullptr;
        for (const auto & n : inv.nodes) {
            if (n.node_id == nid) { ninv = &n; break; }
        }
        if (!ninv || ninv->pus.empty()) continue;

        const int32_t pu = ninv->pus[0];
        ggml_topology_cpuset orig;
        const bool have_orig = ggml_topology_get_thread_cpuset(&orig);
        ggml_topology_bind_thread_pu(pu);

        node_empirical_result res;
        res.node_id = nid;
        res.cpu_pu  = pu;
        res.bit_lo  = opts.bit_lo;
        res.bit_hi  = effective_bit_hi;
        res.single_bit_min_2m.assign((size_t) n_bits, 0.0);
        res.single_bit_med_2m.assign((size_t) n_bits, 0.0);
        res.single_bit_min_4k.assign((size_t) n_bits, 0.0);
        res.pair_matrix_min_2m.assign((size_t) n_bits * (size_t) n_bits, 0.0);

        // Deterministic base offsets within first 2 MiB block (stride 64B, avoiding boundary wrap)
        std::vector<size_t> base_offs;
        uint64_t rng = 0xD1A35001ULL ^ (uint64_t) nid;
        const size_t block_mask = (2ULL << 20) - 64ULL;
        for (int s = 0; s < opts.base_samples; ++s) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            base_offs.push_back(((size_t) (rng >> 32) & block_mask) & ~63ULL);
        }

        // 1) 2 MiB THP / HugeTLB region
        if (opts.page_mode == 1 || opts.page_mode == 2) {
            detail::alloc_region reg2m;
            if (detail::alloc_probe_region(reg2m, alloc_bytes, nid, pu, true)) {
                res.backing_2m = reg2m.actual_backing;
                res.node_local_2m = (reg2m.numa_total_pages > 0 &&
                                     reg2m.numa_node_pages[nid] * 2 > reg2m.numa_total_pages);

                // Row-hit baseline: base vs base ^ (1<<6) or +64 within same 128B pair? Use +128?
                // Actually measure base vs (base + 64) when bit 6 == 0 so it stays in same 128B, plus min across offsets
                double hit_min_acc = 0.0, hit_med_acc = 0.0;
                for (size_t off : base_offs) {
                    const size_t off2 = (off & ~127ULL) | ((off & 64ULL) ^ 64ULL); // toggle bit 6 inside 128B
                    auto pt = detail::measure_pair_cycles(reg2m.base + off, reg2m.base + off2, opts.outer_iters, opts.inner_iters);
                    hit_min_acc += pt.min_cyc;
                    hit_med_acc += pt.med_cyc;
                }
                res.row_hit_min_cyc_2m = hit_min_acc / (double) base_offs.size();
                res.row_hit_med_cyc_2m = hit_med_acc / (double) base_offs.size();

                std::vector<double> all_latencies;
                for (int bi = 0; bi < n_bits; ++bi) {
                    const int b = opts.bit_lo + bi;
                    const size_t bit_mask = 1ULL << b;
                    std::vector<double> mins, meds;
                    for (size_t off : base_offs) {
                        auto pt = detail::measure_pair_cycles(reg2m.base + off, reg2m.base + (off ^ bit_mask),
                                                              opts.outer_iters, opts.inner_iters);
                        mins.push_back(pt.min_cyc);
                        meds.push_back(pt.med_cyc);
                    }
                    std::sort(mins.begin(), mins.end());
                    std::sort(meds.begin(), meds.end());
                    const double m_min = mins[mins.size() / 2];
                    const double m_med = meds[meds.size() / 2];
                    res.single_bit_min_2m[(size_t) bi] = m_min;
                    res.single_bit_med_2m[(size_t) bi] = m_med;
                    res.pair_matrix_min_2m[(size_t) bi * (size_t) n_bits + (size_t) bi] = m_min;
                    all_latencies.push_back(m_min);
                }

                for (int bi = 0; bi < n_bits; ++bi) {
                    for (int bj = bi + 1; bj < n_bits; ++bj) {
                        const size_t xmask = (1ULL << (opts.bit_lo + bi)) ^ (1ULL << (opts.bit_lo + bj));
                        std::vector<double> mins;
                        for (size_t off : base_offs) {
                            auto pt = detail::measure_pair_cycles(reg2m.base + off, reg2m.base + (off ^ xmask),
                                                                  opts.outer_iters, opts.inner_iters);
                            mins.push_back(pt.min_cyc);
                        }
                        std::sort(mins.begin(), mins.end());
                        const double m_min = mins[mins.size() / 2];
                        res.pair_matrix_min_2m[(size_t) bi * (size_t) n_bits + (size_t) bj] = m_min;
                        res.pair_matrix_min_2m[(size_t) bj * (size_t) n_bits + (size_t) bi] = m_min;
                        all_latencies.push_back(m_min);
                    }
                }

                res.conflict_threshold_cyc_2m = detail::compute_kmeans_threshold(all_latencies);
                for (double v : all_latencies) {
                    const int b = std::min(15, std::max(0, (int) (v / 25.0)));
                    res.hist_bins_2m[b]++;
                }
                for (int bi = 0; bi < n_bits; ++bi) {
                    if (res.single_bit_min_2m[(size_t) bi] >= res.conflict_threshold_cyc_2m) {
                        res.high_conflict_single_bits.push_back("A[" + std::to_string(opts.bit_lo + bi) + "]");
                    }
                }
                for (int bi = 0; bi < n_bits; ++bi) {
                    for (int bj = bi + 1; bj < n_bits; ++bj) {
                        const double v_pair = res.pair_matrix_min_2m[(size_t) bi * (size_t) n_bits + (size_t) bj];
                        const double v_i    = res.single_bit_min_2m[(size_t) bi];
                        const double v_j    = res.single_bit_min_2m[(size_t) bj];
                        // Classic DRAMA BankSwizzle signature: toggling bit i alone or bit j alone is LOW (bank changes),
                        // while toggling i^j together is HIGH (bank stays identical, row changes -> conflict!)
                        if (v_pair >= res.conflict_threshold_cyc_2m &&
                            v_i < res.conflict_threshold_cyc_2m &&
                            v_j < res.conflict_threshold_cyc_2m) {
                            char buf[64] = {};
                            std::snprintf(buf, sizeof(buf), "A[%d]^A[%d] (%.1f cyc vs %.1f/%.1f)",
                                          opts.bit_lo + bi, opts.bit_lo + bj, v_pair, v_i, v_j);
                            res.candidate_xor_pairs.push_back(buf);
                        }
                    }
                }

                // Direct AMD F15h channel-hash checks (compare toggling hash-preserving multi-bit XOR vs single bit)
                auto eval_mask = [&](size_t mask) -> double {
                    std::vector<double> mins;
                    for (size_t off : base_offs) {
                        auto pt = detail::measure_pair_cycles(reg2m.base + off, reg2m.base + (off ^ mask),
                                                              opts.outer_iters, opts.inner_iters);
                        mins.push_back(pt.min_cyc);
                    }
                    std::sort(mins.begin(), mins.end());
                    return mins[mins.size() / 2];
                };
                res.hyp_a6_diff_cyc    = eval_mask(1ULL << 6);
                res.hyp_a12_diff_cyc   = eval_mask(1ULL << 12);
                res.hyp_hash6_diff_cyc = eval_mask((1ULL << 6) ^ (1ULL << 16));
                res.hyp_hash9_diff_cyc = eval_mask((1ULL << 9) ^ (1ULL << 16));

                detail::free_probe_region(reg2m);
            }
        }

        // 2) 4 KiB page comparison
        if (opts.page_mode == 0 || opts.page_mode == 2) {
            detail::alloc_region reg4k;
            if (detail::alloc_probe_region(reg4k, alloc_bytes, nid, pu, false)) {
                res.backing_4k = reg4k.actual_backing;
                res.node_local_4k = (reg4k.numa_total_pages > 0 &&
                                     reg4k.numa_node_pages[nid] * 2 > reg4k.numa_total_pages);
                double hit_acc = 0.0;
                for (size_t off : base_offs) {
                    const size_t off2 = (off & ~127ULL) | ((off & 64ULL) ^ 64ULL);
                    auto pt = detail::measure_pair_cycles(reg4k.base + off, reg4k.base + off2, opts.outer_iters, opts.inner_iters);
                    hit_acc += pt.min_cyc;
                }
                res.row_hit_min_cyc_4k = hit_acc / (double) base_offs.size();
                for (int bi = 0; bi < n_bits; ++bi) {
                    const size_t bit_mask = 1ULL << (opts.bit_lo + bi);
                    std::vector<double> mins;
                    for (size_t off : base_offs) {
                        auto pt = detail::measure_pair_cycles(reg4k.base + off, reg4k.base + (off ^ bit_mask),
                                                              opts.outer_iters, opts.inner_iters);
                        mins.push_back(pt.min_cyc);
                    }
                    std::sort(mins.begin(), mins.end());
                    res.single_bit_min_4k[(size_t) bi] = mins[mins.size() / 2];
                }
                detail::free_probe_region(reg4k);
            }
        }

        if (have_orig) ggml_topology_bind_thread_cpuset(&orig);
        results.push_back(std::move(res));
    }

    if (opts.json) {
        std::printf("{\n  \"mode\": \"empirical_probe\",\n");
        std::printf("  \"pagemap_pfn_visible\": %s,\n", inv.pagemap_pfn_visible ? "true" : "false");
        std::printf("  \"pci_f1x_f2x_readable\": %s,\n", inv.pci_f1x_f2x_readable ? "true" : "false");
        std::printf("  \"tsc_ghz\": %.6f,\n", inv.tsc_ghz);
        std::printf("  \"node_results\": [\n");
        for (size_t idx = 0; idx < results.size(); ++idx) {
            const auto & r = results[idx];
            std::printf("    {\n");
            std::printf("      \"node_id\": %d, \"cpu_pu\": %d,\n", r.node_id, r.cpu_pu);
            std::printf("      \"backing_2m\": \"%s\", \"node_local_2m\": %s,\n", r.backing_2m.c_str(), r.node_local_2m ? "true" : "false");
            std::printf("      \"backing_4k\": \"%s\", \"node_local_4k\": %s,\n", r.backing_4k.c_str(), r.node_local_4k ? "true" : "false");
            std::printf("      \"conflict_threshold_cyc_2m\": %.2f,\n", r.conflict_threshold_cyc_2m);
            std::printf("      \"bit_lo\": %d, \"bit_hi\": %d,\n", r.bit_lo, r.bit_hi);
            std::printf("      \"single_bit_min_2m\": [");
            for (size_t i = 0; i < r.single_bit_min_2m.size(); ++i) {
                std::printf("%s%.2f", i ? ", " : "", r.single_bit_min_2m[i]);
            }
            std::printf("],\n      \"single_bit_min_4k\": [");
            for (size_t i = 0; i < r.single_bit_min_4k.size(); ++i) {
                std::printf("%s%.2f", i ? ", " : "", r.single_bit_min_4k[i]);
            }
            std::printf("],\n      \"candidate_xor_pairs\": [");
            for (size_t i = 0; i < r.candidate_xor_pairs.size(); ++i) {
                std::printf("%s\"%s\"", i ? ", " : "", r.candidate_xor_pairs[i].c_str());
            }
            std::printf("]\n    }%s\n", (idx + 1 < results.size()) ? "," : "");
        }
        std::printf("  ]\n}\n");
    } else {
        for (const auto & r : results) {
            std::printf("\n=== [TIER 4: TIMING-DERIVED HYPOTHESES] Node %d (pinned PU=%d, provenance=%s) ===\n",
                        r.node_id, r.cpu_pu,
                        inv.pagemap_pfn_visible ? "VERIFIED_PA" : "TIMING_HYPOTHESIS_OVER_THP_VA_EQ_PA[20:0]");
            std::printf("  OS Page State : 2M=%-10s (node_local=%s) | 4K=%-10s (node_local=%s) [note: 4K bits>=12 reflect OS non-contiguous PFNs]\n",
                        r.backing_2m.c_str(), r.node_local_2m ? "yes" : "no",
                        r.backing_4k.c_str(), r.node_local_4k ? "yes" : "no");
            std::printf("  K-means Conflict Threshold (2M): %.1f cyc | Row-hit baseline: 2M=%.1f 4K=%.1f cyc\n",
                        r.conflict_threshold_cyc_2m, r.row_hit_min_cyc_2m, r.row_hit_min_cyc_4k);
            std::printf("  2M Latency histogram (25-cyc bins): ");
            for (int b = 0; b < 16; ++b) {
                if (r.hist_bins_2m[b] > 0) {
                    std::printf("[%d-%s:%d] ", b * 25, (b == 15) ? "+" : std::to_string((b + 1) * 25 - 1).c_str(), r.hist_bins_2m[b]);
                }
            }
            std::printf("\n");
            std::printf("  Single-bit toggle latency (cycles):\n  bit : ");
            for (int b = r.bit_lo; b <= r.bit_hi; ++b) std::printf("%5d ", b);
            std::printf("\n  2M  : ");
            for (double v : r.single_bit_min_2m) std::printf("%5.0f ", v);
            std::printf("\n  4K  : ");
            for (double v : r.single_bit_min_4k) std::printf("%5.0f ", v);
            std::printf("\n  2M bit_i ^ bit_j Conflict Matrix (min cyc):\n     ");
            for (int b = r.bit_lo; b <= r.bit_hi; ++b) std::printf("%4d ", b);
            std::printf("\n");
            for (int i = 0; i < n_bits; ++i) {
                std::printf("  %2d:", r.bit_lo + i);
                for (int j = 0; j < n_bits; ++j) {
                    if (j < i) {
                        std::printf("   . ");
                    } else {
                        std::printf("%4.0f ", r.pair_matrix_min_2m[(size_t) i * (size_t) n_bits + (size_t) j]);
                    }
                }
                std::printf("\n");
            }
            std::printf("  High-conflict single bits (2M): ");
            for (size_t i = 0; i < r.high_conflict_single_bits.size(); ++i) {
                std::printf("%s%s", i ? ", " : "", r.high_conflict_single_bits[i].c_str());
            }
            if (r.high_conflict_single_bits.empty()) std::printf("(none)");
            std::printf("\n  Candidate BankSwizzle/Hash XOR pairs (2M): ");
            for (size_t i = 0; i < r.candidate_xor_pairs.size(); ++i) {
                std::printf("%s%s", i ? ", " : "", r.candidate_xor_pairs[i].c_str());
            }
            if (r.candidate_xor_pairs.empty()) std::printf("(none)");
            std::printf("\n  AMD F15h Channel-Interleave probes: A[6]=%.1f A[12]=%.1f A[6]^A[16]=%.1f A[9]^A[16]=%.1f cyc\n",
                        r.hyp_a6_diff_cyc, r.hyp_a12_diff_cyc, r.hyp_hash6_diff_cyc, r.hyp_hash9_diff_cyc);
        }
    }

    return 0;
}

#else

inline int run_dram_probe(const probe_opts &) {
    std::fprintf(stderr, "--dram-map / --dram-info is currently implemented for Linux hosts only.\n");
    return 1;
}

#endif

} // namespace dram_probe
