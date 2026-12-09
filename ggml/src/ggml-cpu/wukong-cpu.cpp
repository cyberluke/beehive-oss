#include "wukong-cpu.h"

#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "ggml-topology.h"

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>
#ifdef _WIN32
#    include <direct.h>
#else
#    include <sys/stat.h>
#endif

extern "C" int ggml_cpu_has_avx_vnni_int8(void);

namespace {

const char * feature_name() {
#if defined(__AVXVNNIINT8__)
    return "avxvnniint8";
#elif defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
    return "avxvnni";
#elif defined(__AVX2__) || defined(__AVX512F__)
    return "avx2";
#elif defined(__XOP__) && defined(__FMA4__)
    return "bdver2_xop_fma4";
#elif defined(__AVX__) && defined(__FMA__) && defined(__F16C__)
    return "avx_fma_f16c";
#else
    return "generic";
#endif
}

int parse_mode() {
    const char * env = std::getenv("GGML_WUKONG_CPU");
    if (env == nullptr || env[0] == '\0') {
        return GGML_WUKONG_CPU_MODE_REPACK4X4;
    }
    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "native") == 0) {
        return GGML_WUKONG_CPU_MODE_OFF;
    }
    if (std::strcmp(env, "repack4x4") == 0 || std::strcmp(env, "q8_4x4") == 0) {
        return GGML_WUKONG_CPU_MODE_REPACK4X4;
    }
    if (std::strcmp(env, "bdver2_asm4x4") == 0 || std::strcmp(env, "bdver2_asm") == 0) {
        return GGML_WUKONG_CPU_MODE_BDVER2_ASM4X4;
    }
    if (std::strcmp(env, "nasm4x4") == 0 || std::strcmp(env, "asm4x4") == 0) {
        return GGML_WUKONG_CPU_MODE_ASM4X4;
    }
    if (std::strcmp(env, "nasm4x8") == 0 || std::strcmp(env, "asm4x8") == 0) {
        return GGML_WUKONG_CPU_MODE_ASM4X8;
    }
    if (std::strcmp(env, "auto") == 0) {
        return GGML_WUKONG_CPU_MODE_REPACK4X4;
    }
    if (std::strcmp(env, "1") == 0 || std::strcmp(env, "on") == 0 ||
        std::strcmp(env, "repack4x8") == 0 || std::strcmp(env, "q8_4x8") == 0) {
        return GGML_WUKONG_CPU_MODE_REPACK4X8;
    }
    GGML_LOG_WARN("wukong-cpu: unknown GGML_WUKONG_CPU='%s', using native\n", env);
    return GGML_WUKONG_CPU_MODE_OFF;
}

bool parse_stats() {
    const char * env = std::getenv("GGML_WUKONG_CPU_STATS");
    return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
}

struct q8_stats {
    std::atomic<uint64_t> calls{0};
    std::atomic<uint64_t> rows{0};
    std::atomic<uint64_t> blocks{0};
    std::atomic<uint64_t> ns{0};
};

q8_stats g_q8_stats[2][2]; // [is_gemm][blocklen == 8]

} // namespace

extern "C" {

int ggml_wukong_cpu_stats_enabled = parse_stats() ? 1 : 0;

int ggml_wukong_cpu_mode(void) {
    static const int mode = parse_mode();
    return mode;
}

int ggml_wukong_cpu_is_explicit(void) {
    static const int explicit_env = []() {
        const char * env = std::getenv("GGML_WUKONG_CPU");
        return env != nullptr && env[0] != '\0';
    }();
    return explicit_env;
}

int ggml_wukong_cpu_q8_0_forced(void) {
    static const int forced = []() {
        const char * env = std::getenv("GGML_WUKONG_CPU");
        return env != nullptr && (std::strcmp(env, "1") == 0 || std::strcmp(env, "on") == 0 ||
            std::strcmp(env, "repack4x8") == 0 || std::strcmp(env, "q8_4x8") == 0);
    }();
    return forced;
}

int ggml_wukong_cpu_q8_0_4x4_forced(void) {
    static const int forced = []() {
        const char * env = std::getenv("GGML_WUKONG_CPU");
        return env != nullptr && (std::strcmp(env, "repack4x4") == 0 || std::strcmp(env, "q8_4x4") == 0);
    }();
    return forced;
}

int ggml_wukong_cpu_q8_0_asm_variant(void) {
#ifdef GGML_WUKONG_ASM
    if (ggml_cpu_has_avx_vnni()) {
        return 0;
    }
    switch (ggml_wukong_cpu_mode()) {
        case GGML_WUKONG_CPU_MODE_ASM4X4:
            return 4;
        case GGML_WUKONG_CPU_MODE_ASM4X8:
            return 8;
        default:
            return 0;
    }
#else
    return 0;
#endif
}

int ggml_wukong_cpu_q8_0_bdver2_asm_enabled(void) {
#ifdef GGML_WUKONG_BDVER2_ASM
    const int mode = ggml_wukong_cpu_mode();
    if (mode != GGML_WUKONG_CPU_MODE_BDVER2_ASM4X4 && mode != GGML_WUKONG_CPU_MODE_ASM4X4) {
        return 0;
    }
    const ggml_topology_isa_caps & isa = ggml_topology_get_isa_caps();
    return (!isa.avx2 && isa.xop && isa.fma4 && isa.f16c) ? 1 : 0;
#else
    return 0;
#endif
}

int ggml_wukong_cpu_q8_0_blocklen(void) {
    switch (ggml_wukong_cpu_mode()) {
        case GGML_WUKONG_CPU_MODE_OFF:
            return 0;
        case GGML_WUKONG_CPU_MODE_REPACK4X4:
            return 4;
        case GGML_WUKONG_CPU_MODE_AUTO:
        default:
            return ggml_cpu_has_avx_vnni_int8() ? 8 : 4;
        case GGML_WUKONG_CPU_MODE_REPACK4X8:
            return 8;
        case GGML_WUKONG_CPU_MODE_BDVER2_ASM4X4:
            return ggml_wukong_cpu_q8_0_bdver2_asm_enabled() ? 4 : 0;
        case GGML_WUKONG_CPU_MODE_ASM4X4:
            if (ggml_wukong_cpu_q8_0_bdver2_asm_enabled()) {
                return 4;
            }
            return ggml_wukong_cpu_q8_0_asm_variant() == 4 ? 4 : 0;
        case GGML_WUKONG_CPU_MODE_ASM4X8:
            return ggml_wukong_cpu_q8_0_asm_variant() == 8 ? 8 : 0;
    }
}

const char * ggml_wukong_cpu_q8_0_kernel_name(int blocklen) {
    static thread_local char name[64];
    if (blocklen == 4 && ggml_wukong_cpu_q8_0_bdver2_asm_enabled()) {
        std::snprintf(name, sizeof(name), "q8_0_4x4_bdver2_asm_%s", feature_name());
    } else if (ggml_wukong_cpu_q8_0_asm_variant() == blocklen) {
        std::snprintf(name, sizeof(name), "q8_0_%dx%d_asm_%s", 4, blocklen, feature_name());
    } else {
        std::snprintf(name, sizeof(name), "q8_0_%dx%d_%s", 4, blocklen, feature_name());
    }
    return name;
}

void ggml_wukong_cpu_q8_0_dispatch_note(const char * note, const char * kernel) {
    static bool logged = false;
    if (logged) {
        return;
    }
    logged = true;

    GGML_LOG_INFO("wukong-cpu: %s | kernel=%s avx=%d avx2=%d fma=%d fma4=%d f16c=%d xop=%d avx_vnni=%d avxvnniint8=%d avx512=%d stats=%d\n",
                  note != nullptr ? note : "q8_0 dispatch",
                  kernel != nullptr ? kernel : "native-gguf",
                  ggml_cpu_has_avx(), ggml_cpu_has_avx2(), ggml_cpu_has_fma(),
                  ggml_cpu_has_fma4(), ggml_cpu_has_f16c(), ggml_cpu_has_xop(),
                  ggml_cpu_has_avx_vnni(), ggml_cpu_has_avx_vnni_int8(), ggml_cpu_has_avx512(),
                  ggml_wukong_cpu_stats_enabled);
}

void ggml_wukong_cpu_q8_0_stats(int is_gemm, int blocklen, int64_t rows, int64_t blocks, int64_t ns) {
    if (!ggml_wukong_cpu_stats_enabled) {
        return;
    }
    const int gi = is_gemm != 0 ? 1 : 0;
    const int bi = blocklen == 8 ? 1 : 0;
    q8_stats & st = g_q8_stats[gi][bi];

    const uint64_t calls = st.calls.fetch_add(1, std::memory_order_relaxed) + 1;
    st.rows.fetch_add((uint64_t) (rows > 0 ? rows : 0), std::memory_order_relaxed);
    st.blocks.fetch_add((uint64_t) (blocks > 0 ? blocks : 0), std::memory_order_relaxed);
    st.ns.fetch_add((uint64_t) (ns > 0 ? ns : 0), std::memory_order_relaxed);

    // Bounded output: one line per 65k calls, only at debug level.
    if ((calls & 0xFFFFu) == 0) {
        const uint64_t total_rows = st.rows.load(std::memory_order_relaxed);
        const uint64_t total_ns = st.ns.load(std::memory_order_relaxed);
        const double avg_us = calls != 0 ? (double) total_ns / 1000.0 / (double) calls : 0.0;
        GGML_LOG_DEBUG("wukong-cpu: %s %s calls=%llu rows=%llu blocks/row=%.1f avg_us=%.3f\n",
                       is_gemm != 0 ? "gemm" : "gemv",
                       ggml_wukong_cpu_q8_0_kernel_name(blocklen),
                       (unsigned long long) calls,
                       (unsigned long long) total_rows,
                       total_rows != 0 ? (double) st.blocks.load(std::memory_order_relaxed) / (double) total_rows : 0.0,
                       avg_us);
    }
}

} // extern "C"

namespace {

bool autotune_cache_enabled() {
    const char * env = std::getenv("BEEHIVE_AUTOTUNE_CACHE");
    return !(env && (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0));
}

std::string autotune_cache_path() {
    const char * env = std::getenv("BEEHIVE_AUTOTUNE_CACHE");
    if (env && env[0] != '\0' && std::strcmp(env, "1") != 0 && std::strcmp(env, "on") != 0) {
        return std::string(env);
    }
#ifdef _WIN32
    const char * base = std::getenv("LOCALAPPDATA");
    if (!base || !base[0]) base = std::getenv("TEMP");
    if (!base || !base[0]) return "";
    std::string dir = std::string(base) + "\\beehive";
    _mkdir(dir.c_str());
    return dir + "\\wukong-autotune-v1.cache";
#else
    const char * xdg = std::getenv("XDG_CACHE_HOME");
    std::string dir;
    if (xdg && xdg[0] != '\0') {
        dir = std::string(xdg) + "/beehive";
    } else {
        const char * home = std::getenv("HOME");
        if (!home || !home[0]) return "";
        dir = std::string(home) + "/.cache/beehive";
        mkdir((std::string(home) + "/.cache").c_str(), 0755);
    }
    mkdir(dir.c_str(), 0755);
    return dir + "/wukong-autotune-v1.cache";
#endif
}

uint32_t fnv1a_32(const char * s) {
    uint32_t h = 2166136261u;
    if (!s) return h;
    for (const unsigned char * p = (const unsigned char *) s; *p; ++p) {
        h ^= (uint32_t) (*p);
        h *= 16777619u;
    }
    return h;
}

uint32_t layout_policy_signature() {
    const char * phys = std::getenv("BEEHIVE_PHYS_LAYOUT");
    const char * dst  = std::getenv("BEEHIVE_DENSE_SUPERTILE");
    const char * wcpu = std::getenv("GGML_WUKONG_CPU");
    uint32_t h = 2166136261u;
    auto mix = [&](const char * v) {
        h ^= fnv1a_32(v ? v : "default");
        h *= 16777619u;
    };
    mix(phys);
    mix(dst);
    mix(wcpu);
    // Layout ABI epoch for P0-D.3 noise-aware GEMV+GEMM autotune policy
    h ^= 0x50304433u;
    return h;
}

std::string autotune_build_prefix(const char * workload_key) {
    const ggml_topology_snapshot * snap = ggml_topology_get_snapshot();
    uint32_t isa_mask = 0;
    uint32_t cpu_sig = 0;
    int n_numa = 1, n_cus = 1, n_cores = 1;
    const char * microarch = "unknown";
    if (snap) {
        microarch = snap->microarch[0] ? snap->microarch : "unknown";
        n_numa  = snap->n_numa_nodes;
        n_cus   = snap->n_cus;
        n_cores = snap->n_physical_cores;
        cpu_sig = ((snap->isa.family & 0xFFFu) << 12) |
                  ((snap->isa.model  & 0xFFu)  << 4)  |
                  (snap->isa.stepping & 0xFu);
        isa_mask =
            (snap->isa.sse4a   ? (1u << 0) : 0) |
            (snap->isa.avx     ? (1u << 1) : 0) |
            (snap->isa.avx2    ? (1u << 2) : 0) |
            (snap->isa.fma     ? (1u << 3) : 0) |
            (snap->isa.fma4    ? (1u << 4) : 0) |
            (snap->isa.xop     ? (1u << 5) : 0) |
            (snap->isa.f16c    ? (1u << 6) : 0) |
            (snap->isa.avx512f ? (1u << 7) : 0) |
            (snap->isa.avx_vnni? (1u << 8) : 0) |
            (ggml_cpu_has_avx_vnni_int8() ? (1u << 9) : 0);
    }
    char comp[96];
#if defined(_MSC_VER)
    std::snprintf(comp, sizeof(comp), "msvc_%d", (int)_MSC_VER);
#elif defined(__clang__)
#ifdef __VERSION__
    std::snprintf(comp, sizeof(comp), "clang_%d.%d.%d_%08x",
                  __clang_major__, __clang_minor__, __clang_patchlevel__, fnv1a_32(__VERSION__));
#else
    std::snprintf(comp, sizeof(comp), "clang_%d.%d.%d",
                  __clang_major__, __clang_minor__, __clang_patchlevel__);
#endif
#elif defined(__GNUC__)
#ifdef __VERSION__
    std::snprintf(comp, sizeof(comp), "gcc_%d.%d.%d_%08x",
                  __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__, fnv1a_32(__VERSION__));
#else
    std::snprintf(comp, sizeof(comp), "gcc_%d.%d.%d",
                  __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__);
#endif
#else
    std::snprintf(comp, sizeof(comp), "other");
#endif
    char buf[512];
    std::snprintf(buf, sizeof(buf), "WUKONG_AUTOTUNE_V3|%s|%s|%s|hw=%x|isa=%x|lay=%08x|n=%d|cu=%d|c=%d|%s",
                  feature_name(), comp, microarch, cpu_sig, isa_mask, layout_policy_signature(),
                  n_numa, n_cus, n_cores, workload_key ? workload_key : "");
    return std::string(buf);
}

std::mutex g_autotune_cache_mu;

} // namespace

extern "C" {

void ggml_wukong_autotune_compute_stats(const double * samples_us, int count, struct ggml_wukong_autotune_stats * out) {
    if (!out) return;
    out->median_us = 0.0;
    out->mad_us    = 0.0;
    out->rel_mad   = 0.0;
    out->samples   = 0;
    if (!samples_us || count <= 0) return;

    std::vector<double> vals;
    vals.reserve((size_t) count);
    for (int i = 0; i < count; ++i) {
        if (std::isfinite(samples_us[i]) && samples_us[i] > 0.0) {
            vals.push_back(samples_us[i]);
        }
    }
    if (vals.empty()) return;

    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    const double med = (n & 1u) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);

    std::vector<double> devs(n);
    for (size_t i = 0; i < n; ++i) {
        devs[i] = std::fabs(vals[i] - med);
    }
    std::sort(devs.begin(), devs.end());
    const double mad = (n & 1u) ? devs[n / 2] : 0.5 * (devs[n / 2 - 1] + devs[n / 2]);

    out->median_us = med;
    out->mad_us    = mad;
    out->rel_mad   = (med > 1e-9) ? (mad / med) : 0.0;
    out->samples   = (int) n;
}

int ggml_wukong_autotune_candidate_wins(
    const struct ggml_wukong_autotune_stats * cand_gemv,
    const struct ggml_wukong_autotune_stats * cand_gemm,
    const struct ggml_wukong_autotune_stats * base_gemv,
    const struct ggml_wukong_autotune_stats * base_gemm,
    double gemv_weight,
    double gemm_rows,
    double repack_penalty_frac,
    double * out_cand_score,
    double * out_base_score,
    double * out_req_margin) {
    if (!cand_gemv || !base_gemv || cand_gemv->median_us <= 0.0 || base_gemv->median_us <= 0.0) {
        return 0;
    }
    const bool have_gemm = (cand_gemm && base_gemm &&
                            cand_gemm->median_us > 0.0 && base_gemm->median_us > 0.0 &&
                            gemm_rows > 0.0);
    const double wg = have_gemm ? std::clamp(gemv_weight, 0.0, 1.0) : 1.0;
    const double wm = 1.0 - wg;
    const double cg_per_tok = have_gemm ? (cand_gemm->median_us / gemm_rows) : cand_gemv->median_us;
    const double bg_per_tok = have_gemm ? (base_gemm->median_us / gemm_rows) : base_gemv->median_us;

    const double cand_score = wg * cand_gemv->median_us + wm * cg_per_tok;
    const double base_score = wg * base_gemv->median_us + wm * bg_per_tok;

    // Combined noise estimate: RMS of relative MAD across measured baselines and candidates.
    double noise_sq = cand_gemv->rel_mad * cand_gemv->rel_mad + base_gemv->rel_mad * base_gemv->rel_mad;
    if (have_gemm) {
        noise_sq += cand_gemm->rel_mad * cand_gemm->rel_mad + base_gemm->rel_mad * base_gemm->rel_mad;
        noise_sq *= 0.5;
    }
    const double combined_noise = std::sqrt(noise_sq);
    // Credible win floor (4.0%) + repack amortization + 1.5x noise floor, clamped to 8.5%.
    const double req_margin = std::clamp(0.040 + std::max(0.0, repack_penalty_frac) + 1.5 * combined_noise, 0.040, 0.085);

    if (out_cand_score) *out_cand_score = cand_score;
    if (out_base_score) *out_base_score = base_score;
    if (out_req_margin) *out_req_margin = req_margin;

    return (cand_score * (1.0 + req_margin) < base_score) ? 1 : 0;
}

int ggml_wukong_autotune_build_key(const char * workload_key, char * out_buf, size_t out_size) {
    if (!out_buf || out_size == 0) return 0;
    const std::string key = autotune_build_prefix(workload_key);
    if (key.size() + 1 > out_size) {
        std::memcpy(out_buf, key.data(), out_size - 1);
        out_buf[out_size - 1] = '\0';
        return 0;
    }
    std::memcpy(out_buf, key.data(), key.size() + 1);
    return 1;
}

int ggml_wukong_autotune_cache_lookup(const char * workload_key, int * out_decision) {
    if (!autotune_cache_enabled() || !workload_key || !out_decision) {
        return 0;
    }
    const std::string path = autotune_cache_path();
    if (path.empty()) return 0;

    std::lock_guard<std::mutex> lock(g_autotune_cache_mu);
    std::ifstream ifs(path);
    if (!ifs.is_open()) return 0;

    const std::string prefix = autotune_build_prefix(workload_key) + "|";
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.compare(0, prefix.size(), prefix) == 0) {
            int dec = 0;
            if (std::sscanf(line.c_str() + prefix.size(), "%d", &dec) == 1) {
                *out_decision = dec;
                return 1;
            }
        }
    }
    return 0;
}

void ggml_wukong_autotune_cache_store(const char * workload_key, int decision, double primary_us, double alt_us) {
    if (!autotune_cache_enabled() || !workload_key) {
        return;
    }
    const std::string path = autotune_cache_path();
    if (path.empty()) return;

    std::lock_guard<std::mutex> lock(g_autotune_cache_mu);
    const std::string prefix = autotune_build_prefix(workload_key) + "|";
    std::vector<std::string> lines;
    {
        std::ifstream ifs(path);
        std::string line;
        while (ifs.is_open() && std::getline(ifs, line)) {
            if (!line.empty() && line.compare(0, prefix.size(), prefix) != 0) {
                lines.push_back(line);
            }
        }
    }
    char rec[640];
    std::snprintf(rec, sizeof(rec), "%s%d|%.3f|%.3f", prefix.c_str(), decision, primary_us, alt_us);
    lines.push_back(rec);

    std::ofstream ofs(path, std::ios::trunc);
    if (ofs.is_open()) {
        for (const auto & l : lines) {
            ofs << l << '\n';
        }
    }
}

} // extern "C"
