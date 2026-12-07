#pragma once

// Wukong CPU specialization boundary.
//
// This is deliberately NOT a second kernel framework.  It is a small policy +
// instrumentation shim on top of ggml's existing CPU_REPACK derived-weight
// buffer and type-trait dispatch:
//
//   * unset / GGML_WUKONG_CPU=auto       -> 4x4 Q8_0 CPU_REPACK on AVX2
//   * GGML_WUKONG_CPU=off|native         -> native GGUF layout, original kernel
//   * GGML_WUKONG_CPU=repack4x8|1|on     -> 4x8 kernel (experimental)
//   * GGML_WUKONG_CPU=repack4x4          -> explicit 4x4, including VNNI builds
//   * GGML_WUKONG_CPU=nasm4x4|nasm4x8    -> experimental NASM GEMV (ASM build only)
//
// CTO decision 2026-11-27: 4x4 is the default eligible AVX2 Q8_0 kernel.
// AVX-VNNI stays native unless 4x4/4x8 is explicitly forced; incompatible
// hardware and unsupported tensor layouts fall back to native ggml.
//
// GGML_WUKONG_CPU_STATS=1 makes the kernels maintain bounded call/row/block/ns
// counters and emit GGML_LOG_DEBUG summaries.  It is off by default because
// clock reads perturb the measurement they describe.

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum ggml_wukong_cpu_mode {
    GGML_WUKONG_CPU_MODE_OFF = 0,
    GGML_WUKONG_CPU_MODE_AUTO = 1,
    GGML_WUKONG_CPU_MODE_REPACK4X8 = 2,
    GGML_WUKONG_CPU_MODE_REPACK4X4 = 3,
    GGML_WUKONG_CPU_MODE_ASM4X4 = 4,
    GGML_WUKONG_CPU_MODE_ASM4X8 = 5,
    GGML_WUKONG_CPU_MODE_BDVER2_ASM4X4 = 6,
};

// Hot-path flag: 0 unless GGML_WUKONG_CPU_STATS is enabled.
extern int ggml_wukong_cpu_stats_enabled;

int ggml_wukong_cpu_mode(void);
int ggml_wukong_cpu_is_explicit(void);
int ggml_wukong_cpu_q8_0_forced(void);
int ggml_wukong_cpu_q8_0_4x4_forced(void);
int ggml_wukong_cpu_q8_0_asm_variant(void);
int ggml_wukong_cpu_q8_0_bdver2_asm_enabled(void);

// Returns 8, 4, or 0 (leave Q8_0 on the native GGUF layout).
int ggml_wukong_cpu_q8_0_blocklen(void);

// Human-readable identity of the selected Q8_0 kernel for logs.
const char * ggml_wukong_cpu_q8_0_kernel_name(int blocklen);

// Rate-limited selection/fallback note. Safe to call during model loading.
void ggml_wukong_cpu_q8_0_dispatch_note(const char * note, const char * kernel);

// Opt-in counters; is_gemm=0 for gemv, 1 for gemm.
void ggml_wukong_cpu_q8_0_stats(int is_gemm, int blocklen, int64_t rows, int64_t blocks, int64_t ns);

// Noise-aware multi-sample autotune statistics & comparison policy.
struct ggml_wukong_autotune_stats {
    double median_us;
    double mad_us;
    double rel_mad;
    int    samples;
};

void ggml_wukong_autotune_compute_stats(const double * samples_us, int count, struct ggml_wukong_autotune_stats * out);
int  ggml_wukong_autotune_candidate_wins(
    const struct ggml_wukong_autotune_stats * cand_gemv,
    const struct ggml_wukong_autotune_stats * cand_gemm,
    const struct ggml_wukong_autotune_stats * base_gemv,
    const struct ggml_wukong_autotune_stats * base_gemm,
    double gemv_weight,
    double gemm_rows,
    double repack_penalty_frac,
    double * out_cand_score,
    double * out_base_score,
    double * out_req_margin);

// Versioned persistent autotune cache (keyed by hardware/ISA/topology/compiler/layout/workload).
// Returns 1 on hit (setting *out_decision), 0 on miss/disabled.
int  ggml_wukong_autotune_build_key(const char * workload_key, char * out_buf, size_t out_size);
int  ggml_wukong_autotune_cache_lookup(const char * workload_key, int * out_decision);
void ggml_wukong_autotune_cache_store(const char * workload_key, int decision, double primary_us, double alt_us);

#if defined(GGML_WUKONG_ASM)
// Experimental NASM GEMV entry points. The caller must provide the same
// block_q8_0x4 CPU_REPACK layout as the C++ kernels.
void ggml_gemv_q8_0_4x4_asm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_gemv_q8_0_4x8_asm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
#endif

#if defined(GGML_WUKONG_BDVER2_ASM)
// Experimental Piledriver (bdver2) 128-bit XOP+FMA4+F16C GAS 4x4 kernels.
void ggml_gemv_q8_0_4x4_bdver2_asm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_gemm_q8_0_4x4_bdver2_asm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_gemv_q4_K_4x4_bdver2_asm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
#endif

#ifdef __cplusplus
}
#endif
