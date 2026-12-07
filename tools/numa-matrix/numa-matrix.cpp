#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"
#include "ggml-topology.h"
#include "llama-kvarn.h"
#include "dram-probe.h"
#include "wukong-ternary.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#    include <sched.h>
#    include <sys/mman.h>
#    include <sys/syscall.h>
#    include <time.h>
#    include <unistd.h>
#elif defined(_WIN32)
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include <intrin.h>
#    include <windows.h>
#endif

#if (defined(__x86_64__) || defined(_M_AMD64)) && (defined(__GNUC__) || defined(__clang__))
#    if !defined(_WIN32)
#        include <cpuid.h>
#    endif
#    include <x86intrin.h>
#endif

namespace {

inline uint64_t now_ns() {
#if defined(__linux__) && defined(CLOCK_MONOTONIC_RAW)
    struct timespec ts {};
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ULL + (uint64_t) ts.tv_nsec;
#else
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}

inline uint64_t read_rdtscp() {
#if defined(__x86_64__) || defined(_M_AMD64)
    unsigned int aux = 0;
    return __rdtscp(&aux);
#else
    return now_ns();
#endif
}

inline double calibrate_tsc_ghz() {
#if defined(__x86_64__) || defined(_M_AMD64)
    // Warmup + 20ms calibration window against monotonic raw wall-clock
    volatile uint64_t sink = read_rdtscp();
    (void) sink;
    const uint64_t t0 = now_ns();
    const uint64_t c0 = read_rdtscp();
    while ((now_ns() - t0) < 20000000ULL) {
        std::this_thread::yield();
    }
    const uint64_t c1 = read_rdtscp();
    const uint64_t t1 = now_ns();
    const double dt = (double) (t1 - t0);
    return (dt > 0.0) ? ((double) (c1 - c0) / dt) : 0.0;
#else
    return 1.0;
#endif
}

struct bench_stats {
    double median = 0.0;
    double iqr    = 0.0;
    double mad    = 0.0;
    double min    = 0.0;
    double max    = 0.0;
    double mean   = 0.0;
    std::vector<double> raw;
};

bench_stats compute_stats(const std::vector<double> & vals) {
    bench_stats st;
    st.raw = vals;
    if (vals.empty()) {
        return st;
    }
    std::vector<double> s = vals;
    std::sort(s.begin(), s.end());
    const size_t n = s.size();
    auto pct = [&](double p) -> double {
        if (n == 1) return s[0];
        const double idx = p * (double) (n - 1);
        const size_t lo = (size_t) idx;
        const size_t hi = std::min(lo + 1, n - 1);
        const double frac = idx - (double) lo;
        return s[lo] * (1.0 - frac) + s[hi] * frac;
    };
    st.median = pct(0.50);
    st.iqr    = pct(0.75) - pct(0.25);
    st.min    = s.front();
    st.max    = s.back();
    double sum = 0.0;
    for (double v : s) sum += v;
    st.mean = sum / (double) n;
    std::vector<double> devs(n);
    for (size_t i = 0; i < n; ++i) devs[i] = std::abs(s[i] - st.median);
    std::sort(devs.begin(), devs.end());
    st.mad = (n % 2 == 1) ? devs[n / 2] : 0.5 * (devs[n / 2 - 1] + devs[n / 2]);
    return st;
}

struct node_group {
    int32_t node_id;
    std::vector<int32_t> pus_1_per_cu;
    std::vector<int32_t> pus_all;
};

std::vector<node_group> collect_nodes(const ggml_topology_snapshot * snap) {
    std::vector<node_group> out;
    for (int i = 0; i < snap->n_pus; ++i) {
        const auto & p = snap->pus[i];
        if (!p.allowed || !p.inherited) continue;
        int idx = -1;
        for (size_t k = 0; k < out.size(); ++k) {
            if (out[k].node_id == p.numa_node_id) { idx = (int)k; break; }
        }
        if (idx < 0) {
            idx = (int)out.size();
            out.push_back({ p.numa_node_id, {}, {} });
        }
        out[idx].pus_all.push_back(p.os_index);
    }
    if (snap->n_cus > 0) {
        for (int c = 0; c < snap->n_cus; ++c) {
            const auto & cu = snap->cus[c];
            if (!cu.accessible || cu.n_pus <= 0) continue;
            const int32_t pu_os = snap->pus[cu.pu_indices[0]].os_index;
            for (auto & ng : out) {
                if (ng.node_id == cu.numa_node_id) {
                    ng.pus_1_per_cu.push_back(pu_os);
                }
            }
        }
    } else {
        for (auto & ng : out) ng.pus_1_per_cu = ng.pus_all;
    }
    std::sort(out.begin(), out.end(), [](const auto & a, const auto & b) { return a.node_id < b.node_id; });
    return out;
}

void * alloc_on_node(size_t bytes, int32_t node_id, int32_t touch_pu) {
#if defined(_WIN32)
    void * p = VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
    void * p = nullptr;
    if (posix_memalign(&p, 4096, bytes) != 0) p = nullptr;
#endif
    if (!p) return nullptr;
    if (node_id >= 0) {
        ggml_topology_bind_memory_to_node(p, bytes, node_id);
    }
    ggml_topology_cpuset orig;
    const bool have_orig = ggml_topology_get_thread_cpuset(&orig);
    if (touch_pu >= 0) ggml_topology_bind_thread_pu(touch_pu);
    std::memset(p, 0x5A, bytes);
    if (have_orig) ggml_topology_bind_thread_cpuset(&orig);
    return p;
}

void free_buf(void * p) {
    if (!p) return;
#if defined(_WIN32)
    VirtualFree(p, 0, MEM_RELEASE);
#else
    std::free(p);
#endif
}

double bench_stream_workers(
        const std::vector<int32_t> & worker_pus,
        const std::vector<void *> & bufs,
        size_t bytes_per_worker,
        size_t stride_bytes,
        int passes) {
    const int n = (int) worker_pus.size();
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<std::thread> ths;
    std::vector<uint64_t> sink(n, 0);
    ths.reserve(n);

    for (int i = 0; i < n; ++i) {
        ths.emplace_back([&, i]() {
            ggml_topology_bind_thread_pu(worker_pus[i]);
            const uint8_t * ptr = (const uint8_t *) bufs[i];
            const size_t step = std::max<size_t>(stride_bytes, 64);
            // Warmup 1 pass
            uint64_t s = 0;
            for (size_t off = 0; off < bytes_per_worker; off += step) {
                const uint64_t * q = (const uint64_t *)(ptr + off);
                if (step == 64) {
                    s += q[0] + q[1] + q[2] + q[3] + q[4] + q[5] + q[6] + q[7];
                } else {
                    s += q[0];
                }
            }
            ready.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            for (int r = 0; r < passes; ++r) {
                for (size_t off = 0; off < bytes_per_worker; off += step) {
                    const uint64_t * q = (const uint64_t *)(ptr + off);
                    if (step == 64) {
                        s += q[0] + q[1] + q[2] + q[3] + q[4] + q[5] + q[6] + q[7];
                    } else {
                        s += q[0];
                    }
                }
            }
            sink[i] = s;
        });
    }
    while (ready.load(std::memory_order_acquire) < n) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    const uint64_t t0 = now_ns();
    go.store(true, std::memory_order_release);
    for (auto & t : ths) t.join();
    const uint64_t t1 = now_ns();
    const double sec = (double)(t1 - t0) * 1e-9;
    const size_t bytes_read_per_pass = (stride_bytes == 64) ? bytes_per_worker : (bytes_per_worker / stride_bytes) * 64;
    const double gib = (double) n * (double) bytes_read_per_pass * (double) passes / (1024.0 * 1024.0 * 1024.0);
    return gib / sec;
}

double bench_pointer_chase_ns(int32_t worker_pu, int32_t mem_node, int32_t touch_pu) {
    const size_t bytes = 64ULL << 20; // 64 MiB > L3
    const size_t stride = 64;
    const size_t count = bytes / stride;
    uint64_t * buf = (uint64_t *) alloc_on_node(bytes, mem_node, touch_pu);
    if (!buf) return -1.0;

    // Sattolo / simple strided prime permutation so every cacheline is visited once without L1/L2 reuse
    std::vector<uint32_t> perm(count);
    for (size_t i = 0; i < count; ++i) perm[i] = (uint32_t) i;
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    for (size_t i = count - 1; i > 0; --i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        size_t j = (size_t)((rng >> 32) % i);
        std::swap(perm[i], perm[j]);
    }
    for (size_t i = 0; i + 1 < count; ++i) {
        buf[(size_t) perm[i] * (stride / 8)] = (uint64_t) perm[i + 1] * (stride / 8);
    }
    buf[(size_t) perm[count - 1] * (stride / 8)] = (uint64_t) perm[0] * (stride / 8);

    ggml_topology_cpuset orig;
    const bool have_orig = ggml_topology_get_thread_cpuset(&orig);
    ggml_topology_bind_thread_pu(worker_pu);

    uint64_t idx = 0;
    const size_t steps = 2000000;
    for (size_t i = 0; i < 10000; ++i) idx = buf[idx];
    const uint64_t t0 = now_ns();
    for (size_t i = 0; i < steps; ++i) {
        idx = buf[idx];
    }
    const uint64_t t1 = now_ns();
    volatile uint64_t sink = idx;
    (void) sink;

    if (have_orig) ggml_topology_bind_thread_cpuset(&orig);
    free_buf(buf);
    return (double)(t1 - t0) / (double) steps;
}

#if (defined(__x86_64__) || defined(_M_AMD64)) && (defined(__GNUC__) || defined(__clang__))
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx,fma,fma4,xop,f16c,ssse3"))), apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("avx,fma,fma4,xop,f16c,ssse3")
#endif
static void run_piledriver_simd_and_prefetch_lab(const std::vector<node_group> & nodes) {
    const auto * snap = ggml_topology_get_snapshot();
    if (!snap || !snap->isa.xop || !snap->isa.avx || !snap->isa.fma) {
        std::printf("Skipping Piledriver XOP lab (CPU lacks XOP/AVX/FMA).\n");
        return;
    }
    std::printf("\n=== 4. Forgotten Piledriver SIMD Microbenchmarks (ns/iter, 1 vs 2 sibling cores/CU) ===\n");
    const int32_t cu0_p0 = nodes[0].pus_1_per_cu[0];
    const int32_t cu0_p1 = (nodes[0].pus_all.size() >= 2) ? nodes[0].pus_all[1] : cu0_p0;
    const int iters = 2000000;

    auto run_on_cu = [&](const char * name, int n_sib, auto && fn) {
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::vector<std::thread> ths;
        std::vector<double> ns_vec(n_sib, 0.0);
        for (int t = 0; t < n_sib; ++t) {
            ths.emplace_back([&, t]() {
                ggml_topology_bind_thread_pu(t == 0 ? cu0_p0 : cu0_p1);
                ready.fetch_add(1, std::memory_order_release);
                while (!go.load(std::memory_order_acquire)) {}
                const uint64_t t0 = now_ns();
                fn(iters);
                const uint64_t t1 = now_ns();
                ns_vec[t] = (double)(t1 - t0) / (double) iters;
            });
        }
        while (ready.load(std::memory_order_acquire) < n_sib) {}
        go.store(true, std::memory_order_release);
        for (auto & th : ths) th.join();
        std::printf("  %-36s (%d/CU) -> %.3f ns/iter\n", name, n_sib, ns_vec[0]);
    };

    auto bench_pair = [&](const char * name, auto && fn) {
        run_on_cu(name, 1, fn);
        if (cu0_p1 != cu0_p0) run_on_cu(name, 2, fn);
    };

    volatile uint64_t sink = 0;
    bench_pair("VPPERM (_mm_perm_epi8) 4-chain", [&](int n) {
        __m128i a = _mm_set1_epi8(0x13), b = _mm_set1_epi8(0x57), c = _mm_set1_epi8(0x05);
        for (int i = 0; i < n; ++i) {
            a = _mm_perm_epi8(a, b, c);
            b = _mm_perm_epi8(b, a, c);
        }
        sink ^= (uint64_t) _mm_cvtsi128_si64(a);
    });
    bench_pair("VPSHUFB (_mm_shuffle_epi8) 4-chain", [&](int n) {
        __m128i a = _mm_set1_epi8(0x13), b = _mm_set1_epi8(0x57), c = _mm_set1_epi8(0x05);
        for (int i = 0; i < n; ++i) {
            a = _mm_shuffle_epi8(a, c);
            b = _mm_shuffle_epi8(b, a);
        }
        sink ^= (uint64_t) _mm_cvtsi128_si64(b);
    });
    bench_pair("VPCMOV (_mm_cmov_si128) blend", [&](int n) {
        __m128i a = _mm_set1_epi8(0x3A), b = _mm_set1_epi8(0x55), m = _mm_set1_epi8(0x0F);
        for (int i = 0; i < n; ++i) {
            a = _mm_cmov_si128(a, b, m);
            b = _mm_cmov_si128(b, a, m);
        }
        sink ^= (uint64_t) _mm_cvtsi128_si64(a);
    });
    bench_pair("PAND+PANDN+POR blend", [&](int n) {
        __m128i a = _mm_set1_epi8(0x3A), b = _mm_set1_epi8(0x55), m = _mm_set1_epi8(0x0F);
        for (int i = 0; i < n; ++i) {
            a = _mm_or_si128(_mm_and_si128(a, m), _mm_andnot_si128(m, b));
            b = _mm_or_si128(_mm_and_si128(b, m), _mm_andnot_si128(m, a));
        }
        sink ^= (uint64_t) _mm_cvtsi128_si64(a);
    });
    bench_pair("VPSHLB (_mm_shl_epi8) + VPROTB", [&](int n) {
        __m128i a = _mm_set1_epi8(0x3A), sh = _mm_set1_epi8(2);
        for (int i = 0; i < n; ++i) {
            a = _mm_shl_epi8(a, sh);
            a = _mm_roti_epi8(a, 4);
        }
        sink ^= (uint64_t) _mm_cvtsi128_si64(a);
    });
    bench_pair("VPMADCSWD (_mm_maddd_epi16) acc", [&](int n) {
        __m128i a = _mm_set1_epi16(3), b = _mm_set1_epi16(5), acc = _mm_setzero_si128();
        for (int i = 0; i < n; ++i) {
            acc = _mm_maddd_epi16(a, b, acc);
        }
        sink ^= (uint64_t) _mm_cvtsi128_si64(acc);
    });
    bench_pair("VPMADDWD + VPADDD acc", [&](int n) {
        __m128i a = _mm_set1_epi16(3), b = _mm_set1_epi16(5), acc = _mm_setzero_si128();
        for (int i = 0; i < n; ++i) {
            acc = _mm_add_epi32(acc, _mm_madd_epi16(a, b));
        }
        sink ^= (uint64_t) _mm_cvtsi128_si64(acc);
    });
    bench_pair("VPMACSDD (_mm_macc_epi32) acc", [&](int n) {
        __m128i a = _mm_set1_epi32(3), b = _mm_set1_epi32(5), acc = _mm_setzero_si128();
        for (int i = 0; i < n; ++i) {
            acc = _mm_macc_epi32(a, b, acc);
        }
        sink ^= (uint64_t) _mm_cvtsi128_si64(acc);
    });
    bench_pair("VFRCZPS (_mm_frcz_ps)", [&](int n) {
        __m128 a = _mm_set1_ps(3.75f), acc = _mm_setzero_ps();
        for (int i = 0; i < n; ++i) {
            acc = _mm_add_ps(acc, _mm_frcz_ps(a));
            a = _mm_add_ps(a, _mm_set1_ps(0.01f));
        }
        sink ^= (uint64_t) _mm_cvtsi128_si32(_mm_castps_si128(acc));
    });

    // 5. Prefetch mode x distance sweep + Cache bank coloring offset sweep + 4K vs THP
    std::printf("\n=== 5. Prefetch Sweep & Cache Bank Coloring (8 CUs across 4 NUMA nodes, 64 MiB/node Q4_K-like stream) ===\n");
    const size_t stream_bytes = 64ULL << 20;
    const int n_workers = std::min<int>(8, (int)nodes.size() * 2);
    std::vector<int32_t> pus;
    std::vector<void *> bufs;
    for (const auto & ng : nodes) {
        for (int32_t pu : ng.pus_1_per_cu) {
            if ((int)pus.size() >= n_workers) break;
            pus.push_back(pu);
            bufs.push_back(alloc_on_node(stream_bytes + 4096, ng.node_id, pu));
        }
    }
    void * act_buf = alloc_on_node(16384, nodes[0].node_id, pus[0]);

    auto run_pf = [&](int mode, int dist, size_t act_off, bool use_thp) -> double {
#if defined(__linux__)
        for (void * b : bufs) {
            madvise(b, stream_bytes + 4096, use_thp ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
        }
#else
        (void)use_thp;
#endif
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::vector<std::thread> ths;
        std::vector<uint64_t> sinks(pus.size(), 0);
        const int passes = 6;
        for (size_t i = 0; i < pus.size(); ++i) {
            ths.emplace_back([&, i]() {
                ggml_topology_bind_thread_pu(pus[i]);
                const uint8_t * wp = (const uint8_t *)bufs[i];
                const uint8_t * ap = (const uint8_t *)act_buf + act_off;
                const __m128i m15 = _mm_set1_epi8(0x0F);
                ready.fetch_add(1, std::memory_order_release);
                while (!go.load(std::memory_order_acquire)) {}
                __m128i acc = _mm_setzero_si128();
                for (int r = 0; r < passes; ++r) {
                    const __m128i a0 = _mm_loadu_si128((const __m128i *)ap);
                    for (size_t off = 0; off < stream_bytes; off += 576) {
                        if (mode == 1) {
                            _mm_prefetch((const char *)(wp + off + dist), _MM_HINT_NTA);
                            _mm_prefetch((const char *)(wp + off + dist + 256), _MM_HINT_NTA);
                        } else if (mode == 2) {
                            _mm_prefetch((const char *)(wp + off + dist), _MM_HINT_T0);
                            _mm_prefetch((const char *)(wp + off + dist + 256), _MM_HINT_T0);
                        }
                        const __m128i w0 = _mm_loadu_si128((const __m128i *)(wp + off +   0));
                        const __m128i w1 = _mm_loadu_si128((const __m128i *)(wp + off +  64));
                        const __m128i w2 = _mm_loadu_si128((const __m128i *)(wp + off + 128));
                        const __m128i w3 = _mm_loadu_si128((const __m128i *)(wp + off + 192));
                        const __m128i w4 = _mm_loadu_si128((const __m128i *)(wp + off + 256));
                        const __m128i w5 = _mm_loadu_si128((const __m128i *)(wp + off + 320));
                        const __m128i w6 = _mm_loadu_si128((const __m128i *)(wp + off + 384));
                        const __m128i w7 = _mm_loadu_si128((const __m128i *)(wp + off + 448));
                        const __m128i w8 = _mm_loadu_si128((const __m128i *)(wp + off + 512));
                        acc = _mm_add_epi16(acc, _mm_maddubs_epi16(_mm_and_si128(w0, m15), a0));
                        acc = _mm_add_epi16(acc, _mm_maddubs_epi16(_mm_and_si128(w1, m15), a0));
                        acc = _mm_add_epi16(acc, _mm_maddubs_epi16(_mm_and_si128(w2, m15), a0));
                        acc = _mm_add_epi16(acc, _mm_maddubs_epi16(_mm_and_si128(w3, m15), a0));
                        acc = _mm_add_epi16(acc, _mm_maddubs_epi16(_mm_and_si128(w4, m15), a0));
                        acc = _mm_add_epi16(acc, _mm_maddubs_epi16(_mm_and_si128(w5, m15), a0));
                        acc = _mm_add_epi16(acc, _mm_maddubs_epi16(_mm_and_si128(w6, m15), a0));
                        acc = _mm_add_epi16(acc, _mm_maddubs_epi16(_mm_and_si128(w7, m15), a0));
                        acc = _mm_add_epi16(acc, _mm_maddubs_epi16(_mm_and_si128(w8, m15), a0));
                    }
                }
                sinks[i] = (uint64_t)_mm_cvtsi128_si64(acc);
            });
        }
        while (ready.load(std::memory_order_acquire) < (int)pus.size()) {}
        const uint64_t t0 = now_ns();
        go.store(true, std::memory_order_release);
        for (auto & th : ths) th.join();
        const uint64_t t1 = now_ns();
        const double gib = (double)pus.size() * (double)stream_bytes * (double)passes / (1024.0 * 1024.0 * 1024.0);
        return gib / ((double)(t1 - t0) * 1e-9);
    };

    std::printf("  [4K pages] mode=NONE:           %.2f GiB/s\n", run_pf(0, 0, 0, false));
    for (int d : {128, 256, 512, 768, 1024, 2048}) {
        std::printf("  [4K pages] mode=NTA dist=%4d:  %.2f GiB/s\n", d, run_pf(1, d, 0, false));
    }
    for (int d : {128, 256, 512, 768, 1024, 2048}) {
        std::printf("  [4K pages] mode=T0  dist=%4d:  %.2f GiB/s\n", d, run_pf(2, d, 0, false));
    }
    std::printf("  [THP]      mode=NTA dist= 512:  %.2f GiB/s\n", run_pf(1, 512, 0, true));
    std::printf("  --- Cache bank coloring (activation offset 0..128B) ---\n");
    for (size_t off : {0, 16, 32, 48, 64, 128}) {
        std::printf("  act_offset=%3zu B -> %.2f GiB/s\n", off, run_pf(1, 512, off, false));
    }

    for (void * b : bufs) free_buf(b);
    free_buf(act_buf);
    (void)sink;
}
#if defined(__clang__)
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif
#else
static void run_piledriver_simd_and_prefetch_lab(const std::vector<node_group> &) {}
#endif

#if (defined(__x86_64__) || defined(_M_AMD64)) && (defined(__GNUC__) || defined(__clang__))
static bool check_and_print_xop_cpuid() {
    const auto * snap = ggml_topology_get_snapshot();
    std::printf("\n=== 0. Complete CPUID / OSXSAVE / XCR0 Hardware ISA Audit ===\n");
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
#if defined(_WIN32)
    { int regs[4] = {}; __cpuid(regs, 1); eax = (unsigned)regs[0]; ebx = (unsigned)regs[1]; ecx = (unsigned)regs[2]; edx = (unsigned)regs[3]; }
#else
    __cpuid(1, eax, ebx, ecx, edx);
#endif
    const bool osxsave = (ecx >> 27) & 1u;
    uint64_t xcr0 = 0;
    if (osxsave) {
#if defined(_WIN32)
        xcr0 = _xgetbv(0);
#else
        unsigned int xlo = 0, xhi = 0;
        __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
        xcr0 = (uint64_t(xhi) << 32) | xlo;
#endif
    }
    unsigned int ext_eax = 0, ext_ebx = 0, ext_ecx = 0, ext_edx = 0;
    unsigned int leaf7_eax = 0, leaf7_ebx = 0, leaf7_ecx = 0, leaf7_edx = 0;
#if defined(_WIN32)
    { int regs[4] = {}; __cpuid(regs, (int)0x80000001u); ext_eax = (unsigned)regs[0]; ext_ebx = (unsigned)regs[1]; ext_ecx = (unsigned)regs[2]; ext_edx = (unsigned)regs[3]; }
    { int regs[4] = {}; __cpuidex(regs, 7, 0); leaf7_eax = (unsigned)regs[0]; leaf7_ebx = (unsigned)regs[1]; leaf7_ecx = (unsigned)regs[2]; leaf7_edx = (unsigned)regs[3]; }
#else
    __cpuid(0x80000001u, ext_eax, ext_ebx, ext_ecx, ext_edx);
    __cpuid_count(7, 0, leaf7_eax, leaf7_ebx, leaf7_ecx, leaf7_edx);
#endif
    (void)eax; (void)ebx; (void)edx;
    (void)ext_eax; (void)ext_ebx; (void)ext_edx;
    (void)leaf7_eax; (void)leaf7_ecx; (void)leaf7_edx;
    std::printf("  CPUID(1): SSE3=%u SSSE3=%u FMA3=%u SSE4.1=%u SSE4.2=%u POPCNT=%u AVX1=%u F16C=%u OSXSAVE=%u XCR0=0x%llx\n",
                (ecx >> 0) & 1u, (ecx >> 9) & 1u, (ecx >> 12) & 1u, (ecx >> 19) & 1u, (ecx >> 20) & 1u,
                (ecx >> 23) & 1u, (ecx >> 28) & 1u, (ecx >> 29) & 1u, (unsigned)osxsave, (unsigned long long)xcr0);
    std::printf("  CPUID(80000001): ABM/LZCNT=%u SSE4A=%u XOP=%u LWP=%u FMA4=%u TBM=%u\n",
                (ext_ecx >> 5) & 1u, (ext_ecx >> 6) & 1u, (ext_ecx >> 11) & 1u,
                (ext_ecx >> 15) & 1u, (ext_ecx >> 16) & 1u, (ext_ecx >> 21) & 1u);
    std::printf("  CPUID(7.0): BMI1=%u AVX2=%u BMI2=%u AVX512F=%u\n",
                (leaf7_ebx >> 3) & 1u, (leaf7_ebx >> 5) & 1u, (leaf7_ebx >> 8) & 1u, (leaf7_ebx >> 16) & 1u);

    if (!snap || !snap->isa.xop || !snap->isa.avx || !snap->isa.fma || (xcr0 & 0x6u) != 0x6u) {
        std::printf("  Skipping XOP physical execution lab (XOP/AVX/FMA/XCR0 unavailable).\n");
        return false;
    }
    return true;
}

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx,fma,fma4,xop,f16c,ssse3,sse4a,lzcnt,popcnt,bmi,tbm"))), apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("avx,fma,fma4,xop,f16c,ssse3,sse4a,abm,bmi,tbm")
#endif
static void run_xop_exhaustion_lab_exec(const std::vector<node_group> & nodes) {

    const int32_t cu0_p0 = nodes[0].pus_1_per_cu[0];
    const int32_t cu0_p1 = (nodes[0].pus_all.size() >= 2) ? nodes[0].pus_all[1] : cu0_p0;
    const int iters = 2500000;
    const int reps = 5;
    const double tsc_ghz = calibrate_tsc_ghz();

    auto measure_cu = [&](int n_sib, auto && fn) -> std::pair<bench_stats, bench_stats> {
        std::vector<double> ns_samples;
        std::vector<double> cyc_samples;
        for (int rep = -1; rep < reps; ++rep) {
            std::atomic<int> ready{0};
            std::atomic<bool> go{false};
            std::vector<std::thread> ths;
            std::vector<double> ns_vec(n_sib, 0.0);
            std::vector<double> cyc_vec(n_sib, 0.0);
            for (int t = 0; t < n_sib; ++t) {
                ths.emplace_back([&, t]() {
                    ggml_topology_bind_thread_pu(t == 0 ? cu0_p0 : cu0_p1);
                    ready.fetch_add(1, std::memory_order_release);
                    while (!go.load(std::memory_order_acquire)) {}
                    const uint64_t t0 = now_ns();
                    const uint64_t c0 = read_rdtscp();
                    fn(iters);
                    const uint64_t c1 = read_rdtscp();
                    const uint64_t t1 = now_ns();
                    ns_vec[t]  = (double)(t1 - t0) / (double)iters;
                    cyc_vec[t] = (double)(c1 - c0) / (double)iters;
                });
            }
            while (ready.load(std::memory_order_acquire) < n_sib) {}
            go.store(true, std::memory_order_release);
            for (auto & th : ths) th.join();
            if (rep >= 0) {
                ns_samples.push_back(ns_vec[0]);
                cyc_samples.push_back(cyc_vec[0]);
            }
        }
        return { compute_stats(ns_samples), compute_stats(cyc_samples) };
    };

    auto report = [&](const char * name, auto && fn_lat, auto && fn_tp) {
        const auto l1 = measure_cu(1, fn_lat);
        const auto l2 = (cu0_p1 != cu0_p0) ? measure_cu(2, fn_lat) : l1;
        const auto t1 = measure_cu(1, fn_tp);
        const auto t2 = (cu0_p1 != cu0_p0) ? measure_cu(2, fn_tp) : t1;
        std::printf("  %-30s | lat(1/CU)=%5.3fns (%5.2fcyc iqr=%4.2f) lat(2/CU)=%5.3fns | 4x-tp(1/CU)=%5.3fns (%5.2fcyc) 4x-tp(2/CU)=%5.3fns\n",
                    name,
                    l1.first.median, l1.second.median, l1.second.iqr, l2.first.median,
                    t1.first.median, t1.second.median, t2.first.median);
    };

    // Scalar parity sanity checks for key XOP semantics before timing
    {
        // 1) VPPERM byte selection + 0x80 bit-reverse / logical op parity
        alignas(16) uint8_t A[16], B[16], C[16], out[16];
        for (int i = 0; i < 16; ++i) { A[i] = uint8_t(i * 11 + 3); B[i] = uint8_t(100 + i * 7); C[i] = uint8_t((i * 3) & 31); }
        __m128i vp = _mm_perm_epi8(_mm_load_si128((const __m128i *)A), _mm_load_si128((const __m128i *)B), _mm_load_si128((const __m128i *)C));
        _mm_store_si128((__m128i *)out, vp);
        for (int i = 0; i < 16; ++i) {
            const uint8_t idx = C[i] & 31;
            const uint8_t ref = (idx < 16) ? A[idx] : B[idx - 16];
            if (out[i] != ref) { std::fprintf(stderr, "VPPERM parity fail!\n"); return; }
        }
        // 2) VPMADCSSWD saturating vs VPMADCSWD non-saturating check
        __m128i max_i16 = _mm_set1_epi16(32767);
        __m128i nonsat  = _mm_maddd_epi16(max_i16, max_i16, _mm_set1_epi32(1000000000));
        __m128i sat     = _mm_maddsd_epi16(max_i16, max_i16, _mm_set1_epi32(2147000000));
        int32_t ns0 = _mm_cvtsi128_si32(nonsat), st0 = _mm_cvtsi128_si32(sat);
        std::printf("  Semantics check: VPPERM=OK | VPMADCSWD(wrap)=%d vs VPMADCSSWD(sat)=%d\n", ns0, st0);
    }

    std::printf("\n=== XOP / FMA3 / FMA4 / Horizontal Exhaustion Lab (calibrated TSC = %.3f GHz, N=%d median+IQR) ===\n", tsc_ghz, reps);
    volatile uint64_t sink = 0;

    report("VPPERM (_mm_perm_epi8)",
        [&](int n) {
            __m128i a = _mm_set1_epi8(0x13), b = _mm_set1_epi8(0x57), c = _mm_set1_epi8(0x05);
            for (int i = 0; i < n; ++i) { a = _mm_perm_epi8(a, b, c); }
            sink ^= (uint64_t)_mm_cvtsi128_si64(a);
        },
        [&](int n) {
            __m128i a0 = _mm_set1_epi8(1), a1 = _mm_set1_epi8(2), a2 = _mm_set1_epi8(3), a3 = _mm_set1_epi8(4);
            __m128i b = _mm_set1_epi8(0x57), c = _mm_set1_epi8(0x05);
            for (int i = 0; i < n; ++i) {
                a0 = _mm_perm_epi8(a0, b, c); a1 = _mm_perm_epi8(a1, b, c);
                a2 = _mm_perm_epi8(a2, b, c); a3 = _mm_perm_epi8(a3, b, c);
            }
            sink ^= (uint64_t)_mm_cvtsi128_si64(_mm_xor_si128(_mm_xor_si128(a0, a1), _mm_xor_si128(a2, a3)));
        });

    report("VPSHUFB (_mm_shuffle_epi8)",
        [&](int n) {
            __m128i a = _mm_set1_epi8(0x13), c = _mm_set1_epi8(0x05);
            for (int i = 0; i < n; ++i) { a = _mm_shuffle_epi8(a, c); }
            sink ^= (uint64_t)_mm_cvtsi128_si64(a);
        },
        [&](int n) {
            __m128i a0 = _mm_set1_epi8(1), a1 = _mm_set1_epi8(2), a2 = _mm_set1_epi8(3), a3 = _mm_set1_epi8(4);
            __m128i c = _mm_set1_epi8(0x05);
            for (int i = 0; i < n; ++i) {
                a0 = _mm_shuffle_epi8(a0, c); a1 = _mm_shuffle_epi8(a1, c);
                a2 = _mm_shuffle_epi8(a2, c); a3 = _mm_shuffle_epi8(a3, c);
            }
            sink ^= (uint64_t)_mm_cvtsi128_si64(_mm_xor_si128(_mm_xor_si128(a0, a1), _mm_xor_si128(a2, a3)));
        });

    report("VPCMOV (_mm_cmov_si128)",
        [&](int n) {
            __m128i a = _mm_set1_epi8(0x3A), b = _mm_set1_epi8(0x55), m = _mm_set1_epi8(0x0F);
            for (int i = 0; i < n; ++i) { a = _mm_cmov_si128(a, b, m); }
            sink ^= (uint64_t)_mm_cvtsi128_si64(a);
        },
        [&](int n) {
            __m128i a0 = _mm_set1_epi8(1), a1 = _mm_set1_epi8(2), a2 = _mm_set1_epi8(3), a3 = _mm_set1_epi8(4);
            __m128i b = _mm_set1_epi8(0x55), m = _mm_set1_epi8(0x0F);
            for (int i = 0; i < n; ++i) {
                a0 = _mm_cmov_si128(a0, b, m); a1 = _mm_cmov_si128(a1, b, m);
                a2 = _mm_cmov_si128(a2, b, m); a3 = _mm_cmov_si128(a3, b, m);
            }
            sink ^= (uint64_t)_mm_cvtsi128_si64(_mm_xor_si128(_mm_xor_si128(a0, a1), _mm_xor_si128(a2, a3)));
        });

    report("VPCOMLTB (_mm_comlt_epi8)",
        [&](int n) {
            __m128i a = _mm_set1_epi8(3), b = _mm_set1_epi8(5);
            for (int i = 0; i < n; ++i) { a = _mm_comlt_epi8(a, b); }
            sink ^= (uint64_t)_mm_cvtsi128_si64(a);
        },
        [&](int n) {
            __m128i a0 = _mm_set1_epi8(1), a1 = _mm_set1_epi8(2), a2 = _mm_set1_epi8(3), a3 = _mm_set1_epi8(4), b = _mm_set1_epi8(5);
            for (int i = 0; i < n; ++i) {
                a0 = _mm_comlt_epi8(a0, b); a1 = _mm_comlt_epi8(a1, b);
                a2 = _mm_comlt_epi8(a2, b); a3 = _mm_comlt_epi8(a3, b);
            }
            sink ^= (uint64_t)_mm_cvtsi128_si64(_mm_xor_si128(_mm_xor_si128(a0, a1), _mm_xor_si128(a2, a3)));
        });

    report("VPSHLB (_mm_shl_epi8)",
        [&](int n) {
            __m128i a = _mm_set1_epi8(3), s = _mm_set1_epi8(1);
            for (int i = 0; i < n; ++i) { a = _mm_shl_epi8(a, s); a = _mm_or_si128(a, s); }
            sink ^= (uint64_t)_mm_cvtsi128_si64(a);
        },
        [&](int n) {
            __m128i a0 = _mm_set1_epi8(1), a1 = _mm_set1_epi8(2), a2 = _mm_set1_epi8(3), a3 = _mm_set1_epi8(4), s = _mm_set1_epi8(1);
            for (int i = 0; i < n; ++i) {
                a0 = _mm_shl_epi8(a0, s); a1 = _mm_shl_epi8(a1, s);
                a2 = _mm_shl_epi8(a2, s); a3 = _mm_shl_epi8(a3, s);
            }
            sink ^= (uint64_t)_mm_cvtsi128_si64(_mm_xor_si128(_mm_xor_si128(a0, a1), _mm_xor_si128(a2, a3)));
        });

    report("VPSHAB (_mm_sha_epi8)",
        [&](int n) {
            __m128i a = _mm_set1_epi8(-64), s = _mm_set1_epi8(-1);
            for (int i = 0; i < n; ++i) { a = _mm_sha_epi8(a, s); a = _mm_xor_si128(a, s); }
            sink ^= (uint64_t)_mm_cvtsi128_si64(a);
        },
        [&](int n) {
            __m128i a0 = _mm_set1_epi8(-64), a1 = _mm_set1_epi8(-32), a2 = _mm_set1_epi8(32), a3 = _mm_set1_epi8(64), s = _mm_set1_epi8(-1);
            for (int i = 0; i < n; ++i) {
                a0 = _mm_sha_epi8(a0, s); a1 = _mm_sha_epi8(a1, s);
                a2 = _mm_sha_epi8(a2, s); a3 = _mm_sha_epi8(a3, s);
            }
            sink ^= (uint64_t)_mm_cvtsi128_si64(_mm_xor_si128(_mm_xor_si128(a0, a1), _mm_xor_si128(a2, a3)));
        });

    report("VPROTB (_mm_roti_epi8)",
        [&](int n) {
            __m128i a = _mm_set1_epi8(0x3A);
            for (int i = 0; i < n; ++i) { a = _mm_roti_epi8(a, 4); }
            sink ^= (uint64_t)_mm_cvtsi128_si64(a);
        },
        [&](int n) {
            __m128i a0 = _mm_set1_epi8(1), a1 = _mm_set1_epi8(2), a2 = _mm_set1_epi8(3), a3 = _mm_set1_epi8(4);
            for (int i = 0; i < n; ++i) {
                a0 = _mm_roti_epi8(a0, 4); a1 = _mm_roti_epi8(a1, 4);
                a2 = _mm_roti_epi8(a2, 4); a3 = _mm_roti_epi8(a3, 4);
            }
            sink ^= (uint64_t)_mm_cvtsi128_si64(_mm_xor_si128(_mm_xor_si128(a0, a1), _mm_xor_si128(a2, a3)));
        });

    report("VPHADDD (_mm_haddd_epi16)",
        [&](int n) {
            __m128i a = _mm_set1_epi16(3);
            for (int i = 0; i < n; ++i) { a = _mm_haddd_epi16(a); }
            sink ^= (uint64_t)_mm_cvtsi128_si64(a);
        },
        [&](int n) {
            __m128i a0 = _mm_set1_epi16(1), a1 = _mm_set1_epi16(2), a2 = _mm_set1_epi16(3), a3 = _mm_set1_epi16(4);
            for (int i = 0; i < n; ++i) {
                a0 = _mm_haddd_epi16(a0); a1 = _mm_haddd_epi16(a1);
                a2 = _mm_haddd_epi16(a2); a3 = _mm_haddd_epi16(a3);
            }
            sink ^= (uint64_t)_mm_cvtsi128_si64(_mm_xor_si128(_mm_xor_si128(a0, a1), _mm_xor_si128(a2, a3)));
        });

    report("VPHSUBD (_mm_hsubd_epi16)",
        [&](int n) {
            __m128i a = _mm_set1_epi16(3);
            for (int i = 0; i < n; ++i) { a = _mm_hsubd_epi16(a); }
            sink ^= (uint64_t)_mm_cvtsi128_si64(a);
        },
        [&](int n) {
            __m128i a0 = _mm_set1_epi16(1), a1 = _mm_set1_epi16(2), a2 = _mm_set1_epi16(3), a3 = _mm_set1_epi16(4);
            for (int i = 0; i < n; ++i) {
                a0 = _mm_hsubd_epi16(a0); a1 = _mm_hsubd_epi16(a1);
                a2 = _mm_hsubd_epi16(a2); a3 = _mm_hsubd_epi16(a3);
            }
            sink ^= (uint64_t)_mm_cvtsi128_si64(_mm_xor_si128(_mm_xor_si128(a0, a1), _mm_xor_si128(a2, a3)));
        });

    report("VPMACSDD (_mm_macc_epi32)",
        [&](int n) {
            __m128i a = _mm_set1_epi32(3), b = _mm_set1_epi32(5), c = _mm_setzero_si128();
            for (int i = 0; i < n; ++i) { c = _mm_macc_epi32(a, b, c); }
            sink ^= (uint64_t)_mm_cvtsi128_si64(c);
        },
        [&](int n) {
            __m128i a = _mm_set1_epi32(3), b = _mm_set1_epi32(5);
            __m128i c0 = _mm_setzero_si128(), c1 = _mm_setzero_si128(), c2 = _mm_setzero_si128(), c3 = _mm_setzero_si128();
            for (int i = 0; i < n; ++i) {
                __asm__("" : "+x"(a));
                c0 = _mm_macc_epi32(a, b, c0); c1 = _mm_macc_epi32(a, b, c1);
                c2 = _mm_macc_epi32(a, b, c2); c3 = _mm_macc_epi32(a, b, c3);
            }
            sink ^= (uint64_t)_mm_cvtsi128_si64(_mm_xor_si128(_mm_xor_si128(c0, c1), _mm_xor_si128(c2, c3)));
        });

    report("VPMADCSWD (_mm_maddd_epi16)",
        [&](int n) {
            __m128i a = _mm_set1_epi16(3), b = _mm_set1_epi16(5), c = _mm_setzero_si128();
            for (int i = 0; i < n; ++i) { c = _mm_maddd_epi16(a, b, c); }
            sink ^= (uint64_t)_mm_cvtsi128_si64(c);
        },
        [&](int n) {
            __m128i a = _mm_set1_epi16(3), b = _mm_set1_epi16(5);
            __m128i c0 = _mm_setzero_si128(), c1 = _mm_setzero_si128(), c2 = _mm_setzero_si128(), c3 = _mm_setzero_si128();
            for (int i = 0; i < n; ++i) {
                __asm__("" : "+x"(a));
                c0 = _mm_maddd_epi16(a, b, c0); c1 = _mm_maddd_epi16(a, b, c1);
                c2 = _mm_maddd_epi16(a, b, c2); c3 = _mm_maddd_epi16(a, b, c3);
            }
            sink ^= (uint64_t)_mm_cvtsi128_si64(_mm_xor_si128(_mm_xor_si128(c0, c1), _mm_xor_si128(c2, c3)));
        });

    report("VPMADCSSWD (_mm_maddsd_epi16)",
        [&](int n) {
            __m128i a = _mm_set1_epi16(3), b = _mm_set1_epi16(5), c = _mm_setzero_si128();
            for (int i = 0; i < n; ++i) { c = _mm_maddsd_epi16(a, b, c); }
            sink ^= (uint64_t)_mm_cvtsi128_si64(c);
        },
        [&](int n) {
            __m128i a = _mm_set1_epi16(3), b = _mm_set1_epi16(5);
            __m128i c0 = _mm_setzero_si128(), c1 = _mm_setzero_si128(), c2 = _mm_setzero_si128(), c3 = _mm_setzero_si128();
            for (int i = 0; i < n; ++i) {
                __asm__("" : "+x"(a));
                c0 = _mm_maddsd_epi16(a, b, c0); c1 = _mm_maddsd_epi16(a, b, c1);
                c2 = _mm_maddsd_epi16(a, b, c2); c3 = _mm_maddsd_epi16(a, b, c3);
            }
            sink ^= (uint64_t)_mm_cvtsi128_si64(_mm_xor_si128(_mm_xor_si128(c0, c1), _mm_xor_si128(c2, c3)));
        });

    report("VFRCZPS (_mm_frcz_ps)",
        [&](int n) {
            __m128 a = _mm_set1_ps(1.25f), d = _mm_set1_ps(0.001f);
            for (int i = 0; i < n; ++i) { a = _mm_add_ps(_mm_frcz_ps(a), d); }
            sink ^= (uint64_t)_mm_cvtsi128_si32(_mm_castps_si128(a));
        },
        [&](int n) {
            __m128 a0 = _mm_set1_ps(1.1f), a1 = _mm_set1_ps(2.2f), a2 = _mm_set1_ps(3.3f), a3 = _mm_set1_ps(4.4f);
            for (int i = 0; i < n; ++i) {
                a0 = _mm_frcz_ps(a0); a1 = _mm_frcz_ps(a1);
                a2 = _mm_frcz_ps(a2); a3 = _mm_frcz_ps(a3);
            }
            sink ^= (uint64_t)_mm_cvtsi128_si32(_mm_castps_si128(_mm_add_ps(_mm_add_ps(a0, a1), _mm_add_ps(a2, a3))));
        });

    report("FMA3 (256-bit vfmadd231ps)",
        [&](int n) {
            __m256 a = _mm256_set1_ps(1.0001f), b = _mm256_set1_ps(0.9999f), c = _mm256_setzero_ps();
            for (int i = 0; i < n; ++i) { c = _mm256_fmadd_ps(a, b, c); }
            sink ^= (uint64_t)_mm_cvtsi128_si32(_mm256_castsi256_si128(_mm256_castps_si256(c)));
        },
        [&](int n) {
            __m256 a = _mm256_set1_ps(1.0001f), b = _mm256_set1_ps(0.9999f);
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
            for (int i = 0; i < n; ++i) {
                c0 = _mm256_fmadd_ps(a, b, c0); c1 = _mm256_fmadd_ps(a, b, c1);
                c2 = _mm256_fmadd_ps(a, b, c2); c3 = _mm256_fmadd_ps(a, b, c3);
            }
            __m256 s = _mm256_add_ps(_mm256_add_ps(c0, c1), _mm256_add_ps(c2, c3));
            sink ^= (uint64_t)_mm_cvtsi128_si32(_mm256_castsi256_si128(_mm256_castps_si256(s)));
        });

    report("FMA4 (256-bit _mm256_macc_ps)",
        [&](int n) {
            __m256 a = _mm256_set1_ps(1.0001f), b = _mm256_set1_ps(0.9999f), c = _mm256_setzero_ps();
            for (int i = 0; i < n; ++i) { c = _mm256_macc_ps(a, b, c); }
            sink ^= (uint64_t)_mm_cvtsi128_si32(_mm256_castsi256_si128(_mm256_castps_si256(c)));
        },
        [&](int n) {
            __m256 a = _mm256_set1_ps(1.0001f), b = _mm256_set1_ps(0.9999f);
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
            for (int i = 0; i < n; ++i) {
                c0 = _mm256_macc_ps(a, b, c0); c1 = _mm256_macc_ps(a, b, c1);
                c2 = _mm256_macc_ps(a, b, c2); c3 = _mm256_macc_ps(a, b, c3);
            }
            __m256 s = _mm256_add_ps(_mm256_add_ps(c0, c1), _mm256_add_ps(c2, c3));
            sink ^= (uint64_t)_mm_cvtsi128_si32(_mm256_castsi256_si128(_mm256_castps_si256(s)));
        });

    (void)sink;
}
#if defined(__clang__)
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif

static void run_xop_exhaustion_lab(const std::vector<node_group> & nodes) {
    if (!check_and_print_xop_cpuid()) {
        return;
    }
    run_xop_exhaustion_lab_exec(nodes);
}
#else
static void run_xop_exhaustion_lab(const std::vector<node_group> &) {}
#endif

struct campaign_opts {
    bool quick   = false;
    bool shapes  = false;
    bool verify  = false;
    bool json    = false;
    int  repack  = 1;     // 1 = use CPU_REPACK when supported, 0 = native buffer only
    int  threads = 0;     // 0 = sweep {1, 8, 16} (clamped to available); >0 = single thread count
    int  reps    = 5;
    int  warmup  = 1;
    std::string shape_filter; // optional comma-separated case filter (matches base name or name_tN)
};

static bool has_thread_suffix(const std::string & s) {
    const size_t pos = s.rfind("_t");
    if (pos == std::string::npos || pos + 2 >= s.size()) return false;
    for (size_t i = pos + 2; i < s.size(); ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
    }
    return true;
}

static bool campaign_shape_matches(const std::string & filter, const char * base_name, int nth) {
    if (filter.empty()) return true;
    const std::string bname(base_name);
    const std::string full = bname + "_t" + std::to_string(nth);
    size_t start = 0;
    while (start < filter.size()) {
        const size_t comma = filter.find(',', start);
        const std::string tok = (comma == std::string::npos)
            ? filter.substr(start)
            : filter.substr(start, comma - start);
        if (!tok.empty()) {
            if (has_thread_suffix(tok)) {
                if (full == tok || bname == tok) return true;
                if (full.size() > tok.size() &&
                    full.compare(full.size() - tok.size(), tok.size(), tok) == 0 &&
                    full[full.size() - tok.size() - 1] == '_') {
                    return true;
                }
            } else {
                if (bname.find(tok) != std::string::npos) return true;
            }
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return false;
}

struct campaign_case_result {
    std::string name;
    std::string model;
    std::string op;
    std::string dtype;
    std::string buffer;
    int64_t K = 0;
    int64_t N = 0;
    int64_t M = 0;
    int threads = 1;
    double block_bytes = 0.0;
    double n_blocks = 0.0;
    double n_weights = 0.0;
    double total_bytes = 0.0;
    bench_stats ms;
    bench_stats cycles;
    bench_stats gib_s;
    double cyc_per_block  = 0.0;
    double cyc_per_weight = 0.0;
    bool   verified       = false;
    bool   verify_ok      = true;
    double max_abs_err    = 0.0;
    double rel_rmse       = 0.0;
};

static std::vector<float> make_deterministic_f32(size_t count, uint32_t seed, bool ternary_unit = false) {
    std::vector<float> v(count);
    uint32_t x = seed ? seed : 0x12345678u;
    for (size_t i = 0; i < count; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        if (ternary_unit) {
            const uint32_t r = x % 3u;
            v[i] = (r == 0u) ? -1.0f : ((r == 1u) ? 0.0f : 1.0f);
        } else {
            const float u = (float) (x & 0xFFFFu) / 65535.0f;
            v[i] = (u - 0.5f) * 2.0f;
        }
    }
    return v;
}

static void check_f32_parity(
        const std::vector<float> & got,
        const std::vector<float> & ref,
        double tol_rel_rmse,
        bool & ok_out,
        double & max_abs_out,
        double & rel_rmse_out) {
    double max_abs = 0.0;
    double sum_sq_err = 0.0;
    double sum_sq_ref = 0.0;
    bool bad_fp = false;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            bad_fp = true;
            break;
        }
        const double d = std::abs((double) got[i] - (double) ref[i]);
        max_abs = std::max(max_abs, d);
        sum_sq_err += d * d;
        sum_sq_ref += (double) ref[i] * (double) ref[i];
    }
    const double rmse = std::sqrt(sum_sq_err / (double) std::max<size_t>(1, got.size()));
    const double rms_ref = std::sqrt(sum_sq_ref / (double) std::max<size_t>(1, got.size()));
    const double denom = std::max(1.0, rms_ref);
    const double rel_rmse = rmse / denom;
    max_abs_out = max_abs;
    rel_rmse_out = rel_rmse;
    ok_out = !bad_fp && (rel_rmse <= tol_rel_rmse);
}

static int run_campaign_bench(const campaign_opts & opts) {
    ggml_backend_load_all();
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        std::fprintf(stderr, "campaign-bench: no CPU backend device available\n");
        return 1;
    }
    ggml_backend_t cpu_backend = ggml_backend_dev_init(cpu_dev, nullptr);
    if (!cpu_backend) {
        std::fprintf(stderr, "campaign-bench: failed to init CPU backend\n");
        return 1;
    }
    ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
    auto set_n_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_set_n_threads");
    using set_use_ref_fn_t = void (*)(ggml_backend_t, bool);
    auto set_use_ref = (set_use_ref_fn_t) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_cpu_set_use_ref");
    auto get_extra_bufts = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");

    ggml_backend_buffer_type_t buft_host = ggml_backend_dev_buffer_type(cpu_dev);
    ggml_backend_buffer_type_t buft_repack = nullptr;
    if (get_extra_bufts) {
        ggml_backend_buffer_type_t * extra = get_extra_bufts(cpu_dev);
        for (int i = 0; extra && extra[i] != nullptr; ++i) {
            const char * bname = ggml_backend_buft_name(extra[i]);
            if (bname && std::strstr(bname, "REPACK") != nullptr) {
                buft_repack = extra[i];
                break;
            }
        }
    }

    const int max_hw_threads = (int) std::max(1u, std::thread::hardware_concurrency());
    std::vector<int> thread_list;
    if (opts.threads > 0) {
        thread_list.push_back(opts.threads);
    } else {
        thread_list.push_back(1);
        if (max_hw_threads >= 8) thread_list.push_back(8);
        if (max_hw_threads >= 16) thread_list.push_back(16);
        else if (max_hw_threads > 1 && max_hw_threads != 8) thread_list.push_back(max_hw_threads);
    }

    const int reps = opts.quick ? std::max(3, opts.reps) : std::max(5, opts.reps);
    const int warmup = std::max(1, opts.warmup);
    const double tsc_ghz = calibrate_tsc_ghz();

    struct mm_shape {
        const char * name;
        const char * model;
        ggml_type    wtype;
        int64_t      K;
        int64_t      N;
        int64_t      M;
        bool         ternary_init;
    };

    std::vector<mm_shape> mm_cases = {
        // Aion 2.3B Q4_K_M representative shapes
        { "aion_attn_q",      "aion-2.3b",   GGML_TYPE_Q4_K,   2048, 3072,  1,   false },
        { "aion_attn_kv",     "aion-2.3b",   GGML_TYPE_Q8_0,   2048, 1024,  1,   false },
        { "aion_attn_out",    "aion-2.3b",   GGML_TYPE_Q6_K,   3072, 2048,  1,   false },
        { "aion_ffn_gate",    "aion-2.3b",   GGML_TYPE_Q4_K,   2048, 8192,  1,   false },
        { "aion_ffn_down",    "aion-2.3b",   GGML_TYPE_Q4_K,   8192, 2048,  1,   false },
        // Bonsai-2 2B representative shapes across PTQ1_0 / PQ2_0 / Q2_0
        { "bonsai2b_ptq1_qkv", "bonsai2-2b", GGML_TYPE_PTQ1_0, 2048, 6144,  1,   true  },
        { "bonsai2b_pq2_qkv",  "bonsai2-2b", GGML_TYPE_PQ2_0,  2048, 6144,  1,   true  },
        { "bonsai2b_q2_qkv",   "bonsai2-2b", GGML_TYPE_Q2_0,   2048, 6144,  1,   true  },
        { "bonsai2b_ptq1_dn",  "bonsai2-2b", GGML_TYPE_PTQ1_0, 6144, 2048,  1,   true  },
        // Bonsai-2 4B representative shapes across PTQ1_0 / PQ2_0 / Q2_0
        { "bonsai4b_ptq1_qkv", "bonsai2-4b", GGML_TYPE_PTQ1_0, 2560, 8192,  1,   true  },
        { "bonsai4b_pq2_ffn",  "bonsai2-4b", GGML_TYPE_PQ2_0,  2560, 9216,  1,   true  },
        { "bonsai4b_q2_ffn",   "bonsai2-4b", GGML_TYPE_Q2_0,   9216, 2560,  1,   true  },
    };

    if (opts.shapes) {
        // Extended prefill / spec-verify / LM-head shapes
        mm_cases.push_back({ "aion_ffn_gate_m16",    "aion-2.3b",  GGML_TYPE_Q4_K,   2048, 8192,   16,  false });
        mm_cases.push_back({ "aion_ffn_gate_m64",    "aion-2.3b",  GGML_TYPE_Q4_K,   2048, 8192,   64,  false });
        mm_cases.push_back({ "aion_ffn_gate_m128",   "aion-2.3b",  GGML_TYPE_Q4_K,   2048, 8192,   128, false });
        mm_cases.push_back({ "aion_ffn_gate_m512",   "aion-2.3b",  GGML_TYPE_Q4_K,   2048, 8192,   512, false });
        mm_cases.push_back({ "aion_lmhead_m1",       "aion-2.3b",  GGML_TYPE_Q6_K,   2048, 200029, 1,   false });
        mm_cases.push_back({ "bonsai2b_ptq1_m16",    "bonsai2-2b", GGML_TYPE_PTQ1_0, 2048, 6144,   16,  true  });
        mm_cases.push_back({ "bonsai2b_ptq1_m64",    "bonsai2-2b", GGML_TYPE_PTQ1_0, 2048, 6144,   64,  true  });
        mm_cases.push_back({ "bonsai2b_pq2_m64",     "bonsai2-2b", GGML_TYPE_PQ2_0,  2048, 6144,   64,  true  });
        mm_cases.push_back({ "bonsai2b_lmhead_ptq1", "bonsai2-2b", GGML_TYPE_PTQ1_0, 2048, 248320, 1,   true  });
        mm_cases.push_back({ "bonsai4b_ptq1_m64",    "bonsai2-4b", GGML_TYPE_PTQ1_0, 2560, 9216,   64,  true  });
        mm_cases.push_back({ "bonsai4b_pq2_m64",     "bonsai2-4b", GGML_TYPE_PQ2_0,  2560, 9216,   64,  true  });
        mm_cases.push_back({ "bonsai4b_lmhead_ptq1", "bonsai2-4b", GGML_TYPE_PTQ1_0, 2560, 248320, 1,   true  });
        // RW2 Geometric C-14 vs C-27 shapes across PTQ1_0, TQ1_0, TQ2_0 (M=1, 16, 64)
        mm_cases.push_back({ "rw2_ptq1_2b_m1",       "bonsai2-2b", GGML_TYPE_PTQ1_0, 2048, 6144,   1,   true  });
        mm_cases.push_back({ "rw2_ptq1_2b_m16",      "bonsai2-2b", GGML_TYPE_PTQ1_0, 2048, 6144,   16,  true  });
        mm_cases.push_back({ "rw2_ptq1_2b_m64",      "bonsai2-2b", GGML_TYPE_PTQ1_0, 2048, 6144,   64,  true  });
        mm_cases.push_back({ "rw2_tq1_2b_m1",        "tq1-2b",     GGML_TYPE_TQ1_0,  2048, 6144,   1,   true  });
        mm_cases.push_back({ "rw2_tq1_2b_m16",       "tq1-2b",     GGML_TYPE_TQ1_0,  2048, 6144,   16,  true  });
        mm_cases.push_back({ "rw2_tq1_2b_m64",       "tq1-2b",     GGML_TYPE_TQ1_0,  2048, 6144,   64,  true  });
        mm_cases.push_back({ "rw2_tq2_2b_m1",        "tq2-2b",     GGML_TYPE_TQ2_0,  2048, 6144,   1,   true  });
        mm_cases.push_back({ "rw2_tq2_2b_m16",       "tq2-2b",     GGML_TYPE_TQ2_0,  2048, 6144,   16,  true  });
        mm_cases.push_back({ "rw2_tq2_2b_m64",       "tq2-2b",     GGML_TYPE_TQ2_0,  2048, 6144,   64,  true  });
        mm_cases.push_back({ "rw2_tq1_4b_m1",        "tq1-4b",     GGML_TYPE_TQ1_0,  2560, 9216,   1,   true  });
        mm_cases.push_back({ "rw2_tq1_4b_m16",       "tq1-4b",     GGML_TYPE_TQ1_0,  2560, 9216,   16,  true  });
        mm_cases.push_back({ "rw2_tq1_4b_m64",       "tq1-4b",     GGML_TYPE_TQ1_0,  2560, 9216,   64,  true  });
        mm_cases.push_back({ "rw2_tq2_4b_m1",        "tq2-4b",     GGML_TYPE_TQ2_0,  2560, 9216,   1,   true  });
        mm_cases.push_back({ "rw2_tq2_4b_m16",       "tq2-4b",     GGML_TYPE_TQ2_0,  2560, 9216,   16,  true  });
        mm_cases.push_back({ "rw2_tq2_4b_m64",       "tq2-4b",     GGML_TYPE_TQ2_0,  2560, 9216,   64,  true  });
    } else if (!opts.quick) {
        mm_cases.push_back({ "aion_ffn_gate_m16",    "aion-2.3b",  GGML_TYPE_Q4_K,   2048, 8192,   16,  false });
        mm_cases.push_back({ "bonsai2b_ptq1_m16",    "bonsai2-2b", GGML_TYPE_PTQ1_0, 2048, 6144,   16,  true  });
        mm_cases.push_back({ "bonsai4b_pq2_m16",     "bonsai2-4b", GGML_TYPE_PQ2_0,  2560, 9216,   16,  true  });
    }

    std::vector<campaign_case_result> all_results;
    bool all_verify_ok = true;

    for (const auto & sc : mm_cases) {
        std::vector<int> active_threads;
        for (int nth : thread_list) {
            if (campaign_shape_matches(opts.shape_filter, sc.name, nth)) {
                active_threads.push_back(nth);
            }
        }
        if (active_threads.empty()) {
            continue;
        }
        const size_t q_bytes = ggml_row_size(sc.wtype, sc.K) * (size_t) sc.N;
        std::vector<float> w_f32 = make_deterministic_f32((size_t) sc.K * (size_t) sc.N, 0xA10E0001u + (uint32_t) sc.N, sc.ternary_init);
        std::vector<uint8_t> w_raw(q_bytes);
        ggml_quantize_chunk(sc.wtype, w_f32.data(), w_raw.data(), 0, sc.N, sc.K, nullptr);
        std::vector<float> a_f32 = make_deterministic_f32((size_t) sc.K * (size_t) sc.M, 0xB05A1002u + (uint32_t) sc.M, false);

        for (int nth : active_threads) {
            if (set_n_threads) set_n_threads(cpu_backend, nth);

            // Clean two-context allocation so w can live in CPU_REPACK while a & dst live in CPU host
            ggml_backend_buffer_type_t chosen_buft = buft_host;
            ggml_context * ctx_w = ggml_init({ ggml_tensor_overhead() * 4, nullptr, true });
            ggml_tensor * tw = ggml_new_tensor_2d(ctx_w, sc.wtype, sc.K, sc.N);

            ggml_context * ctx_g = ggml_init({ ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true });
            ggml_tensor * ta = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, sc.K, sc.M);
            ggml_tensor * tdst = ggml_mul_mat(ctx_g, tw, ta);
            ggml_cgraph * tgf = ggml_new_graph(ctx_g);
            ggml_build_forward_expand(tgf, tdst);

            ggml_backend_buffer_t buf_w = nullptr;
            if (opts.repack && buft_repack) {
                buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, buft_repack);
                if (buf_w && ggml_backend_dev_supports_op(cpu_dev, tdst)) {
                    chosen_buft = buft_repack;
                } else {
                    if (buf_w) {
                        ggml_backend_buffer_free(buf_w);
                        buf_w = nullptr;
                    }
                    // Recreate ctx_w cleanly for host buffer
                    ggml_free(ctx_g);
                    ggml_free(ctx_w);
                    ctx_w = ggml_init({ ggml_tensor_overhead() * 4, nullptr, true });
                    tw = ggml_new_tensor_2d(ctx_w, sc.wtype, sc.K, sc.N);
                    ctx_g = ggml_init({ ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true });
                    ta = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, sc.K, sc.M);
                    tdst = ggml_mul_mat(ctx_g, tw, ta);
                    tgf = ggml_new_graph(ctx_g);
                    ggml_build_forward_expand(tgf, tdst);
                }
            }
            if (!buf_w) {
                buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, buft_host);
                chosen_buft = buft_host;
            }
            ggml_backend_buffer_t buf_g = ggml_backend_alloc_ctx_tensors_from_buft(ctx_g, buft_host);
            ggml_backend_tensor_set(tw, w_raw.data(), 0, q_bytes);
            ggml_backend_tensor_set(ta, a_f32.data(), 0, a_f32.size() * sizeof(float));

            std::vector<double> ms_samples;
            std::vector<double> cyc_samples;
            std::vector<double> gib_samples;

            const double data_bytes = (double) q_bytes + (double) a_f32.size() * sizeof(float) + (double) (sc.N * sc.M) * sizeof(float);
            const int inner_iters = (sc.M == 1 && sc.N <= 9216) ? 16 : 2;

            for (int r = -warmup; r < reps; ++r) {
                const uint64_t t0 = now_ns();
                const uint64_t c0 = read_rdtscp();
                for (int it = 0; it < inner_iters; ++it) {
                    ggml_backend_graph_compute(cpu_backend, tgf);
                }
                const uint64_t c1 = read_rdtscp();
                const uint64_t t1 = now_ns();
                if (r >= 0) {
                    const double dt_ns = (double) (t1 - t0) / (double) inner_iters;
                    const double dc    = (double) (c1 - c0) / (double) inner_iters;
                    ms_samples.push_back(dt_ns / 1e6);
                    cyc_samples.push_back(dc);
                    gib_samples.push_back((data_bytes / (1024.0 * 1024.0 * 1024.0)) / (dt_ns / 1e9));
                }
            }

            campaign_case_result res;
            res.name        = std::string(sc.name) + "_t" + std::to_string(nth);
            res.model       = sc.model;
            res.op          = "MUL_MAT";
            res.dtype       = ggml_type_name(sc.wtype);
            res.buffer      = ggml_backend_buft_name(chosen_buft);
            res.K           = sc.K;
            res.N           = sc.N;
            res.M           = sc.M;
            res.threads     = nth;
            res.block_bytes = (double) ggml_type_size(sc.wtype);
            res.n_blocks    = (double) (sc.K / ggml_blck_size(sc.wtype)) * (double) sc.N;
            res.n_weights   = (double) sc.K * (double) sc.N;
            res.total_bytes = data_bytes;
            res.ms          = compute_stats(ms_samples);
            res.cycles      = compute_stats(cyc_samples);
            res.gib_s       = compute_stats(gib_samples);
            res.cyc_per_block  = res.cycles.median / std::max(1.0, res.n_blocks);
            res.cyc_per_weight = res.cycles.median / std::max(1.0, res.n_weights);

            if (opts.verify && nth == active_threads[0] && sc.N <= 16384 && set_use_ref != nullptr) {
                std::vector<float> got((size_t) sc.N * (size_t) sc.M);
                ggml_backend_tensor_get(tdst, got.data(), 0, got.size() * sizeof(float));

                // Reference on host buffer with use_ref = true
                ggml_context * ctx_rw = ggml_init({ ggml_tensor_overhead() * 4, nullptr, true });
                ggml_tensor * rtw = ggml_new_tensor_2d(ctx_rw, sc.wtype, sc.K, sc.N);
                ggml_context * ctx_rg = ggml_init({ ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true });
                ggml_tensor * rta = ggml_new_tensor_2d(ctx_rg, GGML_TYPE_F32, sc.K, sc.M);
                ggml_tensor * rtdst = ggml_mul_mat(ctx_rg, rtw, rta);
                ggml_cgraph * rtgf = ggml_new_graph(ctx_rg);
                ggml_build_forward_expand(rtgf, rtdst);
                ggml_backend_buffer_t rbuf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_rw, buft_host);
                ggml_backend_buffer_t rbuf_g = ggml_backend_alloc_ctx_tensors_from_buft(ctx_rg, buft_host);
                ggml_backend_tensor_set(rtw, w_raw.data(), 0, q_bytes);
                ggml_backend_tensor_set(rta, a_f32.data(), 0, a_f32.size() * sizeof(float));
                set_use_ref(cpu_backend, true);
                ggml_backend_graph_compute(cpu_backend, rtgf);
                set_use_ref(cpu_backend, false);
                std::vector<float> ref(got.size());
                ggml_backend_tensor_get(rtdst, ref.data(), 0, ref.size() * sizeof(float));
                res.verified = true;
                check_f32_parity(got, ref, 2e-3, res.verify_ok, res.max_abs_err, res.rel_rmse);
                all_verify_ok &= res.verify_ok;
                ggml_backend_buffer_free(rbuf_g);
                ggml_backend_buffer_free(rbuf_w);
                ggml_free(ctx_rg);
                ggml_free(ctx_rw);
            }

            all_results.push_back(std::move(res));
            ggml_backend_buffer_free(buf_g);
            ggml_backend_buffer_free(buf_w);
            ggml_free(ctx_g);
            ggml_free(ctx_w);
        }
    }

    // FWHT-512 (Bonsai-2 Hadamard rotation: 580 blocks in 2B, 1157 blocks in 4B; M=1 & M=64)
    struct fwht_shape { const char * name; const char * model; int64_t n; int64_t nr; };
    std::vector<fwht_shape> fwht_cases = {
        { "fwht512_bonsai2b_m1",  "bonsai2-2b", 512, 4 * 1  }, // d=2048 -> 4x512 blocks per token
        { "fwht512_bonsai2b_m64", "bonsai2-2b", 512, 4 * 64 },
        { "fwht512_bonsai4b_m64", "bonsai2-4b", 512, 5 * 64 }, // d=2560 -> 5x512 blocks per token
    };
    for (const auto & fc : fwht_cases) {
        std::vector<int> active_threads;
        for (int nth : thread_list) {
            if (campaign_shape_matches(opts.shape_filter, fc.name, nth)) {
                active_threads.push_back(nth);
            }
        }
        if (active_threads.empty()) {
            continue;
        }
        std::vector<float> in_f32 = make_deterministic_f32((size_t) fc.n * (size_t) fc.nr, 0xF0070512u, false);
        for (int nth : active_threads) {
            if (set_n_threads) set_n_threads(cpu_backend, nth);
            ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true });
            ggml_tensor * rot = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, fc.n, fc.n);
            ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, fc.n, fc.nr);
            ggml_tensor * dst = ggml_mul_mat(ctx, rot, src);
            ggml_mul_mat_set_hint(dst, GGML_HINT_SRC0_IS_HADAMARD);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, dst);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft_host);
            ggml_backend_tensor_set(src, in_f32.data(), 0, in_f32.size() * sizeof(float));

            std::vector<double> ms_samples, cyc_samples, gib_samples;
            const double data_bytes = (double) in_f32.size() * sizeof(float) * 2.0;
            const int inner_iters = 64;
            for (int r = -warmup; r < reps; ++r) {
                const uint64_t t0 = now_ns();
                const uint64_t c0 = read_rdtscp();
                for (int it = 0; it < inner_iters; ++it) {
                    ggml_backend_graph_compute(cpu_backend, gf);
                }
                const uint64_t c1 = read_rdtscp();
                const uint64_t t1 = now_ns();
                if (r >= 0) {
                    const double dt_ns = (double) (t1 - t0) / (double) inner_iters;
                    ms_samples.push_back(dt_ns / 1e6);
                    cyc_samples.push_back((double) (c1 - c0) / (double) inner_iters);
                    gib_samples.push_back((data_bytes / (1024.0 * 1024.0 * 1024.0)) / (dt_ns / 1e9));
                }
            }

            campaign_case_result res;
            res.name = std::string(fc.name) + "_t" + std::to_string(nth);
            res.model = fc.model;
            res.op = "FWHT_512";
            res.dtype = "F32";
            res.buffer = ggml_backend_buft_name(buft_host);
            res.K = fc.n;
            res.N = fc.n;
            res.M = fc.nr;
            res.threads = nth;
            res.block_bytes = (double) (fc.n * sizeof(float));
            res.n_blocks = (double) fc.nr;
            res.n_weights = (double) (fc.n * fc.nr);
            res.total_bytes = data_bytes;
            res.ms = compute_stats(ms_samples);
            res.cycles = compute_stats(cyc_samples);
            res.gib_s = compute_stats(gib_samples);
            res.cyc_per_block = res.cycles.median / std::max(1.0, res.n_blocks);
            res.cyc_per_weight = res.cycles.median / std::max(1.0, res.n_weights);

            if (opts.verify && nth == active_threads[0]) {
                std::vector<float> got(in_f32.size());
                ggml_backend_tensor_get(dst, got.data(), 0, got.size() * sizeof(float));
                // Exact O(N log N) FWHT reference
                std::vector<float> ref = in_f32;
                const float inv_sqrt_n = 1.0f / std::sqrt((float) fc.n);
                for (int64_t r = 0; r < fc.nr; ++r) {
                    float * row = ref.data() + (size_t) r * (size_t) fc.n;
                    for (int64_t j = 0; j < fc.n; ++j) row[j] *= inv_sqrt_n;
                    for (int64_t len = 1; len < fc.n; len <<= 1) {
                        for (int64_t i = 0; i < fc.n; i += 2 * len) {
                            for (int64_t j = 0; j < len; ++j) {
                                const float u = row[i + j];
                                const float v = row[i + len + j];
                                row[i + j] = u + v;
                                row[i + len + j] = u - v;
                            }
                        }
                    }
                }
                res.verified = true;
                check_f32_parity(got, ref, 1e-5, res.verify_ok, res.max_abs_err, res.rel_rmse);
                all_verify_ok &= res.verify_ok;
            }

            all_results.push_back(std::move(res));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }

    // KVarN4 FlashAttention decode benchmark + materialized oracle parity check
    struct kvarn_shape { const char * name; const char * model; int head_dim; int n_q_heads; int n_kv_heads; int n_kv; };
    std::vector<kvarn_shape> kvarn_cases = {
        { "kvarn4_aion_d128_kv2048",   "aion-2.3b",  128, 24, 8, 2048 },
        { "kvarn4_bonsai_d256_kv2048", "bonsai2-2b", 256,  8, 2, 2048 },
    };
    for (const auto & kc : kvarn_cases) {
        std::vector<int> active_threads;
        for (int nth : thread_list) {
            if (campaign_shape_matches(opts.shape_filter, kc.name, nth)) {
                active_threads.push_back(nth);
            }
        }
        if (active_threads.empty()) {
            continue;
        }
        const int bits_k = 4, bits_v = 4, stage_groups = 3;
        const int record_dim = kc.head_dim == 64 ? 64 : 128;
        const int slices = kc.head_dim / record_dim;
        const int record_heads = kc.n_kv_heads * slices;
        const int k_rec_bytes = (int) llama_kvarn_make_record_layout(record_dim, bits_k, false).record_bytes;
        const int v_rec_bytes = (int) llama_kvarn_make_record_layout(record_dim, bits_v, true).record_bytes;
        const int groups = (kc.n_kv + 127) / 128;

        for (int nth : active_threads) {
            if (set_n_threads) set_n_threads(cpu_backend, nth);
            auto build_and_eval = [&](bool native_view, std::vector<float> * out_vec, bench_stats * out_ms, bench_stats * out_cyc, bench_stats * out_gib) {
                ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 64 + ggml_graph_overhead() * 2, nullptr, true });
                ggml_tensor * q_in     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kc.head_dim, kc.n_q_heads, 1, 1);
                ggml_tensor * q        = ggml_permute(ctx, ggml_kvarn_wht(ctx, q_in, kc.head_dim), 0, 2, 1, 3);
                ggml_tensor * idx      = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, kc.n_kv);
                ggml_tensor * cur_k    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, record_dim, record_heads, kc.n_kv);
                ggml_tensor * cur_v    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, record_dim, record_heads, kc.n_kv);
                ggml_tensor * k_stage  = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, record_dim, record_heads, 128 * stage_groups);
                ggml_tensor * v_stage  = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, record_dim, record_heads, 128 * stage_groups);
                ggml_tensor * k_rec    = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, k_rec_bytes, record_heads, groups);
                ggml_tensor * v_rec    = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, v_rec_bytes, record_heads, groups);
                ggml_tensor * stored_k = ggml_kvarn_store(ctx, cur_k, idx, k_stage, k_rec, bits_k, 16, false, stage_groups);
                ggml_tensor * stored_v = ggml_kvarn_store(ctx, cur_v, idx, v_stage, v_rec, bits_v, 16, true,  stage_groups);
                stored_k->op_params[3] = kc.n_kv;
                stored_v->op_params[3] = kc.n_kv;
                stored_k->op_params[5] = slices;
                stored_v->op_params[5] = slices;
                stored_k->op_params[9] = 1;
                stored_v->op_params[9] = 1;

                // Mirror KVarN stage metadata on k_stage/v_stage so decode graph gf does not re-run 2048-token store.
                k_stage->op_params[5] = slices;
                v_stage->op_params[5] = slices;
                k_stage->op_params[7] = stage_groups;
                v_stage->op_params[7] = stage_groups;
                k_stage->op_params[8] = stage_groups - 1;
                v_stage->op_params[8] = stage_groups - 1;
                k_stage->op_params[9] = 1;
                v_stage->op_params[9] = 1;

                ggml_tensor * k = native_view
                    ? ggml_kvarn_view(ctx, k_rec, k_stage, idx, kc.n_kv, 0, 1, bits_k, false, stage_groups)
                    : ggml_kvarn_materialize(ctx, k_rec, k_stage, idx, kc.n_kv, 0, 1, bits_k, false, stage_groups);
                ggml_tensor * v = native_view
                    ? ggml_kvarn_view(ctx, v_rec, v_stage, idx, kc.n_kv, 0, 1, bits_v, true,  stage_groups)
                    : ggml_kvarn_materialize(ctx, v_rec, v_stage, idx, kc.n_kv, 0, 1, bits_v, true,  stage_groups);
                if (!native_view) {
                    k->op_params[4] = 1;
                    v->op_params[4] = 1;
                    k->op_params[5] = slices;
                    v->op_params[5] = slices;
                }
                if (slices > 1) {
                    k = ggml_reshape_4d(ctx, k, kc.head_dim, kc.n_kv_heads, kc.n_kv, 1);
                    v = ggml_reshape_4d(ctx, v, kc.head_dim, kc.n_kv_heads, kc.n_kv, 1);
                }
                k = ggml_permute(ctx, k, 0, 2, 1, 3);
                v = ggml_permute(ctx, v, 0, 2, 1, 3);
                ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kc.n_kv, 1, 1, 1);
                ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f / std::sqrt((float) kc.head_dim), 0.0f, 0.0f);
                out->op_params[GGML_FLASH_ATTN_EXT_OP_PARAM_KVARN_DOMAIN] = GGML_FLASH_ATTN_EXT_KVARN_DOMAIN_ROTATED;
                ggml_prec_set_acc(out, GGML_PREC_F32);
                out = ggml_kvarn_wht(ctx, out, kc.head_dim);

                ggml_cgraph * gf_store = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf_store, stored_k);
                ggml_build_forward_expand(gf_store, stored_v);

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft_host);

                auto q_f = make_deterministic_f32((size_t) kc.head_dim * kc.n_q_heads, 0x4B560001u);
                auto k_f = make_deterministic_f32((size_t) record_dim * record_heads * kc.n_kv, 0x4B560002u);
                auto v_f = make_deterministic_f32((size_t) record_dim * record_heads * kc.n_kv, 0x4B560003u);
                for (size_t idx_v = 0; idx_v < v_f.size(); ++idx_v) {
                    v_f[idx_v] += 0.5f * std::sin((float) (idx_v % 17));
                }
                std::vector<int64_t> idx_v(kc.n_kv);
                for (int i = 0; i < kc.n_kv; ++i) idx_v[i] = i;
                std::vector<ggml_fp16_t> mask_f(kc.n_kv, ggml_fp32_to_fp16(0.0f));
                ggml_backend_tensor_set(q_in, q_f.data(), 0, q_f.size() * sizeof(float));
                ggml_backend_tensor_set(cur_k, k_f.data(), 0, k_f.size() * sizeof(float));
                ggml_backend_tensor_set(cur_v, v_f.data(), 0, v_f.size() * sizeof(float));
                ggml_backend_tensor_set(idx, idx_v.data(), 0, idx_v.size() * sizeof(int64_t));
                ggml_backend_tensor_set(mask, mask_f.data(), 0, mask_f.size() * sizeof(ggml_fp16_t));

                // Seal K/V records once before timing decode attention
                ggml_backend_graph_compute(cpu_backend, gf_store);

                if (out_ms && out_cyc && out_gib) {
                    const double bytes = (double) (k_rec_bytes + v_rec_bytes) * record_heads * groups;
                    const int inner_iters = 4;
                    std::vector<double> ms_v, cyc_v, gib_v;
                    for (int r = -warmup; r < reps; ++r) {
                        const uint64_t t0 = now_ns();
                        const uint64_t c0 = read_rdtscp();
                        for (int it = 0; it < inner_iters; ++it) {
                            ggml_backend_graph_compute(cpu_backend, gf);
                        }
                        const uint64_t c1 = read_rdtscp();
                        const uint64_t t1 = now_ns();
                        if (r >= 0) {
                            const double dt_ns = (double) (t1 - t0) / (double) inner_iters;
                            ms_v.push_back(dt_ns / 1e6);
                            cyc_v.push_back((double) (c1 - c0) / (double) inner_iters);
                            gib_v.push_back((bytes / (1024.0 * 1024.0 * 1024.0)) / (dt_ns / 1e9));
                        }
                    }
                    *out_ms  = compute_stats(ms_v);
                    *out_cyc = compute_stats(cyc_v);
                    *out_gib = compute_stats(gib_v);
                } else {
                    ggml_backend_graph_compute(cpu_backend, gf);
                }
                if (out_vec) {
                    out_vec->resize((size_t) kc.head_dim * kc.n_q_heads);
                    ggml_backend_tensor_get(out, out_vec->data(), 0, out_vec->size() * sizeof(float));
                }
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            };

            campaign_case_result res;
            res.name = std::string(kc.name) + "_t" + std::to_string(nth);
            res.model = kc.model;
            res.op = "KVARN4_FA";
            res.dtype = "kvarn4";
            res.buffer = ggml_backend_buft_name(buft_host);
            res.K = kc.head_dim;
            res.N = kc.n_kv;
            res.M = kc.n_q_heads;
            res.threads = nth;
            res.block_bytes = (double) (k_rec_bytes + v_rec_bytes);
            res.n_blocks = (double) (record_heads * groups);
            res.n_weights = (double) (kc.head_dim * kc.n_kv_heads * kc.n_kv);
            res.total_bytes = (double) (k_rec_bytes + v_rec_bytes) * record_heads * groups;

            std::vector<float> got_vec;
            build_and_eval(true, opts.verify ? &got_vec : nullptr, &res.ms, &res.cycles, &res.gib_s);
            res.cyc_per_block = res.cycles.median / std::max(1.0, res.n_blocks);
            res.cyc_per_weight = res.cycles.median / std::max(1.0, res.n_weights);

            if (opts.verify && nth == active_threads[0]) {
                std::vector<float> ref_vec;
                build_and_eval(false, &ref_vec, nullptr, nullptr, nullptr);
                res.verified = true;
                check_f32_parity(got_vec, ref_vec, 1e-2, res.verify_ok, res.max_abs_err, res.rel_rmse);
                all_verify_ok &= res.verify_ok;
            }
            all_results.push_back(std::move(res));
        }
    }

    if (all_results.empty()) {
        std::fprintf(stderr, "campaign-bench: shape filter '%s' matched 0 cases\n", opts.shape_filter.c_str());
        ggml_backend_free(cpu_backend);
        return 2;
    }

    auto print_raw_array = [](const std::vector<double> & vals, const char * fmt) {
        std::printf("[");
        for (size_t j = 0; j < vals.size(); ++j) {
            if (j) std::printf(", ");
            std::printf(fmt, vals[j]);
        }
        std::printf("]");
    };

    if (opts.json) {
        std::printf("{\n");
        std::printf("  \"tsc_ghz\": %.6f,\n", tsc_ghz);
        std::printf("  \"reps\": %d,\n", reps);
        std::printf("  \"warmup\": %d,\n", warmup);
        std::printf("  \"repack_enabled\": %s,\n", opts.repack ? "true" : "false");
        std::printf("  \"shape_filter\": \"%s\",\n", opts.shape_filter.c_str());
        std::printf("  \"verify_enabled\": %s,\n", opts.verify ? "true" : "false");
        std::printf("  \"all_verify_ok\": %s,\n", all_verify_ok ? "true" : "false");
        std::printf("  \"cases\": [\n");
        for (size_t i = 0; i < all_results.size(); ++i) {
            const auto & c = all_results[i];
            std::printf("    {\n");
            std::printf("      \"name\": \"%s\", \"model\": \"%s\", \"op\": \"%s\", \"dtype\": \"%s\", \"buffer\": \"%s\",\n",
                        c.name.c_str(), c.model.c_str(), c.op.c_str(), c.dtype.c_str(), c.buffer.c_str());
            std::printf("      \"K\": %lld, \"N\": %lld, \"M\": %lld, \"threads\": %d, \"n_blocks\": %.0f, \"n_weights\": %.0f, \"total_bytes\": %.0f,\n",
                        (long long) c.K, (long long) c.N, (long long) c.M, c.threads, c.n_blocks, c.n_weights, c.total_bytes);
            std::printf("      \"median_ms\": %.6f, \"iqr_ms\": %.6f, \"mad_ms\": %.6f, \"min_ms\": %.6f, \"max_ms\": %.6f, \"mean_ms\": %.6f,\n",
                        c.ms.median, c.ms.iqr, c.ms.mad, c.ms.min, c.ms.max, c.ms.mean);
            std::printf("      \"median_cycles\": %.1f, \"iqr_cycles\": %.1f, \"mad_cycles\": %.1f, \"min_cycles\": %.1f, \"max_cycles\": %.1f, \"cyc_per_block\": %.3f, \"cyc_per_weight\": %.4f,\n",
                        c.cycles.median, c.cycles.iqr, c.cycles.mad, c.cycles.min, c.cycles.max, c.cyc_per_block, c.cyc_per_weight);
            std::printf("      \"median_gib_s\": %.4f, \"iqr_gib_s\": %.4f, \"mad_gib_s\": %.4f, \"min_gib_s\": %.4f, \"max_gib_s\": %.4f, \"mean_gib_s\": %.4f,\n",
                        c.gib_s.median, c.gib_s.iqr, c.gib_s.mad, c.gib_s.min, c.gib_s.max, c.gib_s.mean);
            std::printf("      \"verified\": %s, \"verify_ok\": %s, \"max_abs_err\": %.6e, \"rel_rmse\": %.6e,\n",
                        c.verified ? "true" : "false", c.verify_ok ? "true" : "false", c.max_abs_err, c.rel_rmse);
            std::printf("      \"raw_ms\": "); print_raw_array(c.ms.raw, "%.6f"); std::printf(",\n");
            std::printf("      \"raw_cycles\": "); print_raw_array(c.cycles.raw, "%.1f"); std::printf(",\n");
            std::printf("      \"raw_gib_s\": "); print_raw_array(c.gib_s.raw, "%.4f"); std::printf("\n");
            std::printf("    }%s\n", (i + 1 < all_results.size()) ? "," : "");
        }
        std::printf("  ]\n}\n");
    } else {
        std::printf("\n=== Piledriver Campaign Shape Microbench (TSC=%.3f GHz, warmup=%d, reps=%d, repack=%d) ===\n",
                    tsc_ghz, warmup, reps, opts.repack);
        std::printf("  %-28s %-8s %-11s %5s %6s %4s %2s | %8s %7s %7s | %8s %7s %7s | %s\n",
                    "case", "dtype", "buf", "K", "N", "M", "T",
                    "med_ms", "iqr_ms", "GiB/s", "cyc/blk", "cyc/wt", "MAD", "verify");
        for (const auto & c : all_results) {
            char vbuf[48] = "-";
            if (c.verified) {
                std::snprintf(vbuf, sizeof(vbuf), "%s(%.1e)", c.verify_ok ? "OK" : "FAIL", c.rel_rmse);
            }
            std::printf("  %-28s %-8s %-11s %5lld %6lld %4lld %2d | %8.3f %7.3f %7.2f | %8.2f %7.3f %7.3f | %s\n",
                        c.name.c_str(), c.dtype.c_str(), c.buffer.c_str(),
                        (long long) c.K, (long long) c.N, (long long) c.M, c.threads,
                        c.ms.median, c.ms.iqr, c.gib_s.median,
                        c.cyc_per_block, c.cyc_per_weight, c.gib_s.mad, vbuf);
        }
    }

    ggml_backend_free(cpu_backend);
    return all_verify_ok ? 0 : 1;
}

// ============================================================================
// RW2 N-D Physical Tensor Layout & DRAM Row/Bank Conflict Lab (--rw2-dram-lab)
// ============================================================================

struct rw2_dram_lat_case {
    std::string name;
    std::string mode;
    size_t      stride_bytes = 64;
    bool        thp          = false;
    bool        colored      = false;
    bool        remote       = false;
    bench_stats ns;
    bench_stats cycles;
    double      conflict_ratio_vs_seq = 1.0;
    double      conflict_overhead_pct = 0.0;
};

struct rw2_dram_bw_case {
    std::string name;
    std::string layout;
    int         threads      = 1;
    bool        thp          = false;
    bench_stats gib_s;
    bench_stats ms;
    double      speedup_vs_baseline = 1.0;
};

static std::pair<bench_stats, bench_stats> bench_rw2_stride_chase(
        int32_t worker_pu,
        int32_t mem_node,
        int32_t touch_pu,
        size_t  bytes,
        size_t  stride_bytes,
        bool    random_perm,
        bool    colored_2d,
        bool    use_thp,
        int     warmup,
        int     reps) {
    const size_t slot_bytes = 64;
    const size_t total_lines = bytes / slot_bytes;
    uint64_t * buf = (uint64_t *) alloc_on_node(bytes, mem_node, touch_pu);
    if (!buf) {
        return {};
    }
#if defined(__linux__)
    madvise(buf, bytes, use_thp ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
#else
    (void) use_thp;
#endif

    std::vector<uint32_t> order;
    if (random_perm) {
        order.resize(total_lines);
        for (size_t i = 0; i < total_lines; ++i) order[i] = (uint32_t) i;
        uint64_t rng = 0x9e3779b97f4a7c15ULL;
        for (size_t i = total_lines - 1; i > 0; --i) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            size_t j = (size_t) ((rng >> 32) % i);
            std::swap(order[i], order[j]);
        }
    } else if (colored_2d) {
        // 2D 16x64B tile traversal with prime bank-color offset across pages to avoid 2^k bank thrashing
        const size_t step_lines = std::max<size_t>(1, stride_bytes / slot_bytes);
        const size_t n_visit = std::min<size_t>(total_lines, 131072);
        order.reserve(n_visit);
        for (size_t k = 0; k < n_visit; ++k) {
            const size_t tile = k / 16;
            const size_t row  = k % 16;
            const size_t color_line = ((tile * 7 + row * 13) % 16);
            const size_t idx = (tile * step_lines + row * 17 + color_line) % total_lines;
            order.push_back((uint32_t) idx);
        }
        // Deduplicate sequentially so cycle stays well-formed
        std::vector<uint8_t> seen(total_lines, 0);
        std::vector<uint32_t> uniq;
        uniq.reserve(order.size());
        for (uint32_t v : order) {
            if (!seen[v]) { seen[v] = 1; uniq.push_back(v); }
        }
        order.swap(uniq);
    } else {
        const size_t step_lines = std::max<size_t>(1, stride_bytes / slot_bytes);
        // Visit across all DRAM rows at fixed bank/row stride; wrap across shifted starts so working set > L3
        const size_t max_visits = std::min<size_t>(total_lines, 131072);
        order.reserve(max_visits);
        std::vector<uint8_t> seen(total_lines, 0);
        size_t start_line = 0;
        size_t pos = 0;
        while (order.size() < max_visits && start_line < step_lines) {
            if (!seen[pos]) {
                seen[pos] = 1;
                order.push_back((uint32_t) pos);
            }
            pos += step_lines;
            if (pos >= total_lines) {
                ++start_line;
                pos = start_line;
            }
        }
    }

    const size_t n_links = order.size();
    for (size_t i = 0; i + 1 < n_links; ++i) {
        buf[(size_t) order[i] * (slot_bytes / 8)] = (uint64_t) order[i + 1] * (slot_bytes / 8);
    }
    buf[(size_t) order[n_links - 1] * (slot_bytes / 8)] = (uint64_t) order[0] * (slot_bytes / 8);

    ggml_topology_cpuset orig;
    const bool have_orig = ggml_topology_get_thread_cpuset(&orig);
    ggml_topology_bind_thread_pu(worker_pu);

    const size_t steps = 500000;
    uint64_t idx = (uint64_t) order[0] * (slot_bytes / 8);
    for (size_t i = 0; i < 8192; ++i) idx = buf[idx];

    std::vector<double> ns_v, cyc_v;
    for (int r = -warmup; r < reps; ++r) {
        const uint64_t t0 = now_ns();
        const uint64_t c0 = read_rdtscp();
        for (size_t i = 0; i < steps; ++i) {
            idx = buf[idx];
        }
        const uint64_t c1 = read_rdtscp();
        const uint64_t t1 = now_ns();
        if (r >= 0) {
            ns_v.push_back((double) (t1 - t0) / (double) steps);
            cyc_v.push_back((double) (c1 - c0) / (double) steps);
        }
    }
    volatile uint64_t sink = idx;
    (void) sink;

    if (have_orig) ggml_topology_bind_thread_cpuset(&orig);
    free_buf(buf);
    return { compute_stats(ns_v), compute_stats(cyc_v) };
}

static int run_rw2_dram_lab(const std::vector<node_group> & nodes, const campaign_opts & opts) {
    const int reps = std::max(3, opts.reps);
    const int warmup = std::max(1, opts.warmup);
    const double tsc_ghz = calibrate_tsc_ghz();
    const size_t chase_bytes = 64ULL << 20; // 64 MiB > 24 MiB L3

    const int32_t local_pu = nodes[0].pus_1_per_cu[0];
    const int32_t local_node = nodes[0].node_id;
    const int32_t remote_node = (nodes.size() >= 3) ? nodes[2].node_id : nodes.back().node_id;

    struct lat_spec {
        const char * name;
        const char * mode;
        size_t stride;
        bool random_perm;
        bool colored;
        bool thp;
        int32_t mem_node;
        bool is_remote;
    };
    std::vector<lat_spec> lat_specs = {
        { "seq_row_hit_4k",        "seq_64B",       64,     false, false, false, local_node,  false },
        { "bank_conflict_64k_4k",  "stride_64KiB",  65536,  false, false, false, local_node,  false },
        { "bank_conflict_128k_4k", "stride_128KiB", 131072, false, false, false, local_node,  false },
        { "bank_conflict_64k_thp", "stride_64K_thp",65536,  false, false, true,  local_node,  false },
        { "colored_2d_tile_4k",    "colored_2d",    4096,   false, true,  false, local_node,  false },
        { "random_local_4k",       "random_4k",     64,     true,  false, false, local_node,  false },
        { "random_local_thp",      "random_thp",    64,     true,  false, true,  local_node,  false },
    };
    if (remote_node != local_node) {
        lat_specs.push_back({ "random_remote_4k", "remote_4k", 64, true, false, false, remote_node, true });
    }

    std::vector<rw2_dram_lat_case> lat_results;
    double seq_baseline_ns = 0.0;
    for (const auto & sp : lat_specs) {
        auto [st_ns, st_cyc] = bench_rw2_stride_chase(
            local_pu, sp.mem_node, local_pu, chase_bytes, sp.stride,
            sp.random_perm, sp.colored, sp.thp, warmup, reps);
        rw2_dram_lat_case c;
        c.name         = sp.name;
        c.mode         = sp.mode;
        c.stride_bytes = sp.stride;
        c.thp          = sp.thp;
        c.colored      = sp.colored;
        c.remote       = sp.is_remote;
        c.ns           = std::move(st_ns);
        c.cycles       = std::move(st_cyc);
        if (seq_baseline_ns <= 0.0) {
            seq_baseline_ns = std::max(1e-6, c.ns.median);
        }
        c.conflict_ratio_vs_seq = c.ns.median / seq_baseline_ns;
        c.conflict_overhead_pct = (c.conflict_ratio_vs_seq - 1.0) * 100.0;
        lat_results.push_back(std::move(c));
    }

    // Part B: Multi-Node Physical Tensor Layout Bandwidth Matrix
    const size_t stream_bytes = 64ULL << 20;
    const size_t alloc_bytes  = stream_bytes + 8192;
    std::vector<int32_t> pus;
    std::vector<int32_t> pu_nodes;
    for (const auto & ng : nodes) {
        for (int32_t pu : ng.pus_1_per_cu) {
            pus.push_back(pu);
            pu_nodes.push_back(ng.node_id);
        }
    }
    if (opts.threads > 0 && (size_t) opts.threads < pus.size()) {
        pus.resize((size_t) opts.threads);
        pu_nodes.resize((size_t) opts.threads);
    }

    auto run_bw_layout = [&](const char * name, const char * layout, int mode, bool use_thp, bool cross_node) -> rw2_dram_bw_case {
        const size_t nw = pus.size();
        std::vector<void *> bufs(nw, nullptr);
        for (size_t i = 0; i < nw; ++i) {
            const int32_t mnode = cross_node ? pu_nodes[(i + nw / 2) % nw] : pu_nodes[i];
            bufs[i] = alloc_on_node(alloc_bytes, mnode, pus[i]);
#if defined(__linux__)
            if (bufs[i]) {
                madvise(bufs[i], alloc_bytes, use_thp ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
            }
#endif
        }
        const int passes = 6;
        std::vector<double> gib_v, ms_v;
        for (int r = -warmup; r < reps; ++r) {
            std::atomic<int> ready{0};
            std::atomic<bool> go{false};
            std::vector<std::thread> ths;
            std::vector<uint64_t> sinks(nw, 0);
            for (size_t i = 0; i < nw; ++i) {
                ths.emplace_back([&, i]() {
                    ggml_topology_bind_thread_pu(pus[i]);
                    const size_t cu_offset = (mode == 2) ? ((i * 192ULL) & 4095ULL) : 0ULL;
                    const uint8_t * ptr = (const uint8_t *) bufs[i] + cu_offset;
                    ready.fetch_add(1, std::memory_order_release);
                    while (!go.load(std::memory_order_acquire)) {}
                    uint64_t s = 0;
                    for (int p = 0; p < passes; ++p) {
                        if (mode == 3) {
                            // N-D 16-row tiled access: 16 rows x 64B stride (1024B tile step)
                            const size_t tile_bytes = 1024;
                            for (size_t t0 = 0; t0 + tile_bytes <= stream_bytes; t0 += tile_bytes) {
                                for (size_t r0 = 0; r0 < 16; ++r0) {
                                    const uint64_t * q = (const uint64_t *) (ptr + t0 + r0 * 64);
                                    s += q[0] + q[4];
                                }
                            }
                        } else {
                            for (size_t off = 0; off < stream_bytes; off += 64) {
                                const uint64_t * q = (const uint64_t *) (ptr + off);
                                s += q[0] + q[1] + q[2] + q[3] + q[4] + q[5] + q[6] + q[7];
                            }
                        }
                    }
                    sinks[i] = s;
                });
            }
            while (ready.load(std::memory_order_acquire) < (int) nw) {}
            const uint64_t t0 = now_ns();
            go.store(true, std::memory_order_release);
            for (auto & th : ths) th.join();
            const uint64_t t1 = now_ns();
            if (r >= 0) {
                const double dt_s = (double) (t1 - t0) * 1e-9;
                const double bytes_moved = (double) nw * (double) stream_bytes * (double) passes;
                const double gib = bytes_moved / (1024.0 * 1024.0 * 1024.0);
                gib_v.push_back(gib / dt_s);
                ms_v.push_back(dt_s * 1000.0);
            }
        }
        for (void * b : bufs) free_buf(b);

        rw2_dram_bw_case c;
        c.name    = name;
        c.layout  = layout;
        c.threads = (int) nw;
        c.thp     = use_thp;
        c.gib_s   = compute_stats(gib_v);
        c.ms      = compute_stats(ms_v);
        return c;
    };

    std::vector<rw2_dram_bw_case> bw_results;
    bw_results.push_back(run_bw_layout("baseline_4k",       "row_major_4k",    0, false, false));
    bw_results.push_back(run_bw_layout("thp_2m",            "row_major_thp",   0, true,  false));
    bw_results.push_back(run_bw_layout("bank_colored_cu",   "cu_bank_colored", 2, false, false));
    bw_results.push_back(run_bw_layout("nd_tiled_16row",    "nd_16row_tile",   3, false, false));
    if (nodes.size() >= 2) {
        bw_results.push_back(run_bw_layout("remote_cross_node", "cross_node_4k", 0, false, true));
    }
    const double base_bw = std::max(1e-6, bw_results[0].gib_s.median);
    for (auto & c : bw_results) {
        c.speedup_vs_baseline = c.gib_s.median / base_bw;
    }

    auto print_raw = [](const std::vector<double> & vals, const char * fmt) {
        std::printf("[");
        for (size_t j = 0; j < vals.size(); ++j) {
            if (j) std::printf(", ");
            std::printf(fmt, vals[j]);
        }
        std::printf("]");
    };

    if (opts.json) {
        std::printf("{\n");
        std::printf("  \"suite\": \"rw2_dram_lab\",\n");
        std::printf("  \"tsc_ghz\": %.6f,\n", tsc_ghz);
        std::printf("  \"reps\": %d, \"warmup\": %d, \"n_nodes\": %zu,\n", reps, warmup, nodes.size());
        std::printf("  \"latency_cases\": [\n");
        for (size_t i = 0; i < lat_results.size(); ++i) {
            const auto & c = lat_results[i];
            std::printf("    {\"name\":\"%s\",\"mode\":\"%s\",\"stride_bytes\":%zu,\"thp\":%s,\"colored\":%s,\"remote\":%s,"
                        "\"median_ns\":%.4f,\"iqr_ns\":%.4f,\"mad_ns\":%.4f,\"median_cycles\":%.2f,"
                        "\"conflict_ratio_vs_seq\":%.4f,\"conflict_overhead_pct\":%.2f,\"raw_ns\":",
                        c.name.c_str(), c.mode.c_str(), c.stride_bytes,
                        c.thp ? "true" : "false", c.colored ? "true" : "false", c.remote ? "true" : "false",
                        c.ns.median, c.ns.iqr, c.ns.mad, c.cycles.median,
                        c.conflict_ratio_vs_seq, c.conflict_overhead_pct);
            print_raw(c.ns.raw, "%.4f");
            std::printf("}%s\n", (i + 1 < lat_results.size()) ? "," : "");
        }
        std::printf("  ],\n");
        std::printf("  \"bandwidth_cases\": [\n");
        for (size_t i = 0; i < bw_results.size(); ++i) {
            const auto & c = bw_results[i];
            std::printf("    {\"name\":\"%s\",\"layout\":\"%s\",\"threads\":%d,\"thp\":%s,"
                        "\"median_gib_s\":%.4f,\"iqr_gib_s\":%.4f,\"mad_gib_s\":%.4f,"
                        "\"median_ms\":%.4f,\"speedup_vs_baseline\":%.4f,\"raw_gib_s\":",
                        c.name.c_str(), c.layout.c_str(), c.threads, c.thp ? "true" : "false",
                        c.gib_s.median, c.gib_s.iqr, c.gib_s.mad, c.ms.median, c.speedup_vs_baseline);
            print_raw(c.gib_s.raw, "%.4f");
            std::printf("}%s\n", (i + 1 < bw_results.size()) ? "," : "");
        }
        std::printf("  ]\n}\n");
    } else {
        std::printf("\n=== RW2 DRAM Row/Bank Conflict & Hugepage Latency Lab (TSC=%.3f GHz, N=%d) ===\n", tsc_ghz, reps);
        std::printf("  %-24s %-15s %7s %8s %7s %8s %9s\n",
                    "case", "mode", "med_ns", "iqr_ns", "cyc", "ratio", "overhd%");
        for (const auto & c : lat_results) {
            std::printf("  %-24s %-15s %7.2f %8.2f %7.1f %8.3fx %+8.1f%%\n",
                        c.name.c_str(), c.mode.c_str(), c.ns.median, c.ns.iqr,
                        c.cycles.median, c.conflict_ratio_vs_seq, c.conflict_overhead_pct);
        }
        std::printf("\n=== RW2 Multi-Node Physical Tensor Layout Bandwidth Matrix ===\n");
        std::printf("  %-22s %-16s %3s | %8s %7s %7s | %8s\n",
                    "case", "layout", "T", "GiB/s", "IQR", "MAD", "vs_base");
        for (const auto & c : bw_results) {
            std::printf("  %-22s %-16s %3d | %8.2f %7.2f %7.2f | %7.3fx\n",
                        c.name.c_str(), c.layout.c_str(), c.threads,
                        c.gib_s.median, c.gib_s.iqr, c.gib_s.mad, c.speedup_vs_baseline);
        }
    }
    return 0;
}

// ============================================================================
// RW2 Geometric C-14 vs C-27 Ternary LUT & Shape Lab (--rw2-ternary-lab)
// ============================================================================

struct rw2_lut_bench_result {
    std::string name;
    std::string scheme;
    std::string act_type;
    int64_t     K = 0;
    size_t      lut_entries_per_row = 0;
    size_t      bytes_per_entry     = 0;
    size_t      l1d_footprint_bytes = 0;
    double      l1d_pct_16k         = 0.0;
    bench_stats us;
    bench_stats cycles;
    double      cyc_per_group = 0.0;
};

static inline void rw2_build_c27_lut_q8_0_ref(const block_q8_0 * a, int nb_q8, wukong_c27_triplet_lut * lut) {
    int out = 0;
    for (int b = 0; b < nb_q8; ++b) {
        const int8_t * qs = a[b].qs;
        for (int k = 0; k < 10; ++k) {
            const int16_t a0 = qs[k * 3], a1 = qs[k * 3 + 1], a2 = qs[k * 3 + 2];
            for (int t2 = 0; t2 < 3; ++t2) {
                for (int t1 = 0; t1 < 3; ++t1) {
                    for (int t0 = 0; t0 < 3; ++t0) {
                        const int idx = t0 + 3 * t1 + 9 * t2;
                        const int16_t v = (int16_t) ((t0 - 1) * a0 + (t1 - 1) * a1 + (t2 - 1) * a2);
                        lut[out].lo[idx] = (uint8_t) (v & 0xFF);
                        lut[out].hi[idx] = (uint8_t) ((uint16_t) v >> 8);
                    }
                }
            }
            ++out;
        }
        const int16_t a0 = qs[30], a1 = qs[31];
        for (int t1 = 0; t1 < 3; ++t1) {
            for (int t0 = 0; t0 < 3; ++t0) {
                const int idx = t0 + 3 * t1;
                const int16_t v = (int16_t) ((t0 - 1) * a0 + (t1 - 1) * a1);
                lut[out].lo[idx] = (uint8_t) (v & 0xFF);
                lut[out].hi[idx] = (uint8_t) ((uint16_t) v >> 8);
            }
        }
        ++out;
    }
}

// C-14 symmetric 14-entry triplet LUT (16-byte lo + 16-byte hi = 32 bytes/triplet = half C-27 L1D footprint)
struct rw2_c14_triplet_lut {
    uint8_t lo[16];
    uint8_t hi[16];
};

static inline void rw2_build_c14_lut_q8_0_ref(const block_q8_0 * a, int nb_q8, rw2_c14_triplet_lut * lut) {
    int out = 0;
    for (int b = 0; b < nb_q8; ++b) {
        const int8_t * qs = a[b].qs;
        for (int k = 0; k < 10; ++k) {
            const int16_t a0 = qs[k * 3], a1 = qs[k * 3 + 1], a2 = qs[k * 3 + 2];
            // 13 positive-hemisphere states + 0 = 14 entries (fits in 1x XMM per lo/hi)
            const int16_t vals[14] = {
                0,
                a0,
                a1,
                a2,
                (int16_t) (a0 + a1),
                (int16_t) (a0 - a1),
                (int16_t) (a0 + a2),
                (int16_t) (a0 - a2),
                (int16_t) (a1 + a2),
                (int16_t) (a1 - a2),
                (int16_t) (a0 + a1 + a2),
                (int16_t) (a0 + a1 - a2),
                (int16_t) (a0 - a1 + a2),
                (int16_t) (a0 - a1 - a2),
            };
            for (int i = 0; i < 14; ++i) {
                lut[out].lo[i] = (uint8_t) (vals[i] & 0xFF);
                lut[out].hi[i] = (uint8_t) ((uint16_t) vals[i] >> 8);
            }
            lut[out].lo[14] = lut[out].lo[15] = 0;
            lut[out].hi[14] = lut[out].hi[15] = 0;
            ++out;
        }
        const int16_t a0 = qs[30], a1 = qs[31];
        const int16_t tail[5] = { 0, a0, a1, (int16_t) (a0 + a1), (int16_t) (a0 - a1) };
        for (int i = 0; i < 5; ++i) {
            lut[out].lo[i] = (uint8_t) (tail[i] & 0xFF);
            lut[out].hi[i] = (uint8_t) ((uint16_t) tail[i] >> 8);
        }
        ++out;
    }
}

static int run_rw2_ternary_lab(const campaign_opts & opts) {
    ggml_backend_load_all();
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        std::fprintf(stderr, "rw2-ternary-lab: no CPU backend device available\n");
        return 1;
    }
    ggml_backend_t cpu_backend = ggml_backend_dev_init(cpu_dev, nullptr);
    if (!cpu_backend) {
        std::fprintf(stderr, "rw2-ternary-lab: failed to init CPU backend\n");
        return 1;
    }
    ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
    auto set_n_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_set_n_threads");
    using set_use_ref_fn_t = void (*)(ggml_backend_t, bool);
    auto set_use_ref = (set_use_ref_fn_t) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_cpu_set_use_ref");
    auto get_extra_bufts = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");

    ggml_backend_buffer_type_t buft_host = ggml_backend_dev_buffer_type(cpu_dev);
    ggml_backend_buffer_type_t buft_repack = nullptr;
    if (get_extra_bufts) {
        ggml_backend_buffer_type_t * extra = get_extra_bufts(cpu_dev);
        for (int i = 0; extra && extra[i] != nullptr; ++i) {
            const char * bname = ggml_backend_buft_name(extra[i]);
            if (bname && std::strstr(bname, "REPACK") != nullptr) {
                buft_repack = extra[i];
                break;
            }
        }
    }

    const int reps = std::max(3, opts.reps);
    const int warmup = std::max(1, opts.warmup);
    const double tsc_ghz = calibrate_tsc_ghz();
    const char * env_mode = std::getenv("BEEHIVE_TERNARY_MODE");
    const char * env_repack = std::getenv("GGML_WUKONG_TERNARY");

    // 1. LUT Build Cost & L1D Footprint Microbenchmarks (C-27 vs C-14 analytical geometry)
    std::vector<rw2_lut_bench_result> lut_results;
    for (int64_t K : { 2048LL, 2560LL, 6144LL, 9216LL }) {
        const int nb_q8 = (int) (K / QK8_0);
        const size_t n_triplets = (size_t) nb_q8 * 11;
        std::vector<block_q8_0> act((size_t) nb_q8);
        for (int b = 0; b < nb_q8; ++b) {
            act[b].d = ggml_fp32_to_fp16(0.05f);
            for (int j = 0; j < QK8_0; ++j) act[b].qs[j] = (int8_t) ((b * 7 + j * 13) % 127 - 63);
        }
        std::vector<wukong_c27_triplet_lut> lut27(n_triplets);
        std::vector<rw2_c14_triplet_lut>    lut14(n_triplets);
        volatile uint8_t sink = 0;

        auto bench_lut = [&](const char * label, const char * scheme, size_t entry_bytes, auto && fn, auto * out_ptr) {
            const int inner = 128;
            std::vector<double> us_v, cyc_v;
            for (int r = -warmup; r < reps; ++r) {
                const uint64_t t0 = now_ns();
                const uint64_t c0 = read_rdtscp();
                for (int it = 0; it < inner; ++it) {
                    fn();
                    sink ^= out_ptr[0].lo[0];
                }
                const uint64_t c1 = read_rdtscp();
                const uint64_t t1 = now_ns();
                if (r >= 0) {
                    us_v.push_back((double) (t1 - t0) / (double) inner / 1e3);
                    cyc_v.push_back((double) (c1 - c0) / (double) inner);
                }
            }
            rw2_lut_bench_result lr;
            lr.name = std::string(label) + "_k" + std::to_string(K);
            lr.scheme = scheme;
            lr.act_type = "Q8_0";
            lr.K = K;
            lr.lut_entries_per_row = n_triplets;
            lr.bytes_per_entry = entry_bytes;
            lr.l1d_footprint_bytes = n_triplets * entry_bytes;
            lr.l1d_pct_16k = 100.0 * (double) lr.l1d_footprint_bytes / 16384.0;
            lr.us = compute_stats(us_v);
            lr.cycles = compute_stats(cyc_v);
            lr.cyc_per_group = lr.cycles.median / (double) (K / 128);
            lut_results.push_back(std::move(lr));
        };

        bench_lut("lut_c27", "C-27", sizeof(wukong_c27_triplet_lut),
                  [&]() { rw2_build_c27_lut_q8_0_ref(act.data(), nb_q8, lut27.data()); }, lut27.data());
        bench_lut("lut_c14", "C-14", sizeof(rw2_c14_triplet_lut),
                  [&]() { rw2_build_c14_lut_q8_0_ref(act.data(), nb_q8, lut14.data()); }, lut14.data());
        (void) sink;
    }

    // 2. Backend Shape Matrix across PTQ1_0, TQ1_0, TQ2_0 (M=1, 16, 64)
    struct t_shape {
        const char * name;
        const char * model;
        ggml_type wtype;
        int64_t K;
        int64_t N;
        int64_t M;
    };
    std::vector<t_shape> shapes = {
        { "ptq1_2b_qkv_m1",  "bonsai2-2b", GGML_TYPE_PTQ1_0, 2048, 6144, 1  },
        { "ptq1_2b_qkv_m16", "bonsai2-2b", GGML_TYPE_PTQ1_0, 2048, 6144, 16 },
        { "ptq1_2b_qkv_m64", "bonsai2-2b", GGML_TYPE_PTQ1_0, 2048, 6144, 64 },
        { "ptq1_2b_dn_m1",   "bonsai2-2b", GGML_TYPE_PTQ1_0, 6144, 2048, 1  },
        { "ptq1_4b_ffn_m1",  "bonsai2-4b", GGML_TYPE_PTQ1_0, 2560, 9216, 1  },
        { "ptq1_4b_ffn_m16", "bonsai2-4b", GGML_TYPE_PTQ1_0, 2560, 9216, 16 },
        { "ptq1_4b_ffn_m64", "bonsai2-4b", GGML_TYPE_PTQ1_0, 2560, 9216, 64 },
        { "tq1_2b_qkv_m1",   "tq1-2b",     GGML_TYPE_TQ1_0,  2048, 6144, 1  },
        { "tq1_2b_qkv_m16",  "tq1-2b",     GGML_TYPE_TQ1_0,  2048, 6144, 16 },
        { "tq1_2b_qkv_m64",  "tq1-2b",     GGML_TYPE_TQ1_0,  2048, 6144, 64 },
        { "tq1_4b_ffn_m1",   "tq1-4b",     GGML_TYPE_TQ1_0,  2560, 9216, 1  },
        { "tq1_4b_ffn_m16",  "tq1-4b",     GGML_TYPE_TQ1_0,  2560, 9216, 16 },
        { "tq1_4b_ffn_m64",  "tq1-4b",     GGML_TYPE_TQ1_0,  2560, 9216, 64 },
        { "tq2_2b_qkv_m1",   "tq2-2b",     GGML_TYPE_TQ2_0,  2048, 6144, 1  },
        { "tq2_2b_qkv_m16",  "tq2-2b",     GGML_TYPE_TQ2_0,  2048, 6144, 16 },
        { "tq2_2b_qkv_m64",  "tq2-2b",     GGML_TYPE_TQ2_0,  2048, 6144, 64 },
        { "tq2_4b_ffn_m1",   "tq2-4b",     GGML_TYPE_TQ2_0,  2560, 9216, 1  },
        { "tq2_4b_ffn_m16",  "tq2-4b",     GGML_TYPE_TQ2_0,  2560, 9216, 16 },
        { "tq2_4b_ffn_m64",  "tq2-4b",     GGML_TYPE_TQ2_0,  2560, 9216, 64 },
    };
    const int max_hw_threads = (int) std::max(1u, std::thread::hardware_concurrency());
    const int nth = (opts.threads > 0) ? opts.threads : ((max_hw_threads >= 8) ? 8 : max_hw_threads);
    if (set_n_threads) set_n_threads(cpu_backend, nth);

    std::vector<campaign_case_result> mm_results;
    bool all_verify_ok = true;
    for (const auto & sc : shapes) {
        if (!campaign_shape_matches(opts.shape_filter, sc.name, nth)) continue;
        const size_t q_bytes = ggml_row_size(sc.wtype, sc.K) * (size_t) sc.N;
        std::vector<float> w_f32 = make_deterministic_f32((size_t) sc.K * (size_t) sc.N, 0xA10E0001u + (uint32_t) sc.N, true);
        std::vector<uint8_t> w_raw(q_bytes);
        ggml_quantize_chunk(sc.wtype, w_f32.data(), w_raw.data(), 0, sc.N, sc.K, nullptr);
        std::vector<float> a_f32 = make_deterministic_f32((size_t) sc.K * (size_t) sc.M, 0xB05A1002u + (uint32_t) sc.M, false);

        ggml_backend_buffer_type_t chosen_buft = buft_host;
        ggml_context * ctx_w = ggml_init({ ggml_tensor_overhead() * 4, nullptr, true });
        ggml_tensor * tw = ggml_new_tensor_2d(ctx_w, sc.wtype, sc.K, sc.N);
        ggml_context * ctx_g = ggml_init({ ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true });
        ggml_tensor * ta = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, sc.K, sc.M);
        ggml_tensor * tdst = ggml_mul_mat(ctx_g, tw, ta);
        ggml_cgraph * tgf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(tgf, tdst);

        ggml_backend_buffer_t buf_w = nullptr;
        if (opts.repack && buft_repack) {
            buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, buft_repack);
            if (buf_w && ggml_backend_dev_supports_op(cpu_dev, tdst)) {
                chosen_buft = buft_repack;
            } else {
                if (buf_w) { ggml_backend_buffer_free(buf_w); buf_w = nullptr; }
                ggml_free(ctx_g); ggml_free(ctx_w);
                ctx_w = ggml_init({ ggml_tensor_overhead() * 4, nullptr, true });
                tw = ggml_new_tensor_2d(ctx_w, sc.wtype, sc.K, sc.N);
                ctx_g = ggml_init({ ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true });
                ta = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, sc.K, sc.M);
                tdst = ggml_mul_mat(ctx_g, tw, ta);
                tgf = ggml_new_graph(ctx_g);
                ggml_build_forward_expand(tgf, tdst);
            }
        }
        if (!buf_w) {
            buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, buft_host);
            chosen_buft = buft_host;
        }
        ggml_backend_buffer_t buf_g = ggml_backend_alloc_ctx_tensors_from_buft(ctx_g, buft_host);
        ggml_backend_tensor_set(tw, w_raw.data(), 0, q_bytes);
        ggml_backend_tensor_set(ta, a_f32.data(), 0, a_f32.size() * sizeof(float));

        const double data_bytes = (double) q_bytes + (double) a_f32.size() * sizeof(float) + (double) (sc.N * sc.M) * sizeof(float);
        const int inner_iters = (sc.M == 1) ? 16 : 4;
        std::vector<double> ms_v, cyc_v, gib_v;
        for (int r = -warmup; r < reps; ++r) {
            const uint64_t t0 = now_ns();
            const uint64_t c0 = read_rdtscp();
            for (int it = 0; it < inner_iters; ++it) ggml_backend_graph_compute(cpu_backend, tgf);
            const uint64_t c1 = read_rdtscp();
            const uint64_t t1 = now_ns();
            if (r >= 0) {
                const double dt_ns = (double) (t1 - t0) / (double) inner_iters;
                ms_v.push_back(dt_ns / 1e6);
                cyc_v.push_back((double) (c1 - c0) / (double) inner_iters);
                gib_v.push_back((data_bytes / (1024.0 * 1024.0 * 1024.0)) / (dt_ns / 1e9));
            }
        }

        campaign_case_result res;
        res.name = std::string(sc.name) + "_t" + std::to_string(nth);
        res.model = sc.model;
        res.op = "MUL_MAT";
        res.dtype = ggml_type_name(sc.wtype);
        res.buffer = ggml_backend_buft_name(chosen_buft);
        res.K = sc.K; res.N = sc.N; res.M = sc.M; res.threads = nth;
        res.block_bytes = (double) ggml_type_size(sc.wtype);
        res.n_blocks = (double) (sc.K / ggml_blck_size(sc.wtype)) * (double) sc.N;
        res.n_weights = (double) sc.K * (double) sc.N;
        res.total_bytes = data_bytes;
        res.ms = compute_stats(ms_v);
        res.cycles = compute_stats(cyc_v);
        res.gib_s = compute_stats(gib_v);
        res.cyc_per_block = res.cycles.median / std::max(1.0, res.n_blocks);
        res.cyc_per_weight = res.cycles.median / std::max(1.0, res.n_weights);

        if (opts.verify && set_use_ref != nullptr) {
            std::vector<float> got((size_t) sc.N * (size_t) sc.M);
            ggml_backend_tensor_get(tdst, got.data(), 0, got.size() * sizeof(float));

            ggml_context * ctx_rw = ggml_init({ ggml_tensor_overhead() * 4, nullptr, true });
            ggml_tensor * rtw = ggml_new_tensor_2d(ctx_rw, sc.wtype, sc.K, sc.N);
            ggml_context * ctx_rg = ggml_init({ ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true });
            ggml_tensor * rta = ggml_new_tensor_2d(ctx_rg, GGML_TYPE_F32, sc.K, sc.M);
            ggml_tensor * rtdst = ggml_mul_mat(ctx_rg, rtw, rta);
            ggml_cgraph * rtgf = ggml_new_graph(ctx_rg);
            ggml_build_forward_expand(rtgf, rtdst);
            ggml_backend_buffer_t rbuf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_rw, buft_host);
            ggml_backend_buffer_t rbuf_g = ggml_backend_alloc_ctx_tensors_from_buft(ctx_rg, buft_host);
            ggml_backend_tensor_set(rtw, w_raw.data(), 0, q_bytes);
            ggml_backend_tensor_set(rta, a_f32.data(), 0, a_f32.size() * sizeof(float));
            set_use_ref(cpu_backend, true);
            ggml_backend_graph_compute(cpu_backend, rtgf);
            set_use_ref(cpu_backend, false);
            std::vector<float> ref(got.size());
            ggml_backend_tensor_get(rtdst, ref.data(), 0, ref.size() * sizeof(float));
            res.verified = true;
            check_f32_parity(got, ref, 2e-3, res.verify_ok, res.max_abs_err, res.rel_rmse);
            all_verify_ok &= res.verify_ok;
            ggml_backend_buffer_free(rbuf_g);
            ggml_backend_buffer_free(rbuf_w);
            ggml_free(ctx_rg);
            ggml_free(ctx_rw);
        }

        mm_results.push_back(std::move(res));
        ggml_backend_buffer_free(buf_g);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx_g);
        ggml_free(ctx_w);
    }

    auto print_raw = [](const std::vector<double> & vals, const char * fmt) {
        std::printf("[");
        for (size_t j = 0; j < vals.size(); ++j) {
            if (j) std::printf(", ");
            std::printf(fmt, vals[j]);
        }
        std::printf("]");
    };

    if (opts.json) {
        std::printf("{\n");
        std::printf("  \"suite\": \"rw2_ternary_lab\",\n");
        std::printf("  \"tsc_ghz\": %.6f, \"threads\": %d, \"reps\": %d, \"warmup\": %d,\n", tsc_ghz, nth, reps, warmup);
        std::printf("  \"beehive_ternary_mode\": \"%s\", \"ggml_wukong_ternary\": \"%s\",\n",
                    env_mode ? env_mode : "auto", env_repack ? env_repack : "auto");
        std::printf("  \"all_verify_ok\": %s,\n", all_verify_ok ? "true" : "false");
        std::printf("  \"lut_build_cases\": [\n");
        for (size_t i = 0; i < lut_results.size(); ++i) {
            const auto & lr = lut_results[i];
            std::printf("    {\"name\":\"%s\",\"scheme\":\"%s\",\"act_type\":\"%s\",\"K\":%lld,"
                        "\"lut_entries_per_row\":%zu,\"bytes_per_entry\":%zu,\"l1d_footprint_bytes\":%zu,"
                        "\"l1d_pct_16k\":%.2f,\"median_us\":%.4f,\"iqr_us\":%.4f,\"mad_us\":%.4f,"
                        "\"median_cycles\":%.1f,\"cyc_per_128w_group\":%.2f,\"raw_us\":",
                        lr.name.c_str(), lr.scheme.c_str(), lr.act_type.c_str(), (long long) lr.K,
                        lr.lut_entries_per_row, lr.bytes_per_entry, lr.l1d_footprint_bytes, lr.l1d_pct_16k,
                        lr.us.median, lr.us.iqr, lr.us.mad, lr.cycles.median, lr.cyc_per_group);
            print_raw(lr.us.raw, "%.4f");
            std::printf("}%s\n", (i + 1 < lut_results.size()) ? "," : "");
        }
        std::printf("  ],\n");
        std::printf("  \"cases\": [\n");
        for (size_t i = 0; i < mm_results.size(); ++i) {
            const auto & c = mm_results[i];
            std::printf("    {\"name\":\"%s\",\"model\":\"%s\",\"dtype\":\"%s\",\"buffer\":\"%s\","
                        "\"K\":%lld,\"N\":%lld,\"M\":%lld,\"threads\":%d,"
                        "\"median_ms\":%.6f,\"iqr_ms\":%.6f,\"mad_ms\":%.6f,"
                        "\"median_cycles\":%.1f,\"cyc_per_block\":%.3f,\"cyc_per_weight\":%.4f,"
                        "\"median_gib_s\":%.4f,\"verified\":%s,\"verify_ok\":%s,\"rel_rmse\":%.6e,\"raw_ms\":",
                        c.name.c_str(), c.model.c_str(), c.dtype.c_str(), c.buffer.c_str(),
                        (long long) c.K, (long long) c.N, (long long) c.M, c.threads,
                        c.ms.median, c.ms.iqr, c.ms.mad,
                        c.cycles.median, c.cyc_per_block, c.cyc_per_weight,
                        c.gib_s.median, c.verified ? "true" : "false", c.verify_ok ? "true" : "false", c.rel_rmse);
            print_raw(c.ms.raw, "%.6f");
            std::printf("}%s\n", (i + 1 < mm_results.size()) ? "," : "");
        }
        std::printf("  ]\n}\n");
    } else {
        std::printf("\n=== RW2 Geometric C-14 vs C-27 LUT Build & L1D Footprint (TSC=%.3f GHz) ===\n", tsc_ghz);
        std::printf("  %-18s %-6s %5s %8s %9s %8s | %8s %7s %8s\n",
                    "case", "scheme", "K", "entries", "l1d_bytes", "%16KiB", "med_us", "iqr_us", "cyc/128w");
        for (const auto & lr : lut_results) {
            std::printf("  %-18s %-6s %5lld %8zu %9zu %7.1f%% | %8.3f %7.3f %8.1f\n",
                        lr.name.c_str(), lr.scheme.c_str(), (long long) lr.K,
                        lr.lut_entries_per_row, lr.l1d_footprint_bytes, lr.l1d_pct_16k,
                        lr.us.median, lr.us.iqr, lr.cyc_per_group);
        }
        std::printf("\n=== RW2 Ternary Matrix (BEEHIVE_TERNARY_MODE=%s, GGML_WUKONG_TERNARY=%s, T=%d) ===\n",
                    env_mode ? env_mode : "auto", env_repack ? env_repack : "auto", nth);
        std::printf("  %-20s %-8s %-11s %5s %6s %4s | %8s %7s %7s %8s | %s\n",
                    "case", "dtype", "buf", "K", "N", "M", "med_ms", "iqr_ms", "GiB/s", "cyc/wt", "verify");
        for (const auto & c : mm_results) {
            char vbuf[32] = "-";
            if (c.verified) std::snprintf(vbuf, sizeof(vbuf), "%s(%.1e)", c.verify_ok ? "OK" : "FAIL", c.rel_rmse);
            std::printf("  %-20s %-8s %-11s %5lld %6lld %4lld | %8.3f %7.3f %7.2f %8.3f | %s\n",
                        c.name.c_str(), c.dtype.c_str(), c.buffer.c_str(),
                        (long long) c.K, (long long) c.N, (long long) c.M,
                        c.ms.median, c.ms.iqr, c.gib_s.median, c.cyc_per_weight, vbuf);
        }
    }
    ggml_backend_free(cpu_backend);
    return all_verify_ok ? 0 : 1;
}

} // namespace

int main(int argc, char ** argv) {
    bool run_lab = false;
    bool run_xop = false;
    bool run_campaign = false;
    bool run_dram = false;
    bool run_rw2_dram = false;
    bool run_rw2_ternary = false;
    dram_probe::probe_opts dopts;
    campaign_opts copts;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--piledriver-lab") == 0) run_lab = true;
        else if (std::strcmp(argv[i], "--xop-lab") == 0)   run_xop = true;
        else if (std::strcmp(argv[i], "--campaign-bench") == 0) run_campaign = true;
        else if (std::strcmp(argv[i], "--dram-map") == 0)  run_dram = true;
        else if (std::strcmp(argv[i], "--dram-info") == 0 || std::strcmp(argv[i], "--dram-info-only") == 0) {
            run_dram = true;
            dopts.info_only = true;
        }
        else if (std::strcmp(argv[i], "--dram-page") == 0 && i + 1 < argc) {
            const char * pm = argv[++i];
            if (std::strcmp(pm, "4k") == 0) dopts.page_mode = 0;
            else if (std::strcmp(pm, "2m") == 0) dopts.page_mode = 1;
            else dopts.page_mode = 2;
        }
        else if (std::strcmp(argv[i], "--dram-bit-lo") == 0 && i + 1 < argc) dopts.bit_lo = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--dram-bit-hi") == 0 && i + 1 < argc) dopts.bit_hi = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--dram-bases") == 0 && i + 1 < argc) dopts.base_samples = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--dram-outer") == 0 && i + 1 < argc) dopts.outer_iters = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--dram-inner") == 0 && i + 1 < argc) dopts.inner_iters = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--dram-mb") == 0 && i + 1 < argc) dopts.alloc_mb = (size_t) std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--dram-nodes") == 0 && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) dopts.nodes.push_back(std::atoi(tok.c_str()));
            }
        }
        else if (std::strcmp(argv[i], "--rw2-dram-lab") == 0) run_rw2_dram = true;
        else if (std::strcmp(argv[i], "--rw2-ternary-lab") == 0) run_rw2_ternary = true;
        else if (std::strcmp(argv[i], "--quick") == 0)     copts.quick = true;
        else if (std::strcmp(argv[i], "--shapes") == 0) {
            copts.shapes = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                copts.shape_filter = argv[++i];
            }
        }
        else if (std::strcmp(argv[i], "--filter") == 0 && i + 1 < argc) copts.shape_filter = argv[++i];
        else if (std::strcmp(argv[i], "--verify") == 0)    copts.verify = true;
        else if (std::strcmp(argv[i], "--json") == 0)      { copts.json = true; dopts.json = true; }
        else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) copts.threads = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc)    copts.reps = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc)  copts.warmup = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--repack") == 0 && i + 1 < argc)  copts.repack = std::atoi(argv[++i]);
    }
    if (run_dram) {
        return dram_probe::run_dram_probe(dopts);
    }
    if (run_campaign) {
        return run_campaign_bench(copts);
    }
    if (run_rw2_ternary) {
        return run_rw2_ternary_lab(copts);
    }
    const auto * snap = ggml_topology_get_snapshot();
    if (!(run_rw2_dram && copts.json)) {
        char diag[512] = {};
        ggml_topology_format_diagnostics(diag, sizeof(diag));
        std::printf("Topology: %s\n", diag);
    }

    auto nodes = collect_nodes(snap);
    if (nodes.empty()) {
        std::fprintf(stderr, "No accessible NUMA nodes detected.\n");
        return 1;
    }
    if (run_rw2_dram) {
        return run_rw2_dram_lab(nodes, copts);
    }

    if (run_xop) {
        run_xop_exhaustion_lab(nodes);
        return 0;
    }

    const size_t per_worker = 64ULL << 20; // 64 MiB
    const int passes = 12;

    std::printf("\n=== 1. NUMA Bandwidth Matrix (GiB/s, 1-worker-per-CU on worker_node -> mem_node) ===\n");
    std::printf("worker\\mem");
    for (const auto & mn : nodes) std::printf("   node%-3d", mn.node_id);
    std::printf("\n");

    for (const auto & wn : nodes) {
        std::printf("node%-6d", wn.node_id);
        for (const auto & mn : nodes) {
            std::vector<void *> bufs;
            for (size_t k = 0; k < wn.pus_1_per_cu.size(); ++k) {
                bufs.push_back(alloc_on_node(per_worker, mn.node_id, mn.pus_1_per_cu[0]));
            }
            const double bw = bench_stream_workers(wn.pus_1_per_cu, bufs, per_worker, 64, passes);
            std::printf(" %7.2f ", bw);
            for (void * p : bufs) free_buf(p);
        }
        std::printf("\n");
    }

    std::printf("\n=== 2. NUMA Pointer-Chase Latency Matrix (ns, 64 MiB random chase) ===\n");
    std::printf("worker\\mem");
    for (const auto & mn : nodes) std::printf("   node%-3d", mn.node_id);
    std::printf("\n");
    for (const auto & wn : nodes) {
        std::printf("node%-6d", wn.node_id);
        for (const auto & mn : nodes) {
            const double lat = bench_pointer_chase_ns(wn.pus_1_per_cu[0], mn.node_id, mn.pus_1_per_cu[0]);
            std::printf(" %7.1f ", lat);
        }
        std::printf("\n");
    }

    std::printf("\n=== 3. Aggregate Multi-Node & CMT Scaling (local memory per node) ===\n");
    auto run_subset = [&](const char * label, const std::vector<int> & node_indices, bool use_all_siblings, size_t stride) {
        std::vector<int32_t> pus;
        std::vector<void *> bufs;
        for (int idx : node_indices) {
            if (idx >= (int)nodes.size()) continue;
            const auto & vec = use_all_siblings ? nodes[idx].pus_all : nodes[idx].pus_1_per_cu;
            for (int32_t pu : vec) {
                pus.push_back(pu);
                bufs.push_back(alloc_on_node(per_worker, nodes[idx].node_id, pu));
            }
        }
        if (pus.empty()) return;
        const double bw = bench_stream_workers(pus, bufs, per_worker, stride, passes);
        std::printf("  %-42s threads=%2zu stride=%4zu B -> %6.2f GiB/s\n", label, pus.size(), stride, bw);
        for (void * p : bufs) free_buf(p);
    };

    run_subset("1 node (node0, 1/CU)", {0}, false, 64);
    run_subset("1 node (node0, 2/CU siblings)", {0}, true, 64);
    if (nodes.size() >= 2) {
        run_subset("2 nodes same-socket (node0+1, 1/CU)", {0, 1}, false, 64);
    }
    if (nodes.size() >= 3) {
        run_subset("2 nodes cross-socket (node0+2, 1/CU)", {0, 2}, false, 64);
    }
    if (nodes.size() >= 4) {
        run_subset("4 nodes all-local (1/CU = 8 threads)", {0, 1, 2, 3}, false, 64);
        run_subset("4 nodes all-local (2/CU = 16 threads)", {0, 1, 2, 3}, true, 64);
        run_subset("4 nodes strided-256B (1/CU = 8 threads)", {0, 1, 2, 3}, false, 256);
        run_subset("4 nodes strided-4096B (1/CU = 8 threads)", {0, 1, 2, 3}, false, 4096);
    }

    if (run_lab) {
        run_piledriver_simd_and_prefetch_lab(nodes);
    }

    return 0;
}
