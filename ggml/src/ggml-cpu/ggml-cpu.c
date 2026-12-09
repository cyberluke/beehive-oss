#define _CRT_SECURE_NO_DEPRECATE // Disables "unsafe" warnings on Windows
#define _USE_MATH_DEFINES // For M_PI on MSVC

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "traits.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "quants.h"
#include "ggml-threading.h"
#include "unary-ops.h"
#include "binary-ops.h"
#include "vec.h"
#include "ops.h"
#include "ggml.h"
#include "ggml-topology.h"
#include "common.h"
#include "tiled/tiled.h"

#if defined(_MSC_VER) || defined(__MINGW32__)
#include <malloc.h> // using malloc.h with MSC/MINGW
#elif !defined(__FreeBSD__) && !defined(__NetBSD__) && !defined(__OpenBSD__)
#include <alloca.h>
#endif

#include <assert.h>
#include <errno.h>
#include <time.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <float.h>
#include <limits.h>
#include <stdarg.h>
#include <signal.h>
#if defined(__gnu_linux__)
#include <syscall.h>
#endif

#ifdef GGML_USE_OPENMP
#include <omp.h>
#endif

#if defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_MATMUL_INT8)
#undef GGML_USE_LLAMAFILE
#endif

#ifdef GGML_USE_LLAMAFILE
#include "llamafile/sgemm.h"
#endif

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
#    include "spacemit/ime.h"
#endif

// Note: once we move threading into a separate C++ file
// will use std::hardware_destructive_interference_size instead of hardcoding it here
// and we'll use C++ attribute syntax.
#define GGML_CACHE_LINE  64

#if defined(__clang__) || defined(__GNUC__)
#define GGML_CACHE_ALIGN __attribute__((aligned(GGML_CACHE_LINE)))
#endif

#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define GGML_TSAN_ENABLED 1
#endif
#else  // __has_feature
#if defined(__SANITIZE_THREAD__)
#define GGML_TSAN_ENABLED 1
#endif
#endif // __has_feature

#define UNUSED GGML_UNUSED
#define SWAP(x, y, T) do { T SWAP = x; (x) = y; (y) = SWAP; } while (0)

// precomputed f32 table for f16 (256 KB) (simd-mappings.h)
float ggml_table_f32_f16[1 << 16];

// precomputed f32 table for e8m0 half (1 KB) (simd-mappings.h)
float ggml_table_f32_e8m0_half[1 << 8];

// precomputed f32 table for ue4m3 (1 KB) (simd-mappings.h)
float ggml_table_f32_ue4m3[1 << 8];

// Signed FP8 needs its own table: UE4M3 ignores the sign, halves values for NVFP4, and maps NaN to zero.
float ggml_table_f32_f8_e4m3[1 << 8];

#if defined(__ARM_ARCH)
struct ggml_arm_arch_features_type {
    int sve_cnt;
} ggml_arm_arch_features = { 0 };
#endif

#if defined(__riscv)
struct ggml_riscv_arch_features_type {
    int rvv_vlen;
} ggml_riscv_arch_features = { 0 };
#endif

#if defined(_WIN32)

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
    #define NOMINMAX
#endif
#include <windows.h>

#if defined(_MSC_VER) && !defined(__clang__)
#define GGML_CACHE_ALIGN __declspec(align(GGML_CACHE_LINE))

typedef volatile LONG atomic_int;
typedef atomic_int atomic_bool;
typedef atomic_int atomic_flag;

#define ATOMIC_FLAG_INIT 0

typedef enum {
    memory_order_relaxed,
    memory_order_consume,
    memory_order_acquire,
    memory_order_release,
    memory_order_acq_rel,
    memory_order_seq_cst
} memory_order;

static void atomic_store(atomic_int * ptr, LONG val) {
    InterlockedExchange(ptr, val);
}
static void atomic_store_explicit(atomic_int * ptr, LONG val, memory_order mo) {
    // TODO: add support for explicit memory order
    InterlockedExchange(ptr, val);
}
static LONG atomic_load(atomic_int * ptr) {
    return InterlockedCompareExchange(ptr, 0, 0);
}
static LONG atomic_load_explicit(atomic_int * ptr, memory_order mo) {
    // TODO: add support for explicit memory order
    return InterlockedCompareExchange(ptr, 0, 0);
}
static LONG atomic_fetch_add(atomic_int * ptr, LONG inc) {
    return InterlockedExchangeAdd(ptr, inc);
}
static LONG atomic_fetch_add_explicit(atomic_int * ptr, LONG inc, memory_order mo) {
    // TODO: add support for explicit memory order
    return InterlockedExchangeAdd(ptr, inc);
}
static atomic_bool atomic_flag_test_and_set(atomic_flag * ptr) {
    return InterlockedExchange(ptr, 1);
}
static void atomic_flag_clear(atomic_flag * ptr) {
    InterlockedExchange(ptr, 0);
}
static void atomic_thread_fence(memory_order mo) {
    MemoryBarrier();
}
#else // clang
#include <stdatomic.h>
#endif

typedef HANDLE pthread_t;

typedef DWORD thread_ret_t;
static int pthread_create(pthread_t * out, void * unused, thread_ret_t(*func)(void *), void * arg) {
    (void) unused;
    HANDLE handle = CreateThread(NULL, 0, (LPTHREAD_START_ROUTINE) func, arg, 0, NULL);
    if (handle == NULL)
    {
        return EAGAIN;
    }

    *out = handle;
    return 0;
}

static int pthread_join(pthread_t thread, void * unused) {
    (void) unused;
    int ret = (int) WaitForSingleObject(thread, INFINITE);
    CloseHandle(thread);
    return ret;
}

static int sched_yield (void) {
    Sleep (0);
    return 0;
}
#else

#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>
#if defined(__FreeBSD__)
#include <pthread_np.h>
#endif

typedef void * thread_ret_t;

#include <sys/types.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <unistd.h>
#include <syscall.h>
#endif

typedef pthread_t ggml_thread_t;

#define GGML_THREADPOOL_N_THREADS_MASK (0xffffU)
#define GGML_THREADPOOL_N_THREADS_BITS (16)

#if defined(__APPLE__)
#include <unistd.h>
#include <mach/mach.h>
#include <TargetConditionals.h>
#endif

static const struct ggml_type_traits_cpu type_traits_cpu[GGML_TYPE_COUNT] = {
    [GGML_TYPE_F32] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_fp32,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_F16] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_fp16,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_f16,
        .vec_dot_type             = GGML_TYPE_F16,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q1_0] = {
        .from_float               = quantize_row_q1_0,
        .vec_dot                  = ggml_vec_dot_q1_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_0] = {
        .from_float               = quantize_row_q2_0,
        .vec_dot                  = ggml_vec_dot_q2_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_PQ2_0] = {
        .from_float               = quantize_row_pq2_0,
        .vec_dot                  = ggml_vec_dot_pq2_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_PTQ1_0] = {
        .from_float               = quantize_row_ptq1_0,
        .vec_dot                  = ggml_vec_dot_ptq1_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q6_0] = {
        .from_float               = quantize_row_q6_0,
        .vec_dot                  = ggml_vec_dot_q6_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q6_1] = {
        .from_float               = quantize_row_q6_1,
        .vec_dot                  = ggml_vec_dot_q6_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q3_0] = {
        .from_float               = quantize_row_q3_0,
        .vec_dot                  = ggml_vec_dot_q3_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q3_1] = {
        .from_float               = quantize_row_q3_1,
        .vec_dot                  = ggml_vec_dot_q3_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_0S] = {
        .from_float               = quantize_row_q2_0s,
        .vec_dot                  = ggml_vec_dot_q2_0s_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_1] = {
        .from_float               = quantize_row_q2_1,
        .vec_dot                  = ggml_vec_dot_q2_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q4_0] = {
        .from_float               = quantize_row_q4_0,
        .vec_dot                  = ggml_vec_dot_q4_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q4_1] = {
        .from_float               = quantize_row_q4_1,
        .vec_dot                  = ggml_vec_dot_q4_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q5_0] = {
        .from_float               = quantize_row_q5_0,
        .vec_dot                  = ggml_vec_dot_q5_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q5_1] = {
        .from_float               = quantize_row_q5_1,
        .vec_dot                  = ggml_vec_dot_q5_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q8_0] = {
        .from_float               = quantize_row_q8_0,
        .vec_dot                  = ggml_vec_dot_q8_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q8_1] = {
        .from_float               = quantize_row_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_MXFP4] = {
        .from_float               = quantize_row_mxfp4,
        .vec_dot                  = ggml_vec_dot_mxfp4_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_NVFP4] = {
        .from_float               = quantize_row_nvfp4,
        .vec_dot                  = ggml_vec_dot_nvfp4_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_F8_E4M3] = {
        .from_float               = quantize_row_f8_e4m3,
        .vec_dot                  = ggml_vec_dot_f8_e4m3_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_K] = {
        .from_float               = quantize_row_q2_K,
        .vec_dot                  = ggml_vec_dot_q2_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q3_K] = {
        .from_float               = quantize_row_q3_K,
        .vec_dot                  = ggml_vec_dot_q3_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q4_K] = {
        .from_float               = quantize_row_q4_K,
        .vec_dot                  = ggml_vec_dot_q4_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q5_K] = {
        .from_float               = quantize_row_q5_K,
        .vec_dot                  = ggml_vec_dot_q5_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q6_K] = {
        .from_float               = quantize_row_q6_K,
        .vec_dot                  = ggml_vec_dot_q6_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_IQ2_XXS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq2_xxs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ2_XS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq2_xs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ3_XXS] = {
        // NOTE: from_float for iq3 and iq2_s was removed because these quants require initialization in ggml_quantize_init
        //.from_float               = quantize_row_iq3_xxs,
        .vec_dot                  = ggml_vec_dot_iq3_xxs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ3_S] = {
        //.from_float               = quantize_row_iq3_s,
        .vec_dot                  = ggml_vec_dot_iq3_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ2_S] = {
        //.from_float               = quantize_row_iq2_s,
        .vec_dot                  = ggml_vec_dot_iq2_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_S] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_M] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_m_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ4_NL] = {
        .from_float               = quantize_row_iq4_nl,
        .vec_dot                  = ggml_vec_dot_iq4_nl_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ4_XS] = {
        .from_float               = quantize_row_iq4_xs,
        .vec_dot                  = ggml_vec_dot_iq4_xs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q8_K] = {
        .from_float               = quantize_row_q8_K,
    },
    [GGML_TYPE_BF16] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_bf16,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_bf16,
        .vec_dot_type             = GGML_TYPE_BF16,
        .nrows                    = 1,
    },
    [GGML_TYPE_TQ1_0] = {
        .from_float               = quantize_row_tq1_0,
        .vec_dot                  = ggml_vec_dot_tq1_0_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_TQ2_0] = {
        .from_float               = quantize_row_tq2_0,
        .vec_dot                  = ggml_vec_dot_tq2_0_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_I32] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_i32,
    },
};

const struct ggml_type_traits_cpu * ggml_get_type_traits_cpu(enum ggml_type type) {
    return &type_traits_cpu[type];
}

//
// Threading defs
//

typedef pthread_t          ggml_thread_t;

#if defined(_WIN32)

typedef CONDITION_VARIABLE ggml_cond_t;
typedef SRWLOCK            ggml_mutex_t;

#define ggml_mutex_init(m)   InitializeSRWLock(m)
#define ggml_mutex_destroy(m)
#define ggml_mutex_lock(m)   AcquireSRWLockExclusive(m)
#define ggml_mutex_unlock(m) ReleaseSRWLockExclusive(m)
#define ggml_mutex_lock_shared(m)   AcquireSRWLockShared(m)
#define ggml_mutex_unlock_shared(m) ReleaseSRWLockShared(m)

#define ggml_cond_init(c)    InitializeConditionVariable(c)
#define ggml_cond_destroy(c)
#define ggml_cond_wait(c, m) SleepConditionVariableSRW(c, m, INFINITE, CONDITION_VARIABLE_LOCKMODE_SHARED)
#define ggml_cond_broadcast(c) WakeAllConditionVariable(c)

#define ggml_thread_create pthread_create
#define ggml_thread_join   pthread_join

#else

typedef pthread_cond_t     ggml_cond_t;
typedef pthread_mutex_t    ggml_mutex_t;

#define ggml_mutex_init(m)          pthread_mutex_init(m, NULL)
#define ggml_mutex_destroy(m)       pthread_mutex_destroy(m)
#define ggml_mutex_lock(m)          pthread_mutex_lock(m)
#define ggml_mutex_unlock(m)        pthread_mutex_unlock(m)
#define ggml_mutex_lock_shared(m)   pthread_mutex_lock(m)
#define ggml_mutex_unlock_shared(m) pthread_mutex_unlock(m)

#define ggml_lock_init(x)    UNUSED(x)
#define ggml_lock_destroy(x) UNUSED(x)
#if defined(__x86_64__) || (defined(_MSC_VER) && defined(_M_AMD64) && !defined(_M_ARM64EC))
#define ggml_lock_lock(x)    _mm_pause()
#else
#define ggml_lock_lock(x)    UNUSED(x)
#endif
#define ggml_lock_unlock(x)  UNUSED(x)

#define GGML_LOCK_INITIALIZER 0
#define ggml_cond_init(c)      pthread_cond_init(c, NULL)
#define ggml_cond_destroy(c)   pthread_cond_destroy(c)
#define ggml_cond_wait(c, m)   pthread_cond_wait(c, m)
#define ggml_cond_broadcast(c) pthread_cond_broadcast(c)

#define ggml_thread_create pthread_create
#define ggml_thread_join   pthread_join

#endif

struct ggml_numa_barrier_node {
    atomic_int GGML_CACHE_ALIGN arrived;
    atomic_int GGML_CACHE_ALIGN passed;
    int        n_workers;
    int        numa_node_id;
    char       pad[64];
};

#define GGML_NUMA_STEAL_SLOTS 16
#define GGML_SRC1_Q_CACHE_BYTES 65536
#define GGML_NUMA_WDATA_BYTES 524288
#define GGML_COL_PARTIAL_BYTES 65536
#define GGML_COL_SHARD_CACHE_MAX 512
#define GGML_CMT_QUEUE_SIZE 8
#define GGML_CMT_UNPACK_SLOTS 16
#define GGML_CMT_UNPACK_SLOT_BYTES 16384

struct ggml_numa_steal_slot {
    atomic_int GGML_CACHE_ALIGN cursor[GGML_NUMA_STEAL_SLOTS];
    atomic_int                  limit[GGML_NUMA_STEAL_SLOTS];
    int                         node_slot;
    char                        pad[64];
};

struct ggml_col_shard_entry {
    const void *       src0_data;
    int64_t            ne00;
    int64_t            ne01;
    enum ggml_type     type;
    int64_t            nb_cols;
    size_t             row_bytes;
    int                n_threads;
    bool               worker_grouped;
    void *             shards[GGML_TOPO_MAX_NODES];
    size_t             shard_bytes;
};

enum ggml_cmt_cmd_type {
    GGML_CMT_CMD_NOP = 0,
    GGML_CMT_CMD_PREFETCH = 1,
    GGML_CMT_CMD_UNPACK_PTQ1_PQ2 = 2,
    GGML_CMT_CMD_QUANT_Q8 = 3,
};

struct ggml_cmt_cmd {
    int            type;
    int            seq;
    const void *   ptr0;
    void *         ptr1;
    size_t         stride;
    int64_t        arg0;
    int64_t        arg1;
    int64_t        arg2;
    enum ggml_type qtype;
};

struct ggml_cmt_helper_slot {
    atomic_int GGML_CACHE_ALIGN head;
    char                        pad0[64];
    atomic_int GGML_CACHE_ALIGN tail;
    char                        pad1[64];
    atomic_int                  cancel_seq;
    atomic_int                  quant_done_seq;
    atomic_int                  quant_submit_seq;
    atomic_int                  unpack_consumed_row;
    atomic_int                  unpack_slot_row[GGML_CMT_UNPACK_SLOTS];
    struct ggml_cmt_cmd         ring[GGML_CMT_QUEUE_SIZE];
    uint8_t *                   unpack_ring;
    struct ggml_threadpool *    tp;
    pthread_t                   thrd;
    int                         primary_ith;
    int32_t                     helper_pu;
    int                         node_slot;
    bool                        started;
    atomic_bool                 active;
    atomic_bool                 stop;
    ggml_mutex_t                mutex;
    ggml_cond_t                 cond;
};

// Threadpool def
struct ggml_threadpool {
    ggml_mutex_t mutex;       // mutex for cond.var
    ggml_cond_t  cond;        // cond.var for waiting for new work

    struct ggml_cgraph * cgraph;
    struct ggml_cplan  * cplan;

    // synchronization primitives
    atomic_int n_graph;       // updated when there is work to be done (i.e each graph) holds graph and active thread counts.
    atomic_int GGML_CACHE_ALIGN n_barrier;
    atomic_int GGML_CACHE_ALIGN n_barrier_passed;
    atomic_int GGML_CACHE_ALIGN current_chunk; // currently processing chunk during Mat_Mul, shared between all the threads.

    int                           n_numa_active;
    int                           numa_node_ids[GGML_TOPO_MAX_NODES];
    bool                          hier_barrier_enabled;
    bool                          numa_act_repl_enabled;
    bool                          numa_col_split_enabled;
    struct ggml_numa_barrier_node * numa_barriers[GGML_TOPO_MAX_NODES];
    struct ggml_numa_steal_slot   * numa_steal[GGML_MAX_N_THREADS];
    int                             worker_node_slot[GGML_MAX_N_THREADS];
    int                             worker_local_ith[GGML_MAX_N_THREADS];
    int                             node_worker_count[GGML_TOPO_MAX_NODES];

    uint8_t *                       src1_q_cache;
    uint8_t *                       src1_q_cache_numa[GGML_TOPO_MAX_NODES];
    uint8_t *                       wdata_numa[GGML_TOPO_MAX_NODES];
    float *                         col_partials[GGML_TOPO_MAX_NODES];
    float *                         col_embd_tmp[GGML_TOPO_MAX_NODES];
    ggml_mutex_t                    col_cache_mutex;
    bool                            col_cache_mutex_init;
    struct ggml_col_shard_entry *   col_shards;
    int                             n_col_shards;

    int                             cmt_helper_mode;
    struct ggml_cmt_helper_slot *   cmt_helpers[GGML_MAX_N_THREADS];

    uint16_t *                      node_plan;
    int                             node_plan_cap;

    // these are atomic as an annotation for thread-sanitizer
    atomic_bool stop;         // Used for stopping the threadpool altogether
    atomic_bool pause;        // Used for pausing the threadpool or individual threads
    atomic_int  abort;        // Used for aborting processing of a graph

    struct ggml_compute_state * workers;   // per thread state
    int          n_threads;   // Number of threads in the pool
    int32_t      prio;        // Scheduling priority
    uint32_t     poll;        // Polling level (0 - no polling)

    struct ggml_topology_cpuset main_orig_cpuset;
    bool                        has_main_orig_cpuset;

    enum ggml_status ec;
};

#if defined(_MSC_VER)
static __declspec(thread) int g_ggml_tls_ith = -1;
#else
static _Thread_local int g_ggml_tls_ith = -1;
#endif

#define GGML_TRACE_MAX_OPS 4096

struct ggml_trace_op_rec {
    int32_t  node_n;
    int32_t  op;
    int32_t  src0_type;
    int32_t  n_fused;
    int64_t  src0_nr0;
    int64_t  src1_nr1;
    uint64_t t_start;
    uint64_t t_op_end;
    uint64_t t_bar_end;
    uint8_t  bar_kind; // 0 = elided, 1 = global, 2 = numa_local
};

// Per-thread state
struct ggml_compute_state {
#ifndef GGML_USE_OPENMP
    ggml_thread_t thrd;
    int  last_graph;
    bool pending;
#endif
    bool cpumask[GGML_MAX_N_THREADS];
    struct ggml_topology_cpuset topo_cpuset;
    bool                        topo_cpuset_valid;
    struct ggml_topology_cpuset pre_numa_cpuset;
    bool                        has_pre_numa_cpuset;
    struct ggml_threadpool * threadpool;
    int ith;

    struct ggml_trace_op_rec * trace_ops;
    int32_t  trace_count;
    uint64_t trace_graph_start;
    uint64_t trace_graph_end;
    uint64_t trace_cpu_ns;
    long     trace_nvcsw;
    long     trace_nivcsw;
    uint64_t trace_sched_wait_ns;
    int      mm_seq;
    int      cur_node_n;
};

static inline bool ggml_trace_is_enabled(void) {
    static int enabled = -1;
    if (enabled < 0) {
        const char * e = getenv("BEEHIVE_TRACE");
        enabled = (e && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y' || e[0] == 't' || e[0] == 'T')) ? 1 : 0;
    }
    return enabled == 1;
}

static inline uint64_t ggml_trace_clock_ns(void) {
#if defined(_WIN32)
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (uint64_t)((double)cnt.QuadPart * 1e9 / (double)freq.QuadPart);
#elif defined(CLOCK_MONOTONIC_RAW)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline uint64_t ggml_trace_thread_cpu_ns(void) {
#if defined(__linux__)
    struct timespec ts;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0) {
        return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
    }
#endif
    return 0;
}

static void ggml_trace_read_sched_stats(long * nvcsw, long * nivcsw, uint64_t * wait_ns) {
    *nvcsw = 0; *nivcsw = 0; *wait_ns = 0;
#if defined(__linux__)
    struct rusage ru;
    if (getrusage(RUSAGE_THREAD, &ru) == 0) {
        *nvcsw  = ru.ru_nvcsw;
        *nivcsw = ru.ru_nivcsw;
    }
    long tid = (long)syscall(SYS_gettid);
    char path[128];
    snprintf(path, sizeof(path), "/proc/self/task/%ld/schedstat", tid);
    FILE * f = fopen(path, "r");
    if (f) {
        unsigned long long run_v = 0, wait_v = 0, slices = 0;
        if (fscanf(f, "%llu %llu %llu", &run_v, &wait_v, &slices) >= 2) {
            *wait_ns = (uint64_t)wait_v;
        }
        fclose(f);
    }
#endif
}

// Helpers for polling loops
#if defined(__aarch64__) && ( defined(__clang__) || defined(__GNUC__) )
static inline void ggml_thread_cpu_relax(void) {
    __asm__ volatile("yield" ::: "memory");
}
#elif defined(__x86_64__)
static inline void ggml_thread_cpu_relax(void) {
    _mm_pause();
}
#elif defined(__riscv)
static inline void ggml_thread_cpu_relax(void) {
    #ifdef __riscv_zihintpause
        __asm__ __volatile__ ("pause");
    #else
        /* Encoding of the pause instruction */
        __asm__ __volatile__ (".4byte 0x100000F");
    #endif
}
#else
static inline void ggml_thread_cpu_relax(void) {;}
#endif

//
// NUMA support
//

#define GGML_NUMA_MAX_NODES 8
#define GGML_NUMA_MAX_CPUS 512

struct ggml_numa_node {
    uint32_t cpus[GGML_NUMA_MAX_CPUS]; // hardware threads on this node
    uint32_t n_cpus;
};

struct ggml_numa_nodes {
    enum ggml_numa_strategy numa_strategy;
    struct ggml_numa_node nodes[GGML_NUMA_MAX_NODES];
    uint32_t n_nodes;
    uint32_t total_cpus; // hardware threads on system
    uint32_t current_node; // node on which main process is execting
#if defined(__gnu_linux__)
    cpu_set_t cpuset; // cpuset from numactl
#else
    uint32_t cpuset; // no NUMA support outside of Linux at this time. Use a portable datatype
#endif
};

//
// ggml state
//

struct ggml_state {
    struct ggml_numa_nodes numa;
};

static struct ggml_state g_state = {0};

static inline int ggml_barrier_spin_budget(void) {
    static int spins = -1;
    if (spins < 0) {
        const char * e = getenv("BEEHIVE_BARRIER_SPIN_ITERS");
        spins = (e && e[0]) ? atoi(e) : 65536;
        if (spins < 0) spins = 0;
    }
    return spins;
}

static inline void ggml_barrier_wait_yield(int iter) {
    const int budget = ggml_barrier_spin_budget();
    if (iter < budget) {
        ggml_thread_cpu_relax();
    } else {
#if defined(_WIN32)
        SwitchToThread();
#elif defined(__linux__)
        sched_yield();
#else
        ggml_thread_cpu_relax();
#endif
    }
}

bool ggml_threadpool_numa_info(struct ggml_threadpool * tp, int ith, int * out_node_slot, int * out_n_nodes) {
    if (!tp || ith < 0 || ith >= tp->n_threads || tp->n_numa_active <= 1) {
        return false;
    }
    if (out_node_slot) *out_node_slot = tp->worker_node_slot[ith];
    if (out_n_nodes)   *out_n_nodes   = tp->n_numa_active;
    return tp->numa_steal[ith] != NULL;
}

bool ggml_threadpool_numa_local_rank(struct ggml_threadpool * tp, int ith, int * out_slot, int * out_local_ith, int * out_local_nth) {
    if (!tp || ith < 0 || ith >= tp->n_threads || tp->n_numa_active <= 1) {
        return false;
    }
    const int n_threads = atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_threads != tp->n_threads) {
        return false;
    }
    const int slot = tp->worker_node_slot[ith];
    if (out_slot)      *out_slot      = slot;
    if (out_local_ith) *out_local_ith = tp->worker_local_ith[ith];
    if (out_local_nth) *out_local_nth = tp->node_worker_count[slot];
    return tp->node_worker_count[slot] > 0;
}

uint16_t ggml_threadpool_cur_node_plan(struct ggml_threadpool * tp, int ith) {
    if (!tp || !tp->node_plan || !tp->workers || ith < 0 || ith >= tp->n_threads) {
        return GGML_NODE_PLAN_NEED_POST_BARRIER;
    }
    const int node_n = tp->workers[ith].cur_node_n;
    if (node_n < 0 || node_n >= tp->node_plan_cap) {
        return GGML_NODE_PLAN_NEED_POST_BARRIER;
    }
    return tp->node_plan[node_n];
}

void * ggml_threadpool_get_src1_q_cache(struct ggml_threadpool * tp, size_t min_bytes) {
    if (!tp || !tp->src1_q_cache || min_bytes > GGML_SRC1_Q_CACHE_BYTES) {
        return NULL;
    }
    return tp->src1_q_cache;
}

bool ggml_threadpool_numa_act_repl_enabled(struct ggml_threadpool * tp) {
    return tp && tp->numa_act_repl_enabled && tp->n_numa_active > 1;
}

bool ggml_threadpool_numa_col_split_enabled(struct ggml_threadpool * tp) {
    return tp && tp->numa_col_split_enabled && tp->n_numa_active > 1;
}

void * ggml_threadpool_get_src1_q_cache_worker(struct ggml_threadpool * tp, int ith, size_t min_bytes) {
    if (!tp || min_bytes > GGML_SRC1_Q_CACHE_BYTES) {
        return NULL;
    }
    if ((tp->numa_act_repl_enabled || tp->numa_col_split_enabled) &&
        tp->n_numa_active > 1 && ith >= 0 && ith < tp->n_threads) {
        const int slot = tp->worker_node_slot[ith];
        if (slot >= 0 && slot < tp->n_numa_active && tp->src1_q_cache_numa[slot]) {
            return tp->src1_q_cache_numa[slot];
        }
    }
    return tp->src1_q_cache;
}

void * ggml_threadpool_get_wdata_numa(struct ggml_threadpool * tp, int ith, size_t min_bytes) {
    if (!tp || !tp->numa_act_repl_enabled || tp->n_numa_active <= 1 ||
        min_bytes > GGML_NUMA_WDATA_BYTES || ith < 0 || ith >= tp->n_threads) {
        return NULL;
    }
    const int n_threads = atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_threads != tp->n_threads) {
        return NULL;
    }
    const int slot = tp->worker_node_slot[ith];
    if (slot >= 0 && slot < tp->n_numa_active) {
        return tp->wdata_numa[slot];
    }
    return NULL;
}

static void ggml_col_shard_alloc_partials(struct ggml_threadpool * tp) {
    if (!tp || tp->n_numa_active <= 1) return;
    for (int s = 0; s < tp->n_numa_active; ++s) {
        if (!tp->col_partials[s]) {
            float * p = (float *)ggml_aligned_malloc(GGML_COL_PARTIAL_BYTES);
            if (p) {
                memset(p, 0, GGML_COL_PARTIAL_BYTES);
                if (tp->numa_node_ids[s] >= 0) {
                    ggml_topology_bind_memory_to_node(p, GGML_COL_PARTIAL_BYTES, tp->numa_node_ids[s]);
                }
                tp->col_partials[s] = p;
            }
        }
        if (!tp->col_embd_tmp[s]) {
            float * e = (float *)ggml_aligned_malloc(GGML_COL_PARTIAL_BYTES);
            if (e) {
                memset(e, 0, GGML_COL_PARTIAL_BYTES);
                if (tp->numa_node_ids[s] >= 0) {
                    ggml_topology_bind_memory_to_node(e, GGML_COL_PARTIAL_BYTES, tp->numa_node_ids[s]);
                }
                tp->col_embd_tmp[s] = e;
            }
        }
    }
}

float * ggml_threadpool_get_col_partial(struct ggml_threadpool * tp, int node_slot, size_t min_bytes) {
    if (!tp || node_slot < 0 || node_slot >= tp->n_numa_active || min_bytes > GGML_COL_PARTIAL_BYTES) {
        return NULL;
    }
    if (!tp->col_partials[node_slot]) {
        ggml_mutex_lock(&tp->col_cache_mutex);
        ggml_col_shard_alloc_partials(tp);
        ggml_mutex_unlock(&tp->col_cache_mutex);
    }
    return tp->col_partials[node_slot];
}

float * ggml_threadpool_get_col_embd_tmp(struct ggml_threadpool * tp, int node_slot, size_t min_bytes) {
    if (!tp || node_slot < 0 || node_slot >= tp->n_numa_active || min_bytes > GGML_COL_PARTIAL_BYTES) {
        return NULL;
    }
    if (!tp->col_embd_tmp[node_slot]) {
        ggml_mutex_lock(&tp->col_cache_mutex);
        ggml_col_shard_alloc_partials(tp);
        ggml_mutex_unlock(&tp->col_cache_mutex);
    }
    return tp->col_embd_tmp[node_slot];
}

int ggml_threadpool_node_worker_ith(const struct ggml_threadpool * tp, int node_slot, int local_idx) {
    if (!tp || node_slot < 0 || node_slot >= tp->n_numa_active || local_idx < 0) {
        return -1;
    }
    int seen = 0;
    for (int j = 0; j < tp->n_threads; ++j) {
        if (tp->worker_node_slot[j] == node_slot) {
            if (seen == local_idx) {
                return j;
            }
            seen++;
        }
    }
    return -1;
}

int ggml_threadpool_intra_steal_subs(void) {
    static int n_sub = -1;
    if (n_sub < 0) {
        const char * e = getenv("BEEHIVE_INTRA_NUMA_STEAL_SUBS");
        int v = (e && e[0]) ? atoi(e) : 4;
        if (v < 1) v = 1;
        if (v > GGML_NUMA_STEAL_SLOTS) v = GGML_NUMA_STEAL_SLOTS;
        n_sub = v;
    }
    return n_sub;
}

bool ggml_threadpool_col_split_worker_grouped(struct ggml_threadpool * tp, const struct ggml_tensor * src0) {
    if (!tp || !src0 || tp->n_threads <= 1 || tp->n_numa_active <= 1) {
        return false;
    }
    const int64_t qk = ggml_blck_size(src0->type);
    if (qk <= 0) {
        return false;
    }
    return ((src0->ne[0] / qk) % tp->n_threads) == 0 &&
           (ggml_row_size(src0->type, src0->ne[0]) % (size_t)tp->n_threads) == 0;
}

void * ggml_threadpool_get_col_shard(
        struct ggml_threadpool * tp,
        const struct ggml_tensor * src0,
        int node_slot,
        int64_t nb_cols,
        size_t row_bytes,
        bool worker_grouped) {
    if (!tp || !src0 || !src0->data || tp->n_numa_active <= 1 ||
        node_slot < 0 || node_slot >= tp->n_numa_active ||
        nb_cols <= 0 || row_bytes == 0 ||
        (src0->ne[1] % nb_cols) != 0) {
        return NULL;
    }
    const int64_t qk = ggml_blck_size(src0->type);
    if (qk <= 0) {
        return NULL;
    }
    if (worker_grouped) {
        if (((src0->ne[0] / qk) % tp->n_threads) != 0 || (row_bytes % (size_t)tp->n_threads) != 0) {
            return NULL;
        }
    } else {
        if (((src0->ne[0] / qk) % tp->n_numa_active) != 0 || (row_bytes % (size_t)tp->n_numa_active) != 0) {
            return NULL;
        }
    }

    ggml_mutex_lock(&tp->col_cache_mutex);
    if (!tp->col_shards) {
        tp->col_shards = (struct ggml_col_shard_entry *)calloc(GGML_COL_SHARD_CACHE_MAX, sizeof(struct ggml_col_shard_entry));
    }
    struct ggml_col_shard_entry * found = NULL;
    if (tp->col_shards) {
        for (int i = 0; i < tp->n_col_shards; ++i) {
            struct ggml_col_shard_entry * e = &tp->col_shards[i];
            if (e->src0_data == src0->data && e->ne00 == src0->ne[0] && e->ne01 == src0->ne[1] &&
                e->type == src0->type && e->nb_cols == nb_cols && e->row_bytes == row_bytes &&
                e->n_threads == tp->n_threads && e->worker_grouped == worker_grouped) {
                found = e;
                break;
            }
        }
        if (!found && tp->n_col_shards < GGML_COL_SHARD_CACHE_MAX) {
            struct ggml_col_shard_entry * e = &tp->col_shards[tp->n_col_shards];
            const int n_numa = tp->n_numa_active;
            const int64_t n_groups = src0->ne[1] / nb_cols;
            const size_t group_bytes = (size_t)nb_cols * row_bytes;
            size_t max_shard_bytes = 0;
            bool ok = true;
            for (int s = 0; s < n_numa && ok; ++s) {
                const size_t slice_group_bytes = worker_grouped
                    ? (group_bytes / (size_t)tp->n_threads) * (size_t)tp->node_worker_count[s]
                    : (group_bytes / (size_t)n_numa);
                const size_t sbytes = (size_t)n_groups * slice_group_bytes;
                if (sbytes == 0) {
                    ok = false;
                    break;
                }
                if (sbytes > max_shard_bytes) max_shard_bytes = sbytes;
                e->shards[s] = ggml_aligned_malloc(sbytes);
                if (!e->shards[s]) {
                    ok = false;
                } else if (tp->numa_node_ids[s] >= 0) {
                    ggml_topology_bind_memory_to_node(e->shards[s], sbytes, tp->numa_node_ids[s]);
                }
            }
            if (ok) {
                const char * base = (const char *)src0->data;
                if (worker_grouped) {
                    const size_t chunk_group_bytes = group_bytes / (size_t)tp->n_threads;
                    for (int s = 0; s < n_numa; ++s) {
                        const int lnth = tp->node_worker_count[s];
                        const size_t slice_group_bytes = chunk_group_bytes * (size_t)lnth;
                        char * dst_s = (char *)e->shards[s];
                        int w_list[GGML_MAX_N_THREADS];
                        int wn = 0;
                        for (int j = 0; j < tp->n_threads; ++j) {
                            if (tp->worker_node_slot[j] == s) w_list[wn++] = j;
                        }
                        for (int64_t g = 0; g < n_groups; ++g) {
                            char * dst_g = dst_s + (size_t)g * slice_group_bytes;
                            const char * src_g = base + (size_t)g * group_bytes;
                            for (int li = 0; li < wn; ++li) {
                                memcpy(dst_g + (size_t)li * chunk_group_bytes,
                                       src_g + (size_t)w_list[li] * chunk_group_bytes,
                                       chunk_group_bytes);
                            }
                        }
                    }
                } else {
                    const size_t slice_group_bytes = group_bytes / (size_t)n_numa;
                    for (int s = 0; s < n_numa; ++s) {
                        char * dst_s = (char *)e->shards[s];
                        const size_t src_off = (size_t)s * slice_group_bytes;
                        for (int64_t g = 0; g < n_groups; ++g) {
                            memcpy(dst_s + (size_t)g * slice_group_bytes,
                                   base  + (size_t)g * group_bytes + src_off,
                                   slice_group_bytes);
                        }
                    }
                }
                e->src0_data      = src0->data;
                e->ne00           = src0->ne[0];
                e->ne01           = src0->ne[1];
                e->type           = src0->type;
                e->nb_cols        = nb_cols;
                e->row_bytes      = row_bytes;
                e->n_threads      = tp->n_threads;
                e->worker_grouped = worker_grouped;
                e->shard_bytes    = max_shard_bytes;
                tp->n_col_shards++;
                found = e;
            } else {
                for (int s = 0; s < n_numa; ++s) {
                    if (e->shards[s]) {
                        const size_t slice_group_bytes = worker_grouped
                            ? (group_bytes / (size_t)tp->n_threads) * (size_t)tp->node_worker_count[s]
                            : (group_bytes / (size_t)n_numa);
                        ggml_aligned_free(e->shards[s], (size_t)n_groups * slice_group_bytes);
                        e->shards[s] = NULL;
                    }
                }
            }
        }
    }
    void * ret = found ? found->shards[node_slot] : NULL;
    ggml_mutex_unlock(&tp->col_cache_mutex);
    return ret;
}

void ggml_threadpool_col_reduce_to_dst(struct ggml_threadpool * tp, int ith, int nth, float * dst, int64_t ne01) {
    if (!tp || !dst || ne01 <= 0 || tp->n_numa_active <= 1) return;
    const int n_numa = tp->n_numa_active;
    const int64_t dr = (ne01 + nth - 1) / nth;
    const int64_t r0 = dr * ith;
    const int64_t r1 = MIN(r0 + dr, ne01);
    if (r0 >= r1) return;
    const float * p0 = tp->col_partials[0];
    const float * p1 = (n_numa > 1) ? tp->col_partials[1] : NULL;
    const float * p2 = (n_numa > 2) ? tp->col_partials[2] : NULL;
    const float * p3 = (n_numa > 3) ? tp->col_partials[3] : NULL;
    if (n_numa == 4 && p0 && p1 && p2 && p3) {
        for (int64_t r = r0; r < r1; ++r) {
            dst[r] = p0[r] + p1[r] + p2[r] + p3[r];
        }
    } else {
        for (int64_t r = r0; r < r1; ++r) {
            float acc = 0.0f;
            for (int s = 0; s < n_numa; ++s) {
                if (tp->col_partials[s]) acc += tp->col_partials[s][r];
            }
            dst[r] = acc;
        }
    }
}

static inline void ggml_cmt_prefetch_l2(const void * ptr) {
#if defined(__SSE__) || defined(_M_X64) || defined(_M_IX86)
    _mm_prefetch((const char *)ptr, _MM_HINT_T2);
#else
    UNUSED(ptr);
#endif
}

static void ggml_cmt_unpack_row_ptq1_0(const void * vx, int64_t ne00, uint8_t * ring_slot) {
    static const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};
    static const size_t  stages[3] = {32, 16, 8};
    const int64_t nb = ne00 / QK_PTQ1_0;
    const block_ptq1_0 * x = (const block_ptq1_0 *)vx;
    float * d0_out = (float *)ring_slot;
    const size_t q_off = ((size_t)nb * sizeof(float) + (size_t)15u) & ~(size_t)15u;
    int8_t * q_out = (int8_t *)(ring_slot + q_off);
    for (int64_t i = 0; i < nb; ++i) {
        d0_out[i] = GGML_CPU_FP16_TO_FP32(x[i].d);
        int8_t * q = q_out + i * QK_PTQ1_0;
        int o = 0;
        size_t j = 0;
        for (size_t st = 0; st < 3; ++st) {
            const size_t c = stages[st];
            for (; j + c <= sizeof(x[i].qs); j += c) {
                for (size_t nn = 0; nn < 5; ++nn) {
                    for (size_t m = 0; m < c; ++m) {
                        const uint8_t v  = x[i].qs[j + m] * pow3[nn];
                        const int16_t xi = ((uint16_t)v * 3) >> 8;
                        q[o++] = (int8_t)(xi - 1);
                    }
                }
            }
        }
        for (size_t nn = 0; nn < 4; ++nn) {
            for (size_t h = 0; h < sizeof(x[i].qh); ++h) {
                const uint8_t v  = x[i].qh[h] * pow3[nn];
                const int16_t xi = ((uint16_t)v * 3) >> 8;
                q[o++] = (int8_t)(xi - 1);
            }
        }
    }
}

static void ggml_cmt_unpack_row_pq2_0(const void * vx, int64_t ne00, uint8_t * ring_slot) {
    const int64_t nb = ne00 / QK_PQ2_0;
    const block_pq2_0 * x = (const block_pq2_0 *)vx;
    float * d0_out = (float *)ring_slot;
    const size_t q_off = ((size_t)nb * sizeof(float) + (size_t)15u) & ~(size_t)15u;
    int8_t * q_out = (int8_t *)(ring_slot + q_off);
    for (int64_t i = 0; i < nb; ++i) {
        d0_out[i] = GGML_CPU_FP16_TO_FP32(x[i].d);
        int8_t * q = q_out + i * QK_PQ2_0;
        for (int b = 0; b < 32; ++b) {
            const uint8_t byte = x[i].qs[b];
            q[b * 4 + 0] = (int8_t)((int)((byte >> 0) & 3) - 1);
            q[b * 4 + 1] = (int8_t)((int)((byte >> 2) & 3) - 1);
            q[b * 4 + 2] = (int8_t)((int)((byte >> 4) & 3) - 1);
            q[b * 4 + 3] = (int8_t)((int)((byte >> 6) & 3) - 1);
        }
    }
}

static thread_ret_t ggml_cmt_helper_thread(void * data) {
    struct ggml_cmt_helper_slot * slot = (struct ggml_cmt_helper_slot *)data;
    if (slot->helper_pu >= 0) {
        ggml_topology_bind_thread_pu(slot->helper_pu);
    }
    while (!atomic_load_explicit(&slot->stop, memory_order_acquire)) {
        if (!atomic_load_explicit(&slot->active, memory_order_acquire)) {
            ggml_mutex_lock_shared(&slot->mutex);
            while (!atomic_load_explicit(&slot->active, memory_order_acquire) &&
                   !atomic_load_explicit(&slot->stop, memory_order_acquire)) {
                ggml_cond_wait(&slot->cond, &slot->mutex);
            }
            ggml_mutex_unlock_shared(&slot->mutex);
            if (atomic_load_explicit(&slot->stop, memory_order_acquire)) {
                break;
            }
        }

        const int tail = atomic_load_explicit(&slot->tail, memory_order_relaxed);
        const int head = atomic_load_explicit(&slot->head, memory_order_acquire);
        if (tail == head) {
            ggml_thread_cpu_relax();
            continue;
        }
        const struct ggml_cmt_cmd cmd = slot->ring[tail & (GGML_CMT_QUEUE_SIZE - 1)];
        atomic_store_explicit(&slot->tail, tail + 1, memory_order_release);

        if (cmd.type == GGML_CMT_CMD_PREFETCH) {
            const char * p = (const char *)cmd.ptr0;
            const int64_t step = cmd.arg1 > 0 ? cmd.arg1 : 64;
            for (int64_t c = 0; c < cmd.arg0; ++c) {
                const char * row_p = p + (size_t)c * cmd.stride;
                for (int64_t off = 0; off < cmd.arg2; off += step) {
                    ggml_cmt_prefetch_l2(row_p + off);
                }
            }
        } else if (cmd.type == GGML_CMT_CMD_UNPACK_PTQ1_PQ2 && slot->unpack_ring) {
            const int64_t ir0 = cmd.arg0;
            const int64_t ir1 = cmd.arg1;
            const int64_t ne00 = cmd.arg2;
            const char * base = (const char *)cmd.ptr0;
            for (int64_t r = ir0; r < ir1; ++r) {
                while ((r - (int64_t)atomic_load_explicit(&slot->unpack_consumed_row, memory_order_acquire)) >= GGML_CMT_UNPACK_SLOTS) {
                    if (atomic_load_explicit(&slot->cancel_seq, memory_order_acquire) != cmd.seq ||
                        atomic_load_explicit(&slot->stop, memory_order_acquire) ||
                        !atomic_load_explicit(&slot->active, memory_order_acquire)) {
                        goto cancel_unpack;
                    }
                    ggml_thread_cpu_relax();
                }
                if (atomic_load_explicit(&slot->cancel_seq, memory_order_acquire) != cmd.seq) {
                    break;
                }
                const int sidx = (int)(r & (GGML_CMT_UNPACK_SLOTS - 1));
                uint8_t * rdst = slot->unpack_ring + (size_t)sidx * GGML_CMT_UNPACK_SLOT_BYTES;
                if (cmd.qtype == GGML_TYPE_PTQ1_0) {
                    ggml_cmt_unpack_row_ptq1_0(base + (size_t)r * cmd.stride, ne00, rdst);
                } else {
                    ggml_cmt_unpack_row_pq2_0(base + (size_t)r * cmd.stride, ne00, rdst);
                }
                atomic_store_explicit(&slot->unpack_slot_row[sidx], (int32_t)r, memory_order_release);
            }
        cancel_unpack:;
        } else if (cmd.type == GGML_CMT_CMD_QUANT_Q8) {
            const struct ggml_type_traits_cpu * traits = ggml_get_type_traits_cpu(cmd.qtype);
            if (traits && traits->from_float && cmd.ptr0 && cmd.ptr1) {
                traits->from_float((const float *)cmd.ptr0, cmd.ptr1, cmd.arg0);
            }
            atomic_store_explicit(&slot->quant_done_seq, cmd.seq, memory_order_release);
        }
    }
    return (thread_ret_t)0;
}

int ggml_threadpool_cmt_helper_mode(struct ggml_threadpool * tp) {
    return tp ? tp->cmt_helper_mode : GGML_CMT_HELPER_OFF;
}

bool ggml_threadpool_has_cmt_helper(struct ggml_threadpool * tp, int ith) {
    return tp && tp->cmt_helper_mode != GGML_CMT_HELPER_OFF &&
           ith >= 0 && ith < tp->n_threads &&
           tp->cmt_helpers[ith] && tp->cmt_helpers[ith]->started;
}

static bool ggml_cmt_push_cmd(struct ggml_cmt_helper_slot * slot, const struct ggml_cmt_cmd * cmd) {
    if (!slot || !slot->started || !atomic_load_explicit(&slot->active, memory_order_relaxed)) {
        return false;
    }
    const int head = atomic_load_explicit(&slot->head, memory_order_relaxed);
    const int tail = atomic_load_explicit(&slot->tail, memory_order_acquire);
    if ((head - tail) >= GGML_CMT_QUEUE_SIZE) {
        return false;
    }
    slot->ring[head & (GGML_CMT_QUEUE_SIZE - 1)] = *cmd;
    atomic_store_explicit(&slot->head, head + 1, memory_order_release);
    return true;
}

void ggml_threadpool_cmt_prefetch(struct ggml_threadpool * tp, int ith, const void * base, size_t stride, int64_t count, int64_t line_step) {
    if (!ggml_threadpool_has_cmt_helper(tp, ith) || !base || count <= 0) {
        return;
    }
    struct ggml_cmt_cmd cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.type   = GGML_CMT_CMD_PREFETCH;
    cmd.ptr0   = base;
    cmd.stride = stride;
    cmd.arg0   = count;
    cmd.arg1   = line_step > 0 ? line_step : 64;
    cmd.arg2   = (stride > 0) ? (int64_t)stride : 64;
    ggml_cmt_push_cmd(tp->cmt_helpers[ith], &cmd);
}

void ggml_threadpool_cmt_quant_q8(struct ggml_threadpool * tp, int ith, const float * src, void * dst, int64_t n, enum ggml_type qtype) {
    if (!ggml_threadpool_has_cmt_helper(tp, ith) || !src || !dst || n <= 0) {
        return;
    }
    struct ggml_cmt_helper_slot * slot = tp->cmt_helpers[ith];
    const int seq = atomic_load_explicit(&slot->quant_submit_seq, memory_order_relaxed) + 1;
    struct ggml_cmt_cmd cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.type  = GGML_CMT_CMD_QUANT_Q8;
    cmd.seq   = seq;
    cmd.ptr0  = src;
    cmd.ptr1  = dst;
    cmd.arg0  = n;
    cmd.qtype = qtype;
    if (ggml_cmt_push_cmd(slot, &cmd)) {
        atomic_store_explicit(&slot->quant_submit_seq, seq, memory_order_relaxed);
    } else {
        const struct ggml_type_traits_cpu * traits = ggml_get_type_traits_cpu(qtype);
        if (traits && traits->from_float) {
            traits->from_float(src, dst, n);
        }
        atomic_store_explicit(&slot->quant_submit_seq, seq, memory_order_relaxed);
        atomic_store_explicit(&slot->quant_done_seq, seq, memory_order_release);
    }
}

void ggml_threadpool_cmt_wait_quant(struct ggml_threadpool * tp, int ith) {
    if (!ggml_threadpool_has_cmt_helper(tp, ith)) {
        return;
    }
    struct ggml_cmt_helper_slot * slot = tp->cmt_helpers[ith];
    const int target = atomic_load_explicit(&slot->quant_submit_seq, memory_order_relaxed);
    while (atomic_load_explicit(&slot->quant_done_seq, memory_order_acquire) < target) {
        ggml_thread_cpu_relax();
    }
}

void ggml_threadpool_numa_steal_init(struct ggml_threadpool * tp, int ith, int gen, int total_subchunks) {
    if (!tp || ith < 0 || ith >= tp->n_threads || !tp->numa_steal[ith]) {
        return;
    }
    const int g = gen & (GGML_NUMA_STEAL_SLOTS - 1);
    const int clear_g = (gen + (GGML_NUMA_STEAL_SLOTS / 2)) & (GGML_NUMA_STEAL_SLOTS - 1);
    atomic_store_explicit(&tp->numa_steal[ith]->limit[g], total_subchunks, memory_order_release);
    atomic_store_explicit(&tp->numa_steal[ith]->cursor[clear_g], 0, memory_order_relaxed);
    atomic_store_explicit(&tp->numa_steal[ith]->limit[clear_g], 0, memory_order_relaxed);
}

int ggml_threadpool_numa_steal_next(struct ggml_threadpool * tp, int ith, int gen, int * out_owner_ith) {
    if (!tp || ith < 0 || ith >= tp->n_threads || !tp->numa_steal[ith]) {
        return -1;
    }
    const int g = gen & (GGML_NUMA_STEAL_SLOTS - 1);
    // 1. Pop from own NUMA-local cursor first.
    {
        int lim = atomic_load_explicit(&tp->numa_steal[ith]->limit[g], memory_order_acquire);
        if (lim > 0) {
            int sub = atomic_fetch_add_explicit(&tp->numa_steal[ith]->cursor[g], 1, memory_order_acq_rel);
            if (sub < lim) {
                if (out_owner_ith) *out_owner_ith = ith;
                return sub;
            }
        }
    }
    // 2. Steal ONLY from sibling workers in the SAME NUMA node (0 cross-NUMA traffic!).
    const int my_slot = tp->worker_node_slot[ith];
    const int nth = atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK;
    for (int offset = 1; offset < nth; ++offset) {
        const int peer = (ith + offset) % nth;
        if (tp->worker_node_slot[peer] != my_slot || !tp->numa_steal[peer]) {
            continue;
        }
        int lim = atomic_load_explicit(&tp->numa_steal[peer]->limit[g], memory_order_acquire);
        if (lim <= 0) continue;
        int cur = atomic_load_explicit(&tp->numa_steal[peer]->cursor[g], memory_order_relaxed);
        if (cur >= lim) continue;
        int sub = atomic_fetch_add_explicit(&tp->numa_steal[peer]->cursor[g], 1, memory_order_acq_rel);
        if (sub < lim) {
            if (out_owner_ith) *out_owner_ith = peer;
            return sub;
        }
    }
    return -1;
}

int ggml_threadpool_next_mm_seq(struct ggml_threadpool * tp, int ith) {
    if (!tp || ith < 0 || ith >= tp->n_threads || !tp->workers) {
        return 0;
    }
    return tp->workers[ith].mm_seq++;
}

void ggml_barrier_numa_local(struct ggml_threadpool * tp, int ith) {
    int n_threads = atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_threads <= 1 || !tp || ith < 0 || ith >= n_threads || tp->n_numa_active <= 1 || n_threads != tp->n_threads) {
        return;
    }
    const int slot = tp->worker_node_slot[ith];
    struct ggml_numa_barrier_node * nb = tp->numa_barriers[slot];
    if (!nb || nb->n_workers <= 1) {
        return;
    }
    const int local_gen = atomic_load_explicit(&nb->passed, memory_order_relaxed);
    const int arr       = atomic_fetch_add_explicit(&nb->arrived, 1, memory_order_acq_rel);
    if (arr < nb->n_workers - 1) {
        int it = 0;
        while (atomic_load_explicit(&nb->passed, memory_order_acquire) == local_gen) {
            ggml_barrier_wait_yield(it++);
        }
        return;
    }
    atomic_store_explicit(&nb->arrived, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&nb->passed, 1, memory_order_release);
}

void ggml_barrier(struct ggml_threadpool * tp) {
    int n_threads = atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_threads == 1) {
        return;
    }

    const int ith = g_ggml_tls_ith;
    if (tp->hier_barrier_enabled && tp->n_numa_active > 1 && n_threads == tp->n_threads &&
        ith >= 0 && ith < n_threads) {
        const int slot = tp->worker_node_slot[ith];
        struct ggml_numa_barrier_node * nb = tp->numa_barriers[slot];
        if (nb && nb->n_workers > 0) {
            const int local_gen = atomic_load_explicit(&nb->passed, memory_order_relaxed);
            const int arr       = atomic_fetch_add_explicit(&nb->arrived, 1, memory_order_acq_rel);
            if (arr < nb->n_workers - 1) {
                int it = 0;
                while (atomic_load_explicit(&nb->passed, memory_order_acquire) == local_gen) {
                    ggml_barrier_wait_yield(it++);
                }
                return;
            }
            // Last arriver on this NUMA node: reset local arrived and join global leader barrier.
            atomic_store_explicit(&nb->arrived, 0, memory_order_relaxed);
            const int glob_gen = atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed);
            const int garr     = atomic_fetch_add_explicit(&tp->n_barrier, 1, memory_order_acq_rel);
            if (garr == tp->n_numa_active - 1) {
                atomic_store_explicit(&tp->n_barrier, 0, memory_order_relaxed);
                atomic_fetch_add_explicit(&tp->n_barrier_passed, 1, memory_order_release);
            } else {
                int it = 0;
                while (atomic_load_explicit(&tp->n_barrier_passed, memory_order_acquire) == glob_gen) {
                    ggml_barrier_wait_yield(it++);
                }
            }
            atomic_fetch_add_explicit(&nb->passed, 1, memory_order_release);
            return;
        }
    }

#ifdef GGML_USE_OPENMP
    #pragma omp barrier
#else

    int n_passed = atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed);

    // enter barrier (full seq-cst fence)
    int n_barrier = atomic_fetch_add_explicit(&tp->n_barrier, 1, memory_order_seq_cst);

    if (n_barrier == (n_threads - 1)) {
        // last thread
        atomic_store_explicit(&tp->n_barrier, 0, memory_order_relaxed);

        // exit barrier (full seq-cst fence)
        atomic_fetch_add_explicit(&tp->n_barrier_passed, 1, memory_order_seq_cst);
        return;
    }

    // wait for other threads with adaptive spin-then-yield
    int it = 0;
    while (atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed) == n_passed) {
        ggml_barrier_wait_yield(it++);
    }

    // exit barrier (full seq-cst fence)
    // TSAN doesn't support standalone fence yet, we use a dummy read-modify-write instead
    #ifdef GGML_TSAN_ENABLED
    atomic_fetch_add_explicit(&tp->n_barrier_passed, 0, memory_order_seq_cst);
    #else
    atomic_thread_fence(memory_order_seq_cst);
    #endif
#endif
}

void ggml_threadpool_chunk_set(struct ggml_threadpool * tp, int value) {
    atomic_store_explicit(&tp->current_chunk, value, memory_order_relaxed);
}

int ggml_threadpool_chunk_add(struct ggml_threadpool * tp, int value) {
    return atomic_fetch_add_explicit(&tp->current_chunk, value, memory_order_relaxed);
}

#if defined(__gnu_linux__)
static cpu_set_t ggml_get_numa_affinity(void) {
    cpu_set_t cpuset;
    pthread_t thread;
    thread = pthread_self();
    CPU_ZERO(&cpuset);
    pthread_getaffinity_np(thread, sizeof(cpu_set_t), &cpuset);
    return cpuset;
}
#else
static uint32_t ggml_get_numa_affinity(void) {
    return 0; // no NUMA support
}
#endif

void ggml_numa_init(enum ggml_numa_strategy numa_flag) {
    if (g_state.numa.n_nodes > 0) {
        fprintf(stderr, "ggml_numa_init: NUMA already initialized\n");

        return;
    }

#if defined(__gnu_linux__)
    struct stat st;
    char path[256];
    int rv;

    // set numa scheme
    g_state.numa.numa_strategy = numa_flag;

    GGML_PRINT_DEBUG("numa strategy %u\n",g_state.numa.numa_strategy);

    g_state.numa.cpuset = ggml_get_numa_affinity();

    // enumerate nodes
    while (g_state.numa.n_nodes < GGML_NUMA_MAX_NODES) {
        rv = snprintf(path, sizeof(path), "/sys/devices/system/node/node%u", g_state.numa.n_nodes);
        GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
        if (stat(path, &st) != 0) { break; }
        ++g_state.numa.n_nodes;
    }

    // enumerate CPUs
    while (g_state.numa.total_cpus < GGML_NUMA_MAX_CPUS) {
        rv = snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u", g_state.numa.total_cpus);
        GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
        if (stat(path, &st) != 0) { break; }
        ++g_state.numa.total_cpus;
    }

    GGML_PRINT_DEBUG("found %u numa nodes, %u CPUs\n", g_state.numa.n_nodes, g_state.numa.total_cpus);

    // figure out which node we're on
    uint current_cpu;
    int getcpu_ret = 0;
#if __GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ > 33) || defined(__COSMOPOLITAN__)
    getcpu_ret = getcpu(&current_cpu, &g_state.numa.current_node);
#else
    // old glibc doesn't have a wrapper for this call. Fall back on direct syscall
#   if !defined(SYS_getcpu) && defined(SYS_get_cpu)
#       define SYS_getcpu SYS_get_cpu // some older glibc versions use this name
#   endif
    getcpu_ret = syscall(SYS_getcpu, &current_cpu, &g_state.numa.current_node);
#endif

    if (g_state.numa.n_nodes < 1 || g_state.numa.total_cpus < 1 || getcpu_ret != 0) {
        g_state.numa.n_nodes = 0;
        return;
    }

    GGML_PRINT_DEBUG("found our process on numa node %u, CPU %u\n", g_state.numa.current_node, current_cpu);

    for (uint32_t n = 0; n < g_state.numa.n_nodes; ++n) {
        struct ggml_numa_node * node = &g_state.numa.nodes[n];
        GGML_PRINT_DEBUG("CPUs on node %u:", n);
        node->n_cpus = 0;
        for (uint32_t c = 0; c < g_state.numa.total_cpus; ++c) {
            rv = snprintf(path, sizeof(path), "/sys/devices/system/node/node%u/cpu%u", n, c);
            GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
            if (stat(path, &st) == 0) {
                node->cpus[node->n_cpus++] = c;
                GGML_PRINT_DEBUG(" %u", c);
            }
        }
        GGML_PRINT_DEBUG("\n");
    }

    if (ggml_is_numa()) {
        FILE *fptr = fopen("/proc/sys/kernel/numa_balancing", "r");
        if (fptr != NULL) {
            char buf[42];
            if (fgets(buf, sizeof(buf), fptr) && strncmp(buf, "0\n", sizeof(buf)) != 0) {
                GGML_LOG_WARN("/proc/sys/kernel/numa_balancing is enabled, this has been observed to impair performance\n");
            }
            fclose(fptr);
        }
    }
#else
    g_state.numa.numa_strategy = numa_flag;
    {
        const struct ggml_topology_snapshot * snap = ggml_topology_get_snapshot();
        if (snap && snap->n_numa_nodes > 1) {
            g_state.numa.n_nodes    = (uint32_t)snap->n_numa_nodes;
            g_state.numa.total_cpus = (uint32_t)snap->n_pus;
        }
    }
#endif
}

bool ggml_is_numa(void) {
    return g_state.numa.n_nodes > 1;
}

#if defined(__ARM_ARCH)
#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
static void ggml_init_arm_arch_features(void) {
    ggml_arm_arch_features.sve_cnt = svcntb();
}
#else
static void ggml_init_arm_arch_features(void) {}
#endif
#endif // __ARM_ARCH

#if defined(__riscv) && defined(__riscv_v_intrinsic)
#include <riscv_vector.h>
static void ggml_init_riscv_arch_features(void) {
    ggml_riscv_arch_features.rvv_vlen = __riscv_vlenb();
}
#else
static void ggml_init_riscv_arch_features(void) {}
#endif

struct ggml_tensor * ggml_new_i32(struct ggml_context * ctx, int32_t value) {
    GGML_ASSERT(!ggml_get_no_alloc(ctx));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);

    ggml_set_i32(result, value);

    return result;
}

struct ggml_tensor * ggml_new_f32(struct ggml_context * ctx, float value) {
    GGML_ASSERT(!ggml_get_no_alloc(ctx));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

    ggml_set_f32(result, value);

    return result;
}

struct ggml_tensor * ggml_set_i32 (struct ggml_tensor * tensor, int32_t value) {
    const int n     = ggml_nrows(tensor);
    const int nc    = tensor->ne[0];
    const size_t n1 = tensor->nb[1];

    char * const data = tensor->data;

    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                assert(tensor->nb[0] == sizeof(int8_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i8(nc, (int8_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I16:
            {
                assert(tensor->nb[0] == sizeof(int16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i16(nc, (int16_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I32:
            {
                assert(tensor->nb[0] == sizeof(int32_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i32(nc, (int32_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_F16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f16(nc, (ggml_fp16_t *)(data + i*n1), GGML_CPU_FP32_TO_FP16(value));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_bf16(nc, (ggml_bf16_t *)(data + i*n1), GGML_FP32_TO_BF16(value));
                }
            } break;
        case GGML_TYPE_F32:
            {
                assert(tensor->nb[0] == sizeof(float));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f32(nc, (float *)(data + i*n1), value);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    return tensor;
}

struct ggml_tensor * ggml_set_f32(struct ggml_tensor * tensor, float value) {
    const int n     = ggml_nrows(tensor);
    const int nc    = tensor->ne[0];
    const size_t n1 = tensor->nb[1];

    char * const data = tensor->data;

    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                assert(tensor->nb[0] == sizeof(int8_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i8(nc, (int8_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I16:
            {
                assert(tensor->nb[0] == sizeof(int16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i16(nc, (int16_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I32:
            {
                assert(tensor->nb[0] == sizeof(int32_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i32(nc, (int32_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_F16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f16(nc, (ggml_fp16_t *)(data + i*n1), GGML_CPU_FP32_TO_FP16(value));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                assert(tensor->nb[0] == sizeof(ggml_bf16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_bf16(nc, (ggml_bf16_t *)(data + i*n1), GGML_FP32_TO_BF16(value));
                }
            } break;
        case GGML_TYPE_F32:
            {
                assert(tensor->nb[0] == sizeof(float));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f32(nc, (float *)(data + i*n1), value);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    return tensor;
}

int32_t ggml_get_i32_1d(const struct ggml_tensor * tensor, int i) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        return ggml_get_i32_nd(tensor, id[0], id[1], id[2], id[3]);
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int8_t));
                return ((int8_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int16_t));
                return ((int16_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int32_t));
                return ((int32_t *)(tensor->data))[i];
            }
        case GGML_TYPE_F16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_fp16_t));
                return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_bf16_t));
                return GGML_BF16_TO_FP32(((ggml_bf16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(float));
                return ((float *)(tensor->data))[i];
            }
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_set_i32_1d(const struct ggml_tensor * tensor, int i, int32_t value) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        ggml_set_i32_nd(tensor, id[0], id[1], id[2], id[3], value);
        return;
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int8_t));
                ((int8_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int16_t));
                ((int16_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int32_t));
                ((int32_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_F16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_fp16_t));
                ((ggml_fp16_t *)(tensor->data))[i] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_bf16_t));
                ((ggml_bf16_t *)(tensor->data))[i] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(float));
                ((float *)(tensor->data))[i] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

int32_t ggml_get_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            return ((int8_t *) data)[0];
        case GGML_TYPE_I16:
            return ((int16_t *) data)[0];
        case GGML_TYPE_I32:
            return ((int32_t *) data)[0];
        case GGML_TYPE_F16:
            return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *) data)[0]);
        case GGML_TYPE_BF16:
            return GGML_BF16_TO_FP32(((ggml_bf16_t *) data)[0]);
        case GGML_TYPE_F32:
            return ((float *) data)[0];
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_set_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, int32_t value) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(data))[0] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(data))[0] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(data))[0] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

float ggml_get_f32_1d(const struct ggml_tensor * tensor, int i) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        return ggml_get_f32_nd(tensor, id[0], id[1], id[2], id[3]);
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                return ((int8_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I16:
            {
                return ((int16_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I32:
            {
                return ((int32_t *)(tensor->data))[i];
            }
        case GGML_TYPE_F16:
            {
                return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_BF16:
            {
                return GGML_BF16_TO_FP32(((ggml_bf16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_F32:
            {
                return ((float *)(tensor->data))[i];
            }
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_set_f32_1d(const struct ggml_tensor * tensor, int i, float value) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        ggml_set_f32_nd(tensor, id[0], id[1], id[2], id[3], value);
        return;
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(tensor->data))[i] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(tensor->data))[i] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(tensor->data))[i] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

float ggml_get_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            return ((int8_t *) data)[0];
        case GGML_TYPE_I16:
            return ((int16_t *) data)[0];
        case GGML_TYPE_I32:
            return ((int32_t *) data)[0];
        case GGML_TYPE_F16:
            return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *) data)[0]);
        case GGML_TYPE_BF16:
            return GGML_BF16_TO_FP32(((ggml_bf16_t *) data)[0]);
        case GGML_TYPE_F32:
            return ((float *) data)[0];
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_set_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, float value) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(data))[0] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(data))[0] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(data))[0] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

////////////////////////////////////////////////////////////////////////////////

static inline void ggml_deinterleave_f32(
        float * GGML_RESTRICT dst0,
        float * GGML_RESTRICT dst1,
        const float * GGML_RESTRICT src,
        int64_t n,
        size_t bs,
        int nrc) {
    GGML_ASSERT(nrc >= 1 && nrc <= 2);

    if (nrc == 1) {
        memcpy(dst0, src, n * sizeof(float));
        return;
    }

    for (int64_t i = 0; i < n; ++i) {
        dst0[i     ] = src[2*i + 0     ];
        dst1[i     ] = src[2*i + 1     ];
        dst0[bs + i] = src[2*i + 0 + 16];
        dst1[bs + i] = src[2*i + 1 + 16];
    }
}

// ggml_compute_forward_mul_mat

static void ggml_compute_forward_mul_mat_one_chunk(
    const struct ggml_compute_params * params,
    struct ggml_tensor * dst,
    const enum ggml_type type,
    const int64_t num_rows_per_vec_dot,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const bool src1_cont = ggml_is_contiguous(src1);

    ggml_vec_dot_t const vec_dot      = type_traits_cpu[type].vec_dot;
    enum ggml_type const vec_dot_type = type_traits_cpu[type].vec_dot_type;

    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    //printf("ir0_start = %6lld, ir0_end = %6lld, ir1_start = %6lld, ir1_end = %6lld\n", ir0_start, ir0_end, ir1_start, ir1_end);

    // threads with no work simply yield (not sure if it helps)
    if (ir0_start >= ir0_end || ir1_start >= ir1_end) {
        return;
    }

    int64_t sparse_n_rows = 0;
    const uint32_t * sparse_mask = ggml_topology_get_sparse_row_mask(dst, &sparse_n_rows);

    const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
    const size_t row_size = ggml_row_size(vec_dot_type, ne10);

    assert(ne12 % ne02 == 0);
    assert(ne13 % ne03 == 0);

    if (sparse_mask != NULL && sparse_n_rows == ne01 && (ir1_end - ir1_start) == 1 && r2 == 1 && r3 == 1 && dst->type == GGML_TYPE_F32) {
        const int64_t ir1 = ir1_start;
        const int64_t i13 = (ir1 / (ne12 * ne1));
        const int64_t i12 = (ir1 - i13 * ne12 * ne1) / ne1;
        const int64_t i11 = (ir1 - i13 * ne12 * ne1 - i12 * ne1);
        const int64_t i03 = i13;
        const int64_t i02 = i12;
        const char * src0_row = (const char *)src0->data + (i02 * nb02 + i03 * nb03);
        const char * src1_col = (const char *)wdata +
            (src1_cont || src1->type != vec_dot_type
                ? (i11 + i12 * ne11 + i13 * ne12 * ne11) * row_size
                : (i11 * nb11 + i12 * nb12 + i13 * nb13));
        float * dst_col = (float *)((char *)dst->data + (i11 * nb1 + i12 * nb2 + i13 * nb3));
        for (int64_t r = ir0_start; r < ir0_end; ++r) {
            dst_col[r] = -INFINITY;
        }
        int64_t ir0 = ir0_start;
        while (ir0 < ir0_end) {
            if ((ir0 & 31) == 0 && ir0 + 32 <= ir0_end && sparse_mask[ir0 >> 5] == 0) {
                ir0 += 32;
                continue;
            }
            if ((sparse_mask[ir0 >> 5] & (1u << (ir0 & 31))) != 0) {
                vec_dot(ne00, &dst_col[ir0], 0, src0_row + ir0 * nb01, 0, src1_col, 0, 1);
            }
            ++ir0;
        }
        return;
    }

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX__) && !defined(__AVX2__)
    if (type == GGML_TYPE_Q6_K && num_rows_per_vec_dot == 1 && (ir1_end - ir1_start) == 1 &&
        r2 == 1 && r3 == 1 && dst->type == GGML_TYPE_F32 && (ne00 % QK_K) == 0) {
        const int64_t ir1 = ir1_start;
        const int64_t i13 = (ir1 / (ne12 * ne1));
        const int64_t i12 = (ir1 - i13 * ne12 * ne1) / ne1;
        const int64_t i11 = (ir1 - i13 * ne12 * ne1 - i12 * ne1);
        const char * src0_row = (const char *)src0->data + (i12 * nb02 + i13 * nb03);
        const char * src1_col = (const char *)wdata +
            (src1_cont || src1->type != vec_dot_type
                ? (i11 + i12 * ne11 + i13 * ne12 * ne11) * row_size
                : (i11 * nb11 + i12 * nb12 + i13 * nb13));
        float * dst_col = (float *)((char *)dst->data + (i11 * nb1 + i12 * nb2 + i13 * nb3));
        int64_t ir0 = ir0_start;
        for (; ir0 + 4 <= ir0_end; ir0 += 4) {
            ggml_wukong_vec_dot_q6_K_q8_K_4rows((int)ne00, &dst_col[ir0], src0_row + ir0 * nb01, nb01, src1_col);
        }
        for (; ir0 < ir0_end; ++ir0) {
            vec_dot(ne00, &dst_col[ir0], 0, src0_row + ir0 * nb01, 0, src1_col, 0, 1);
        }
        return;
    }
#endif

    // block-tiling attempt
    const int64_t blck_0 = 16;
    const int64_t blck_1 = 16;

    const size_t src1_col_stride = src1_cont || src1->type != vec_dot_type ? row_size : nb11;

    // Exp F4: Asymmetric CMT sibling helper lookahead prefetch or L2-ring PTQ1_0/PQ2_0 unpack
    if (!params->use_ref && (ir1_end - ir1_start) == 1 && r2 == 1 && r3 == 1 &&
        num_rows_per_vec_dot == 1 && ggml_threadpool_has_cmt_helper(params->threadpool, params->ith)) {
        const int hmode = ggml_threadpool_cmt_helper_mode(params->threadpool);
        const int64_t ir1 = ir1_start;
        const int64_t i13 = (ir1 / (ne12 * ne1));
        const int64_t i12 = (ir1 - i13 * ne12 * ne1) / ne1;
        const int64_t i11 = (ir1 - i13 * ne12 * ne1 - i12 * ne1);
        const char * src0_row = (const char *)src0->data + (i12 * nb02 + i13 * nb03);
        const char * src1_col = (const char *)wdata +
            (src1_cont || src1->type != vec_dot_type
                ? (i11 + i12 * ne11 + i13 * ne12 * ne11) * row_size
                : (i11 * nb11 + i12 * nb12 + i13 * nb13));
        float * dst_col = (float *)((char *)dst->data + (i11 * nb1 + i12 * nb2 + i13 * nb3));

        if (hmode == GGML_CMT_HELPER_UNPACK &&
            (type == GGML_TYPE_PTQ1_0 || type == GGML_TYPE_PQ2_0) &&
            nb00 == ggml_type_size(type) && (ne00 % 128) == 0 && ne00 <= 15872 && dst->type == GGML_TYPE_F32) {
            struct ggml_cmt_helper_slot * hslot = params->threadpool->cmt_helpers[params->ith];
            if (hslot && hslot->unpack_ring) {
                const int64_t nb = ne00 / 128;
                const size_t q_off = ((size_t)nb * sizeof(float) + (size_t)15u) & ~(size_t)15u;
                const int seq = atomic_fetch_add_explicit(&hslot->cancel_seq, 1, memory_order_acq_rel) + 1;
                atomic_store_explicit(&hslot->unpack_consumed_row, (int32_t)(ir0_start - 1), memory_order_relaxed);
                for (int sidx = 0; sidx < GGML_CMT_UNPACK_SLOTS; ++sidx) {
                    atomic_store_explicit(&hslot->unpack_slot_row[sidx], -1, memory_order_relaxed);
                }
                struct ggml_cmt_cmd ucmd;
                memset(&ucmd, 0, sizeof(ucmd));
                ucmd.type   = GGML_CMT_CMD_UNPACK_PTQ1_PQ2;
                ucmd.seq    = seq;
                ucmd.ptr0   = src0_row;
                ucmd.stride = nb01;
                ucmd.arg0   = ir0_start;
                ucmd.arg1   = ir0_end;
                ucmd.arg2   = ne00;
                ucmd.qtype  = type;
                if (ggml_cmt_push_cmd(hslot, &ucmd)) {
                    const block_q8_0 * y = (const block_q8_0 *)src1_col;
                    for (int64_t r = ir0_start; r < ir0_end; ++r) {
                        const int sidx = (int)(r & (GGML_CMT_UNPACK_SLOTS - 1));
                        while (atomic_load_explicit(&hslot->unpack_slot_row[sidx], memory_order_acquire) != (int32_t)r) {
                            ggml_thread_cpu_relax();
                        }
                        const uint8_t * rslot = hslot->unpack_ring + (size_t)sidx * GGML_CMT_UNPACK_SLOT_BYTES;
                        const float * d0_out = (const float *)rslot;
                        const int8_t * q_out = (const int8_t *)(rslot + q_off);
                        float sumf = 0.0f;
                        for (int64_t i = 0; i < nb; ++i) {
                            float sumi = 0.0f;
                            const int8_t * qx = q_out + i * 128;
                            for (int k = 0; k < 4; ++k) {
                                const block_q8_0 * yb = &y[i * 4 + k];
                                const float d1 = GGML_CPU_FP16_TO_FP32(yb->d);
                                int sumi_block = 0;
                                const int8_t * qxk = qx + k * 32;
                                const int8_t * qyk = yb->qs;
                                for (int b = 0; b < 32; ++b) {
                                    sumi_block += (int)qxk[b] * (int)qyk[b];
                                }
                                sumi += d1 * sumi_block;
                            }
                            sumf += d0_out[i] * sumi;
                        }
                        dst_col[r] = sumf;
                        atomic_store_explicit(&hslot->unpack_consumed_row, (int32_t)r, memory_order_release);
                    }
                    return;
                }
            }
        } else if (hmode == GGML_CMT_HELPER_PREFETCH && (ir0_end - ir0_start) >= 8) {
            ggml_threadpool_cmt_prefetch(params->threadpool, params->ith, src0_row + ir0_start * nb01, nb01, ir0_end - ir0_start, 64);
        }
    }

    // attempt to reduce false-sharing (does not seem to make a difference)
    // 16 * 2, accounting for mmla kernels
    float tmp[32];

    const int64_t nr0_split = (ir0_end - ir0_start) / num_rows_per_vec_dot; // rows per stream
    const int64_t ir0_end_split = ir0_start + nr0_split;
    const int64_t blck_0_split = blck_0 / num_rows_per_vec_dot;

    for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
        for (int64_t iir0 = ir0_start; iir0 < ir0_end_split; iir0 += blck_0_split) {
            for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ir1 += num_rows_per_vec_dot) {
                const int64_t i13 = (ir1 / (ne12 * ne1));
                const int64_t i12 = (ir1 - i13 * ne12 * ne1) / ne1;
                const int64_t i11 = (ir1 - i13 * ne12 * ne1 - i12 * ne1);

                // broadcast src0 into src1
                const int64_t i03 = i13 / r3;
                const int64_t i02 = i12 / r2;

                const int64_t i1 = i11;
                const int64_t i2 = i12;
                const int64_t i3 = i13;

                const char * src0_row = (const char*)src0->data + (0 + i02 * nb02 + i03 * nb03);

                // desc: when src1 is not a contiguous memory block we have to calculate the offset using the strides
                //       if it is, then we have either copied the data to params->wdata and made it contiguous or we are using
                //       the original src1 data pointer, so we should index using the indices directly
                // TODO: this is a bit of a hack, we should probably have a better way to handle this
                const char * src1_col = (const char*)wdata +
                    (src1_cont || src1->type != vec_dot_type
                        ? (i11 + i12 * ne11 + i13 * ne12 * ne11) * row_size
                        : (i11 * nb11 + i12 * nb12 + i13 * nb13));
                float * dst_col = (float*)((char*)dst->data + (i1 * nb1 + i2 * nb2 + i3 * nb3));

                //for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                //    vec_dot(ne00, &dst_col[ir0], src0_row + ir0*nb01, src1_col);
                //}

                const bool lmhead_stream = (ne01 >= 32768 && ggml_topology_lmhead_stream_enabled());
                for (int64_t ir0 = iir0; ir0 < iir0 + blck_0_split && ir0 < ir0_end_split; ++ir0) {
#if defined(__SSE__) || defined(__AVX__)
                    if (lmhead_stream && ir0 + 2 < ir0_end_split) {
                        const char * pf_row = src0_row + (ir0 + 2) * nb01;
                        _mm_prefetch(pf_row, _MM_HINT_NTA);
                        if (nb01 >= 256) {
                            _mm_prefetch(pf_row + 128, _MM_HINT_NTA);
                        }
                    }
#else
                    GGML_UNUSED(lmhead_stream);
#endif
                    vec_dot(ne00, &tmp[(ir0 - iir0) * num_rows_per_vec_dot], (num_rows_per_vec_dot > 1 ? 16 : 0), src0_row + ir0 * nb01, (num_rows_per_vec_dot > 1 ? nb01 * nr0_split : 0), src1_col, (num_rows_per_vec_dot > 1 ? src1_col_stride : 0), num_rows_per_vec_dot);
                }

                const int64_t n = MIN(iir0 + blck_0_split, ir0_end_split) - iir0;
                float * dst0 = dst_col + iir0;
                ggml_deinterleave_f32(dst0, dst0 + nr0_split, tmp, n, nb1 / nb0, num_rows_per_vec_dot);
            }
        }
    }
}

// converts n BF16 values (whole blocks of vec_dot_type) to vec_dot_type: widened directly to F32, otherwise via F32 in chunks
static void ggml_cpu_bf16_to_vec_dot_type(const ggml_bf16_t * x, void * y, int64_t n, enum ggml_type vec_dot_type) {
    if (vec_dot_type == GGML_TYPE_F32) {
        ggml_cpu_bf16_to_fp32(x, (float *) y, n);
        return;
    }

    ggml_from_float_t const from_float = type_traits_cpu[vec_dot_type].from_float;
    const int64_t bs = ggml_blck_size(vec_dot_type);

    float tmp[1024];
    const int64_t chunk = (1024/bs)*bs;
    for (int64_t i = 0; i < n; i += chunk) {
        const int64_t nc = MIN(chunk, n - i);
        ggml_cpu_bf16_to_fp32(x + i, tmp, nc);
        from_float(tmp, (char *) y + (i/bs)*ggml_type_size(vec_dot_type), nc);
    }
}

// apply the scale of a (src[2]) carried by ggml_mul_mat_ext, broadcast over dst
static void ggml_compute_forward_mul_mat_scale(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * scale = dst->src[2];
    if (!scale) {
        return;
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const size_t  nb1 = dst->nb[1], nb2 = dst->nb[2], nb3 = dst->nb[3];

    ggml_barrier(params->threadpool);

    const char * sd = (const char *) scale->data;
    const int64_t sne0 = scale->ne[0], sne1 = scale->ne[1], sne2 = scale->ne[2], sne3 = scale->ne[3];
    const int64_t nr = ne1 * ne2 * ne3;
    for (int64_t ir = ith; ir < nr; ir += nth) {
        const int64_t i1 = ir % ne1;
        const int64_t i2 = (ir / ne1) % ne2;
        const int64_t i3 = ir / (ne1 * ne2);
        float * dp = (float *) ((char *) dst->data + i1*nb1 + i2*nb2 + i3*nb3);
        const size_t so = (i1 % sne1)*scale->nb[1] + (i2 % sne2)*scale->nb[2] + (i3 % sne3)*scale->nb[3];
        for (int64_t i0 = 0; i0 < ne0; i0++) {
            dp[i0] *= *(const float *) (sd + (i0 % sne0)*scale->nb[0] + so);
        }
    }
}

void ggml_compute_forward_mul_mat(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    const int32_t hint = ggml_get_op_params_i32(dst, 1);
    if (hint == GGML_HINT_SRC0_IS_HADAMARD && !params->use_ref) {
        ggml_compute_forward_fwht(params, dst);
        return;
    }

    // If tiled is supported, it will execute the full op here and we return
    if (ggml_compute_forward_mul_mat_tiled(params, dst)) {
        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    enum ggml_type           const vec_dot_type         = type_traits_cpu[src0->type].vec_dot_type;
    ggml_from_float_t        const from_float           = type_traits_cpu[vec_dot_type].from_float;
    int64_t                  const vec_dot_num_rows     = type_traits_cpu[src0->type].nrows;

    GGML_ASSERT(ne0 == ne01);
    GGML_ASSERT(ne1 == ne11);
    GGML_ASSERT(ne2 == ne12);
    GGML_ASSERT(ne3 == ne13);

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(src0->type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // nb01 >= nb00 - src0 is not transposed
    //   compute by src0 rows

    // TODO: extract to "extra_op"
#if GGML_USE_LLAMAFILE
    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    const bool src1_cont = ggml_is_contiguous(src1);
    int64_t sparse_n_rows = 0;
    const bool is_sparse = (ggml_topology_get_sparse_row_mask(dst, &sparse_n_rows) != NULL);
    if (!params->use_ref && src1_cont && !is_sparse) {
        for (int64_t i13 = 0; i13 < ne13; i13++)
            for (int64_t i12 = 0; i12 < ne12; i12++)
                if (!llamafile_sgemm(params,
                                     ne01, ne11, ne00/ggml_blck_size(src0->type),
                                     (const char *)src0->data + i12/r2*nb02 + i13/r3*nb03,
                                     nb01/ggml_type_size(src0->type),
                                     (const char *)src1->data + i12*nb12 + i13*nb13,
                                     nb11/ggml_type_size(src1->type),
                                     (char *)dst->data + i12*nb2 + i13*nb3,
                                     nb1/ggml_type_size(dst->type),
                                     src0->type,
                                     src1->type,
                                     dst->type))
                    goto UseGgmlGemm1;
        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }
UseGgmlGemm1:;
#endif

    const size_t row_size_q = ggml_row_size(vec_dot_type, ne10);
    const char * lqb_env = getenv("BEEHIVE_LOCAL_QUANT_BARRIER");
    const bool use_local_q_no_barrier =
        (lqb_env && lqb_env[0] == '1') &&
        !params->use_ref &&
        src1->type != vec_dot_type &&
        src1->type == GGML_TYPE_F32 &&
        ne11 == 1 && ne12 == 1 && ne13 == 1 &&
        row_size_q <= 32768;

    const uint16_t node_plan = ggml_threadpool_cur_node_plan(params->threadpool, ith);

    // Exp F3: Megatron Column-Split (Col) execution across NUMA nodes
    if ((node_plan & GGML_NODE_PLAN_COL_SPLIT) != 0 && !params->use_ref &&
        src1->type == GGML_TYPE_F32 && ne11 == 1 && ne12 == 1 && ne13 == 1 &&
        ne02 == 1 && ne03 == 1 && !dst->src[2] &&
        params->threadpool && params->threadpool->n_numa_active > 1) {
        struct ggml_threadpool * tp = params->threadpool;
        int slot = 0, local_ith = 0, local_nth = 1;
        if (ggml_threadpool_numa_local_rank(tp, ith, &slot, &local_ith, &local_nth)) {
            const int n_numa = tp->n_numa_active;
            const bool worker_grouped = ggml_threadpool_col_split_worker_grouped(tp, src0);
            const int64_t ne00_s = worker_grouped ? (ne00 / nth) * (int64_t)local_nth : (ne00 / n_numa);
            void * col_shard = ggml_threadpool_get_col_shard(tp, src0, slot, 1, nb01, worker_grouped);
            float * col_partial = ggml_threadpool_get_col_partial(tp, slot, (size_t)ne01 * sizeof(float));
            const size_t q_bytes_s = ggml_row_size(vec_dot_type, ne00_s);
            void * wdata_s = ggml_threadpool_get_wdata_numa(tp, ith, q_bytes_s);
            if (col_shard && col_partial && (wdata_s || q_bytes_s <= 32768)) {
#if defined(_MSC_VER)
                __declspec(align(64)) uint8_t col_local_q[32768];
#else
                _Alignas(64) uint8_t col_local_q[32768];
#endif
                if (vec_dot_type != GGML_TYPE_F32) {
                    if (wdata_s) {
                        if (worker_grouped) {
                            const int64_t chunk_elems = ne00 / nth;
                            const size_t chunk_q_bytes = ggml_row_size(vec_dot_type, chunk_elems);
                            const int w_ith = ggml_threadpool_node_worker_ith(tp, slot, local_ith);
                            if (w_ith >= 0) {
                                const float * s_ptr = (const float *)((const char *)src1->data + (size_t)w_ith * (size_t)chunk_elems * nb10);
                                from_float(s_ptr, (char *)wdata_s + (size_t)local_ith * chunk_q_bytes, chunk_elems);
                            }
                        } else {
                            const int64_t k_off = (int64_t)slot * ne00_s;
                            const float * src1_slice = (const float *)((const char *)src1->data + (size_t)k_off * nb10);
                            const int64_t bs = ggml_blck_size(vec_dot_type);
                            const size_t nbw0 = ggml_type_size(vec_dot_type);
                            const int64_t nblk_s = ne00_s / bs;
                            const int64_t b0 = (local_ith * nblk_s) / local_nth;
                            const int64_t b1 = ((local_ith + 1) * nblk_s) / local_nth;
                            if (b1 > b0) {
                                from_float(src1_slice + b0 * bs, (char *)wdata_s + b0 * nbw0, (b1 - b0) * bs);
                            }
                        }
                        ggml_barrier_numa_local(tp, ith);
                    } else {
                        wdata_s = col_local_q;
                        if (worker_grouped) {
                            const int64_t chunk_elems = ne00 / nth;
                            const size_t chunk_q_bytes = ggml_row_size(vec_dot_type, chunk_elems);
                            for (int li = 0; li < local_nth; ++li) {
                                const int w_ith = ggml_threadpool_node_worker_ith(tp, slot, li);
                                if (w_ith >= 0) {
                                    const float * s_ptr = (const float *)((const char *)src1->data + (size_t)w_ith * (size_t)chunk_elems * nb10);
                                    from_float(s_ptr, (char *)wdata_s + (size_t)li * chunk_q_bytes, chunk_elems);
                                }
                            }
                        } else {
                            const int64_t k_off = (int64_t)slot * ne00_s;
                            const float * src1_slice = (const float *)((const char *)src1->data + (size_t)k_off * nb10);
                            from_float(src1_slice, wdata_s, ne00_s);
                        }
                    }
                } else {
                    const int64_t k_off = (int64_t)slot * ne00_s;
                    wdata_s = (char *)src1->data + (size_t)k_off * nb10;
                }

                struct ggml_tensor col_src0 = *src0;
                col_src0.data  = col_shard;
                col_src0.ne[0] = ne00_s;
                col_src0.nb[1] = worker_grouped ? (nb01 / (size_t)nth) * (size_t)local_nth : (nb01 / (size_t)n_numa);
                col_src0.nb[2] = col_src0.nb[1] * (size_t)ne01;
                col_src0.nb[3] = col_src0.nb[2];

                struct ggml_tensor col_src1 = *src1;
                col_src1.data  = (void *)src1->data;
                col_src1.ne[0] = ne00_s;

                struct ggml_tensor col_dst = *dst;
                col_dst.data   = col_partial;
                col_dst.src[0] = &col_src0;
                col_dst.src[1] = &col_src1;
                col_dst.src[2] = NULL;

                struct ggml_compute_params col_params = *params;
                col_params.wdata = wdata_s;
                col_params.wsize = q_bytes_s;

                const char * steal_env = getenv("BEEHIVE_INTRA_NUMA_STEAL");
                const bool use_col_steal = !(steal_env && steal_env[0] == '0') &&
                    local_nth > 1 && ne01 >= local_nth * 16 && tp->numa_steal[ith] != NULL;
                if (use_col_steal) {
                    const int mm_seq = ggml_threadpool_next_mm_seq(tp, ith);
                    const int n_sub  = ggml_threadpool_intra_steal_subs();
                    const int64_t dr_l = (ne01 + local_nth - 1) / local_nth;
                    ggml_threadpool_numa_steal_init(tp, ith, mm_seq, n_sub);
                    int owner = ith;
                    int sub   = 0;
                    while ((sub = ggml_threadpool_numa_steal_next(tp, ith, mm_seq, &owner)) >= 0) {
                        const int o_local = tp->worker_local_ith[owner];
                        const int64_t w_start = dr_l * o_local;
                        const int64_t w_end   = MIN(w_start + dr_l, ne01);
                        if (w_start >= w_end) continue;
                        const int64_t sub_sz = ((w_end - w_start) + n_sub - 1) / n_sub;
                        const int64_t r0 = w_start + sub * sub_sz;
                        const int64_t r1 = MIN(r0 + sub_sz, w_end);
                        if (r0 < r1) {
                            int64_t num_rows_per_vec_dot = vec_dot_num_rows;
                            if ((ne01 % 2 != 0) || ((r1 - r0) % 2 != 0)) {
                                num_rows_per_vec_dot = 1;
                            }
                            ggml_compute_forward_mul_mat_one_chunk(&col_params, &col_dst, src0->type, num_rows_per_vec_dot, r0, r1, 0, 1);
                        }
                    }
                } else {
                    const int64_t dr_l = (ne01 + local_nth - 1) / local_nth;
                    const int64_t r0 = dr_l * local_ith;
                    const int64_t r1 = MIN(r0 + dr_l, ne01);
                    if (r0 < r1) {
                        int64_t num_rows_per_vec_dot = vec_dot_num_rows;
                        if ((ne01 % 2 != 0) || ((r1 - r0) % 2 != 0)) {
                            num_rows_per_vec_dot = 1;
                        }
                        ggml_compute_forward_mul_mat_one_chunk(&col_params, &col_dst, src0->type, num_rows_per_vec_dot, r0, r1, 0, 1);
                    }
                }
                if ((node_plan & GGML_NODE_PLAN_COL_DEFER_REDUCE) == 0) {
                    ggml_barrier(tp);
                    ggml_threadpool_col_reduce_to_dst(tp, ith, nth, (float *)dst->data, ne01);
                }
                return;
            }
        }
    }

    void * src1_cache_ptr = (!params->use_ref && src1->type == GGML_TYPE_F32 && src1->type != vec_dot_type &&
                             ne11 == 1 && ne12 == 1 && ne13 == 1)
        ? ggml_threadpool_get_src1_q_cache_worker(params->threadpool, ith, row_size_q)
        : NULL;
    const bool src1_cache_store = (src1_cache_ptr != NULL) && ((node_plan & GGML_NODE_PLAN_SRC1_CACHE_STORE) != 0);
    const bool src1_cache_load  = (src1_cache_ptr != NULL) && ((node_plan & GGML_NODE_PLAN_SRC1_CACHE_LOAD)  != 0);

    // Local stack buffer for zero-barrier single-vector decode activation quant
#if defined(_MSC_VER)
    __declspec(align(64)) uint8_t local_q_buf[32768];
#else
    _Alignas(64) uint8_t local_q_buf[32768];
#endif
    struct ggml_compute_params local_params_storage = *params;
    const struct ggml_compute_params * eff_params = params;
    void * wdata_numa_ptr = (!params->use_ref && !src1_cache_load && !src1_cache_store && !use_local_q_no_barrier &&
                             src1->type != vec_dot_type && ne13 == 1)
        ? ggml_threadpool_get_wdata_numa(params->threadpool, ith, row_size_q * (size_t)ne11 * (size_t)ne12)
        : NULL;

    if (src1_cache_load) {
        local_params_storage.wdata = src1_cache_ptr;
        local_params_storage.wsize = row_size_q;
        eff_params = &local_params_storage;
    } else if (src1_cache_store) {
        if (src1->type != vec_dot_type) {
            const int64_t bs = ggml_blck_size(vec_dot_type);
            const size_t nbw0 = ggml_type_size(vec_dot_type);
            int slot = 0, local_ith = 0, local_nth = 1;
            if ((ggml_threadpool_numa_act_repl_enabled(params->threadpool) ||
                 ggml_threadpool_numa_col_split_enabled(params->threadpool)) &&
                ggml_threadpool_numa_local_rank(params->threadpool, ith, &slot, &local_ith, &local_nth)) {
                int64_t b0 = (local_ith * (ne10 / bs)) / local_nth;
                int64_t b1 = ((local_ith + 1) * (ne10 / bs)) / local_nth;
                if (b1 > b0) {
                    from_float((const float *)((const char *)src1->data + b0 * bs * nb10),
                               (char *)src1_cache_ptr + b0 * nbw0,
                               (b1 - b0) * bs);
                }
            } else {
                int64_t ne10_block_start = (ith * (ne10 / bs)) / nth;
                int64_t ne10_block_end   = ((ith + 1) * (ne10 / bs)) / nth;
                const void * src1_row  = (const char *) src1->data + ne10_block_start * bs * nb10;
                void       * wdata_row = (char *) src1_cache_ptr + ne10_block_start * nbw0;
                from_float((const float *) src1_row, wdata_row, (ne10_block_end - ne10_block_start) * bs);
            }
        }
        if (ith == 0) {
            atomic_store_explicit(&params->threadpool->current_chunk, nth, memory_order_relaxed);
        }
        ggml_barrier(params->threadpool);
        local_params_storage.wdata = src1_cache_ptr;
        local_params_storage.wsize = row_size_q;
        eff_params = &local_params_storage;
    } else if (use_local_q_no_barrier) {
        from_float((const float *)src1->data, local_q_buf, ne10);
        local_params_storage.wdata = local_q_buf;
        local_params_storage.wsize = sizeof(local_q_buf);
        eff_params = &local_params_storage;
    } else if (wdata_numa_ptr != NULL &&
               (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16 ||
                (src1->type == GGML_TYPE_F16 && vec_dot_type == GGML_TYPE_F32))) {
        int slot = 0, local_ith = 0, local_nth = 1;
        ggml_threadpool_numa_local_rank(params->threadpool, ith, &slot, &local_ith, &local_nth);
        const size_t nbw0 = ggml_type_size(vec_dot_type);
        const size_t nbw1 = row_size_q;
        const size_t nbw2 = nbw1 * (size_t)ne11;
        const int64_t bs  = ggml_blck_size(vec_dot_type);

        if (ggml_threadpool_cmt_helper_mode(params->threadpool) == GGML_CMT_HELPER_QUANT &&
            src1->type == GGML_TYPE_F32 && ne11 == 1 && ne12 == 1 && local_nth == 1 &&
            ggml_threadpool_has_cmt_helper(params->threadpool, ith)) {
            ggml_threadpool_cmt_quant_q8(params->threadpool, ith, (const float *)src1->data, wdata_numa_ptr, ne10, vec_dot_type);
            ggml_threadpool_cmt_wait_quant(params->threadpool, ith);
        } else {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    int64_t b0 = (local_ith * (ne10 / bs)) / local_nth;
                    int64_t b1 = ((local_ith + 1) * (ne10 / bs)) / local_nth;
                    const void * src1_row  = (const char *)src1->data + i12 * nb12 + i11 * nb11 + b0 * bs * nb10;
                    void       * wdata_row = (char *)wdata_numa_ptr + i12 * nbw2 + i11 * nbw1 + b0 * nbw0;
                    const int64_t n_elems  = (b1 - b0) * bs;
                    if (n_elems > 0) {
                        if (src1->type == GGML_TYPE_F16) {
                            ggml_cpu_fp16_to_fp32((const ggml_fp16_t *)src1_row, (float *)wdata_row, n_elems);
                        } else if (src1->type == GGML_TYPE_BF16) {
                            ggml_cpu_bf16_to_vec_dot_type((const ggml_bf16_t *)src1_row, wdata_row, n_elems, vec_dot_type);
                        } else {
                            from_float((const float *)src1_row, wdata_row, n_elems);
                        }
                    }
                }
            }
            ggml_barrier_numa_local(params->threadpool, ith);
        }
        if (ith == 0) {
            atomic_store_explicit(&params->threadpool->current_chunk, nth, memory_order_relaxed);
        }
        local_params_storage.wdata = wdata_numa_ptr;
        local_params_storage.wsize = row_size_q * (size_t)ne11 * (size_t)ne12;
        eff_params = &local_params_storage;
    } else {
        if (src1->type != vec_dot_type) {
            char * wdata = params->wdata;

            const size_t nbw0 = ggml_type_size(vec_dot_type);
            const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
            const size_t nbw2 = nbw1*ne11;
            const size_t nbw3 = nbw2*ne12;

            assert(params->wsize >= ne13*nbw3);
            // src1 is either packed from F32 or BF16 into vec_dot_type, or widened from F16 or BF16 into the F32 work buffer
            GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16 ||
                        (src1->type == GGML_TYPE_F16 && vec_dot_type == GGML_TYPE_F32));

            const int64_t bs = ggml_blck_size(vec_dot_type);

            for (int64_t i13 = 0; i13 < ne13; ++i13) {
                for (int64_t i12 = 0; i12 < ne12; ++i12) {
                    for (int64_t i11 = 0; i11 < ne11; ++i11) {
                        int64_t ne10_block_start = (ith * ne10/bs) / nth;
                        int64_t ne10_block_end   = ((ith + 1) * ne10/bs) / nth;
                        const void * src1_row  = (const char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11 + ne10_block_start*bs*nb10;
                        void       * wdata_row =                    wdata  + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*nbw0;

                        const int64_t ne10_block_size = (ne10_block_end - ne10_block_start) * bs;

                        if (src1->type == GGML_TYPE_F16) {
                            ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) src1_row, (float *) wdata_row, ne10_block_size);
                        } else if (src1->type == GGML_TYPE_BF16) {
                            ggml_cpu_bf16_to_vec_dot_type((const ggml_bf16_t *) src1_row, wdata_row, ne10_block_size, vec_dot_type);
                        } else {
                            from_float((const float *) src1_row, wdata_row, ne10_block_size);
                        }
                    }
                }
            }
        }

        if (ith == 0) {
            // Every thread starts at ith, so the first unprocessed chunk is nth.
            atomic_store_explicit(&params->threadpool->current_chunk, nth, memory_order_relaxed);
        }

        ggml_barrier(params->threadpool);
    }

#if GGML_USE_LLAMAFILE
    if (!params->use_ref && src1->type != vec_dot_type) {
        const void* wdata = (src1->type == vec_dot_type) ? src1->data : eff_params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);

        for (int64_t i13 = 0; i13 < ne13; i13++)
            for (int64_t i12 = 0; i12 < ne12; i12++)
                if (!llamafile_sgemm(params,
                                     ne01, ne11, ne00/ggml_blck_size(src0->type),
                                     (const char *)src0->data + i12/r2*nb02 + i13/r3*nb03,
                                     nb01/ggml_type_size(src0->type),
                                     (const char *)wdata + (i12*ne11 + i13*ne12*ne11)*row_size,
                                     row_size/ggml_type_size(vec_dot_type),
                                     (char *)dst->data + i12*nb2 + i13*nb3,
                                     nb1/ggml_type_size(dst->type),
                                     src0->type,
                                     vec_dot_type,
                                     dst->type))
                    goto UseGgmlGemm2;
        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }
UseGgmlGemm2:;
#endif

    // This is the size of the first dimension of the result, so we can iterate that way. (see the ASSERT above, these are the same numbers)
    const int64_t nr0 = ne0;

    // This is the size of the rest of the dimensions of the result
    const int64_t nr1 = ne1 * ne2 * ne3;

    // Now select a reasonable chunk size.
    int chunk_size = 16;

    // We need to step up the size if it's small
    if (nr0 == 1 || nr1 == 1) {
        chunk_size = 64;
    }

    // distribute the work across the inner or outer loop based on which one is larger
    // The number of chunks in the 0/1 dim.
    // CEIL(nr0/chunk_size)
    int64_t nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
    int64_t nchunk1 = (nr1 + chunk_size - 1) / chunk_size;

    // Intra-NUMA-node dynamic work stealing on sharded 2D tensors (preserves 100% local memory ownership!).
    const char * steal_env = getenv("BEEHIVE_INTRA_NUMA_STEAL");
    const bool enable_intra_steal = !(steal_env && steal_env[0] == '0');
    int node_slot = 0, n_numa_nodes = 0;
    if (enable_intra_steal &&
        ggml_topology_numa_shard_enabled() && nr0 > nr1 && ne12 == 1 && ne13 == 1 &&
        nr0 >= nth * 16 &&
        ggml_threadpool_numa_info(params->threadpool, ith, &node_slot, &n_numa_nodes) &&
        n_numa_nodes > 1) {
        const int mm_seq = ggml_threadpool_next_mm_seq(params->threadpool, ith);
        const int n_sub  = ggml_threadpool_intra_steal_subs();
        const int64_t dr0_worker = (nr0 + nth - 1) / nth;
        ggml_threadpool_numa_steal_init(params->threadpool, ith, mm_seq, n_sub);
        // Note: no extra barrier needed before stealing own slice; peer stealing skips peer if peer limit==0 yet.
        int owner = ith;
        int sub   = 0;
        while ((sub = ggml_threadpool_numa_steal_next(params->threadpool, ith, mm_seq, &owner)) >= 0) {
            const int64_t w_start = dr0_worker * owner;
            const int64_t w_end   = MIN(w_start + dr0_worker, nr0);
            if (w_start >= w_end) continue;
            const int64_t sub_sz  = ((w_end - w_start) + n_sub - 1) / n_sub;
            const int64_t ir0_start = w_start + sub * sub_sz;
            const int64_t ir0_end   = MIN(ir0_start + sub_sz, w_end);
            if (ir0_start >= ir0_end) continue;
            int64_t num_rows_per_vec_dot = vec_dot_num_rows;
            if (is_sparse || (nr0 % 2 != 0) || (ne11 % 2 != 0) || ((ir0_end - ir0_start) % 2 != 0)) {
                num_rows_per_vec_dot = 1;
            }
            ggml_compute_forward_mul_mat_one_chunk(eff_params, dst, src0->type, num_rows_per_vec_dot, ir0_start, ir0_end, 0, nr1);
        }
        return;
    }

    // If the chunking is poor for the number of threads on this setup, scrap the whole plan.  Re-chunk it by thread.
    //   Also, chunking by thread was measured to have perform better on NUMA systems.  See https://github.com/ggml-org/llama.cpp/pull/6915
    //   In theory, chunking should be just as useful on NUMA and non NUMA systems, but testing disagreed with that.
    if (nchunk0 * nchunk1 < nth * 4 || ggml_is_numa() || src1_cache_load ||
        (ggml_topology_numa_shard_enabled() && nr0 > nr1 && ne12 == 1 && ne13 == 1 && nr0 >= nth)) {
        // distribute the thread work across the inner or outer loop based on which one is larger
        nchunk0 = nr0 > nr1 ? nth : 1; // parallelize by src0 rows
        nchunk1 = nr0 > nr1 ? 1 : nth; // parallelize by src1 rows
    }

    // The number of elements in each chunk
    const int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
    const int64_t dr1 = (nr1 + nchunk1 - 1) / nchunk1;

    // The first chunk comes from our thread_id, the rest will get auto-assigned.
    int current_chunk = ith;

    while (current_chunk < nchunk0 * nchunk1) {
        const int64_t ith0 = current_chunk % nchunk0;
        const int64_t ith1 = current_chunk / nchunk0;

        const int64_t ir0_start = dr0 * ith0;
        const int64_t ir0_end = MIN(ir0_start + dr0, nr0);

        const int64_t ir1_start = dr1 * ith1;
        const int64_t ir1_end = MIN(ir1_start + dr1, nr1);

        // dot kernels can handle 1 row and col at a time, but mmla kernels can process 2 rows and cols
        int64_t num_rows_per_vec_dot = vec_dot_num_rows;

        // these checks are needed to avoid crossing dim1 boundaries
        // can be optimized, but the logic would become more complicated, so keeping it like this for simplicity
        if (is_sparse || (nr0 % 2 != 0) || (ne11 % 2 != 0) || ((ir0_end - ir0_start) % 2 != 0) || ((ir1_end - ir1_start) % 2 != 0)) {
            num_rows_per_vec_dot = 1;
        }
        ggml_compute_forward_mul_mat_one_chunk(eff_params, dst, src0->type, num_rows_per_vec_dot, ir0_start, ir0_end, ir1_start, ir1_end);

        if (nth >= nchunk0 * nchunk1) {
            break;
        }

        current_chunk = atomic_fetch_add_explicit(&params->threadpool->current_chunk, 1, memory_order_relaxed);
    }

    ggml_compute_forward_mul_mat_scale(params, dst);
}

// ggml_compute_forward_mul_mat_id

#define MMID_MATRIX_ROW(row_id, i1) matrix_rows[(row_id)*ids->ne[0]*ids->ne[1] + (i1)]

struct mmid_row_mapping {
    int32_t i1;
    int32_t i2;
};

static void ggml_compute_forward_mul_mat_id_one_chunk(
    struct ggml_tensor * dst,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * ids,
    const int64_t cur_a,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end,
    const char * src0_cur,
    const struct mmid_row_mapping * matrix_rows,
    const size_t row_size,
    const bool src1_cont,
    const void * wdata) {

    GGML_TENSOR_BINARY_OP_LOCALS

    const enum ggml_type type = src0->type;

    ggml_vec_dot_t    const vec_dot      = type_traits_cpu[type].vec_dot;
    enum ggml_type    const vec_dot_type = type_traits_cpu[type].vec_dot_type;

    const int64_t blck_0 = 16;
    const int64_t blck_1 = 16;

    float tmp[16];

    for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
        for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += blck_0) {
            for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ++ir1) {
                const int64_t _i12 = ir1; // logical row index for this expert

                struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, _i12);
                const int id       = row_mapping.i1; // selected expert index

                const int64_t  i11 = id % ne11;
                const int64_t  i12 = row_mapping.i2; // row index in src1

                const int64_t  i1 = id;  // selected expert index
                const int64_t  i2 = i12; // row

                // desc: when src1 is not a contiguous memory block we have to calculate the offset using the strides
                //       if it is, then we have either copied the data to params->wdata and made it contiguous or we are using
                //       the original src1 data pointer, so we should index using the indices directly
                // TODO: this is a bit of a hack, we should probably have a better way to handle this
                const char * src1_col = (const char *) wdata +
                    (src1_cont || src1->type != vec_dot_type
                    ? (i11      + i12*ne11)*row_size
                    : (i11*nb11 + i12*nb12));

                float * dst_col = (float *) ((char *) dst->data + (i1*nb1 + i2*nb2));

                for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                    vec_dot(ne00, &tmp[ir0 - iir0], 0, src0_cur + ir0*nb01, 0, src1_col, 0, 1);
                }

                memcpy(&dst_col[iir0], tmp, (MIN(iir0 + blck_0, ir0_end) - iir0)*sizeof(float));
            }
        }
    }
}

static void * incr_ptr_aligned(void ** p, size_t size, size_t align) {

    void * ptr = *p;
    ptr = (void *) GGML_PAD((uintptr_t) ptr, align);
    *p = (void *) ((char *) ptr + size);
    return ptr;
}

// apply the scale of as (src[3]) carried by ggml_mul_mat_id_ext: per-tensor [1],
// per-expert [n_expert] or per-channel-per-expert [n_out, n_expert], indexed via ids
static void ggml_compute_forward_mul_mat_id_scale(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * scale = dst->src[3];
    if (!scale) {
        return;
    }

    const struct ggml_tensor * ids = dst->src[2];

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2];
    const int64_t ne02 = dst->src[0]->ne[2];
    const size_t  nb1 = dst->nb[1], nb2 = dst->nb[2];

    ggml_barrier(params->threadpool);

    const char * sd = (const char *) scale->data;
    const bool per_ch_exp = scale->ne[0] == ne0 && scale->ne[1] == ne02;
    const bool per_expert = ggml_nelements(scale) == ne02;
    const int64_t nr = ne1 * ne2;
    for (int64_t ir = ith; ir < nr; ir += nth) {
        const int64_t i1 = ir % ne1;
        const int64_t i2 = ir / ne1;
        const int32_t expert = *(const int32_t *) ((const char *) ids->data + i1*ids->nb[0] + i2*ids->nb[1]);
        if (expert < 0) {
            continue;
        }
        float * dp = (float *) ((char *) dst->data + i1*nb1 + i2*nb2);
        if (per_ch_exp) {
            const char * sp = sd + expert*scale->nb[1];
            for (int64_t i0 = 0; i0 < ne0; i0++) {
                dp[i0] *= *(const float *) (sp + i0*scale->nb[0]);
            }
        } else {
            const float s = *(const float *) (sd + (per_expert ? expert*scale->nb[0] : 0));
            for (int64_t i0 = 0; i0 < ne0; i0++) {
                dp[i0] *= s;
            }
        }
    }
}

static void ggml_compute_forward_mul_mat_id(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids = dst->src[2];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const enum ggml_type type = src0->type;

    const bool src1_cont = ggml_is_contiguous(src1);

    enum ggml_type    const vec_dot_type    = type_traits_cpu[type].vec_dot_type;
    ggml_from_float_t const from_float      = type_traits_cpu[vec_dot_type].from_float;

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // row groups
    const int n_ids = ids->ne[0]; // n_expert_used
    const int n_as  = ne02;       // n_expert

    void * wdata_cur = params->wdata;

    if (src1->type != vec_dot_type) {
        incr_ptr_aligned(&wdata_cur, ggml_row_size(vec_dot_type, ggml_nelements(src1)), sizeof(int64_t));
    }

    int64_t * matrix_row_counts = // [n_as]
        incr_ptr_aligned(&wdata_cur, n_as*sizeof(int64_t), sizeof(int64_t));

    struct mmid_row_mapping * matrix_rows = // [n_as][ids->ne[0]*ids->ne[1]]
        incr_ptr_aligned(&wdata_cur, n_as*ids->ne[0]*ids->ne[1]*sizeof(struct mmid_row_mapping), sizeof(int64_t));

    char (*atomic_current_chunk)[CACHE_LINE_SIZE] = // [n_as]
        incr_ptr_aligned(&wdata_cur, CACHE_LINE_SIZE * n_as, CACHE_LINE_SIZE);

    // Tiled matmul (see tiled.h); per-thread work buffers, 0 bytes when disabled. The
    // reservation is unconditional, the per expert eligibility is decided at dispatch time
    char * tiled_scratch = incr_ptr_aligned(&wdata_cur, ggml_tiled_wdata_size(nth, dst), 64);

    GGML_ASSERT(params->wsize >= (size_t)((char *) wdata_cur - (char *) params->wdata));

    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;

        const size_t nbw0 = ggml_type_size(vec_dot_type);
        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        assert(params->wsize >= ne13*nbw3);
        GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);

#if 0
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = ith; i12 < ne12; i12 += nth) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1),
                               ne10);
                }
            }
        }
#else
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    size_t bs = ggml_blck_size(vec_dot_type);
                    int64_t ne10_block_start = (ith * ne10/bs) / nth;
                    int64_t ne10_block_end   = ((ith + 1) * ne10/bs) / nth;
                    const void * src1_row  = (const char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11 + ne10_block_start*bs*nb10;
                    void       * wdata_row =                    wdata  + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*nbw0;
                    if (src1->type == GGML_TYPE_BF16) {
                        ggml_cpu_bf16_to_vec_dot_type((const ggml_bf16_t *) src1_row, wdata_row, (ne10_block_end - ne10_block_start) * bs, vec_dot_type);
                    } else {
                        from_float((const float *) src1_row, wdata_row, (ne10_block_end - ne10_block_start) * bs);
                    }
                }
            }
        }
#endif
    }

    if (ith == 0) {
        // initialize matrix_row_counts
        memset(matrix_row_counts, 0, n_as*sizeof(int64_t));

        // group rows by src0 matrix
        for (int64_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
            for (int id = 0; id < n_ids; ++id) {
                const int32_t i02 = *(const int32_t *) ((const char *) ids->data + iid1*ids->nb[1] + id*ids->nb[0]);

                assert(i02 == -1 || (i02 >= 0 && i02 < n_as));

                if (i02 == -1) {
                    memset((char *) dst->data + id*nb1 + iid1*nb2, 0, ne0*sizeof(float));
                    continue;
                }

                MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = (struct mmid_row_mapping) {id, iid1};
                matrix_row_counts[i02] += 1;
            }
        }
    }

    // reset current_chunk
    for (int cur_a = ith; cur_a < n_as; cur_a += nth) {
        atomic_int * current_chunk_ctr = (atomic_int *)(atomic_current_chunk + cur_a);
        *current_chunk_ctr = nth;
    }

    ggml_barrier(params->threadpool);

    for (int cur_a = 0; cur_a < n_as; ++cur_a) {
        const int64_t cne1 = matrix_row_counts[cur_a];

        if (cne1 == 0) {
            continue;
        }

        // tiled takes over if profitable for this expert (see tiled.h)
        if (ggml_compute_forward_mul_mat_id_tiled(params, dst, cur_a, cne1, (const int32_t *) &MMID_MATRIX_ROW(cur_a, 0), tiled_scratch)) {
            continue;
        }

        const char * src0_cur = (const char *) src0->data + cur_a * nb02;
        const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);

        const int64_t nr0 = ne01;
        const int64_t nr1 = cne1;

        int chunk_size = 16;
        if (nr0 == 1 || nr1 == 1) {
            chunk_size = 64;
        }

        // disable for NUMA
        const bool disable_chunking = ggml_is_numa();

        int64_t nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
        int64_t nchunk1 = (nr1 + chunk_size - 1) / chunk_size;

        if (nchunk0 * nchunk1 < nth * 4 || disable_chunking) {
            nchunk0 = nr0 > nr1 ? nth : 1;
            nchunk1 = nr0 > nr1 ? 1 : nth;
        }

        const int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
        const int64_t dr1 = (nr1 + nchunk1 - 1) / nchunk1;

        int current_chunk = ith;

        atomic_int * current_chunk_ctr = (atomic_int *)(atomic_current_chunk + cur_a);

        while (current_chunk < nchunk0 * nchunk1) {
            const int64_t ith0 = current_chunk % nchunk0;
            const int64_t ith1 = current_chunk / nchunk0;

            const int64_t ir0_start = dr0 * ith0;
            const int64_t ir0_end = MIN(ir0_start + dr0, nr0);

            const int64_t ir1_start = dr1 * ith1;
            const int64_t ir1_end = MIN(ir1_start + dr1, nr1);

            ggml_compute_forward_mul_mat_id_one_chunk(
                dst, src0, src1, ids, cur_a,
                ir0_start, ir0_end, ir1_start, ir1_end,
                src0_cur, matrix_rows, row_size, src1_cont, wdata
            );

            if (nth >= nchunk0 * nchunk1) {
                break;
            }

            current_chunk = atomic_fetch_add_explicit(current_chunk_ctr, 1, memory_order_relaxed);
        }
    }

    ggml_compute_forward_mul_mat_id_scale(params, dst);
}

/////////////////////////////////

static void ggml_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * tensor) {
    GGML_ASSERT(params);

    if (tensor->op == GGML_OP_NONE || ggml_is_empty(tensor)) {
        return;
    }

    // extra_buffer op?
    if (ggml_cpu_extra_compute_forward(params, tensor)) {
        if (tensor->op == GGML_OP_MUL_MAT) {
            ggml_compute_forward_mul_mat_scale(params, tensor);
        } else if (tensor->op == GGML_OP_MUL_MAT_ID) {
            ggml_compute_forward_mul_mat_id_scale(params, tensor);
        }
        return;
    }

    switch (tensor->op) {
        case GGML_OP_DUP:
            {
                ggml_compute_forward_dup(params, tensor);
            } break;
        case GGML_OP_ADD:
            {
                ggml_compute_forward_add(params, tensor);
            } break;
        case GGML_OP_ADD_ID:
            {
                ggml_compute_forward_add_id(params, tensor);
            } break;
        case GGML_OP_ACC:
            {
                ggml_compute_forward_acc(params, tensor);
            } break;
        case GGML_OP_SUB:
            {
                ggml_compute_forward_sub(params, tensor);
            } break;
        case GGML_OP_MUL:
            {
                ggml_compute_forward_mul(params, tensor);
            } break;
        case GGML_OP_DIV:
            {
                ggml_compute_forward_div(params, tensor);
            } break;
        case GGML_OP_SQR:
            {
                ggml_compute_forward_sqr(params, tensor);
            } break;
        case GGML_OP_SQRT:
            {
                ggml_compute_forward_sqrt(params, tensor);
            } break;
        case GGML_OP_LOG:
            {
                ggml_compute_forward_log(params, tensor);
            } break;
        case GGML_OP_SIN:
            {
                ggml_compute_forward_sin(params, tensor);
            } break;
        case GGML_OP_COS:
            {
                ggml_compute_forward_cos(params, tensor);
            } break;
        case GGML_OP_SUM:
            {
                ggml_compute_forward_sum(params, tensor);
            } break;
        case GGML_OP_SUM_ROWS:
            {
                ggml_compute_forward_sum_rows(params, tensor);
            } break;
        case GGML_OP_CUMSUM:
            {
                ggml_compute_forward_cumsum(params, tensor);
            } break;
        case GGML_OP_MEAN:
            {
                ggml_compute_forward_mean(params, tensor);
            } break;
        case GGML_OP_ARGMAX:
            {
                ggml_compute_forward_argmax(params, tensor);
            } break;
        case GGML_OP_COUNT_EQUAL:
            {
                ggml_compute_forward_count_equal(params, tensor);
            } break;
        case GGML_OP_REPEAT:
            {
                ggml_compute_forward_repeat(params, tensor);
            } break;
        case GGML_OP_REPEAT_BACK:
            {
                ggml_compute_forward_repeat_back(params, tensor);
            } break;
        case GGML_OP_CONCAT:
            {
                ggml_compute_forward_concat(params, tensor);
            } break;
        case GGML_OP_SILU_BACK:
            {
                ggml_compute_forward_silu_back(params, tensor);
            } break;
        case GGML_OP_SIGMOID_BACK:
            {
                ggml_compute_forward_sigmoid_back(params, tensor);
            } break;
        case GGML_OP_NORM:
            {
                ggml_compute_forward_norm(params, tensor);
            } break;
        case GGML_OP_RMS_NORM:
            {
                ggml_compute_forward_rms_norm(params, tensor);
            } break;
        case GGML_OP_RMS_NORM_BACK:
            {
                ggml_compute_forward_rms_norm_back(params, tensor);
            } break;
        case GGML_OP_GROUP_NORM:
            {
                ggml_compute_forward_group_norm(params, tensor);
            } break;
        case GGML_OP_L2_NORM:
            {
                ggml_compute_forward_l2_norm(params, tensor);
            } break;
        case GGML_OP_MUL_MAT:
            {
                ggml_compute_forward_mul_mat(params, tensor);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                ggml_compute_forward_mul_mat_id(params, tensor);
            } break;
        case GGML_OP_OUT_PROD:
            {
                ggml_compute_forward_out_prod(params, tensor);
            } break;
        case GGML_OP_SCALE:
            {
                ggml_compute_forward_scale(params, tensor);
            } break;
        case GGML_OP_SET:
            {
                ggml_compute_forward_set(params, tensor);
            } break;
        case GGML_OP_CPY:
            {
                ggml_compute_forward_cpy(params, tensor);
            } break;
        case GGML_OP_CONT:
            {
                ggml_compute_forward_cont(params, tensor);
            } break;
        case GGML_OP_GET_ROWS:
            {
                ggml_compute_forward_get_rows(params, tensor);
            } break;
        case GGML_OP_GET_ROWS_BACK:
            {
                ggml_compute_forward_get_rows_back(params, tensor);
            } break;
        case GGML_OP_SET_ROWS:
            {
                ggml_compute_forward_set_rows(params, tensor);
            } break;
        case GGML_OP_DIAG:
            {
                ggml_compute_forward_diag(params, tensor);
            } break;
        case GGML_OP_SOFT_MAX:
            {
                ggml_compute_forward_soft_max(params, tensor);
            } break;
        case GGML_OP_SOFT_MAX_BACK:
            {
                ggml_compute_forward_soft_max_ext_back(params, tensor);
            } break;
        case GGML_OP_ROPE:
            {
                ggml_compute_forward_rope(params, tensor);
            } break;
        case GGML_OP_ROPE_BACK:
            {
                ggml_compute_forward_rope_back(params, tensor);
            } break;
        case GGML_OP_CLAMP:
            {
                ggml_compute_forward_clamp(params, tensor);
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_compute_forward_conv_transpose_1d(params, tensor);
            } break;
        case GGML_OP_IM2COL:
            {
                ggml_compute_forward_im2col(params, tensor);
            } break;
        case GGML_OP_IM2COL_BACK:
            {
                ggml_compute_forward_im2col_back_f32(params, tensor);
            } break;
        case GGML_OP_IM2COL_3D:
            {
                ggml_compute_forward_im2col_3d(params, tensor);
            } break;
        case GGML_OP_COL2IM_1D:
            {
                ggml_compute_forward_col2im_1d(params, tensor);
            } break;
        case GGML_OP_CONV_2D:
            {
                ggml_compute_forward_conv_2d(params, tensor);
            } break;
        case GGML_OP_CONV_3D:
            {
                ggml_compute_forward_conv_3d(params, tensor);
            } break;
        case GGML_OP_CONV_2D_DW:
            {
                ggml_compute_forward_conv_2d_dw(params, tensor);
            } break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                ggml_compute_forward_conv_transpose_2d(params, tensor);
            } break;
        case GGML_OP_POOL_1D:
            {
                ggml_compute_forward_pool_1d(params, tensor);
            } break;
        case GGML_OP_POOL_2D:
            {
                ggml_compute_forward_pool_2d(params, tensor);
            } break;
        case GGML_OP_POOL_2D_BACK:
            {
                ggml_compute_forward_pool_2d_back(params, tensor);
            } break;
        case GGML_OP_UPSCALE:
            {
                ggml_compute_forward_upscale(params, tensor);
            } break;
        case GGML_OP_PAD:
            {
                ggml_compute_forward_pad(params, tensor);
            } break;
        case GGML_OP_PAD_REFLECT_1D:
            {
                ggml_compute_forward_pad_reflect_1d(params, tensor);
            } break;
        case GGML_OP_ROLL:
            {
                ggml_compute_forward_roll(params, tensor);
            } break;
        case GGML_OP_ARANGE:
            {
                ggml_compute_forward_arange(params, tensor);
            } break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            {
                ggml_compute_forward_timestep_embedding(params, tensor);
            } break;
        case GGML_OP_ARGSORT:
            {
                ggml_compute_forward_argsort(params, tensor);
            } break;
        case GGML_OP_TOP_K:
            {
                ggml_compute_forward_top_k(params, tensor);
            } break;
        case GGML_OP_LEAKY_RELU:
            {
                ggml_compute_forward_leaky_relu(params, tensor);
            } break;
        case GGML_OP_TRI:
            {
                ggml_compute_forward_tri(params, tensor);
            } break;
        case GGML_OP_FILL:
            {
                ggml_compute_forward_fill(params, tensor);
            } break;
        case GGML_OP_SLEEP:
            {
                ggml_compute_forward_sleep(params, tensor);
            } break;
        case GGML_OP_FLASH_ATTN_EXT:
            {
                ggml_compute_forward_flash_attn_ext(params, tensor);
            } break;
        case GGML_OP_FLASH_ATTN_BACK:
            {
                int32_t t = ggml_get_op_params_i32(tensor, 0);
                GGML_ASSERT(t == 0 || t == 1);
                bool masked = t != 0;
                ggml_compute_forward_flash_attn_back(params, masked, tensor);
            } break;
        case GGML_OP_SSM_CONV:
            {
                ggml_compute_forward_ssm_conv(params, tensor);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                ggml_compute_forward_ssm_scan(params, tensor);
            } break;
        case GGML_OP_WIN_PART:
            {
                ggml_compute_forward_win_part(params, tensor);
            } break;
        case GGML_OP_WIN_UNPART:
            {
                ggml_compute_forward_win_unpart(params, tensor);
            } break;
        case GGML_OP_UNARY:
            {
                ggml_compute_forward_unary(params, tensor);
            } break;
        case GGML_OP_GLU:
            {
                ggml_compute_forward_glu(params, tensor);
            } break;
        case GGML_OP_GET_REL_POS:
            {
                ggml_compute_forward_get_rel_pos(params, tensor);
            } break;
        case GGML_OP_ADD_REL_POS:
            {
                ggml_compute_forward_add_rel_pos(params, tensor);
            } break;
        case GGML_OP_RWKV_WKV6:
            {
                ggml_compute_forward_rwkv_wkv6(params, tensor);
            } break;
        case GGML_OP_GATED_LINEAR_ATTN:
            {
                ggml_compute_forward_gla(params, tensor);
            } break;
        case GGML_OP_RWKV_WKV7:
            {
                ggml_compute_forward_rwkv_wkv7(params, tensor);
            } break;
        case GGML_OP_SOLVE_TRI:
            {
                ggml_compute_forward_solve_tri(params, tensor);
            } break;
        case GGML_OP_GATED_DELTA_NET:
            {
                ggml_compute_forward_gated_delta_net(params, tensor);
            } break;
        case GGML_OP_LIGHTNING_INDEXER:
            {
                ggml_compute_forward_lightning_indexer(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_COMB:
            {
                ggml_compute_forward_dsv4_hc_comb(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_PRE:
            {
                ggml_compute_forward_dsv4_hc_pre(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_POST:
            {
                ggml_compute_forward_dsv4_hc_post(params, tensor);
            } break;
        case GGML_OP_KVARN_WHT:
            {
                ggml_compute_forward_kvarn_wht(params, tensor);
            } break;
        case GGML_OP_KVARN_STORE:
            {
                ggml_compute_forward_kvarn_store(params, tensor);
            } break;
        case GGML_OP_KVARN_VIEW:
            {
                // The CPU fallback materializes KVarN views while STORE owns
                // the persistent record update; VIEW is a graph proxy here.
            } break;
        case GGML_OP_KVARN_MATERIALIZE:
            {
                ggml_compute_forward_kvarn_materialize(params, tensor);
            } break;
        case GGML_OP_TOP_K_MASK:
            {
                ggml_compute_forward_top_k_mask(params, tensor);
            } break;
        case GGML_OP_MAP_CUSTOM1:
            {
                ggml_compute_forward_map_custom1(params, tensor);
            }
            break;
        case GGML_OP_MAP_CUSTOM2:
            {
                ggml_compute_forward_map_custom2(params, tensor);
            }
            break;
        case GGML_OP_MAP_CUSTOM3:
            {
                ggml_compute_forward_map_custom3(params, tensor);
            }
            break;
        case GGML_OP_CUSTOM:
            {
                ggml_compute_forward_custom(params, tensor);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            {
                ggml_compute_forward_cross_entropy_loss(params, tensor);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            {
                ggml_compute_forward_cross_entropy_loss_back(params, tensor);
            }
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            {
                ggml_compute_forward_opt_step_adamw(params, tensor);
            }
            break;
        case GGML_OP_OPT_STEP_SGD:
            {
                ggml_compute_forward_opt_step_sgd(params, tensor);
            }
            break;
        case GGML_OP_NONE:
            {
                // nop
            } break;
        case GGML_OP_RESHAPE:
            {
                // nop
            } break;
        case GGML_OP_PERMUTE:
            {
                // nop
            } break;
        case GGML_OP_VIEW:
            {
                // nop
            } break;
        case GGML_OP_TRANSPOSE:
            {
                // nop
            } break;
        case GGML_OP_COUNT:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// Forward declaration (defined below near platform affinity helpers)
static bool ggml_thread_cpumask_is_valid(const bool * mask);
static bool ggml_thread_apply_affinity_state(struct ggml_compute_state * state);

static void ggml_boolmask_to_cpuset(const bool * mask, struct ggml_topology_cpuset * out) {
    ggml_topology_cpuset_zero(out);
    if (!mask) {
        return;
    }
    for (int32_t i = 0; i < GGML_MAX_N_THREADS && i < GGML_TOPO_MAX_PUS; ++i) {
        if (mask[i]) {
            ggml_topology_cpuset_set(out, i);
        }
    }
}

static void set_numa_thread_affinity_state(struct ggml_compute_state * state) {
    if (!state) {
        return;
    }
    state->has_pre_numa_cpuset = ggml_topology_get_thread_cpuset(&state->pre_numa_cpuset);
    if (!state->has_pre_numa_cpuset && state->topo_cpuset_valid) {
        state->pre_numa_cpuset     = state->topo_cpuset;
        state->has_pre_numa_cpuset = true;
    }
    if (!ggml_is_numa() || g_state.numa.numa_strategy == GGML_NUMA_STRATEGY_DISABLED) {
        return;
    }

    int node_num = 0;
    bool isolate = false;
    switch (g_state.numa.numa_strategy) {
        case GGML_NUMA_STRATEGY_DISTRIBUTE:
            node_num = state->ith % (int)g_state.numa.n_nodes;
            isolate  = false;
            break;
        case GGML_NUMA_STRATEGY_ISOLATE:
            node_num = (int)g_state.numa.current_node;
            isolate  = true;
            break;
#if defined(__gnu_linux__)
        case GGML_NUMA_STRATEGY_NUMACTL: {
            struct ggml_topology_cpuset numactl_cs;
            ggml_topology_cpuset_zero(&numactl_cs);
            for (uint32_t i = 0; i < g_state.numa.total_cpus && i < GGML_TOPO_MAX_PUS; ++i) {
                if (CPU_ISSET(i, &g_state.numa.cpuset)) {
                    ggml_topology_cpuset_set(&numactl_cs, (int32_t)i);
                }
            }
            if (state->has_pre_numa_cpuset) {
                struct ggml_topology_cpuset composed;
                ggml_topology_cpuset_and(&composed, &state->pre_numa_cpuset, &numactl_cs);
                if (ggml_topology_cpuset_count(&composed) > 0) {
                    ggml_topology_bind_thread_cpuset(&composed);
                }
            } else if (ggml_topology_cpuset_count(&numactl_cs) > 0) {
                ggml_topology_bind_thread_cpuset(&numactl_cs);
            }
            return;
        }
#endif
        default:
            return;
    }

    const struct ggml_topology_cpuset * pre = state->has_pre_numa_cpuset ? &state->pre_numa_cpuset : NULL;
    ggml_topology_compose_and_bind_numa(pre, node_num, isolate);
}

static void clear_numa_thread_affinity_state(struct ggml_compute_state * state) {
    if (!state || !state->has_pre_numa_cpuset) {
        return;
    }
    if (ggml_is_numa() && g_state.numa.numa_strategy != GGML_NUMA_STRATEGY_DISABLED) {
        ggml_topology_bind_thread_cpuset(&state->pre_numa_cpuset);
    }
}

static void clear_numa_thread_affinity(void) {
    // Legacy compatibility no-op: per-worker exact restoration is handled by clear_numa_thread_affinity_state().
}

static int ggml_get_n_tasks(struct ggml_tensor * node, int n_threads) {
    int n_tasks = 0;

    if (ggml_is_empty(node)) {
        // no need to multi-thread a no-op
        n_tasks = 1;
        return n_tasks;
    }

    switch (node->op) {
        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_ACC:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_FILL:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_SUB:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_SUM:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_ARGMAX:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_COUNT_EQUAL:
        case GGML_OP_SOLVE_TRI:
        case GGML_OP_GATED_DELTA_NET:
        case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
        case GGML_OP_KVARN_WHT:
        case GGML_OP_KVARN_STORE:
        case GGML_OP_KVARN_MATERIALIZE:
        case GGML_OP_TOP_K_MASK:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_KVARN_VIEW:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_REPEAT:
        case GGML_OP_REPEAT_BACK:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_SLEEP:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(node)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    {
                        n_tasks = 1;
                    } break;

                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_XIELU:
                    {
                        n_tasks = n_threads;
                    } break;
                default:
                    GGML_ABORT("fatal error");
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(node)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    {
                        n_tasks = n_threads;
                    } break;
                default:
                    GGML_ABORT("fatal error");
            }
            break;
        case GGML_OP_SILU_BACK:
        case GGML_OP_SIGMOID_BACK:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_L2_NORM:
        case GGML_OP_GROUP_NORM:
        case GGML_OP_CONCAT:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_OUT_PROD:
        case GGML_OP_SET_ROWS:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_GET_ROWS:
            {
                // waking the other threads costs more than a small lookup, e.g. when this is the only CPU node of an offloaded model
                n_tasks = ggml_nelements(node) >= 262144 ? n_threads : 1;
            } break;
        case GGML_OP_SCALE:
        case GGML_OP_SET:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_GET_ROWS_BACK:
        case GGML_OP_DIAG:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_SOFT_MAX_BACK:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
        case GGML_OP_ADD_REL_POS:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_CLAMP:
            {
                n_tasks = 1; //TODO
            } break;
        case GGML_OP_SOFT_MAX:
            {
                n_tasks = MIN(n_threads, ggml_nrows(node->src[0]));
            } break;
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_BACK:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
        case GGML_OP_CONV_3D:
        case GGML_OP_CONV_2D_DW:
        case GGML_OP_COL2IM_1D:
        case GGML_OP_CONV_TRANSPOSE_1D:
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
        case GGML_OP_POOL_2D_BACK:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ROLL:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_FLASH_ATTN_BACK:
        case GGML_OP_SSM_CONV:
        case GGML_OP_SSM_SCAN:
        case GGML_OP_LIGHTNING_INDEXER:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            {
                const int64_t n_heads = node->src[1]->ne[1];
                n_tasks = MIN(n_threads, n_heads);
            } break;
        case GGML_OP_WIN_PART:
        case GGML_OP_WIN_UNPART:
        case GGML_OP_GET_REL_POS:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_MAP_CUSTOM1:
            {
                struct ggml_map_custom1_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_MAP_CUSTOM2:
            {
                struct ggml_map_custom2_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_MAP_CUSTOM3:
            {
                struct ggml_map_custom3_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_CUSTOM:
            {
                struct ggml_custom_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_NONE:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_COUNT:
            {
                GGML_ABORT("fatal error");
            }
        default:
            {
                fprintf(stderr, "%s: op not implemented: ", __func__);
                if (node->op < GGML_OP_COUNT) {
                    fprintf(stderr, "%s\n", ggml_op_name(node->op));
                } else {
                    fprintf(stderr, "%d\n", node->op);
                }
                GGML_ABORT("fatal error");
            }
    }

    assert(n_tasks > 0);

    return n_tasks;
}

static thread_ret_t ggml_graph_compute_secondary_thread(void* data);

#if defined(_WIN32)
#include "windows.h"

// TODO: support > 64 CPUs
static bool ggml_thread_apply_affinity(bool * mask) {
    HANDLE    h = GetCurrentThread();
    uint64_t  bitmask = 0ULL;

    assert(GGML_MAX_N_THREADS >= 64);

    for (int32_t i = 0; i < 8; i++) {
        int32_t idx = i * 8;
        uint8_t val = 0;
        val |= mask[idx + 0] << 0;
        val |= mask[idx + 1] << 1;
        val |= mask[idx + 2] << 2;
        val |= mask[idx + 3] << 3;
        val |= mask[idx + 4] << 4;
        val |= mask[idx + 5] << 5;
        val |= mask[idx + 6] << 6;
        val |= mask[idx + 7] << 7;
        bitmask |= (uint64_t)val << idx;
    }

    for (int32_t i = 64; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) {
            fprintf(stderr, "warn: setting thread-affinity for > 64 CPUs isn't supported on windows!\n");
            break;
        }
    }

    DWORD_PTR m = (DWORD_PTR)bitmask;

    m = SetThreadAffinityMask(h, m);

    return m != 0;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    // Note that on Windows the Process Priority Class must be updated in order to set Thread priority.
    // This is up to the applications.
    DWORD p = THREAD_PRIORITY_NORMAL;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      p = THREAD_PRIORITY_BELOW_NORMAL;  break;
        case GGML_SCHED_PRIO_NORMAL:   p = THREAD_PRIORITY_NORMAL;        break;
        case GGML_SCHED_PRIO_MEDIUM:   p = THREAD_PRIORITY_ABOVE_NORMAL;  break;
        case GGML_SCHED_PRIO_HIGH:     p = THREAD_PRIORITY_HIGHEST;       break;
        case GGML_SCHED_PRIO_REALTIME: p = THREAD_PRIORITY_TIME_CRITICAL; break;
    }

    if (prio != GGML_SCHED_PRIO_LOW) {
        // Tell Windows that this thread should not be throttled (needs its own CPU core).
        // Newer Windows 11 versions aggressively park (offline) CPU cores and often place
        // all our threads onto the first 4 cores which results in terrible performance with
        // n_threads > 4
        #if _WIN32_WINNT >= 0x0602
        THREAD_POWER_THROTTLING_STATE t;
        ZeroMemory(&t, sizeof(t));
        t.Version     = THREAD_POWER_THROTTLING_CURRENT_VERSION;
        t.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
        t.StateMask   = 0;

        if (!SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &t, sizeof(t))) {
            GGML_LOG_DEBUG("failed to disable thread power throttling %d : (%d)\n", prio, (int) GetLastError());
            return false;
        }
        #endif
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    if (!SetThreadPriority(GetCurrentThread(), p)) {
        fprintf(stderr, "warn: failed to set thread priority %d : (%d)\n", prio, (int) GetLastError());
        return false;
    }

    return true;
}

#elif defined(__APPLE__)
#include <sys/types.h>
#include <sys/resource.h>

static bool ggml_thread_apply_affinity(const bool * mask) {
    // Not supported on Apple platforms
    UNUSED(mask);
    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    struct sched_param p;
    int32_t policy = SCHED_OTHER;
    switch (prio) {
        // TODO: there seems to be no way to set lower prio on Apple platforms
        case GGML_SCHED_PRIO_LOW:      policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_NORMAL:   policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   policy = SCHED_FIFO;  p.sched_priority = 40; break;
        case GGML_SCHED_PRIO_HIGH:     policy = SCHED_FIFO;  p.sched_priority = 80; break;
        case GGML_SCHED_PRIO_REALTIME: policy = SCHED_FIFO;  p.sched_priority = 90; break;
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    int32_t err = pthread_setschedparam(pthread_self(), policy, &p);
    if (err != 0) {
        fprintf(stderr, "warn: failed to set thread priority %d : %s (%d)\n", prio, strerror(err), err);
        return false;
    }

    return true;
}

#elif defined(__linux__)
// TODO: this may not work on BSD, to be verified

static bool ggml_thread_apply_affinity(const bool * mask) {
    cpu_set_t cpuset;
    int err;

    CPU_ZERO(&cpuset);

    for (uint32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) {
            GGML_PRINT_DEBUG("Thread %lx: adding %d to cpuset\n", pthread_self(), i);
            CPU_SET(i, &cpuset);
        }
    }

#ifdef __ANDROID__
    err = sched_setaffinity(0, sizeof(cpuset), &cpuset);
    if (err < 0) {
        err = errno;
    }
#else
    err = pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
#endif
    if (err != 0) {
        fprintf(stderr, "warn: failed to set affinity mask 0x%llx : %s (%d)\n", (unsigned long long)mask, strerror(err), err);
        return false;
    }

    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    struct sched_param p;
    int32_t policy = SCHED_OTHER;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      policy = SCHED_BATCH; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_NORMAL:   policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   policy = SCHED_FIFO;  p.sched_priority = 40; break;
        case GGML_SCHED_PRIO_HIGH:     policy = SCHED_FIFO;  p.sched_priority = 80; break;
        case GGML_SCHED_PRIO_REALTIME: policy = SCHED_FIFO;  p.sched_priority = 90; break;
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    int32_t err = pthread_setschedparam(pthread_self(), policy, &p);
    if (err != 0) {
        fprintf(stderr, "warn: failed to set thread priority %d : %s (%d)\n", prio, strerror(err), err);
        return false;
    }

    return true;
}

#else // unsupported platforms

static bool ggml_thread_apply_affinity(const bool * mask) {
    UNUSED(mask);
    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    UNUSED(prio);
    return true;
}

#endif

static bool ggml_thread_cpumask_is_valid(const bool * mask) {
    for (int i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) { return true; }
    }
    return false;
}

static void ggml_thread_cpumask_next(const bool * global_mask, bool * local_mask, bool strict, int32_t* iter) {
    if (!strict) {
        memcpy(local_mask, global_mask, GGML_MAX_N_THREADS);
        return;
    } else {
        memset(local_mask, 0, GGML_MAX_N_THREADS);
        int32_t base_idx = *iter;
        for (int32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
            int32_t idx = base_idx + i;
            if (idx >= GGML_MAX_N_THREADS) {
                // Just a cheaper modulo
                idx -= GGML_MAX_N_THREADS;
            }
            if (global_mask[idx]) {
                local_mask[idx] = 1;
                *iter = idx + 1;
                return;
            }
        }
    }
}

void ggml_threadpool_free(struct ggml_threadpool* threadpool) {
    if (!threadpool) return;

    const int n_threads = threadpool->n_threads;

    for (int j = 0; j < n_threads; j++) {
        struct ggml_cmt_helper_slot * hslot = threadpool->cmt_helpers[j];
        if (hslot) {
            if (hslot->started) {
                ggml_mutex_lock(&hslot->mutex);
                atomic_store_explicit(&hslot->stop, true, memory_order_release);
                atomic_store_explicit(&hslot->active, true, memory_order_release);
                ggml_cond_broadcast(&hslot->cond);
                ggml_mutex_unlock(&hslot->mutex);
                ggml_thread_join(hslot->thrd, NULL);
                hslot->started = false;
            }
            ggml_mutex_destroy(&hslot->mutex);
            ggml_cond_destroy(&hslot->cond);
            if (hslot->unpack_ring) {
                ggml_aligned_free(hslot->unpack_ring, (size_t)GGML_CMT_UNPACK_SLOTS * GGML_CMT_UNPACK_SLOT_BYTES);
                hslot->unpack_ring = NULL;
            }
            ggml_aligned_free(hslot, sizeof(struct ggml_cmt_helper_slot));
            threadpool->cmt_helpers[j] = NULL;
        }
    }

#ifndef GGML_USE_OPENMP
    struct ggml_compute_state* workers = threadpool->workers;

    ggml_mutex_lock(&threadpool->mutex);

    threadpool->stop = true;
    threadpool->pause = false;

    ggml_cond_broadcast(&threadpool->cond);
    ggml_mutex_unlock(&threadpool->mutex);

    for (int j = 1; j < n_threads; j++) {
        int32_t rc = ggml_thread_join(workers[j].thrd, NULL);
        GGML_ASSERT(rc == GGML_EXIT_SUCCESS || rc == GGML_EXIT_ABORTED);
        UNUSED(rc);
    }

    ggml_mutex_destroy(&threadpool->mutex);
    ggml_cond_destroy(&threadpool->cond);
#endif // GGML_USE_OPENMP

    const size_t workers_size = sizeof(struct ggml_compute_state) * n_threads;
    for (int j = 0; j < n_threads; j++) {
        if (threadpool->workers[j].trace_ops) {
            free(threadpool->workers[j].trace_ops);
            threadpool->workers[j].trace_ops = NULL;
        }
        if (threadpool->numa_steal[j]) {
            ggml_aligned_free(threadpool->numa_steal[j], sizeof(struct ggml_numa_steal_slot));
            threadpool->numa_steal[j] = NULL;
        }
    }
    for (int ns = 0; ns < GGML_TOPO_MAX_NODES; ns++) {
        if (threadpool->numa_barriers[ns]) {
            ggml_aligned_free(threadpool->numa_barriers[ns], sizeof(struct ggml_numa_barrier_node));
            threadpool->numa_barriers[ns] = NULL;
        }
        if (threadpool->src1_q_cache_numa[ns]) {
            ggml_topology_phys_free(threadpool->src1_q_cache_numa[ns], GGML_SRC1_Q_CACHE_BYTES);
            threadpool->src1_q_cache_numa[ns] = NULL;
        }
        if (threadpool->wdata_numa[ns]) {
            ggml_topology_phys_free(threadpool->wdata_numa[ns], GGML_NUMA_WDATA_BYTES);
            threadpool->wdata_numa[ns] = NULL;
        }
        if (threadpool->col_partials[ns]) {
            ggml_aligned_free(threadpool->col_partials[ns], GGML_COL_PARTIAL_BYTES);
            threadpool->col_partials[ns] = NULL;
        }
        if (threadpool->col_embd_tmp[ns]) {
            ggml_aligned_free(threadpool->col_embd_tmp[ns], GGML_COL_PARTIAL_BYTES);
            threadpool->col_embd_tmp[ns] = NULL;
        }
    }
    if (threadpool->col_shards) {
        for (int i = 0; i < threadpool->n_col_shards; ++i) {
            for (int ns = 0; ns < GGML_TOPO_MAX_NODES; ++ns) {
                if (threadpool->col_shards[i].shards[ns]) {
                    ggml_aligned_free(threadpool->col_shards[i].shards[ns], threadpool->col_shards[i].shard_bytes);
                    threadpool->col_shards[i].shards[ns] = NULL;
                }
            }
        }
        free(threadpool->col_shards);
        threadpool->col_shards = NULL;
        threadpool->n_col_shards = 0;
    }
    if (threadpool->col_cache_mutex_init) {
        ggml_mutex_destroy(&threadpool->col_cache_mutex);
        threadpool->col_cache_mutex_init = false;
    }
    if (threadpool->src1_q_cache) {
        ggml_topology_phys_free(threadpool->src1_q_cache, GGML_SRC1_Q_CACHE_BYTES);
        threadpool->src1_q_cache = NULL;
    }
    if (threadpool->node_plan) {
        free(threadpool->node_plan);
        threadpool->node_plan = NULL;
        threadpool->node_plan_cap = 0;
    }
    if (threadpool->has_main_orig_cpuset) {
        ggml_topology_bind_thread_cpuset(&threadpool->main_orig_cpuset);
    }
    ggml_aligned_free(threadpool->workers, workers_size);
    ggml_aligned_free(threadpool, sizeof(struct ggml_threadpool));
}

#ifndef GGML_USE_OPENMP
// pause/resume must be called under mutex
static void ggml_threadpool_pause_locked(struct ggml_threadpool * threadpool) {
    GGML_PRINT_DEBUG("Pausing threadpool\n");
    threadpool->pause = true;
    ggml_cond_broadcast(&threadpool->cond);
}

static void ggml_threadpool_resume_locked(struct ggml_threadpool * threadpool) {
    GGML_PRINT_DEBUG("Resuming threadpool\n");
    threadpool->pause = false;
    ggml_cond_broadcast(&threadpool->cond);
}
#endif

void ggml_threadpool_pause(struct ggml_threadpool * threadpool) {
#ifndef GGML_USE_OPENMP
    ggml_mutex_lock(&threadpool->mutex);
    if (!threadpool->pause) {
       ggml_threadpool_pause_locked(threadpool);
    }
    ggml_mutex_unlock(&threadpool->mutex);
    if (threadpool->has_main_orig_cpuset) {
        ggml_topology_bind_thread_cpuset(&threadpool->main_orig_cpuset);
    }
#else
    UNUSED(threadpool);
#endif
}

void ggml_threadpool_resume(struct ggml_threadpool * threadpool) {
#ifndef GGML_USE_OPENMP
    ggml_mutex_lock(&threadpool->mutex);
    if (threadpool->pause) {
       ggml_threadpool_resume_locked(threadpool);
    }
    ggml_mutex_unlock(&threadpool->mutex);
#else
    UNUSED(threadpool);
#endif
}

struct ggml_cplan ggml_graph_plan(
          const struct ggml_cgraph * cgraph,
                               int   n_threads,
            struct ggml_threadpool * threadpool) {

    if (threadpool == NULL) {
        //GGML_PRINT_DEBUG("Threadpool is not specified. Will create a disposable threadpool : n_threads %d\n", n_threads);
    }
    if (n_threads <= 0) {
        n_threads = threadpool ? threadpool->n_threads : GGML_DEFAULT_N_THREADS;
    }

#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
    // Emscripten without pthreads support can only use a single thread
    n_threads = 1;
#endif

#if defined(__wasi__)
    // WASI doesn't support parallelism yet
    n_threads = 1;
#endif

    size_t work_size = 0;

    struct ggml_cplan cplan;
    memset(&cplan, 0, sizeof(struct ggml_cplan));

    int max_tasks = 1;

    // thread scheduling for the different operations + work buffer size estimation
    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];

        const int n_tasks = ggml_get_n_tasks(node, n_threads);

        max_tasks = MAX(max_tasks, n_tasks);

        size_t cur = 0;

        if (!ggml_cpu_extra_work_size(n_threads, node, &cur)) {
            switch (node->op) {
                case GGML_OP_CPY:
                case GGML_OP_DUP:
                    {
                        if (ggml_is_quantized(node->type) ||
                            // F16 -> BF16 and BF16 -> F16 copies go through intermediate F32
                            (node->src[0]->type == GGML_TYPE_F16  && node->src[1] && node->src[1]->type == GGML_TYPE_BF16) ||
                            (node->src[0]->type == GGML_TYPE_BF16 && node->src[1] && node->src[1]->type == GGML_TYPE_F16) ||
                            // conversion between F32 and I32
                            (node->src[0]->type == GGML_TYPE_F32 && node->src[1] && node->src[1]->type == GGML_TYPE_I32) ||
                            (node->src[0]->type == GGML_TYPE_I32 && node->src[1] && node->src[1]->type == GGML_TYPE_F32)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_ADD:
                case GGML_OP_ADD_ID:
                    {
                        if (ggml_is_quantized(node->src[0]->type) || ggml_needs_scale(node->src[0]->type) || node->src[0]->type == GGML_TYPE_F16) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_ACC:
                    {
                        if (ggml_is_quantized(node->src[0]->type)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[1]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_COUNT_EQUAL:
                    {
                        cur = ggml_type_size(node->type)*n_tasks;
                    } break;
                case GGML_OP_MUL_MAT:
                    {
                        const enum ggml_type vec_dot_type = type_traits_cpu[node->src[0]->type].vec_dot_type;
                        if (node->src[1]->type != vec_dot_type) {
                            cur = ggml_row_size(vec_dot_type, ggml_nelements(node->src[1]));
                        }
                        // Workspace for tiled (see tiled.h)
                        cur = GGML_PAD(cur, 64);
                        cur += ggml_tiled_wdata_size(n_tasks, node);
                    } break;
                case GGML_OP_MUL_MAT_ID:
                    {
                        cur = 0;
                        const struct ggml_tensor * src0 = node->src[0];
                        const struct ggml_tensor * src1 = node->src[1];
                        const struct ggml_tensor * ids = node->src[2];
                        const enum ggml_type vec_dot_type = type_traits_cpu[src0->type].vec_dot_type;
                        const int n_as = src0->ne[2];
                        // src1
                        if (src1->type != vec_dot_type) {
                            cur += ggml_row_size(vec_dot_type, ggml_nelements(src1)) + sizeof(int64_t);
                        }
                        // matrix_row_counts
                        cur += n_as * sizeof(int64_t) + sizeof(int64_t);
                        // matrix_rows
                        cur += n_as*ids->ne[0]*ids->ne[1]*sizeof(struct mmid_row_mapping) + sizeof(int64_t);
                        // atomic_current_chunk
                        cur += CACHE_LINE_SIZE*n_as + CACHE_LINE_SIZE;
                        // Workspace for tiled (see tiled.h)
                        cur = GGML_PAD(cur, 64);
                        cur += ggml_tiled_wdata_size(n_tasks, node);
                    } break;
                case GGML_OP_OUT_PROD:
                    {
                        if (ggml_is_quantized(node->src[0]->type) || ggml_needs_scale(node->src[0]->type) ||
                            node->src[0]->type == GGML_TYPE_F16) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_SET_ROWS:
                    {
                        if ((node->src[0]->type == GGML_TYPE_F16  && node->type != GGML_TYPE_F16) ||
                            (node->src[0]->type == GGML_TYPE_BF16 && node->type != GGML_TYPE_BF16)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_SOFT_MAX:
                case GGML_OP_ROPE:
                case GGML_OP_ROPE_BACK:
                    {
                        cur = ggml_type_size(GGML_TYPE_F32) * node->ne[0] * n_tasks;
                    } break;
                case GGML_OP_CONV_TRANSPOSE_1D:
                    {
                        GGML_ASSERT(node->src[0]->ne[3] == 1);
                        GGML_ASSERT(node->src[1]->ne[2] == 1);
                        GGML_ASSERT(node->src[1]->ne[3] == 1);

                        const int64_t ne00 = node->src[0]->ne[0];  // K
                        const int64_t ne01 = node->src[0]->ne[1];  // Cout
                        const int64_t ne02 = node->src[0]->ne[2];  // Cin
                        const int64_t ne10 = node->src[1]->ne[0];  // L
                        const int64_t ne11 = node->src[1]->ne[1];  // Cin

                        if ((node->src[0]->type == GGML_TYPE_F16 ||
                             node->src[0]->type == GGML_TYPE_BF16) &&
                            node->src[1]->type == GGML_TYPE_F32) {
                            cur += sizeof(ggml_fp16_t)*ne00*ne01*ne02;
                            cur += sizeof(ggml_fp16_t)*ne10*ne11;
                        } else if (node->src[0]->type == GGML_TYPE_F32 &&
                                   node->src[1]->type == GGML_TYPE_F32) {
                            cur += sizeof(float)*ne00*ne01*ne02;
                            cur += sizeof(float)*ne10*ne11;
                        } else {
                            GGML_ABORT("fatal error");
                        }
                    } break;
                case GGML_OP_CONV_2D:
                case GGML_OP_CONV_3D:
                    {
                        cur = GGML_IM2COL_WORK_SIZE;
                    } break;
                case GGML_OP_CONV_TRANSPOSE_2D:
                    {
                        const int64_t ne00 = node->src[0]->ne[0]; // W
                        const int64_t ne01 = node->src[0]->ne[1]; // H
                        const int64_t ne02 = node->src[0]->ne[2]; // Channels Out
                        const int64_t ne03 = node->src[0]->ne[3]; // Channels In

                        const int64_t ne10 = node->src[1]->ne[0]; // W
                        const int64_t ne11 = node->src[1]->ne[1]; // H
                        const int64_t ne12 = node->src[1]->ne[2]; // Channels In
                        const int64_t ne13 = node->src[1]->ne[3]; // Batch

                        GGML_ASSERT(node->src[0]->type == GGML_TYPE_F16 || node->src[0]->type == GGML_TYPE_F32);
                        GGML_ASSERT(node->src[1]->type == GGML_TYPE_F32);

                        cur += ggml_type_size(node->src[0]->type) * ne00 * ne01 * ne02 * ne03;
                        cur += ggml_type_size(node->src[0]->type) * ne10 * ne11 * ne12 * ne13;

                    } break;
                case GGML_OP_TOP_K:
                    {
                        cur += sizeof(int32_t)*node->src[0]->ne[0]*n_tasks;
                    } break;
                case GGML_OP_FLASH_ATTN_EXT:
                    {
                        const int64_t neq2 = node->src[0]->ne[2]; // number of query heads
                        const int64_t DK = node->src[1]->ne[0];
                        const int64_t DV = node->src[2]->ne[0];

                        // Tiled flash attention scratch (tile sizes defined in common.h)
                        // Per-thread: Q_q + KQ + mask + VKQ32 + V32 + K_f32 + padding
                        size_t prefill  = sizeof(float)*(GGML_FA_TILE_Q*DK + 2*GGML_FA_TILE_Q*GGML_FA_TILE_KV + GGML_FA_TILE_Q*DV + GGML_FA_TILE_KV*DV + GGML_FA_TILE_KV*DK)*n_tasks;

                        // Decode path: n_kv_chunks = n_tasks (one chunk per thread)
                        // Per-thread: VKQ accmulator (DV), partial M, partial S + intra-thread scratch for V, Q and VKQ
                        size_t n_chunks = n_tasks;
                        size_t decode   = sizeof(float)*(neq2*n_chunks*(2+DV) + n_tasks*(DK + 2*DV));

                        cur += MAX(prefill, decode);
                    } break;
                case GGML_OP_FLASH_ATTN_BACK:
                    {
                        const int64_t    D = node->src[0]->ne[0];
                        const int64_t ne11 = ggml_up(node->src[1]->ne[1], GGML_SOFT_MAX_UNROLL);
                        const int64_t mxDn = MAX(D, ne11) * 2; // *2 because of S and SM in ggml_compute_forward_flash_attn_back
                        if (node->src[1]->type == GGML_TYPE_F32) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        } else if (node->src[1]->type == GGML_TYPE_F16) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        } else if (node->src[1]->type == GGML_TYPE_BF16) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        }
                    } break;

                case GGML_OP_CROSS_ENTROPY_LOSS:
                    {
                        cur = ggml_type_size(node->type)*(n_tasks + node->src[0]->ne[0]*n_tasks);
                    } break;
                case GGML_OP_GATED_DELTA_NET:
                    {
                        const int64_t S_v  = node->src[2]->ne[0];
                        const int64_t K    = ggml_get_op_params_i32(node, 0);
                        const bool    keep = node->src[6] && ggml_get_op_params_i32(node, 2) != 0;
                        const int64_t per_thread = S_v + (K > 1 || keep ? S_v * S_v : 0);
                        cur = per_thread * sizeof(float) * n_tasks;
                    } break;
                case GGML_OP_KVARN_WHT:
                case GGML_OP_KVARN_STORE:
                case GGML_OP_KVARN_VIEW:
                case GGML_OP_KVARN_MATERIALIZE:
                    {
                        cur = 0;
                    } break;
                case GGML_OP_COUNT:
                    {
                        GGML_ABORT("fatal error");
                    }
                case GGML_OP_LIGHTNING_INDEXER:
                    {
                        // temp buffer for dequantizing lightning indexer keys
                        const int64_t ne10 = node->src[1]->ne[0];
                        cur += sizeof(float)*ne10*n_tasks;
                    } break;
                default:
                    break;
            }
        }

        work_size = MAX(work_size, cur);
    }

    if (work_size > 0) {
        work_size += CACHE_LINE_SIZE*(n_threads);
    }

    cplan.threadpool = threadpool;
    cplan.n_threads  = MIN(max_tasks, n_threads);
    cplan.work_size  = work_size;
    cplan.work_data  = NULL;

    return cplan;
}


// Match a Hadamard transform subgraph starting at executable node `start_idx`:
//   [optional CONT(PERMUTE 4D)] -> [optional MUL(signs)] -> FWHT [-> optional MUL(signs)]
// Returns true if matched (or if HDMD_TO_SRC1_CACHE is active on standalone FWHT when allow_standalone is true).
struct ggml_hdmd_chain_match {
    int end_idx;
    int fwht_idx;
    const struct ggml_tensor * src_in;
    const struct ggml_tensor * perm_src;
    const struct ggml_tensor * signs;
    bool post_signs;
};

static const struct ggml_tensor * ggml_cpu_strip_reshape(const struct ggml_tensor * t) {
    while (t && t->op != GGML_OP_NONE && ggml_op_is_empty(t->op) &&
           t->op != GGML_OP_PERMUTE && t->op != GGML_OP_TRANSPOSE && t->src[0]) {
        if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            break;
        }
        t = t->src[0];
    }
    return t;
}

static bool ggml_cpu_is_hadamard_sign_vec(const struct ggml_tensor * s, int64_t width) {
    return s &&
           (s->type == GGML_TYPE_F32 || s->type == GGML_TYPE_I32) &&
           s->ne[0] == width &&
           s->ne[1] == 1 && s->ne[2] == 1 && s->ne[3] == 1 &&
           s->nb[0] == ggml_type_size(s->type);
}

static int ggml_cpu_next_exec_idx(const struct ggml_cgraph * cgraph, int idx) {
    for (int j = idx + 1; j < cgraph->n_nodes; ++j) {
        const struct ggml_tensor * nj = cgraph->nodes[j];
        if (!nj || ggml_op_is_empty(nj->op) || (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        return j;
    }
    return -1;
}

static bool ggml_cpu_match_hadamard_chain(
        const struct ggml_cgraph * cgraph,
        int start_idx,
        bool allow_standalone,
        struct ggml_hdmd_chain_match * out) {
#if !defined(__SSE2__) && !defined(_M_AMD64) && !defined(_M_X64)
    GGML_UNUSED(cgraph);
    GGML_UNUSED(start_idx);
    GGML_UNUSED(allow_standalone);
    GGML_UNUSED(out);
    return false;
#else
    if (!cgraph || !cgraph->use_counts || cgraph->visited_hash_set.size == 0) {
        return false;
    }
    struct ggml_tensor * node0 = cgraph->nodes[start_idx];
    if (!node0) {
        return false;
    }

    int cur_idx = start_idx;
    const struct ggml_tensor * perm_node = NULL;
    const struct ggml_tensor * perm_src  = NULL;
    const struct ggml_tensor * mul_node  = NULL;
    const struct ggml_tensor * signs     = NULL;
    const struct ggml_tensor * src_in    = NULL;

    // 1. Optional CONT(PERMUTE) for gdn_v_grouped
    if (node0->op == GGML_OP_CONT &&
        (node0->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        ggml_node_get_use_count(cgraph, cur_idx) == 1 &&
        node0->src[0] &&
        node0->src[0]->op == GGML_OP_PERMUTE &&
        node0->src[0]->type == GGML_TYPE_F32 &&
        (node0->src[0]->ne[0] % 32) == 0 &&
        node0->src[0]->nb[0] == sizeof(float) &&
        node0->src[0]->nb[2] == (size_t) node0->src[0]->ne[0] * sizeof(float) &&
        node0->src[0]->nb[1] == (size_t) node0->src[0]->ne[0] * node0->src[0]->ne[2] * sizeof(float) &&
        node0->src[0]->nb[3] == (size_t) node0->src[0]->ne[0] * node0->src[0]->ne[1] * node0->src[0]->ne[2] * sizeof(float)) {
        perm_node = node0;
        perm_src  = node0->src[0];
        src_in    = perm_src;
        cur_idx   = ggml_cpu_next_exec_idx(cgraph, cur_idx);
        if (cur_idx < 0) {
            return false;
        }
    }

    // 2. Optional pre-FWHT MUL(x, signs)
    struct ggml_tensor * cur_node = cgraph->nodes[cur_idx];
    if (cur_node->op == GGML_OP_MUL &&
        cur_node->type == GGML_TYPE_F32 &&
        (cur_node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        ggml_node_get_use_count(cgraph, cur_idx) == 1 &&
        cur_node->src[0] && cur_node->src[1]) {
        const struct ggml_tensor * x_cand = NULL;
        const struct ggml_tensor * s_cand = NULL;
        if (ggml_cpu_is_hadamard_sign_vec(cur_node->src[1], cur_node->ne[0])) {
            x_cand = cur_node->src[0];
            s_cand = cur_node->src[1];
        } else if (ggml_cpu_is_hadamard_sign_vec(cur_node->src[0], cur_node->ne[0])) {
            x_cand = cur_node->src[1];
            s_cand = cur_node->src[0];
        }
        if (x_cand && s_cand && x_cand->type == GGML_TYPE_F32 && ggml_is_contiguous(x_cand)) {
            if (perm_node) {
                if (ggml_cpu_strip_reshape(x_cand) == perm_node) {
                    mul_node = cur_node;
                    signs    = s_cand;
                    cur_idx  = ggml_cpu_next_exec_idx(cgraph, cur_idx);
                    if (cur_idx < 0) {
                        return false;
                    }
                } else {
                    return false;
                }
            } else {
                mul_node = cur_node;
                signs    = s_cand;
                src_in   = x_cand;
                cur_idx  = ggml_cpu_next_exec_idx(cgraph, cur_idx);
                if (cur_idx < 0) {
                    return false;
                }
            }
        } else if (perm_node) {
            return false;
        }
    } else if (perm_node) {
        // CONT(PERMUTE) must feed MUL(signs) or FWHT directly
    }

    // 3. Required FWHT node
    struct ggml_tensor * fwht_node = cgraph->nodes[cur_idx];
    if (!fwht_node ||
        fwht_node->op != GGML_OP_MUL_MAT ||
        ggml_get_op_params_i32(fwht_node, 1) != GGML_HINT_SRC0_IS_HADAMARD ||
        !fwht_node->src[1] ||
        (fwht_node->src[1]->type != GGML_TYPE_F32 && fwht_node->src[1]->type != GGML_TYPE_F16)) {
        return false;
    }

    const int64_t fwht_n = fwht_node->src[1]->ne[0];
    if ((fwht_n & (fwht_n - 1)) != 0 || !ggml_is_contiguous(fwht_node->src[1])) {
        return false;
    }
    if (perm_node && fwht_n != 512) {
        return false;
    }
    if (mul_node) {
        if (ggml_cpu_strip_reshape(fwht_node->src[1]) != mul_node) {
            return false;
        }
    } else if (perm_node) {
        if (ggml_cpu_strip_reshape(fwht_node->src[1]) != perm_node) {
            return false;
        }
    } else {
        src_in = fwht_node->src[1];
    }

    int end_idx = cur_idx;
    bool post_signs = false;

    // 4. Optional post-FWHT MUL(fwht, signs) for inverse embeddings
    if (!perm_node && !mul_node &&
        (fwht_node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        ggml_node_get_use_count(cgraph, cur_idx) == 1) {
        const int nxt_idx = ggml_cpu_next_exec_idx(cgraph, cur_idx);
        if (nxt_idx >= 0) {
            struct ggml_tensor * pm = cgraph->nodes[nxt_idx];
            if (pm->op == GGML_OP_MUL && pm->type == GGML_TYPE_F32 && pm->src[0] && pm->src[1]) {
                const struct ggml_tensor * x_cand = NULL;
                const struct ggml_tensor * s_cand = NULL;
                if (ggml_cpu_is_hadamard_sign_vec(pm->src[1], pm->ne[0])) {
                    x_cand = pm->src[0];
                    s_cand = pm->src[1];
                } else if (ggml_cpu_is_hadamard_sign_vec(pm->src[0], pm->ne[0])) {
                    x_cand = pm->src[1];
                    s_cand = pm->src[0];
                }
                if (x_cand && s_cand && ggml_cpu_strip_reshape(x_cand) == fwht_node) {
                    signs      = s_cand;
                    post_signs = true;
                    end_idx    = nxt_idx;
                }
            }
        }
    }

    // Verify all intermediate empty nodes in (start_idx, end_idx) are internal single-use views
    for (int k = start_idx + 1; k < end_idx; ++k) {
        if (k == cur_idx) continue;
        const struct ggml_tensor * nk = cgraph->nodes[k];
        if (!nk || !ggml_op_is_empty(nk->op)) continue;
        if ((nk->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_node_get_use_count(cgraph, k) != 1) {
            return false;
        }
    }

    if (!allow_standalone && end_idx == start_idx) {
        return false;
    }

    out->end_idx    = end_idx;
    out->fwht_idx   = cur_idx;
    out->src_in     = src_in;
    out->perm_src   = perm_src;
    out->signs      = signs;
    out->post_signs = post_signs;
    return true;
#endif
}

// Try to fuse the current node with subsequent nodes for better performance.
// Returns the number of nodes skipped by fusion (>=0), and sets *out_did_exec = true if executed.
static bool ggml_cpu_disable_fusion = false;  // initialized once in ggml_cpu_init(), read-only afterwards

static int ggml_cpu_try_fuse_ops(
        const struct ggml_cgraph * cgraph,
        const int node_n,
        const struct ggml_compute_params * params,
        const struct ggml_cplan * cplan,
        bool * out_did_exec) {

    *out_did_exec = false;
    if (ggml_cpu_disable_fusion || cplan->use_ref) {
        return 0;
    }

    struct ggml_tensor * node = cgraph->nodes[node_n];

    if (node->op == GGML_OP_RMS_NORM) {
        // RMS_NORM + MUL fusion
        const enum ggml_op fuse_ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
        if (ggml_can_fuse(cgraph, node_n, fuse_ops, 2)) {
            struct ggml_tensor * mul_node = cgraph->nodes[node_n + 1];
            const struct ggml_tensor * mul_w = (mul_node->src[0] == node)
                ? mul_node->src[1] : mul_node->src[0];
            if (node->src[0]->type  == GGML_TYPE_F32 &&
                mul_node->type      == GGML_TYPE_F32 &&
                mul_w->type         == GGML_TYPE_F32 &&
                mul_w->ne[0]        == node->ne[0]   &&
                mul_w->nb[0]        == sizeof(float)) {

                ggml_compute_forward_rms_norm_mul_fused(params, node, mul_node);
                *out_did_exec = true;
                return 1;
            }
        }
    }

    if (node->op == GGML_OP_CONT || node->op == GGML_OP_MUL ||
        (node->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(node, 1) == GGML_HINT_SRC0_IS_HADAMARD)) {
        struct ggml_hdmd_chain_match hm;
        const uint16_t nplan_start = ggml_threadpool_cur_node_plan(params->threadpool, params->ith);
        const bool is_hdmd_q8 = (nplan_start & GGML_NODE_PLAN_HDMD_TO_SRC1_CACHE) != 0;
        if (ggml_cpu_match_hadamard_chain(cgraph, node_n, is_hdmd_q8, &hm)) {
            struct ggml_threadpool * tp = params->threadpool;
            const uint16_t nplan_end = (tp && tp->node_plan && hm.end_idx < tp->node_plan_cap)
                ? tp->node_plan[hm.end_idx] : 0;
            const bool to_q8_0   = ((nplan_end & GGML_NODE_PLAN_HDMD_TO_SRC1_CACHE) != 0) && (tp && tp->src1_q_cache != NULL);
            const bool ith0_only = ((nplan_start & GGML_NODE_PLAN_ITH0_ONLY) != 0) || ((nplan_end & GGML_NODE_PLAN_ITH0_ONLY) != 0);
            const bool repl_cache = to_q8_0 && (tp->numa_act_repl_enabled || tp->numa_col_split_enabled) && tp->n_numa_active > 1;
            void * q8_dst = NULL;
            if (to_q8_0) {
                q8_dst = (repl_cache && tp->src1_q_cache_numa[0]) ? tp->src1_q_cache_numa[0] : tp->src1_q_cache;
            }
            ggml_compute_forward_fwht_fused(
                    params,
                    cgraph->nodes[hm.fwht_idx],
                    cgraph->nodes[hm.end_idx],
                    hm.src_in,
                    hm.perm_src,
                    hm.signs,
                    hm.post_signs,
                    q8_dst,
                    to_q8_0,
                    ith0_only);
            if (to_q8_0 && params->ith == 0 && tp) {
                if (repl_cache && q8_dst) {
                    const size_t q_bytes = ggml_row_size(GGML_TYPE_Q8_0, ggml_nelements(cgraph->nodes[hm.fwht_idx]));
                    if (q_bytes <= GGML_SRC1_Q_CACHE_BYTES) {
                        for (int s = 1; s < tp->n_numa_active; ++s) {
                            if (tp->src1_q_cache_numa[s]) {
                                memcpy(tp->src1_q_cache_numa[s], q8_dst, q_bytes);
                            }
                        }
                    }
                }
                atomic_store_explicit(&tp->current_chunk, params->nth, memory_order_relaxed);
            }
            *out_did_exec = true;
            return hm.end_idx - node_n;
        }
    }

    return 0;
}

static bool ggml_thread_apply_affinity_state(struct ggml_compute_state * state) {
    if (!state) {
        return false;
    }
    if (state->topo_cpuset_valid) {
        if (ggml_topology_bind_thread_cpuset(&state->topo_cpuset)) {
            return true;
        }
    }
    if (ggml_thread_cpumask_is_valid(state->cpumask)) {
        struct ggml_topology_cpuset cs;
        ggml_boolmask_to_cpuset(state->cpumask, &cs);
        if (ggml_topology_bind_thread_cpuset(&cs)) {
            return true;
        }
        return ggml_thread_apply_affinity(state->cpumask);
    }
    return true;
}

static thread_ret_t ggml_graph_compute_thread(void * data) {
    struct ggml_compute_state * state = (struct ggml_compute_state *) data;
    struct ggml_threadpool    * tp    = state->threadpool;
    g_ggml_tls_ith = state->ith;
    state->mm_seq  = 0;

    const struct ggml_cgraph * cgraph = tp->cgraph;
    const struct ggml_cplan  * cplan  = tp->cplan;

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_set_numa_thread_affinity(state->ith);
#else
    set_numa_thread_affinity_state(state);
#endif

    struct ggml_compute_params params = {
        /*.ith        =*/ state->ith,
        /*.nth        =*/ atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK,
        /*.wsize      =*/ cplan->work_size,
        /*.wdata      =*/ cplan->work_data,
        /*.threadpool =*/ tp,
        /*.use_ref    =*/ cplan->use_ref,
    };

#ifdef GGML_USE_OPENMP
    GGML_PRINT_DEBUG("thread #%d compute-start cplan %p\n", state->ith, (const void *)cplan);
#else
    GGML_PRINT_DEBUG("thread #%d compute-start cplan %p last-graph %d\n", state->ith, (const void *)cplan, state->last_graph);
#endif

    const bool do_trace = ggml_trace_is_enabled() && state->trace_ops != NULL;
    state->trace_count = 0;
    long nvcsw_0 = 0, nivcsw_0 = 0;
    uint64_t swait_0 = 0, cpu_0 = 0;
    if (do_trace) {
        state->trace_graph_start = ggml_trace_clock_ns();
        cpu_0 = ggml_trace_thread_cpu_ns();
        ggml_trace_read_sched_stats(&nvcsw_0, &nivcsw_0, &swait_0);
    }

    int last_col_split_node = -1;
    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort, memory_order_relaxed) != node_n; node_n++) {
        struct ggml_tensor * node = cgraph->nodes[node_n];

        if (ggml_op_is_empty(node->op)) {
            // skip NOPs
            continue;
        }

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        const uint64_t t_s = do_trace ? ggml_trace_clock_ns() : 0;
        const int start_node_n = node_n;
        state->cur_node_n = start_node_n;

        const uint16_t cur_plan = (tp->node_plan && start_node_n < tp->node_plan_cap)
            ? tp->node_plan[start_node_n]
            : GGML_NODE_PLAN_NEED_POST_BARRIER;

        if (cur_plan & GGML_NODE_PLAN_COL_SPLIT) {
            last_col_split_node = start_node_n;
        }

        int n_fused = 0;
        if ((cur_plan & GGML_NODE_PLAN_COL_REDUCE) && node->op == GGML_OP_ADD &&
            last_col_split_node >= 0 && tp->n_numa_active > 1) {
            // Exp F3: Each node's local leader (local_ith == 0) reduces col_partials[0..n_numa-1] + residual.
            int slot = 0, local_ith = 0, local_nth = 1;
            if (ggml_threadpool_numa_local_rank(tp, state->ith, &slot, &local_ith, &local_nth) && local_ith == 0) {
                const struct ggml_tensor * col_t = cgraph->nodes[last_col_split_node];
                const struct ggml_tensor * res_t = (node->src[0] == col_t) ? node->src[1] : node->src[0];
                const int64_t ne0 = node->ne[0];
                const float * res = (const float *)res_t->data;
                float * out = (slot == 0)
                    ? (float *)node->data
                    : ggml_threadpool_get_col_embd_tmp(tp, slot, (size_t)ne0 * sizeof(float));
                if (out && res) {
                    const int n_numa = tp->n_numa_active;
                    if (n_numa == 4 && tp->col_partials[0] && tp->col_partials[1] &&
                        tp->col_partials[2] && tp->col_partials[3]) {
                        const float * p0 = tp->col_partials[0];
                        const float * p1 = tp->col_partials[1];
                        const float * p2 = tp->col_partials[2];
                        const float * p3 = tp->col_partials[3];
                        for (int64_t r = 0; r < ne0; ++r) {
                            out[r] = p0[r] + p1[r] + p2[r] + p3[r] + res[r];
                        }
                    } else {
                        for (int64_t r = 0; r < ne0; ++r) {
                            float acc = res[r];
                            for (int s = 0; s < n_numa; ++s) {
                                if (tp->col_partials[s]) acc += tp->col_partials[s][r];
                            }
                            out[r] = acc;
                        }
                    }
                }
            }
        } else if ((cur_plan & GGML_NODE_PLAN_COL_LOCAL_PREFILL) && node->op == GGML_OP_RMS_NORM &&
                   tp->n_numa_active > 1) {
            // Exp F3: Each node's local leader runs RMS_NORM(+MUL) locally + quantizes into src1_q_cache_numa[slot].
            int fused_end = start_node_n;
            if (!ggml_cpu_disable_fusion && !cplan->use_ref && start_node_n + 1 < cgraph->n_nodes) {
                const enum ggml_op fuse_ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
                if (ggml_can_fuse(cgraph, start_node_n, fuse_ops, 2)) {
                    struct ggml_tensor * mul_node = cgraph->nodes[start_node_n + 1];
                    const struct ggml_tensor * mul_w = (mul_node->src[0] == node) ? mul_node->src[1] : mul_node->src[0];
                    if (node->src[0]->type == GGML_TYPE_F32 && mul_node->type == GGML_TYPE_F32 &&
                        mul_w->type == GGML_TYPE_F32 && mul_w->ne[0] == node->ne[0] && mul_w->nb[0] == sizeof(float)) {
                        n_fused = 1;
                        fused_end = start_node_n + 1;
                    }
                }
            }
            int slot = 0, local_ith = 0, local_nth = 1;
            if (ggml_threadpool_numa_local_rank(tp, state->ith, &slot, &local_ith, &local_nth) && local_ith == 0) {
                struct ggml_compute_params lparams = params;
                lparams.ith = 0;
                lparams.nth = 1;
                const float * quant_src = NULL;
                int64_t quant_n = 0;
                if (slot == 0) {
                    if (n_fused > 0) {
                        ggml_compute_forward_rms_norm_mul_fused(&lparams, node, cgraph->nodes[fused_end]);
                    } else {
                        ggml_compute_forward(&lparams, node);
                    }
                    quant_src = (const float *)cgraph->nodes[fused_end]->data;
                    quant_n   = cgraph->nodes[fused_end]->ne[0];
                } else {
                    float * embd_base = ggml_threadpool_get_col_embd_tmp(tp, slot, GGML_COL_PARTIAL_BYTES);
                    if (embd_base && node->ne[0] <= (int64_t)(GGML_COL_PARTIAL_BYTES / 2 / sizeof(float))) {
                        float * out_buf = embd_base + (GGML_COL_PARTIAL_BYTES / 2 / sizeof(float));
                        struct ggml_tensor tmp_src0 = *node->src[0];
                        tmp_src0.data = embd_base;
                        struct ggml_tensor tmp_norm = *node;
                        tmp_norm.src[0] = &tmp_src0;
                        tmp_norm.data   = out_buf;
                        if (n_fused > 0) {
                            struct ggml_tensor * mul_node = cgraph->nodes[fused_end];
                            struct ggml_tensor tmp_mul = *mul_node;
                            if (mul_node->src[0] == node) {
                                tmp_mul.src[0] = &tmp_norm;
                            } else {
                                tmp_mul.src[1] = &tmp_norm;
                            }
                            tmp_mul.data = out_buf;
                            ggml_compute_forward_rms_norm_mul_fused(&lparams, &tmp_norm, &tmp_mul);
                        } else {
                            ggml_compute_forward(&lparams, &tmp_norm);
                        }
                        quant_src = out_buf;
                        quant_n   = node->ne[0];
                    }
                }
                if (quant_src && quant_n > 0) {
                    const uint16_t end_plan = tp->node_plan[fused_end];
                    const enum ggml_type qtype = (end_plan & GGML_NODE_PLAN_PREFILL_SRC1_Q8_0) ? GGML_TYPE_Q8_0 : GGML_TYPE_Q8_K;
                    const size_t q_bytes = ggml_row_size(qtype, quant_n);
                    void * qdst = ggml_threadpool_get_src1_q_cache_worker(tp, state->ith, q_bytes);
                    if (qdst) {
                        ggml_get_type_traits_cpu(qtype)->from_float(quant_src, qdst, quant_n);
                    }
                }
            }
            if (n_fused > 0) {
                node_n += n_fused;
                state->cur_node_n = node_n;
            }
        } else {
            // TODO: move fused-op detection into ggml_graph_plan so fusion decisions are made once at planning time
            // Try fused ops, fall back to normal compute
            bool did_fuse_exec = false;
            n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan, &did_fuse_exec);
            if (did_fuse_exec) {
                node_n += n_fused;
                state->cur_node_n = node_n;
            } else {
                ggml_compute_forward(&params, node);
            }

            if (state->ith == 0 && tp->node_plan && node_n < tp->node_plan_cap &&
                (tp->node_plan[node_n] & GGML_NODE_PLAN_PREFILL_SRC1_CACHE) && tp->src1_q_cache) {
                struct ggml_tensor * norm_out = cgraph->nodes[node_n];
                const enum ggml_type qtype = (tp->node_plan[node_n] & GGML_NODE_PLAN_PREFILL_SRC1_Q8_0)
                    ? GGML_TYPE_Q8_0 : GGML_TYPE_Q8_K;
                const size_t q_bytes = ggml_row_size(qtype, norm_out->ne[0]);
                if (ggml_is_quantized(qtype) && q_bytes <= GGML_SRC1_Q_CACHE_BYTES) {
                    const bool repl_cache = (tp->numa_act_repl_enabled || tp->numa_col_split_enabled) && tp->n_numa_active > 1;
                    void * qdst0 = (repl_cache && tp->src1_q_cache_numa[0])
                        ? tp->src1_q_cache_numa[0] : tp->src1_q_cache;
                    ggml_get_type_traits_cpu(qtype)->from_float((const float *) norm_out->data, qdst0, norm_out->ne[0]);
                    if (repl_cache) {
                        for (int s = 1; s < tp->n_numa_active; ++s) {
                            if (tp->src1_q_cache_numa[s]) {
                                memcpy(tp->src1_q_cache_numa[s], qdst0, q_bytes);
                            }
                        }
                    }
                    atomic_store_explicit(&tp->current_chunk, params.nth, memory_order_relaxed);
                }
            }
        }

        const uint64_t t_op = do_trace ? ggml_trace_clock_ns() : 0;

        if (state->ith == 0 && cplan->abort_callback &&
                cplan->abort_callback(cplan->abort_callback_data)) {
            atomic_store_explicit(&tp->abort, node_n + 1, memory_order_relaxed);
            tp->ec    = GGML_STATUS_ABORTED;
        }

        uint8_t bar_kind = 0;
        if (node_n + 1 < cgraph->n_nodes) {
            const uint16_t nplan = tp->node_plan && node_n < tp->node_plan_cap
                ? tp->node_plan[node_n]
                : GGML_NODE_PLAN_NEED_POST_BARRIER;
            if ((nplan & GGML_NODE_PLAN_NEED_POST_BARRIER) || atomic_load_explicit(&tp->abort, memory_order_relaxed) == node_n + 1) {
                ggml_barrier(state->threadpool);
                bar_kind = 1;
            } else if (nplan & GGML_NODE_PLAN_NUMA_POST_BARRIER) {
                ggml_barrier_numa_local(state->threadpool, state->ith);
                bar_kind = 2;
            }
        }

        if (do_trace && state->trace_count < GGML_TRACE_MAX_OPS) {
            const uint64_t t_b = ggml_trace_clock_ns();
            struct ggml_trace_op_rec * rec = &state->trace_ops[state->trace_count++];
            rec->node_n    = start_node_n;
            rec->op        = (int32_t)node->op;
            rec->src0_type = node->src[0] ? (int32_t)node->src[0]->type : -1;
            rec->n_fused   = n_fused;
            rec->src0_nr0  = node->src[0] ? ggml_nrows(node->src[0]) : 0;
            rec->src1_nr1  = node->src[1] ? ggml_nrows(node->src[1]) : 0;
            rec->t_start   = t_s;
            rec->t_op_end  = t_op;
            rec->t_bar_end = t_b;
            rec->bar_kind  = bar_kind;
        }
    }

#ifdef GGML_USE_OPENMP
    GGML_PRINT_DEBUG("thread #%d compute-done cplan %p\n", state->ith, (const void *)cplan);
#else
    GGML_PRINT_DEBUG("thread #%d compute-done cplan %p last-graph %d\n", state->ith, (const void *)cplan, state->last_graph);
#endif

    ggml_barrier(state->threadpool);

    if (do_trace) {
        state->trace_graph_end = ggml_trace_clock_ns();
        const uint64_t cpu_1 = ggml_trace_thread_cpu_ns();
        long nvcsw_1 = 0, nivcsw_1 = 0;
        uint64_t swait_1 = 0;
        ggml_trace_read_sched_stats(&nvcsw_1, &nivcsw_1, &swait_1);
        state->trace_cpu_ns        = (cpu_1 > cpu_0) ? (cpu_1 - cpu_0) : 0;
        state->trace_nvcsw         = nvcsw_1 - nvcsw_0;
        state->trace_nivcsw        = nivcsw_1 - nivcsw_0;
        state->trace_sched_wait_ns = (swait_1 > swait_0) ? (swait_1 - swait_0) : 0;
    }

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_clear_numa_thread_affinity_threaded(state->ith);
#else
    clear_numa_thread_affinity_state(state);
#endif

    g_ggml_tls_ith = -1;
    return 0;
}

#ifndef GGML_USE_OPENMP

// check if thread is ready to proceed (exit from polling or sleeping)
// returns true if loops should exit, sets state->pending to indicate new work
static inline bool ggml_graph_compute_thread_ready(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    if (state->pending || threadpool->stop || threadpool->pause) { return true; }

    // check for new graph/work
    int n_graph   = atomic_load_explicit(&threadpool->n_graph, memory_order_relaxed);
    int n_threads = n_graph & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_graph != state->last_graph) {
        state->pending    = (state->ith < n_threads);
        state->last_graph = n_graph;
        return true;
    }

    return false;
}

// sync thread state after polling
static inline void ggml_graph_compute_thread_sync(struct ggml_compute_state * state) {
    // TSAN doesn't support standalone fence yet, we use a dummy read-modify-write instead
    #ifdef GGML_TSAN_ENABLED
    atomic_fetch_add_explicit(&state->threadpool->n_graph, 0, memory_order_seq_cst);
    #else
    atomic_thread_fence(memory_order_seq_cst);
    #endif
    UNUSED(state);
}

static inline bool ggml_graph_compute_poll_for_work(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    // This seems to make 0 ... 100 a decent range for polling level across modern processors.
    // Perhaps, we can adjust it dynamically based on load and things.
    const uint64_t n_rounds = 1024UL * 128 * threadpool->poll;

    for (uint64_t i=0; !ggml_graph_compute_thread_ready(state) && i < n_rounds; i++) {
        // No new work. Keep polling.
        ggml_thread_cpu_relax();
    }

    return state->pending;
}

static inline bool ggml_graph_compute_check_for_work(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    if (ggml_graph_compute_poll_for_work(state)) {
        ggml_graph_compute_thread_sync(state);
        return state->pending;
    }

    ggml_mutex_lock_shared(&threadpool->mutex);
    while (!ggml_graph_compute_thread_ready(state)) {
        // No new work. Wait for the signal.
        GGML_PRINT_DEBUG("thread #%d waiting for work (sleeping)\n", state->ith);
        ggml_cond_wait(&threadpool->cond, &threadpool->mutex);
    }
    ggml_mutex_unlock_shared(&threadpool->mutex);

    return state->pending;
}

static thread_ret_t ggml_graph_compute_secondary_thread(void* data) {
    struct ggml_compute_state * state = (struct ggml_compute_state *) data;
    struct ggml_threadpool * threadpool = state->threadpool;

    ggml_thread_apply_priority(threadpool->prio);
    ggml_thread_apply_affinity_state(state);

    while (true) {
        // Check if we need to sleep
        while (threadpool->pause) {
            GGML_PRINT_DEBUG("thread #%d inside pause loop\n", state->ith);
            ggml_mutex_lock_shared(&threadpool->mutex);
            if (threadpool->pause) {
                ggml_cond_wait(&threadpool->cond, &threadpool->mutex);
            }
            GGML_PRINT_DEBUG("thread #%d resuming after wait\n", state->ith);
            ggml_mutex_unlock_shared(&threadpool->mutex);
        }

        // This needs to be checked for after the cond_wait
        if (threadpool->stop) break;

        // Check if there is new work
        // The main thread is the only one that can dispatch new work

        ggml_graph_compute_check_for_work(state);
        if (state->pending) {
            state->pending = false;
            ggml_graph_compute_thread(state);
        }
    }

    return (thread_ret_t) 0;
}

// Start processing new graph
static void ggml_graph_compute_kickoff(struct ggml_threadpool * threadpool, int n_threads)
{
    // Always take the mutex here because the worker threads are doing hybrid poll/wait

    ggml_mutex_lock(&threadpool->mutex);

    // Update the number of active threads and the graph count
    int n_graph = atomic_load_explicit(&threadpool->n_graph, memory_order_relaxed) >> GGML_THREADPOOL_N_THREADS_BITS;
    n_graph = ((n_graph + 1) << GGML_THREADPOOL_N_THREADS_BITS) | (n_threads & GGML_THREADPOOL_N_THREADS_MASK);

    GGML_PRINT_DEBUG("compute-kickoff: n_threads %d n_graph %d\n", n_threads, n_graph);

    // Indicate the graph is ready to be processed
    // We need the full seq-cst fence here because of the polling threads (used in thread_sync)
    atomic_store_explicit(&threadpool->n_graph, n_graph, memory_order_seq_cst);

    if (threadpool->pause) {
       // Update main thread prio and affinity to match the threadpool settings
       ggml_thread_apply_priority(threadpool->prio);
       ggml_thread_apply_affinity_state(&threadpool->workers[0]);

       // resume does cond broadcast
       ggml_threadpool_resume_locked(threadpool);
    } else {
       ggml_cond_broadcast(&threadpool->cond);
    }

    ggml_mutex_unlock(&threadpool->mutex);
}

#endif // GGML_USE_OPENMP

static struct ggml_threadpool * ggml_threadpool_new_impl(
    struct ggml_threadpool_params * tpp,
               struct ggml_cgraph * cgraph,
                struct ggml_cplan * cplan) {

    struct ggml_threadpool * threadpool =
        ggml_aligned_malloc(sizeof(struct ggml_threadpool));
    {
        threadpool->cgraph           = cgraph;
        threadpool->cplan            = cplan;
        threadpool->n_graph          = 0;
        threadpool->n_barrier        = 0;
        threadpool->n_barrier_passed = 0;
        threadpool->current_chunk    = 0;
        threadpool->stop             = false;
        threadpool->pause            = tpp->paused;
        threadpool->abort            = -1;
        threadpool->workers          = NULL;
        threadpool->n_threads        = tpp->n_threads;
        threadpool->poll             = tpp->poll;
        threadpool->prio             = tpp->prio;
        threadpool->ec               = GGML_STATUS_SUCCESS;
    }

    // Allocate and init workers state
    const size_t workers_size = sizeof(struct ggml_compute_state) * tpp->n_threads;
    struct ggml_compute_state * workers = ggml_aligned_malloc(workers_size);

    memset(workers, 0, workers_size);
    const bool alloc_trace = ggml_trace_is_enabled();
    for (int j = 0; j < tpp->n_threads; j++) {
        workers[j].threadpool = threadpool;
        workers[j].ith        = j;
        if (alloc_trace) {
            workers[j].trace_ops = (struct ggml_trace_op_rec *)calloc(GGML_TRACE_MAX_OPS, sizeof(struct ggml_trace_op_rec));
        }
    }

    threadpool->workers = workers;
    threadpool->has_main_orig_cpuset = ggml_topology_get_thread_cpuset(&threadpool->main_orig_cpuset);

    struct ggml_topology_cpuset user_cs;
    const bool user_mask_valid = ggml_thread_cpumask_is_valid(tpp->cpumask);
    ggml_boolmask_to_cpuset(tpp->cpumask, &user_cs);

    struct ggml_topology_worker_plan topo_plan;
    const struct ggml_topology_snapshot * topo_snap = ggml_topology_get_snapshot();
    const bool have_topo_plan = ggml_topology_compute_plan(
        topo_snap, tpp->n_threads, &user_cs, user_mask_valid, tpp->strict_cpu,
        (int32_t)g_state.numa.numa_strategy, &topo_plan);

    if (have_topo_plan && topo_plan.pin_threads) {
        for (int j = 0; j < tpp->n_threads; j++) {
            workers[j].topo_cpuset       = topo_plan.workers[j].mask;
            workers[j].topo_cpuset_valid = true;
            for (int32_t c = 0; c < GGML_MAX_N_THREADS && c < GGML_TOPO_MAX_PUS; ++c) {
                workers[j].cpumask[c] = ggml_topology_cpuset_isset(&workers[j].topo_cpuset, c);
            }
        }
    } else {
        int32_t cpumask_iter = 0;
        for (int j = 0; j < tpp->n_threads; j++) {
            ggml_thread_cpumask_next(tpp->cpumask, workers[j].cpumask, tpp->strict_cpu, &cpumask_iter);
            if (user_mask_valid) {
                ggml_boolmask_to_cpuset(workers[j].cpumask, &workers[j].topo_cpuset);
                workers[j].topo_cpuset_valid = true;
            }
        }
    }

    // Initialize hierarchical per-NUMA-node barriers and intra-node work-stealing cursors.
    {
        const char * hb_env = getenv("BEEHIVE_HIER_BARRIER");
        const bool hb_off = (hb_env && (hb_env[0] == '0' || hb_env[0] == 'n' || hb_env[0] == 'N'));
        const char * ar_env = getenv("BEEHIVE_NUMA_ACT_REPL");
        const bool ar_on  = (ar_env && (ar_env[0] == '1' || ar_env[0] == 'y' || ar_env[0] == 'Y'));
        const char * cs_env = getenv("BEEHIVE_NUMA_COL_SPLIT");
        const bool cs_on  = (cs_env && (cs_env[0] == '1' || cs_env[0] == 'y' || cs_env[0] == 'Y'));

        threadpool->n_numa_active = 0;
        threadpool->numa_act_repl_enabled = false;
        threadpool->numa_col_split_enabled = false;
        threadpool->col_shards = NULL;
        threadpool->n_col_shards = 0;
        ggml_mutex_init(&threadpool->col_cache_mutex);
        threadpool->col_cache_mutex_init = true;
        for (int ns = 0; ns < GGML_TOPO_MAX_NODES; ++ns) {
            threadpool->numa_node_ids[ns] = -1;
            threadpool->numa_barriers[ns] = NULL;
            threadpool->src1_q_cache_numa[ns] = NULL;
            threadpool->wdata_numa[ns] = NULL;
            threadpool->col_partials[ns] = NULL;
            threadpool->col_embd_tmp[ns] = NULL;
            threadpool->node_worker_count[ns] = 0;
        }
        for (int j = 0; j < GGML_MAX_N_THREADS; ++j) {
            threadpool->numa_steal[j] = NULL;
            threadpool->cmt_helpers[j] = NULL;
            threadpool->worker_node_slot[j] = 0;
            threadpool->worker_local_ith[j] = j;
        }
        threadpool->node_worker_count[0] = tpp->n_threads;
        const uint32_t phys_pages_on = (ggml_topology_phys_layout_flags() & GGML_TOPO_PHYS_PAGES) != 0;
        threadpool->src1_q_cache = phys_pages_on
            ? (uint8_t *)ggml_topology_phys_alloc(
                GGML_SRC1_Q_CACHE_BYTES, 64, -1,
                GGML_TOPO_ALLOC_NOHUGEPAGE | GGML_TOPO_ALLOC_COLORED | GGML_TOPO_ALLOC_INTERLEAVE, 1, NULL)
            : (uint8_t *)ggml_aligned_malloc(GGML_SRC1_Q_CACHE_BYTES);
        if (threadpool->src1_q_cache) {
            memset(threadpool->src1_q_cache, 0, GGML_SRC1_Q_CACHE_BYTES);
            if (!phys_pages_on) {
                ggml_topology_interleave_memory(threadpool->src1_q_cache, GGML_SRC1_Q_CACHE_BYTES);
            }
        }
        threadpool->node_plan = NULL;
        threadpool->node_plan_cap = 0;
        int node_ids[GGML_TOPO_MAX_NODES] = { 0 };
        int node_counts[GGML_TOPO_MAX_NODES] = { 0 };
        int n_active = 0;
        if (have_topo_plan && topo_snap && topo_snap->n_numa_nodes > 1) {
            for (int j = 0; j < tpp->n_threads; ++j) {
                const int nid = topo_plan.workers[j].numa_node_id;
                if (nid < 0) {
                    n_active = 0;
                    break;
                }
                int slot = -1;
                for (int s = 0; s < n_active; ++s) {
                    if (node_ids[s] == nid) { slot = s; break; }
                }
                if (slot < 0 && n_active < GGML_TOPO_MAX_NODES) {
                    slot = n_active++;
                    node_ids[slot] = nid;
                    node_counts[slot] = 0;
                }
                if (slot >= 0) {
                    threadpool->worker_node_slot[j] = slot;
                    threadpool->worker_local_ith[j] = node_counts[slot];
                    node_counts[slot]++;
                }
            }
        }
        if (n_active > 1) {
            threadpool->n_numa_active = n_active;
            for (int s = 0; s < n_active; ++s) {
                threadpool->numa_node_ids[s] = node_ids[s];
                threadpool->node_worker_count[s] = node_counts[s];
                struct ggml_numa_barrier_node * nb = (struct ggml_numa_barrier_node *)ggml_aligned_malloc(sizeof(struct ggml_numa_barrier_node));
                memset(nb, 0, sizeof(*nb));
                nb->n_workers    = node_counts[s];
                nb->numa_node_id = node_ids[s];
                ggml_topology_bind_memory_to_node(nb, sizeof(*nb), node_ids[s]);
                threadpool->numa_barriers[s] = nb;

                if (ar_on || cs_on) {
                    uint8_t * sq = (ggml_topology_phys_layout_flags() & GGML_TOPO_PHYS_PAGES) != 0
                        ? (uint8_t *)ggml_topology_phys_alloc(
                            GGML_SRC1_Q_CACHE_BYTES, 64, node_ids[s],
                            GGML_TOPO_ALLOC_NOHUGEPAGE | GGML_TOPO_ALLOC_COLORED | GGML_TOPO_ALLOC_BIND_NODE,
                            (uint64_t)(s + 2), NULL)
                        : (uint8_t *)ggml_aligned_malloc(GGML_SRC1_Q_CACHE_BYTES);
                    if (sq) {
                        memset(sq, 0, GGML_SRC1_Q_CACHE_BYTES);
                        if ((ggml_topology_phys_layout_flags() & GGML_TOPO_PHYS_PAGES) == 0) {
                            ggml_topology_bind_memory_to_node(sq, GGML_SRC1_Q_CACHE_BYTES, node_ids[s]);
                        }
                        threadpool->src1_q_cache_numa[s] = sq;
                    }
                }
                if (ar_on) {
                    uint8_t * wn = (ggml_topology_phys_layout_flags() & GGML_TOPO_PHYS_PAGES) != 0
                        ? (uint8_t *)ggml_topology_phys_alloc(
                            GGML_NUMA_WDATA_BYTES, 64, node_ids[s],
                            GGML_TOPO_ALLOC_NOHUGEPAGE | GGML_TOPO_ALLOC_COLORED | GGML_TOPO_ALLOC_BIND_NODE,
                            (uint64_t)(s + 10), NULL)
                        : (uint8_t *)ggml_aligned_malloc(GGML_NUMA_WDATA_BYTES);
                    if (wn) {
                        memset(wn, 0, GGML_NUMA_WDATA_BYTES);
                        if ((ggml_topology_phys_layout_flags() & GGML_TOPO_PHYS_PAGES) == 0) {
                            ggml_topology_bind_memory_to_node(wn, GGML_NUMA_WDATA_BYTES, node_ids[s]);
                        }
                        threadpool->wdata_numa[s] = wn;
                    }
                }
            }
            for (int j = 0; j < tpp->n_threads; ++j) {
                struct ggml_numa_steal_slot * st = (struct ggml_numa_steal_slot *)ggml_aligned_malloc(sizeof(struct ggml_numa_steal_slot));
                memset(st, 0, sizeof(*st));
                st->node_slot = threadpool->worker_node_slot[j];
                ggml_topology_bind_memory_to_node(st, sizeof(*st), node_ids[st->node_slot]);
                threadpool->numa_steal[j] = st;
            }
            threadpool->hier_barrier_enabled   = !hb_off;
            threadpool->numa_act_repl_enabled  = ar_on;
            threadpool->numa_col_split_enabled = cs_on;
        } else {
            threadpool->hier_barrier_enabled   = false;
            threadpool->numa_act_repl_enabled  = false;
            threadpool->numa_col_split_enabled = false;
        }

        // Exp F4: Asymmetric CMT sibling integer helpers (outside ggml_barrier()).
        const char * h_env = getenv("BEEHIVE_CMT_HELPERS");
        int hmode = GGML_CMT_HELPER_OFF;
        if (h_env && *h_env && h_env[0] != '0') {
            if (strcmp(h_env, "unpack") == 0) {
                hmode = GGML_CMT_HELPER_UNPACK;
            } else if (strcmp(h_env, "quant") == 0) {
                hmode = GGML_CMT_HELPER_QUANT;
            } else if (strcmp(h_env, "prefetch") == 0 || strcmp(h_env, "1") == 0 || strcmp(h_env, "on") == 0) {
                hmode = GGML_CMT_HELPER_PREFETCH;
            }
        }
        threadpool->cmt_helper_mode = hmode;
        if (hmode != GGML_CMT_HELPER_OFF && tpp->n_threads >= 1) {
            const char * hforce_env = getenv("BEEHIVE_CMT_HELPERS_FORCE");
            const bool hforce = (hforce_env && hforce_env[0] == '1');
            for (int j = 0; j < tpp->n_threads; ++j) {
                const int32_t primary_pu = have_topo_plan ? topo_plan.workers[j].target_pu : -1;
                const int32_t sib_pu = ggml_topology_find_cu_sibling_pu(topo_snap, primary_pu);
                if (sib_pu < 0 && !hforce) {
                    continue;
                }
                struct ggml_cmt_helper_slot * hs = (struct ggml_cmt_helper_slot *)ggml_aligned_malloc(sizeof(struct ggml_cmt_helper_slot));
                if (!hs) continue;
                memset(hs, 0, sizeof(*hs));
                hs->tp          = threadpool;
                hs->primary_ith = j;
                hs->helper_pu   = sib_pu;
                hs->node_slot   = threadpool->worker_node_slot[j];
                if (hmode == GGML_CMT_HELPER_UNPACK) {
                    const size_t ring_bytes = (size_t)GGML_CMT_UNPACK_SLOTS * GGML_CMT_UNPACK_SLOT_BYTES;
                    hs->unpack_ring = (uint8_t *)ggml_aligned_malloc(ring_bytes);
                    if (hs->unpack_ring) {
                        memset(hs->unpack_ring, 0, ring_bytes);
                        if (threadpool->numa_node_ids[hs->node_slot] >= 0) {
                            ggml_topology_bind_memory_to_node(hs->unpack_ring, ring_bytes, threadpool->numa_node_ids[hs->node_slot]);
                        }
                    }
                }
                if (threadpool->numa_node_ids[hs->node_slot] >= 0) {
                    ggml_topology_bind_memory_to_node(hs, sizeof(*hs), threadpool->numa_node_ids[hs->node_slot]);
                }
                ggml_mutex_init(&hs->mutex);
                ggml_cond_init(&hs->cond);
                if (ggml_thread_create(&hs->thrd, NULL, ggml_cmt_helper_thread, hs) == 0) {
                    hs->started = true;
                    threadpool->cmt_helpers[j] = hs;
                } else {
                    ggml_mutex_destroy(&hs->mutex);
                    ggml_cond_destroy(&hs->cond);
                    if (hs->unpack_ring) {
                        ggml_aligned_free(hs->unpack_ring, (size_t)GGML_CMT_UNPACK_SLOTS * GGML_CMT_UNPACK_SLOT_BYTES);
                    }
                    ggml_aligned_free(hs, sizeof(*hs));
                }
            }
        }
    }

#ifndef GGML_USE_OPENMP
    ggml_mutex_init(&threadpool->mutex);
    ggml_cond_init(&threadpool->cond);

    // Spin the threads for all workers, and update CPU placements.
    for (int j = 1; j < tpp->n_threads; j++) {
        int32_t rc = ggml_thread_create(&workers[j].thrd, NULL, ggml_graph_compute_secondary_thread, &workers[j]);
        GGML_ASSERT(rc == 0);
    }

    if (!threadpool->pause) {
        // Update main thread prio and affinity at the start, otherwise we'll do it in resume
        ggml_thread_apply_priority(threadpool->prio);
        ggml_thread_apply_affinity_state(&threadpool->workers[0]);
    }
#endif // GGML_USE_OPENMP

    return threadpool;
}

struct ggml_threadpool * ggml_threadpool_new(struct ggml_threadpool_params * tpp) {
    return ggml_threadpool_new_impl(tpp, NULL, NULL);
}

static inline const struct ggml_tensor * ggml_root_tensor(const struct ggml_tensor * t) {
    while (t && t->view_src) {
        t = t->view_src;
    }
    return t;
}

static inline bool ggml_tensors_may_alias(const struct ggml_tensor * a, const struct ggml_tensor * b) {
    if (!a || !b) {
        return false;
    }
    const struct ggml_tensor * ra = ggml_root_tensor(a);
    const struct ggml_tensor * rb = ggml_root_tensor(b);
    if (ra == rb) {
        return true;
    }
    if (!ra->data || !rb->data) {
        return true;
    }
    const uintptr_t a0 = (uintptr_t)ra->data;
    const uintptr_t b0 = (uintptr_t)rb->data;
    const size_t sa = ggml_nbytes(ra);
    const size_t sb = ggml_nbytes(rb);
    if (sa == 0 || sb == 0) {
        return a0 == b0;
    }
    const uintptr_t a1 = a0 + sa;
    const uintptr_t b1 = b0 + sb;
    return (a0 < b1) && (b0 < a1);
}

static inline bool ggml_fa_kv_type_ok(enum ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_0;
}

static bool ggml_op_uses_shared_wdata(const struct ggml_tensor * node, bool uses_src1_cache) {
    if (!node) return false;
    switch (node->op) {
        case GGML_OP_MUL_MAT:
            if (uses_src1_cache) {
                // Ternary / T-MAC repacked weights (extra != NULL) stage per-call LUTs in shared params->wdata.
                if (node->src[0] && node->src[0]->extra != NULL) {
                    const enum ggml_type t0 = node->src[0]->type;
                    if (t0 == GGML_TYPE_PTQ1_0 || t0 == GGML_TYPE_TQ1_0 ||
                        t0 == GGML_TYPE_Q2_0   || t0 == GGML_TYPE_PQ2_0 || t0 == GGML_TYPE_TQ2_0 ||
                        t0 == GGML_TYPE_Q4_K   || t0 == GGML_TYPE_Q3_K) {
                        return true;
                    }
                }
                return false;
            }
            return node->src[0] && node->src[1] &&
                   node->src[1]->type != ggml_get_type_traits_cpu(node->src[0]->type)->vec_dot_type;
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_SOFT_MAX_BACK:
        case GGML_OP_TOP_K:
        case GGML_OP_OUT_PROD:
        case GGML_OP_COUNT_EQUAL:
        case GGML_OP_FLASH_ATTN_BACK:
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_GATED_DELTA_NET:
        case GGML_OP_LIGHTNING_INDEXER:
        case GGML_OP_CONV_TRANSPOSE_1D:
        case GGML_OP_CONV_2D:
        case GGML_OP_CONV_3D:
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_BACK:
            return true;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return node->ne[0] > 1024;
        case GGML_OP_FLASH_ATTN_EXT: {
            const struct ggml_tensor * q = node->src[0];
            const struct ggml_tensor * k = node->src[1];
            const struct ggml_tensor * v = node->src[2];
            if (!q || !k || !v) return true;
            const bool is_kvarn = (k->op == GGML_OP_PERMUTE && k->src[0] != NULL &&
                                   (k->src[0]->op == GGML_OP_KVARN_VIEW ||
                                    (k->src[0]->op == GGML_OP_RESHAPE && k->src[0]->src[0] != NULL &&
                                     k->src[0]->src[0]->op == GGML_OP_KVARN_VIEW)));
            if (is_kvarn || node->src[5] != NULL || node->src[6] != NULL) {
                return true;
            }
            const bool gqa_ok = (q->ne[2] / k->ne[2]) > 1;
            const bool kv_ok = ggml_fa_kv_type_ok(k->type) && ggml_fa_kv_type_ok(v->type) &&
                               (gqa_ok || ((k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16) && k->type == v->type));
            const bool split_kv = (q->ne[1] == 1 && q->ne[3] == 1) &&
                                  kv_ok && q->type == GGML_TYPE_F32 && k->ne[1] >= 512;
            const bool direct_decode = (q->ne[1] == 1 && q->ne[3] == 1 && !split_kv &&
                                        q->type == GGML_TYPE_F32 && kv_ok);
            return !direct_decode;
        }
        case GGML_OP_SET_ROWS:
            return node->src[0] && node->src[0]->type == GGML_TYPE_F16 && node->type != GGML_TYPE_F16;
        case GGML_OP_CPY:
        case GGML_OP_DUP:
            return ggml_is_quantized(node->type) ||
                   (node->src[0] && node->src[1] &&
                    ((node->src[0]->type == GGML_TYPE_F16 && node->src[1]->type == GGML_TYPE_BF16) ||
                     (node->src[0]->type == GGML_TYPE_BF16 && node->src[1]->type == GGML_TYPE_F16) ||
                     (node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_I32) ||
                     (node->src[0]->type == GGML_TYPE_I32 && node->src[1]->type == GGML_TYPE_F32)));
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
            return node->src[0] && (ggml_is_quantized(node->src[0]->type) ||
                                    node->src[0]->type == GGML_TYPE_F8_E4M3 ||
                                    node->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_ACC:
            return node->src[0] && ggml_is_quantized(node->src[0]->type);
        default:
            return false;
    }
}

static bool ggml_op_uses_shared_chunk(const struct ggml_tensor * node, int nth) {
    if (!node) return false;
    if (node->op == GGML_OP_MUL_MAT) {
        if (ggml_get_op_params_i32(node, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
            return false;
        }
        const struct ggml_tensor * s0 = node->src[0];
        const struct ggml_tensor * s1 = node->src[1];
        if (!s0 || !s1) return true;
        const int64_t nr0 = ggml_nrows(s0);
        const int64_t nr1 = ggml_nrows(s1);
        const bool sharded_2d = (ggml_is_numa() || ggml_topology_numa_shard_enabled()) &&
                                nr0 > nr1 && s1->ne[2] == 1 && s1->ne[3] == 1 && nr0 >= nth * 16;
        return !sharded_2d;
    }
    if (node->op == GGML_OP_MUL_MAT_ID || node->op == GGML_OP_FLASH_ATTN_EXT) {
        return true;
    }
    return false;
}

static bool ggml_op_is_numa_tp_slice(const struct ggml_tensor * node, int nth, bool * out_is_mul_mat) {
    if (out_is_mul_mat) *out_is_mul_mat = false;
    if (!node || nth <= 1) return false;
    switch (node->op) {
        case GGML_OP_MUL_MAT: {
            if (ggml_get_op_params_i32(node, 1) == GGML_HINT_SRC0_IS_HADAMARD) return false;
            const struct ggml_tensor * s0 = node->src[0];
            const struct ggml_tensor * s1 = node->src[1];
            if (!s0 || !s1) return false;
            const int64_t nr0 = ggml_nrows(s0);
            if (s1->ne[1] == 1 && s1->ne[2] == 1 && s1->ne[3] == 1 &&
                nr0 >= nth * 16 && (nr0 % (nth * 8) == 0)) {
                if (out_is_mul_mat) *out_is_mul_mat = true;
                return true;
            }
            return false;
        }
        case GGML_OP_RMS_NORM: {
            const struct ggml_tensor * s0 = node->src[0];
            return s0 && s0->type == GGML_TYPE_F32 &&
                   s0->ne[2] == 1 && s0->ne[3] == 1 &&
                   s0->ne[1] >= nth && (s0->ne[1] % nth == 0);
        }
        case GGML_OP_ROPE: {
            const struct ggml_tensor * s0 = node->src[0];
            return s0 && (s0->type == GGML_TYPE_F32 || s0->type == GGML_TYPE_F16 || s0->type == GGML_TYPE_BF16) &&
                   s0->ne[2] == 1 && s0->ne[3] == 1 &&
                   s0->ne[1] >= nth && (s0->ne[1] % nth == 0);
        }
        case GGML_OP_SET_ROWS: {
            const struct ggml_tensor * s0 = node->src[0];
            const struct ggml_tensor * s1 = node->src[1];
            return s0 && s1 &&
                   s0->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(s0) &&
                   (node->type == GGML_TYPE_F32 || node->type == GGML_TYPE_F16 || node->type == GGML_TYPE_BF16) &&
                   node->nb[0] == ggml_type_size(node->type) &&
                   s0->ne[1] == 1 && s0->ne[2] == 1 && s0->ne[3] == 1 &&
                   s1->ne[0] == 1 && s1->ne[1] == 1 && s1->ne[2] == 1 &&
                   s0->ne[0] >= nth * 16 && (s0->ne[0] % nth == 0);
        }
        case GGML_OP_FLASH_ATTN_EXT: {
            const struct ggml_tensor * q = node->src[0];
            const struct ggml_tensor * k = node->src[1];
            const struct ggml_tensor * v = node->src[2];
            if (!q || !k || !v || node->src[5] != NULL || node->src[6] != NULL) return false;
            const bool gqa_ok = (q->ne[2] / k->ne[2]) > 1;
            const bool kv_ok = ggml_fa_kv_type_ok(k->type) && ggml_fa_kv_type_ok(v->type) &&
                               (gqa_ok || ((k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16) && k->type == v->type));
            const bool k_head_ok = (k->ne[2] >= nth && (k->ne[2] % nth == 0)) ||
                                   (gqa_ok && (k->ne[2] == 2 || k->ne[2] == 4) && (nth % k->ne[2] == 0));
            return q->type == GGML_TYPE_F32 && kv_ok &&
                   q->ne[1] == 1 && q->ne[3] == 1 && k->ne[1] < 512 &&
                   q->ne[2] >= nth && (q->ne[2] % nth == 0) &&
                   k_head_ok;
        }
        case GGML_OP_GATED_DELTA_NET: {
            const struct ggml_tensor * q = node->src[0];
            const struct ggml_tensor * v = node->src[2];
            const struct ggml_tensor * s = node->src[5];
            const struct ggml_tensor * pk = node->src[6];
            // ops.cpp only disables dynamic head-chunk stealing when ggml_is_numa() is true.
            return ggml_is_numa() && q && v && s && pk == NULL &&
                   q->type == GGML_TYPE_F32 && v->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                   v->ne[2] == 1 && v->ne[3] == 1 &&
                   v->ne[1] >= nth && (v->ne[1] % nth == 0);
        }
        case GGML_OP_SSM_CONV: {
            const struct ggml_tensor * s0 = node->src[0];
            const struct ggml_tensor * s1 = node->src[1];
            return s0 && s1 &&
                   s0->type == GGML_TYPE_F32 && s1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                   node->ne[1] == 1 && node->ne[2] == 1 && node->ne[3] == 1 &&
                   s0->ne[1] >= nth * 16 && (s0->ne[1] % nth == 0);
        }
        case GGML_OP_GLU: {
            const struct ggml_tensor * s0 = node->src[0];
            const struct ggml_tensor * s1 = node->src[1];
            const int64_t nr = s0 ? ggml_nrows(s0) : 0;
            const int64_t nc = s1 ? s0->ne[0] : (s0 ? s0->ne[0] / 2 : 0);
            return s0 && s0->type == GGML_TYPE_F32 &&
                   (!s1 || s1->type == GGML_TYPE_F32) &&
                   node->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous_1(s0) && ggml_is_contiguous_1(node) &&
                   (!s1 || ggml_is_contiguous_1(s1)) &&
                   nr == 1 && nc >= nth * 16 && (nc % (nth * 8) == 0);
        }
        case GGML_OP_ADD:
        case GGML_OP_MUL: {
            const struct ggml_tensor * s0 = node->src[0];
            const struct ggml_tensor * s1 = node->src[1];
            return s0 && s1 &&
                   s0->type == GGML_TYPE_F32 && s1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                   s0->ne[1] == 1 && s0->ne[2] == 1 && s0->ne[3] == 1 &&
                   s1->ne[1] == 1 && s1->ne[2] == 1 && s1->ne[3] == 1 &&
                   s0->ne[0] == s1->ne[0] &&
                   ggml_is_contiguous(s0) && ggml_is_contiguous(s1) && ggml_is_contiguous(node) &&
                   s0->ne[0] >= nth * 16 && (s0->ne[0] % (nth * 8) == 0);
        }
        default:
            return false;
    }
}

static bool ggml_op_is_col_split_candidate(
        struct ggml_threadpool * tp,
        const struct ggml_tensor * node,
        bool * out_local_slice_input) {
    if (out_local_slice_input) *out_local_slice_input = false;
    if (!tp || !tp->numa_col_split_enabled || tp->n_numa_active <= 1 || !node ||
        node->op != GGML_OP_MUL_MAT || !node->src[0] || !node->src[1] || node->src[2] != NULL) {
        return false;
    }
    const struct ggml_tensor * s0 = node->src[0];
    const struct ggml_tensor * s1 = node->src[1];
    if (s0->ne[2] != 1 || s0->ne[3] != 1 ||
        s1->ne[1] != 1 || s1->ne[2] != 1 || s1->ne[3] != 1 ||
        !ggml_is_quantized(s0->type) || s1->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32) {
        return false;
    }
    int64_t sparse_n_rows = 0;
    if (ggml_topology_get_sparse_row_mask(node, &sparse_n_rows) != NULL) {
        return false;
    }
    const int n_numa = tp->n_numa_active;
    for (int s = 0; s < n_numa; ++s) {
        if (tp->node_worker_count[s] <= 0) {
            return false;
        }
    }
    if (s0->ne[1] < n_numa * 16 || (s0->ne[1] % 16) != 0 ||
        (size_t)s0->ne[1] * sizeof(float) > GGML_COL_PARTIAL_BYTES) {
        return false;
    }
    const int64_t qk = ggml_blck_size(s0->type);
    if (qk <= 0 || ((s0->ne[0] / qk) % n_numa) != 0 ||
        (ggml_row_size(s0->type, s0->ne[0]) % (size_t)n_numa) != 0) {
        return false;
    }
    const enum ggml_type vdt = ggml_get_type_traits_cpu(s0->type)->vec_dot_type;
    if (ggml_row_size(vdt, s0->ne[0] / n_numa) > GGML_NUMA_WDATA_BYTES) {
        return false;
    }
    const struct ggml_tensor * r1 = ggml_root_tensor(s1);
    if (!r1) return false;
    const bool direct_slice = (r1->op == GGML_OP_GLU || r1->op == GGML_OP_FLASH_ATTN_EXT ||
                               r1->op == GGML_OP_GATED_DELTA_NET || r1->op == GGML_OP_MUL);
    const bool hadamard_in  = (r1->op == GGML_OP_MUL_MAT &&
                               ggml_get_op_params_i32(r1, 1) == GGML_HINT_SRC0_IS_HADAMARD);
    if (!direct_slice && !hadamard_in) {
        return false;
    }
    if (out_local_slice_input) {
        *out_local_slice_input = direct_slice && ggml_threadpool_col_split_worker_grouped(tp, s0);
    }
    return true;
}

static void ggml_graph_compute_plan_barriers(
        struct ggml_threadpool * tp,
        const struct ggml_cgraph * cgraph,
        const struct ggml_cplan * cplan) {
    if (!tp || !cgraph || cgraph->n_nodes <= 0) {
        return;
    }
    const int n = cgraph->n_nodes;
    if (tp->node_plan_cap < n) {
        uint16_t * np = (uint16_t *)realloc(tp->node_plan, (size_t)n * sizeof(uint16_t));
        if (!np) return;
        tp->node_plan = np;
        tp->node_plan_cap = n;
    }
    memset(tp->node_plan, 0, (size_t)n * sizeof(uint16_t));

    const char * tmac_env = getenv("GGML_WUKONG_TMAC");
    const bool tmac_forced = tmac_env && (strcmp(tmac_env, "on") == 0 || strcmp(tmac_env, "1") == 0);
    const char * be_env = getenv("BEEHIVE_BARRIER_ELISION");
    const bool elide_barriers = !tmac_forced && !(be_env && be_env[0] == '0') && !cplan->use_ref;
    const char * sc_env = getenv("BEEHIVE_SRC1_CACHE");
    const bool enable_src1_cache = !tmac_forced && !(sc_env && sc_env[0] == '0') && !cplan->use_ref && tp->src1_q_cache != NULL;
    const char * tp_env = getenv("BEEHIVE_NUMA_TP");
    const bool enable_numa_tp = !(tp_env && tp_env[0] == '0') &&
        elide_barriers && tp->n_numa_active > 1 &&
        cplan->n_threads == tp->n_threads && cplan->n_threads > 1 &&
        ggml_topology_numa_shard_enabled();
    const bool enable_col_split = !tmac_forced && elide_barriers && tp->numa_col_split_enabled &&
        tp->n_numa_active > 1 && cplan->n_threads == tp->n_threads && ggml_topology_numa_shard_enabled();

    // 1. Identify single-row F32 MUL_MAT src1 reuse groups for shared Q8_K/Q8_0 activation cache.
    if (enable_src1_cache) {
        const void * active_src1_data = NULL;
        enum ggml_type active_vec_type = GGML_TYPE_COUNT;
        int64_t active_ne10 = 0;
        int active_store_idx = -1;
        for (int i = 0; i < n; ++i) {
            struct ggml_tensor * node = cgraph->nodes[i];
            if (!node || ggml_op_is_empty(node->op) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                continue;
            }
            if (node->op == GGML_OP_MUL_MAT && node->src[0] && node->src[1]) {
                const struct ggml_tensor * s0 = node->src[0];
                const struct ggml_tensor * s1 = node->src[1];
                const enum ggml_type vdt = ggml_get_type_traits_cpu(s0->type)->vec_dot_type;
                const bool eligible =
                    ggml_is_quantized(s0->type) && ggml_is_quantized(vdt) &&
                    s1->type == GGML_TYPE_F32 && s1->type != vdt &&
                    s1->ne[1] == 1 && s1->ne[2] == 1 && s1->ne[3] == 1 &&
                    ggml_row_size(vdt, s1->ne[0]) <= GGML_SRC1_Q_CACHE_BYTES;

                if (eligible && active_store_idx >= 0 &&
                    s1->data == active_src1_data && vdt == active_vec_type && s1->ne[0] == active_ne10) {
                    tp->node_plan[active_store_idx] |= GGML_NODE_PLAN_SRC1_CACHE_STORE;
                    tp->node_plan[i]                |= GGML_NODE_PLAN_SRC1_CACHE_LOAD;
                } else if (eligible) {
                    // Check if any upcoming node before src1 is written reuses this src1.
                    bool has_reuse = false;
                    for (int j = i + 1; j < n && j < i + 16; ++j) {
                        struct ggml_tensor * nj = cgraph->nodes[j];
                        if (!nj || ggml_op_is_empty(nj->op) || (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
                        if (nj->op == GGML_OP_MUL_MAT && nj->src[0] && nj->src[1]) {
                            const enum ggml_type vdt_j = ggml_get_type_traits_cpu(nj->src[0]->type)->vec_dot_type;
                            if (nj->src[1]->data == s1->data && vdt_j == vdt &&
                                nj->src[1]->ne[0] == s1->ne[0] &&
                                nj->src[1]->ne[1] == 1 && nj->src[1]->ne[2] == 1 && nj->src[1]->ne[3] == 1) {
                                has_reuse = true;
                                break;
                            }
                        }
                        if (ggml_tensors_may_alias(nj, s1)) break;
                    }
                    if (has_reuse) {
                        active_src1_data = s1->data;
                        active_vec_type  = vdt;
                        active_ne10      = s1->ne[0];
                        active_store_idx = i;
                    }
                }
            }
            if (active_store_idx >= 0) {
                const struct ggml_tensor * store_s1 = cgraph->nodes[active_store_idx]->src[1];
                if (ggml_tensors_may_alias(node, store_s1)) {
                    active_store_idx = -1;
                    active_src1_data = NULL;
                }
            }
        }
    }

    // 1b. Identify [CONT(PERMUTE) -> MUL(signs) ->] FWHT-512 -> Q8_0 MUL_MAT chains (BEEHIVE_FUSED_HDMD_Q8=1 default).
#if defined(__SSE2__) || defined(_M_AMD64) || defined(_M_X64)
    const char * hq_env = getenv("BEEHIVE_FUSED_HDMD_Q8");
    const bool enable_hdmd_q8 = enable_src1_cache && !ggml_cpu_disable_fusion && !(hq_env && hq_env[0] == '0');
#else
    const bool enable_hdmd_q8 = false;
#endif
    if (enable_hdmd_q8) {
        for (int i = 0; i < n; ++i) {
            struct ggml_tensor * node = cgraph->nodes[i];
            if (!node || ggml_op_is_empty(node->op) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                continue;
            }
            struct ggml_hdmd_chain_match hm;
            if (!ggml_cpu_match_hadamard_chain(cgraph, i, true, &hm)) {
                continue;
            }
            struct ggml_tensor * fwht_node = cgraph->nodes[hm.fwht_idx];
            if (!hm.post_signs &&
                fwht_node->src[1]->ne[0] == 512 &&
                (fwht_node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                const int64_t total_n = ggml_nelements(fwht_node);
                if (total_n > 0 && (total_n % 512) == 0 && total_n <= 16384 &&
                    ggml_row_size(GGML_TYPE_Q8_0, total_n) <= GGML_SRC1_Q_CACHE_BYTES) {
                    int q8_consumers[8];
                    int n_q8 = 0;
                    bool only_q8_mm = true;
                    for (int j = hm.end_idx + 1; j < n; ++j) {
                        struct ggml_tensor * nj = cgraph->nodes[j];
                        if (!nj || ggml_op_is_empty(nj->op) || (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                            continue;
                        }
                        if (ggml_tensors_may_alias(nj, fwht_node)) {
                            break;
                        }
                        bool reads_fwht = false;
                        for (int s = 0; s < GGML_MAX_SRC; ++s) {
                            if (nj->src[s] && ggml_tensors_may_alias(nj->src[s], fwht_node)) {
                                reads_fwht = true;
                                break;
                            }
                        }
                        if (reads_fwht) {
                            if (nj->op == GGML_OP_MUL_MAT && nj->src[0] && nj->src[1] &&
                                ggml_get_op_params_i32(nj, 1) != GGML_HINT_SRC0_IS_HADAMARD &&
                                nj->src[1]->data == fwht_node->data &&
                                nj->src[1]->type == GGML_TYPE_F32 &&
                                nj->src[1]->ne[0] == total_n &&
                                nj->src[1]->ne[1] == 1 && nj->src[1]->ne[2] == 1 && nj->src[1]->ne[3] == 1 &&
                                ggml_get_type_traits_cpu(nj->src[0]->type)->vec_dot_type == GGML_TYPE_Q8_0 &&
                                n_q8 < 8) {
                                q8_consumers[n_q8++] = j;
                            } else {
                                only_q8_mm = false;
                                break;
                            }
                        }
                    }
                    if (only_q8_mm && n_q8 >= 1) {
                        const bool repl_hdmd = (tp->numa_act_repl_enabled || tp->numa_col_split_enabled) && tp->n_numa_active > 1;
                        const uint16_t ith0_flag = (total_n <= 2048 || repl_hdmd) ? GGML_NODE_PLAN_ITH0_ONLY : 0;
                        tp->node_plan[i]          |= GGML_NODE_PLAN_HDMD_TO_SRC1_CACHE | ith0_flag;
                        tp->node_plan[hm.end_idx] |= GGML_NODE_PLAN_HDMD_TO_SRC1_CACHE | ith0_flag;
                        for (int c = 0; c < n_q8; ++c) {
                            const int cj = q8_consumers[c];
                            tp->node_plan[cj] = (tp->node_plan[cj] & ~GGML_NODE_PLAN_SRC1_CACHE_STORE) | GGML_NODE_PLAN_SRC1_CACHE_LOAD;
                        }
                    }
                }
            }
            i = hm.end_idx;
        }
    }

    if (!elide_barriers) {
        for (int i = 0; i < n; ++i) {
            struct ggml_tensor * node = cgraph->nodes[i];
            if (!node || ggml_op_is_empty(node->op) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
            tp->node_plan[i] |= GGML_NODE_PLAN_NEED_POST_BARRIER;
        }
        return;
    }

    // 2. Track unbarriered nodes since last global barrier (u_nodes) and since last NUMA-local barrier (u_local).
    struct u_rec {
        int  node_idx;
        bool is_slice;
        bool is_mul_mat;
        bool local_synced;
    };
    struct u_rec u_nodes[256];
    int n_u = 0;
    bool u_wdata = false;
    bool u_chunk = false;
    bool u_src1_cache = false;
    int last_exec_idx = -1;

    for (int i = 0; i < n; ++i) {
        struct ggml_tensor * node = cgraph->nodes[i];
        if (!node || ggml_op_is_empty(node->op) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        int end_i = i;
        const struct ggml_tensor * extra_src = NULL;
        const struct ggml_tensor * extra_src2 = NULL;
        bool is_rms_mul_fused = false;
        bool is_hdmd_fused = false;
        if (!ggml_cpu_disable_fusion && !cplan->use_ref && node->op == GGML_OP_RMS_NORM) {
            const enum ggml_op fuse_ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
            if (ggml_can_fuse(cgraph, i, fuse_ops, 2)) {
                struct ggml_tensor * mul_node = cgraph->nodes[i + 1];
                const struct ggml_tensor * mul_w = (mul_node->src[0] == node) ? mul_node->src[1] : mul_node->src[0];
                if (node->src[0]->type == GGML_TYPE_F32 &&
                    mul_node->type     == GGML_TYPE_F32 &&
                    mul_w->type        == GGML_TYPE_F32 &&
                    mul_w->ne[0]       == node->ne[0]   &&
                    mul_w->nb[0]       == sizeof(float)) {
                    end_i = i + 1;
                    extra_src = mul_w;
                    is_rms_mul_fused = true;
                }
            }
        } else if (!ggml_cpu_disable_fusion && !cplan->use_ref) {
            struct ggml_hdmd_chain_match hm;
            const bool is_hdmd_q8 = (tp->node_plan[i] & GGML_NODE_PLAN_HDMD_TO_SRC1_CACHE) != 0;
            if (ggml_cpu_match_hadamard_chain(cgraph, i, is_hdmd_q8, &hm)) {
                end_i = hm.end_idx;
                extra_src = hm.perm_src && hm.perm_src->view_src ? hm.perm_src->view_src : hm.src_in;
                extra_src2 = hm.signs;
                is_hdmd_fused = true;
            }
        }
        const struct ggml_tensor * write_t = cgraph->nodes[end_i];
        bool col_local_slice_in = false;
        const bool op_is_col_split = enable_col_split && ggml_op_is_col_split_candidate(tp, node, &col_local_slice_in) &&
                                     (tp->node_plan[i] & (GGML_NODE_PLAN_SRC1_CACHE_STORE | GGML_NODE_PLAN_SRC1_CACHE_LOAD | GGML_NODE_PLAN_HDMD_TO_SRC1_CACHE)) == 0;
        if (op_is_col_split) {
            tp->node_plan[i] |= GGML_NODE_PLAN_COL_SPLIT;
        }
        const bool op_uses_cache   = (tp->node_plan[i] & (GGML_NODE_PLAN_SRC1_CACHE_STORE | GGML_NODE_PLAN_SRC1_CACHE_LOAD | GGML_NODE_PLAN_HDMD_TO_SRC1_CACHE)) != 0;
        const bool op_writes_cache = (tp->node_plan[i] & (GGML_NODE_PLAN_SRC1_CACHE_STORE | GGML_NODE_PLAN_HDMD_TO_SRC1_CACHE)) != 0;
        const bool op_wdata = (op_is_col_split || is_hdmd_fused) ? false : ggml_op_uses_shared_wdata(write_t, op_uses_cache);
        const bool op_chunk = (op_is_col_split || is_hdmd_fused) ? false : ggml_op_uses_shared_chunk(write_t, cplan->n_threads);

        bool op_is_mul_mat = false;
        // Fused Hadamard chains ([CONT(PERMUTE) ->] MUL(signs) -> FWHT [-> MUL]) process 512-element
        // blocks (or ITH0_ONLY), never 1/nth elementwise slices of the graph node.
        bool op_is_slice = enable_numa_tp && !is_hdmd_fused && ggml_op_is_numa_tp_slice(node, cplan->n_threads, &op_is_mul_mat);
        if (op_is_slice && !op_is_mul_mat) {
            tp->node_plan[i]     |= GGML_NODE_PLAN_NUMA_TP_OP;
            tp->node_plan[end_i] |= GGML_NODE_PLAN_NUMA_TP_OP;
        }
        // Note: a COL_SPLIT MUL_MAT is a local slice consumer only when worker_grouped & directly fed by a slice op.
        const bool op_slice_consumer = (op_is_col_split && col_local_slice_in) || (op_is_slice && !op_is_mul_mat);
        (void)is_rms_mul_fused;

        bool need_global_bar = false;
        bool need_local_bar  = false;
        if (n_u > 0) {
            if (n_u >= 256) need_global_bar = true;
            if (u_wdata && op_wdata) need_global_bar = true;
            if (u_chunk && op_chunk) need_global_bar = true;
            if (u_src1_cache && op_writes_cache) need_global_bar = true;

            for (int u = 0; u < n_u && !need_global_bar; ++u) {
                const struct ggml_tensor * un = cgraph->nodes[u_nodes[u].node_idx];
                bool raw_hit = false;
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (node->src[s] && ggml_tensors_may_alias(node->src[s], un)) {
                        raw_hit = true;
                        break;
                    }
                }
                if (!raw_hit && extra_src && ggml_tensors_may_alias(extra_src, un)) {
                    raw_hit = true;
                }
                if (!raw_hit && extra_src2 && ggml_tensors_may_alias(extra_src2, un)) {
                    raw_hit = true;
                }
                if (raw_hit) {
                    const bool compatible_slice = op_slice_consumer && u_nodes[u].is_slice &&
                        !(node->op == GGML_OP_FLASH_ATTN_EXT && un->op == GGML_OP_SET_ROWS);
                    if (compatible_slice) {
                        if ((u_nodes[u].is_mul_mat || op_is_col_split) && !u_nodes[u].local_synced) {
                            need_local_bar = true;
                        }
                    } else {
                        need_global_bar = true;
                    }
                }
                // WAW / WAR hazards conservatively use global barrier unless exact same-shape slice reuse.
                if (!need_global_bar && ggml_tensors_may_alias(write_t, un)) {
                    const bool same_shape_slice =
                        op_slice_consumer && u_nodes[u].is_slice && !op_is_col_split &&
                        write_t->data && un->data &&
                        write_t->data == un->data &&
                        ggml_nbytes(write_t) == ggml_nbytes(un);
                    if (same_shape_slice) {
                        if (u_nodes[u].is_mul_mat && !u_nodes[u].local_synced) {
                            need_local_bar = true;
                        }
                    } else {
                        need_global_bar = true;
                    }
                }
                if (!need_global_bar) {
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        if (un->src[s] && ggml_tensors_may_alias(write_t, un->src[s])) {
                            const bool same_shape_slice =
                                op_slice_consumer && u_nodes[u].is_slice && !op_is_col_split &&
                                write_t->data && un->src[s]->data &&
                                write_t->data == un->src[s]->data &&
                                ggml_nbytes(write_t) == ggml_nbytes(un->src[s]);
                            if (!same_shape_slice) {
                                need_global_bar = true;
                                break;
                            }
                        }
                    }
                }
            }
        }

        if (need_global_bar && last_exec_idx >= 0) {
            tp->node_plan[last_exec_idx] |= GGML_NODE_PLAN_NEED_POST_BARRIER;
            n_u = 0;
            u_wdata = false;
            u_chunk = false;
            u_src1_cache = false;
        } else if (need_local_bar && last_exec_idx >= 0) {
            tp->node_plan[last_exec_idx] |= GGML_NODE_PLAN_NUMA_POST_BARRIER;
            for (int u = 0; u < n_u; ++u) {
                u_nodes[u].local_synced = true;
            }
        }

        u_nodes[n_u++] = (struct u_rec){ end_i, op_is_slice, op_is_mul_mat || op_is_col_split, false };
        u_wdata      |= op_wdata;
        u_chunk      |= op_chunk;
        u_src1_cache |= op_uses_cache;
        last_exec_idx = end_i;
        i = end_i;
    }

    // 3. Coalesce [ADD -> RMS_NORM(+MUL) -> SRC1_CACHE_STORE] into 1 global barrier (Q8_K or Q8_0),
    //    and in COL_SPLIT mode pair [COL_SPLIT -> ADD(COL_REDUCE) -> RMS_NORM(COL_LOCAL_PREFILL)] into 1 global barrier!
    if (enable_src1_cache && elide_barriers) {
        int prev_exec = -1;
        int prev_prev_exec = -1;
        for (int i = 0; i < n; ++i) {
            struct ggml_tensor * node = cgraph->nodes[i];
            if (!node || ggml_op_is_empty(node->op) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
            int end_i = i;
            if (!ggml_cpu_disable_fusion && node->op == GGML_OP_RMS_NORM) {
                const enum ggml_op fuse_ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
                if (ggml_can_fuse(cgraph, i, fuse_ops, 2)) {
                    struct ggml_tensor * mul_node = cgraph->nodes[i + 1];
                    const struct ggml_tensor * mul_w = (mul_node->src[0] == node) ? mul_node->src[1] : mul_node->src[0];
                    if (node->src[0]->type == GGML_TYPE_F32 && mul_node->type == GGML_TYPE_F32 &&
                        mul_w->type == GGML_TYPE_F32 && mul_w->ne[0] == node->ne[0] && mul_w->nb[0] == sizeof(float)) {
                        end_i = i + 1;
                    }
                }
            }
            struct ggml_tensor * write_t = cgraph->nodes[end_i];

            if (node->op == GGML_OP_RMS_NORM &&
                write_t->type == GGML_TYPE_F32 &&
                write_t->ne[1] == 1 && write_t->ne[2] == 1 && write_t->ne[3] == 1 &&
                ggml_is_contiguous(write_t) &&
                (tp->node_plan[end_i] & GGML_NODE_PLAN_NEED_POST_BARRIER)) {
                // Find next executable node; if it is SRC1_CACHE_STORE reading write_t with Q8_K or Q8_0, prefill here.
                int nxt = -1;
                for (int j = end_i + 1; j < n; ++j) {
                    struct ggml_tensor * nj = cgraph->nodes[j];
                    if (!nj || ggml_op_is_empty(nj->op) || (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
                    nxt = j;
                    break;
                }
                const enum ggml_type nxt_vdt = (nxt >= 0 && cgraph->nodes[nxt]->src[0])
                    ? ggml_get_type_traits_cpu(cgraph->nodes[nxt]->src[0]->type)->vec_dot_type
                    : GGML_TYPE_COUNT;
                if (nxt >= 0 && (tp->node_plan[nxt] & GGML_NODE_PLAN_SRC1_CACHE_STORE) &&
                    cgraph->nodes[nxt]->src[1] == write_t &&
                    (nxt_vdt == GGML_TYPE_Q8_K || nxt_vdt == GGML_TYPE_Q8_0) &&
                    ggml_row_size(nxt_vdt, write_t->ne[0]) <= GGML_SRC1_Q_CACHE_BYTES) {
                    tp->node_plan[end_i] |= GGML_NODE_PLAN_PREFILL_SRC1_CACHE;
                    if (nxt_vdt == GGML_TYPE_Q8_0) {
                        tp->node_plan[end_i] |= GGML_NODE_PLAN_PREFILL_SRC1_Q8_0;
                    }
                    tp->node_plan[nxt] = (tp->node_plan[nxt] & ~GGML_NODE_PLAN_SRC1_CACHE_STORE) | GGML_NODE_PLAN_SRC1_CACHE_LOAD;

                    // If prev_exec is a small 1-row ADD immediately feeding this norm and prev_prev_exec had a global barrier:
                    if (prev_exec >= 0 && prev_prev_exec >= 0 &&
                        cgraph->nodes[prev_exec]->op == GGML_OP_ADD &&
                        cgraph->nodes[prev_exec] == node->src[0] &&
                        cgraph->nodes[prev_exec]->ne[1] == 1 && cgraph->nodes[prev_exec]->ne[2] == 1 && cgraph->nodes[prev_exec]->ne[3] == 1 &&
                        cgraph->nodes[prev_exec]->ne[0] <= 8192 &&
                        (tp->node_plan[prev_exec] & GGML_NODE_PLAN_NEED_POST_BARRIER)) {
                        const struct ggml_tensor * add_n = cgraph->nodes[prev_exec];
                        const struct ggml_tensor * p2_n  = cgraph->nodes[prev_prev_exec];
                        const bool p2_col_split = (tp->node_plan[prev_prev_exec] & GGML_NODE_PLAN_COL_SPLIT) != 0 &&
                            ((add_n->src[0] == p2_n && add_n->src[1] != p2_n) ||
                             (add_n->src[1] == p2_n && add_n->src[0] != p2_n)) &&
                            add_n->src[0]->type == GGML_TYPE_F32 && add_n->src[1]->type == GGML_TYPE_F32 &&
                            add_n->type == GGML_TYPE_F32 &&
                            ggml_is_contiguous(add_n->src[0]) && ggml_is_contiguous(add_n->src[1]) && ggml_is_contiguous(add_n);

                        if (p2_col_split) {
                            tp->node_plan[prev_prev_exec] = (tp->node_plan[prev_prev_exec] & ~GGML_NODE_PLAN_NUMA_POST_BARRIER) |
                                                            GGML_NODE_PLAN_NEED_POST_BARRIER | GGML_NODE_PLAN_COL_DEFER_REDUCE;
                            tp->node_plan[prev_exec]      = (tp->node_plan[prev_exec] & ~(GGML_NODE_PLAN_NEED_POST_BARRIER | GGML_NODE_PLAN_NUMA_POST_BARRIER | GGML_NODE_PLAN_NUMA_TP_OP | GGML_NODE_PLAN_ITH0_ONLY)) |
                                                            GGML_NODE_PLAN_COL_REDUCE;

                            // Verify all consumers of write_t before overwrite use SRC1_CACHE_LOAD (so local norm + local barrier is 100% safe).
                            bool all_cached = (tp->numa_act_repl_enabled || tp->numa_col_split_enabled) &&
                                              tp->src1_q_cache_numa[0] != NULL &&
                                              (write_t->ne[0] <= (int64_t)(GGML_COL_PARTIAL_BYTES / 2 / sizeof(float)));
                            for (int j = end_i + 1; j < n && all_cached; ++j) {
                                struct ggml_tensor * nj = cgraph->nodes[j];
                                if (!nj || ggml_op_is_empty(nj->op) || (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
                                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                                    if (nj->src[s] && ggml_tensors_may_alias(nj->src[s], write_t)) {
                                        if (!(nj->op == GGML_OP_MUL_MAT && s == 1 && (tp->node_plan[j] & GGML_NODE_PLAN_SRC1_CACHE_LOAD))) {
                                            all_cached = false;
                                        }
                                        break;
                                    }
                                }
                                if (ggml_tensors_may_alias(nj, write_t)) break;
                            }
                            if (all_cached) {
                                tp->node_plan[i]     |= GGML_NODE_PLAN_COL_LOCAL_PREFILL;
                                tp->node_plan[end_i]  = (tp->node_plan[end_i] & ~GGML_NODE_PLAN_NEED_POST_BARRIER) | GGML_NODE_PLAN_NUMA_POST_BARRIER;
                            }
                        } else {
                            // Ensure prev_prev_exec (e.g. O_proj / ffn_down) runs a global barrier, then ith=0 runs ADD+Norm+Q8!
                            tp->node_plan[prev_prev_exec] = (tp->node_plan[prev_prev_exec] & ~GGML_NODE_PLAN_NUMA_POST_BARRIER) | GGML_NODE_PLAN_NEED_POST_BARRIER;
                            tp->node_plan[prev_exec]      = (tp->node_plan[prev_exec] & ~(GGML_NODE_PLAN_NEED_POST_BARRIER | GGML_NODE_PLAN_NUMA_TP_OP)) | GGML_NODE_PLAN_ITH0_ONLY;
                        }
                    }
                } else if (nxt >= 0 && (tp->node_plan[nxt] & GGML_NODE_PLAN_HDMD_TO_SRC1_CACHE) &&
                           write_t->ne[0] <= 4096) {
                    struct ggml_hdmd_chain_match hm;
                    if (ggml_cpu_match_hadamard_chain(cgraph, nxt, true, &hm) &&
                        ggml_cpu_strip_reshape(hm.src_in) == write_t) {
                        // Ensure no unbarriered src1_q_cache reader precedes end_i before skipping the barrier.
                        bool cache_busy = false;
                        for (int b = end_i - 1; b >= 0; --b) {
                            const struct ggml_tensor * nb = cgraph->nodes[b];
                            if (!nb || ggml_op_is_empty(nb->op) || (nb->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
                            if (tp->node_plan[b] & GGML_NODE_PLAN_NEED_POST_BARRIER) break;
                            if (tp->node_plan[b] & (GGML_NODE_PLAN_SRC1_CACHE_LOAD | GGML_NODE_PLAN_SRC1_CACHE_STORE | GGML_NODE_PLAN_HDMD_TO_SRC1_CACHE)) {
                                cache_busy = true;
                                break;
                            }
                        }
                        if (!cache_busy) {
                            tp->node_plan[end_i]      &= ~(GGML_NODE_PLAN_NEED_POST_BARRIER | GGML_NODE_PLAN_NUMA_POST_BARRIER);
                            tp->node_plan[nxt]        |= GGML_NODE_PLAN_ITH0_ONLY;
                            tp->node_plan[hm.end_idx] |= GGML_NODE_PLAN_ITH0_ONLY;

                            if (prev_exec >= 0 && prev_prev_exec >= 0 &&
                                cgraph->nodes[prev_exec]->op == GGML_OP_ADD &&
                                cgraph->nodes[prev_exec] == node->src[0] &&
                                cgraph->nodes[prev_exec]->ne[1] == 1 && cgraph->nodes[prev_exec]->ne[2] == 1 && cgraph->nodes[prev_exec]->ne[3] == 1 &&
                                cgraph->nodes[prev_exec]->ne[0] <= 8192 &&
                                (tp->node_plan[prev_exec] & GGML_NODE_PLAN_NEED_POST_BARRIER)) {
                                tp->node_plan[prev_prev_exec] = (tp->node_plan[prev_prev_exec] & ~GGML_NODE_PLAN_NUMA_POST_BARRIER) | GGML_NODE_PLAN_NEED_POST_BARRIER;
                                tp->node_plan[prev_exec]      = (tp->node_plan[prev_exec] & ~(GGML_NODE_PLAN_NEED_POST_BARRIER | GGML_NODE_PLAN_NUMA_TP_OP)) | GGML_NODE_PLAN_ITH0_ONLY;
                            }
                        }
                    }
                }
            }
            prev_prev_exec = prev_exec;
            prev_exec = end_i;
            i = end_i;
        }
    }

    const char * tn_env = getenv("BEEHIVE_TRACE_NODES");
    if (tn_env && tn_env[0] == '1' && n >= 100) {
        static int printed = 0;
        if (printed < 2) {
            printed++;
            fprintf(stderr, "=== GRAPH %d (n=%d) ===\n", printed, n);
            const int lim = n < 45 ? n : 45;
            for (int k = 0; k < lim; ++k) {
                const struct ggml_tensor * nd = cgraph->nodes[k];
                fprintf(stderr, "NODE[%2d] %-16s ne=(%4lld,%4lld,%2lld) src0=%-16s src1=%-16s plan=0x%04x\n",
                    k, ggml_op_name(nd->op),
                    (long long)nd->ne[0], (long long)nd->ne[1], (long long)nd->ne[2],
                    nd->src[0] ? nd->src[0]->name : "-",
                    nd->src[1] ? nd->src[1]->name : "-",
                    (unsigned)tp->node_plan[k]);
            }
        }
    }
}

enum ggml_status ggml_graph_compute(struct ggml_cgraph * cgraph, struct ggml_cplan * cplan) {
    ggml_cpu_init();

    GGML_ASSERT(cplan);
    GGML_ASSERT(cplan->n_threads > 0);
    GGML_ASSERT(cplan->work_size == 0 || cplan->work_data != NULL);

    int n_threads                               = cplan->n_threads;
    struct ggml_threadpool * threadpool = cplan->threadpool;

    bool disposable_threadpool = false;

    if (threadpool == NULL) {
        //GGML_PRINT_DEBUG("Threadpool is not specified. Will create a disposable threadpool : n_threads %d\n", n_threads);
        disposable_threadpool = true;

        struct ggml_threadpool_params ttp = ggml_threadpool_params_default(n_threads);
        threadpool = ggml_threadpool_new_impl(&ttp, cgraph, cplan);
    } else {
        // Reset some of the parameters that need resetting
        // No worker threads should be accessing the parameters below at this stage
        threadpool->cgraph           = cgraph;
        threadpool->cplan            = cplan;
        threadpool->current_chunk    = 0;
        threadpool->abort            = -1;
        threadpool->ec               = GGML_STATUS_SUCCESS;
    }

    for (int j = 0; j < threadpool->n_threads; ++j) {
        if (threadpool->numa_steal[j]) {
            for (int s = 0; s < GGML_NUMA_STEAL_SLOTS; ++s) {
                atomic_store_explicit(&threadpool->numa_steal[j]->cursor[s], 0, memory_order_relaxed);
                atomic_store_explicit(&threadpool->numa_steal[j]->limit[s], 0, memory_order_relaxed);
            }
        }
    }

    ggml_graph_compute_plan_barriers(threadpool, cgraph, cplan);

    if (threadpool->cmt_helper_mode != GGML_CMT_HELPER_OFF) {
        for (int j = 0; j < n_threads; ++j) {
            struct ggml_cmt_helper_slot * hs = threadpool->cmt_helpers[j];
            if (hs && hs->started) {
                ggml_mutex_lock(&hs->mutex);
                atomic_store_explicit(&hs->active, true, memory_order_release);
                ggml_cond_broadcast(&hs->cond);
                ggml_mutex_unlock(&hs->mutex);
            }
        }
    }

#ifdef GGML_USE_OPENMP
    if (n_threads > 1) {
        #pragma omp parallel num_threads(n_threads)
        {
            #pragma omp single
            {
                // update the number of threads from the actual number of threads that we got from OpenMP
                n_threads = omp_get_num_threads();
                atomic_store_explicit(&threadpool->n_graph, n_threads, memory_order_relaxed);
            }

            // Apply thread CPU mask and priority
            int ith = omp_get_thread_num();

            ggml_thread_apply_priority(threadpool->prio);
            ggml_thread_apply_affinity_state(&threadpool->workers[ith]);
            ggml_graph_compute_thread(&threadpool->workers[ith]);
        }
    } else {
        atomic_store_explicit(&threadpool->n_graph, 1, memory_order_relaxed);
        ggml_thread_apply_affinity_state(&threadpool->workers[0]);
        ggml_graph_compute_thread(&threadpool->workers[0]);
    }
#else
    if (n_threads > threadpool->n_threads) {
        GGML_LOG_WARN("cplan requested more threads (%d) than available (%d)\n", n_threads, threadpool->n_threads);
        n_threads = threadpool->n_threads;
    }

    // Kick all threads to start the new graph
    ggml_graph_compute_kickoff(threadpool, n_threads);

    // This is a work thread too
    ggml_thread_apply_affinity_state(&threadpool->workers[0]);
    ggml_graph_compute_thread(&threadpool->workers[0]);
#endif

    if (threadpool->cmt_helper_mode != GGML_CMT_HELPER_OFF) {
        for (int j = 0; j < n_threads; ++j) {
            struct ggml_cmt_helper_slot * hs = threadpool->cmt_helpers[j];
            if (hs && hs->started) {
                atomic_fetch_add_explicit(&hs->cancel_seq, 1, memory_order_acq_rel);
                atomic_store_explicit(&hs->active, false, memory_order_release);
            }
        }
    }

    if (ggml_trace_is_enabled() && threadpool->workers[0].trace_ops != NULL && cgraph->n_nodes >= 100) {
        const int nth_used = atomic_load_explicit(&threadpool->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK;
        const int n_ops = threadpool->workers[0].trace_count;
        uint64_t g_start = threadpool->workers[0].trace_graph_start;
        uint64_t g_end   = threadpool->workers[0].trace_graph_end;
        double sum_cpu_ms = 0.0, max_wait_ms = 0.0;
        long sum_vcsw = 0, sum_ivcsw = 0;
        for (int j = 0; j < nth_used; ++j) {
            if (threadpool->workers[j].trace_graph_start && threadpool->workers[j].trace_graph_start < g_start) {
                g_start = threadpool->workers[j].trace_graph_start;
            }
            if (threadpool->workers[j].trace_graph_end > g_end) {
                g_end = threadpool->workers[j].trace_graph_end;
            }
            sum_cpu_ms += (double)threadpool->workers[j].trace_cpu_ns * 1e-6;
            const double wms = (double)threadpool->workers[j].trace_sched_wait_ns * 1e-6;
            if (wms > max_wait_ms) max_wait_ms = wms;
            sum_vcsw  += threadpool->workers[j].trace_nvcsw;
            sum_ivcsw += threadpool->workers[j].trace_nivcsw;
        }
        double mm_q4k_ms = 0, mm_q6k_layer_ms = 0, mm_q6k_lmhead_ms = 0, mm_attn_ms = 0, mm_other_ms = 0;
        double attn_ms = 0, norm_rope_act_ms = 0, cpy_view_ms = 0;
        double barrier_sync_ms = 0, imbalance_ms = 0;
        int n_mm_q4k = 0, n_mm_q6k_l = 0, n_mm_q6k_h = 0, n_mm_attn = 0, n_barriers = 0, n_local_barriers = 0;
        bool is_decode_like = true;
        const bool trace_ops_detail = getenv("BEEHIVE_TRACE_OPS") != NULL;
        double op_crit_ms[GGML_OP_COUNT] = {0};
        int    op_crit_cnt[GGML_OP_COUNT] = {0};

        for (int idx = 0; idx < n_ops; ++idx) {
            uint64_t s_min = threadpool->workers[0].trace_ops[idx].t_start;
            uint64_t op_max = threadpool->workers[0].trace_ops[idx].t_op_end;
            uint64_t bar_max = threadpool->workers[0].trace_ops[idx].t_bar_end;
            uint64_t w_min = UINT64_MAX, w_max = 0;
            for (int j = 0; j < nth_used; ++j) {
                if (idx >= threadpool->workers[j].trace_count) continue;
                const struct ggml_trace_op_rec * r = &threadpool->workers[j].trace_ops[idx];
                if (r->t_start < s_min) s_min = r->t_start;
                if (r->t_op_end > op_max) op_max = r->t_op_end;
                if (r->t_bar_end > bar_max) bar_max = r->t_bar_end;
                const uint64_t dur = (r->t_op_end > r->t_start) ? (r->t_op_end - r->t_start) : 0;
                if (dur < w_min) w_min = dur;
                if (dur > w_max) w_max = dur;
            }
            const double crit_ms = (double)(op_max - s_min) * 1e-6;
            const double bar_ms  = (bar_max > op_max) ? (double)(bar_max - op_max) * 1e-6 : 0.0;
            if (w_max > w_min && w_min != UINT64_MAX) {
                imbalance_ms += (double)(w_max - w_min) * 1e-6;
            }
            const struct ggml_trace_op_rec * r0 = &threadpool->workers[0].trace_ops[idx];
            if (trace_ops_detail && r0->op < GGML_OP_COUNT) {
                op_crit_ms[r0->op] += crit_ms;
                op_crit_cnt[r0->op]++;
            }
            if (r0->bar_kind == 1) {
                n_barriers++;
                barrier_sync_ms += bar_ms;
            } else if (r0->bar_kind == 2) {
                n_local_barriers++;
                barrier_sync_ms += bar_ms;
            }
            if (r0->op == GGML_OP_MUL_MAT) {
                if (r0->src1_nr1 > 1 && r0->src0_nr0 > 64) {
                    is_decode_like = false;
                }
                if (r0->src0_type == GGML_TYPE_Q4_K) {
                    mm_q4k_ms += crit_ms; n_mm_q4k++;
                } else if (r0->src0_type == GGML_TYPE_Q6_K) {
                    if (r0->src0_nr0 >= 32000) { mm_q6k_lmhead_ms += crit_ms; n_mm_q6k_h++; }
                    else                       { mm_q6k_layer_ms  += crit_ms; n_mm_q6k_l++; }
                } else if (r0->src0_type == GGML_TYPE_F16 || r0->src0_type == GGML_TYPE_F32) {
                    mm_attn_ms += crit_ms; n_mm_attn++;
                } else {
                    mm_other_ms += crit_ms;
                }
            } else if (r0->op == GGML_OP_FLASH_ATTN_EXT || r0->op == GGML_OP_SOFT_MAX) {
                attn_ms += crit_ms;
            } else if (r0->op == GGML_OP_RMS_NORM || r0->op == GGML_OP_NORM || r0->op == GGML_OP_ROPE ||
                       r0->op == GGML_OP_ADD || r0->op == GGML_OP_MUL || r0->op == GGML_OP_UNARY ||
                       r0->op == GGML_OP_GLU) {
                norm_rope_act_ms += crit_ms;
            } else {
                cpy_view_ms += crit_ms;
            }
        }
        const double wall_ms = (double)(g_end - g_start) * 1e-6;
        const double accounted = mm_q4k_ms + mm_q6k_layer_ms + mm_q6k_lmhead_ms + mm_attn_ms + mm_other_ms +
                                 attn_ms + norm_rope_act_ms + cpy_view_ms + barrier_sync_ms;
        fprintf(stderr,
            "TRACE[%s nth=%d nodes=%d ops=%d]: wall=%.2fms | Q4_K(%d)=%.2fms | Q6_K_layer(%d)=%.2fms | Q6_K_lmhead(%d)=%.2fms | "
            "AttnMM(%d)=%.2fms | OtherMM=%.2fms | FA/SM=%.2fms | Norm/RoPE/Act=%.2fms | Cpy/Misc=%.2fms | "
            "BarrierPost(%d+loc%d)=%.2fms | ImbalSum=%.2fms | Unacct=%.2fms | AvgCpu=%.2fms SchedWaitMax=%.2fms vcw=%ld ivcw=%ld\n",
            is_decode_like ? "DEC" : "PP ", nth_used, cgraph->n_nodes, n_ops, wall_ms,
            n_mm_q4k, mm_q4k_ms, n_mm_q6k_l, mm_q6k_layer_ms, n_mm_q6k_h, mm_q6k_lmhead_ms,
            n_mm_attn, mm_attn_ms, mm_other_ms, attn_ms, norm_rope_act_ms, cpy_view_ms,
            n_barriers, n_local_barriers, barrier_sync_ms, imbalance_ms, wall_ms - accounted,
            sum_cpu_ms / (double)nth_used, max_wait_ms, sum_vcsw, sum_ivcsw);
        if (trace_ops_detail) {
            for (int opi = 0; opi < GGML_OP_COUNT; ++opi) {
                if (op_crit_cnt[opi] > 0 && op_crit_ms[opi] >= 0.5) {
                    fprintf(stderr, "  OP %-20s cnt=%4d crit=%.2fms\n", ggml_op_name((enum ggml_op)opi), op_crit_cnt[opi], op_crit_ms[opi]);
                }
            }
        }
    }

    // Restore caller's original affinity without clobbering external CPU restrictions
    if (threadpool->has_main_orig_cpuset) {
        ggml_topology_bind_thread_cpuset(&threadpool->main_orig_cpuset);
    } else {
        clear_numa_thread_affinity();
    }

    enum ggml_status ret = threadpool->ec;

    if (disposable_threadpool) {
        ggml_threadpool_free(threadpool);
    }

    return ret;
}

enum ggml_status ggml_graph_compute_with_ctx(struct ggml_context * ctx, struct ggml_cgraph * cgraph, int n_threads) {
    struct ggml_cplan cplan = ggml_graph_plan(cgraph, n_threads, NULL);

    cplan.work_data = (uint8_t *)ggml_new_buffer(ctx, cplan.work_size);

    return ggml_graph_compute(cgraph, &cplan);
}

void ggml_cpu_fp32_to_fp32(const float * x, float * y, int64_t n) {
    memcpy(y, x, n * sizeof(float));
}

void ggml_cpu_fp32_to_fp16(const float * x, ggml_fp16_t * y, int64_t n) {
    int64_t i = 0;
#if defined(__F16C__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        __m512 x_vec = _mm512_loadu_ps(x + i);
        __m256i y_vec = _mm512_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm256_storeu_si256((__m256i *)(y + i), y_vec);
    }
#endif
    for (; i + 7 < n; i += 8) {
        __m256 x_vec = _mm256_loadu_ps(x + i);
        __m128i y_vec = _mm256_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(y + i), y_vec);
    }
    for (; i + 3 < n; i += 4) {
        __m128 x_vec = _mm_loadu_ps(x + i);
        __m128i y_vec = _mm_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm_storel_epi64((__m128i *)(y + i), y_vec);
    }
#elif defined(__riscv_zvfh)
    for (int vl; i < n; i += vl) {
        vl = __riscv_vsetvl_e32m2(n - i);
        vfloat32m2_t vx = __riscv_vle32_v_f32m2(&x[i], vl);
        vfloat16m1_t vy = __riscv_vfncvt_f_f_w_f16m1(vx, vl);
        __riscv_vse16_v_f16m1((_Float16 *)&y[i], vy, vl);
    }
#elif defined(__VXE__) || defined(__VXE2__)
    for (; i + 7 < n; i += 8) {
        const uint32x4_t v_yl = __lzs_f32cx4_to_f16(vec_xl(0, x + i + 0));
        const uint32x4_t v_yh = __lzs_f32cx4_to_f16(vec_xl(0, x + i + 4));
        vec_xst(vec_pack(v_yl, v_yh), 0, (uint16_t *)(y + i));
    }
#endif
    for (; i < n; ++i) {
        y[i] = GGML_CPU_FP32_TO_FP16(x[i]);
    }
}

void ggml_cpu_fp16_to_fp32(const ggml_fp16_t * x, float * y, int64_t n) {
    int64_t i = 0;
#if defined(__F16C__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        __m256i x_vec = _mm256_loadu_si256((const __m256i *)(x + i));
        __m512 y_vec = _mm512_cvtph_ps(x_vec);
        _mm512_storeu_ps(y + i, y_vec);
    }
#endif
    for (; i + 7 < n; i += 8) {
        __m128i x_vec = _mm_loadu_si128((const __m128i *)(x + i));
        __m256 y_vec = _mm256_cvtph_ps(x_vec);
        _mm256_storeu_ps(y + i, y_vec);
    }
    for (; i + 3 < n; i += 4) {
        __m128i x_vec = _mm_loadl_epi64((const __m128i *)(x + i));
        __m128 y_vec = _mm_cvtph_ps(x_vec);
        _mm_storeu_ps(y + i, y_vec);
    }

#elif defined(__riscv_v_intrinsic) && defined(__riscv_zvfhmin)
    // calculate step size
    const int epr = __riscv_vsetvlmax_e16m2();
    const int step = epr * 2;
    const int np = (n & ~(step - 1));

    // unroll by 2
    for (; i < np; i += step) {
        vfloat16m2_t ax0 = __riscv_vle16_v_f16m2((const _Float16*)x + i, epr);
        vfloat32m4_t ay0 = __riscv_vfwcvt_f_f_v_f32m4(ax0, epr);
        __riscv_vse32_v_f32m4(y + i, ay0, epr);

        vfloat16m2_t ax1 = __riscv_vle16_v_f16m2((const _Float16*)x + i + epr, epr);
        vfloat32m4_t ay1 = __riscv_vfwcvt_f_f_v_f32m4(ax1, epr);
        __riscv_vse32_v_f32m4(y + i + epr, ay1, epr);
    }

    // leftovers
    int vl;
    for (i = np; i < n; i += vl) {
        vl = __riscv_vsetvl_e16m2(n - i);
        vfloat16m2_t ax0 = __riscv_vle16_v_f16m2((const _Float16*)x + i, vl);
        vfloat32m4_t ay0 = __riscv_vfwcvt_f_f_v_f32m4(ax0, vl);
        __riscv_vse32_v_f32m4(y + i, ay0, vl);
    }

#endif

    for (; i < n; ++i) {
        y[i] = GGML_CPU_FP16_TO_FP32(x[i]);
    }
}

void ggml_cpu_fp32_to_bf16(const float * x, ggml_bf16_t * y, int64_t n) {
    int64_t i = 0;
    for (; i < n; ++i) {
        y[i] = GGML_FP32_TO_BF16(x[i]);
    }
}

void ggml_cpu_fp32_to_i32(const float * x, int32_t * y, int64_t n) {
    int64_t i = 0;
    for (; i < n; ++i) {
        y[i] = x[i];
    }
}

void ggml_cpu_bf16_to_fp32(const ggml_bf16_t * x, float * y, int64_t n) {
    int64_t i = 0;
#if defined(__AVX2__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        _mm512_storeu_ps(y + i,
                        _mm512_castsi512_ps(
                            _mm512_slli_epi32(
                                _mm512_cvtepu16_epi32(
                                    _mm256_loadu_si256(
                                        (const __m256i *)(x + i))),
                                16)));
    }
#endif
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(y + i,
                        _mm256_castsi256_ps(
                            _mm256_slli_epi32(
                                _mm256_cvtepu16_epi32(
                                    _mm_loadu_si128(
                                        (const __m128i *)(x + i))),
                                16)));
    }
#elif defined(__riscv_v_intrinsic) && defined(__riscv_zvfbfmin)
    // calculate step size
    const int epr = __riscv_vsetvlmax_e16m2();
    const int step = epr * 2;
    const int np = (n & ~(step - 1));

    // unroll by 2
    for (; i < np; i += step) {
        vbfloat16m2_t ax0 = __riscv_vle16_v_bf16m2((const __bf16*)x + i, epr);
        vfloat32m4_t ay0 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax0, epr);
        __riscv_vse32_v_f32m4(y + i, ay0, epr);

        vbfloat16m2_t ax1 = __riscv_vle16_v_bf16m2((const __bf16*)x + i + epr, epr);
        vfloat32m4_t ay1 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax1, epr);
        __riscv_vse32_v_f32m4(y + i + epr, ay1, epr);
    }

    // leftovers
    int vl;
    for (i = np; i < n; i += vl) {
        vl = __riscv_vsetvl_e16m2(n - i);
        vbfloat16m2_t ax0 = __riscv_vle16_v_bf16m2((const __bf16*)x + i, vl);
        vfloat32m4_t ay0 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax0, vl);
        __riscv_vse32_v_f32m4(y + i, ay0, vl);
    }
#endif
    for (; i < n; i++) {
        y[i] = GGML_BF16_TO_FP32(x[i]);
    }
}

int ggml_cpu_has_avx(void) {
#if defined(__AVX__)
    return ggml_topology_get_isa_caps().avx ? 1 : 0;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx_vnni(void) {
#if defined(__AVXVNNI__)
    return ggml_topology_get_isa_caps().avx_vnni ? 1 : 0;
#else
    return 0;
#endif
}

GGML_BACKEND_API int ggml_cpu_has_avx_vnni_int8(void);
int ggml_cpu_has_avx_vnni_int8(void) {
#if defined(__AVXVNNIINT8__)
    if (!ggml_topology_get_isa_caps().avx2) {
        return 0;
    }
#if defined(_MSC_VER)
    int info[4] = { 0, 0, 0, 0 };
    __cpuid(info, 0);
    if (info[0] >= 7) {
        __cpuidex(info, 7, 1);
        return (info[3] & (1 << 4)) ? 1 : 0;
    }
    return 0;
#elif defined(__x86_64__)
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(0), "c"(0));
    if (eax >= 7) {
        __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(7), "c"(1));
        return (edx & (1u << 4)) ? 1 : 0;
    }
    return 0;
#else
    return 0;
#endif
#else
    return 0;
#endif
}

int ggml_cpu_has_avx2(void) {
#if defined(__AVX2__)
    return ggml_topology_get_isa_caps().avx2 ? 1 : 0;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512(void) {
#if defined(__AVX512F__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_vbmi(void) {
#if defined(__AVX512VBMI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_vnni(void) {
#if defined(__AVX512VNNI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_bf16(void) {
#if defined(__AVX512BF16__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_amx_int8(void) {
#if defined(__AMX_INT8__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_bmi2(void) {
#if defined(__BMI2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_fma(void) {
#if defined(__FMA__)
    return ggml_topology_get_isa_caps().fma ? 1 : 0;
#else
    return 0;
#endif
}

int ggml_cpu_has_fma4(void) {
#if defined(__FMA4__)
    return ggml_topology_get_isa_caps().fma4 ? 1 : 0;
#else
    return 0;
#endif
}

int ggml_cpu_has_xop(void) {
#if defined(__XOP__)
    return ggml_topology_get_isa_caps().xop ? 1 : 0;
#else
    return 0;
#endif
}

int ggml_cpu_has_sse4a(void) {
#if defined(__SSE4A__)
    return ggml_topology_get_isa_caps().sse4a ? 1 : 0;
#else
    return 0;
#endif
}

int ggml_cpu_has_arm_fma(void) {
#if defined(__ARM_FEATURE_FMA)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_riscv_v(void) {
#if defined(__riscv_v_intrinsic)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_get_rvv_vlen(void) {
#if defined(__riscv) && defined(__riscv_v_intrinsic)
    return ggml_riscv_arch_features.rvv_vlen;
#else
    return 0;
#endif
}

int ggml_cpu_has_f16c(void) {
#if defined(__F16C__)
    return ggml_topology_get_isa_caps().f16c ? 1 : 0;
#else
    return 0;
#endif
}

int ggml_cpu_has_fp16_va(void) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_wasm_simd(void) {
#if defined(__wasm_simd128__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_llamafile(void) {
#if defined(GGML_USE_LLAMAFILE)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sse3(void) {
#if defined(__SSE3__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_ssse3(void) {
#if defined(__SSSE3__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_vsx(void) {
#if defined(__POWER9_VECTOR__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_vxe(void) {
#if defined(__VXE__) || defined(__VXE2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_neon(void) {
#if defined(__ARM_ARCH) && defined(__ARM_NEON)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_dotprod(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_DOTPROD)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sve(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SVE)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_matmul_int8(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_MATMUL_INT8)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_get_sve_cnt(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SVE)
    return ggml_arm_arch_features.sve_cnt;
#else
    return 0;
#endif
}

int ggml_cpu_has_sme(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SME)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sme2(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SME2)
    return 1;
#else
    return 0;
#endif
}

void ggml_cpu_init(void) {
    // needed to initialize ggml_time
    {
        struct ggml_init_params params = { 0, NULL, false };
        struct ggml_context * ctx = ggml_init(params);
        ggml_free(ctx);
    }

    ggml_critical_section_start();

    static bool is_first_call = true;

    if (is_first_call) {
        // initialize GELU, Quick GELU, SILU and EXP F32 tables
        {
            const uint64_t t_start = ggml_time_us(); UNUSED(t_start);

            for (int i = 0; i < (1 << 16); ++i) {
                union {
                    uint16_t u16;
                    ggml_fp16_t fp16;
                } u = {i};
                float f = GGML_COMPUTE_FP16_TO_FP32(u.fp16);
                ggml_table_f32_f16[i] = f;
                ggml_table_gelu_f16[i] = GGML_CPU_FP32_TO_FP16(ggml_gelu_f32(f));
                ggml_table_gelu_quick_f16[i] = GGML_CPU_FP32_TO_FP16(ggml_gelu_quick_f32(f));
            }

            // initialize E8M0 half table (256 entries)
            for (int i = 0; i < (1 << 8); ++i) {
                ggml_table_f32_e8m0_half[i] = GGML_E8M0_TO_FP32_HALF(i);
            }

            // initialize UE4M3 table (256 entries)
            for (int i = 0; i < (1 << 8); ++i) {
                ggml_table_f32_ue4m3[i] = ggml_ue4m3_to_fp32(i);
                ggml_table_f32_f8_e4m3[i] = ggml_f8_e4m3_to_fp32(i);
            }

            const uint64_t t_end = ggml_time_us(); UNUSED(t_end);

            GGML_PRINT_DEBUG("%s: GELU, Quick GELU, SILU and EXP tables initialized in %f ms\n", __func__, (t_end - t_start)/1000.0);

#ifdef GGML_USE_OPENMP
#    if defined(_OPENMP) && _OPENMP >= 200805
            omp_set_max_active_levels(1);
#    elif defined(_MSC_VER)
            omp_set_nested(0);
#    endif
            //if (!getenv("OMP_WAIT_POLICY")) {
            //    // set the wait policy to active, so that OpenMP threads don't sleep
            //    setenv("OMP_WAIT_POLICY", "active", 0)
            //}

            if (!getenv("KMP_BLOCKTIME")) {
                // set the time to wait before sleeping a thread
                // this is less aggressive than setting the wait policy to active, but should achieve similar results in most cases
#ifdef _WIN32
                _putenv_s("KMP_BLOCKTIME", "200"); // 200ms
#else
                setenv("KMP_BLOCKTIME", "200", 0); // 200ms
#endif
            }
#endif
        }

#if defined(__ARM_ARCH)
        ggml_init_arm_arch_features();
#endif

#if defined(__riscv)
        ggml_init_riscv_arch_features();
#endif

        {
            const char * env = getenv("GGML_CPU_DISABLE_FUSION");
            ggml_cpu_disable_fusion = (env != NULL && atoi(env) == 1);
        }

        is_first_call = false;
    }

    ggml_critical_section_end();
}
