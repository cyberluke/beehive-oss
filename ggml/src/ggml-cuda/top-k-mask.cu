#include "top-k-mask.cuh"
#include "convert.cuh"

#ifdef GGML_CUDA_USE_CUB
#include <cub/cub.cuh>
#endif

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#define CUDA_TOP_K_MASK_BLOCK_SIZE 512

// one block per row: fill the row with -inf, then copy the mask cells of the live picks and the extra cells
template <typename T>
static __global__ void top_k_mask_kernel(
        const T * mask, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_kv, const int64_t ne1, const int64_t ne2,
        const int64_t m1, const int64_t m2, const int64_t m3,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sm1, const int64_t sm2, const int64_t sm3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3,
        const bool vec) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    const T       * mask_row  = mask  + (i1 % m1)*sm1 + (i2 % m2)*sm2 + (i3 % m3)*sm3;
    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    const T ninf = ggml_cuda_cast<T>(-INFINITY);
    if (vec) {
        constexpr int nv = sizeof(int4)/sizeof(T);
        T fill[nv];
#pragma unroll
        for (int j = 0; j < nv; ++j) {
            fill[j] = ninf;
        }
        const int4 fill4 = *(const int4 *) fill;
        for (int64_t i = threadIdx.x; i < n_kv/nv; i += blockDim.x) {
            ((int4 *) dst_row)[i] = fill4;
        }
    } else {
        for (int64_t i = threadIdx.x; i < n_kv; i += blockDim.x) {
            dst_row[i] = ninf;
        }
    }

    __syncthreads();

    // one thread per pick or extra cell; cells kept twice get the same value
    for (int64_t i = threadIdx.x; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            const int32_t c = extra[(i - n_top)*se0 + i1*se1 + i2*se2 + i3*se3];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
            continue;
        }

        const int32_t p = top_k_row[i*sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        if (!blocks) {
            if (p < n_kv) {
                dst_row[p] = mask_row[p];
            }
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k*sb0 + p*sb1];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
        }
    }
}

template <typename T>
static void top_k_mask_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    const int64_t n_kv = mask->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T) && mask->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0 && mask->nb[1] % sizeof(T) == 0);

    // 16-byte stores need every dst row aligned
    const bool vec = (n_kv*sizeof(T)) % sizeof(int4) == 0 &&
        dst->nb[1] % sizeof(int4) == 0 && dst->nb[2] % sizeof(int4) == 0 && dst->nb[3] % sizeof(int4) == 0 &&
        (uintptr_t) dst->data % sizeof(int4) == 0;

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_mask_kernel<T>, launch_params,
            (const T *) mask->data, (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_kv, dst->ne[1], dst->ne[2],
            mask->ne[1], mask->ne[2], mask->ne[3],
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            mask->nb[1]/sizeof(T), mask->nb[2]/sizeof(T), mask->nb[3]/sizeof(T),
            dst->nb[1]/sizeof(T),  dst->nb[2]/sizeof(T),  dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0,
            vec);
}

static __global__ void top_k_rows_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, int32_t * dst,
        const int64_t n_kv, const int64_t n_kv_rows, const int64_t ne1, const int64_t ne2,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1 * ne2);

    int32_t       * dst_row   = dst   + i1 * sd1 + i2 * sd2 + i3 * sd3;
    const int32_t * top_k_row = top_k + i1 * sk1 + i2 * sk2 + i3 * sk3;
    const int64_t   n_pool_cells = n_top * n_blk;

    ggml_cuda_pdl_sync();

    for (int64_t r = threadIdx.x; r < n_kv_rows; r += blockDim.x) {
        int32_t out = -1;
        if (r < n_pool_cells) {
            const int64_t it = r / n_blk;
            const int64_t k  = r - it * n_blk;
            const int32_t p  = top_k_row[it * sk0];
            if (p >= 0 && p < n_pick && (!score || (score[p * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3] > -INFINITY))) {
                const int32_t c = blocks ? blocks[k * sb0 + p * sb1] : p;
                if (c >= 0 && c < n_kv) {
                    out = c;
                }
            }
        } else if (r < n_pool_cells + n_extra) {
            const int32_t c = extra[(r - n_pool_cells) * se0 + i1 * se1 + i2 * se2 + i3 * se3];
            if (c >= 0 && c < n_kv) {
                out = c;
            }
        }
        dst_row[r] = out;
    }
}

template <typename TC>
static __global__ void kv_rows_mask_kernel(
        const int32_t * kv_rows, const TC * causal_mask, half * dst,
        const int64_t n_kv, const int64_t n_kv_rows, const int64_t ne1, const int64_t ne2,
        const int64_t sr1, const int64_t sr2, const int64_t sr3,
        const int64_t sc1, const int64_t sc2, const int64_t sc3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1 * ne2);

    const int32_t * rows_row   = kv_rows + i1 * sr1 + i2 * sr2 + i3 * sr3;
    const TC      * causal_row = causal_mask ? causal_mask + i1 * sc1 + i2 * sc2 + i3 * sc3 : nullptr;
    half          * dst_row    = dst + i1 * sd1 + i2 * sd2 + i3 * sd3;

    const half zero = ggml_cuda_cast<half>(0.0f);
    const half ninf = ggml_cuda_cast<half>(-INFINITY);

    ggml_cuda_pdl_sync();

    for (int64_t r = threadIdx.x; r < n_kv_rows; r += blockDim.x) {
        const int32_t c = rows_row[r];
        half out = ninf;
        if (c >= 0 && c < n_kv) {
            if (causal_row) {
                const float mv = ggml_cuda_cast<float>(causal_row[c]);
                out = (mv > -INFINITY) ? ggml_cuda_cast<half>(mv) : ninf;
            } else {
                out = zero;
            }
        }
        dst_row[r] = out;
    }
}

static __global__ void kv_rows_tail_mask_kernel(
        const half * kq_mask_tail, const int32_t * kv_rows, const int32_t * bias_idxs, half * dst,
        const int64_t n_kv, const int64_t tail_stride, const int64_t n_kv_rows, const int64_t n_tokens,
        const int64_t sm1, const int64_t sr1, const int64_t sb1, const int64_t sd1) {
    ggml_cuda_pdl_lc();

    const int64_t t = blockIdx.x;
    if (t >= n_tokens) {
        return;
    }

    const half    * mask_row = kq_mask_tail + t * sm1;
    const int32_t * rows_row = kv_rows      + t * sr1;
    const int32_t * bias_row = bias_idxs    + t * sb1;
    half          * dst_row  = dst          + t * sd1;

    __shared__ int32_t s_rows[256];
    const half ninf = ggml_cuda_cast<half>(-INFINITY);

    ggml_cuda_pdl_sync();

    for (int64_t s_base = 0; s_base < tail_stride; s_base += blockDim.x) {
        const int64_t s = s_base + threadIdx.x;
        const bool active_slot = s < tail_stride;
        half m_val = active_slot ? mask_row[s] : ninf;
        bool finite = active_slot && (__half2float(m_val) > -INFINITY);
        const int64_t target = finite ? (int64_t(bias_row[s]) - t * n_kv) : -1;
        bool found = false;

        for (int64_t r_base = 0; r_base < n_kv_rows; r_base += 256) {
            const int64_t r = r_base + threadIdx.x;
            s_rows[threadIdx.x] = r < n_kv_rows ? rows_row[r] : -1;
            __syncthreads();
            if (finite && !found && target >= 0 && target < n_kv) {
                const int64_t count = min(int64_t(256), n_kv_rows - r_base);
                for (int64_t j = 0; j < count; ++j) {
                    if (s_rows[j] == int32_t(target)) {
                        found = true;
                        break;
                    }
                }
            }
            __syncthreads();
        }

        if (active_slot) {
            dst_row[s] = (finite && found) ? m_val : ninf;
        }
    }
}

static void top_k_rows_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int64_t n_kv = ggml_get_op_params_i32(dst, 1);
    const int32_t flags = ggml_get_op_params_i32(dst, 2);
    const ggml_tensor * top_k = dst->src[0];
    int idx = 1;
    const ggml_tensor * score  = (flags & 1) ? dst->src[idx++] : nullptr;
    const ggml_tensor * blocks = (flags & 2) ? dst->src[idx++] : nullptr;
    const ggml_tensor * extra  = (flags & 4) ? dst->src[idx++] : nullptr;

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    GGML_ASSERT(dst->nb[0] == si);
    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_rows_kernel, launch_params,
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (int32_t *) dst->data,
            n_kv, dst->ne[0], dst->ne[1], dst->ne[2],
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            dst->nb[1] / si, dst->nb[2] / si, dst->nb[3] / si,
            top_k->nb[0] / si, top_k->nb[1] / si, top_k->nb[2] / si, top_k->nb[3] / si,
            score  ? score->nb[0]  / sf : 0, score ? score->nb[1]  / sf : 0, score ? score->nb[2]  / sf : 0, score ? score->nb[3]  / sf : 0,
            blocks ? blocks->nb[0] / si : 0, blocks ? blocks->nb[1] / si : 0,
            extra  ? extra->nb[0]  / si : 0, extra ? extra->nb[1]  / si : 0, extra ? extra->nb[2]  / si : 0, extra ? extra->nb[3]  / si : 0);
}

static void kv_rows_mask_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int64_t n_kv = ggml_get_op_params_i32(dst, 1);
    const ggml_tensor * kv_rows     = dst->src[0];
    const ggml_tensor * causal_mask = dst->src[1];

    GGML_ASSERT(dst->type == GGML_TYPE_F16 && dst->nb[0] == sizeof(half));
    GGML_ASSERT(kv_rows->nb[0] == sizeof(int32_t));

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());

    if (!causal_mask || causal_mask->type == GGML_TYPE_F16) {
        ggml_cuda_kernel_launch(kv_rows_mask_kernel<half>, launch_params,
                (const int32_t *) kv_rows->data,
                causal_mask ? (const half *) causal_mask->data : nullptr,
                (half *) dst->data,
                n_kv, dst->ne[0], dst->ne[1], dst->ne[2],
                kv_rows->nb[1] / sizeof(int32_t), kv_rows->nb[2] / sizeof(int32_t), kv_rows->nb[3] / sizeof(int32_t),
                causal_mask ? causal_mask->nb[1] / sizeof(half) : 0,
                causal_mask ? causal_mask->nb[2] / sizeof(half) : 0,
                causal_mask ? causal_mask->nb[3] / sizeof(half) : 0,
                dst->nb[1] / sizeof(half), dst->nb[2] / sizeof(half), dst->nb[3] / sizeof(half));
    } else {
        GGML_ASSERT(causal_mask->type == GGML_TYPE_F32);
        ggml_cuda_kernel_launch(kv_rows_mask_kernel<float>, launch_params,
                (const int32_t *) kv_rows->data,
                (const float *) causal_mask->data,
                (half *) dst->data,
                n_kv, dst->ne[0], dst->ne[1], dst->ne[2],
                kv_rows->nb[1] / sizeof(int32_t), kv_rows->nb[2] / sizeof(int32_t), kv_rows->nb[3] / sizeof(int32_t),
                causal_mask->nb[1] / sizeof(float),
                causal_mask->nb[2] / sizeof(float),
                causal_mask->nb[3] / sizeof(float),
                dst->nb[1] / sizeof(half), dst->nb[2] / sizeof(half), dst->nb[3] / sizeof(half));
    }
}

static void kv_rows_tail_mask_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int64_t n_kv = ggml_get_op_params_i32(dst, 1);
    const ggml_tensor * kq_mask_tail = dst->src[0];
    const ggml_tensor * kv_rows      = dst->src[1];
    const ggml_tensor * bias_idxs    = dst->src[2];

    GGML_ASSERT(dst->type == GGML_TYPE_F16 && dst->nb[0] == sizeof(half));
    GGML_ASSERT(kq_mask_tail->type == GGML_TYPE_F16 && kq_mask_tail->nb[0] == sizeof(half));
    GGML_ASSERT(kv_rows->nb[0] == sizeof(int32_t));
    GGML_ASSERT(bias_idxs->nb[0] == sizeof(int32_t));

    const dim3 block_dims(256, 1, 1);
    const dim3 grid_dims(dst->ne[1], 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(kv_rows_tail_mask_kernel, launch_params,
            (const half *) kq_mask_tail->data,
            (const int32_t *) kv_rows->data,
            (const int32_t *) bias_idxs->data,
            (half *) dst->data,
            n_kv, dst->ne[0], kv_rows->ne[0], dst->ne[1],
            kq_mask_tail->nb[1] / sizeof(half),
            kv_rows->nb[1] / sizeof(int32_t),
            bias_idxs->nb[1] / sizeof(int32_t),
            dst->nb[1] / sizeof(half));
}

//
// GGML_OP_KV_TIER_RESOLVE (GGML_OP_TOP_K_MASK mode == 4)
//

struct kv_tier_prefill_plan_hdr {
    int64_t magic;
    int64_t n_tokens;
    int64_t is_contig;
    int64_t contig_host_start;
    int64_t n_runs;
    int64_t runs_ptr;
};

struct kv_tier_dev_state {
    bool         initialized        = false;
    cudaStream_t kv_copy_stream     = nullptr;
    cudaEvent_t  ev_write_ready[2]  = { nullptr, nullptr };
    cudaEvent_t  ev_unstage_done[2] = { nullptr, nullptr };
    bool         pending_unstage[2] = { false, false };
};

static kv_tier_dev_state & kv_tier_get_dev_state(int device) {
    static std::mutex m;
    static std::unordered_map<int, kv_tier_dev_state> states;
    std::lock_guard<std::mutex> lock(m);
    auto & st = states[device];
    if (!st.initialized) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&st.kv_copy_stream, cudaStreamNonBlocking));
        for (int i = 0; i < 2; ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&st.ev_write_ready[i], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&st.ev_unstage_done[i], cudaEventDisableTiming));
            st.pending_unstage[i] = false;
        }
        st.initialized = true;
    }
    return st;
}

static void kv_tier_wait_unstage_slot(kv_tier_dev_state & st, cudaStream_t stream, int slot, bool capturing) {
    if (!st.pending_unstage[slot]) {
        return;
    }
    if (!capturing) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, st.ev_unstage_done[slot], 0));
    } else {
        CUDA_CHECK(cudaEventSynchronize(st.ev_unstage_done[slot]));
    }
    st.pending_unstage[slot] = false;
}

static void kv_tier_wait_all_unstage(kv_tier_dev_state & st, cudaStream_t stream, bool capturing) {
    kv_tier_wait_unstage_slot(st, stream, 0, capturing);
    kv_tier_wait_unstage_slot(st, stream, 1, capturing);
}

static __device__ __forceinline__ void kv_tier_copy_row_dev(
        uint8_t * __restrict__ dst,
        const uint8_t * __restrict__ src,
        const int64_t n_bytes,
        const int tid,
        const int nthreads) {
    if ((((uintptr_t) dst | (uintptr_t) src) & 15u) == 0u) {
        const int64_t n_vec = n_bytes / 16;
        uint4 * __restrict__ dst4 = (uint4 *) dst;
        const uint4 * __restrict__ src4 = (const uint4 *) src;
        for (int64_t i = tid; i < n_vec; i += nthreads) {
            dst4[i] = src4[i];
        }
        for (int64_t i = n_vec * 16 + tid; i < n_bytes; i += nthreads) {
            dst[i] = src[i];
        }
    } else if ((((uintptr_t) dst | (uintptr_t) src) & 3u) == 0u) {
        const int64_t n_vec = n_bytes / 4;
        uint32_t * __restrict__ dst1 = (uint32_t *) dst;
        const uint32_t * __restrict__ src1 = (const uint32_t *) src;
        for (int64_t i = tid; i < n_vec; i += nthreads) {
            dst1[i] = src1[i];
        }
        for (int64_t i = n_vec * 4 + tid; i < n_bytes; i += nthreads) {
            dst[i] = src[i];
        }
    } else {
        for (int64_t i = tid; i < n_bytes; i += nthreads) {
            dst[i] = src[i];
        }
    }
}

static __device__ __forceinline__ void kv_tier_zero_row_dev(
        uint8_t * __restrict__ dst,
        const int64_t n_bytes,
        const int tid,
        const int nthreads) {
    if (((uintptr_t) dst & 15u) == 0u) {
        const int64_t n_vec = n_bytes / 16;
        uint4 * __restrict__ dst4 = (uint4 *) dst;
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        for (int64_t i = tid; i < n_vec; i += nthreads) {
            dst4[i] = zero4;
        }
        for (int64_t i = n_vec * 16 + tid; i < n_bytes; i += nthreads) {
            dst[i] = 0;
        }
    } else {
        for (int64_t i = tid; i < n_bytes; i += nthreads) {
            dst[i] = 0;
        }
    }
}

static __global__ void kv_tier_begin_resolve_kernel(int32_t * __restrict__ meta) {
    const int32_t n_slots = meta[1];
    int32_t ep = meta[3] + 1;
    if (ep <= 0 || ep >= 0x7FFFFFF0) {
        const int32_t n_pages = meta[0];
        int32_t * __restrict__ slot_epoch = meta + 8 + n_pages + n_slots * 2;
        for (int32_t s = threadIdx.x; s < n_slots; s += blockDim.x) {
            slot_epoch[s] = 0;
        }
        ep = 1;
    }
    if (threadIdx.x == 0) {
        meta[3] = ep;
        meta[4] = 0; // miss_count
    }
}

template <typename idx_t>
static __global__ void kv_tier_dedup_misses_kernel(
        const idx_t * __restrict__ in_idxs,
        const int64_t n_elem,
        const int32_t page_size,
        int32_t * __restrict__ meta) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t n_pages = meta[0];
    const int32_t n_slots = meta[1];
    const int32_t cur_ep  = meta[3];

    int32_t p = -1;
    if (i < n_elem) {
        const idx_t cell = in_idxs[i];
        if (cell >= 0) {
            const int64_t p64 = (int64_t) cell / page_size;
            if (p64 >= 0 && p64 < n_pages) {
                p = (int32_t) p64;
            }
        }
    }

    int32_t * __restrict__ page_to_slot = meta + 8;
    int32_t * __restrict__ slot_ref     = page_to_slot + n_pages + n_slots;
    int32_t * __restrict__ slot_epoch   = slot_ref + n_slots;
    int32_t * __restrict__ miss_pages   = slot_epoch + n_slots;

#if __CUDA_ARCH__ >= 700
    const unsigned active_mask = __activemask();
    const unsigned valid_mask  = __ballot_sync(active_mask, p >= 0);
    if (p < 0) {
        return;
    }
    const unsigned match_mask = __match_any_sync(valid_mask, p);
    const int leader_lane = __ffs((int) match_mask) - 1;
    if ((int) (threadIdx.x & 31) != leader_lane) {
        return;
    }
#else
    if (p < 0) {
        return;
    }
#endif

    const int32_t s = atomicAdd(&page_to_slot[p], 0);
    if (s >= 0) {
        slot_ref[s] = 1;
        atomicExch(&slot_epoch[s], cur_ep);
        return;
    }
    if (atomicCAS(&page_to_slot[p], -1, -2) == -1) {
        const int32_t m = atomicAdd(&meta[4], 1);
        if (m < n_slots) {
            miss_pages[m] = p;
        } else {
            atomicExch(&page_to_slot[p], -1);
        }
    }
}

#ifdef GGML_CUDA_USE_CUB
static __global__ void kv_tier_clock_select_kernel(int32_t * __restrict__ meta) {
    constexpr int BLOCK_THREADS = 1024;
    using BlockScan = cub::BlockScan<int32_t, BLOCK_THREADS>;

    __shared__ typename BlockScan::TempStorage scan_storage;
    __shared__ uint32_t sh_hand;
    __shared__ int32_t  sh_miss_assigned;
    __shared__ int32_t  sh_cutoff;

    const int32_t n_pages = meta[0];
    const int32_t n_slots = meta[1];
    const int32_t cur_ep  = meta[3];
    const int32_t n_miss  = min(meta[4], n_slots);
    if (n_miss <= 0 || n_slots <= 0) {
        return;
    }

    int32_t * __restrict__ page_to_slot = meta + 8;
    int32_t * __restrict__ slot_to_page = page_to_slot + n_pages;
    int32_t * __restrict__ slot_ref     = slot_to_page + n_slots;
    int32_t * __restrict__ slot_epoch   = slot_ref + n_slots;
    int32_t * __restrict__ miss_pages   = slot_epoch + n_slots;

    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        uint32_t h = (uint32_t) meta[2];
        if (h >= (uint32_t) n_slots) {
            h %= (uint32_t) n_slots;
        }
        sh_hand          = h;
        sh_miss_assigned = 0;
    }
    __syncthreads();

    const int32_t batch_len  = min(BLOCK_THREADS, n_slots);
    const int32_t max_passes = 2 * ((n_slots + batch_len - 1) / batch_len) + 4;

    for (int32_t pass = 0; pass < max_passes && sh_miss_assigned < n_miss; ++pass) {
        const uint32_t hand          = sh_hand;
        const int32_t  miss_assigned = sh_miss_assigned;

        int32_t  can_evict = 0;
        bool     was_ref   = false;
        uint32_t h         = 0;

        if (tid < batch_len) {
            h = hand + (uint32_t) tid;
            if (h >= (uint32_t) n_slots) {
                h -= (uint32_t) n_slots;
            }
            const int32_t ep = slot_epoch[h];
            if (ep != cur_ep) {
                if (slot_ref[h] != 0) {
                    was_ref = true;
                } else {
                    can_evict = 1;
                }
            }
        }

        int32_t out_offset      = 0;
        int32_t total_evictable = 0;
        BlockScan(scan_storage).ExclusiveSum(can_evict, out_offset, total_evictable);
        __syncthreads();

        if (tid == 0) {
            sh_cutoff = batch_len - 1;
        }
        __syncthreads();

        if (miss_assigned + total_evictable > n_miss) {
            if (can_evict != 0 && (miss_assigned + out_offset) == (n_miss - 1)) {
                sh_cutoff = tid;
            }
        }
        __syncthreads();

        const int32_t cutoff = sh_cutoff;
        if (tid <= cutoff) {
            if (was_ref) {
                slot_ref[h] = 0;
            }
            if (can_evict != 0) {
                const int32_t m = miss_assigned + out_offset;
                if (m < n_miss) {
                    const int32_t new_p = miss_pages[m];
                    const int32_t old_p = slot_to_page[h];
                    if (old_p >= 0 && old_p < n_pages) {
                        page_to_slot[old_p] = -1;
                    }
                    slot_to_page[h]     = new_p;
                    slot_ref[h]         = 1;
                    slot_epoch[h]       = cur_ep;
                    page_to_slot[new_p] = (int32_t) h;
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t next_hand = hand + (uint32_t) (cutoff + 1);
            if (next_hand >= (uint32_t) n_slots) {
                next_hand %= (uint32_t) n_slots;
            }
            sh_hand          = next_hand;
            sh_miss_assigned = min(n_miss, miss_assigned + total_evictable);
        }
        __syncthreads();
    }

    if (tid == 0) {
        meta[2] = (int32_t) sh_hand;
    }
    for (int32_t m = sh_miss_assigned + tid; m < n_miss; m += BLOCK_THREADS) {
        const int32_t p = miss_pages[m];
        if (p >= 0 && p < n_pages) {
            page_to_slot[p] = -1;
        }
    }
}
#endif

static __global__ void kv_tier_load_misses_kernel(
        const int32_t * __restrict__ meta,
        uint8_t * __restrict__ vram_k,
        uint8_t * __restrict__ vram_v,
        const uint8_t * __restrict__ dev_host_k,
        const uint8_t * __restrict__ dev_host_v,
        const int64_t kv_size,
        const int64_t k_row_bytes,
        const int64_t v_row_bytes,
        const int64_t vram_k_nb1,
        const int64_t vram_v_nb1,
        const int64_t host_k_nb1,
        const int64_t host_v_nb1,
        const int32_t page_size) {
    const int32_t n_pages = meta[0];
    const int32_t n_slots = meta[1];
    const int32_t n_miss  = min(meta[4], n_slots);
    if (n_miss <= 0) {
        return;
    }
    const int32_t * __restrict__ page_to_slot = meta + 8;
    const int32_t * __restrict__ miss_pages   = page_to_slot + n_pages + 3 * n_slots;

    for (int32_t m = (int32_t) blockIdx.x; m < n_miss; m += (int32_t) gridDim.x) {
        const int32_t new_p = miss_pages[m];
        if (new_p < 0 || new_p >= n_pages) {
            continue;
        }
        const int32_t h = page_to_slot[new_p];
        if (h < 0 || h >= n_slots) {
            continue;
        }
        const int64_t host_base = (int64_t) new_p * page_size;
        const int64_t vram_base = (int64_t) h * page_size;
        for (int32_t off = 0; off < page_size; ++off) {
            const int64_t h_row = host_base + off;
            const int64_t v_row = vram_base + off;
            if (h_row >= kv_size) {
                break;
            }
            if (dev_host_k != nullptr && k_row_bytes > 0) {
                kv_tier_copy_row_dev(
                    vram_k + v_row * vram_k_nb1,
                    dev_host_k + h_row * host_k_nb1,
                    k_row_bytes, (int) threadIdx.x, (int) blockDim.x);
            }
            if (dev_host_v != nullptr && vram_v != nullptr && v_row_bytes > 0) {
                kv_tier_copy_row_dev(
                    vram_v + v_row * vram_v_nb1,
                    dev_host_v + h_row * host_v_nb1,
                    v_row_bytes, (int) threadIdx.x, (int) blockDim.x);
            }
        }
    }
}

#ifndef GGML_CUDA_USE_CUB
static __global__ void kv_tier_alloc_and_load_kernel(
        int32_t * __restrict__ meta,
        uint8_t * __restrict__ vram_k,
        uint8_t * __restrict__ vram_v,
        const uint8_t * __restrict__ dev_host_k,
        const uint8_t * __restrict__ dev_host_v,
        const int64_t kv_size,
        const int64_t k_row_bytes,
        const int64_t v_row_bytes,
        const int64_t vram_k_nb1,
        const int64_t vram_v_nb1,
        const int64_t host_k_nb1,
        const int64_t host_v_nb1,
        const int32_t page_size) {
    const int32_t n_pages = meta[0];
    const int32_t n_slots = meta[1];
    const int32_t cur_ep  = meta[3];
    const int32_t n_miss  = min(meta[4], n_slots);

    int32_t * __restrict__ page_to_slot = meta + 8;
    int32_t * __restrict__ slot_to_page = page_to_slot + n_pages;
    int32_t * __restrict__ slot_ref     = slot_to_page + n_slots;
    int32_t * __restrict__ slot_epoch   = slot_ref + n_slots;
    const int32_t * __restrict__ miss_pages = slot_epoch + n_slots;

    __shared__ int32_t sh_slot;

    for (int32_t m = (int32_t) blockIdx.x; m < n_miss; m += (int32_t) gridDim.x) {
        const int32_t p = miss_pages[m];
        if (threadIdx.x == 0) {
            int32_t chosen = -1;
            const uint32_t max_probes = (uint32_t) n_slots * 4u + 16u;
            for (uint32_t probe = 0; probe < max_probes; ++probe) {
                const uint32_t h = atomicAdd((uint32_t *) &meta[2], 1u) % (uint32_t) n_slots;
                const int32_t ep = atomicAdd(&slot_epoch[h], 0);
                if (ep == cur_ep) {
                    continue;
                }
                if (atomicExch(&slot_ref[h], 0) == 1) {
                    continue;
                }
                if (atomicCAS(&slot_epoch[h], ep, cur_ep) == ep) {
                    chosen = (int32_t) h;
                    const int32_t old_p = slot_to_page[chosen];
                    if (old_p >= 0 && old_p < n_pages) {
                        atomicExch(&page_to_slot[old_p], -1);
                    }
                    slot_to_page[chosen] = p;
                    slot_ref[chosen]     = 1;
                    atomicExch(&page_to_slot[p], chosen);
                    break;
                }
            }
            sh_slot = chosen;
        }
        __syncthreads();

        const int32_t slot = sh_slot;
        if (slot < 0) {
            continue;
        }

        const int64_t h_base = (int64_t) p * page_size;
        const int64_t v_base = (int64_t) slot * page_size;
        for (int32_t off = 0; off < page_size; ++off) {
            const int64_t h_row = h_base + off;
            if (h_row >= kv_size) {
                break;
            }
            const int64_t v_row = v_base + off;
            if (dev_host_k != nullptr && k_row_bytes > 0) {
                kv_tier_copy_row_dev(
                    vram_k + v_row * vram_k_nb1,
                    dev_host_k + h_row * host_k_nb1,
                    k_row_bytes, (int) threadIdx.x, (int) blockDim.x);
            }
            if (dev_host_v != nullptr && vram_v != nullptr && v_row_bytes > 0) {
                kv_tier_copy_row_dev(
                    vram_v + v_row * vram_v_nb1,
                    dev_host_v + h_row * host_v_nb1,
                    v_row_bytes, (int) threadIdx.x, (int) blockDim.x);
            }
        }
        __syncthreads();
    }
}
#endif

static __global__ void kv_tier_invalidate_pages_kernel(
        const int64_t * __restrict__ in_idxs,
        const int64_t n_tokens,
        const int32_t page_size,
        int32_t * __restrict__ meta) {
    const int32_t n_pages = meta[0];
    const int32_t n_slots = meta[1];
    int32_t * __restrict__ page_to_slot = meta + 8;
    int32_t * __restrict__ slot_to_page = page_to_slot + n_pages;
    int32_t * __restrict__ slot_ref     = slot_to_page + n_slots;
    int32_t * __restrict__ slot_epoch   = slot_ref + n_slots;

    for (int64_t i = threadIdx.x; i < n_tokens; i += blockDim.x) {
        const int64_t cell = in_idxs[i];
        if (cell < 0) {
            continue;
        }
        const int64_t p64 = cell / page_size;
        if (p64 < 0 || p64 >= n_pages) {
            continue;
        }
        const int32_t s = atomicExch(&page_to_slot[p64], -1);
        if (s >= 0 && s < n_slots) {
            slot_to_page[s] = -1;
            slot_ref[s]     = 0;
            slot_epoch[s]   = 0;
        }
    }
}

static __global__ void kv_tier_dedup_unique_pages_kernel(
        const int32_t * __restrict__ in_idxs,
        const int64_t n_elem,
        const int64_t kv_size,
        const int32_t page_size,
        const int32_t n_pages,
        const int32_t max_unique_cap,
        int32_t * __restrict__ page_seen,
        int32_t * __restrict__ d_num_unique,
        int32_t * __restrict__ unique_pages) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    int32_t p = -1;
    if (i < n_elem) {
        const int32_t cell = in_idxs[i];
        if (cell >= 0 && (int64_t) cell < kv_size) {
            const int32_t p32 = cell / page_size;
            if (p32 >= 0 && p32 < n_pages) {
                p = p32;
            }
        }
    }

#if __CUDA_ARCH__ >= 700
    const unsigned active_mask = __activemask();
    const unsigned valid_mask  = __ballot_sync(active_mask, p >= 0);
    if (p < 0) {
        return;
    }
    const unsigned match_mask = __match_any_sync(valid_mask, p);
    const int leader_lane = __ffs((int) match_mask) - 1;
    if ((int) (threadIdx.x & 31) != leader_lane) {
        return;
    }
#else
    if (p < 0) {
        return;
    }
#endif

    if (atomicExch(&page_seen[p], 1) == 0) {
        const int32_t pos = atomicAdd(d_num_unique, 1);
        if (pos < max_unique_cap) {
            unique_pages[pos] = p;
        }
    }
}

static __global__ void kv_tier_compute_gap_add_kernel(
        const int32_t * __restrict__ unique_sorted,
        const int32_t n_emit_pages,
        int32_t * __restrict__ gap_add) {
    const int32_t u = (int32_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n_emit_pages) {
        return;
    }
    gap_add[u] = (u + 1 < n_emit_pages && (unique_sorted[u + 1] - unique_sorted[u]) == 2) ? 1 : 0;
}

static __global__ void kv_tier_emit_bridged_pages_kernel(
        const int32_t * __restrict__ unique_sorted,
        const int32_t * __restrict__ gap_add,
        const int32_t * __restrict__ gap_prefix,
        const int32_t n_unique,
        const int32_t n_emit_pages,
        const int32_t page_size,
        int32_t * __restrict__ gather_pages,
        int32_t * __restrict__ page_to_compact) {
    const int32_t u = (int32_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n_unique) {
        return;
    }
    const int32_t p = unique_sorted[u];
    if (u >= n_emit_pages) {
        page_to_compact[p] = -1;
        return;
    }
    const int32_t slot = u + gap_prefix[u];
    gather_pages[slot] = p;
    page_to_compact[p] = 1 + slot * page_size;
    if (gap_add[u] != 0) {
        gather_pages[slot + 1] = p + 1;
    }
}

static __global__ void kv_tier_build_compact_map_kernel(
        const int32_t * __restrict__ unique_sorted,
        const int32_t n_unique,
        const int32_t n_emit_pages,
        const int32_t page_size,
        int32_t * __restrict__ page_to_compact) {
    const int32_t u = (int32_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n_unique) {
        return;
    }
    const int32_t p = unique_sorted[u];
    page_to_compact[p] = (u < n_emit_pages) ? (1 + u * page_size) : -1;
}

static __global__ void kv_tier_remap_kv_rows_kernel(
        const int32_t * __restrict__ in_idxs,
        int32_t * __restrict__ out_idxs,
        const int64_t n_elem,
        const int64_t kv_size,
        const int32_t page_size,
        const int32_t max_gather_rows,
        const int32_t * __restrict__ page_to_compact) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elem) {
        return;
    }
    const int32_t cell = in_idxs[i];
    if (cell < 0 || (int64_t) cell >= kv_size) {
        out_idxs[i] = -1;
        return;
    }
    const int32_t p    = cell / page_size;
    const int32_t off  = cell - p * page_size;
    const int32_t base = page_to_compact[p];
    out_idxs[i] = (base > 0 && (base + off) < max_gather_rows) ? (base + off) : -1;
}

static __device__ __forceinline__ void kv_tier_dequant_row_to_f16(
        half * __restrict__ dst_row,
        const uint8_t * __restrict__ src_row,
        const int64_t ne0,
        const ggml_type src_type,
        uint32_t * __restrict__ smem_warp,
        const int lane) {
    if (src_type == GGML_TYPE_F16) {
        kv_tier_copy_row_dev((uint8_t *) dst_row, src_row, ne0 * (int64_t) sizeof(half), lane, 32);
        return;
    }

    if (src_type == GGML_TYPE_F8_E4M3) {
        if ((((uintptr_t) src_row | (uintptr_t) dst_row) & 15u) == 0u && (ne0 & 15) == 0) {
            const int64_t n_vec = ne0 / 16;
            const uint4 * __restrict__ src_u4 = (const uint4 *) src_row;
            uint4 * __restrict__ dst_u4 = (uint4 *) dst_row;
            for (int64_t i = lane; i < n_vec; i += 32) {
                const uint4 v = src_u4[i];
                uint8_t b[16];
                memcpy(b, &v, 16);
                half h[16];
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    h[k] = __float2half(ggml_cuda_f8_e4m3_to_fp32(b[k]));
                }
                uint4 o0, o1;
                memcpy(&o0, h + 0, 16);
                memcpy(&o1, h + 8, 16);
                dst_u4[i * 2 + 0] = o0;
                dst_u4[i * 2 + 1] = o1;
            }
        } else {
            for (int64_t i = lane; i < ne0; i += 32) {
                dst_row[i] = __float2half(ggml_cuda_f8_e4m3_to_fp32(src_row[i]));
            }
        }
        return;
    }

    // GGML_TYPE_Q8_0 (34 bytes per 32-element block)
    constexpr int Q8_CHUNK_BLOCKS = 32;
    const int n_blocks = (int) (ne0 / QK8_0);
    uint8_t * s_bytes = (uint8_t *) smem_warp;

    for (int b0 = 0; b0 < n_blocks; b0 += Q8_CHUNK_BLOCKS) {
        const int n_b = min(Q8_CHUNK_BLOCKS, n_blocks - b0);
        const int chunk_bytes = n_b * (int) sizeof(block_q8_0);
        const uint8_t * src_chunk = src_row + (int64_t) b0 * (int64_t) sizeof(block_q8_0);

        if ((((uintptr_t) src_chunk) & 15u) == 0u && ((chunk_bytes & 15) == 0)) {
            const int n_vec = chunk_bytes / 16;
            const uint4 * __restrict__ g_u4 = (const uint4 *) src_chunk;
            uint4 * __restrict__ s_u4 = (uint4 *) s_bytes;
            for (int i = lane; i < n_vec; i += 32) {
                s_u4[i] = g_u4[i];
            }
        } else {
            for (int i = lane; i < chunk_bytes; i += 32) {
                s_bytes[i] = src_chunk[i];
            }
        }
        __syncwarp();

        half * dst_chunk = dst_row + (int64_t) b0 * QK8_0;
        const int n_b_vec = (n_b / 8) * 8;
        if (((uintptr_t) dst_chunk & 15u) == 0u) {
            for (int b_base = 0; b_base < n_b_vec; b_base += 8) {
                const int b  = b_base + (lane >> 2);
                const int qg = lane & 3;
                const uint8_t * blk = s_bytes + b * (int) sizeof(block_q8_0);
                half d_h;
                memcpy(&d_h, blk, sizeof(half));
                const half2 d2 = __half2half2(d_h);
                int8_t qs[8];
                memcpy(qs, blk + sizeof(half) + qg * 8, 8);
                half2 out_h2[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
#if __CUDA_ARCH__ >= 530
                    const half2 q2 = __halves2half2(__int2half_rn((int) qs[2 * k]), __int2half_rn((int) qs[2 * k + 1]));
                    out_h2[k] = __hmul2(d2, q2);
#else
                    const float df = __half2float(d_h);
                    out_h2[k] = __halves2half2(__float2half(df * (float) qs[2 * k]), __float2half(df * (float) qs[2 * k + 1]));
#endif
                }
                uint4 pack;
                memcpy(&pack, out_h2, 16);
                *reinterpret_cast<uint4 *>(dst_chunk + b * QK8_0 + qg * 8) = pack;
            }
        } else {
            for (int b = 0; b < n_b_vec; ++b) {
                const uint8_t * blk = s_bytes + b * (int) sizeof(block_q8_0);
                half d_h;
                memcpy(&d_h, blk, sizeof(half));
                const float df = __half2float(d_h);
                const int8_t q = (int8_t) blk[sizeof(half) + lane];
                dst_chunk[b * QK8_0 + lane] = __float2half(df * (float) q);
            }
        }
        for (int b = n_b_vec; b < n_b; ++b) {
            const uint8_t * blk = s_bytes + b * (int) sizeof(block_q8_0);
            half d_h;
            memcpy(&d_h, blk, sizeof(half));
            const float df = __half2float(d_h);
            const int8_t q = (int8_t) blk[sizeof(half) + lane];
            dst_chunk[b * QK8_0 + lane] = __float2half(df * (float) q);
        }
        __syncwarp();
    }
}

static __global__ void kv_tier_gather_f16_kernel(
        const int32_t * __restrict__ gather_pages,
        const int32_t n_gather_pages,
        const int32_t page_size,
        const int64_t kv_size,
        const int64_t contig_host_start,
        const int64_t n_stage_tokens,
        const uint8_t * __restrict__ stage_k,
        const uint8_t * __restrict__ stage_v,
        const int64_t stage_k_nb1,
        const int64_t stage_v_nb1,
        const uint8_t * __restrict__ dev_host_k,
        const uint8_t * __restrict__ dev_host_v,
        const int64_t host_k_nb1,
        const int64_t host_v_nb1,
        half * __restrict__ gather_k_f16,
        half * __restrict__ gather_v_f16,
        const int64_t gather_k_nb1,
        const int64_t gather_v_nb1,
        const int64_t ne0_k,
        const int64_t ne0_v,
        const ggml_type type_k,
        const ggml_type type_v) {
    constexpr int WARPS_PER_BLOCK = 8;
    __shared__ uint32_t smem_q8[WARPS_PER_BLOCK][280];

    const int warp_in_block = (int) (threadIdx.x >> 5);
    const int lane          = (int) (threadIdx.x & 31);
    const int32_t warp_id   = (int32_t) blockIdx.x * WARPS_PER_BLOCK + warp_in_block;
    const int32_t n_emit_rows = n_gather_pages * page_size;
    if (warp_id > n_emit_rows) {
        return;
    }

    if (warp_id == 0) {
        if (gather_k_f16 != nullptr && ne0_k > 0) {
            kv_tier_zero_row_dev((uint8_t *) gather_k_f16, ne0_k * (int64_t) sizeof(half), lane, 32);
        }
        if (gather_v_f16 != nullptr && ne0_v > 0) {
            kv_tier_zero_row_dev((uint8_t *) gather_v_f16, ne0_v * (int64_t) sizeof(half), lane, 32);
        }
        return;
    }

    const int32_t r    = warp_id - 1;
    const int32_t u    = r / page_size;
    const int32_t off  = r - u * page_size;
    const int32_t p    = gather_pages[u];
    const int64_t cell = (int64_t) p * page_size + off;
    const int64_t dst_row = 1 + (int64_t) r;

    half * dst_k = (half *) ((uint8_t *) gather_k_f16 + dst_row * gather_k_nb1);
    half * dst_v = gather_v_f16 != nullptr ? (half *) ((uint8_t *) gather_v_f16 + dst_row * gather_v_nb1) : nullptr;

    if (cell < 0 || cell >= kv_size) {
        if (gather_k_f16 != nullptr && ne0_k > 0) {
            kv_tier_zero_row_dev((uint8_t *) dst_k, ne0_k * (int64_t) sizeof(half), lane, 32);
        }
        if (dst_v != nullptr && ne0_v > 0) {
            kv_tier_zero_row_dev((uint8_t *) dst_v, ne0_v * (int64_t) sizeof(half), lane, 32);
        }
        return;
    }

    int64_t stage_row = -1;
    if (stage_k != nullptr && contig_host_start >= 0 && n_stage_tokens > 0) {
        if (cell >= contig_host_start && cell < contig_host_start + n_stage_tokens) {
            stage_row = cell - contig_host_start;
        }
    }

    if (gather_k_f16 != nullptr && ne0_k > 0) {
        const uint8_t * src_k = (stage_row >= 0)
                ? (stage_k + stage_row * stage_k_nb1)
                : (dev_host_k + cell * host_k_nb1);
        kv_tier_dequant_row_to_f16(dst_k, src_k, ne0_k, type_k, &smem_q8[warp_in_block][0], lane);
    }
    if (dst_v != nullptr && ne0_v > 0) {
        const uint8_t * src_v = (stage_row >= 0 && stage_v != nullptr)
                ? (stage_v + stage_row * stage_v_nb1)
                : (dev_host_v + cell * host_v_nb1);
        kv_tier_dequant_row_to_f16(dst_v, src_v, ne0_v, type_v, &smem_q8[warp_in_block][0], lane);
    }
}

template <typename idx_t>
static __global__ void kv_tier_map_indices_kernel(
        const idx_t * __restrict__ in_idxs,
        idx_t * __restrict__ out_idxs,
        const int64_t n_elem,
        const int32_t page_size,
        const int32_t * __restrict__ meta) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elem) {
        return;
    }
    const idx_t cell = in_idxs[i];
    if (cell < 0) {
        out_idxs[i] = (idx_t) -1;
        return;
    }
    const int32_t n_pages = meta[0];
    const int64_t p64 = (int64_t) cell / page_size;
    if (p64 < 0 || p64 >= n_pages) {
        out_idxs[i] = (idx_t) -1;
        return;
    }
    const int32_t s = meta[8 + p64];
    const int64_t off = (int64_t) cell - p64 * page_size;
    out_idxs[i] = s >= 0 ? (idx_t) ((int64_t) s * page_size + off) : (idx_t) -1;
}

static __global__ void kv_tier_writeback_kernel(
        const int64_t * __restrict__ host_idxs,
        const int64_t * __restrict__ slot_idxs,
        const int64_t n_tokens,
        const uint8_t * __restrict__ vram_k,
        const uint8_t * __restrict__ vram_v,
        uint8_t * __restrict__ dev_host_k,
        uint8_t * __restrict__ dev_host_v,
        const int64_t kv_size,
        const int64_t k_row_bytes,
        const int64_t v_row_bytes,
        const int64_t vram_k_nb1,
        const int64_t vram_v_nb1,
        const int64_t host_k_nb1,
        const int64_t host_v_nb1) {
    const int64_t t = (int64_t) blockIdx.x;
    if (t >= n_tokens) {
        return;
    }
    const int64_t h_row = host_idxs[t];
    const int64_t v_row = slot_idxs[t];
    if (h_row < 0 || h_row >= kv_size || v_row < 0) {
        return;
    }
    if (dev_host_k != nullptr && k_row_bytes > 0) {
        kv_tier_copy_row_dev(
            dev_host_k + h_row * host_k_nb1,
            vram_k + v_row * vram_k_nb1,
            k_row_bytes, (int) threadIdx.x, (int) blockDim.x);
    }
    if (dev_host_v != nullptr && vram_v != nullptr && v_row_bytes > 0) {
        kv_tier_copy_row_dev(
            dev_host_v + h_row * host_v_nb1,
            vram_v + v_row * vram_v_nb1,
            v_row_bytes, (int) threadIdx.x, (int) blockDim.x);
    }
}

static void * kv_tier_get_dev_host_ptr(void * host_ptr) {
    if (host_ptr == nullptr) {
        return nullptr;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    cudaPointerAttributes attr{};
    cudaError_t err = cudaPointerGetAttributes(&attr, host_ptr);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (attr.type == cudaMemoryTypeHost && attr.devicePointer != nullptr) {
        return attr.devicePointer;
    }
    return nullptr;
#else
    return host_ptr;
#endif
}

static void kv_tier_resolve_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int32_t submode   = ggml_get_op_params_i32(dst, 1);
    const int32_t page_size = ggml_get_op_params_i32(dst, 2);
    const int32_t flags     = ggml_get_op_params_i32(dst, 3);

    uint64_t host_k_addr = 0;
    uint64_t host_v_addr = 0;
    int64_t  kv_size     = 0;
    int64_t  host_k_nb1  = 0;
    int64_t  host_v_nb1  = 0;
    uint64_t plan_addr   = 0;
    std::memcpy(&host_k_addr, &dst->op_params[4],  sizeof(uint64_t));
    std::memcpy(&host_v_addr, &dst->op_params[6],  sizeof(uint64_t));
    std::memcpy(&kv_size,     &dst->op_params[8],  sizeof(int64_t));
    std::memcpy(&host_k_nb1,  &dst->op_params[10], sizeof(int64_t));
    std::memcpy(&host_v_nb1,  &dst->op_params[12], sizeof(int64_t));
    std::memcpy(&plan_addr,   &dst->op_params[14], sizeof(uint64_t));

    const ggml_tensor * in_idxs = dst->src[0];
    const ggml_tensor * vram_k  = dst->src[1];
    const ggml_tensor * vram_v  = dst->src[2];
    ggml_tensor       * meta    = dst->src[3];

    void * host_k_ptr = (void *) (uintptr_t) host_k_addr;
    void * host_v_ptr = (void *) (uintptr_t) host_v_addr;
    void * dev_host_k = kv_tier_get_dev_host_ptr(host_k_ptr);
    void * dev_host_v = kv_tier_get_dev_host_ptr(host_v_ptr);

    const int64_t k_row_bytes = ggml_row_size(vram_k->type, vram_k->ne[0]);
    const bool has_v = (vram_v != nullptr && vram_v != vram_k && host_v_ptr != nullptr);
    const int64_t v_row_bytes = has_v ? ggml_row_size(vram_v->type, vram_v->ne[0]) : 0;

    cudaStream_t stream = ctx.stream();
    kv_tier_dev_state & st = kv_tier_get_dev_state(ctx.device);

    bool capturing = false;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) {
        capturing = (cap_status != cudaStreamCaptureStatusNone);
    }
#endif

    const kv_tier_prefill_plan_hdr * plan_hdr = (const kv_tier_prefill_plan_hdr *) (uintptr_t) plan_addr;
    const bool plan_valid = (plan_hdr != nullptr && plan_hdr->magic == 0x4B5654504C414E31LL);

    if (submode == 1) {
        const ggml_tensor * slot_idxs = dst->src[4];
        const int64_t n_tokens = ggml_nelements(in_idxs);
        if (n_tokens <= 0) {
            return;
        }
        const bool use_stage          = ((flags >> 16) & 1) != 0;
        const int  ping               = (flags >> 17) & 1;
        const bool is_last_tier_layer = ((flags >> 18) & 1) != 0;

        if (use_stage && !capturing) {
            kv_tier_wait_unstage_slot(st, stream, 1 - ping, false);

            GGML_ASSERT(in_idxs->type == GGML_TYPE_I64);
            kv_tier_invalidate_pages_kernel<<<1, 256, 0, stream>>>(
                (const int64_t *) in_idxs->data, n_tokens, page_size, (int32_t *) meta->data);

            CUDA_CHECK(cudaEventRecord(st.ev_write_ready[ping], stream));
            CUDA_CHECK(cudaStreamWaitEvent(st.kv_copy_stream, st.ev_write_ready[ping], 0));

            if (plan_valid && plan_hdr->n_tokens == n_tokens && plan_hdr->runs_ptr != 0) {
                const int64_t * runs = (const int64_t *) (uintptr_t) plan_hdr->runs_ptr;
                for (int64_t r = 0; r < plan_hdr->n_runs; ++r) {
                    const int64_t h_row = runs[3 * r + 0];
                    const int64_t s_row = runs[3 * r + 1];
                    const int64_t len   = runs[3 * r + 2];
                    if (h_row < 0 || h_row + len > kv_size || s_row < 0 || len <= 0) {
                        continue;
                    }
                    if (host_k_ptr != nullptr && k_row_bytes > 0) {
                        CUDA_CHECK(cudaMemcpyAsync(
                            (uint8_t *) host_k_ptr + h_row * host_k_nb1,
                            (const uint8_t *) vram_k->data + s_row * (int64_t) vram_k->nb[1],
                            (size_t) len * (size_t) k_row_bytes,
                            cudaMemcpyDeviceToHost, st.kv_copy_stream));
                    }
                    if (has_v && v_row_bytes > 0) {
                        CUDA_CHECK(cudaMemcpyAsync(
                            (uint8_t *) host_v_ptr + h_row * host_v_nb1,
                            (const uint8_t *) vram_v->data + s_row * (int64_t) vram_v->nb[1],
                            (size_t) len * (size_t) v_row_bytes,
                            cudaMemcpyDeviceToHost, st.kv_copy_stream));
                    }
                }
            } else {
                // Fallback for standalone unit tests without host prefill plan
                std::vector<int64_t> h_cells(n_tokens);
                std::vector<int64_t> h_slots(n_tokens);
                GGML_ASSERT(slot_idxs && slot_idxs->type == GGML_TYPE_I64);
                CUDA_CHECK(cudaMemcpyAsync(h_cells.data(), in_idxs->data,   n_tokens * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(h_slots.data(), slot_idxs->data, n_tokens * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                int64_t i = 0;
                while (i < n_tokens) {
                    const int64_t c0 = h_cells[i];
                    const int64_t s0 = h_slots[i];
                    if (c0 < 0 || c0 >= kv_size || s0 < 0) { ++i; continue; }
                    int64_t j = i + 1;
                    while (j < n_tokens && h_cells[j] == c0 + (j - i) && h_slots[j] == s0 + (j - i) && h_cells[j] < kv_size) { ++j; }
                    const int64_t run_len = j - i;
                    if (host_k_ptr != nullptr && k_row_bytes > 0) {
                        CUDA_CHECK(cudaMemcpyAsync(
                            (uint8_t *) host_k_ptr + c0 * host_k_nb1,
                            (const uint8_t *) vram_k->data + s0 * (int64_t) vram_k->nb[1],
                            (size_t) run_len * (size_t) k_row_bytes,
                            cudaMemcpyDeviceToHost, st.kv_copy_stream));
                    }
                    if (has_v && v_row_bytes > 0) {
                        CUDA_CHECK(cudaMemcpyAsync(
                            (uint8_t *) host_v_ptr + c0 * host_v_nb1,
                            (const uint8_t *) vram_v->data + s0 * (int64_t) vram_v->nb[1],
                            (size_t) run_len * (size_t) v_row_bytes,
                            cudaMemcpyDeviceToHost, st.kv_copy_stream));
                    }
                    i = j;
                }
            }

            CUDA_CHECK(cudaEventRecord(st.ev_unstage_done[ping], st.kv_copy_stream));
            st.pending_unstage[ping] = true;

            if (is_last_tier_layer) {
                kv_tier_wait_unstage_slot(st, stream, ping, false);
            }
            return;
        }

        if ((!capturing && n_tokens >= 16) || dev_host_k == nullptr) {
            std::vector<int64_t> h_cells(n_tokens);
            std::vector<int64_t> h_slots(n_tokens);
            GGML_ASSERT(in_idxs->type == GGML_TYPE_I64 && slot_idxs->type == GGML_TYPE_I64);
            CUDA_CHECK(cudaMemcpyAsync(h_cells.data(), in_idxs->data,   n_tokens * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_slots.data(), slot_idxs->data, n_tokens * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            int64_t i = 0;
            while (i < n_tokens) {
                const int64_t c0 = h_cells[i];
                const int64_t s0 = h_slots[i];
                if (c0 < 0 || c0 >= kv_size || s0 < 0) {
                    ++i;
                    continue;
                }
                int64_t j = i + 1;
                while (j < n_tokens && h_cells[j] == c0 + (j - i) && h_slots[j] == s0 + (j - i) && h_cells[j] < kv_size) {
                    ++j;
                }
                const int64_t run_len = j - i;
                if (host_k_ptr != nullptr && k_row_bytes > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        (uint8_t *) host_k_ptr + c0 * host_k_nb1,
                        (const uint8_t *) vram_k->data + s0 * (int64_t) vram_k->nb[1],
                        (size_t) run_len * (size_t) k_row_bytes,
                        cudaMemcpyDeviceToHost, stream));
                }
                if (has_v && v_row_bytes > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        (uint8_t *) host_v_ptr + c0 * host_v_nb1,
                        (const uint8_t *) vram_v->data + s0 * (int64_t) vram_v->nb[1],
                        (size_t) run_len * (size_t) v_row_bytes,
                        cudaMemcpyDeviceToHost, stream));
                }
                i = j;
            }
            return;
        }

        // Graph-capturable zero-copy PCIe writeback for decode
        GGML_ASSERT(in_idxs->type == GGML_TYPE_I64 && slot_idxs->type == GGML_TYPE_I64);
        kv_tier_writeback_kernel<<<(unsigned int) n_tokens, 128, 0, stream>>>(
            (const int64_t *) in_idxs->data,
            (const int64_t *) slot_idxs->data,
            n_tokens,
            (const uint8_t *) vram_k->data,
            has_v ? (const uint8_t *) vram_v->data : nullptr,
            (uint8_t *) dev_host_k,
            has_v ? (uint8_t *) dev_host_v : nullptr,
            kv_size, k_row_bytes, v_row_bytes,
            (int64_t) vram_k->nb[1], has_v ? (int64_t) vram_v->nb[1] : 0,
            host_k_nb1, host_v_nb1);
        return;
    }

    if (submode == 3) {
        const int64_t n_elem = ggml_nelements(in_idxs);
        if (n_elem <= 0) {
            return;
        }
        GGML_ASSERT(in_idxs->type == GGML_TYPE_I32);
        GGML_ASSERT((dev_host_k != nullptr || host_k_ptr == nullptr) &&
                    "GGML_OP_KV_TIER_RESOLVE submode 3 requires pinned/UVA host KV buffer");

        const ggml_type type_k = (ggml_type) (flags & 0xFF);
        const ggml_type type_v = (ggml_type) ((flags >> 8) & 0xFF);
        const bool staged      = ((flags >> 16) & 1) != 0;
        const int  ping        = (flags >> 17) & 1;

        const ggml_tensor * stage_k = staged ? dst->src[4] : nullptr;
        const ggml_tensor * stage_v = staged ? dst->src[6] : nullptr;

        int64_t contig_start   = -1;
        int64_t n_stage_tokens = 0;
        if (staged) {
            kv_tier_wait_unstage_slot(st, stream, 1 - ping, capturing);
            if (plan_valid && plan_hdr->is_contig == 1 && plan_hdr->contig_host_start >= 0 && plan_hdr->n_tokens > 0) {
                contig_start   = plan_hdr->contig_host_start;
                n_stage_tokens = plan_hdr->n_tokens;
            } else {
                // Non-contiguous or standalone test without contig plan: ensure current ping D2H finished so host_k/v is complete
                kv_tier_wait_unstage_slot(st, stream, ping, capturing);
                stage_k = nullptr;
                stage_v = nullptr;
            }
        } else {
            kv_tier_wait_all_unstage(st, stream, capturing);
        }

        const int32_t n_pages         = (int32_t) ((kv_size + page_size - 1) / page_size);
        const int32_t max_gather_rows = (int32_t) vram_k->ne[1];
        const int32_t max_emit_pages  = std::max<int32_t>(0, (max_gather_rows - 1) / page_size);
        const int32_t max_unique_cap  = std::min<int32_t>(n_pages, (int32_t) std::min<int64_t>(n_elem, INT32_MAX));

        ggml_cuda_pool_alloc<int32_t> d_page_seen(ctx.pool(), size_t(n_pages));
        ggml_cuda_pool_alloc<int32_t> d_num_unique(ctx.pool(), 1);
        ggml_cuda_pool_alloc<int32_t> d_unique_in(ctx.pool(), size_t(std::max<int32_t>(1, max_unique_cap)));
        ggml_cuda_pool_alloc<int32_t> d_unique_sorted(ctx.pool(), size_t(std::max<int32_t>(1, max_unique_cap)));
        ggml_cuda_pool_alloc<int32_t> d_page_to_compact(ctx.pool(), size_t(n_pages));

        CUDA_CHECK(cudaMemsetAsync(d_page_seen.get(), 0, size_t(n_pages) * sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_num_unique.get(), 0, sizeof(int32_t), stream));

        const int64_t dedup_blocks = (n_elem + 255) / 256;
        kv_tier_dedup_unique_pages_kernel<<<(unsigned int) dedup_blocks, 256, 0, stream>>>(
            (const int32_t *) in_idxs->data, n_elem, kv_size, page_size, n_pages, max_unique_cap,
            d_page_seen.get(), d_num_unique.get(), d_unique_in.get());

        int32_t n_unique = 0;
        CUDA_CHECK(cudaMemcpyAsync(&n_unique, d_num_unique.get(), sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (n_unique > max_unique_cap) {
            n_unique = max_unique_cap;
        }
        const int32_t n_emit_pages = std::min<int32_t>(n_unique, max_emit_pages);
        if (n_unique > max_emit_pages) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                GGML_LOG_WARN("kv_tier submode=3: n_unique (%d) * page_size (%d) + 1 exceeds max_gather_rows (%d); clamping\n",
                        n_unique, page_size, max_gather_rows);
            }
        }

        const int32_t * gather_pages_ptr = d_unique_sorted.get();
        int32_t n_gather_pages           = n_emit_pages;

#ifdef GGML_CUDA_USE_CUB
        if (n_unique > 1) {
            int end_bit = 1;
            while ((1 << end_bit) < n_pages && end_bit < 31) {
                ++end_bit;
            }
            size_t temp_bytes = 0;
            CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
                nullptr, temp_bytes, d_unique_in.get(), d_unique_sorted.get(), n_unique, 0, end_bit, stream));
            ggml_cuda_pool_alloc<uint8_t> d_sort_tmp(ctx.pool(), std::max<size_t>(1, temp_bytes));
            CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
                d_sort_tmp.get(), temp_bytes, d_unique_in.get(), d_unique_sorted.get(), n_unique, 0, end_bit, stream));
        } else if (n_unique == 1) {
            CUDA_CHECK(cudaMemcpyAsync(d_unique_sorted.get(), d_unique_in.get(), sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
        }

        bool gap_bridge = false;
        if (const char * env = std::getenv("BEEHIVE_KV_GAP_BRIDGE")) {
            gap_bridge = (std::strcmp(env, "1") == 0);
        }

        ggml_cuda_pool_alloc<int32_t> d_gap_add(ctx.pool(), gap_bridge && n_emit_pages > 1 ? size_t(n_emit_pages) : 1);
        ggml_cuda_pool_alloc<int32_t> d_gap_prefix(ctx.pool(), gap_bridge && n_emit_pages > 1 ? size_t(n_emit_pages) : 1);
        ggml_cuda_pool_alloc<int32_t> d_gather_bridged(ctx.pool(), gap_bridge && n_emit_pages > 1 ? size_t(max_emit_pages) : 1);

        bool did_bridge = false;
        if (gap_bridge && n_emit_pages > 1 && n_emit_pages * 2 <= max_emit_pages) {
            const int32_t p_blocks = (n_emit_pages + 255) / 256;
            kv_tier_compute_gap_add_kernel<<<(unsigned int) p_blocks, 256, 0, stream>>>(
                d_unique_sorted.get(), n_emit_pages, d_gap_add.get());
            size_t scan_bytes = 0;
            CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
                nullptr, scan_bytes, d_gap_add.get(), d_gap_prefix.get(), n_emit_pages, stream));
            ggml_cuda_pool_alloc<uint8_t> d_scan_tmp(ctx.pool(), std::max<size_t>(1, scan_bytes));
            CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
                d_scan_tmp.get(), scan_bytes, d_gap_add.get(), d_gap_prefix.get(), n_emit_pages, stream));

            int32_t last_add = 0, last_pre = 0;
            CUDA_CHECK(cudaMemcpyAsync(&last_add, d_gap_add.get() + n_emit_pages - 1, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(&last_pre, d_gap_prefix.get() + n_emit_pages - 1, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const int32_t total_bridged = n_emit_pages + last_pre + last_add;
            if (total_bridged <= max_emit_pages) {
                const int32_t u_blocks = (n_unique + 255) / 256;
                kv_tier_emit_bridged_pages_kernel<<<(unsigned int) u_blocks, 256, 0, stream>>>(
                    d_unique_sorted.get(), d_gap_add.get(), d_gap_prefix.get(),
                    n_unique, n_emit_pages, page_size, d_gather_bridged.get(), d_page_to_compact.get());
                gather_pages_ptr = d_gather_bridged.get();
                n_gather_pages   = total_bridged;
                did_bridge       = true;
            }
        }
        if (!did_bridge && n_unique > 0) {
            const int32_t u_blocks = (n_unique + 255) / 256;
            kv_tier_build_compact_map_kernel<<<(unsigned int) u_blocks, 256, 0, stream>>>(
                d_unique_sorted.get(), n_unique, n_emit_pages, page_size, d_page_to_compact.get());
        }
#else
        if (n_unique > 0) {
            std::vector<int32_t> h_u(n_unique);
            CUDA_CHECK(cudaMemcpyAsync(h_u.data(), d_unique_in.get(), size_t(n_unique) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::sort(h_u.begin(), h_u.end());
            CUDA_CHECK(cudaMemcpyAsync(d_unique_sorted.get(), h_u.data(), size_t(n_unique) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            const int32_t u_blocks = (n_unique + 255) / 256;
            kv_tier_build_compact_map_kernel<<<(unsigned int) u_blocks, 256, 0, stream>>>(
                d_unique_sorted.get(), n_unique, n_emit_pages, page_size, d_page_to_compact.get());
        }
#endif

        kv_tier_remap_kv_rows_kernel<<<(unsigned int) dedup_blocks, 256, 0, stream>>>(
            (const int32_t *) in_idxs->data, (int32_t *) dst->data,
            n_elem, kv_size, page_size, max_gather_rows, d_page_to_compact.get());

        const int32_t n_emit_rows = n_gather_pages * page_size;
        const int32_t total_warps = 1 + n_emit_rows;
        constexpr int WARPS_PER_BLOCK = 8;
        const int32_t gather_blocks = (total_warps + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        kv_tier_gather_f16_kernel<<<(unsigned int) gather_blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
            gather_pages_ptr, n_gather_pages, page_size, kv_size,
            contig_start, n_stage_tokens,
            stage_k ? (const uint8_t *) stage_k->data : nullptr,
            stage_v ? (const uint8_t *) stage_v->data : nullptr,
            stage_k ? (int64_t) stage_k->nb[1] : 0,
            stage_v ? (int64_t) stage_v->nb[1] : 0,
            (const uint8_t *) dev_host_k,
            has_v ? (const uint8_t *) dev_host_v : nullptr,
            host_k_nb1, host_v_nb1,
            (half *) vram_k->data,
            has_v ? (half *) vram_v->data : nullptr,
            (int64_t) vram_k->nb[1],
            has_v ? (int64_t) vram_v->nb[1] : 0,
            vram_k->ne[0],
            has_v ? vram_v->ne[0] : 0,
            type_k, type_v);
        return;
    }

    // submode 0 (write-alloc) or submode 2 (read-resolve)
    const int64_t n_elem = ggml_nelements(in_idxs);
    if (n_elem <= 0) {
        return;
    }

    kv_tier_wait_all_unstage(st, stream, capturing);

    GGML_ASSERT((dev_host_k != nullptr || host_k_ptr == nullptr) &&
                "GGML_OP_KV_TIER_RESOLVE requires pinned/UVA host KV buffer");

    int32_t * meta_ptr = (int32_t *) meta->data;
    kv_tier_begin_resolve_kernel<<<1, 256, 0, stream>>>(meta_ptr);

    const int64_t dedup_blocks = (n_elem + 255) / 256;
    if (in_idxs->type == GGML_TYPE_I64) {
        kv_tier_dedup_misses_kernel<int64_t><<<(unsigned int) dedup_blocks, 256, 0, stream>>>(
            (const int64_t *) in_idxs->data, n_elem, page_size, meta_ptr);
    } else {
        kv_tier_dedup_misses_kernel<int32_t><<<(unsigned int) dedup_blocks, 256, 0, stream>>>(
            (const int32_t *) in_idxs->data, n_elem, page_size, meta_ptr);
    }

    const int32_t load_blocks = (int32_t) std::min<int64_t>(256, std::max<int64_t>(1, n_elem));
#ifdef GGML_CUDA_USE_CUB
    kv_tier_clock_select_kernel<<<1, 1024, 0, stream>>>(meta_ptr);
    kv_tier_load_misses_kernel<<<(unsigned int) load_blocks, 256, 0, stream>>>(
        meta_ptr,
        (uint8_t *) vram_k->data,
        has_v ? (uint8_t *) vram_v->data : nullptr,
        (const uint8_t *) dev_host_k,
        has_v ? (const uint8_t *) dev_host_v : nullptr,
        kv_size, k_row_bytes, v_row_bytes,
        (int64_t) vram_k->nb[1], has_v ? (int64_t) vram_v->nb[1] : 0,
        host_k_nb1, host_v_nb1, page_size);
#else
    kv_tier_alloc_and_load_kernel<<<(unsigned int) load_blocks, 128, 0, stream>>>(
        meta_ptr,
        (uint8_t *) vram_k->data,
        has_v ? (uint8_t *) vram_v->data : nullptr,
        (const uint8_t *) dev_host_k,
        has_v ? (const uint8_t *) dev_host_v : nullptr,
        kv_size, k_row_bytes, v_row_bytes,
        (int64_t) vram_k->nb[1], has_v ? (int64_t) vram_v->nb[1] : 0,
        host_k_nb1, host_v_nb1, page_size);
#endif

    if (in_idxs->type == GGML_TYPE_I64) {
        kv_tier_map_indices_kernel<int64_t><<<(unsigned int) dedup_blocks, 256, 0, stream>>>(
            (const int64_t *) in_idxs->data, (int64_t *) dst->data, n_elem, page_size, meta_ptr);
    } else {
        kv_tier_map_indices_kernel<int32_t><<<(unsigned int) dedup_blocks, 256, 0, stream>>>(
            (const int32_t *) in_idxs->data, (int32_t *) dst->data, n_elem, page_size, meta_ptr);
    }
}

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int32_t mode = ggml_get_op_params_i32(dst, 0);
    if (mode == 1) {
        top_k_rows_cuda(ctx, dst);
        return;
    }
    if (mode == 2) {
        kv_rows_mask_cuda(ctx, dst);
        return;
    }
    if (mode == 3) {
        kv_rows_tail_mask_cuda(ctx, dst);
        return;
    }
    if (mode == 4) {
        kv_tier_resolve_cuda(ctx, dst);
        return;
    }
    switch (dst->type) {
        case GGML_TYPE_F16:
            top_k_mask_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_mask_cuda<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}
