#pragma once

#include "common.cuh"
#include "dequantize.cuh"
#include "convert.cuh"

#include <cfloat>
#include <cstdint>

static constexpr int GGML_CUDA_LOUVER_GROUP_SIZE     = 64;
static constexpr int GGML_CUDA_LOUVER_EMBD           = 128;
static constexpr int GGML_CUDA_LOUVER_RADIX_T        = 512;
static constexpr int GGML_CUDA_LOUVER_RADIX_WARPS    = GGML_CUDA_LOUVER_RADIX_T / 32;
static constexpr int GGML_CUDA_LOUVER_RADIX_BINS     = 4096;
static constexpr int GGML_CUDA_LOUVER_RADIX_MAX_CAND = 2048;

struct ggml_cuda_louver_group_bound {
    half  centroid[GGML_CUDA_LOUVER_EMBD];
    float radius;
    float norm_c;
};

union ggml_cuda_louver_radix_smem {
    uint32_t hist[GGML_CUDA_LOUVER_RADIX_BINS];      // 16,384 B (Pass 0)
    uint32_t ckey[GGML_CUDA_LOUVER_RADIX_MAX_CAND];  //  8,192 B (Pass 1+)
};

static __device__ __forceinline__ uint32_t ggml_cuda_louver_float_to_ordered(float f) {
    uint32_t bits = __float_as_uint(f);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

static __device__ __forceinline__ float ggml_cuda_louver_ordered_to_float(uint32_t ord) {
    uint32_t bits = (ord & 0x80000000u) ? (ord & 0x7fffffffu) : ~ord;
    return __uint_as_float(bits);
}

// Single-pass 64-key group bound builder: each warp holds its <=16 rows in float4 registers
// so K is read from global memory once instead of twice.
template <ggml_type TYPE_K>
static __global__ void louver_build_bounds_kernel(
        const char * __restrict__ K,
        ggml_cuda_louver_group_bound * __restrict__ bounds,
        int64_t n_kv,
        int64_t n_groups,
        int64_t start_group,
        size_t nbk2,
        size_t nbk3) {
    // 4 warps per block = 128 threads; each warp handles 32 lanes x 4 dims = 128 dims across <=16 rows.
    const int64_t g        = start_group + blockIdx.x;
    const int     i_stream = blockIdx.y;
    if (g >= n_groups) {
        return;
    }

    const int i_warp = threadIdx.y; // 0..3
    const int i_lane = threadIdx.x; // 0..31
    const int tid    = i_warp * 32 + i_lane;

    const int64_t start_kv = g * GGML_CUDA_LOUVER_GROUP_SIZE;
    const int64_t end_kv   = min(n_kv, start_kv + (int64_t) GGML_CUDA_LOUVER_GROUP_SIZE);
    const int     count    = (int) max((int64_t) 0, end_kv - start_kv);

    constexpr int ROWS_PER_WARP = GGML_CUDA_LOUVER_GROUP_SIZE / 4; // 16

    __shared__ float s_sum[4][GGML_CUDA_LOUVER_EMBD];
    __shared__ float s_c[GGML_CUDA_LOUVER_EMBD];
    __shared__ float s_max_r2[4];

    float4 k_regs[ROWS_PER_WARP];
    float4 sum4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int idx = 0; idx < ROWS_PER_WARP; ++idx) {
        const int r = i_warp + idx * 4;
        if (r < count) {
            const char * k_row = K + (start_kv + r) * nbk2 + i_stream * nbk3;
            float4 kv;
            if constexpr (TYPE_K == GGML_TYPE_F32) {
                kv = ((const float4 *) k_row)[i_lane];
            } else {
                constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                dequantize_k(k_row, &kv, i_lane * 4);
            }
            k_regs[idx] = kv;
            sum4.x += kv.x;
            sum4.y += kv.y;
            sum4.z += kv.z;
            sum4.w += kv.w;
        } else {
            k_regs[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    s_sum[i_warp][i_lane * 4 + 0] = sum4.x;
    s_sum[i_warp][i_lane * 4 + 1] = sum4.y;
    s_sum[i_warp][i_lane * 4 + 2] = sum4.z;
    s_sum[i_warp][i_lane * 4 + 3] = sum4.w;
    __syncthreads();

    ggml_cuda_louver_group_bound * dst = bounds + (size_t) i_stream * n_groups + g;
    const float inv_count = count > 0 ? (1.0f / (float) count) : 0.0f;

    float c_local = 0.0f;
    {
        const float total = s_sum[0][tid] + s_sum[1][tid] + s_sum[2][tid] + s_sum[3][tid];
        const half ch = __float2half(total * inv_count);
        dst->centroid[tid] = ch;
        c_local = __half2float(ch);
        s_c[tid] = c_local;
    }
    __syncthreads();

    float c2_part = warp_reduce_sum<32>(c_local * c_local);
    if (i_lane == 0) {
        s_sum[i_warp][0] = c2_part;
    }
    __syncthreads();

    const float4 c4 = ((const float4 *) s_c)[i_lane];
    float max_r2 = 0.0f;
#pragma unroll
    for (int idx = 0; idx < ROWS_PER_WARP; ++idx) {
        const int r = i_warp + idx * 4;
        if (r < count) {
            const float4 kv = k_regs[idx];
            const float dx = kv.x - c4.x;
            const float dy = kv.y - c4.y;
            const float dz = kv.z - c4.z;
            const float dw = kv.w - c4.w;
            float d2 = dx * dx + dy * dy + dz * dz + dw * dw;
            d2 = warp_reduce_sum<32>(d2);
            if (i_lane == 0 && d2 > max_r2) {
                max_r2 = d2;
            }
        }
    }
    if (i_lane == 0) {
        s_max_r2[i_warp] = max_r2;
    }
    __syncthreads();

    if (tid == 0) {
        const float n2 = s_sum[0][0] + s_sum[1][0] + s_sum[2][0] + s_sum[3][0];
        const float r2 = fmaxf(fmaxf(s_max_r2[0], s_max_r2[1]), fmaxf(s_max_r2[2], s_max_r2[3]));
        dst->norm_c = sqrtf(n2);
        dst->radius = sqrtf(r2);
    }
}

static __global__ void louver_q_norms_kernel(
        const float * __restrict__ Q,
        float * __restrict__ q_norms,
        int n_head,
        int n_batch,
        int n_stream,
        size_t nbq1,
        size_t nbq2,
        size_t nbq3) {
    const int i_head   = blockIdx.x;
    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_lane   = threadIdx.x;

    const float4 qv = *(const float4 *) ((const char *) Q +
        i_head * nbq1 + i_batch * nbq2 + i_stream * nbq3 + i_lane * sizeof(float4));
    float n2 = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
    n2 = warp_reduce_sum<32>(n2);
    if (i_lane == 0) {
        q_norms[((size_t) i_stream * n_batch + i_batch) * n_head + i_head] = sqrtf(n2);
    }
}

template <bool IMPLICIT_MASK = false>
static __global__ void louver_eval_bounds_kernel(
        const float * __restrict__ Q,
        const float * __restrict__ W,
        const half  * __restrict__ M,
        const ggml_cuda_louver_group_bound * __restrict__ bounds,
        const float * __restrict__ q_norms,
        float * __restrict__ U_out,
        int n_head,
        int n_batch,
        int n_stream,
        int64_t n_kv,
        int64_t n_groups,
        size_t nbq1,
        size_t nbq2,
        size_t nbq3,
        size_t nbw1,
        size_t nbw3,
        size_t nbm1,
        size_t nbm3,
        int64_t nem3,
        float eps_guard) {
    // 4 warps per block = 4 groups per block
    const int g        = blockIdx.x * 4 + threadIdx.y;
    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    if (g >= n_groups) {
        return;
    }

    const int i_lane = threadIdx.x;
    const int start_kv = g * GGML_CUDA_LOUVER_GROUP_SIZE;
    const size_t out_idx = ((size_t) i_stream * n_batch + i_batch) * n_groups + g;

    if constexpr (IMPLICIT_MASK) {
        const int2 rng = *(const int2 *) ((const char *) M + (size_t) i_batch * nbm1 + (i_stream % nem3) * nbm3);
        const int end_kv = (int) min((int64_t) (start_kv + GGML_CUDA_LOUVER_GROUP_SIZE), n_kv);
        if (max(start_kv, rng.x) >= min(end_kv, rng.y)) {
            if (i_lane == 0) {
                U_out[out_idx] = -INFINITY;
            }
            return;
        }
    } else {
        const half * m_base = (const half *) ((const char *) M + i_batch * nbm1 + (i_stream % nem3) * nbm3);
        bool vis = false;
        if (start_kv + i_lane < n_kv && __half2float(m_base[start_kv + i_lane]) > -INFINITY) {
            vis = true;
        }
        if (start_kv + 32 + i_lane < n_kv && __half2float(m_base[start_kv + 32 + i_lane]) > -INFINITY) {
            vis = true;
        }
        const unsigned vis_mask = __ballot_sync(GGML_CUDA_FULL_THREAD_MASK, vis);
        if (vis_mask == 0u) {
            if (i_lane == 0) {
                U_out[out_idx] = -INFINITY;
            }
            return;
        }
    }

    const ggml_cuda_louver_group_bound * b = bounds + (size_t) i_stream * n_groups + g;
    const half2 * c_h2 = (const half2 *) b->centroid;
    const float2 c01 = __half22float2(c_h2[i_lane * 2 + 0]);
    const float2 c23 = __half22float2(c_h2[i_lane * 2 + 1]);
    const float radius = b->radius;
    const float norm_c = b->norm_c;

    const char  * q_base = (const char *) Q + i_batch * nbq2 + i_stream * nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch * nbw1 + i_stream * nbw3);
    const float * qn_base = q_norms + ((size_t) i_stream * n_batch + i_batch) * n_head;

    float U_acc = 0.0f;
    for (int h = 0; h < n_head; ++h) {
        const float4 qv = *(const float4 *) (q_base + h * nbq1 + i_lane * sizeof(float4));
        float dot = qv.x * c01.x + qv.y * c01.y + qv.z * c23.x + qv.w * c23.y;
        dot = warp_reduce_sum<32, true>(dot);
        if (i_lane == 0) {
            const float qn = qn_base[h];
            const float w  = w_base[h];
            const float eps_h = qn * (radius + eps_guard * (norm_c + radius)) + 1e-6f;
            const float val = (w >= 0.0f) ? fmaxf(0.0f, dot + eps_h) : fmaxf(0.0f, dot - eps_h);
            U_acc += w * val;
        }
    }

    if (i_lane == 0) {
        U_out[out_idx] = U_acc + 1e-4f * fabsf(U_acc) + 1e-5f;
    }
}

template <int N_HEAD>
static __global__ void louver_eval_bounds_tiled_kernel(
        const float * __restrict__ Q,
        const float * __restrict__ W,
        const half  * __restrict__ M,
        const ggml_cuda_louver_group_bound * __restrict__ bounds,
        const float * __restrict__ q_norms,
        float * __restrict__ U_out,
        bool implicit_mask,
        int n_batch,
        int n_stream,
        int64_t n_kv,
        int64_t n_groups,
        size_t nbq1,
        size_t nbq2,
        size_t nbq3,
        size_t nbw1,
        size_t nbw3,
        size_t nbm1,
        size_t nbm3,
        int64_t nem3,
        float eps_guard) {
    constexpr int Q_TILE = 8;
    const int g        = blockIdx.x * 4 + threadIdx.y;
    const int q0       = blockIdx.y * Q_TILE;
    const int i_stream = blockIdx.z;
    const int n_qb     = min(Q_TILE, n_batch - q0);
    if (n_qb <= 0) {
        return;
    }

    const int i_lane = threadIdx.x;
    const int tid    = threadIdx.y * 32 + i_lane;
    const int start_kv = g * GGML_CUDA_LOUVER_GROUP_SIZE;
    const int end_kv   = (int) min((int64_t) (start_kv + GGML_CUDA_LOUVER_GROUP_SIZE), n_kv);

    __shared__ float4 s_q[Q_TILE][4][32];
    __shared__ float  s_w[Q_TILE][4];
    __shared__ float  s_qn[Q_TILE][4];
    __shared__ int2   s_rng[Q_TILE];

    if (implicit_mask && tid < n_qb) {
        s_rng[tid] = *(const int2 *) ((const char *) M + (size_t) (q0 + tid) * nbm1 + (i_stream % nem3) * nbm3);
    }
    __syncthreads();

    bool vis_arr[Q_TILE];
#pragma unroll
    for (int qb = 0; qb < Q_TILE; ++qb) {
        if (qb >= n_qb) {
            vis_arr[qb] = false;
        } else if (implicit_mask) {
            vis_arr[qb] = (g < n_groups) && (max(start_kv, s_rng[qb].x) < min(end_kv, s_rng[qb].y));
        } else {
            bool vis = false;
            if (g < n_groups) {
                const half * m_base = (const half *) ((const char *) M + (size_t) (q0 + qb) * nbm1 + (i_stream % nem3) * nbm3);
                if (start_kv + i_lane < n_kv && __half2float(m_base[start_kv + i_lane]) > -INFINITY) {
                    vis = true;
                }
                if (start_kv + 32 + i_lane < n_kv && __half2float(m_base[start_kv + 32 + i_lane]) > -INFINITY) {
                    vis = true;
                }
            }
            vis_arr[qb] = (__ballot_sync(GGML_CUDA_FULL_THREAD_MASK, vis) != 0u);
        }
    }

    float2 c01 = make_float2(0.0f, 0.0f);
    float2 c23 = make_float2(0.0f, 0.0f);
    float radius = 0.0f;
    float norm_c = 0.0f;
    if (g < n_groups) {
        const ggml_cuda_louver_group_bound * b = bounds + (size_t) i_stream * n_groups + g;
        const half2 * c_h2 = (const half2 *) b->centroid;
        c01 = __half22float2(c_h2[i_lane * 2 + 0]);
        c23 = __half22float2(c_h2[i_lane * 2 + 1]);
        radius = b->radius;
        norm_c = b->norm_c;
    }

    float U_acc[Q_TILE];
#pragma unroll
    for (int qb = 0; qb < Q_TILE; ++qb) {
        U_acc[qb] = 0.0f;
    }

    for (int h0 = 0; h0 < N_HEAD; h0 += 4) {
        const int n_q_elems = n_qb * 4 * 32;
        for (int i = tid; i < n_q_elems; i += 128) {
            const int qb = i >> 7;
            const int hh = (i >> 5) & 3;
            const int ln = i & 31;
            const char * q_base = (const char *) Q + (size_t) (q0 + qb) * nbq2 + (size_t) i_stream * nbq3;
            s_q[qb][hh][ln] = *(const float4 *) (q_base + (h0 + hh) * nbq1 + ln * sizeof(float4));
        }
        for (int i = tid; i < n_qb * 4; i += 128) {
            const int qb = i >> 2;
            const int hh = i & 3;
            const float * w_base  = (const float *) ((const char *) W + (size_t) (q0 + qb) * nbw1 + (size_t) i_stream * nbw3);
            const float * qn_base = q_norms + ((size_t) i_stream * n_batch + (q0 + qb)) * N_HEAD;
            s_w[qb][hh]  = w_base[h0 + hh];
            s_qn[qb][hh] = qn_base[h0 + hh];
        }
        __syncthreads();

        if (g < n_groups) {
#pragma unroll
            for (int qb = 0; qb < Q_TILE; ++qb) {
                if (vis_arr[qb]) {
#pragma unroll
                    for (int hh = 0; hh < 4; ++hh) {
                        const float4 qv = s_q[qb][hh][i_lane];
                        float dot = qv.x * c01.x + qv.y * c01.y + qv.z * c23.x + qv.w * c23.y;
                        dot = warp_reduce_sum<32, true>(dot);
                        if (i_lane == 0) {
                            const float qn = s_qn[qb][hh];
                            const float w  = s_w[qb][hh];
                            const float eps_h = qn * (radius + eps_guard * (norm_c + radius)) + 1e-6f;
                            const float val = (w >= 0.0f) ? fmaxf(0.0f, dot + eps_h) : fmaxf(0.0f, dot - eps_h);
                            U_acc[qb] += w * val;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (g < n_groups && i_lane == 0) {
        for (int qb = 0; qb < n_qb; ++qb) {
            const size_t out_idx = ((size_t) i_stream * n_batch + (q0 + qb)) * n_groups + g;
            U_out[out_idx] = vis_arr[qb] ? (U_acc[qb] + 1e-4f * fabsf(U_acc[qb]) + 1e-5f) : -INFINITY;
        }
    }
}

// 2-pass coalesced float4 12-bit radix + SMEM candidate-resolve k-th largest finite value (512 threads).
// Returns cut_ord such that count(v > -INF && ord(v) > cut_ord) < k <= count(v > -INF && ord(v) >= cut_ord).
static __device__ __forceinline__ uint32_t louver_block_radix_kth(
        const float * __restrict__ arr,
        int n,
        int k,
        ggml_cuda_louver_radix_smem & U,
        uint32_t * s_h2,
        int * s_wscan,
        int * s_scalars) {
    const int t    = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;

    const uintptr_t addr = reinterpret_cast<uintptr_t>(arr);
    int lead = (int) (((16u - (unsigned) (addr & 15u)) >> 2) & 3u);
    if (lead > n) {
        lead = n;
    }
    const int n4    = (n - lead) >> 2;
    const int tail0 = lead + (n4 << 2);
    const float4 * arr4 = reinterpret_cast<const float4 *>(arr + lead);

    // Pass 0: coalesced float4 12-bit histogram (bits 31..20, 4096 bins in 16 KiB SMEM).
#pragma unroll
    for (int i = t; i < GGML_CUDA_LOUVER_RADIX_BINS; i += GGML_CUDA_LOUVER_RADIX_T) {
        U.hist[i] = 0u;
    }
    __syncthreads();

    auto hist_add = [&](float v) {
        if (v > -INFINITY) {
            const uint32_t ord = ggml_cuda_louver_float_to_ordered(v);
            atomicAdd(&U.hist[ord >> 20], 1u);
        }
    };

    if (t < lead) {
        hist_add(arr[t]);
    }
    for (int i = t; i < n4; i += GGML_CUDA_LOUVER_RADIX_T) {
        const float4 v = arr4[i];
        hist_add(v.x);
        hist_add(v.y);
        hist_add(v.z);
        hist_add(v.w);
    }
    if (tail0 + t < n) {
        hist_add(arr[tail0 + t]);
    }
    __syncthreads();

    // Parallel descending scan of 4096 bins across 512 threads (8 bins/thread).
    int local = 0;
    const int base_desc = (GGML_CUDA_LOUVER_RADIX_BINS - 1) - 8 * t;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        local += (int) U.hist[base_desc - j];
    }
    int x = local;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(GGML_CUDA_FULL_THREAD_MASK, x, o);
        if (lane >= o) {
            x += y;
        }
    }
    if (lane == 31) {
        s_wscan[warp] = x;
    }
    __syncthreads();

    int prev = 0;
#pragma unroll
    for (int w2 = 0; w2 < GGML_CUDA_LOUVER_RADIX_WARPS; ++w2) {
        if (w2 < warp) {
            prev += s_wscan[w2];
        }
    }
    const int before_t = prev + x - local;
    const int after_t  = prev + x;
    if (before_t < k && (after_t >= k || t == GGML_CUDA_LOUVER_RADIX_T - 1)) {
        int cum = before_t;
        int found = base_desc - 7;
        int found_before = cum;
        int found_cnt = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int bin = base_desc - j;
            const int cnt = (int) U.hist[bin];
            if (cum + cnt >= k) {
                found = bin;
                found_before = cum;
                found_cnt = cnt;
                break;
            }
            cum += cnt;
        }
        s_scalars[0] = found;
        s_scalars[1] = found_before;
        s_scalars[2] = found_cnt;
    }
    __syncthreads();

    const uint32_t d0     = (uint32_t) s_scalars[0];
    const int      above0 = s_scalars[1];
    const int      eq0    = s_scalars[2];

    const int      shifts[3] = { 12, 4, 0 };
    const uint32_t masks[3]  = { 0xffu, 0xffu, 0x0fu };
    const uint32_t hmasks[3] = { 0xfff00000u, 0xfffff000u, 0xfffffff0u };

    // Pass 1: coalesced float4 compaction of bin d0 into SMEM + pure-SMEM 20-bit resolve.
    if (eq0 <= GGML_CUDA_LOUVER_RADIX_MAX_CAND) {
        if (t == 0) {
            s_scalars[3] = 0;
        }
        __syncthreads();

        auto push_cand = [&](float v) {
            if (v > -INFINITY) {
                const uint32_t ord = ggml_cuda_louver_float_to_ordered(v);
                if ((ord >> 20) == d0) {
                    const int p = atomicAdd(&s_scalars[3], 1);
                    if (p < GGML_CUDA_LOUVER_RADIX_MAX_CAND) {
                        U.ckey[p] = ord;
                    }
                }
            }
        };

        if (t < lead) {
            push_cand(arr[t]);
        }
        for (int i = t; i < n4; i += GGML_CUDA_LOUVER_RADIX_T) {
            const float4 v = arr4[i];
            push_cand(v.x);
            push_cand(v.y);
            push_cand(v.z);
            push_cand(v.w);
        }
        if (tail0 + t < n) {
            push_cand(arr[tail0 + t]);
        }
        __syncthreads();

        const int n_cand = s_scalars[3];
        if (n_cand <= GGML_CUDA_LOUVER_RADIX_MAX_CAND) {
            uint32_t prefix = d0 << 20;
            int above = above0;
#pragma unroll
            for (int pass = 0; pass < 3; ++pass) {
                const int      sh  = shifts[pass];
                const uint32_t mk  = masks[pass];
                const uint32_t hmk = hmasks[pass];
                if (t < 256) {
                    s_h2[t] = 0u;
                }
                __syncthreads();
                for (int i = t; i < n_cand; i += GGML_CUDA_LOUVER_RADIX_T) {
                    const uint32_t ord = U.ckey[i];
                    if ((ord & hmk) == prefix) {
                        atomicAdd(&s_h2[(ord >> sh) & mk], 1u);
                    }
                }
                __syncthreads();

                int rbin = 0, v = 0, sx = 0;
                if (t < 256) {
                    rbin = 255 - t;
                    v    = (int) s_h2[rbin];
                    sx   = v;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int sy = __shfl_up_sync(GGML_CUDA_FULL_THREAD_MASK, sx, o);
                        if (lane >= o) {
                            sx += sy;
                        }
                    }
                    if (lane == 31) {
                        s_wscan[warp] = sx;
                    }
                }
                __syncthreads();
                if (t < 256) {
                    int inc = sx;
#pragma unroll
                    for (int w2 = 0; w2 < 8; ++w2) {
                        if (w2 < warp) {
                            inc += s_wscan[w2];
                        }
                    }
                    const int bef = above + inc - v;
                    if (bef < k && (above + inc >= k || t == 255)) {
                        s_scalars[4] = rbin;
                        s_scalars[5] = bef;
                    }
                }
                __syncthreads();
                prefix |= ((uint32_t) s_scalars[4] << sh);
                above   = s_scalars[5];
            }
            return prefix;
        }
    }

    // Exact streaming fallback when >2048 elements fall in bin d0.
    uint32_t prefix = d0 << 20;
    int above = above0;
    for (int pass = 0; pass < 3; ++pass) {
        const int      sh  = shifts[pass];
        const uint32_t mk  = masks[pass];
        const uint32_t hmk = hmasks[pass];
        if (t < 256) {
            s_h2[t] = 0u;
        }
        __syncthreads();

        auto sub_add = [&](float v) {
            if (v > -INFINITY) {
                const uint32_t ord = ggml_cuda_louver_float_to_ordered(v);
                if ((ord & hmk) == prefix) {
                    atomicAdd(&s_h2[(ord >> sh) & mk], 1u);
                }
            }
        };

        if (t < lead) {
            sub_add(arr[t]);
        }
        for (int i = t; i < n4; i += GGML_CUDA_LOUVER_RADIX_T) {
            const float4 v = arr4[i];
            sub_add(v.x);
            sub_add(v.y);
            sub_add(v.z);
            sub_add(v.w);
        }
        if (tail0 + t < n) {
            sub_add(arr[tail0 + t]);
        }
        __syncthreads();

        int rbin = 0, v = 0, sx = 0;
        if (t < 256) {
            rbin = 255 - t;
            v    = (int) s_h2[rbin];
            sx   = v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int sy = __shfl_up_sync(GGML_CUDA_FULL_THREAD_MASK, sx, o);
                if (lane >= o) {
                    sx += sy;
                }
            }
            if (lane == 31) {
                s_wscan[warp] = sx;
            }
        }
        __syncthreads();
        if (t < 256) {
            int inc = sx;
#pragma unroll
            for (int w2 = 0; w2 < 8; ++w2) {
                if (w2 < warp) {
                    inc += s_wscan[w2];
                }
            }
            const int bef = above + inc - v;
            if (bef < k && (above + inc >= k || t == 255)) {
                s_scalars[4] = rbin;
                s_scalars[5] = bef;
            }
        }
        __syncthreads();
        prefix |= ((uint32_t) s_scalars[4] << sh);
        above   = s_scalars[5];
    }
    return prefix;
}

static __global__ void louver_select_pilot_kernel(
        const float * __restrict__ U_all,
        int * __restrict__ pilot_groups_all,
        uint8_t * __restrict__ is_pilot_all,
        int * __restrict__ pilot_slot_all,
        int * __restrict__ n_pilot_all,
        int n_groups,
        int m_pilot,
        int n_batch,
        int n_stream) {
    const int i_batch  = blockIdx.x;
    const int i_stream = blockIdx.y;
    const int query_id = i_stream * n_batch + i_batch;

    const float * U = U_all + (size_t) query_id * n_groups;
    int * pilot_groups = pilot_groups_all + (size_t) query_id * m_pilot;
    uint8_t * is_pilot = is_pilot_all + (size_t) query_id * n_groups;
    int * pilot_slot = pilot_slot_all ? (pilot_slot_all + (size_t) query_id * n_groups) : nullptr;

    __shared__ __align__(16) ggml_cuda_louver_radix_smem s_radix;
    __shared__ uint32_t s_h2[256];
    __shared__ int      s_wscan[GGML_CUDA_LOUVER_RADIX_WARPS];
    __shared__ int      s_scalars[8];
    __shared__ int      s_vis_count;
    __shared__ int      s_gt_count;
    __shared__ int      s_eq_cursor;

    if (threadIdx.x == 0) {
        s_vis_count = 0;
        s_gt_count = 0;
    }
    __syncthreads();

    int local_vis = 0;
    for (int g = threadIdx.x; g < n_groups; g += blockDim.x) {
        is_pilot[g] = 0;
        if (pilot_slot) {
            pilot_slot[g] = -1;
        }
        if (U[g] > -INFINITY) {
            ++local_vis;
        }
    }
    if (local_vis > 0) {
        atomicAdd(&s_vis_count, local_vis);
    }
    __syncthreads();

    const int n_vis = s_vis_count;
    if (n_vis == 0) {
        if (threadIdx.x == 0) {
            n_pilot_all[query_id] = 0;
        }
        return;
    }

    const int target = min(m_pilot, n_vis);
    const uint32_t cut_ord = louver_block_radix_kth(U, n_groups, target, s_radix, s_h2, s_wscan, s_scalars);

    for (int g = threadIdx.x; g < n_groups; g += blockDim.x) {
        const float u = U[g];
        if (u > -INFINITY && ggml_cuda_louver_float_to_ordered(u) > cut_ord) {
            const int pos = atomicAdd(&s_gt_count, 1);
            pilot_groups[pos] = g;
            is_pilot[g] = 1;
            if (pilot_slot) {
                pilot_slot[g] = pos;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        s_eq_cursor = s_gt_count;
    }
    __syncthreads();

    for (int g = threadIdx.x; g < n_groups; g += blockDim.x) {
        const float u = U[g];
        if (u > -INFINITY && ggml_cuda_louver_float_to_ordered(u) == cut_ord) {
            const int pos = atomicAdd(&s_eq_cursor, 1);
            if (pos < target) {
                pilot_groups[pos] = g;
                is_pilot[g] = 1;
                if (pilot_slot) {
                    pilot_slot[g] = pos;
                }
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        n_pilot_all[query_id] = target;
    }
}

template <int N_HEAD, ggml_type TYPE_K>
static __device__ __forceinline__ void louver_score_one_group(
        const float * __restrict__ Q,
        const char  * __restrict__ K,
        const float * __restrict__ W,
        const half  * __restrict__ M,
        float       * __restrict__ dst,
        bool implicit_mask,
        bool write_dst,
        int i_batch,
        int i_stream,
        int g,
        int64_t n_kv,
        size_t nb1, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3,
        int64_t nem3,
        float * __restrict__ pilot_scores_out,
        int pilot_slot,
        float * __restrict__ cand_scores_out,
        int   * __restrict__ cand_cols_out,
        int   * __restrict__ cand_count_ptr,
        int cand_cap,
        float tau_val) {
    // 8 warps per block = 256 threads, K_VECS_PER_BLOCK = 64 => 8 vectors per warp
    constexpr int K_VECS_PER_WARP  = 8;
    constexpr int WARPS_PER_BLOCK  = 8;
    constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * 32;
    constexpr int N_HEAD_INNER = N_HEAD <= 4 ? N_HEAD : (N_HEAD / 4);

    const int i_warp = threadIdx.y;
    const int i_lane = threadIdx.x;
    const int tid    = i_warp * 32 + i_lane;

    const int start_kv_block = g * K_VECS_PER_BLOCK;
    const int start_kv       = start_kv_block + i_warp * K_VECS_PER_WARP;

    const char  * q_base = (const char *) Q + i_batch * nbq2 + i_stream * nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch * nbw1 + i_stream * nbw3);

    float4 k_reg_f[K_VECS_PER_WARP];
    if constexpr (TYPE_K == GGML_TYPE_F32) {
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            const int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const float4 * k_base = (const float4 *) (K + i_kv * nbk2 + i_stream * nbk3);
                k_reg_f[k] = k_base[i_lane];
            } else {
                k_reg_f[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    } else {
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            const int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const void * k_base = (const void *) (K + i_kv * nbk2 + i_stream * nbk3);
                dequantize_k(k_base, &k_reg_f[k], i_lane * 4);
            } else {
                k_reg_f[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    }

    float score_k[K_VECS_PER_WARP] = { 0.0f };

    for (int i_head_0 = 0; i_head_0 < N_HEAD; i_head_0 += N_HEAD_INNER) {
        __shared__ float  w_shared[N_HEAD_INNER];
        __shared__ float4 q_shared_f[N_HEAD_INNER][GGML_CUDA_LOUVER_EMBD / 4];

        if (tid < N_HEAD_INNER) {
            w_shared[tid] = w_base[i_head_0 + tid];
        }

        constexpr int n_q = N_HEAD_INNER * (GGML_CUDA_LOUVER_EMBD / 4);
#pragma unroll
        for (int i_q = tid; i_q < n_q; i_q += THREADS_PER_BLOCK) {
            const int i_head_inner = i_q / (GGML_CUDA_LOUVER_EMBD / 4);
            const int i_head       = i_head_0 + i_head_inner;
            const int i_embd       = i_q % (GGML_CUDA_LOUVER_EMBD / 4);
            q_shared_f[i_head_inner][i_embd] = *(const float4 *) (q_base + i_head * nbq1 + i_embd * sizeof(float4));
        }
        __syncthreads();

        for (int i_head_inner = 0; i_head_inner < N_HEAD_INNER; ++i_head_inner) {
            const float w_val = w_shared[i_head_inner];
            float qk[K_VECS_PER_WARP] = { 0.0f };
            const float4 q_vec = q_shared_f[i_head_inner][i_lane];
#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                ggml_cuda_mad(qk[k], q_vec.x, k_reg_f[k].x);
                ggml_cuda_mad(qk[k], q_vec.y, k_reg_f[k].y);
                ggml_cuda_mad(qk[k], q_vec.z, k_reg_f[k].z);
                ggml_cuda_mad(qk[k], q_vec.w, k_reg_f[k].w);
            }
#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                float sum = warp_reduce_sum<32, true>(qk[k]);
                if (i_lane == 0) {
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score_k[k] += sum * w_val;
                }
            }
        }
        __syncthreads();
    }

    __shared__ float dst_shared[K_VECS_PER_BLOCK];
    if (i_lane == 0) {
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            dst_shared[i_warp * K_VECS_PER_WARP + k] = score_k[k];
        }
    }
    __syncthreads();

    if (tid < K_VECS_PER_BLOCK) {
        const int i_kv = start_kv_block + tid;
        float final_s = -INFINITY;
        if (i_kv < n_kv) {
            float mask_v = 0.0f;
            if (implicit_mask) {
                const int2 rng = *(const int2 *) ((const char *) M + (size_t) i_batch * nbm1 + (i_stream % nem3) * nbm3);
                mask_v = (i_kv >= rng.x && i_kv < rng.y) ? 0.0f : -INFINITY;
            } else {
                const half * m_base = (const half *) ((const char *) M + i_batch * nbm1 + (i_stream % nem3) * nbm3);
                mask_v = __half2float(m_base[i_kv]);
            }
            final_s = dst_shared[tid] + mask_v;
            if (write_dst && dst != nullptr) {
                float * dst_base = (float *) ((char *) dst + i_batch * nb1 + i_stream * nb3);
                dst_base[i_kv] = final_s;
            }
            if (cand_scores_out != nullptr && final_s >= tau_val && final_s > -INFINITY) {
                const int pos = atomicAdd(cand_count_ptr, 1);
                if (pos < cand_cap) {
                    cand_scores_out[pos] = final_s;
                    cand_cols_out[pos]   = i_kv;
                }
            }
        }
        if (pilot_scores_out != nullptr) {
            pilot_scores_out[pilot_slot * K_VECS_PER_BLOCK + tid] = final_s;
        }
    }
}

template <int N_HEAD, ggml_type TYPE_K>
static __global__ void louver_score_pilot_kernel(
        const float * __restrict__ Q,
        const char  * __restrict__ K,
        const float * __restrict__ W,
        const half  * __restrict__ M,
        float       * __restrict__ dst,
        bool implicit_mask,
        bool write_dst,
        const int   * __restrict__ pilot_groups_all,
        const int   * __restrict__ n_pilot_all,
        float       * __restrict__ pilot_scores_all,
        int m_pilot,
        int n_batch,
        int64_t n_kv,
        size_t nb1, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3,
        int64_t nem3) {
    const int p_slot   = blockIdx.x;
    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int query_id = i_stream * n_batch + i_batch;
    const int n_pilot  = n_pilot_all[query_id];
    const int tid = threadIdx.y * 32 + threadIdx.x;

    float * pilot_scores = pilot_scores_all + (size_t) query_id * m_pilot * GGML_CUDA_LOUVER_GROUP_SIZE;
    if (p_slot >= n_pilot) {
        if (tid < GGML_CUDA_LOUVER_GROUP_SIZE) {
            pilot_scores[p_slot * GGML_CUDA_LOUVER_GROUP_SIZE + tid] = -INFINITY;
        }
        return;
    }

    const int g = pilot_groups_all[(size_t) query_id * m_pilot + p_slot];
    louver_score_one_group<N_HEAD, TYPE_K>(
        Q, K, W, M, dst, implicit_mask, write_dst, i_batch, i_stream, g, n_kv,
        nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3,
        pilot_scores, p_slot, nullptr, nullptr, nullptr, 0, 0.0f);
}

static __global__ void louver_find_tau_kernel(
        const float * __restrict__ pilot_scores_all,
        const int   * __restrict__ n_pilot_all,
        float       * __restrict__ tau_all,
        int m_pilot,
        int n_top,
        int n_batch) {
    const int i_batch  = blockIdx.x;
    const int i_stream = blockIdx.y;
    const int query_id = i_stream * n_batch + i_batch;

    const int n_pilot = n_pilot_all[query_id];
    const int n_scores = n_pilot * GGML_CUDA_LOUVER_GROUP_SIZE;
    const float * scores = pilot_scores_all + (size_t) query_id * m_pilot * GGML_CUDA_LOUVER_GROUP_SIZE;

    __shared__ __align__(16) ggml_cuda_louver_radix_smem s_radix;
    __shared__ uint32_t s_h2[256];
    __shared__ int      s_wscan[GGML_CUDA_LOUVER_RADIX_WARPS];
    __shared__ int      s_scalars[8];
    __shared__ int      s_fin_count;
    if (threadIdx.x == 0) {
        s_fin_count = 0;
    }
    __syncthreads();

    int local_fin = 0;
    for (int i = threadIdx.x; i < n_scores; i += blockDim.x) {
        if (scores[i] > -INFINITY) {
            ++local_fin;
        }
    }
    if (local_fin > 0) {
        atomicAdd(&s_fin_count, local_fin);
    }
    __syncthreads();

    if (s_fin_count < n_top || n_top <= 0) {
        if (threadIdx.x == 0) {
            tau_all[query_id] = -INFINITY;
        }
        return;
    }

    const uint32_t cut_ord = louver_block_radix_kth(scores, n_scores, n_top, s_radix, s_h2, s_wscan, s_scalars);
    if (threadIdx.x == 0) {
        tau_all[query_id] = ggml_cuda_louver_ordered_to_float(cut_ord);
    }
}

static __global__ void louver_collect_pilot_cands_kernel(
        const int   * __restrict__ pilot_groups_all,
        const int   * __restrict__ n_pilot_all,
        const float * __restrict__ pilot_scores_all,
        const float * __restrict__ tau_all,
        float       * __restrict__ cand_scores_all,
        int         * __restrict__ cand_cols_all,
        int         * __restrict__ cand_counts,
        int m_pilot,
        int n_batch,
        int64_t n_kv,
        int cand_cap) {
    const int i_batch  = blockIdx.x;
    const int i_stream = blockIdx.y;
    const int query_id = i_stream * n_batch + i_batch;
    const float tau    = tau_all[query_id];
    if (tau == -INFINITY) {
        return;
    }

    const int n_pilot = n_pilot_all[query_id];
    const int * pilot_groups = pilot_groups_all + (size_t) query_id * m_pilot;
    const float * pilot_scores = pilot_scores_all + (size_t) query_id * m_pilot * GGML_CUDA_LOUVER_GROUP_SIZE;
    float * cand_scores = cand_scores_all + (size_t) query_id * cand_cap;
    int   * cand_cols   = cand_cols_all   + (size_t) query_id * cand_cap;
    int   * count_ptr   = cand_counts + query_id;

    const int tid = threadIdx.x;
    const int g_stride = blockDim.x / GGML_CUDA_LOUVER_GROUP_SIZE;
    const int p0 = tid / GGML_CUDA_LOUVER_GROUP_SIZE;
    const int lane64 = tid & (GGML_CUDA_LOUVER_GROUP_SIZE - 1);

    for (int p = p0; p < n_pilot; p += g_stride) {
        const int col = pilot_groups[p] * GGML_CUDA_LOUVER_GROUP_SIZE + lane64;
        const float val = pilot_scores[p * GGML_CUDA_LOUVER_GROUP_SIZE + lane64];
        if (col < n_kv && val >= tau && val > -INFINITY) {
            const int pos = atomicAdd(count_ptr, 1);
            if (pos < cand_cap) {
                cand_scores[pos] = val;
                cand_cols[pos]   = col;
            }
        }
    }
}

static __global__ void louver_filter_groups_kernel(
        const float   * __restrict__ U_all,
        const uint8_t * __restrict__ is_pilot_all,
        const float   * __restrict__ tau_all,
        int           * __restrict__ surv_groups_all,
        int           * __restrict__ n_surv_all,
        float         * __restrict__ dst,
        bool write_dst,
        bool skip_on_neg_inf_tau,
        int n_groups,
        int64_t n_kv,
        int n_batch,
        size_t nb1,
        size_t nb3) {
    const int g        = blockIdx.x * 4 + threadIdx.y;
    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    if (g >= n_groups) {
        return;
    }

    const int i_lane = threadIdx.x;
    const int query_id = i_stream * n_batch + i_batch;
    if (is_pilot_all[(size_t) query_id * n_groups + g] != 0) {
        return;
    }

    const float u   = U_all[(size_t) query_id * n_groups + g];
    const float tau = tau_all[query_id];
    if (skip_on_neg_inf_tau && tau == -INFINITY) {
        return;
    }

    // Strict inequality: only prune when U < tau (so ties at tau are ALWAYS retained).
    if (u > -INFINITY && u >= tau) {
        if (i_lane == 0) {
            const int pos = atomicAdd(&n_surv_all[query_id], 1);
            surv_groups_all[(size_t) query_id * n_groups + pos] = g;
        }
    } else if (write_dst && dst != nullptr) {
        float * dst_base = (float *) ((char *) dst + i_batch * nb1 + i_stream * nb3);
        const int k0 = g * GGML_CUDA_LOUVER_GROUP_SIZE + i_lane;
        const int k1 = k0 + 32;
        if (k0 < n_kv) { dst_base[k0] = -INFINITY; }
        if (k1 < n_kv) { dst_base[k1] = -INFINITY; }
    }
}

template <int N_HEAD, ggml_type TYPE_K>
static __global__ void louver_score_persistent_kernel(
        const float * __restrict__ Q,
        const char  * __restrict__ K,
        const float * __restrict__ W,
        const half  * __restrict__ M,
        float       * __restrict__ dst,
        bool implicit_mask,
        bool write_dst,
        const int   * __restrict__ surv_groups_all,
        const int   * __restrict__ n_surv_all,
        int         * __restrict__ cursor_all,
        const float * __restrict__ tau_all,
        float       * __restrict__ cand_scores_all,
        int         * __restrict__ cand_cols_all,
        int         * __restrict__ cand_counts,
        int cand_cap,
        int n_groups,
        int n_batch,
        int64_t n_kv,
        size_t nb1, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3,
        int64_t nem3) {
    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int query_id = i_stream * n_batch + i_batch;
    const int n_surv   = n_surv_all[query_id];
    const int * surv_groups = surv_groups_all + (size_t) query_id * n_groups;
    const int tid = threadIdx.y * 32 + threadIdx.x;

    float * cand_scores = cand_scores_all ? (cand_scores_all + (size_t) query_id * cand_cap) : nullptr;
    int   * cand_cols   = cand_cols_all   ? (cand_cols_all   + (size_t) query_id * cand_cap) : nullptr;
    int   * count_ptr   = cand_counts     ? (cand_counts + query_id) : nullptr;
    const float tau_val = tau_all         ? tau_all[query_id] : 0.0f;

    __shared__ int s_g;
    while (true) {
        if (tid == 0) {
            const int idx = atomicAdd(&cursor_all[query_id], 1);
            s_g = idx < n_surv ? surv_groups[idx] : -1;
        }
        __syncthreads();
        const int g = s_g;
        if (g < 0) {
            break;
        }
        louver_score_one_group<N_HEAD, TYPE_K>(
            Q, K, W, M, dst, implicit_mask, write_dst, i_batch, i_stream, g, n_kv,
            nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3,
            nullptr, 0, cand_scores, cand_cols, count_ptr, cand_cap, tau_val);
        __syncthreads();
    }
}

template <bool PILOT_MODE>
static __global__ void louver_build_tile_union_kernel(
        const float * __restrict__ U_all,
        const int   * __restrict__ pilot_slot_all,
        const float * __restrict__ tau_all,
        int2        * __restrict__ tile_work,
        int         * __restrict__ tile_counts,
        int n_groups,
        int n_batch,
        int n_qt,
        bool skip_on_neg_inf_tau) {
    const int g        = blockIdx.x * blockDim.x + threadIdx.x;
    const int qt       = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int tile_id  = i_stream * n_qt + qt;
    const int q0       = qt * OZAKI_TC_QT;
    const int n_q_tile = min(OZAKI_TC_QT, n_batch - q0);

    uint32_t mask = 0u;
    if (g < n_groups) {
        for (int r = 0; r < n_q_tile; ++r) {
            const int query_id = i_stream * n_batch + (q0 + r);
            if constexpr (PILOT_MODE) {
                if (pilot_slot_all[(size_t) query_id * n_groups + g] >= 0) {
                    mask |= (1u << r);
                }
            } else {
                const float tau = tau_all[query_id];
                if (skip_on_neg_inf_tau && tau == -INFINITY) {
                    continue;
                }
                if (pilot_slot_all[(size_t) query_id * n_groups + g] < 0) {
                    const float u = U_all[(size_t) query_id * n_groups + g];
                    if (u > -INFINITY && u >= tau) {
                        mask |= (1u << r);
                    }
                }
            }
        }
    }

    const unsigned active_lanes = __ballot_sync(GGML_CUDA_FULL_THREAD_MASK, mask != 0u);
    if (active_lanes == 0u) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const int leader = __ffs(active_lanes) - 1;
    int warp_base = 0;
    if (lane == leader) {
        warp_base = atomicAdd(&tile_counts[tile_id], __popc(active_lanes));
    }
    warp_base = __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, warp_base, leader);
    if (mask != 0u) {
        const unsigned lower_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
        const int pos = warp_base + __popc(active_lanes & lower_mask);
        tile_work[(size_t) tile_id * n_groups + pos] = make_int2(g, (int) mask);
    }
}

static __global__ void louver_filter_pruned_ozaki_kernel(
        const float * __restrict__ U_all,
        const int   * __restrict__ pilot_slot_all,
        const float * __restrict__ tau_all,
        float       * __restrict__ dst,
        int n_groups,
        int64_t n_kv,
        int n_batch,
        size_t nb1,
        size_t nb3) {
    const int g        = blockIdx.x * 4 + threadIdx.y;
    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    if (g >= n_groups) {
        return;
    }
    const int query_id = i_stream * n_batch + i_batch;
    if (pilot_slot_all[(size_t) query_id * n_groups + g] >= 0) {
        return;
    }
    const float u   = U_all[(size_t) query_id * n_groups + g];
    const float tau = tau_all[query_id];
    if (u > -INFINITY && u >= tau) {
        return;
    }
    const int i_lane = threadIdx.x;
    float * dst_base = (float *) ((char *) dst + (size_t) i_batch * nb1 + (size_t) i_stream * nb3);
    const int k0 = g * GGML_CUDA_LOUVER_GROUP_SIZE + i_lane;
    const int k1 = k0 + 32;
    if (k0 < n_kv) { dst_base[k0] = -INFINITY; }
    if (k1 < n_kv) { dst_base[k1] = -INFINITY; }
}

template <ggml_type TYPE_K, bool PILOT_MODE>
static __global__ void __launch_bounds__(128, 3) louver_score_ozaki_tile_groups_kernel(
        const float * __restrict__ Q,
        const char  * __restrict__ K,
        const float * __restrict__ W,
        const half  * __restrict__ M,
        float       * __restrict__ dst,
        const int2  * __restrict__ tile_work,
        const int   * __restrict__ tile_counts,
        int         * __restrict__ tile_cursors,
        const int   * __restrict__ pilot_slot_all,
        float       * __restrict__ pilot_scores_all,
        const float * __restrict__ tau_all,
        float       * __restrict__ cand_scores_all,
        int         * __restrict__ cand_cols_all,
        int         * __restrict__ cand_counts,
        bool implicit_mask,
        bool fused_topk,
        int cand_cap,
        int m_pilot,
        int n_groups,
        int n_qt,
        int n_batch,
        int64_t n_kv,
        size_t nb1, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3,
        int64_t nem3) {
#if defined(AMPERE_MMA_AVAILABLE)
    const int qt       = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int tile_id  = i_stream * n_qt + qt;
    const int n_tile_groups = tile_counts[tile_id];
    if (n_tile_groups <= 0) {
        return;
    }

    __shared__ __align__(16) OzakiSmem U;
    __shared__ int2  s_item;
    __shared__ int2  s_rng[OZAKI_TC_QT];
    __shared__ float s_tau[OZAKI_TC_QT];

    const int t    = threadIdx.x;
    const int lane = t & 31;
    const int h    = t >> 5;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;

    const int q0 = qt * OZAKI_TC_QT;
    if (implicit_mask && t < OZAKI_TC_QT) {
        const int i_batch = q0 + t;
        s_rng[t] = (i_batch < n_batch)
            ? *(const int2 *) ((const char *) M + (size_t) i_batch * nbm1 + (size_t) (i_stream % nem3) * nbm3)
            : make_int2(0, 0);
    }
    if (!PILOT_MODE && fused_topk && t < OZAKI_TC_QT) {
        const int i_batch = q0 + t;
        s_tau[t] = (i_batch < n_batch) ? tau_all[i_stream * n_batch + i_batch] : 0.0f;
    }

    const int row_a = q0 + gid;
    const int row_b = q0 + gid + 8;
    const bool ra = row_a < n_batch;
    const bool rb = row_b < n_batch;

    const float w_a = ra ? ((const float *) ((const char *) W + (size_t) row_a * nbw1 + (size_t) i_stream * nbw3))[h] : 0.0f;
    const float w_b = rb ? ((const float *) ((const char *) W + (size_t) row_b * nbw1 + (size_t) i_stream * nbw3))[h] : 0.0f;

    uint32_t aq_hi[8][4], aq_lo[8][4];
    {
        const float2 * qa2 = reinterpret_cast<const float2 *>((const char *) Q + (size_t) h * nbq1 + (size_t) (ra ? row_a : 0) * nbq2 + (size_t) i_stream * nbq3);
        const float2 * qb2 = reinterpret_cast<const float2 *>((const char *) Q + (size_t) h * nbq1 + (size_t) (rb ? row_b : 0) * nbq2 + (size_t) i_stream * nbq3);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float2 va0 = ra ? qa2[8 * s + tig]     : make_float2(0.0f, 0.0f);
            const float2 vb0 = rb ? qb2[8 * s + tig]     : make_float2(0.0f, 0.0f);
            const float2 va1 = ra ? qa2[8 * s + 4 + tig] : make_float2(0.0f, 0.0f);
            const float2 vb1 = rb ? qb2[8 * s + 4 + tig] : make_float2(0.0f, 0.0f);
            pack_ozaki_fp16x2(va0.x, va0.y, aq_hi[s][0], aq_lo[s][0]);
            pack_ozaki_fp16x2(vb0.x, vb0.y, aq_hi[s][1], aq_lo[s][1]);
            pack_ozaki_fp16x2(va1.x, va1.y, aq_hi[s][2], aq_lo[s][2]);
            pack_ozaki_fp16x2(vb1.x, vb1.y, aq_hi[s][3], aq_lo[s][3]);
        }
    }

    while (true) {
        __syncthreads();
        if (t == 0) {
            const int idx = atomicAdd(&tile_cursors[tile_id], 1);
            s_item = (idx < n_tile_groups) ? tile_work[(size_t) tile_id * n_groups + idx] : make_int2(-1, 0);
        }
        __syncthreads();
        const int g = s_item.x;
        const uint32_t active_mask = (uint32_t) s_item.y;
        if (g < 0) {
            break;
        }

        for (int it = 0; it < 2; ++it) {
            const int64_t b0 = (int64_t) g * GGML_CUDA_LOUVER_GROUP_SIZE + (int64_t) it * OZAKI_TC_NB;
            if (b0 < n_kv) {
                __syncthreads();
#pragma unroll 1
                for (int i = t; i < OZAKI_TC_NB * (OZAKI_IDX_DIM / 4); i += 128) {
                    const int r = i >> 5;
                    const int c = i & 31;
                    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (b0 + r < n_kv) {
                        const char * k_row = K + (b0 + r) * nbk2 + i_stream * nbk3;
                        if constexpr (TYPE_K == GGML_TYPE_F32) {
                            v = reinterpret_cast<const float4 *>(k_row)[c];
                        } else if constexpr (TYPE_K == GGML_TYPE_F16) {
                            const half2 h0 = reinterpret_cast<const half2 *>(k_row)[2 * c + 0];
                            const half2 h1 = reinterpret_cast<const half2 *>(k_row)[2 * c + 1];
                            const float2 f0 = __half22float2(h0);
                            const float2 f1 = __half22float2(h1);
                            v = make_float4(f0.x, f0.y, f1.x, f1.y);
                        } else {
                            constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                            dequantize_k(k_row, &v, c * 4);
                        }
                    }
                    uint32_t kh0, kl0, kh1, kl1;
                    pack_ozaki_fp16x2(v.x, v.y, kh0, kl0);
                    pack_ozaki_fp16x2(v.z, v.w, kh1, kl1);
                    const bool is_lo = (c & 2) != 0;
                    const uint32_t recv0 = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, is_lo ? kh0 : kl0, 2);
                    const uint32_t recv1 = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, is_lo ? kh1 : kl1, 2);
                    const uint4 packed = is_lo ? make_uint4(recv0, kl0, recv1, kl1) : make_uint4(kh0, recv0, kh1, recv1);
                    const int col_swz = (2 * c) ^ ((r & 3) << 2);
                    *reinterpret_cast<uint4 *>(&U.sK[r][col_swz]) = packed;
                }
                __syncthreads();

                float acc_hi[4][4], acc_lo[4][4];
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    acc_hi[n][0] = acc_hi[n][1] = acc_hi[n][2] = acc_hi[n][3] = 0.0f;
                    acc_lo[n][0] = acc_lo[n][1] = acc_lo[n][2] = acc_lo[n][3] = 0.0f;
                }

#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const int c_hi = (8 * s + tig) ^ ((gid & 3) << 2);
                    const int c_lo = c_hi ^ 4;
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        const uint2 * kr = &U.sK[n * 8 + gid][0];
                        const uint2 kh = kr[c_hi];
                        const uint2 kl = kr[c_lo];
                        ozaki_mma_f16_k16(acc_lo[n], aq_hi[s][0], aq_hi[s][1], aq_hi[s][2], aq_hi[s][3], kl.x, kl.y);
                        ozaki_mma_f16_k16(acc_hi[n], aq_hi[s][0], aq_hi[s][1], aq_hi[s][2], aq_hi[s][3], kh.x, kh.y);
                        ozaki_mma_f16_k16(acc_lo[n], aq_lo[s][0], aq_lo[s][1], aq_lo[s][2], aq_lo[s][3], kh.x, kh.y);
                    }
                }
                __syncthreads();

#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int c = n * 8 + 2 * tig;
                    const float v0 = fmaf(acc_lo[n][0], OZAKI_F16_INV_SCALE, acc_hi[n][0]);
                    const float v1 = fmaf(acc_lo[n][1], OZAKI_F16_INV_SCALE, acc_hi[n][1]);
                    const float v2 = fmaf(acc_lo[n][2], OZAKI_F16_INV_SCALE, acc_hi[n][2]);
                    const float v3 = fmaf(acc_lo[n][3], OZAKI_F16_INV_SCALE, acc_hi[n][3]);
                    *reinterpret_cast<float2 *>(&U.red[h][gid][c])     = make_float2(fmaxf(v0, 0.0f) * w_a, fmaxf(v1, 0.0f) * w_a);
                    *reinterpret_cast<float2 *>(&U.red[h][gid + 8][c]) = make_float2(fmaxf(v2, 0.0f) * w_b, fmaxf(v3, 0.0f) * w_b);
                }
                __syncthreads();
            }

            for (int e = t; e < OZAKI_TC_QT * OZAKI_TC_NB; e += 128) {
                const int r = e >> 5;
                const int c = e & 31;
                const int i_batch = q0 + r;
                const int64_t i_kv = b0 + c;
                if (((active_mask >> r) & 1u) != 0 && i_batch < n_batch) {
                    const int query_id = i_stream * n_batch + i_batch;
                    float final_s = -INFINITY;
                    if (i_kv < n_kv) {
                        const float score = U.red[0][r][c] + U.red[1][r][c] + U.red[2][r][c] + U.red[3][r][c];
                        float mask_v = 0.0f;
                        if (implicit_mask) {
                            mask_v = (i_kv >= s_rng[r].x && i_kv < s_rng[r].y) ? 0.0f : -INFINITY;
                        } else {
                            const half * m_base = (const half *) ((const char *) M + (size_t) i_batch * nbm1 + (size_t) (i_stream % nem3) * nbm3);
                            mask_v = __half2float(m_base[i_kv]);
                        }
                        final_s = score + mask_v;
                        if (!fused_topk && dst != nullptr) {
                            float * dst_base = (float *) ((char *) dst + (size_t) i_batch * nb1 + (size_t) i_stream * nb3);
                            dst_base[i_kv] = final_s;
                        }
                    }
                    if constexpr (PILOT_MODE) {
                        const int p_slot = pilot_slot_all[(size_t) query_id * n_groups + g];
                        if (p_slot >= 0) {
                            pilot_scores_all[((size_t) query_id * m_pilot + p_slot) * GGML_CUDA_LOUVER_GROUP_SIZE + it * OZAKI_TC_NB + c] = final_s;
                        }
                    } else if (fused_topk && i_kv < n_kv) {
                        if (final_s >= s_tau[r] && final_s > -INFINITY) {
                            const int pos = atomicAdd(&cand_counts[query_id], 1);
                            if (pos < cand_cap) {
                                cand_scores_all[(size_t) query_id * cand_cap + pos] = final_s;
                                cand_cols_all  [(size_t) query_id * cand_cap + pos] = (int) i_kv;
                            }
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, W, M, dst, tile_work, tile_counts, tile_cursors,
        pilot_slot_all, pilot_scores_all, tau_all, cand_scores_all, cand_cols_all, cand_counts,
        implicit_mask, fused_topk, cand_cap, m_pilot, n_groups, n_qt, n_batch, n_kv,
        nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE)
}

template <int N_HEAD, ggml_type TYPE_K>
static __global__ void louver_fused_topk_fallback_kernel(
        const float   * __restrict__ Q,
        const char    * __restrict__ K,
        const float   * __restrict__ W,
        const half    * __restrict__ M,
        float         * __restrict__ dst,
        int           * __restrict__ topk_dst,
        const float   * __restrict__ U_all,
        const uint8_t * __restrict__ is_pilot_all,
        const int     * __restrict__ pilot_slot_all,
        const float   * __restrict__ tau_all,
        const int     * __restrict__ need_fallback,
        bool implicit_mask,
        int n_groups,
        int n_batch,
        int n_top,
        int64_t n_kv,
        size_t nb1, size_t nb3,
        size_t topk_nb1, size_t topk_nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3,
        int64_t nem3) {
    const int i_batch  = blockIdx.x;
    const int i_stream = blockIdx.y;
    const int query_id = i_stream * n_batch + i_batch;
    if (need_fallback[query_id] == 0) {
        return;
    }

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    float * dst_base = (float *) ((char *) dst + (size_t) i_batch * nb1 + (size_t) i_stream * nb3);
    int   * row_dst  = (int   *) ((char *) topk_dst + (size_t) i_batch * topk_nb1 + (size_t) i_stream * topk_nb3);

    const float tau = tau_all[query_id];
    for (int g = 0; g < n_groups; ++g) {
        const bool is_p = (pilot_slot_all != nullptr)
            ? (pilot_slot_all[(size_t) query_id * n_groups + g] >= 0)
            : (is_pilot_all[(size_t) query_id * n_groups + g] != 0);
        const float u = U_all[(size_t) query_id * n_groups + g];
        const bool pruned = !is_p && (u <= -INFINITY || u < tau);
        if (pruned) {
            if (tid < GGML_CUDA_LOUVER_GROUP_SIZE) {
                const int col = g * GGML_CUDA_LOUVER_GROUP_SIZE + tid;
                if (col < n_kv) {
                    dst_base[col] = -INFINITY;
                }
            }
        } else {
            louver_score_one_group<N_HEAD, TYPE_K>(
                Q, K, W, M, dst, implicit_mask, true, i_batch, i_stream, g, n_kv,
                nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3,
                nullptr, 0, nullptr, nullptr, nullptr, 0, 0.0f);
        }
        __syncthreads();
    }

    __shared__ int s_h2[256];
    __shared__ int s_wscan[8];
    __shared__ int s_scalars[4];

    uint32_t prefix = 0u;
    int above = 0;
    const int shifts[4] = { 24, 16, 8, 0 };
    const uint32_t hmasks[4] = { 0x00000000u, 0xff000000u, 0xffff0000u, 0xffffff00u };
    for (int pass = 0; pass < 4; ++pass) {
        const int sh = shifts[pass];
        const uint32_t hmk = hmasks[pass];
        s_h2[tid] = 0;
        __syncthreads();
        for (int col = tid; col < (int) n_kv; col += 256) {
            const uint32_t ord = ggml_cuda_louver_float_to_ordered(dst_base[col]);
            if ((ord & hmk) == prefix) {
                atomicAdd(&s_h2[(ord >> sh) & 0xffu], 1);
            }
        }
        __syncthreads();

        const int rbin = 255 - tid;
        const int v = s_h2[rbin];
        int sx = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int sy = __shfl_up_sync(GGML_CUDA_FULL_THREAD_MASK, sx, o);
            if (lane >= o) {
                sx += sy;
            }
        }
        if (lane == 31) {
            s_wscan[warp] = sx;
        }
        __syncthreads();
        int inc = sx;
#pragma unroll
        for (int w2 = 0; w2 < 8; ++w2) {
            if (w2 < warp) {
                inc += s_wscan[w2];
            }
        }
        const int bef = above + inc - v;
        if (bef < n_top && (above + inc >= n_top || tid == 255)) {
            s_scalars[0] = rbin;
            s_scalars[1] = bef;
        }
        __syncthreads();
        prefix |= ((uint32_t) s_scalars[0] << sh);
        above = s_scalars[1];
    }

    const uint32_t thr = prefix;
    if (tid == 0) {
        s_scalars[2] = 0;
        s_scalars[3] = 0;
    }
    __syncthreads();

    for (int col = tid; col < (int) n_kv; col += 256) {
        const uint32_t ord = ggml_cuda_louver_float_to_ordered(dst_base[col]);
        if (ord > thr) {
            const int p = atomicAdd(&s_scalars[2], 1);
            row_dst[p] = col;
        }
    }
    __syncthreads();

    const int n_gt = s_scalars[2];
    const int eq_budget = n_top - n_gt;
    for (int base = 0; base < (int) n_kv; base += 256) {
        const int emitted = s_scalars[3];
        if (emitted >= eq_budget) {
            break;
        }
        const int col = base + tid;
        const int is_eq = (col < (int) n_kv && ggml_cuda_louver_float_to_ordered(dst_base[col]) == thr) ? 1 : 0;
        int sx = is_eq;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int sy = __shfl_up_sync(GGML_CUDA_FULL_THREAD_MASK, sx, o);
            if (lane >= o) {
                sx += sy;
            }
        }
        if (lane == 31) {
            s_wscan[warp] = sx;
        }
        __syncthreads();
        int inc = sx;
#pragma unroll
        for (int w2 = 0; w2 < 8; ++w2) {
            if (w2 < warp) {
                inc += s_wscan[w2];
            }
        }
        if (is_eq) {
            const int out_pos = emitted + (inc - 1);
            if (out_pos < eq_budget) {
                row_dst[n_gt + out_pos] = col;
            }
        }
        __syncthreads();
        if (tid == 255) {
            s_scalars[3] = emitted + inc;
        }
        __syncthreads();
    }
}

template <int N_HEAD, ggml_type TYPE_K>
static void louver_launch_typed(
        ggml_cuda_pool & pool,
        cudaStream_t stream,
        const float * q_d,
        const char  * k_d,
        const float * w_d,
        const half  * m_d,
        float       * dst_d,
        int         * topk_d,
        const ggml_cuda_louver_group_bound * cached_bounds,
        int n_stream,
        int n_batch,
        int64_t n_kv,
        int n_top,
        bool is_mma_guard,
        bool implicit_mask,
        bool use_ozaki_in,
        size_t nb1, size_t nb3,
        size_t topk_nb1, size_t topk_nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3,
        int64_t nem3) {
    const int n_groups = (int) ((n_kv + GGML_CUDA_LOUVER_GROUP_SIZE - 1) / GGML_CUDA_LOUVER_GROUP_SIZE);
    const int m_pilot  = min(n_groups, max(2 * ((n_top + GGML_CUDA_LOUVER_GROUP_SIZE - 1) / GGML_CUDA_LOUVER_GROUP_SIZE) + 8, 24));
    const bool fused_topk = (topk_d != nullptr);

    ggml_cuda_pool_alloc<ggml_cuda_louver_group_bound> tmp_bounds(pool);
    const ggml_cuda_louver_group_bound * bounds_ptr = cached_bounds;
    if (bounds_ptr == nullptr) {
        tmp_bounds.alloc((size_t) n_stream * n_groups);
        dim3 b_grid(n_groups, n_stream, 1);
        dim3 b_block(32, 4, 1);
        louver_build_bounds_kernel<TYPE_K><<<b_grid, b_block, 0, stream>>>(
            k_d, tmp_bounds.get(), n_kv, n_groups, 0, nbk2, nbk3);
        bounds_ptr = tmp_bounds.get();
    }

    constexpr int BATCH_CHUNK = 512;
    const int max_chunk = min(n_batch, BATCH_CHUNK);
    const int max_queries = n_stream * max_chunk;

    bool use_ozaki = false;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if constexpr (N_HEAD == 4) {
        use_ozaki = use_ozaki_in && n_batch >= 4;
    }
#else
    GGML_UNUSED(use_ozaki_in);
#endif

    ggml_cuda_pool_alloc<float>   q_norms(pool, (size_t) max_queries * N_HEAD);
    ggml_cuda_pool_alloc<float>   U_all(pool, (size_t) max_queries * n_groups);
    ggml_cuda_pool_alloc<int>     pilot_groups(pool, (size_t) max_queries * m_pilot);
    ggml_cuda_pool_alloc<uint8_t> is_pilot(pool, (size_t) max_queries * n_groups);
    ggml_cuda_pool_alloc<int>     n_pilot(pool, max_queries);
    ggml_cuda_pool_alloc<float>   pilot_scores(pool, (size_t) max_queries * m_pilot * GGML_CUDA_LOUVER_GROUP_SIZE);
    ggml_cuda_pool_alloc<float>   tau_all(pool, max_queries);

    ggml_cuda_pool_alloc<int>     pilot_slot(pool);
    ggml_cuda_pool_alloc<int2>    tile_work(pool);
    ggml_cuda_pool_alloc<int>     tile_counts(pool);
    ggml_cuda_pool_alloc<int>     tile_cursors(pool);
    ggml_cuda_pool_alloc<int>     surv_groups(pool);
    ggml_cuda_pool_alloc<int>     n_surv(pool);
    ggml_cuda_pool_alloc<int>     cursor(pool);

    if (use_ozaki) {
        const int max_qt = (max_chunk + 15) / 16;
        pilot_slot.alloc((size_t) max_queries * n_groups);
        tile_work.alloc((size_t) n_stream * max_qt * n_groups);
        tile_counts.alloc((size_t) n_stream * max_qt);
        tile_cursors.alloc((size_t) n_stream * max_qt);
    } else {
        surv_groups.alloc((size_t) max_queries * n_groups);
        n_surv.alloc(max_queries);
        cursor.alloc(max_queries);
    }

    const int cand_cap = fused_topk ? (int) std::min<int64_t>(n_kv, std::max(4096, 8 * n_top)) : 0;
    ggml_cuda_pool_alloc<float> cand_scores(pool);
    ggml_cuda_pool_alloc<int>   cand_cols(pool);
    ggml_cuda_pool_alloc<int>   cand_counts(pool);
    ggml_cuda_pool_alloc<int>   need_fallback(pool);
    if (fused_topk) {
        cand_scores.alloc((size_t) max_queries * cand_cap);
        cand_cols.alloc((size_t) max_queries * cand_cap);
        cand_counts.alloc(max_queries);
        need_fallback.alloc(max_queries);
    }

    const float eps_guard = (is_mma_guard || use_ozaki) ? 2.0e-3f : 2.0e-4f;

    for (int batch_off = 0; batch_off < n_batch; batch_off += BATCH_CHUNK) {
        const int cur_batch   = min(BATCH_CHUNK, n_batch - batch_off);
        const int cur_queries = n_stream * cur_batch;

        const float * q_cur    = (const float *) ((const char *) q_d + (size_t) batch_off * nbq2);
        const float * w_cur    = (const float *) ((const char *) w_d + (size_t) batch_off * nbw1);
        const half  * m_cur    = (const half  *) ((const char *) m_d + (size_t) batch_off * nbm1);
        float       * dst_cur  = dst_d  ? (float *) ((char *) dst_d  + (size_t) batch_off * nb1)      : nullptr;
        int         * topk_cur = topk_d ? (int   *) ((char *) topk_d + (size_t) batch_off * topk_nb1) : nullptr;

        if (fused_topk) {
            CUDA_CHECK(cudaMemsetAsync(cand_counts.get(), 0, (size_t) cur_queries * sizeof(int), stream));
        }

        louver_q_norms_kernel<<<dim3(N_HEAD, cur_batch, n_stream), dim3(32, 1, 1), 0, stream>>>(
            q_cur, q_norms.get(), N_HEAD, cur_batch, n_stream, nbq1, nbq2, nbq3);

        if (cur_batch >= 8) {
            constexpr int Q_TILE = 8;
            louver_eval_bounds_tiled_kernel<N_HEAD><<<dim3((n_groups + 3) / 4, (cur_batch + Q_TILE - 1) / Q_TILE, n_stream), dim3(32, 4, 1), 0, stream>>>(
                q_cur, w_cur, m_cur, bounds_ptr, q_norms.get(), U_all.get(),
                implicit_mask, cur_batch, n_stream, n_kv, n_groups,
                nbq1, nbq2, nbq3, nbw1, nbw3, nbm1, nbm3, nem3, eps_guard);
        } else if (implicit_mask) {
            louver_eval_bounds_kernel<true><<<dim3((n_groups + 3) / 4, cur_batch, n_stream), dim3(32, 4, 1), 0, stream>>>(
                q_cur, w_cur, m_cur, bounds_ptr, q_norms.get(), U_all.get(),
                N_HEAD, cur_batch, n_stream, n_kv, n_groups,
                nbq1, nbq2, nbq3, nbw1, nbw3, nbm1, nbm3, nem3, eps_guard);
        } else {
            louver_eval_bounds_kernel<false><<<dim3((n_groups + 3) / 4, cur_batch, n_stream), dim3(32, 4, 1), 0, stream>>>(
                q_cur, w_cur, m_cur, bounds_ptr, q_norms.get(), U_all.get(),
                N_HEAD, cur_batch, n_stream, n_kv, n_groups,
                nbq1, nbq2, nbq3, nbw1, nbw3, nbm1, nbm3, nem3, eps_guard);
        }

        louver_select_pilot_kernel<<<dim3(cur_batch, n_stream, 1), dim3(GGML_CUDA_LOUVER_RADIX_T, 1, 1), 0, stream>>>(
            U_all.get(), pilot_groups.get(), is_pilot.get(), use_ozaki ? pilot_slot.get() : nullptr,
            n_pilot.get(), n_groups, m_pilot, cur_batch, n_stream);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if constexpr (N_HEAD == 4) {
            if (use_ozaki && cur_batch >= 4) {
                const int n_qt = (cur_batch + OZAKI_TC_QT - 1) / OZAKI_TC_QT;
                const int ctas_per_tile = min(n_groups, max(4, 384 / max(1, n_qt * n_stream)));

                CUDA_CHECK(cudaMemsetAsync(tile_counts.get(),  0, (size_t) n_stream * n_qt * sizeof(int), stream));
                CUDA_CHECK(cudaMemsetAsync(tile_cursors.get(), 0, (size_t) n_stream * n_qt * sizeof(int), stream));

                louver_build_tile_union_kernel<true><<<dim3((n_groups + 127) / 128, n_qt, n_stream), dim3(128, 1, 1), 0, stream>>>(
                    U_all.get(), pilot_slot.get(), nullptr, tile_work.get(), tile_counts.get(),
                    n_groups, cur_batch, n_qt, false);

                louver_score_ozaki_tile_groups_kernel<TYPE_K, true><<<dim3(ctas_per_tile, n_qt, n_stream), dim3(128, 1, 1), 0, stream>>>(
                    q_cur, k_d, w_cur, m_cur, dst_cur,
                    tile_work.get(), tile_counts.get(), tile_cursors.get(),
                    pilot_slot.get(), pilot_scores.get(), nullptr, nullptr, nullptr, nullptr,
                    implicit_mask, fused_topk, 0, m_pilot, n_groups, n_qt, cur_batch, n_kv,
                    nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);

                louver_find_tau_kernel<<<dim3(cur_batch, n_stream, 1), dim3(GGML_CUDA_LOUVER_RADIX_T, 1, 1), 0, stream>>>(
                    pilot_scores.get(), n_pilot.get(), tau_all.get(), m_pilot, n_top, cur_batch);

                if (fused_topk) {
                    louver_collect_pilot_cands_kernel<<<dim3(cur_batch, n_stream, 1), dim3(256, 1, 1), 0, stream>>>(
                        pilot_groups.get(), n_pilot.get(), pilot_scores.get(), tau_all.get(),
                        cand_scores.get(), cand_cols.get(), cand_counts.get(),
                        m_pilot, cur_batch, n_kv, cand_cap);
                } else {
                    louver_filter_pruned_ozaki_kernel<<<dim3((n_groups + 3) / 4, cur_batch, n_stream), dim3(32, 4, 1), 0, stream>>>(
                        U_all.get(), pilot_slot.get(), tau_all.get(), dst_cur,
                        n_groups, n_kv, cur_batch, nb1, nb3);
                }

                CUDA_CHECK(cudaMemsetAsync(tile_counts.get(),  0, (size_t) n_stream * n_qt * sizeof(int), stream));
                CUDA_CHECK(cudaMemsetAsync(tile_cursors.get(), 0, (size_t) n_stream * n_qt * sizeof(int), stream));

                louver_build_tile_union_kernel<false><<<dim3((n_groups + 127) / 128, n_qt, n_stream), dim3(128, 1, 1), 0, stream>>>(
                    U_all.get(), pilot_slot.get(), tau_all.get(), tile_work.get(), tile_counts.get(),
                    n_groups, cur_batch, n_qt, fused_topk);

                louver_score_ozaki_tile_groups_kernel<TYPE_K, false><<<dim3(ctas_per_tile, n_qt, n_stream), dim3(128, 1, 1), 0, stream>>>(
                    q_cur, k_d, w_cur, m_cur, dst_cur,
                    tile_work.get(), tile_counts.get(), tile_cursors.get(),
                    pilot_slot.get(), pilot_scores.get(), tau_all.get(),
                    fused_topk ? cand_scores.get() : nullptr,
                    fused_topk ? cand_cols.get()   : nullptr,
                    fused_topk ? cand_counts.get() : nullptr,
                    implicit_mask, fused_topk, cand_cap, m_pilot, n_groups, n_qt, cur_batch, n_kv,
                    nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);

                if (fused_topk) {
                    ggml_cuda_top_k_candidates_f32(
                        cand_scores.get(), cand_cols.get(), cand_counts.get(), tau_all.get(),
                        topk_cur, need_fallback.get(), cand_cap, cur_queries, cur_batch, n_top,
                        topk_nb1, topk_nb3, stream);
                    louver_fused_topk_fallback_kernel<N_HEAD, TYPE_K><<<dim3(cur_batch, n_stream, 1), dim3(32, 8, 1), 0, stream>>>(
                        q_cur, k_d, w_cur, m_cur, dst_cur, topk_cur,
                        U_all.get(), is_pilot.get(), pilot_slot.get(), tau_all.get(), need_fallback.get(),
                        implicit_mask, n_groups, cur_batch, n_top, n_kv,
                        nb1, nb3, topk_nb1, topk_nb3,
                        nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);
                }
                continue;
            }
        }
#endif

        CUDA_CHECK(cudaMemsetAsync(n_surv.get(), 0, (size_t) cur_queries * sizeof(int), stream));
        CUDA_CHECK(cudaMemsetAsync(cursor.get(), 0, (size_t) cur_queries * sizeof(int), stream));

        louver_score_pilot_kernel<N_HEAD, TYPE_K><<<dim3(m_pilot, cur_batch, n_stream), dim3(32, 8, 1), 0, stream>>>(
            q_cur, k_d, w_cur, m_cur, dst_cur, implicit_mask, !fused_topk,
            pilot_groups.get(), n_pilot.get(), pilot_scores.get(),
            m_pilot, cur_batch, n_kv,
            nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);

        louver_find_tau_kernel<<<dim3(cur_batch, n_stream, 1), dim3(GGML_CUDA_LOUVER_RADIX_T, 1, 1), 0, stream>>>(
            pilot_scores.get(), n_pilot.get(), tau_all.get(), m_pilot, n_top, cur_batch);

        if (fused_topk) {
            louver_collect_pilot_cands_kernel<<<dim3(cur_batch, n_stream, 1), dim3(256, 1, 1), 0, stream>>>(
                pilot_groups.get(), n_pilot.get(), pilot_scores.get(), tau_all.get(),
                cand_scores.get(), cand_cols.get(), cand_counts.get(),
                m_pilot, cur_batch, n_kv, cand_cap);
        }

        louver_filter_groups_kernel<<<dim3((n_groups + 3) / 4, cur_batch, n_stream), dim3(32, 4, 1), 0, stream>>>(
            U_all.get(), is_pilot.get(), tau_all.get(),
            surv_groups.get(), n_surv.get(), dst_cur, !fused_topk, fused_topk,
            n_groups, n_kv, cur_batch, nb1, nb3);

        const int max_persistent = min(n_groups, 512);
        louver_score_persistent_kernel<N_HEAD, TYPE_K><<<dim3(max_persistent, cur_batch, n_stream), dim3(32, 8, 1), 0, stream>>>(
            q_cur, k_d, w_cur, m_cur, dst_cur, implicit_mask, !fused_topk,
            surv_groups.get(), n_surv.get(), cursor.get(),
            fused_topk ? tau_all.get()     : nullptr,
            fused_topk ? cand_scores.get() : nullptr,
            fused_topk ? cand_cols.get()   : nullptr,
            fused_topk ? cand_counts.get() : nullptr,
            cand_cap, n_groups, cur_batch, n_kv,
            nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);

        if (fused_topk) {
            ggml_cuda_top_k_candidates_f32(
                cand_scores.get(), cand_cols.get(), cand_counts.get(), tau_all.get(),
                topk_cur, need_fallback.get(), cand_cap, cur_queries, cur_batch, n_top,
                topk_nb1, topk_nb3, stream);
            louver_fused_topk_fallback_kernel<N_HEAD, TYPE_K><<<dim3(cur_batch, n_stream, 1), dim3(32, 8, 1), 0, stream>>>(
                q_cur, k_d, w_cur, m_cur, dst_cur, topk_cur,
                U_all.get(), is_pilot.get(), nullptr, tau_all.get(), need_fallback.get(),
                implicit_mask, n_groups, cur_batch, n_top, n_kv,
                nb1, nb3, topk_nb1, topk_nb3,
                nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);
        }
    }
}
