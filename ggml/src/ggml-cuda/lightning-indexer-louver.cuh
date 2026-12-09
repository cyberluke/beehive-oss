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
    const half * m_base = (const half *) ((const char *) M + i_batch * nbm1 + (i_stream % nem3) * nbm3);
    const int start_kv = g * GGML_CUDA_LOUVER_GROUP_SIZE;

    bool vis = false;
    if (start_kv + i_lane < n_kv && __half2float(m_base[start_kv + i_lane]) > -INFINITY) {
        vis = true;
    }
    if (start_kv + 32 + i_lane < n_kv && __half2float(m_base[start_kv + 32 + i_lane]) > -INFINITY) {
        vis = true;
    }
    const unsigned vis_mask = __ballot_sync(GGML_CUDA_FULL_THREAD_MASK, vis);
    const size_t out_idx = ((size_t) i_stream * n_batch + i_batch) * n_groups + g;
    if (vis_mask == 0u) {
        if (i_lane == 0) {
            U_out[out_idx] = -INFINITY;
        }
        return;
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
        int pilot_slot) {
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
            const half * m_base = (const half *) ((const char *) M + i_batch * nbm1 + (i_stream % nem3) * nbm3);
            float * dst_base = (float *) ((char *) dst + i_batch * nb1 + i_stream * nb3);
            final_s = dst_shared[tid] + __half2float(m_base[i_kv]);
            dst_base[i_kv] = final_s;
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
        Q, K, W, M, dst, i_batch, i_stream, g, n_kv,
        nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3,
        pilot_scores, p_slot);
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

static __global__ void louver_filter_groups_kernel(
        const float   * __restrict__ U_all,
        const uint8_t * __restrict__ is_pilot_all,
        const float   * __restrict__ tau_all,
        int           * __restrict__ surv_groups_all,
        int           * __restrict__ n_surv_all,
        float         * __restrict__ dst,
        int n_groups,
        int64_t n_kv,
        int n_batch,
        size_t nb1,
        size_t nb3) {
    // 2 warps per block = 64 threads, 1 group per block? Better: 4 warps = 128 threads, 4 groups per block!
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

    // Strict inequality: only prune when U < tau (so ties at tau are ALWAYS retained).
    if (u > -INFINITY && u >= tau) {
        if (i_lane == 0) {
            const int pos = atomicAdd(&n_surv_all[query_id], 1);
            surv_groups_all[(size_t) query_id * n_groups + pos] = g;
        }
    } else {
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
        const int   * __restrict__ surv_groups_all,
        const int   * __restrict__ n_surv_all,
        int         * __restrict__ cursor_all,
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
            Q, K, W, M, dst, i_batch, i_stream, g, n_kv,
            nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3,
            nullptr, 0);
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
        const ggml_cuda_louver_group_bound * cached_bounds,
        int n_stream,
        int n_batch,
        int64_t n_kv,
        int n_top,
        bool is_mma_guard,
        size_t nb1, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3,
        int64_t nem3) {
    const int n_groups = (int) ((n_kv + GGML_CUDA_LOUVER_GROUP_SIZE - 1) / GGML_CUDA_LOUVER_GROUP_SIZE);
    const int n_queries = n_stream * n_batch;
    const int m_pilot = min(n_groups, max(2 * ((n_top + GGML_CUDA_LOUVER_GROUP_SIZE - 1) / GGML_CUDA_LOUVER_GROUP_SIZE) + 8, 24));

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

    ggml_cuda_pool_alloc<float>   q_norms(pool, (size_t) n_queries * N_HEAD);
    ggml_cuda_pool_alloc<float>   U_all(pool, (size_t) n_queries * n_groups);
    ggml_cuda_pool_alloc<int>     pilot_groups(pool, (size_t) n_queries * m_pilot);
    ggml_cuda_pool_alloc<uint8_t> is_pilot(pool, (size_t) n_queries * n_groups);
    ggml_cuda_pool_alloc<int>     n_pilot(pool, n_queries);
    ggml_cuda_pool_alloc<float>   pilot_scores(pool, (size_t) n_queries * m_pilot * GGML_CUDA_LOUVER_GROUP_SIZE);
    ggml_cuda_pool_alloc<float>   tau_all(pool, n_queries);
    ggml_cuda_pool_alloc<int>     surv_groups(pool, (size_t) n_queries * n_groups);
    ggml_cuda_pool_alloc<int>     n_surv(pool, n_queries);
    ggml_cuda_pool_alloc<int>     cursor(pool, n_queries);

    CUDA_CHECK(cudaMemsetAsync(n_surv.get(), 0, (size_t) n_queries * sizeof(int), stream));
    CUDA_CHECK(cudaMemsetAsync(cursor.get(), 0, (size_t) n_queries * sizeof(int), stream));

    louver_q_norms_kernel<<<dim3(N_HEAD, n_batch, n_stream), dim3(32, 1, 1), 0, stream>>>(
        q_d, q_norms.get(), N_HEAD, n_batch, n_stream, nbq1, nbq2, nbq3);

    const float eps_guard = is_mma_guard ? 2.0e-3f : 2.0e-4f;
    louver_eval_bounds_kernel<<<dim3((n_groups + 3) / 4, n_batch, n_stream), dim3(32, 4, 1), 0, stream>>>(
        q_d, w_d, m_d, bounds_ptr, q_norms.get(), U_all.get(),
        N_HEAD, n_batch, n_stream, n_kv, n_groups,
        nbq1, nbq2, nbq3, nbw1, nbw3, nbm1, nbm3, nem3, eps_guard);

    louver_select_pilot_kernel<<<dim3(n_batch, n_stream, 1), dim3(GGML_CUDA_LOUVER_RADIX_T, 1, 1), 0, stream>>>(
        U_all.get(), pilot_groups.get(), is_pilot.get(), n_pilot.get(),
        n_groups, m_pilot, n_batch, n_stream);

    louver_score_pilot_kernel<N_HEAD, TYPE_K><<<dim3(m_pilot, n_batch, n_stream), dim3(32, 8, 1), 0, stream>>>(
        q_d, k_d, w_d, m_d, dst_d,
        pilot_groups.get(), n_pilot.get(), pilot_scores.get(),
        m_pilot, n_batch, n_kv,
        nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);

    louver_find_tau_kernel<<<dim3(n_batch, n_stream, 1), dim3(GGML_CUDA_LOUVER_RADIX_T, 1, 1), 0, stream>>>(
        pilot_scores.get(), n_pilot.get(), tau_all.get(), m_pilot, n_top, n_batch);

    louver_filter_groups_kernel<<<dim3((n_groups + 3) / 4, n_batch, n_stream), dim3(32, 4, 1), 0, stream>>>(
        U_all.get(), is_pilot.get(), tau_all.get(),
        surv_groups.get(), n_surv.get(), dst_d,
        n_groups, n_kv, n_batch, nb1, nb3);

    const int max_persistent = min(n_groups, 512);
    louver_score_persistent_kernel<N_HEAD, TYPE_K><<<dim3(max_persistent, n_batch, n_stream), dim3(32, 8, 1), 0, stream>>>(
        q_d, k_d, w_d, m_d, dst_d,
        surv_groups.get(), n_surv.get(), cursor.get(),
        n_groups, n_batch, n_kv,
        nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);
}
