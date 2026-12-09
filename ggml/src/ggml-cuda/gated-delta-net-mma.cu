#include "gated-delta-net-mma.cuh"
#include "cp-async.cuh"
#include "mma.cuh"

#include <algorithm>
#include <climits>
#include <mutex>

namespace ggml_cuda_gated_delta_net_mma {
constexpr int D = 128;
using bf16      = nv_bfloat16;

template <int R, int C> struct matrix {
#ifdef GGML_USE_HIP
    static constexpr int alloc = C + 4;
#else
    static constexpr int alloc = C;
#endif // GGML_USE_HIP
    bf16 hi[R * alloc], lo[R * alloc];

    static __device__ __forceinline__ int index(int r, int c) {
#ifdef GGML_USE_HIP
        return r * alloc + c;
#else
        return 2 * ggml_cuda_mma::swizzle<C / 2, nv_bfloat162>(r * (C / 2) + c / 2, r) + c % 2;
#endif // GGML_USE_HIP
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
#ifdef GGML_USE_MUSA
        store(r, c, x.x);
        store(r, c + 1, x.y);
#else
        const int    i                            = index(r, c);
        const auto   h                            = __float22bfloat162_rn(x);
        const float2 rounded                      = __bfloat1622float2(h);
        *reinterpret_cast<nv_bfloat162 *>(hi + i) = h;
        *reinterpret_cast<nv_bfloat162 *>(lo + i) =
            __float22bfloat162_rn(make_float2(x.x - rounded.x, x.y - rounded.y));
#endif // GGML_USE_MUSA
    }

    __device__ __forceinline__ void store(int r, int c, float x) {
        const int  i = index(r, c);
        const bf16 h = __float2bfloat16(x);
        hi[i]        = h;
        lo[i]        = __float2bfloat16(x - __bfloat162float(h));
    }
};

template <int C, int V> struct alignas(128) shared {
    matrix<C, D> q, k;
    matrix<C, C> p, inverse;
    matrix<C, V> delta;

    union {
        matrix<D, V> state;
        matrix<C, V> solved;
    } scratch;

    float lower[C * C], prefix[C], beta[C];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * C + c; }
};

#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
using namespace ggml_cuda_mma;
#ifdef GGML_USE_HIP
using acc    = tile<16, 16, float, DATA_LAYOUT_J_MAJOR>;
using a_tile = tile<16, 8, nv_bfloat162, get_input_data_layout()>;
using b_tile = a_tile;
#else
using acc    = tile<16, 8, float>;
using a_tile = tile<16, 8, nv_bfloat162>;
using b_tile = tile<8, 8, nv_bfloat162>;
#endif // GGML_USE_HIP

template <class tile_t, bool TRANS, int R, int C>
__device__ __forceinline__ tile_t load(const matrix<R, C> & m, int row, int col, bool low) {
    tile_t       t;
    const bf16 * data = low ? m.lo : m.hi;
#ifdef GGML_USE_HIP
#ifdef AMD_MFMA_AVAILABLE
    if constexpr (!TRANS) {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            ggml_cuda_memcpy_1<4>(t.x + i, data + m.index(r, c));
        }
    } else {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            const bf16 x = data[m.index(c, r)];
            const bf16 y = data[m.index(c + 1, r)];
            t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
        }
    }
#else
#pragma unroll
    for (int i = 0; i < tile_t::ne; ++i) {
        const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
        const bf16 x = data[TRANS ? m.index(c, r) : m.index(r, c)];
        const bf16 y = data[TRANS ? m.index(c + 1, r) : m.index(r, c + 1)];
        t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
    }
#endif // AMD_MFMA_AVAILABLE
#else
    const auto * packed = reinterpret_cast<const nv_bfloat162 *>(data);
    if constexpr (TRANS) {
        load_ldmatrix_trans_swizzled<C / 2>(t, packed, col * (C / 2) + row / 2);
    } else {
        load_ldmatrix_swizzled<C / 2>(t, packed, row * (C / 2) + col / 2);
    }
#endif // GGML_USE_HIP
    return t;
}

// B is addressed as B-transpose. Preserve both BF16 first-order residual terms.
template <int K, bool TA = false, bool TB = false, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product(acc & c, const matrix<AR, AC> & a, const matrix<BR, BC> & b, int row, int col) {
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const auto ah = load<a_tile, TA>(a, row, k, false);
        const auto al = load<a_tile, TA>(a, row, k, true);
        const auto bh = load<b_tile, TB>(b, col, k, false);
        const auto bl = load<b_tile, TB>(b, col, k, true);
        mma(c, al, bh);
        mma(c, ah, bl);
        mma(c, ah, bh);
    }
}

template <int R, int C> __device__ __forceinline__ void store(matrix<R, C> & m, const acc & x, int r, int c) {
#pragma unroll
#ifdef GGML_USE_HIP
    for (int i = 0; i < acc::ne; ++i) {
        m.store(r + acc::get_i(i), c + acc::get_j(i), x.x[i]);
    }
#else
    for (int i = 0; i < acc::ne; i += 2) {
        m.store2(r + acc::get_i(i), c + acc::get_j(i), make_float2(x.x[i], x.x[i + 1]));
    }
#endif // GGML_USE_HIP
}
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)

// Each block owns V independent value columns and advances by C tokens.
// Keep recurrent state in FP32; pack high/residual BF16 operands inside the block.
template <int C, int V, int BLOCKS = 1>
static __global__ __launch_bounds__(256, BLOCKS) void gdn_single(ggml_cuda_gdn_mma_args a) {
#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(256 % warp_size == 0, "block must span a whole number of waves");
    constexpr int warps = 256 / warp_size;
    constexpr int input_rows = warp_size / 32;  // input rows a wave stages per step
#ifdef GGML_USE_HIP
    constexpr int N = 16;
#else
    constexpr int N = 8;
#endif // GGML_USE_HIP
    static_assert(C >= 16 && (C & (C - 1)) == 0 && V % N == 0 && D % V == 0, "invalid GDN tile");
    extern __shared__ __align__(128) unsigned char bytes[];
    auto & s    = *reinterpret_cast<shared<C, V> *>(bytes);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * warp_size + lane;
    const int sub = warp_size > 32 ? lane / 32 : 0;
    const int slane = warp_size > 32 ? lane % 32 : lane;
    const int slice = blockIdx.x % (D / V);
    const int h = (blockIdx.x / (D / V)) % a.H;
    const int seq = blockIdx.x / ((D / V) * a.H);
    const int v0 = slice * V;
    const int64_t soff = ((int64_t) seq * a.H + h) * D * D;
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t goff = seq * a.sb3 + h * a.sb1;
    float * out = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;
    constexpr int state_tiles = (D / 16) * (V / N);
    constexpr int PER_WARP = state_tiles / warps;
    static_assert(state_tiles % warps == 0, "state must divide across warps");
    acc state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int tile_index = warp + j * warps, r = (tile_index / (V / N)) * 16, c = (tile_index % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }
    auto read_qk = [&](int64_t t, float4 & q, float4 & k) {
        q = k = make_float4(0, 0, 0, 0);
        if (t < a.n_tokens) {
            const int64_t off = qoff + t * a.sq2 + 4 * slane;
            if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                q = *reinterpret_cast<const float4 *>(a.q + off);
                k = *reinterpret_cast<const float4 *>(a.k + off);
            } else {
                q = make_float4(a.q[off], a.q[off + 1], a.q[off + 2], a.q[off + 3]);
                k = make_float4(a.k[off], a.k[off + 1], a.k[off + 2], a.k[off + 3]);
            }
        }
    };
    // Carry the first eight input rows across chunks to hide global-load latency.
    constexpr int  QK_ROWS  = warps * input_rows;
    constexpr bool PREFETCH = C == 16 && V == 32;
    float4 next_q;
    float4 next_k;
    if constexpr (PREFETCH) {
        read_qk(warp * input_rows + sub, next_q, next_k);
    }
    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
#pragma unroll
        for (int j = 0; j < C / QK_ROWS; ++j) {
            const int t = warp * input_rows + sub + QK_ROWS * j;
            const int d = 4 * slane;
            float4 q;
            float4 k;
            if (PREFETCH && j == 0) {
                q = next_q;
                k = next_k;
            } else {
                read_qk(t0 + t, q, k);
            }
            s.q.store2(t, d, make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d, make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        // Load gates in parallel before the FP32 prefix scan.
        if (warp == 0) {
            float carry = 0.f;
            for (int base = 0; base < C; base += warp_size) {
                const int   t    = base + lane;
                float       g    = t < valid ? a.g[goff + (t0 + t) * a.sb2] : 0.f;
                const float beta = t < valid ? a.beta[goff + (t0 + t) * a.sb2] : 0.f;
#pragma unroll
                for (int offset = 1; offset < warp_size; offset *= 2) {
                    const float previous = ggml_cuda_shfl_up(g, offset, warp_size);
                    if (lane >= offset) {
                        g += previous;
                    }
                }
                g += carry;
                if (t < C) {
                    s.prefix[t] = g;
                    s.beta[t]   = beta;
                }
                carry = ggml_cuda_shfl(g, warp_size - 1, warp_size);
            }
        }
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            store(s.scratch.state, state[j], (ti / (V / N)) * 16, (ti % (V / N)) * N);
        }
        __syncthreads();
        if constexpr (PREFETCH) {
            if (t0 + C < a.n_tokens) {
                read_qk(t0 + C + warp * input_rows + sub, next_q, next_k);
            }
        }
        // V32 overlaps Gram work with one output tile per projection warp.
        constexpr bool SPLIT_PROJECTION = C == 16 && V == 32;
        acc            base_output[((C / 16) * (V / N) + warps - 1) / warps];
        // delta = beta * (v - decay * K S), base output = decay * Q S
        auto           project = [&]() {
            if constexpr (V == 32) {
                if (warp < 4) {
                    return;
                }
            }
            for (int ti = (V == 32 ? warp - 4 : warp); ti < (C / 16) * (V / N); ti += (V == 32 ? 4 : warps)) {
                const int r = (ti / (V / N)) * 16;
                const int c = (ti % (V / N)) * N;
                acc qs;
                acc ks;
                product<D, false, true>(qs, s.q, s.scratch.state, r, c);
                product<D, false, true>(ks, s.k, s.scratch.state, r, c);
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int t = r + acc::get_i(i);
                    const int v = c + acc::get_j(i);
                    const float decay = expf(s.prefix[t]);
                    const float vv    = t < valid ? a.v[voff + (t0 + t) * a.sv2 + v] : 0.f;
                    s.delta.store(t, v, s.beta[t] * (vv - decay * ks.x[i]));
                    base_output[ti / warps].x[i] = decay * qs.x[i];
                }
            }
        };
        // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay)
        for (int ti = warp; ti < 2 * (C / 16) * (C / N) && (V != 32 || warp < 4); ti += (V == 32 ? 4 : warps)) {
            const bool gram = ti < (C / 16) * (C / N);
            const int  t = ti % ((C / 16) * (C / N)), r = (t / (C / N)) * 16, c = (t % (C / N)) * N;
            acc        x;
            if (gram) {
                product<D>(x, s.k, s.k, r, c);
            } else {
                product<D>(x, s.q, s.k, r, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float v = rr < valid && cc <= rr ? x.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[s.lower_index(rr, cc)] = v * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, v);
                }
            }
        }
        if constexpr (V == 32) {
            project();
        }
        __syncthreads();
        // inverse = (I + A)^-1 by forward substitution
        for (int row = warp; row < C; row += warps) {
            float x[(C + warp_size - 1) / warp_size];
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                const int col = lane + warp_size * j;
                x[j] = col == row ? 1.f : (col < row ? -s.lower[s.lower_index(row, col)] : 0.f);
            }
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = ggml_cuda_shfl(x[pivot / warp_size], pivot % warp_size, warp_size);
#pragma unroll
                for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                    const int col = lane + warp_size * j;
                    if (col < pivot) {
                        x[j] -= xp * s.lower[s.lower_index(pivot, col)];
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                if (lane + warp_size * j < C) {
                    s.inverse.store(row, lane + warp_size * j, x[j]);
                }
            }
        }
        if constexpr (V != 32) {
            project();
        }
        __syncthreads();
        // solved = inverse * delta
        for (int ti = warp; ti < (C / 16) * (V / N); ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.inverse, s.delta, r, c);
            store(s.scratch.solved, x, r, c);
        }
        __syncthreads();
        // out = base output + P * solved
        for (int ti = (SPLIT_PROJECTION ? warp - 4 : warp); ti < (C / 16) * (V / N) && (!SPLIT_PROJECTION || warp >= 4);
             ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.p, s.scratch.solved, r, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = r + acc::get_i(i);
                const int v = c + acc::get_j(i);
                if (t < valid) {
                    out[(t0 + t) * a.H * D + v] = base_output[ti / warps].x[i] + x.x[i];
                }
            }
        }
        // S = decay(chunk) * S + K^T * (solved * decay to chunk end)
        for (int i = tid; i < C * V; i += warps * warp_size) {
            const int t = i / V;
            const int v = i % V;
            const int j = s.scratch.solved.index(t, v);
            const float x = __bfloat162float(s.scratch.solved.hi[j]) + __bfloat162float(s.scratch.solved.lo[j]);
            s.delta.store(t, v, x * expf(s.prefix[valid - 1] - s.prefix[t]));
        }
        __syncthreads();
        const float decay = expf(s.prefix[valid - 1]);
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
            product<C, true, true>(state[j], s.k, s.delta, r, c);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * warps;
        const int r = (ti / (V / N)) * 16;
        const int c = (ti % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
}

template <int C, int V, int BLOCKS = 1>
static bool init(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        ggml_cuda_set_device(device);
        if (sizeof(shared<C, V>) > ggml_cuda_info().devices[device].smpbo) {
            return;
        }
        const auto status = cudaFuncSetAttribute((const void *) gdn_single<C, V, BLOCKS>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(shared<C, V>));
        available[device] = status == cudaSuccess;
        if (status != cudaSuccess) {
            (void) cudaGetLastError();
        }
    });
    return available[device];
}

enum class gdn_path {
    ar,
    slice32_one_block,
    slice32_two_blocks,
    slice64,
    whole_head,
    tc_32_8c_ntl4,
    tc_32_8c_ntl2,
    tc_32_16c
};

// =================================================================================================
// SM80+ Transposed C=32 3xFP16 GDN Tensor-Core Scan (NP=3, split SMEM <= 97,824 B)
// =================================================================================================
static constexpr int GCH      = 32;
static constexpr int GTC_KP   = D + 8;       // 136 halves: 0-conflict ldmatrix stride for K/Q
static constexpr int GTC_PP   = GCH + 8;     // 40 halves:  0-conflict ldmatrix stride for T/P
static constexpr int GTP      = GCH + 4;     // 36 floats:  Gram / A / T workspace stride
static constexpr int GTC_VP16 = D + 4;       // 132 floats: V SMEM stride for 16c (8 warps)
template <int NTL>
static constexpr int kGtcVp8  = D / NTL + 8; // 40 (NTL=4) or 72 (NTL=2): 16B aligned + 0-conflict LDS
static constexpr int GTC_CW16 = D / 16;      // 8 warps
static constexpr int GTC_CW8  = D / 8;       // 16 warps total across head
static constexpr int GTC_NB   = 64;          // max chunks per super-block (2048 tokens)

static constexpr size_t kTcPrepSmem =
    (size_t) 4 * GCH * GTC_KP * 2 + 2 * (size_t) GCH * GTP * 4 + 8 * 8 + 16 * 4; // 78,976 B
static constexpr size_t kTcScan16cSmemSplit =
    2 * (4 * (size_t) GCH * GTC_KP * 2 + (size_t) GCH * 16) +
    (size_t) GCH * GTC_VP16 * 4 + 4 * (size_t) GCH * GTC_PP * 2 + 32;            // 97,824 B
template <int NTL>
static constexpr size_t kTcScan8cSmemSplit =
    2 * (4 * (size_t) GCH * GTC_KP * 2 + (size_t) GCH * 16) +
    (size_t) GCH * kGtcVp8<NTL> * 4 + 4 * (size_t) GCH * GTC_PP * 2 + 32;        // 86,048 B (NTL=4), 90,144 B (NTL=2)

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static __device__ __forceinline__ float gtc_pow2(int e) {
    return __int_as_float((e + 127) << 23);
}

static __device__ __forceinline__ int gtc_scale_exp(float m) {
    if (!(m > 0.0f) || !isfinite(m)) {
        return 0;
    }
    const int e = 14 - ((__float_as_int(m) >> 23) - 127);
    return e < -40 ? -40 : (e > 40 ? 40 : e);
}

static __device__ __forceinline__ float gtc_warp_max(float v) {
#if defined(AMPERE_MMA_AVAILABLE)
    const float av = isfinite(v) ? fabsf(v) : 0.0f;
    return __uint_as_float(__reduce_max_sync(GGML_CUDA_FULL_THREAD_MASK, __float_as_uint(av)));
#else
    float av = isfinite(v) ? fabsf(v) : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        av = fmaxf(av, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, av, o));
    }
    return av;
#endif
}

static __device__ __forceinline__ void gtc_split_f16x2(float x0, float x1, uint32_t & hi, uint32_t & lo) {
    union { __half2 h; uint32_t u; } cv;
    cv.h = __floats2half2_rn(x0, x1);
    hi = cv.u;
    const float2 r = __half22float2(cv.h);
    const float r0 = (fabsf(r.x) <= 65504.0f) ? (x0 - r.x) : 0.0f;
    const float r1 = (fabsf(r.y) <= 65504.0f) ? (x1 - r.y) : 0.0f;
    cv.h = __floats2half2_rn(r0, r1);
    lo = cv.u;
}

static __device__ __forceinline__ void gtc_split_store4(uint16_t * hi, uint16_t * lo, float4 v, float scale) {
    uint32_t h0, l0, h1, l1;
    gtc_split_f16x2(v.x * scale, v.y * scale, h0, l0);
    gtc_split_f16x2(v.z * scale, v.w * scale, h1, l1);
    *reinterpret_cast<uint2 *>(hi) = make_uint2(h0, h1);
    *reinterpret_cast<uint2 *>(lo) = make_uint2(l0, l1);
}

static __device__ __forceinline__ float4 gtc_lds128(const float4 * p) {
#if defined(AMPERE_MMA_AVAILABLE)
    float4 v;
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
    return v;
#else
    return *p;
#endif
}

static __device__ __forceinline__ void gtc_ldsm_x4(uint32_t (&r)[4], const void * smem) {
#if defined(AMPERE_MMA_AVAILABLE)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(smem)));
#else
    GGML_UNUSED_VARS(r, smem);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void gtc_ldsm_x4_trans(uint32_t (&r)[4], const void * smem) {
#if defined(AMPERE_MMA_AVAILABLE)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(smem)));
#else
    GGML_UNUSED_VARS(r, smem);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ uint32_t gtc_movm_trans(uint32_t x) {
#if defined(AMPERE_MMA_AVAILABLE)
    uint32_t y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
#else
    GGML_UNUSED(x);
    NO_DEVICE_CODE;
    return 0u;
#endif
}

static __device__ __forceinline__ void gtc_mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(AMPERE_MMA_AVAILABLE)
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(c, a, b0, b1);
    NO_DEVICE_CODE;
#endif
}

// 3-pass 3xFP16 MMA (small terms first: lo.hi, hi.lo, hi.hi -> ~22-bit mantissa precision)
static __device__ __forceinline__ void gtc_mma3_f16(
        float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4],
        uint32_t bh0, uint32_t bh1, uint32_t bl0, uint32_t bl1) {
    gtc_mma_f16(c, al, bh0, bh1);
    gtc_mma_f16(c, ah, bl0, bl1);
    gtc_mma_f16(c, ah, bh0, bh1);
}

static __device__ __forceinline__ void gtc_mma3_f16_t(
        float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4],
        uint32_t bh0, uint32_t bh1, uint32_t bl0, uint32_t bl1) {
    gtc_mma_f16(c, ah, bl0, bl1);
    gtc_mma_f16(c, al, bh0, bh1);
    gtc_mma_f16(c, ah, bh0, bh1);
}

static __device__ __forceinline__ void gtc_prod_state_16c(
        const float (&s)[16][4], float sA,
        const uint16_t * kh, const uint16_t * kl,
        const uint16_t * qh, const uint16_t * ql,
        float (&xt)[4][4], float (&qs)[4][4]) {
    const int lane = threadIdx.x & 31;
    const int off  = (8 * (lane >> 4) + (lane & 7)) * GTC_KP + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {
        uint32_t ah[4], al[4];
        gtc_split_f16x2(s[2 * kk][0] * sA,     s[2 * kk][1] * sA,     ah[0], al[0]);
        gtc_split_f16x2(s[2 * kk][2] * sA,     s[2 * kk][3] * sA,     ah[1], al[1]);
        gtc_split_f16x2(s[2 * kk + 1][0] * sA, s[2 * kk + 1][1] * sA, ah[2], al[2]);
        gtc_split_f16x2(s[2 * kk + 1][2] * sA, s[2 * kk + 1][3] * sA, ah[3], al[3]);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int o = off + 16 * hf * GTC_KP + 16 * kk;
            uint32_t bh[4], bl[4];
            gtc_ldsm_x4(bh, kh + o);
            gtc_ldsm_x4(bl, kl + o);
            gtc_mma3_f16(xt[2 * hf],     ah, al, bh[0], bh[1], bl[0], bl[1]);
            gtc_mma3_f16(xt[2 * hf + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
            gtc_ldsm_x4(bh, qh + o);
            gtc_ldsm_x4(bl, ql + o);
            gtc_mma3_f16(qs[2 * hf],     ah, al, bh[0], bh[1], bl[0], bl[1]);
            gtc_mma3_f16(qs[2 * hf + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
}

template <bool SKIP>
static __device__ __forceinline__ void gtc_prod_dt_16c(
        const float (&dt)[4][4], float sD,
        const uint16_t * ph, const uint16_t * pl,
        float (&ot)[4][4]) {
    const int lane = threadIdx.x & 31;
    const int off  = (8 * (lane >> 4) + (lane & 7)) * GTC_PP + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int ks = 0; ks < GCH / 16; ++ks) {
        uint32_t ah[4], al[4];
        gtc_split_f16x2(dt[2 * ks][0] * sD,     dt[2 * ks][1] * sD,     ah[0], al[0]);
        gtc_split_f16x2(dt[2 * ks][2] * sD,     dt[2 * ks][3] * sD,     ah[1], al[1]);
        gtc_split_f16x2(dt[2 * ks + 1][0] * sD, dt[2 * ks + 1][1] * sD, ah[2], al[2]);
        gtc_split_f16x2(dt[2 * ks + 1][2] * sD, dt[2 * ks + 1][3] * sD, ah[3], al[3]);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            if (SKIP && ks == 1 && hf == 0) {
                continue;
            }
            const int o = off + 16 * hf * GTC_PP + 16 * ks;
            uint32_t bh[4], bl[4];
            gtc_ldsm_x4(bh, ph + o);
            gtc_ldsm_x4(bl, pl + o);
            gtc_mma3_f16(ot[2 * hf],     ah, al, bh[0], bh[1], bl[0], bl[1]);
            gtc_mma3_f16(ot[2 * hf + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
}

static __device__ __forceinline__ void gtc_update_state_16c(
        float (&s)[16][4], const float (&dd)[4][4],
        const uint16_t * kh, const uint16_t * kl) {
    const int lane = threadIdx.x & 31;
    const int off  = (8 * ((lane >> 3) & 1) + (lane & 7)) * GTC_KP + 8 * (lane >> 4);
#pragma unroll
    for (int ks = 0; ks < GCH / 16; ++ks) {
        uint32_t ah[4], al[4];
        gtc_split_f16x2(dd[2 * ks][0],     dd[2 * ks][1],     ah[0], al[0]);
        gtc_split_f16x2(dd[2 * ks][2],     dd[2 * ks][3],     ah[1], al[1]);
        gtc_split_f16x2(dd[2 * ks + 1][0], dd[2 * ks + 1][1], ah[2], al[2]);
        gtc_split_f16x2(dd[2 * ks + 1][2], dd[2 * ks + 1][3], ah[3], al[3]);
#pragma unroll
        for (int hf = 0; hf < D / 16; ++hf) {
            const int o = off + 16 * ks * GTC_KP + 16 * hf;
            uint32_t bh[4], bl[4];
            gtc_ldsm_x4_trans(bh, kh + o);
            gtc_ldsm_x4_trans(bl, kl + o);
            gtc_mma3_f16(s[2 * hf],     ah, al, bh[0], bh[1], bl[0], bl[1]);
            gtc_mma3_f16(s[2 * hf + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
}

static __device__ __forceinline__ void gtc_prod_state_8c(
        const float (&s)[8][4], float sA,
        const uint16_t * kh, const uint16_t * kl,
        const uint16_t * qh, const uint16_t * ql,
        float (&x)[2][4], float (&qs)[2][4]) {
    const int lane  = threadIdx.x & 31;
    const int a_off = (8 * ((lane >> 3) & 1) + (lane & 7)) * GTC_KP + 8 * (lane >> 4);
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {
        uint32_t h0, l0, h1, l1;
        gtc_split_f16x2(s[kk][0] * sA, s[kk][1] * sA, h0, l0);
        gtc_split_f16x2(s[kk][2] * sA, s[kk][3] * sA, h1, l1);
        const uint32_t bh0 = gtc_movm_trans(h0), bh1 = gtc_movm_trans(h1);
        const uint32_t bl0 = gtc_movm_trans(l0), bl1 = gtc_movm_trans(l1);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int o = a_off + 16 * mt * GTC_KP + 16 * kk;
            uint32_t ah[4], al[4];
            gtc_ldsm_x4(ah, kh + o);
            gtc_ldsm_x4(al, kl + o);
            gtc_mma3_f16_t(x[mt], ah, al, bh0, bh1, bl0, bl1);
            gtc_ldsm_x4(ah, qh + o);
            gtc_ldsm_x4(al, ql + o);
            gtc_mma3_f16_t(qs[mt], ah, al, bh0, bh1, bl0, bl1);
        }
    }
}

template <bool SKIP>
static __device__ __forceinline__ void gtc_prod_dt_8c(
        const float (&dt)[2][4], float sD,
        const uint16_t * ph, const uint16_t * pl,
        float (&ot)[2][4]) {
    const int lane  = threadIdx.x & 31;
    const int a_off = (8 * ((lane >> 3) & 1) + (lane & 7)) * GTC_PP + 8 * (lane >> 4);
#pragma unroll
    for (int ks = 0; ks < GCH / 16; ++ks) {
        uint32_t h0, l0, h1, l1;
        gtc_split_f16x2(dt[ks][0] * sD, dt[ks][1] * sD, h0, l0);
        gtc_split_f16x2(dt[ks][2] * sD, dt[ks][3] * sD, h1, l1);
        const uint32_t bh0 = gtc_movm_trans(h0), bh1 = gtc_movm_trans(h1);
        const uint32_t bl0 = gtc_movm_trans(l0), bl1 = gtc_movm_trans(l1);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            if (SKIP && ks == 1 && mt == 0) {
                continue;
            }
            const int o = a_off + 16 * mt * GTC_PP + 16 * ks;
            uint32_t ah[4], al[4];
            gtc_ldsm_x4(ah, ph + o);
            gtc_ldsm_x4(al, pl + o);
            gtc_mma3_f16_t(ot[mt], ah, al, bh0, bh1, bl0, bl1);
        }
    }
}

static __device__ __forceinline__ void gtc_update_state_8c(
        float (&s)[8][4], const float (&dd)[2][4],
        const uint16_t * kh, const uint16_t * kl) {
    const int lane   = threadIdx.x & 31;
    const int at_off = (8 * (lane >> 4) + (lane & 7)) * GTC_KP + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int ks = 0; ks < GCH / 16; ++ks) {
        uint32_t h0, l0, h1, l1;
        gtc_split_f16x2(dd[ks][0], dd[ks][1], h0, l0);
        gtc_split_f16x2(dd[ks][2], dd[ks][3], h1, l1);
        const uint32_t bh0 = gtc_movm_trans(h0), bh1 = gtc_movm_trans(h1);
        const uint32_t bl0 = gtc_movm_trans(l0), bl1 = gtc_movm_trans(l1);
#pragma unroll
        for (int mt = 0; mt < D / 16; ++mt) {
            const int o = at_off + 16 * ks * GTC_KP + 16 * mt;
            uint32_t ah[4], al[4];
            gtc_ldsm_x4_trans(ah, kh + o);
            gtc_ldsm_x4_trans(al, kl + o);
            gtc_mma3_f16_t(s[mt], ah, al, bh0, bh1, bl0, bl1);
        }
    }
}

static __global__ void __launch_bounds__(256) gdn_tc_prep_kernel(
        const ggml_cuda_gdn_mma_args a,
        uint16_t * __restrict__ ti,
        float4   * __restrict__ te,
        float4   * __restrict__ sc,
        uint16_t * __restrict__ kq,
        uint16_t * __restrict__ pi,
        int64_t sb_t0,
        int nch_sb) {
#if defined(AMPERE_MMA_AVAILABLE)
    extern __shared__ __align__(16) float gsm[];
    uint16_t * im    = reinterpret_cast<uint16_t *>(gsm);                   // [4][GCH][GTC_KP] (69,632 B)
    float    * skk   = gsm + 4 * GCH * GTC_KP / 2;                          // [GCH][GTP]       (4,608 B)
    float    * sqk   = skk + GCH * GTP;                                     // [GCH][GTP]       (4,608 B)
    float2   * s_te  = reinterpret_cast<float2 *>(sqk + GCH * GTP);         // [8]              (64 B)
    float    * s_max = reinterpret_cast<float *>(s_te + 8);                 // [16]             (64 B)
    float    * sa    = gsm;                                                 // [4][GCH][GTP]    (18,432 B, aliases im)

    const int ch   = blockIdx.x;
    const int qh   = blockIdx.y;
    const int seq  = blockIdx.z;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int64_t tb   = sb_t0 + (int64_t) ch * GCH;
    const int     n    = (int) min((int64_t) GCH, a.n_tokens - tb);
    const int64_t qoff = (seq / a.rq3) * a.sq3 + qh * a.sq1;

    float inv_sK = 1.0f;
    float inv_sQ = 1.0f;
    {
        constexpr int NP = GCH * D / 4 / 256; // 4 float4s per thread
        float4 kv[NP], qv[NP];
        float mk = 0.0f;
        float mq = 0.0f;
#pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int p = tid + 256 * m;
            const int t = p / (D / 4);
            const int r = (p % (D / 4)) * 4;
            if (t < n) {
                const float * kp = a.k + qoff + (tb + t) * a.sq2 + r;
                const float * qp = a.q + qoff + (tb + t) * a.sq2 + r;
                if ((reinterpret_cast<uintptr_t>(kp) & 15u) == 0u) {
                    kv[m] = *reinterpret_cast<const float4 *>(kp);
                } else {
                    kv[m] = make_float4(kp[0], kp[1], kp[2], kp[3]);
                }
                if ((reinterpret_cast<uintptr_t>(qp) & 15u) == 0u) {
                    qv[m] = *reinterpret_cast<const float4 *>(qp);
                } else {
                    qv[m] = make_float4(qp[0], qp[1], qp[2], qp[3]);
                }
                qv[m].x *= a.scale;
                qv[m].y *= a.scale;
                qv[m].z *= a.scale;
                qv[m].w *= a.scale;
            } else {
                kv[m] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                qv[m] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            mk = fmaxf(mk, fmaxf(fmaxf(fabsf(kv[m].x), fabsf(kv[m].y)), fmaxf(fabsf(kv[m].z), fabsf(kv[m].w))));
            mq = fmaxf(mq, fmaxf(fmaxf(fabsf(qv[m].x), fabsf(qv[m].y)), fmaxf(fabsf(qv[m].z), fabsf(qv[m].w))));
        }
        mk = gtc_warp_max(mk);
        mq = gtc_warp_max(mq);
        if (lane == 0) {
            s_max[warp]     = mk;
            s_max[8 + warp] = mq;
        }
        __syncthreads();
        float gmk = 0.0f, gmq = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            gmk = fmaxf(gmk, s_max[w]);
            gmq = fmaxf(gmq, s_max[8 + w]);
        }
        const int ek = gtc_scale_exp(gmk);
        const int eq = gtc_scale_exp(gmq);
        const float sK = gtc_pow2(ek);
        const float sQ = gtc_pow2(eq);
        inv_sK = gtc_pow2(-ek);
        inv_sQ = gtc_pow2(-eq);

        uint16_t * img = kq + (((size_t) seq * nch_sb + ch) * a.H_k + qh) * 4 * GCH * D;
#pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int p = tid + 256 * m;
            const int t = p / (D / 4);
            const int r = (p % (D / 4)) * 4;
            const int o = t * GTC_KP + r;
            gtc_split_store4(im + o,                    im + GCH * GTC_KP + o,             kv[m], sK);
            gtc_split_store4(im + 2 * GCH * GTC_KP + o, im + 3 * GCH * GTC_KP + o,         qv[m], sQ);
            gtc_split_store4(img + t * D + r,           img + GCH * D + t * D + r,         kv[m], sK);
            gtc_split_store4(img + 2 * GCH * D + t * D + r, img + 3 * GCH * D + t * D + r, qv[m], sQ);
        }
    }
    __syncthreads();

    {
        const int pr = warp >> 2, mt = (warp >> 1) & 1, np = warp & 1;
        const uint16_t * ah_ = im + 2 * pr * GCH * GTC_KP + (16 * mt + (lane & 7) + 8 * ((lane >> 3) & 1)) * GTC_KP + 8 * (lane >> 4);
        const uint16_t * bh_ = im + (16 * np + 8 * (lane >> 4) + (lane & 7)) * GTC_KP + 8 * ((lane >> 3) & 1);
        float c[2][4] = {};
#pragma unroll
        for (int kk = 0; kk < D / 16; ++kk) {
            uint32_t ah[4], al[4], bh[4], bl[4];
            gtc_ldsm_x4(ah, ah_ + 16 * kk);
            gtc_ldsm_x4(al, ah_ + GCH * GTC_KP + 16 * kk);
            gtc_ldsm_x4(bh, bh_ + 16 * kk);
            gtc_ldsm_x4(bl, bh_ + GCH * GTC_KP + 16 * kk);
            gtc_mma3_f16(c[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
            gtc_mma3_f16(c[1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
        float * g = pr ? sqk : skk;
        const float unscale = pr ? (inv_sQ * inv_sK) : (inv_sK * inv_sK);
        const int gid = lane >> 2, tig = lane & 3;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int t = 16 * mt + gid + 8 * (q >> 1);
                const int i = 16 * np + 8 * j + 2 * tig + (q & 1);
                g[t * GTP + i] = i <= t ? c[j][q] * unscale : 0.0f;
            }
        }
    }
    __syncthreads();

    const int VPK = (int) (a.H / a.H_k);
    for (int j0 = 0; j0 < VPK; j0 += 4) {
        const int nv      = min(4, VPK - j0);
        const int j       = warp & 3;
        const bool active = j < nv;
        const int vh      = qh + (j0 + j) * (int) a.H_k;
        const int i       = lane;
        const bool pv     = active && (i < n);
        const int64_t bo  = (int64_t) seq * a.sb3 + (tb + i) * a.sb2 + (int64_t) vh * a.sb1;
        const float b     = pv ? a.beta[bo] : 0.0f;
        float gam         = pv ? a.g[bo]    : 0.0f;

        if (active) {
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const float u = __shfl_up_sync(GGML_CUDA_FULL_THREAD_MASK, gam, o);
                if (lane >= o) {
                    gam += u;
                }
            }
            if (warp >= 4) {
                float pv_col[GCH];
                float mp4[4] = {};
#pragma unroll
                for (int t = 0; t < GCH; ++t) {
                    const float gt = __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, gam, t);
                    const float p  = (i <= t) ? expf(gt - gam) * sqk[t * GTP + i] : 0.0f;
                    pv_col[t] = p;
                    mp4[t & 3] = fmaxf(mp4[t & 3], fabsf(p));
                }
                const int   ep     = gtc_scale_exp(gtc_warp_max(fmaxf(fmaxf(mp4[0], mp4[1]), fmaxf(mp4[2], mp4[3]))));
                const float sP     = gtc_pow2(ep);
                const float inv_sP = gtc_pow2(-ep);
                uint16_t * Ph = pi + (((size_t) seq * nch_sb + ch) * a.H + vh) * 2 * GCH * GCH;
                uint16_t * Pl = Ph + GCH * GCH;
#pragma unroll
                for (int t = 0; t < GCH; ++t) {
                    const float x = pv_col[t] * sP;
                    const __half hi = __float2half_rn(x);
                    Ph[t * GCH + i] = __half_as_ushort(hi);
                    Pl[t * GCH + i] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
                }
                const float gL = __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, gam, GCH - 1);
                sc[(((size_t) seq * nch_sb + ch) * a.H + vh) * GCH + i] = make_float4(b, expf(gam), expf(gL - gam), gam);
                if (i == 0) {
                    s_te[j].y = inv_sP;
                }
            } else {
                float * ax = sa + j * GCH * GTP;
#pragma unroll
                for (int t = 0; t < GCH; ++t) {
                    const float gt = __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, gam, t);
                    const float bt = __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, b,   t);
                    ax[t * GTP + i] = i < t ? bt * expf(gt - gam) * skk[t * GTP + i] : (i == t ? 1.0f : 0.0f);
                }
                __syncwarp();
                float tv[GCH];
                tv[0] = (i == 0) ? 1.0f : 0.0f;
#pragma unroll
                for (int t = 1; t < GCH; ++t) {
                    float v = 0.0f;
#pragma unroll
                    for (int k = 0; k < t; ++k) {
                        v = fmaf(-ax[t * GTP + k], tv[k], v);
                    }
                    tv[t] = i < t ? v : (i == t ? 1.0f : 0.0f);
                }
                float mt4[4] = {};
#pragma unroll
                for (int t = 0; t < GCH; ++t) {
                    mt4[t & 3] = fmaxf(mt4[t & 3], fabsf(tv[t]));
                }
                const int   et     = gtc_scale_exp(gtc_warp_max(fmaxf(fmaxf(mt4[0], mt4[1]), fmaxf(mt4[2], mt4[3]))));
                const float sT     = gtc_pow2(et);
                const float inv_sT = gtc_pow2(-et);
                uint16_t * Th = ti + (((size_t) seq * nch_sb + ch) * a.H + vh) * 2 * GCH * GCH;
                uint16_t * Tl = Th + GCH * GCH;
#pragma unroll
                for (int t = 0; t < GCH; ++t) {
                    const float x = tv[t] * sT;
                    const __half hi = __float2half_rn(x);
                    Th[t * GCH + i] = __half_as_ushort(hi);
                    Tl[t * GCH + i] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
                }
                if (i == 0) {
                    s_te[j].x = inv_sT;
                }
            }
        }
        __syncthreads();
        if (tid < nv) {
            const int vh_out = qh + (j0 + tid) * (int) a.H_k;
            te[((size_t) seq * nch_sb + ch) * a.H + vh_out] = make_float4(s_te[tid].x, s_te[tid].y, inv_sK, inv_sQ);
        }
        if (j0 + 4 < VPK) {
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(a, ti, te, sc, kq, pi, sb_t0, nch_sb);
    NO_DEVICE_CODE;
#endif
}

static __global__ void __launch_bounds__(GTC_CW16 * 32, 1) gdn_tc_scan_16c_kernel(
        const ggml_cuda_gdn_mma_args a,
        const float    * __restrict__ state_in,
        const uint16_t * __restrict__ tig_,
        const float4   * __restrict__ teg,
        const float4   * __restrict__ scg,
        const uint16_t * __restrict__ kqg,
        const uint16_t * __restrict__ pig,
        int64_t sb_t0,
        int nch_sb) {
#if defined(AMPERE_MMA_AVAILABLE)
    extern __shared__ __align__(16) unsigned char gtc_sm[];
    uint16_t * kh  = reinterpret_cast<uint16_t *>(gtc_sm);                       // [2][GCH][GTC_KP]
    uint16_t * kl  = kh + 2 * GCH * GTC_KP;
    uint16_t * qh  = kl + 2 * GCH * GTC_KP;
    uint16_t * ql  = qh + 2 * GCH * GTC_KP;
    float    * sv  = reinterpret_cast<float *>(ql + 2 * GCH * GTC_KP);          // [GCH][GTC_VP16]
    uint16_t * th  = reinterpret_cast<uint16_t *>(sv + GCH * GTC_VP16);         // [GCH][GTC_PP]
    uint16_t * tl  = th + GCH * GTC_PP;
    uint16_t * ph  = tl + GCH * GTC_PP;
    uint16_t * pl  = ph + GCH * GTC_PP;
    float4   * sc  = reinterpret_cast<float4 *>(pl + GCH * GTC_PP);             // [2][GCH]
    float4   * ste = sc + 2 * GCH;                                              // [2]

    const int vh   = blockIdx.x;
    const int seq  = blockIdx.y;
    const int qhd  = vh % (int) a.H_k;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int ca   = 16 * warp;

    const size_t  soff    = ((size_t) seq * a.H + vh) * D * D;
    const float * st_in   = state_in + soff;
    float       * st_out  = a.state_out + soff;
    const int64_t voff    = (int64_t) seq * a.sv3 + (int64_t) vh * a.sv1;
    float       * out_ptr = a.dst + ((size_t) seq * a.n_tokens * a.H + vh) * D;

    auto stage = [&](int ch, int b, int parts) {
        const int64_t c_t0 = sb_t0 + (int64_t) ch * GCH;
        const int n        = (int) min((int64_t) GCH, a.n_tokens - c_t0);
        if (parts & 1) {
            const uint16_t * img = kqg + (((size_t) seq * nch_sb + ch) * a.H_k + qhd) * 4 * GCH * D;
            constexpr int NT = GTC_CW16 * 32;
            const int m_t0 = tid / (D / 8);
            const int m_r  = (tid % (D / 8)) * 8;
            int n_im = 4;
            asm volatile("" : "+r"(n_im));
#pragma unroll 1
            for (int im = 0; im < n_im; ++im) {
                uint16_t       * dst_im = kh + (im * 2 + b) * GCH * GTC_KP + m_r;
                const uint16_t * src_im = img + (size_t) im * GCH * D + m_r;
#pragma unroll
                for (int m = 0; m < (GCH * D / 8) / NT; ++m) {
                    const int t = m_t0 + (NT / (D / 8)) * m;
                    cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(dst_im + t * GTC_KP), src_im + t * D);
                }
            }
            if (tid < GCH) {
                cp_async_cg_16<0>(
                    ggml_cuda_cvta_generic_to_shared(sc + b * GCH + tid),
                    scg + (((size_t) seq * nch_sb + ch) * a.H + vh) * GCH + tid);
            }
            if (tid == 0) {
                cp_async_cg_16<0>(
                    ggml_cuda_cvta_generic_to_shared(ste + b),
                    teg + ((size_t) seq * nch_sb + ch) * a.H + vh);
            }
        }
        if (parts & 2) {
            constexpr int NT = GTC_CW16 * 32;
#pragma unroll
            for (int m = 0; m < (GCH * D / 4) / NT; ++m) {
                const int p = tid + NT * m;
                const int t = p / (D / 4);
                const int r = (p % (D / 4)) * 4;
                float * dst_sv = sv + t * GTC_VP16 + r;
                if (t < n) {
                    const float * vp = a.v + voff + (c_t0 + t) * a.sv2 + r;
                    if ((reinterpret_cast<uintptr_t>(vp) & 15u) == 0u) {
                        cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(dst_sv), vp);
                    } else {
                        *reinterpret_cast<float4 *>(dst_sv) = make_float4(vp[0], vp[1], vp[2], vp[3]);
                    }
                } else {
                    *reinterpret_cast<float4 *>(dst_sv) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            const uint16_t * ti_src = tig_ + (((size_t) seq * nch_sb + ch) * a.H + vh) * 2 * GCH * GCH;
            const uint16_t * pi_src = pig  + (((size_t) seq * nch_sb + ch) * a.H + vh) * 2 * GCH * GCH;
            const int g_t0 = tid / (GCH / 8);
            const int g_r  = (tid % (GCH / 8)) * 8;
#pragma unroll
            for (int m = 0; m < (2 * GCH * GCH / 8) / NT; ++m) {
                const int flat_row = g_t0 + (NT / (GCH / 8)) * m;
                const int img_idx  = flat_row / GCH;
                const int row_idx  = flat_row % GCH;
                cp_async_cg_16<0>(
                    ggml_cuda_cvta_generic_to_shared(th + (img_idx * GCH + row_idx) * GTC_PP + g_r),
                    ti_src + flat_row * GCH + g_r);
                cp_async_cg_16<0>(
                    ggml_cuda_cvta_generic_to_shared(ph + (img_idx * GCH + row_idx) * GTC_PP + g_r),
                    pi_src + flat_row * GCH + g_r);
            }
        }
        cp_async_commit_group();
    };

    stage(0, 0, 3);

    float s[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float2 a0 = *reinterpret_cast<const float2 *>(st_in + (ca + gid)     * D + 8 * j + 2 * tig);
        const float2 a1 = *reinterpret_cast<const float2 *>(st_in + (ca + gid + 8) * D + 8 * j + 2 * tig);
        s[j][0] = a0.x;
        s[j][1] = a0.y;
        s[j][2] = a1.x;
        s[j][3] = a1.y;
    }

    for (int ch = 0; ch < nch_sb; ++ch) {
        const int b        = ch & 1;
        const int64_t c_t0 = sb_t0 + (int64_t) ch * GCH;
        const int n        = (int) min((int64_t) GCH, a.n_tokens - c_t0);

        cp_async_wait_all();
        __syncthreads();
        if (ch + 1 < nch_sb) {
            stage(ch + 1, b ^ 1, 1);
        }

        const uint16_t * bkh = kh + b * GCH * GTC_KP;
        const uint16_t * bkl = kl + b * GCH * GTC_KP;
        const uint16_t * bqh = qh + b * GCH * GTC_KP;
        const uint16_t * bql = ql + b * GCH * GTC_KP;
        const float4   * bsc = sc + b * GCH;
        const float4   te_v  = ste[b];

        // (a) X^T = S0^T . K^T, QS^T = S0^T . Q^T
        float ms = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            ms = fmaxf(ms, fmaxf(fmaxf(fabsf(s[j][0]), fabsf(s[j][1])), fmaxf(fabsf(s[j][2]), fabsf(s[j][3]))));
        }
        const int   es = gtc_scale_exp(gtc_warp_max(ms));
        const float sA = gtc_pow2(es);
        float xt[4][4] = {}, qst[4][4] = {};
        gtc_prod_state_16c(s, sA, bkh, bkl, bqh, bql, xt, qst);

        // (b) Y^T = beta_i (V^T - exp(gamma_i) * 2^-(es + ek) * X^T)
        const float eS_k = te_v.z * gtc_pow2(-es);
        float yt[4][4];
        float my = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float4 s0 = gtc_lds128(bsc + 8 * nt + 2 * tig);
            const float4 s1 = gtc_lds128(bsc + 8 * nt + 2 * tig + 1);
            const int r0 = 8 * nt + 2 * tig;
            const int r1 = r0 + 1;
            const float e0 = s0.y * eS_k, e1 = s1.y * eS_k;
            yt[nt][0] = s0.x * (sv[r0 * GTC_VP16 + ca + gid]     - e0 * xt[nt][0]);
            yt[nt][1] = s1.x * (sv[r1 * GTC_VP16 + ca + gid]     - e1 * xt[nt][1]);
            yt[nt][2] = s0.x * (sv[r0 * GTC_VP16 + ca + gid + 8] - e0 * xt[nt][2]);
            yt[nt][3] = s1.x * (sv[r1 * GTC_VP16 + ca + gid + 8] - e1 * xt[nt][3]);
            my = fmaxf(my, fmaxf(fmaxf(fabsf(yt[nt][0]), fabsf(yt[nt][1])), fmaxf(fabsf(yt[nt][2]), fabsf(yt[nt][3]))));
        }
        const int   ey = gtc_scale_exp(gtc_warp_max(my));
        const float sY = gtc_pow2(ey);

        // (c) D^T = Y^T . T^T
        float dt[4][4] = {};
        gtc_prod_dt_16c<true>(yt, sY, th, tl, dt);
        const float uDT = gtc_pow2(-ey) * te_v.x;
        float md = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                dt[nt][q] *= uDT;
                md = fmaxf(md, fabsf(dt[nt][q]));
            }
        }
        const int   ed = gtc_scale_exp(gtc_warp_max(md));
        const float sD = gtc_pow2(ed);

        // (d) o^T = exp(gamma_t) * QS^T + D^T . P^T
        const float q_to_dp = gtc_pow2(ed - es) * (te_v.w / te_v.y);
        float ot[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float g0 = gtc_lds128(bsc + 8 * nt + 2 * tig).y     * q_to_dp;
            const float g1 = gtc_lds128(bsc + 8 * nt + 2 * tig + 1).y * q_to_dp;
            ot[nt][0] = qst[nt][0] * g0;
            ot[nt][1] = qst[nt][1] * g1;
            ot[nt][2] = qst[nt][2] * g0;
            ot[nt][3] = qst[nt][3] * g1;
        }
        gtc_prod_dt_16c<true>(dt, sD, ph, pl, ot);
        const float uOT = te_v.y * gtc_pow2(-ed);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int t = 8 * nt + 2 * tig + (q & 1);
                if (t < n) {
                    out_ptr[(c_t0 + t) * a.H * D + ca + gid + 8 * (q >> 1)] = ot[nt][q] * uOT;
                }
            }
        }

        __syncthreads();
        if (ch + 1 < nch_sb) {
            stage(ch + 1, b ^ 1, 2);
        }

        // (e) S^T = exp(gL) * S0^T + Dd^T . K
        const float sPre = gtc_lds128(bsc + GCH - 1).y * (gtc_pow2(ed) / te_v.z);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                s[j][q] *= sPre;
            }
        }
        float dd[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float f0 = gtc_lds128(bsc + 8 * nt + 2 * tig).z     * sD;
            const float f1 = gtc_lds128(bsc + 8 * nt + 2 * tig + 1).z * sD;
            dd[nt][0] = dt[nt][0] * f0;
            dd[nt][1] = dt[nt][1] * f1;
            dd[nt][2] = dt[nt][2] * f0;
            dd[nt][3] = dt[nt][3] * f1;
        }
        gtc_update_state_16c(s, dd, bkh, bkl);
        const float uS = gtc_pow2(-ed) * te_v.z;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                s[j][q] *= uS;
            }
        }
    }

#pragma unroll
    for (int j = 0; j < 16; ++j) {
        *reinterpret_cast<float2 *>(st_out + (ca + gid)     * D + 8 * j + 2 * tig) = make_float2(s[j][0], s[j][1]);
        *reinterpret_cast<float2 *>(st_out + (ca + gid + 8) * D + 8 * j + 2 * tig) = make_float2(s[j][2], s[j][3]);
    }
#else
    GGML_UNUSED_VARS(a, state_in, tig_, teg, scg, kqg, pig, sb_t0, nch_sb);
    NO_DEVICE_CODE;
#endif
}

template <int NTL>
static __global__ void __launch_bounds__((GTC_CW8 / NTL) * 32, 1) gdn_tc_scan_8c_kernel(
        const ggml_cuda_gdn_mma_args a,
        const float    * __restrict__ state_in,
        const uint16_t * __restrict__ tig_,
        const float4   * __restrict__ teg,
        const float4   * __restrict__ scg,
        const uint16_t * __restrict__ kqg,
        const uint16_t * __restrict__ pig,
        int64_t sb_t0,
        int nch_sb) {
#if defined(AMPERE_MMA_AVAILABLE)
    constexpr int NW = GTC_CW8 / NTL;
    constexpr int NT = NW * 32;
    constexpr int VP = kGtcVp8<NTL>;
    static_assert((4 * GCH * D / 8) % NT == 0 && (GCH * (D / NTL) / 4) % NT == 0 && (2 * GCH * GCH / 8) % NT == 0,
                  "gdn_tc_scan_8c_kernel: aligned cp.async staging");

    extern __shared__ __align__(16) unsigned char gtc_sm[];
    uint16_t * kh  = reinterpret_cast<uint16_t *>(gtc_sm);                       // [2][GCH][GTC_KP]
    uint16_t * kl  = kh + 2 * GCH * GTC_KP;
    uint16_t * qh  = kl + 2 * GCH * GTC_KP;
    uint16_t * ql  = qh + 2 * GCH * GTC_KP;
    float    * sv  = reinterpret_cast<float *>(ql + 2 * GCH * GTC_KP);          // [GCH][VP]
    uint16_t * th  = reinterpret_cast<uint16_t *>(sv + GCH * VP);               // [GCH][GTC_PP]
    uint16_t * tl  = th + GCH * GTC_PP;
    uint16_t * ph  = tl + GCH * GTC_PP;
    uint16_t * pl  = ph + GCH * GTC_PP;
    float4   * sc  = reinterpret_cast<float4 *>(pl + GCH * GTC_PP);             // [2][GCH]
    float4   * ste = sc + 2 * GCH;                                              // [2]

    const int vh   = blockIdx.x / NTL;
    const int cb   = (blockIdx.x % NTL) * (D / NTL);
    const int seq  = blockIdx.y;
    const int qhd  = vh % (int) a.H_k;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int c0   = 8 * warp;
    const int ca   = cb + c0;

    const size_t  soff    = ((size_t) seq * a.H + vh) * D * D;
    const float * st_in   = state_in + soff;
    float       * st_out  = a.state_out + soff;
    const int64_t voff    = (int64_t) seq * a.sv3 + (int64_t) vh * a.sv1;
    float       * out_ptr = a.dst + ((size_t) seq * a.n_tokens * a.H + vh) * D;

    auto stage = [&](int ch, int b, int parts) {
        const int64_t c_t0 = sb_t0 + (int64_t) ch * GCH;
        const int n        = (int) min((int64_t) GCH, a.n_tokens - c_t0);
        if (parts & 1) {
            const uint16_t * img = kqg + (((size_t) seq * nch_sb + ch) * a.H_k + qhd) * 4 * GCH * D;
            const int m_t0 = tid / (D / 8);
            const int m_r  = (tid % (D / 8)) * 8;
            int n_im = 4;
            asm volatile("" : "+r"(n_im));
#pragma unroll 1
            for (int im = 0; im < n_im; ++im) {
                uint16_t       * dst_im = kh + (im * 2 + b) * GCH * GTC_KP + m_r;
                const uint16_t * src_im = img + (size_t) im * GCH * D + m_r;
#pragma unroll
                for (int m = 0; m < (GCH * D / 8) / NT; ++m) {
                    const int t = m_t0 + (NT / (D / 8)) * m;
                    cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(dst_im + t * GTC_KP), src_im + t * D);
                }
            }
            if (tid < GCH) {
                cp_async_cg_16<0>(
                    ggml_cuda_cvta_generic_to_shared(sc + b * GCH + tid),
                    scg + (((size_t) seq * nch_sb + ch) * a.H + vh) * GCH + tid);
            }
            if (tid == 0) {
                cp_async_cg_16<0>(
                    ggml_cuda_cvta_generic_to_shared(ste + b),
                    teg + ((size_t) seq * nch_sb + ch) * a.H + vh);
            }
        }
        if (parts & 2) {
            constexpr int V_SLICE = D / NTL;
#pragma unroll
            for (int m = 0; m < (GCH * V_SLICE / 4) / NT; ++m) {
                const int p = tid + NT * m;
                const int t = p / (V_SLICE / 4);
                const int r = (p % (V_SLICE / 4)) * 4;
                float * dst_sv = sv + t * VP + r;
                if (t < n) {
                    const float * vp = a.v + voff + (c_t0 + t) * a.sv2 + cb + r;
                    if ((reinterpret_cast<uintptr_t>(vp) & 15u) == 0u) {
                        cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(dst_sv), vp);
                    } else {
                        *reinterpret_cast<float4 *>(dst_sv) = make_float4(vp[0], vp[1], vp[2], vp[3]);
                    }
                } else {
                    *reinterpret_cast<float4 *>(dst_sv) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            const uint16_t * ti_src = tig_ + (((size_t) seq * nch_sb + ch) * a.H + vh) * 2 * GCH * GCH;
            const uint16_t * pi_src = pig  + (((size_t) seq * nch_sb + ch) * a.H + vh) * 2 * GCH * GCH;
            const int g_t0 = tid / (GCH / 8);
            const int g_r  = (tid % (GCH / 8)) * 8;
#pragma unroll
            for (int m = 0; m < (2 * GCH * GCH / 8) / NT; ++m) {
                const int flat_row = g_t0 + (NT / (GCH / 8)) * m;
                const int img_idx  = flat_row / GCH;
                const int row_idx  = flat_row % GCH;
                cp_async_cg_16<0>(
                    ggml_cuda_cvta_generic_to_shared(th + (img_idx * GCH + row_idx) * GTC_PP + g_r),
                    ti_src + flat_row * GCH + g_r);
                cp_async_cg_16<0>(
                    ggml_cuda_cvta_generic_to_shared(ph + (img_idx * GCH + row_idx) * GTC_PP + g_r),
                    pi_src + flat_row * GCH + g_r);
            }
        }
        cp_async_commit_group();
    };

    stage(0, 0, 3);

    float s[8][4];
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {
        const float * p0 = st_in + (ca + 2 * tig)     * D + 16 * kk + gid;
        const float * p1 = st_in + (ca + 2 * tig + 1) * D + 16 * kk + gid;
        s[kk][0] = p0[0];
        s[kk][1] = p1[0];
        s[kk][2] = p0[8];
        s[kk][3] = p1[8];
    }

    for (int ch = 0; ch < nch_sb; ++ch) {
        const int b        = ch & 1;
        const int64_t c_t0 = sb_t0 + (int64_t) ch * GCH;
        const int n        = (int) min((int64_t) GCH, a.n_tokens - c_t0);

        cp_async_wait_all();
        __syncthreads();
        if (ch + 1 < nch_sb) {
            stage(ch + 1, b ^ 1, 1);
        }

        const uint16_t * bkh = kh + b * GCH * GTC_KP;
        const uint16_t * bkl = kl + b * GCH * GTC_KP;
        const uint16_t * bqh = qh + b * GCH * GTC_KP;
        const uint16_t * bql = ql + b * GCH * GTC_KP;
        const float4   * bsc = sc + b * GCH;
        const float4   te_v  = ste[b];

        // (a) X = K . S, QS = Q . S
        float ms = 0.0f;
#pragma unroll
        for (int kk = 0; kk < D / 16; ++kk) {
            ms = fmaxf(ms, fmaxf(fmaxf(fabsf(s[kk][0]), fabsf(s[kk][1])), fmaxf(fabsf(s[kk][2]), fabsf(s[kk][3]))));
        }
        const int   es = gtc_scale_exp(gtc_warp_max(ms));
        const float sA = gtc_pow2(es);
        float xt[2][4] = {}, qst[2][4] = {};
        gtc_prod_state_8c(s, sA, bkh, bkl, bqh, bql, xt, qst);

        // (b) Y = beta_i (V - exp(gamma_i) * 2^-(es + ek) * X)
        const float eS_k = te_v.z * gtc_pow2(-es);
        float yt[2][4];
        float my = 0.0f;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float4 s0 = gtc_lds128(bsc + 16 * mt + gid);
            const float4 s1 = gtc_lds128(bsc + 16 * mt + gid + 8);
            const int r0 = 16 * mt + gid;
            const int r1 = r0 + 8;
            const float e0 = s0.y * eS_k, e1 = s1.y * eS_k;
            const float2 v0 = *reinterpret_cast<const float2 *>(sv + r0 * VP + c0 + 2 * tig);
            const float2 v1 = *reinterpret_cast<const float2 *>(sv + r1 * VP + c0 + 2 * tig);
            yt[mt][0] = s0.x * (v0.x - e0 * xt[mt][0]);
            yt[mt][1] = s0.x * (v0.y - e0 * xt[mt][1]);
            yt[mt][2] = s1.x * (v1.x - e1 * xt[mt][2]);
            yt[mt][3] = s1.x * (v1.y - e1 * xt[mt][3]);
            my = fmaxf(my, fmaxf(fmaxf(fabsf(yt[mt][0]), fabsf(yt[mt][1])), fmaxf(fabsf(yt[mt][2]), fabsf(yt[mt][3]))));
        }
        const int   ey = gtc_scale_exp(gtc_warp_max(my));
        const float sY = gtc_pow2(ey);

        // (c) D = T . Y
        float dt[2][4] = {};
        gtc_prod_dt_8c<true>(yt, sY, th, tl, dt);
        const float uDT = gtc_pow2(-ey) * te_v.x;
        float md = 0.0f;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                dt[mt][q] *= uDT;
                md = fmaxf(md, fabsf(dt[mt][q]));
            }
        }
        const int   ed = gtc_scale_exp(gtc_warp_max(md));
        const float sD = gtc_pow2(ed);

        // (d) o = exp(gamma_t) * QS + P . D
        const float q_to_dp = gtc_pow2(ed - es) * (te_v.w / te_v.y);
        float ot[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float g0 = gtc_lds128(bsc + 16 * mt + gid).y     * q_to_dp;
            const float g1 = gtc_lds128(bsc + 16 * mt + gid + 8).y * q_to_dp;
            ot[mt][0] = qst[mt][0] * g0;
            ot[mt][1] = qst[mt][1] * g0;
            ot[mt][2] = qst[mt][2] * g1;
            ot[mt][3] = qst[mt][3] * g1;
        }
        gtc_prod_dt_8c<true>(dt, sD, ph, pl, ot);
        const float uOT = te_v.y * gtc_pow2(-ed);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int t0 = 16 * mt + gid;
            const int t1 = t0 + 8;
            if (t0 < n) {
                *reinterpret_cast<float2 *>(out_ptr + (c_t0 + t0) * a.H * D + ca + 2 * tig) =
                    make_float2(ot[mt][0] * uOT, ot[mt][1] * uOT);
            }
            if (t1 < n) {
                *reinterpret_cast<float2 *>(out_ptr + (c_t0 + t1) * a.H * D + ca + 2 * tig) =
                    make_float2(ot[mt][2] * uOT, ot[mt][3] * uOT);
            }
        }

        __syncthreads();
        if (ch + 1 < nch_sb) {
            stage(ch + 1, b ^ 1, 2);
        }

        // (e) S = exp(gL) * S0 + K^T . Dd
        const float sPre = gtc_lds128(bsc + GCH - 1).y * (gtc_pow2(ed) / te_v.z);
#pragma unroll
        for (int kk = 0; kk < D / 16; ++kk) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                s[kk][q] *= sPre;
            }
        }
        float dd[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float f0 = gtc_lds128(bsc + 16 * mt + gid).z     * sD;
            const float f1 = gtc_lds128(bsc + 16 * mt + gid + 8).z * sD;
            dd[mt][0] = dt[mt][0] * f0;
            dd[mt][1] = dt[mt][1] * f0;
            dd[mt][2] = dt[mt][2] * f1;
            dd[mt][3] = dt[mt][3] * f1;
        }
        gtc_update_state_8c(s, dd, bkh, bkl);
        const float uS = gtc_pow2(-ed) * te_v.z;
#pragma unroll
        for (int kk = 0; kk < D / 16; ++kk) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                s[kk][q] *= uS;
            }
        }
    }

#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {
        float * p0 = st_out + (ca + 2 * tig)     * D + 16 * kk + gid;
        float * p1 = st_out + (ca + 2 * tig + 1) * D + 16 * kk + gid;
        p0[0] = s[kk][0];
        p1[0] = s[kk][1];
        p0[8] = s[kk][2];
        p1[8] = s[kk][3];
    }
#else
    GGML_UNUSED_VARS(a, state_in, tig_, teg, scg, kqg, pig, sb_t0, nch_sb);
    NO_DEVICE_CODE;
#endif
}

template <int TAG, typename KernelFn>
static bool init_tc_smem(int device, KernelFn kernel, size_t smem_bytes) {
    static std::mutex lock;
    static bool initialized[GGML_CUDA_MAX_DEVICES] = {};
    static bool available[GGML_CUDA_MAX_DEVICES]   = {};

    std::lock_guard<std::mutex> guard(lock);
    if (!initialized[device]) {
        initialized[device] = true;
        const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_bytes);
        available[device] = (status == cudaSuccess);
        if (status != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
    return available[device];
}

static bool init_tc_prep(int device) {
    return init_tc_smem<0>(device, gdn_tc_prep_kernel, kTcPrepSmem);
}

template <int NTL>
static bool init_tc_scan_8c(int device) {
    return init_tc_smem<100 + NTL>(device, gdn_tc_scan_8c_kernel<NTL>, kTcScan8cSmemSplit<NTL>);
}

static bool init_tc_scan_16c(int device) {
    return init_tc_smem<200>(device, gdn_tc_scan_16c_kernel, kTcScan16cSmemSplit);
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static gdn_path select_gdn_mma_path(int device, const ggml_cuda_gdn_mma_args & a) {
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    if (!a.eligible || a.H_k <= 0 || a.H <= 0 || (a.H % a.H_k) != 0 || a.n_tokens < 32 ||
        a.n_tokens > INT64_MAX - 32 || a.rq3 <= 0 || a.n_seqs <= 0 || a.n_seqs > INT_MAX / std::max<int64_t>(1, a.H * 4)) {
        return gdn_path::ar;
    }
    const auto & info = ggml_cuda_info().devices[device];
#ifdef GGML_USE_HIP
    if (a.H_k != 16 || (a.H != 16 && a.H != 32 && a.H != 48 && a.H != 64) || a.n_tokens < 64) {
        return gdn_path::ar;
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(info.cc)) {
        if (a.n_tokens < 2048) {
            return gdn_path::ar;
        }
        return init<16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    if (GGML_CUDA_CC_IS_CDNA(info.cc)) {
        if (!amd_mfma_available(info.cc)) {
            return gdn_path::ar;
        }
        const int64_t blocks            = a.H * a.n_seqs * 2;
        const int64_t blocks_nwaves     = (blocks + info.nsm - 1) / info.nsm;
        const int64_t blocks_efficiency = 100 * blocks / (info.nsm * blocks_nwaves);
        if (blocks_nwaves > 1 && blocks_efficiency < 60) {
            return gdn_path::ar;
        }
        return init<16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    return gdn_path::ar;
#elif defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(info);
    return gdn_path::ar;
#else
    if (ampere_mma_available(info.cc) && init_tc_prep(device)) {
        const int64_t head_seqs = a.H * a.n_seqs;
        if (head_seqs * 4 <= info.nsm && init_tc_scan_8c<4>(device)) {
            return gdn_path::tc_32_8c_ntl4;
        }
        if (head_seqs * 2 <= info.nsm && init_tc_scan_8c<2>(device)) {
            return gdn_path::tc_32_8c_ntl2;
        }
        if (init_tc_scan_16c(device)) {
            return gdn_path::tc_32_16c;
        }
    }
    if (a.H_k != 16 || (a.H != 16 && a.H != 32 && a.H != 48 && a.H != 64) || a.n_tokens < 64) {
        return gdn_path::ar;
    }
    // Enable only architectures benchmarked for this schedule. MMA support alone does not imply a speedup.
    if (!ampere_mma_available(info.cc) ||
        (info.cc != GGML_CUDA_CC_AMPERE_GA10X && info.cc != GGML_CUDA_CC_ADA_LOVELACE &&
         info.cc != GGML_CUDA_CC_BLACKWELL && info.cc != GGML_CUDA_CC_GB10)) {
        return gdn_path::ar;
    }
    // Value splitting pays off when whole heads leave at least half the SMs idle.
    if (a.H * a.n_seqs * 2 <= info.nsm) {
        // A grid that already fits in one wave benefits from a larger register budget.
        if (a.H * a.n_seqs * 4 <= info.nsm) {
            return init<16, 32, 1>(device) ? gdn_path::slice32_one_block : gdn_path::ar;
        }
        return init<16, 32, 2>(device) ? gdn_path::slice32_two_blocks : gdn_path::ar;
    }
    return init<16, 128>(device) ? gdn_path::whole_head : gdn_path::ar;
#endif // GGML_USE_HIP
}
}  // namespace
using namespace ggml_cuda_gated_delta_net_mma;

bool ggml_cuda_gdn_mma_supported(int device, const ggml_cuda_gdn_mma_args & a) {
    return a.state_out && select_gdn_mma_path(device, a) != gdn_path::ar;
}

bool ggml_cuda_gdn_mma_launch(ggml_cuda_pool & pool, int device, const ggml_cuda_gdn_mma_args & a, cudaStream_t stream) {
    if (!a.state_out) {
        return false;
    }
    const auto path = select_gdn_mma_path(device, a);
    if (path == gdn_path::ar) {
        return false;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (path == gdn_path::tc_32_8c_ntl4 || path == gdn_path::tc_32_8c_ntl2 || path == gdn_path::tc_32_16c) {
        const int64_t total_chunks = (a.n_tokens + GCH - 1) / GCH;
        const int     max_nch_sb   = (int) std::max<int64_t>(1, GTC_NB / a.n_seqs);
        const int     nch_alloc    = (int) std::min<int64_t>(total_chunks, max_nch_sb);

        const size_t ti_elems = (size_t) a.n_seqs * nch_alloc * a.H * 2 * GCH * GCH;
        const size_t te_elems = (size_t) a.n_seqs * nch_alloc * a.H;
        const size_t sc_elems = (size_t) a.n_seqs * nch_alloc * a.H * GCH;
        const size_t kq_elems = (size_t) a.n_seqs * nch_alloc * a.H_k * 4 * GCH * D;
        const size_t pi_elems = (size_t) a.n_seqs * nch_alloc * a.H * 2 * GCH * GCH;

        const size_t b_ti = ((ti_elems * sizeof(uint16_t) + 15u) & ~size_t(15u));
        const size_t b_te = ((te_elems * sizeof(float4)   + 15u) & ~size_t(15u));
        const size_t b_sc = ((sc_elems * sizeof(float4)   + 15u) & ~size_t(15u));
        const size_t b_kq = ((kq_elems * sizeof(uint16_t) + 15u) & ~size_t(15u));
        const size_t b_pi = ((pi_elems * sizeof(uint16_t) + 15u) & ~size_t(15u));
        ggml_cuda_pool_alloc<uint8_t> scratch_alloc(pool, b_ti + b_te + b_sc + b_kq + b_pi);
        uint8_t * base = scratch_alloc.get();

        uint16_t * ti = reinterpret_cast<uint16_t *>(base);
        float4   * te = reinterpret_cast<float4   *>(base + b_ti);
        float4   * sc = reinterpret_cast<float4   *>(base + b_ti + b_te);
        uint16_t * kq = reinterpret_cast<uint16_t *>(base + b_ti + b_te + b_sc);
        uint16_t * pi = reinterpret_cast<uint16_t *>(base + b_ti + b_te + b_sc + b_kq);

        const int64_t sb_tokens = (int64_t) nch_alloc * GCH;
        for (int64_t sb_t0 = 0; sb_t0 < a.n_tokens; sb_t0 += sb_tokens) {
            const int64_t rem_tokens = a.n_tokens - sb_t0;
            const int     nch_sb     = (int) std::min<int64_t>((rem_tokens + GCH - 1) / GCH, nch_alloc);
            const float * state_in   = (sb_t0 == 0) ? a.state : a.state_out;

            gdn_tc_prep_kernel<<<dim3((uint32_t) nch_sb, (uint32_t) a.H_k, (uint32_t) a.n_seqs), 256, kTcPrepSmem, stream>>>(
                a, ti, te, sc, kq, pi, sb_t0, nch_sb);

            if (path == gdn_path::tc_32_8c_ntl4) {
                gdn_tc_scan_8c_kernel<4><<<dim3((uint32_t) (a.H * 4), (uint32_t) a.n_seqs, 1), 128, kTcScan8cSmemSplit<4>, stream>>>(
                    a, state_in, ti, te, sc, kq, pi, sb_t0, nch_sb);
            } else if (path == gdn_path::tc_32_8c_ntl2) {
                gdn_tc_scan_8c_kernel<2><<<dim3((uint32_t) (a.H * 2), (uint32_t) a.n_seqs, 1), 256, kTcScan8cSmemSplit<2>, stream>>>(
                    a, state_in, ti, te, sc, kq, pi, sb_t0, nch_sb);
            } else {
                gdn_tc_scan_16c_kernel<<<dim3((uint32_t) a.H, (uint32_t) a.n_seqs, 1), 256, kTcScan16cSmemSplit, stream>>>(
                    a, state_in, ti, te, sc, kq, pi, sb_t0, nch_sb);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
#else
    GGML_UNUSED(pool);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#ifdef GGML_USE_HIP
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    gdn_single<16, 64><<<a.H * a.n_seqs * 2, dim3(warp_size, 256 / warp_size), sizeof(shared<16, 64>), stream>>>(a);
#else
    if (path == gdn_path::slice32_two_blocks) {
        gdn_single<16, 32, 2><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else if (path == gdn_path::slice32_one_block) {
        gdn_single<16, 32, 1><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else {
        gdn_single<16, 128><<<a.H * a.n_seqs, dim3(32, 8), sizeof(shared<16, 128>), stream>>>(a);
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaGetLastError());
    return true;
}
