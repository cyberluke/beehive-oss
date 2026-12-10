#include "common.cuh"
#include "lightning-indexer.cuh"
#include "top-k.cuh"
#include "fattn-common.cuh"
#include "convert.cuh"
#include "mma.cuh"

#include <cstdlib>
#include <mutex>

// tokens scored per block by the tile kernel
#define LIGHTNING_INDEXER_TILE_TOKENS 8

// heads whose queries the tile kernel stages per pass, MUSA arch 21 caps static shared memory
// at 28 KB and the queries of four heads do not fit there next to the key tile
#if defined(GGML_USE_MUSA) && defined(__MUSA_ARCH__) && __MUSA_ARCH__ < 220
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 2
#else
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 4
#endif


template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_mma(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        bool implicit_mask
    ) {
    constexpr int MMA_DIM = 16;
    constexpr int WAVE_SIZE = ggml_cuda_get_physical_warp_size();
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WAVE_SIZE;
    constexpr int N_EMBD_PADDED = N_EMBD + 8;
    constexpr int K_VECS_PADDED = K_VECS_PER_BLOCK + 8;
    constexpr int HEAD_CHUNK    = MMA_DIM;
    constexpr int N_HEAD_CHUNKS = N_HEAD / HEAD_CHUNK;
    constexpr int N_KV_TILES    = K_VECS_PER_BLOCK / MMA_DIM;
    constexpr int N_EMBD_TILES  = N_EMBD / MMA_DIM;

    static_assert(N_HEAD           % MMA_DIM == 0, "N_HEAD must be a multiple of 16");
    static_assert(N_EMBD           % MMA_DIM == 0, "N_EMBD must be a multiple of 16");
    static_assert(K_VECS_PER_BLOCK % MMA_DIM == 0, "K_VECS_PER_BLOCK must be a multiple of 16");

#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float, ggml_cuda_mma::DATA_LAYOUT_J_MAJOR>;
#else
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float>;
#endif

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WAVE_SIZE + i_lane;

    const int start_kv = blockIdx.x * K_VECS_PER_BLOCK;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    __shared__ float w_shared[N_HEAD];
    __shared__ half  q_shared[2][HEAD_CHUNK][N_EMBD_PADDED];
    __shared__ half  k_shared[K_VECS_PER_BLOCK][N_EMBD_PADDED];
    __shared__ float qk_chunk[HEAD_CHUNK][K_VECS_PADDED];
    __shared__ float score_shared[K_VECS_PER_BLOCK];

    for (int i = tid; i < N_HEAD; i += THREADS_PER_BLOCK) {
        w_shared[i] = w_base[i];
    }
    for (int i = tid; i < K_VECS_PER_BLOCK; i += THREADS_PER_BLOCK) {
        score_shared[i] = 0.0f;
    }

    constexpr int N_K_VEC = K_VECS_PER_BLOCK * (N_EMBD / 4);
    if constexpr (TYPE_K == GGML_TYPE_F16) {
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const int2 * k_ptr = (const int2 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = k_ptr[i_embd4];
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    } else {
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, half, 4>();
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const void * k_ptr = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_ptr, &k_shared[i_k_vec][i_embd4*4], i_embd4*4);
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    }

    constexpr int N_Q_CHUNK_VEC = HEAD_CHUNK * (N_EMBD / 4);
    constexpr int N_Q_NEXT = (N_Q_CHUNK_VEC + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    for (int i = tid; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK) {
        const int i_head  = i / (N_EMBD / 4);
        const int i_embd4 = i % (N_EMBD / 4);
        const float4 q = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
        const half2 qh[2] = {make_half2(q.x, q.y), make_half2(q.z, q.w)};
        ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[0][i_head][i_embd4*4], qh);
    }

    __syncthreads();

    constexpr ggml_cuda_mma::data_layout input_layout = ggml_cuda_mma::get_input_data_layout();

    for (int hc = 0; hc < N_HEAD_CHUNKS; ++hc) {
        const int buf  = hc & 1;
        const int nbuf = (hc + 1) & 1;
        const bool has_next = (hc + 1) < N_HEAD_CHUNKS;

        float4 q_next[N_Q_NEXT];
        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = (hc + 1) * HEAD_CHUNK + i / (N_EMBD / 4);
                const int i_embd4 =                         i % (N_EMBD / 4);
                q_next[j] = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
            }
        }

        for (int kt = i_warp; kt < N_KV_TILES; kt += WARPS_PER_BLOCK) {
            tile_qk Dqk;
#pragma unroll
            for (int et = 0; et < N_EMBD_TILES; ++et) {
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Aq;
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Bk;
                ggml_cuda_mma::load_generic(Aq, (const half2 *) &q_shared[buf][0][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::load_generic(Bk, (const half2 *) &k_shared[kt*MMA_DIM][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::mma(Dqk, Aq, Bk);
            }
#pragma unroll
            for (int l = 0; l < Dqk.ne; ++l) {
                const int head_local = Dqk.get_i(l);
                const int kv_local   = kt*MMA_DIM + Dqk.get_j(l);
                qk_chunk[head_local][kv_local] = Dqk.x[l];
            }
        }

        __syncthreads();

        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = i / (N_EMBD / 4);
                const int i_embd4 = i % (N_EMBD / 4);
                const half2 qh[2] = {make_half2(q_next[j].x, q_next[j].y), make_half2(q_next[j].z, q_next[j].w)};
                ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[nbuf][i_head][i_embd4*4], qh);
            }
        }

        for (int kv = tid; kv < K_VECS_PER_BLOCK; kv += THREADS_PER_BLOCK) {
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < HEAD_CHUNK; ++h) {
                const float qk = qk_chunk[h][kv];
                s += (qk > 0.0f ? qk : 0.0f) * w_shared[hc*HEAD_CHUNK + h];
            }
            score_shared[kv] += s;
        }

        __syncthreads();
    }

    for (int i_kv_local = tid; i_kv_local < K_VECS_PER_BLOCK; i_kv_local += THREADS_PER_BLOCK) {
        const int i_kv = start_kv + i_kv_local;
        if (i_kv < n_kv) {
            float mask_v = 0.0f;
            if (implicit_mask) {
                const int2 rng = *(const int2 *) ((const char *) M + (size_t) i_batch*nbm1 + (size_t) (i_stream%nem3)*nbm3);
                mask_v = (i_kv >= rng.x && i_kv < rng.y) ? 0.0f : -INFINITY;
            } else {
                const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
                mask_v = __half2float(m_base[i_kv]);
            }
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = score_shared[i_kv_local] + mask_v;
        }
    }
}

// TODO there is one ugly assumption used in this kernel - that WARP_SIZE is equal to 32
// thanks to that one warp operating on float4 processes whole indexer K/Q vectors
// 32 * 4 = 128 (N_EMBD)

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_vec(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        bool implicit_mask
    ) {

    constexpr int K_VECS_PER_WARP = K_VECS_PER_BLOCK / WARPS_PER_BLOCK;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + i_lane;

    // each warp processes K_VECS_PER_WARP K vectors
    const int start_kv_block = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_kv = start_kv_block + i_warp * K_VECS_PER_WARP;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    // phase 1 - load (and dequantize if needed) K to registers

    float4 k_reg_f[K_VECS_PER_WARP];

    if constexpr (TYPE_K == GGML_TYPE_F32) {
        // direct copy of float4
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const float4 * k_base = (const float4 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                k_reg_f[k] = k_base[i_lane];
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    } else {
        // dequantize remaining types to float
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const void * k_base = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_base, &k_reg_f[k], i_lane * 4);
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    }

    float score_k[K_VECS_PER_WARP] = { 0.0f };

    // load weights and Q only for N_HEAD_INNER heads at once to reduce shared memory usage
    constexpr int N_HEAD_INNER = N_HEAD / 4;

    for (int i_head_0 = 0; i_head_0 < N_HEAD; i_head_0 += N_HEAD_INNER) {
        // phase 2 - load weights and Q to shared memory

        __shared__ float  w_shared[N_HEAD_INNER];
        __shared__ float4 q_shared_f[N_HEAD_INNER][N_EMBD / 4];

        if (tid < N_HEAD_INNER) {
            w_shared[tid] = w_base[i_head_0 + tid];
        }

        constexpr int n_q = N_HEAD_INNER * (N_EMBD / 4);
#pragma unroll
        for (int i_q = tid; i_q < n_q; i_q += THREADS_PER_BLOCK) {
            const int i_head_inner = i_q / (N_EMBD / 4);
            const int i_head = i_head_0 + i_head_inner;
            const int i_embd = i_q % (N_EMBD / 4);
            q_shared_f[i_head_inner][i_embd] = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
        }

        __syncthreads();

        // phase 3 - calculate lightning indexer scores

        for (int i_head_inner = 0; i_head_inner < N_HEAD_INNER; ++i_head_inner) {
            const float w_val = w_shared[i_head_inner];
            float qk[K_VECS_PER_WARP] = { 0.0f };

            // dot product of floats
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
                float sum = warp_reduce_sum<WARP_SIZE, true>(qk[k]);

                // ReLU, weight
                if (i_lane == 0) {
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score_k[k] += sum * w_val;
                }
            }
        }

        __syncthreads();
    }

    // phase 4 - store outputs to shared memory

    __shared__ float dst_shared[K_VECS_PER_BLOCK];

    if (i_lane == 0) {
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            dst_shared[i_warp * K_VECS_PER_WARP + k] = score_k[k];
        }
    }

    __syncthreads();

    // phase 5 - write from shared memory to VRAM in coalesced manner

    if (tid < K_VECS_PER_BLOCK) {
        int i_kv = start_kv_block + tid;
        if (i_kv < n_kv) {
            float mask_v = 0.0f;
            if (implicit_mask) {
                const int2 rng = *(const int2 *) ((const char *) M + (size_t) i_batch*nbm1 + (size_t) (i_stream%nem3)*nbm3);
                mask_v = (i_kv >= rng.x && i_kv < rng.y) ? 0.0f : -INFINITY;
            } else {
                const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
                mask_v = __half2float(m_base[i_kv]);
            }
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = dst_shared[tid] + mask_v;
        }
    }
}

// one block scores a tile of K_VECS_PER_BLOCK keys against TOKENS_PER_BLOCK tokens: the keys are
// staged in half precision and the queries of every head in float, each thread owns KEYS_PER_THREAD
// keys for one token, a warp shares its token so the query reads are broadcasts, and every key
// element is widened once for all heads, so no dot product needs a cross thread reduction
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_tile(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        bool implicit_mask
    ) {

    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int TOKENS_PER_BLOCK  = LIGHTNING_INDEXER_TILE_TOKENS;
    constexpr int KEY_LANES         = THREADS_PER_BLOCK / TOKENS_PER_BLOCK;
    constexpr int KEYS_PER_THREAD   = K_VECS_PER_BLOCK / KEY_LANES;
    constexpr int N_EMBD_H2         = N_EMBD / 2;
    constexpr int HEADS_PER_PASS    = N_HEAD < LIGHTNING_INDEXER_TILE_HEADS_PER_PASS ? N_HEAD : LIGHTNING_INDEXER_TILE_HEADS_PER_PASS;

    static_assert(THREADS_PER_BLOCK % TOKENS_PER_BLOCK == 0, "threads must cover the token tile");
    static_assert(K_VECS_PER_BLOCK % KEY_LANES == 0, "key lanes must cover the key tile");
    static_assert(N_HEAD % HEADS_PER_PASS == 0, "head passes must cover the heads");

    const int tid         = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int start_kv    = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;

    // the row padding keeps the keys of consecutive threads in distinct banks
    __shared__ half2 k_shared[K_VECS_PER_BLOCK][N_EMBD_H2 + 1];
    __shared__ float2 q_shared[HEADS_PER_PASS][TOKENS_PER_BLOCK][N_EMBD_H2];
    __shared__ float w_shared[N_HEAD][TOKENS_PER_BLOCK];

    // phase 1 - stage the key tile four elements at a time, rows past n_kv are zero

#pragma unroll
    for (int i = tid; i < K_VECS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
        const int r  = i / (N_EMBD / 4);
        const int c4 = i % (N_EMBD / 4);

        half2 lo = make_half2(0.0f, 0.0f);
        half2 hi = lo;
        if (start_kv + r < n_kv) {
            const char * k_row = K + (start_kv + r)*nbk2 + i_stream*nbk3;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                lo = ((const half2 *) k_row)[2*c4 + 0];
                hi = ((const half2 *) k_row)[2*c4 + 1];
            } else {
                float4 v;
                if constexpr (TYPE_K == GGML_TYPE_F32) {
                    v = ((const float4 *) k_row)[c4];
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(k_row, &v, c4 * 4);
                }
                lo = make_half2(v.x, v.y);
                hi = make_half2(v.z, v.w);
            }
        }

        k_shared[r][2*c4 + 0] = lo;
        k_shared[r][2*c4 + 1] = hi;
    }

    // phase 2 - stage the weights of every head, tokens past n_batch are zero

    if (tid < N_HEAD * TOKENS_PER_BLOCK) {
        const int h = tid / TOKENS_PER_BLOCK;
        const int r = tid % TOKENS_PER_BLOCK;
        w_shared[h][r] = start_batch + r < n_batch ?
            ((const float *) ((const char *) W + (start_batch + r)*nbw1 + i_stream*nbw3))[h] : 0.0f;
    }

    const int kl = tid % KEY_LANES;
    const int tl = tid / KEY_LANES;

    float qk[N_HEAD][KEYS_PER_THREAD] = { { 0.0f } };

#pragma unroll
    for (int h0 = 0; h0 < N_HEAD; h0 += HEADS_PER_PASS) {
        // the previous pass is fully consumed before its queries are replaced
        if (h0 > 0) {
            __syncthreads();
        }

        // phase 3 - stage the queries of the heads of this pass, tokens past n_batch are zero

#pragma unroll
        for (int i = tid; i < HEADS_PER_PASS * TOKENS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
            const int h  = i / (TOKENS_PER_BLOCK * (N_EMBD / 4));
            const int r  = i / (N_EMBD / 4) % TOKENS_PER_BLOCK;
            const int c4 = i % (N_EMBD / 4);

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_batch + r < n_batch) {
                v = *(const float4 *) ((const char *) Q + (h0 + h)*nbq1 + (start_batch + r)*nbq2 + i_stream*nbq3 + c4*sizeof(float4));
            }

            q_shared[h][r][2*c4 + 0] = make_float2(v.x, v.y);
            q_shared[h][r][2*c4 + 1] = make_float2(v.z, v.w);
        }

        __syncthreads();

        // phase 4 - float products of the widened keys for the heads of this pass

#pragma unroll 8
        for (int c = 0; c < N_EMBD_H2; ++c) {
            float2 k_val[KEYS_PER_THREAD];
#pragma unroll
            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                k_val[j] = __half22float2(k_shared[kl + j*KEY_LANES][c]);
            }
#pragma unroll
            for (int h = 0; h < HEADS_PER_PASS; ++h) {
                const float2 q_val = q_shared[h][tl][c];
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    qk[h0 + h][j] = fmaf(k_val[j].x, q_val.x, qk[h0 + h][j]);
                    qk[h0 + h][j] = fmaf(k_val[j].y, q_val.y, qk[h0 + h][j]);
                }
            }
        }
    }

    // phase 5 - ReLU, weight, add the mask and write, consecutive threads write consecutive keys

    float score[KEYS_PER_THREAD] = { 0.0f };

#pragma unroll
    for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            score[j] += fmaxf(qk[h][j], 0.0f) * w_shared[h][tl];
        }
    }

    const int i_batch = start_batch + tl;
    if (i_batch >= n_batch) {
        return;
    }

    float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
    if (implicit_mask) {
        const int2 rng = *(const int2 *) ((const char *) M + (size_t) i_batch*nbm1 + (size_t) (i_stream%nem3)*nbm3);
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            const int i_kv = start_kv + kl + j*KEY_LANES;
            if (i_kv < n_kv) {
                dst_base[i_kv] = (i_kv >= rng.x && i_kv < rng.y) ? score[j] : -INFINITY;
            }
        }
    } else {
        const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            const int i_kv = start_kv + kl + j*KEY_LANES;
            if (i_kv < n_kv) {
                dst_base[i_kv] = score[j] + __half2float(m_base[i_kv]);
            }
        }
    }
}

#define LIGHTNING_INDEXER_CASE(lightning_indexer_kernel, n_embd, n_head, K, type_K)         \
    if (K->type == (type_K)) {                                                              \
        lightning_indexer_kernel<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, n_embd, n_head, type_K> \
            <<<grid, block, 0, ctx.stream()>>>(                                             \
            q_d, k_d, w_d, m_d, dst_d,                                                      \
            n_stream, n_batch, n_kv,                                                        \
            nb1, nb2, nb3,                                                                  \
            nbq1, nbq2, nbq3,                                                               \
            nbk1, nbk2, nbk3,                                                               \
            nbw1, nbw2, nbw3,                                                               \
            nbm1, nbm2, nbm3,                                                               \
            nem3, implicit_mask                                                             \
        );                                                                                  \
    } else

// Transposed-head Ozaki 3xFP16 Tensor Core kernel (sm_80+) for N_HEAD == 4, N_EMBD == 128.
// 4 warps = 4 indexer heads, packing TC_QT=16 queries on M, TC_NB=32 keys/tile x TC_ITER=8 tiles/CTA (256 keys/CTA),
// K=128 {kh, kl} packed into 16 KiB XOR-swizzled SMEM, 3 m16n8k16 steps (aq_hi*kl + aq_hi*kh + aq_lo*kh) into
// separate acc_lo / acc_hi -> ~22-bit mantissa precision at 2x SM89 TF32 Tensor Core rate.
static constexpr int OZAKI_TC_QT   = 16;
static constexpr int OZAKI_TC_NB   = 32;
static constexpr int OZAKI_TC_ITER = 8;
static constexpr int OZAKI_IDX_DIM = 128;
static constexpr int OZAKI_N_HEAD  = 4;
static constexpr float OZAKI_F16_SCALE     = 2048.0f;
static constexpr float OZAKI_F16_INV_SCALE = 1.0f / 2048.0f;

static __device__ __forceinline__ void pack_ozaki_fp16x2(float a, float b, uint32_t & hi, uint32_t & lo) {
#if defined(AMPERE_MMA_AVAILABLE)
    uint32_t h;
    float ha, hb;
    asm("{\n\t"
        "  .reg .b16 h0, h1;\n\t"
        "  cvt.rn.f16x2.f32 %0, %4, %3;\n\t"
        "  mov.b32 {h0, h1}, %0;\n\t"
        "  cvt.f32.f16 %1, h0;\n\t"
        "  cvt.f32.f16 %2, h1;\n\t"
        "}"
        : "=r"(h), "=f"(ha), "=f"(hb)
        : "f"(a), "f"(b));
    const float ra = (fabsf(ha) <= 65504.0f) ? (a - ha) * OZAKI_F16_SCALE : 0.0f;
    const float rb = (fabsf(hb) <= 65504.0f) ? (b - hb) * OZAKI_F16_SCALE : 0.0f;
    uint32_t l;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(l) : "f"(ra), "f"(rb));
    hi = h;
    lo = l;
#else
    GGML_UNUSED_VARS(a, b);
    hi = 0u;
    lo = 0u;
#endif
}

static __device__ __forceinline__ void ozaki_mma_f16_k16(
        float * c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(AMPERE_MMA_AVAILABLE)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(c, a0, a1, a2, a3, b0, b1);
    NO_DEVICE_CODE;
#endif
}

union OzakiSmem {
    uint2 sK[OZAKI_TC_NB][OZAKI_IDX_DIM / 2];                       // 16,384 B (full K=128 {kh, kl} f16x2)
    float red[OZAKI_N_HEAD][OZAKI_TC_QT][OZAKI_TC_NB + 8];          // 10,240 B (stride 40 -> 0-way bank conflicts)
};

#include "lightning-indexer-louver.cuh"

template <ggml_type TYPE_K>
static __global__ void __launch_bounds__(128, 3) lightning_indexer_kernel_ozaki_fp16x3(
        const float * __restrict__ Q, const char * __restrict__ K, const float * __restrict__ W, const half * __restrict__ M,
        float * __restrict__ dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        bool implicit_mask) {
#if defined(AMPERE_MMA_AVAILABLE)
    GGML_UNUSED_VARS(n_stream, nb2, nbk1, nbw2, nbm2);
    __shared__ __align__(16) OzakiSmem U;
    __shared__ int2 s_rng[OZAKI_TC_QT];
    __shared__ int  s_min_start;
    __shared__ int  s_max_end;
    const int t   = threadIdx.x;
    const int lane = t & 31;
    const int h    = t >> 5;   // warp id = indexer head 0..3
    const int gid  = lane >> 2;
    const int tig  = lane & 3;

    const int64_t b_first  = (int64_t) blockIdx.x * OZAKI_TC_ITER * OZAKI_TC_NB;
    const int64_t q0       = (int64_t) blockIdx.y * OZAKI_TC_QT;
    const int     i_stream = blockIdx.z;

    if (b_first >= n_kv || q0 >= n_batch) {
        return;
    }

    if (implicit_mask) {
        if (t < OZAKI_TC_QT) {
            const int64_t ib = q0 + t;
            s_rng[t] = (ib < n_batch)
                ? *(const int2 *) ((const char *) M + (size_t) ib * nbm1 + (size_t) (i_stream % nem3) * nbm3)
                : make_int2(0, 0);
        }
        __syncthreads();
        if (t == 0) {
            int mn = 0x7fffffff;
            int mx = 0;
            const int n_q_tile = (int) min((int64_t) OZAKI_TC_QT, n_batch - q0);
            for (int q = 0; q < n_q_tile; ++q) {
                mn = min(mn, s_rng[q].x);
                mx = max(mx, s_rng[q].y);
            }
            s_min_start = mn;
            s_max_end   = mx;
        }
        __syncthreads();
    }

    const int64_t row_a = q0 + gid;
    const int64_t row_b = q0 + gid + 8;
    const bool    ra    = row_a < n_batch;
    const bool    rb    = row_b < n_batch;

    const float w_a = ra ? ((const float *) ((const char *) W + row_a * nbw1 + i_stream * nbw3))[h] : 0.0f;
    const float w_b = rb ? ((const float *) ((const char *) W + row_b * nbw1 + i_stream * nbw3))[h] : 0.0f;

    uint32_t aq_hi[8][4], aq_lo[8][4];
    {
        const float2 * qa2 = reinterpret_cast<const float2 *>((const char *) Q + h * nbq1 + (ra ? row_a : 0) * nbq2 + i_stream * nbq3);
        const float2 * qb2 = reinterpret_cast<const float2 *>((const char *) Q + h * nbq1 + (rb ? row_b : 0) * nbq2 + i_stream * nbq3);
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

    for (int it = 0; it < OZAKI_TC_ITER; ++it) {
        const int64_t b0 = b_first + (int64_t) it * OZAKI_TC_NB;
        if (b0 >= n_kv) {
            break;
        }
        const bool skip_block = implicit_mask && (b0 >= s_max_end || b0 + OZAKI_TC_NB <= s_min_start);
        if (!skip_block) {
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
            const int64_t i_batch = q0 + r;
            const int64_t i_kv    = b0 + c;
            if (i_batch < n_batch && i_kv < n_kv) {
                float * dst_base = (float *) ((char *) dst + i_batch * nb1 + i_stream * nb3);
                if (implicit_mask) {
                    const int2 rng = s_rng[r];
                    if (skip_block || i_kv < rng.x || i_kv >= rng.y) {
                        dst_base[i_kv] = -INFINITY;
                    } else {
                        dst_base[i_kv] = U.red[0][r][c] + U.red[1][r][c] + U.red[2][r][c] + U.red[3][r][c];
                    }
                } else {
                    const float score = U.red[0][r][c] + U.red[1][r][c] + U.red[2][r][c] + U.red[3][r][c];
                    const half  * m_base = (const half *) ((const char *) M + i_batch * nbm1 + (i_stream % nem3) * nbm3);
                    dst_base[i_kv] = score + __half2float(m_base[i_kv]);
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, W, M, dst, n_stream, n_batch, n_kv,
        nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3, implicit_mask);
    NO_DEVICE_CODE;
#endif
}

#define LIGHTNING_INDEXER_OZAKI_CASE(K, type_K)                                             \
    if (K->type == (type_K)) {                                                              \
        lightning_indexer_kernel_ozaki_fp16x3<type_K><<<grid, block, 0, ctx.stream()>>>(    \
            q_d, k_d, w_d, m_d, dst_d,                                                      \
            n_stream, n_batch, n_kv,                                                        \
            nb1, nb2, nb3,                                                                  \
            nbq1, nbq2, nbq3,                                                               \
            nbk1, nbk2, nbk3,                                                               \
            nbw1, nbw2, nbw3,                                                               \
            nbm1, nbm2, nbm3,                                                               \
            nem3, implicit_mask                                                             \
        );                                                                                  \
    } else

static const void * ggml_cuda_lightning_indexer_louver_get_or_build(
        ggml_backend_cuda_context & ctx, const ggml_tensor * k);

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(  q->type == GGML_TYPE_F32);
    GGML_ASSERT(  w->type == GGML_TYPE_F32);
    GGML_ASSERT(  m->type == GGML_TYPE_F16);

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbw0 == ggml_type_size(w->type));
    GGML_ASSERT(nbm0 == ggml_type_size(m->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const int n_embd   = q->ne[0];
    const int n_head   = q->ne[1];
    const int n_batch  = q->ne[2];
    const int n_stream = q->ne[3];
    const int n_kv     = k->ne[2];

    const float *   q_d = (const float *)   q->data;
    const char  *   k_d = (const char  *)   k->data;
    const float *   w_d = (const float *)   w->data;
    const half  *   m_d = (const half  *)   m->data;
    float       * dst_d = (      float *) dst->data;

    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;

    // P6: Louver-style group upper-bound pruning: enabled by default at deep context (>= 16K)
    // and cached by default with explicit invalidation on mem_idx mutations (=0 disables).
    const int n_top_hint = ggml_get_op_params_i32(dst, 0);
    const bool implicit_mask = ggml_get_op_params_i32(dst, 1) == 1;
    const char * louver_env = std::getenv("BEEHIVE_INDEXER_LOUVER");
    const bool louver_off = louver_env != nullptr &&
        (std::strcmp(louver_env, "0") == 0 || std::strcmp(louver_env, "off") == 0 || std::strcmp(louver_env, "false") == 0);
    const bool louver_force = louver_env != nullptr && !louver_off &&
        (std::strcmp(louver_env, "1") == 0 || std::strcmp(louver_env, "on") == 0 || std::strcmp(louver_env, "true") == 0);
    const bool louver_auto_deep = !louver_off && (louver_env == nullptr || *louver_env == '\0' || std::strcmp(louver_env, "auto") == 0) && n_kv >= 16384;
    if ((louver_force || louver_auto_deep) && n_top_hint > 0) {
        const char * cache_env = std::getenv("BEEHIVE_INDEXER_LOUVER_CACHE");
        const bool cache_off = cache_env != nullptr &&
            (std::strcmp(cache_env, "0") == 0 || std::strcmp(cache_env, "off") == 0 || std::strcmp(cache_env, "false") == 0);
        const void * cached_bounds = nullptr;
        if (!cache_off) {
            cached_bounds = ggml_cuda_lightning_indexer_louver_get_or_build(ctx, k);
        }
        if (ggml_cuda_lightning_indexer_louver_exec(ctx, dst, cached_bounds, n_top_hint)) {
            return;
        }
    }

    if (n_embd == 128 && n_head == 64) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 32) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 16) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 4 && ampere_mma_available(cc) && n_batch >= 4) {
        // SM80+ transposed-head Ozaki 3xFP16 Tensor Core path (4 warps = 4 heads, 16 queries x 256 keys/CTA).
        dim3 block(128, 1, 1);
        const int num_kv_blocks    = (n_kv + (OZAKI_TC_ITER * OZAKI_TC_NB) - 1) / (OZAKI_TC_ITER * OZAKI_TC_NB);
        const int num_batch_blocks = (n_batch + OZAKI_TC_QT - 1) / OZAKI_TC_QT;
        dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);

        LIGHTNING_INDEXER_OZAKI_CASE(k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_OZAKI_CASE(k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_OZAKI_CASE(k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_OZAKI_CASE(k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_OZAKI_CASE(k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_OZAKI_CASE(k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_OZAKI_CASE(k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_OZAKI_CASE(k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else if (n_embd == 128 && n_head == 4 && n_batch >= LIGHTNING_INDEXER_TILE_TOKENS) {
        // too few heads for a wmma tile, the tile kernel shares the keys across the tokens
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = 64;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        int num_batch_blocks = (n_batch + LIGHTNING_INDEXER_TILE_TOKENS - 1) / LIGHTNING_INDEXER_TILE_TOKENS;
        dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);

        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else if (n_embd == 128 && n_head == 4) {
        // a batch smaller than a token tile, use vector kernel
        constexpr int K_VECS_PER_WARP = 8;
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        dim3 grid(num_kv_blocks, n_batch, n_stream);

        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else {
        GGML_ABORT("fatal error");
    }
}

bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    if (neq0 != 128) {
        return false;
    }

    if (neq1 != 64 && neq1 != 32 && neq1 != 16 && neq1 != 4) {
        return false;
    }

    const int32_t mask_mode = ggml_get_op_params_i32(dst, 1);
    if (mask_mode != 0 && mask_mode != 1) {
        return false;
    }
    if (m == nullptr || m->type != GGML_TYPE_F16 || nbm0 != sizeof(ggml_fp16_t)) {
        return false;
    }
    if (mask_mode == 1) {
        if (nem0 < 4 || nbm1 < 8 || (nbm1 % 4) != 0 || (nbm3 % 4) != 0) {
            return false;
        }
    } else {
        if (nbm1 < (size_t) nek2 * sizeof(ggml_fp16_t)) {
            return false;
        }
    }

    // alignment checks
    for (const ggml_tensor * t : {q, k}) {
        if (ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                return false;
            }
        }
    }

    switch(k->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_0:
            return true;
        default:
            return false;
    }
}

size_t ggml_cuda_lightning_indexer_louver_bounds_bytes(int64_t n_kv, int64_t n_stream) {
    const int64_t n_groups = (n_kv + GGML_CUDA_LOUVER_GROUP_SIZE - 1) / GGML_CUDA_LOUVER_GROUP_SIZE;
    return (size_t) n_stream * n_groups * sizeof(ggml_cuda_louver_group_bound);
}

template <ggml_type TYPE_K>
static void louver_build_bounds_typed(
        cudaStream_t stream,
        const ggml_tensor * k,
        ggml_cuda_louver_group_bound * bounds_out,
        int64_t start_group,
        int64_t end_group) {
    const int64_t n_kv     = k->ne[2];
    const int64_t n_stream = k->ne[3];
    const int64_t n_groups = (n_kv + GGML_CUDA_LOUVER_GROUP_SIZE - 1) / GGML_CUDA_LOUVER_GROUP_SIZE;
    const int64_t g0       = std::max<int64_t>(0, start_group);
    const int64_t g1       = std::min<int64_t>(n_groups, end_group);
    const int64_t n_range  = g1 - g0;
    if (n_range <= 0 || n_stream <= 0) {
        return;
    }
    louver_build_bounds_kernel<TYPE_K><<<dim3((uint32_t) n_range, (uint32_t) n_stream, 1), dim3(32, 4, 1), 0, stream>>>(
        (const char *) k->data, bounds_out, n_kv, n_groups, g0, k->nb[2], k->nb[3]);
}

void ggml_cuda_lightning_indexer_louver_build_bounds_range(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * k,
        void * bounds_out,
        int64_t start_group,
        int64_t end_group) {
    GGML_ASSERT(k != nullptr && k->ne[0] == GGML_CUDA_LOUVER_EMBD && k->ne[1] == 1);
    GGML_ASSERT(k->nb[0] == ggml_type_size(k->type));
    auto * dst = (ggml_cuda_louver_group_bound *) bounds_out;
    switch (k->type) {
        case GGML_TYPE_F32:  louver_build_bounds_typed<GGML_TYPE_F32> (ctx.stream(), k, dst, start_group, end_group); break;
        case GGML_TYPE_F16:  louver_build_bounds_typed<GGML_TYPE_F16> (ctx.stream(), k, dst, start_group, end_group); break;
        case GGML_TYPE_BF16: louver_build_bounds_typed<GGML_TYPE_BF16>(ctx.stream(), k, dst, start_group, end_group); break;
        case GGML_TYPE_Q8_0: louver_build_bounds_typed<GGML_TYPE_Q8_0>(ctx.stream(), k, dst, start_group, end_group); break;
        case GGML_TYPE_Q5_1: louver_build_bounds_typed<GGML_TYPE_Q5_1>(ctx.stream(), k, dst, start_group, end_group); break;
        case GGML_TYPE_Q5_0: louver_build_bounds_typed<GGML_TYPE_Q5_0>(ctx.stream(), k, dst, start_group, end_group); break;
        case GGML_TYPE_Q4_1: louver_build_bounds_typed<GGML_TYPE_Q4_1>(ctx.stream(), k, dst, start_group, end_group); break;
        case GGML_TYPE_Q4_0: louver_build_bounds_typed<GGML_TYPE_Q4_0>(ctx.stream(), k, dst, start_group, end_group); break;
        default: GGML_ABORT("unsupported K type for louver bounds");
    }
}

void ggml_cuda_lightning_indexer_louver_build_bounds(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * k,
        void * bounds_out) {
    const int64_t n_groups = (k->ne[2] + GGML_CUDA_LOUVER_GROUP_SIZE - 1) / GGML_CUDA_LOUVER_GROUP_SIZE;
    ggml_cuda_lightning_indexer_louver_build_bounds_range(ctx, k, bounds_out, 0, n_groups);
}

namespace {
struct LouverBoundsSlot {
    int         device     = -1;
    const void * k_data    = nullptr;
    ggml_type   k_type     = GGML_TYPE_COUNT;
    int64_t     n_stream   = 0;
    size_t      nb2        = 0;
    size_t      nb3        = 0;
    int64_t     built_n_kv = 0;
    void *      d_bounds   = nullptr;
    size_t      cap_bytes  = 0;
    uint64_t    lru_tick   = 0;
};

static constexpr int LOUVER_BOUNDS_CACHE_SLOTS = 64;
static std::mutex g_louver_cache_mutex;
static LouverBoundsSlot g_louver_cache[LOUVER_BOUNDS_CACHE_SLOTS];
static uint64_t g_louver_cache_tick = 0;
} // namespace

void ggml_cuda_lightning_indexer_louver_invalidate(int device, const void * k_data) {
    std::lock_guard<std::mutex> lock(g_louver_cache_mutex);
    for (int i = 0; i < LOUVER_BOUNDS_CACHE_SLOTS; ++i) {
        LouverBoundsSlot & s = g_louver_cache[i];
        if (s.device == device && (k_data == nullptr || s.k_data == k_data)) {
            s.k_data = nullptr;
            s.built_n_kv = 0;
        }
    }
}

static const void * ggml_cuda_lightning_indexer_louver_get_or_build(
        ggml_backend_cuda_context & ctx, const ggml_tensor * k) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(ctx.stream(), &cap_status) == cudaSuccess &&
            cap_status != cudaStreamCaptureStatusNone) {
        return nullptr;
    }

    const int64_t n_kv     = k->ne[2];
    const int64_t n_stream = k->ne[3];
    const int64_t n_groups = (n_kv + GGML_CUDA_LOUVER_GROUP_SIZE - 1) / GGML_CUDA_LOUVER_GROUP_SIZE;
    const size_t  need_bytes = ggml_cuda_lightning_indexer_louver_bounds_bytes(n_kv, n_stream);
    if (need_bytes == 0) {
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(g_louver_cache_mutex);
    const uint64_t tick = ++g_louver_cache_tick;

    int match_idx = -1;
    int empty_idx = -1;
    int lru_idx   = 0;
    for (int i = 0; i < LOUVER_BOUNDS_CACHE_SLOTS; ++i) {
        const LouverBoundsSlot & s = g_louver_cache[i];
        if (s.device == ctx.device && s.k_data == k->data) {
            match_idx = i;
            break;
        }
        if (s.d_bounds == nullptr && empty_idx < 0) {
            empty_idx = i;
        }
        if (s.lru_tick < g_louver_cache[lru_idx].lru_tick) {
            lru_idx = i;
        }
    }

    const int idx = (match_idx >= 0) ? match_idx : (empty_idx >= 0 ? empty_idx : lru_idx);
    LouverBoundsSlot & slot = g_louver_cache[idx];
    slot.lru_tick = tick;

    const bool same_layout =
        match_idx >= 0 &&
        slot.k_type   == k->type &&
        slot.n_stream == n_stream &&
        slot.nb2      == k->nb[2] &&
        slot.nb3      == k->nb[3] &&
        n_kv          >= slot.built_n_kv;

    if (slot.cap_bytes < need_bytes) {
        if (slot.d_bounds != nullptr) {
            ggml_cuda_set_device(slot.device);
            CUDA_CHECK(cudaFree(slot.d_bounds));
            slot.d_bounds = nullptr;
            slot.cap_bytes = 0;
        }
        ggml_cuda_set_device(ctx.device);
        // Reserve 1.5x headroom rounded up to 64 groups so append-only decode doesn't reallocate every step.
        const int64_t alloc_groups = std::max<int64_t>(n_groups, (n_groups * 3) / 2);
        const size_t  alloc_bytes  = (size_t) n_stream * alloc_groups * sizeof(ggml_cuda_louver_group_bound);
        CUDA_CHECK(cudaMalloc(&slot.d_bounds, alloc_bytes));
        slot.cap_bytes = alloc_bytes;
        slot.built_n_kv = 0;
    }

    int64_t start_group = 0;
    if (same_layout && slot.built_n_kv > 0) {
        if (n_kv == slot.built_n_kv) {
            return slot.d_bounds;
        }
        // Only rebuild from the previous tail group (partial 64-key group) to the new end.
        start_group = (slot.built_n_kv - 1) / GGML_CUDA_LOUVER_GROUP_SIZE;
    }

    slot.device     = ctx.device;
    slot.k_data     = k->data;
    slot.k_type     = k->type;
    slot.n_stream   = n_stream;
    slot.nb2        = k->nb[2];
    slot.nb3        = k->nb[3];
    slot.built_n_kv = n_kv;

    ggml_cuda_lightning_indexer_louver_build_bounds_range(ctx, k, slot.d_bounds, start_group, n_groups);
    return slot.d_bounds;
}

template <int N_HEAD>
static bool louver_exec_head(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        ggml_tensor * topk_dst,
        const ggml_cuda_louver_group_bound * cached_bounds,
        int n_top,
        bool is_mma_guard,
        bool implicit_mask,
        bool use_ozaki) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];

    const int n_batch  = (int) q->ne[2];
    const int n_stream = (int) q->ne[3];
    const int64_t n_kv = k->ne[2];

    int  * topk_d   = topk_dst ? (int *) topk_dst->data : nullptr;
    size_t topk_nb1 = topk_dst ? topk_dst->nb[1] : 0;
    size_t topk_nb3 = topk_dst ? topk_dst->nb[3] : 0;

#define LOUVER_DISPATCH_K(type_k) \
    louver_launch_typed<N_HEAD, type_k>( \
        ctx.pool(), ctx.stream(), \
        (const float *) q->data, (const char *) k->data, \
        (const float *) w->data, (const half *) m->data, \
        (float *) dst->data, topk_d, cached_bounds, \
        n_stream, n_batch, n_kv, n_top, is_mma_guard, implicit_mask, use_ozaki, \
        dst->nb[1], dst->nb[3], \
        topk_nb1, topk_nb3, \
        q->nb[1], q->nb[2], q->nb[3], \
        k->nb[2], k->nb[3], \
        w->nb[1], w->nb[3], \
        m->nb[1], m->nb[3], \
        m->ne[3]); \
    return true

    switch (k->type) {
        case GGML_TYPE_F32:  LOUVER_DISPATCH_K(GGML_TYPE_F32);
        case GGML_TYPE_F16:  LOUVER_DISPATCH_K(GGML_TYPE_F16);
        case GGML_TYPE_BF16: LOUVER_DISPATCH_K(GGML_TYPE_BF16);
        case GGML_TYPE_Q8_0: LOUVER_DISPATCH_K(GGML_TYPE_Q8_0);
        case GGML_TYPE_Q5_1: LOUVER_DISPATCH_K(GGML_TYPE_Q5_1);
        case GGML_TYPE_Q5_0: LOUVER_DISPATCH_K(GGML_TYPE_Q5_0);
        case GGML_TYPE_Q4_1: LOUVER_DISPATCH_K(GGML_TYPE_Q4_1);
        case GGML_TYPE_Q4_0: LOUVER_DISPATCH_K(GGML_TYPE_Q4_0);
        default: return false;
    }
#undef LOUVER_DISPATCH_K
}

static bool ggml_cuda_lightning_indexer_louver_exec_ex(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        ggml_tensor * topk_dst,
        const void * cached_bounds,
        int n_top) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];

    if (q->ne[0] != GGML_CUDA_LOUVER_EMBD || k->ne[1] != 1 || n_top <= 0) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
            m->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int32_t mask_mode = ggml_get_op_params_i32(dst, 1);
    if (mask_mode != 0 && mask_mode != 1) {
        return false;
    }
    const bool implicit_mask = (mask_mode == 1);
    if (implicit_mask && (m->ne[0] < 4 || m->nb[1] < 8 || (m->nb[1] % 4) != 0)) {
        return false;
    }
    const int64_t n_kv = k->ne[2];
    const int n_groups = (int) ((n_kv + GGML_CUDA_LOUVER_GROUP_SIZE - 1) / GGML_CUDA_LOUVER_GROUP_SIZE);
    const int m_pilot = min(n_groups, max(2 * ((n_top + GGML_CUDA_LOUVER_GROUP_SIZE - 1) / GGML_CUDA_LOUVER_GROUP_SIZE) + 8, 24));
    if (n_groups <= m_pilot || n_top >= n_kv) {
        return false;
    }
    const int n_head  = (int) q->ne[1];
    const int n_batch = (int) q->ne[2];

    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;
    const bool is_mma = (n_head >= 16) &&
        (turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) &&
        k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16;

    const char * louver_ozaki_env = std::getenv("BEEHIVE_INDEXER_LOUVER_OZAKI");
    const bool ozaki_off = louver_ozaki_env != nullptr &&
        (std::strcmp(louver_ozaki_env, "0") == 0 || std::strcmp(louver_ozaki_env, "off") == 0 || std::strcmp(louver_ozaki_env, "false") == 0);
    const bool use_ozaki = !ozaki_off && (n_head == 4) && ampere_mma_available(cc) && (n_batch >= 4);

    const auto * bounds_ptr = (const ggml_cuda_louver_group_bound *) cached_bounds;
    switch (n_head) {
        case 4:  return louver_exec_head<4> (ctx, dst, topk_dst, bounds_ptr, n_top, is_mma, implicit_mask, use_ozaki);
        case 16: return louver_exec_head<16>(ctx, dst, topk_dst, bounds_ptr, n_top, is_mma, implicit_mask, false);
        case 32: return louver_exec_head<32>(ctx, dst, topk_dst, bounds_ptr, n_top, is_mma, implicit_mask, false);
        case 64: return louver_exec_head<64>(ctx, dst, topk_dst, bounds_ptr, n_top, is_mma, implicit_mask, false);
        default: return false;
    }
}

bool ggml_cuda_lightning_indexer_louver_exec(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        const void * cached_bounds,
        int n_top) {
    return ggml_cuda_lightning_indexer_louver_exec_ex(ctx, dst, nullptr, cached_bounds, n_top);
}

static __global__ void lightning_indexer_iota_kernel(
        int * dst, int n_top, int n_batch, int n_stream, size_t nb1, size_t nb3) {
    const int i_batch  = blockIdx.x;
    const int i_stream = blockIdx.y;
    int * row = (int *) ((char *) dst + (size_t) i_batch * nb1 + (size_t) i_stream * nb3);
    for (int i = threadIdx.x; i < n_top; i += blockDim.x) {
        row[i] = i;
    }
}

bool ggml_cuda_lightning_indexer_top_k_supported(
        int device, const ggml_tensor * indexer_dst, const ggml_tensor * topk_dst) {
    if (!indexer_dst || !topk_dst) {
        return false;
    }
    if (indexer_dst->op != GGML_OP_LIGHTNING_INDEXER || topk_dst->op != GGML_OP_TOP_K) {
        return false;
    }
    if (topk_dst->src[0] != indexer_dst) {
        return false;
    }
    if (indexer_dst->type != GGML_TYPE_F32 || topk_dst->type != GGML_TYPE_I32) {
        return false;
    }
    if (!ggml_is_contiguous(topk_dst) || !ggml_is_contiguous(indexer_dst)) {
        return false;
    }
    if (!ggml_cuda_lightning_indexer_supported(device, indexer_dst)) {
        return false;
    }
    const int64_t n_head = indexer_dst->src[0]->ne[1];
    const int64_t n_top  = topk_dst->ne[0];
    if (n_top <= 0 || n_top > 2048 || n_top > indexer_dst->ne[0]) {
        return false;
    }
    if (n_head != 4 && n_head != 16 && n_head != 32 && n_head != 64) {
        return false;
    }
    if (indexer_dst->ne[1] != topk_dst->ne[1] ||
            indexer_dst->ne[2] != topk_dst->ne[2] ||
            indexer_dst->ne[3] != topk_dst->ne[3]) {
        return false;
    }
    return true;
}

void ggml_cuda_op_lightning_indexer_top_k(
        ggml_backend_cuda_context & ctx, ggml_tensor * indexer_dst, ggml_tensor * topk_dst) {
    const int64_t n_kv     = indexer_dst->src[1]->ne[2];
    const int64_t n_top    = topk_dst->ne[0];
    const int     n_batch  = (int) indexer_dst->src[0]->ne[2];
    const int     n_stream = (int) indexer_dst->src[0]->ne[3];

    if (n_top >= n_kv) {
        lightning_indexer_iota_kernel<<<dim3(n_batch, n_stream, 1), dim3(256, 1, 1), 0, ctx.stream()>>>(
            (int *) topk_dst->data, (int) n_top, n_batch, n_stream, topk_dst->nb[1], topk_dst->nb[3]);
        return;
    }

    const char * louver_env = std::getenv("BEEHIVE_INDEXER_LOUVER");
    const bool louver_off = louver_env != nullptr &&
        (std::strcmp(louver_env, "0") == 0 || std::strcmp(louver_env, "off") == 0 || std::strcmp(louver_env, "false") == 0);
    const bool louver_force = louver_env != nullptr && !louver_off &&
        (std::strcmp(louver_env, "1") == 0 || std::strcmp(louver_env, "on") == 0 || std::strcmp(louver_env, "true") == 0);
    const bool louver_auto_deep = !louver_off && (louver_env == nullptr || *louver_env == '\0' || std::strcmp(louver_env, "auto") == 0) && n_kv >= 16384;

    if (louver_force || louver_auto_deep) {
        const char * cache_env = std::getenv("BEEHIVE_INDEXER_LOUVER_CACHE");
        const bool cache_off = cache_env != nullptr &&
            (std::strcmp(cache_env, "0") == 0 || std::strcmp(cache_env, "off") == 0 || std::strcmp(cache_env, "false") == 0);
        const void * cached_bounds = nullptr;
        if (!cache_off) {
            cached_bounds = ggml_cuda_lightning_indexer_louver_get_or_build(ctx, indexer_dst->src[1]);
        }
        if (ggml_cuda_lightning_indexer_louver_exec_ex(ctx, indexer_dst, topk_dst, cached_bounds, (int) n_top)) {
            return;
        }
    }

    ggml_cuda_lightning_indexer(ctx, indexer_dst);
    ggml_cuda_op_top_k(ctx, topk_dst);
}

#include "ggml-backend-impl.h"

extern "C" bool ggml_cuda_lightning_indexer_louver_bench_cached(
        ggml_backend_t backend,
        struct ggml_tensor * dst,
        int n_top,
        int n_warmup,
        int n_iters,
        double * out_build_ms,
        double * out_query_ms,
        double * out_onthefly_ms) {
    if (!backend || !backend->context || !dst || dst->op != GGML_OP_LIGHTNING_INDEXER) {
        return false;
    }
    auto * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    cudaStream_t stream = ctx->stream();

    const ggml_tensor * k = dst->src[1];
    const size_t bounds_bytes = ggml_cuda_lightning_indexer_louver_bounds_bytes(k->ne[2], k->ne[3]);
    void * d_bounds = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bounds, bounds_bytes));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    CUDA_CHECK(cudaEventRecord(ev0, stream));
    ggml_cuda_lightning_indexer_louver_build_bounds(*ctx, k, d_bounds);
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float build_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&build_ms, ev0, ev1));

    for (int i = 0; i < n_warmup; ++i) {
        if (!ggml_cuda_lightning_indexer_louver_exec(*ctx, dst, d_bounds, n_top)) {
            cudaFree(d_bounds);
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            return false;
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < n_iters; ++i) {
        ggml_cuda_lightning_indexer_louver_exec(*ctx, dst, d_bounds, n_top);
    }
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float query_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&query_ms, ev0, ev1));

    for (int i = 0; i < n_warmup; ++i) {
        ggml_cuda_lightning_indexer_louver_exec(*ctx, dst, nullptr, n_top);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < n_iters; ++i) {
        ggml_cuda_lightning_indexer_louver_exec(*ctx, dst, nullptr, n_top);
    }
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float onthefly_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&onthefly_ms, ev0, ev1));

    if (out_build_ms)    { *out_build_ms    = (double) build_ms; }
    if (out_query_ms)    { *out_query_ms    = (double) query_ms / n_iters; }
    if (out_onthefly_ms) { *out_onthefly_ms = (double) onthefly_ms / n_iters; }

    CUDA_CHECK(cudaFree(d_bounds));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return true;
}
