#define GGML_COMMON_IMPL_CPP
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-backend-impl.h"

#include "ggml-impl.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ggml-topology.h"
#include "simd-mappings.h"
#include "traits.h"
#include "wukong-cpu.h"
#include "wukong-tmac.h"
#include "wukong-ternary.h"
#include "wukong-vlut.h"

#include "arch-fallback.h"
#include "quants.h"
#include "ggml-quants.h"

#include <cmath>
#include <algorithm>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <cassert>
#include <cstdio>  // for GGML_ASSERT
#include <memory>
#include <mutex>
#include <unordered_map>

#include "repack.h"

#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Woverlength-strings"
#endif

#define UNUSED GGML_UNUSED

static inline int nearest_int(float fval) {
    assert(fabsf(fval) <= 4194303.f);
    float val = fval + 12582912.f;
    int i; memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

// Functions to create the interleaved data layout formats

// interleave 4 block_q4_0s in blocks of blck_size_interleave
// returns an interleaved block_q4_0x4
// in the interleaved block_q4_0x4, place deltas for 4 block_q4_0 blocks
// first, then interleave quants from 4 block_q4_0s in blocks of blck_size_interleave
//
// - in                  : an array of block_q4_0 pointers
// - blck_size_interleave : the block_q4_0 quants bytes are interleaved in blocks of
//                         blck_size_interleave bytes
// - xor_mask            : the mask to convert the nibbles in block_q4_0 quants bytes
//                         from bias offset form to pure sign form (this saves subtract
//                         operations durin unpacking)
//

extern "C" {

#if defined __riscv_zvfh
void ggml_quantize_mat_q8_0_4x1_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK8_0 == 32);
    assert(k % QK8_0 == 0);
    const int nb = k / QK8_0;

    block_q8_0x4 * GGML_RESTRICT y = (block_q8_0x4 *) vy;

    // scalar
    const int blck_size_interleave = 1;
    float srcv[4][QK8_0];
    float id[4];

    for (int i = 0; i < nb; i++) {
        for (int row_iter = 0; row_iter < 4; row_iter++) {
            float amax = 0.0f; // absolute max

            for (int j = 0; j < QK8_0; j++) {
                srcv[row_iter][j] = x[row_iter * k + i * QK8_0 + j];
                amax = MAX(amax, fabsf(srcv[row_iter][j]));
            }

            const float d = amax / ((1 << 7) - 1);
            id[row_iter] = d ? 1.0f / d : 0.0f;

            y[i].d[row_iter] = GGML_CPU_FP32_TO_FP16(d);
        }

        for (int j = 0; j < QK8_0 * 4; j++) {
            int src_offset = (j / (4 * blck_size_interleave)) * blck_size_interleave;
            int src_id = (j % (4 * blck_size_interleave)) / blck_size_interleave;
            src_offset += (j % blck_size_interleave);

            float x0 = srcv[src_id][src_offset] * id[src_id];
            y[i].qs[j] = roundf(x0);
        }
    }
}

void ggml_quantize_mat_q8_K_4x1_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK_K == 256);
    assert(k % QK_K == 0);
    const int nb = k / QK_K;

    block_q8_Kx4 * GGML_RESTRICT y = (block_q8_Kx4 *) vy;

    const int blck_size_interleave = 1;
    float srcv[4][QK_K];
    float iscale[4];

    for (int i = 0; i < nb; i++) {
        for (int row_iter = 0; row_iter < 4; row_iter++) {
            float amax = 0.0f; // absolute max
            float max = 0;

            for (int j = 0; j < QK_K; j++) {
                srcv[row_iter][j] = x[row_iter * k + i * QK_K + j];
                // Update the maximum value of the corresponding super block
                if(amax < fabsf(srcv[row_iter][j])) {
                    amax = fabsf(srcv[row_iter][j]);
                    max = srcv[row_iter][j];
                }
            }

            iscale[row_iter] = amax ? -127.f/max : 0;
            y[i].d[row_iter] = amax ? 1/iscale[row_iter] : 0;
        }

        for (int j = 0; j < QK_K / 4; j++) {
            y[i].bsums[j] = 0;
        }
        for (int j = 0; j < QK_K * 4; j++) {
            int src_id = j % 4;
            int src_offset = j / 4;
            int index = ((j >> 6) << 2) + (j & 3);

            float x0 = srcv[src_id][src_offset] * iscale[src_id];
            y[i].qs[j] = nearest_int(x0);
            y[i].bsums[index] += y[i].qs[j];
        }
    }
}
#endif

void ggml_quantize_mat_q8_0_4x4_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK8_0 == 32);
    assert(k % QK8_0 == 0);
    const int nb = k / QK8_0;

    block_q8_0x4 * GGML_RESTRICT y = (block_q8_0x4 *) vy;

    // scalar
    const int blck_size_interleave = 4;
    float srcv[4][QK8_0];
    float id[4];

    for (int i = 0; i < nb; i++) {
        for (int row_iter = 0; row_iter < 4; row_iter++) {
            float amax = 0.0f; // absolute max

            for (int j = 0; j < QK8_0; j++) {
                srcv[row_iter][j] = x[row_iter * k + i * QK8_0 + j];
                amax = MAX(amax, fabsf(srcv[row_iter][j]));
            }

            const float d = amax / ((1 << 7) - 1);
            id[row_iter] = d ? 1.0f / d : 0.0f;

            y[i].d[row_iter] = GGML_CPU_FP32_TO_FP16(d);
        }

        for (int j = 0; j < QK8_0 * 4; j++) {
            int src_offset = (j / (4 * blck_size_interleave)) * blck_size_interleave;
            int src_id = (j % (4 * blck_size_interleave)) / blck_size_interleave;
            src_offset += (j % blck_size_interleave);

            float x0 = srcv[src_id][src_offset] * id[src_id];
            y[i].qs[j] = roundf(x0);
        }
    }
}

void ggml_quantize_mat_q8_0_4x8_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK8_0 == 32);
    assert(k % QK8_0 == 0);
    const int nb = k / QK8_0;

    block_q8_0x4 * GGML_RESTRICT y = (block_q8_0x4 *) vy;

    // scalar
    const int blck_size_interleave = 8;
    float srcv[4][QK8_0];
    float id[4];

    for (int i = 0; i < nb; i++) {
        for (int row_iter = 0; row_iter < 4; row_iter++) {
            float amax = 0.0f; // absolute max

            for (int j = 0; j < QK8_0; j++) {
                srcv[row_iter][j] = x[row_iter * k + i * QK8_0 + j];
                amax = MAX(amax, fabsf(srcv[row_iter][j]));
            }

            const float d = amax / ((1 << 7) - 1);
            id[row_iter] = d ? 1.0f / d : 0.0f;

            y[i].d[row_iter] = GGML_CPU_FP32_TO_FP16(d);
        }

        for (int j = 0; j < QK8_0 * 4; j++) {
            int src_offset = (j / (4 * blck_size_interleave)) * blck_size_interleave;
            int src_id = (j % (4 * blck_size_interleave)) / blck_size_interleave;
            src_offset += (j % blck_size_interleave);

            float x0 = srcv[src_id][src_offset] * id[src_id];
            y[i].qs[j] = roundf(x0);
        }
    }
}

void ggml_quantize_mat_q8_K_4x4_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK_K == 256);
    assert(k % QK_K == 0);
    const int nb = k / QK_K;

    block_q8_Kx4 * GGML_RESTRICT y = (block_q8_Kx4 *) vy;

    // scalar
    const int blck_size_interleave = 4;
    float srcv[4][QK_K];
    float iscale[4];

    for (int i = 0; i < nb; i++) {
        for (int row_iter = 0; row_iter < 4; row_iter++) {
            float amax = 0.0f; // absolute max
            float max = 0;

            for (int j = 0; j < QK_K; j++) {
                srcv[row_iter][j] = x[row_iter * k + i * QK_K + j];
                // Update the maximum value of the corresponding super block
                if(amax < fabsf(srcv[row_iter][j])) {
                    amax = fabsf(srcv[row_iter][j]);
                    max = srcv[row_iter][j];
                }
            }

            iscale[row_iter] = amax ? -127.f/max : 0;

            y[i].d[row_iter] = amax ? 1/iscale[row_iter] : 0;
        }

        for (int j = 0; j < QK_K / 4; j++) {
            y[i].bsums[j] = 0;
        }

        // Quants values are interleaved in sequence of four bytes from corresponding super blocks
        // Bsums values are interleaved in sequence of four bsums from each super block taken for interleaving
        // i.e first four bsums from the first super block, followed by first four bsums from second super block and so on
        for (int j = 0; j < QK_K * 4; j++) {
            int src_offset = (j / (4 * blck_size_interleave)) * blck_size_interleave;
            int src_id     = (j % (4 * blck_size_interleave)) / blck_size_interleave;
            src_offset += (j % blck_size_interleave);
            int index = (((j & 15) >> 2) << 2) + ((j >> 8) << 4) + ((j >> 6) & 3);

            float x0 = srcv[src_id][src_offset] * iscale[src_id];
            y[i].qs[j] = nearest_int(x0);
            y[i].bsums[index] += y[i].qs[j];
        }
    }
}

void ggml_quantize_mat_q8_K_4x8_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK_K == 256);
    assert(k % QK_K == 0);
    const int nb = k / QK_K;

    block_q8_Kx4 * GGML_RESTRICT y = (block_q8_Kx4 *) vy;

    // scalar
    const int blck_size_interleave = 8;
    float srcv[4][QK_K];
    float iscale[4];

    for (int i = 0; i < nb; i++) {
        for (int row_iter = 0; row_iter < 4; row_iter++) {
            float amax = 0.0f; // absolute max
            float max = 0;

            for (int j = 0; j < QK_K; j++) {
                srcv[row_iter][j] = x[row_iter * k + i * QK_K + j];
                // Update the maximum value of the corresponding super block
                if(amax < fabsf(srcv[row_iter][j])) {
                    amax = fabsf(srcv[row_iter][j]);
                    max = srcv[row_iter][j];
                }
            }

            iscale[row_iter] = amax ? -127.f/max : 0;

            y[i].d[row_iter] = amax ? 1/iscale[row_iter] : 0;
        }

        for (int j = 0; j < QK_K / 4; j++) {
            y[i].bsums[j] = 0;
        }

        // Quants values are interleaved in sequence of eight bytes from corresponding super blocks
        // Bsums values are interleaved in sequence of four bsums from each super block taken for interleaving
        // i.e first four bsums from the first super block, followed by first four bsums from second super block and so on
        for (int j = 0; j < QK_K * 4; j++) {
            int src_offset = (j / (4 * blck_size_interleave)) * blck_size_interleave;
            int src_id     = (j % (4 * blck_size_interleave)) / blck_size_interleave;
            src_offset += (j % blck_size_interleave);
            int index = (((j & 31) >> 3) << 2) + ((j >> 8) << 4) + ((j >> 6) & 3);

            float x0 = srcv[src_id][src_offset] * iscale[src_id];
            y[i].qs[j] = nearest_int(x0);
            y[i].bsums[index] += y[i].qs[j];
        }
    }
}

} // extern "C"

template <int64_t INTER_SIZE, ggml_type PARAM_TYPE>
void ggml_quantize_mat_t(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t nrow, int64_t n_per_row);

template <> void ggml_quantize_mat_t<4, GGML_TYPE_Q8_0>(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t nrow, int64_t n_per_row) {
    assert(nrow == 4);
    UNUSED(nrow);
    ggml_quantize_mat_q8_0_4x4(x, vy, n_per_row);
}

template <> void ggml_quantize_mat_t<8, GGML_TYPE_Q8_0>(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t nrow, int64_t n_per_row) {
    assert(nrow == 4);
    UNUSED(nrow);
    ggml_quantize_mat_q8_0_4x8(x, vy, n_per_row);
}

template <> void ggml_quantize_mat_t<4, GGML_TYPE_Q8_K>(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t nrow, int64_t n_per_row) {
    assert(nrow == 4);
    UNUSED(nrow);
    ggml_quantize_mat_q8_K_4x4(x, vy, n_per_row);
}

template <> void ggml_quantize_mat_t<8, GGML_TYPE_Q8_K>(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t nrow, int64_t n_per_row) {
    assert(nrow == 4);
    UNUSED(nrow);
    ggml_quantize_mat_q8_K_4x8(x, vy, n_per_row);
}

#if defined __riscv_zvfh
template <> void ggml_quantize_mat_t<1, GGML_TYPE_Q8_0>(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t nrow, int64_t n_per_row) {
    assert(nrow == 4);
    UNUSED(nrow);
    ggml_quantize_mat_q8_0_4x1(x, vy, n_per_row);
}

template <> void ggml_quantize_mat_t<1, GGML_TYPE_Q8_K>(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t nrow, int64_t n_per_row) {
    assert(nrow == 4);
    UNUSED(nrow);
    ggml_quantize_mat_q8_K_4x1(x, vy, n_per_row);
}
#endif

template <int M, int N>
static void ggml_gemv_q6_K_NxM_q8_K_generic_impl(int                        n,
                                                 float * GGML_RESTRICT      s,
                                                 size_t                     bs,
                                                 const void * GGML_RESTRICT vx,
                                                 const void * GGML_RESTRICT vy,
                                                 int                        nr,
                                                 int                        nc) {
    constexpr int blocklen          = M;
    constexpr int ncols_interleaved = N;
    const int     qk                = QK_K;
    const int     nb                = n / qk;
    const int     blocks_per_half   = 64 / blocklen;

    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[8];

    const block_q8_K * a_ptr = (const block_q8_K *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q6_Kx8 * b_ptr = (const block_q6_Kx8 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0f;
        }

        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                const int base_l = (k / blocks_per_half) * 128 + (k % blocks_per_half) * blocklen;
                const int base_h = base_l + 64;

                const int scale_idx_l = base_l / 16;
                const int scale_idx_h = base_h / 16;

                const int qh_shift_l = ((base_l % 128) / 32) * 2;
                const int qh_shift_h = ((base_h % 128) / 32) * 2;

                const int qh_half_l = (base_l / 128) * 32;
                const int qh_half_h = (base_h / 128) * 32;

                for (int j = 0; j < ncols_interleaved; j++) {
                    const int8_t scale_l = b_ptr[l].scales[scale_idx_l * ncols_interleaved + j];
                    const int8_t scale_h = b_ptr[l].scales[scale_idx_h * ncols_interleaved + j];

                    int sumi_l = 0;
                    int sumi_h = 0;

                    for (int i = 0; i < blocklen; i++) {
                        const int ql_pos = k * ncols_interleaved * blocklen + j * blocklen + i;
                        const int l_4    = b_ptr[l].ql[ql_pos] & 0xF;
                        const int hi_4   = (b_ptr[l].ql[ql_pos] >> 4) & 0xF;

                        const int qh_idx_l    = qh_half_l + ((base_l + i) % 32);
                        const int qh_chunk_l  = qh_idx_l / blocklen;
                        const int qh_pos_l    = qh_idx_l % blocklen;
                        const int qh_offset_l = qh_chunk_l * (blocklen * ncols_interleaved) + j * blocklen + qh_pos_l;
                        const int hi_2_l      = (b_ptr[l].qh[qh_offset_l] >> qh_shift_l) & 0x3;

                        const int qh_idx_h    = qh_half_h + ((base_h + i) % 32);
                        const int qh_chunk_h  = qh_idx_h / blocklen;
                        const int qh_pos_h    = qh_idx_h % blocklen;
                        const int qh_offset_h = qh_chunk_h * (blocklen * ncols_interleaved) + j * blocklen + qh_pos_h;
                        const int hi_2_h      = (b_ptr[l].qh[qh_offset_h] >> qh_shift_h) & 0x3;

                        const int q_l = ((hi_2_l << 4) | l_4) - 32;
                        const int q_h = ((hi_2_h << 4) | hi_4) - 32;

                        const int8_t a_l = a_ptr[l].qs[base_l + i];
                        const int8_t a_h = a_ptr[l].qs[base_h + i];

                        sumi_l += q_l * a_l;
                        sumi_h += q_h * a_h;
                    }

                    sumf[j] +=
                        (sumi_l * scale_l + sumi_h * scale_h) * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d;
                }
            }
        }

        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j];
        }
    }
}

template <int M, int N>
static void ggml_gemm_q6_K_NxM_q8_K_generic_impl(int                        n,
                                                 float * GGML_RESTRICT      s,
                                                 size_t                     bs,
                                                 const void * GGML_RESTRICT vx,
                                                 const void * GGML_RESTRICT vy,
                                                 int                        nr,
                                                 int                        nc) {
    constexpr int blocklen          = M;
    constexpr int ncols_interleaved = N;
    const int     qk                = QK_K;
    const int     nb                = n / qk;
    const int     blocks_per_half   = 64 / blocklen;
    const int     q8_half_stride    = 512;
    const int     q8_low_high_step  = 256;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);

    float sumf[4][8];

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * a_ptr = (const block_q8_Kx4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q6_Kx8 * b_ptr = (const block_q6_Kx8 *) vx + (x * nb);

            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0f;
                }
            }

            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    const int base_l = (k / blocks_per_half) * 128 + (k % blocks_per_half) * blocklen;
                    const int base_h = base_l + 64;

                    const int scale_idx_l = base_l / 16;
                    const int scale_idx_h = base_h / 16;

                    const int qh_shift_l = ((base_l % 128) / 32) * 2;
                    const int qh_shift_h = ((base_h % 128) / 32) * 2;

                    const int qh_half_l = (base_l / 128) * 32;
                    const int qh_half_h = (base_h / 128) * 32;

                    const int q8_base = (k / blocks_per_half) * q8_half_stride + (k % blocks_per_half) * (blocklen * 4);

                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            const int8_t scale_l = b_ptr[l].scales[scale_idx_l * ncols_interleaved + j];
                            const int8_t scale_h = b_ptr[l].scales[scale_idx_h * ncols_interleaved + j];

                            int sumi_l = 0;
                            int sumi_h = 0;

                            for (int i = 0; i < blocklen; i++) {
                                const int ql_pos = k * ncols_interleaved * blocklen + j * blocklen + i;
                                const int l_4    = b_ptr[l].ql[ql_pos] & 0xF;
                                const int hi_4   = (b_ptr[l].ql[ql_pos] >> 4) & 0xF;

                                const int qh_idx_l   = qh_half_l + ((base_l + i) % 32);
                                const int qh_chunk_l = qh_idx_l / blocklen;
                                const int qh_pos_l   = qh_idx_l % blocklen;
                                const int qh_offset_l =
                                    qh_chunk_l * (blocklen * ncols_interleaved) + j * blocklen + qh_pos_l;
                                const int hi_2_l = (b_ptr[l].qh[qh_offset_l] >> qh_shift_l) & 0x3;

                                const int qh_idx_h   = qh_half_h + ((base_h + i) % 32);
                                const int qh_chunk_h = qh_idx_h / blocklen;
                                const int qh_pos_h   = qh_idx_h % blocklen;
                                const int qh_offset_h =
                                    qh_chunk_h * (blocklen * ncols_interleaved) + j * blocklen + qh_pos_h;
                                const int hi_2_h = (b_ptr[l].qh[qh_offset_h] >> qh_shift_h) & 0x3;

                                const int q_l = ((hi_2_l << 4) | l_4) - 32;
                                const int q_h = ((hi_2_h << 4) | hi_4) - 32;

                                const int8_t q8_l = a_ptr[l].qs[q8_base + m * blocklen + i];
                                const int8_t q8_h = a_ptr[l].qs[q8_base + m * blocklen + i + q8_low_high_step];

                                sumi_l += q_l * q8_l;
                                sumi_h += q_h * q8_h;
                            }

                            sumf[m][j] += (sumi_l * scale_l + sumi_h * scale_h) * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) *
                                          a_ptr[l].d[m];
                        }
                    }
                }
            }

            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
                }
            }
        }
    }
}

template <int M, int N>
static void ggml_gemv_q5_K_NxM_q8_K_generic_impl(int                        n,
                                                 float * GGML_RESTRICT      s,
                                                 size_t                     bs,
                                                 const void * GGML_RESTRICT vx,
                                                 const void * GGML_RESTRICT vy,
                                                 int                        nr,
                                                 int                        nc) {
    constexpr int         blocklen          = M;
    constexpr int         ncols_interleaved = N;
    const int             qk                = QK_K;
    const int             nb                = n / qk;
    static const uint32_t kmask1            = 0x3f3f3f3f;
    static const uint32_t kmask2            = 0x0f0f0f0f;
    static const uint32_t kmask3            = 0x03030303;

    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float    sumf[ncols_interleaved];
    float    sum_minf[ncols_interleaved];
    uint32_t utmp[32];
    int      sumi1;
    int      sumi2;
    int      sumi;

    const block_q8_K * a_ptr = (const block_q8_K *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q5_Kx8 * b_ptr = (const block_q5_Kx8 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j]     = 0.0;
            sum_minf[j] = 0.0;
        }
        for (int l = 0; l < nb; l++) {
            for (int sb = 0; sb < 8; sb++) {
                memcpy(utmp + sb * 4, b_ptr[l].scales + sb * K_SCALE_SIZE, K_SCALE_SIZE);
                utmp[sb * 4 + 3]      = ((utmp[sb * 4 + 2] >> 4) & kmask2) | (((utmp[sb * 4 + 1] >> 6) & kmask3) << 4);
                const uint32_t uaux_0 = utmp[sb * 4 + 1] & kmask1;
                utmp[sb * 4 + 1]      = (utmp[sb * 4 + 2] & kmask2) | (((utmp[sb * 4 + 0] >> 6) & kmask3) << 4);
                utmp[sb * 4 + 2]      = uaux_0;
                utmp[sb * 4 + 0] &= kmask1;
            }
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                constexpr int scale_stride = 32;
                uint8_t *     scales_0     = (uint8_t *) utmp + (k / (32 / blocklen)) * scale_stride;
                uint8_t *     scales_1     = (uint8_t *) utmp + (k / (32 / blocklen)) * scale_stride + 16;

                const int qh_shift = (k / (32 / blocklen)) * 2;
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi1 = 0;
                    sumi2 = 0;
                    sumi  = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int b_qs_offset = k * ncols_interleaved * blocklen + j * blocklen + i;

                        const int qh_idx      = (k * blocklen + i) % 32;
                        const int qh_chunk    = qh_idx / blocklen;
                        const int qh_pos      = qh_idx % blocklen;
                        const int b_qh_offset = qh_chunk * (blocklen * ncols_interleaved) + j * blocklen + qh_pos;

                        const uint8_t qh_val = b_ptr[l].qh[b_qh_offset];
                        const uint8_t h0     = (qh_val >> qh_shift) & 1;
                        const uint8_t h1     = (qh_val >> (qh_shift + 1)) & 1;

                        const int v0 = (int8_t) ((b_ptr[l].qs[b_qs_offset] & 0xF) | (h0 << 4));
                        const int v1 = (int8_t) ((b_ptr[l].qs[b_qs_offset] >> 4) | (h1 << 4));

                        const int q8_offset = (k / (32 / blocklen)) * 64 + (k % (32 / blocklen)) * blocklen + i;

                        sumi1 = (v0 * a_ptr[l].qs[q8_offset]);
                        sumi2 = (v1 * a_ptr[l].qs[q8_offset + 32]);
                        sumi1 = sumi1 * scales_0[j];
                        sumi2 = sumi2 * scales_1[j];
                        sumi += sumi1 + sumi2;
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d;
                }
            }
            for (int sb = 0; sb < 8; sb++) {
                uint8_t * mins = (uint8_t *) utmp + 8 + sb * 16;
                for (int j = 0; j < ncols_interleaved; j++) {
                    sum_minf[j] += mins[j] * (a_ptr[l].bsums[sb * 2] + a_ptr[l].bsums[sb * 2 + 1]) *
                                   GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d;
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j] - sum_minf[j];
        }
    }
}

template <int M, int N>
static void ggml_gemm_q5_K_NxM_q8_K_generic_impl(int                        n,
                                                 float * GGML_RESTRICT      s,
                                                 size_t                     bs,
                                                 const void * GGML_RESTRICT vx,
                                                 const void * GGML_RESTRICT vy,
                                                 int                        nr,
                                                 int                        nc) {
    constexpr int         blocklen          = M;
    constexpr int         ncols_interleaved = N;
    const int             qk                = QK_K;
    const int             nb                = n / qk;
    static const uint32_t kmask1            = 0x3f3f3f3f;
    static const uint32_t kmask2            = 0x0f0f0f0f;
    static const uint32_t kmask3            = 0x03030303;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float    sumf[4][ncols_interleaved];
    float    sum_minf[4][ncols_interleaved];
    uint32_t utmp[32];
    int      sumi1;
    int      sumi2;
    int      sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * a_ptr = (const block_q8_Kx4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q5_Kx8 * b_ptr = (const block_q5_Kx8 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j]     = 0.0;
                    sum_minf[m][j] = 0.0;
                }
            }
            for (int l = 0; l < nb; l++) {
                for (int sb = 0; sb < 8; sb++) {
                    memcpy(utmp + sb * 4, b_ptr[l].scales + sb * K_SCALE_SIZE, K_SCALE_SIZE);
                    utmp[sb * 4 + 3] = ((utmp[sb * 4 + 2] >> 4) & kmask2) | (((utmp[sb * 4 + 1] >> 6) & kmask3) << 4);
                    const uint32_t uaux_0 = utmp[sb * 4 + 1] & kmask1;
                    utmp[sb * 4 + 1]      = (utmp[sb * 4 + 2] & kmask2) | (((utmp[sb * 4 + 0] >> 6) & kmask3) << 4);
                    utmp[sb * 4 + 2]      = uaux_0;
                    utmp[sb * 4 + 0] &= kmask1;
                }
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    constexpr int scale_stride = 32;
                    uint8_t *     scales_0     = (uint8_t *) utmp + (k / (32 / blocklen)) * scale_stride;
                    uint8_t *     scales_1     = (uint8_t *) utmp + (k / (32 / blocklen)) * scale_stride + 16;

                    const int qh_shift = (k / (32 / blocklen)) * 2;
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi1 = 0;
                            sumi2 = 0;
                            sumi  = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int b_qs_offset = k * ncols_interleaved * blocklen + j * blocklen + i;

                                const int qh_idx   = (k * blocklen + i) % 32;
                                const int qh_chunk = qh_idx / blocklen;
                                const int qh_pos   = qh_idx % blocklen;
                                const int b_qh_offset =
                                    qh_chunk * (blocklen * ncols_interleaved) + j * blocklen + qh_pos;

                                const uint8_t qh_val = b_ptr[l].qh[b_qh_offset];
                                const uint8_t h0     = (qh_val >> qh_shift) & 1;
                                const uint8_t h1     = (qh_val >> (qh_shift + 1)) & 1;

                                const int v0 = (int8_t) ((b_ptr[l].qs[b_qs_offset] & 0xF) | (h0 << 4));
                                const int v1 = (int8_t) ((b_ptr[l].qs[b_qs_offset] >> 4) | (h1 << 4));

                                const int q8_offset = (k / (32 / blocklen)) * 256 +
                                                      (k % (32 / blocklen)) * 4 * blocklen + m * blocklen + i;

                                sumi1 = (v0 * a_ptr[l].qs[q8_offset]);
                                sumi2 = (v1 * a_ptr[l].qs[q8_offset + 128]);
                                sumi1 = sumi1 * scales_0[j];
                                sumi2 = sumi2 * scales_1[j];
                                sumi += sumi1 + sumi2;
                            }
                            sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d[m];
                        }
                    }
                }
                for (int sb = 0; sb < 8; sb++) {
                    uint8_t * mins = (uint8_t *) utmp + 8 + sb * 16;
                    for (int m = 0; m < 4; m++) {
                        const int16_t * bsums = a_ptr[l].bsums + (sb * 8) + (m * 4) - ((sb % 2) * 6);
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sum_minf[m][j] += mins[j] * (bsums[0] + bsums[1]) *
                                              GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d[m];
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j] - sum_minf[m][j];
                }
            }
        }
    }
}

extern "C" {

void ggml_gemv_q4_0_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 4;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[4];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q4_0x4 * b_ptr = (const block_q4_0x4 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] << 4);
                        const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF0);
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2])) >> 4;
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_q4_0_4x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 8;

    assert (n % qk == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[4];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q4_0x4 * b_ptr = (const block_q4_0x4 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] << 4);
                        const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF0);
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2])) >> 4;
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_q4_0_8x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;

    assert (n % qk == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[8];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q4_0x8 * b_ptr = (const block_q4_0x8 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] << 4);
                        const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF0);
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2])) >> 4;
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_q4_K_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 4;
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    assert (n % qk == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[8];
    float sum_minf[8];
    uint32_t utmp[32];
    int sumi1;
    int sumi2;
    int sumi;

    const block_q8_K * a_ptr = (const block_q8_K *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q4_Kx8 * b_ptr = (const block_q4_Kx8 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0;
            sum_minf[j] = 0.0;
        }
        for (int l = 0; l < nb; l++) {
            for (int sb = 0; sb < 8; sb++) {
                memcpy(utmp + sb * 4, b_ptr[l].scales + sb * 12, 12);
                utmp[sb * 4 + 3] = ((utmp[sb * 4 + 2] >> 4) & kmask2) | (((utmp[sb * 4 + 1] >> 6) & kmask3) << 4);
                const uint32_t uaux_0 = utmp[sb * 4 + 1] & kmask1;
                utmp[sb * 4 + 1] = (utmp[sb * 4 + 2] & kmask2) | (((utmp[sb * 4 + 0] >> 6) & kmask3) << 4);
                utmp[sb * 4 + 2] = uaux_0;
                utmp[sb * 4 + 0] &= kmask1;
            }
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                uint8_t * scales_0 = (uint8_t *) utmp + (k / 8) * 32;
                uint8_t * scales_1 = (uint8_t *) utmp + (k / 8) * 32 + 16;
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi1 = 0;
                    sumi2 = 0;
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF);
                        const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4);
                        sumi1 = (v0 * a_ptr[l].qs[(k / 8) * 64 + (k % 8) * blocklen + i]);
                        sumi2 = (v1 * a_ptr[l].qs[(k / 8) * 64 + (k % 8) * blocklen + i + 32]);
                        sumi1 = sumi1 * scales_0[j];
                        sumi2 = sumi2 * scales_1[j];
                        sumi += sumi1 + sumi2;
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d;
                }
            }
            for (int sb = 0; sb < 8; sb++) {
                uint8_t * mins = (uint8_t *) utmp + 8 + sb * 16;
                for (int j = 0; j < ncols_interleaved; j++) {
                    sum_minf[j] += mins[j] * (a_ptr[l].bsums[sb * 2] + a_ptr[l].bsums[sb * 2 + 1]) * GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d;
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j] - sum_minf[j];
        }
    }
}

void ggml_gemv_q3_K_4x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 4;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    const block_q8_K * a_ptr = (const block_q8_K *) vy;
    for (int x = 0; x < nc / ncols_interleaved; ++x) {
        const block_q3_Kx4 * b_ptr = (const block_q3_Kx4 *) vx + (size_t) x * nb;
        float sumf[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int l = 0; l < nb; ++l) {
            int sumi[4] = { 0, 0, 0, 0 };
            for (int j = 0; j < 4; ++j) {
                uint8_t sc_raw[12];
                for (int g = 0; g < 3; ++g) {
                    for (int i = 0; i < 4; ++i) {
                        sc_raw[g * 4 + i] = b_ptr[l].scales[g * 16 + i * 4 + j];
                    }
                }
                uint32_t aux[3];
                std::memcpy(aux, sc_raw, 12);
                const uint32_t kmask1 = 0x03030303u;
                const uint32_t kmask2 = 0x0f0f0f0fu;
                const uint32_t words[4] = {
                    (aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4),
                    (aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4),
                    ((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4),
                    ((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4),
                };
                int8_t sc[16];
                for (int w = 0; w < 4; ++w) {
                    for (int k = 0; k < 4; ++k) {
                        sc[w * 4 + k] = (int8_t) ((int) ((words[w] >> (k * 8)) & 0xFFu) - 32);
                    }
                }

                for (int half = 0; half < 2; ++half) {
                    for (int g = 0; g < 4; ++g) {
                        const int bit = half * 4 + g;
                        for (int sub = 0; sub < 2; ++sub) {
                            const int sb = half * 8 + g * 2 + sub;
                            int sub_sum = 0;
                            for (int ck = 0; ck < 4; ++ck) {
                                const uint8_t * qp = b_ptr[l].qs    + (half * 8 + sub * 4 + ck) * 16 + j * 4;
                                const uint8_t * hp = b_ptr[l].hmask + (           sub * 4 + ck) * 16 + j * 4;
                                const int8_t  * ap = a_ptr[l].qs    + sb * 16 + ck * blocklen;
                                for (int i = 0; i < blocklen; ++i) {
                                    const int q2 = (qp[i] >> (2 * g)) & 3;
                                    const int hb = (hp[i] & (1u << bit)) ? 0 : 4;
                                    sub_sum += (q2 - hb) * ap[i];
                                }
                            }
                            sumi[j] += sub_sum * sc[sb];
                        }
                    }
                }
            }
            for (int j = 0; j < 4; ++j) {
                sumf[j] += (float) sumi[j] * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d;
            }
        }
        for (int j = 0; j < 4; ++j) {
            s[x * 4 + j] = sumf[j];
        }
    }
}

void ggml_gemv_q4_K_4x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 4;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[4];
    float sum_minf[4];
    const block_q8_K * a_ptr = (const block_q8_K *) vy;

    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q4_Kx4 * b_ptr = (const block_q4_Kx4 *) vx + (size_t) x * nb;
        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0f;
            sum_minf[j] = 0.0f;
        }
        for (int l = 0; l < nb; l++) {
            uint8_t sc[4][8], mn[4][8];
            for (int j = 0; j < 4; ++j) {
                for (int i = 0; i < 4; ++i) {
                    const uint8_t s03 = b_ptr[l].scales[i * 4 + j];
                    const uint8_t m03 = b_ptr[l].scales[16 + i * 4 + j];
                    const uint8_t sm8 = b_ptr[l].scales[32 + i * 4 + j];
                    sc[j][i]     = s03 & 63;
                    mn[j][i]     = m03 & 63;
                    sc[j][i + 4] = uint8_t(((s03 & 192) >> 2) | (sm8 & 15));
                    mn[j][i + 4] = uint8_t(((m03 & 192) >> 2) | ((sm8 & 240) >> 4));
                }
            }
            for (int sb = 0; sb < 4; ++sb) {
                int sumi[4] = { 0, 0, 0, 0 };
                for (int sub = 0; sub < 8; ++sub) {
                    for (int j = 0; j < 4; ++j) {
                        for (int i = 0; i < blocklen; ++i) {
                            const uint8_t q = b_ptr[l].qs[sb * 128 + sub * 16 + j * 4 + i];
                            const int v0 = (int)(q & 0xF);
                            const int v1 = (int)(q >> 4);
                            sumi[j] += v0 * (int)a_ptr[l].qs[sb * 64 + sub * 4 + i]      * (int)sc[j][sb * 2];
                            sumi[j] += v1 * (int)a_ptr[l].qs[sb * 64 + sub * 4 + i + 32] * (int)sc[j][sb * 2 + 1];
                        }
                    }
                }
                const int bs0 = (int)a_ptr[l].bsums[sb * 4 + 0] + (int)a_ptr[l].bsums[sb * 4 + 1];
                const int bs1 = (int)a_ptr[l].bsums[sb * 4 + 2] + (int)a_ptr[l].bsums[sb * 4 + 3];
                for (int j = 0; j < 4; ++j) {
                    sumf[j]     += (float)sumi[j] * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d;
                    sum_minf[j] += (float)(mn[j][sb * 2] * bs0 + mn[j][sb * 2 + 1] * bs1)
                                   * GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d;
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j] - sum_minf[j];
        }
    }
}

void ggml_gemv_q4_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    assert (n % qk == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[8];
    float sum_minf[8];
    uint32_t utmp[32];
    int sumi1;
    int sumi2;
    int sumi;

    const block_q8_K * a_ptr = (const block_q8_K *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q4_Kx8 * b_ptr = (const block_q4_Kx8 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0;
            sum_minf[j] = 0.0;
        }
        for (int l = 0; l < nb; l++) {
            for (int sb = 0; sb < 8; sb++) {
                memcpy(utmp + sb * 4, b_ptr[l].scales + sb * 12, 12);
                utmp[sb * 4 + 3] = ((utmp[sb * 4 + 2] >> 4) & kmask2) | (((utmp[sb * 4 + 1] >> 6) & kmask3) << 4);
                const uint32_t uaux_0 = utmp[sb * 4 + 1] & kmask1;
                utmp[sb * 4 + 1] = (utmp[sb * 4 + 2] & kmask2) | (((utmp[sb * 4 + 0] >> 6) & kmask3) << 4);
                utmp[sb * 4 + 2] = uaux_0;
                utmp[sb * 4 + 0] &= kmask1;
            }
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                uint8_t *scales_0 = (uint8_t*) utmp + (k / 4) * 32;
                uint8_t *scales_1 = (uint8_t*) utmp + (k / 4) * 32 + 16;
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi1 = 0;
                    sumi2 = 0;
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF);
                        const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4);
                        sumi1 = (v0 * a_ptr[l].qs[(k >> 2) * 64 + (k % 4) * blocklen + i]);
                        sumi2 = (v1 * a_ptr[l].qs[(k >> 2) * 64 + (k % 4) * blocklen + i + 32]);
                        sumi1 = sumi1 * scales_0[j];
                        sumi2 = sumi2 * scales_1[j];
                        sumi += sumi1 + sumi2;
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d;
                }
            }
            for (int sb = 0; sb < 8; sb++) {
                uint8_t *mins = (uint8_t*) utmp + 8 + sb * 16;
                for (int j = 0; j < ncols_interleaved; j++) {
                    sum_minf[j] += mins[j] * (a_ptr[l].bsums[sb * 2] + a_ptr[l].bsums[sb * 2 + 1]) * GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d;
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j] - sum_minf[j];
        }
    }
}

void ggml_gemv_q2_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;

    assert (n % qk == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[8];
    float sum_minf[8];
    int sumi1,sumi2,sumi3,sumi4;
    int sumi;

    const block_q8_K * a_ptr = (const block_q8_K *)vy;
    for(int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q2_Kx8 * b_ptr = (const block_q2_Kx8 *) vx + (x * nb);
        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0;
            sum_minf[j] = 0.0;
        }
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (4 * blocklen)); k++) {
                const uint8_t *scales_0 = b_ptr[l].scales + (k / 4) * 64 ;
                const uint8_t *scales_1 = b_ptr[l].scales + (k / 4) * 64 + 16;
                const uint8_t *scales_2 = b_ptr[l].scales + (k / 4) * 64 + 32;
                const uint8_t *scales_3 = b_ptr[l].scales + (k / 4) * 64 + 48;
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi1 = 0;
                    sumi2 = 0;
                    sumi3 = 0;
                    sumi4 = 0;
                    sumi = 0;
                    int offset = ((k / 2) % 2) + j * 2;
                    for (int i = 0; i < blocklen; ++i){
                        const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 3);
                        const int v1 = (int8_t) ((b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 2 ) & 3);
                        const int v2 = (int8_t) ((b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4 ) & 3);
                        const int v3 = (int8_t) ((b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 6 ) & 3);
                        sumi1 = (v0 * a_ptr[l].qs[(k >> 2) * 128 + (k % 4) * blocklen + i]);
                        sumi2 = (v1 * a_ptr[l].qs[(k >> 2) * 128 + (k % 4) * blocklen + i + 32]);
                        sumi3 = (v2 * a_ptr[l].qs[(k >> 2) * 128 + (k % 4) * blocklen + i + 64]);
                        sumi4 = (v3 * a_ptr[l].qs[(k >> 2) * 128 + (k % 4) * blocklen + i + 96]);

                        sumi1 = sumi1 * (scales_0[offset] & 0xF);
                        sumi2 = sumi2 * (scales_1[offset] & 0xF);
                        sumi3 = sumi3 * (scales_2[offset] & 0xF);
                        sumi4 = sumi4 * (scales_3[offset] & 0xF);
                        sumi += sumi1 + sumi2 + sumi3 + sumi4;
                    }
                    sumf[j] += sumi * GGML_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d;
                }
            }
            for(int sb = 0; sb < 8; sb++) {
                const uint8_t *mins = b_ptr[l].scales + sb * 16;
                for(int j = 0; j < ncols_interleaved; j++){
                    sum_minf[j] += ((mins[j * 2] >> 4) * a_ptr[l].bsums[sb * 2] + (mins[(j * 2)+ 1] >> 4) * a_ptr[l].bsums[sb * 2 + 1]) * GGML_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d;
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j] - sum_minf[j];
        }
    }
}

void ggml_gemv_q5_K_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemv_q5_K_NxM_q8_K_generic_impl<4, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemv_q5_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemv_q5_K_NxM_q8_K_generic_impl<8, 8>(n, s, bs, vx, vy, nr, nc);
}


void ggml_gemv_q6_K_4x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 4;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    const block_q8_K * a_ptr = (const block_q8_K *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q6_Kx4 * b_ptr = (const block_q6_Kx4 *) vx + (size_t) x * nb;
        float sumf[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int l = 0; l < nb; l++) {
            int sumi[4] = { 0, 0, 0, 0 };
            for (int half = 0; half < 2; ++half) {
                for (int sub = 0; sub < 8; ++sub) {
                    const int sb0 = half * 8 + (sub >= 4 ? 1 : 0);
                    for (int j = 0; j < 4; ++j) {
                        const int8_t sc0 = b_ptr[l].scales[(sb0 + 0) * 4 + j];
                        const int8_t sc1 = b_ptr[l].scales[(sb0 + 2) * 4 + j];
                        const int8_t sc2 = b_ptr[l].scales[(sb0 + 4) * 4 + j];
                        const int8_t sc3 = b_ptr[l].scales[(sb0 + 6) * 4 + j];
                        const uint8_t * ql0 = b_ptr[l].ql + (half * 16 + sub) * 16 + j * 4;
                        const uint8_t * ql1 = b_ptr[l].ql + (half * 16 + 8 + sub) * 16 + j * 4;
                        const uint8_t * qh  = b_ptr[l].qh + (half * 8 + sub) * 16 + j * 4;
                        const int8_t * a0 = a_ptr[l].qs + half * 128 + sub * blocklen;
                        for (int i = 0; i < blocklen; ++i) {
                            const int q0 = (int)((ql0[i] & 0x0F) | ((qh[i] & 0x03) << 4)) - 32;
                            const int q1 = (int)((ql1[i] & 0x0F) | ((qh[i] & 0x0C) << 2)) - 32;
                            const int q2 = (int)((ql0[i] >> 4)   | ((qh[i] & 0x30)))      - 32;
                            const int q3 = (int)((ql1[i] >> 4)   | ((qh[i] & 0xC0) >> 2)) - 32;
                            sumi[j] += q0 * a0[i +  0] * sc0;
                            sumi[j] += q1 * a0[i + 32] * sc1;
                            sumi[j] += q2 * a0[i + 64] * sc2;
                            sumi[j] += q3 * a0[i + 96] * sc3;
                        }
                    }
                }
            }
            for (int j = 0; j < 4; ++j) {
                sumf[j] += (float) sumi[j] * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d;
            }
        }
        for (int j = 0; j < 4; ++j) {
            s[x * 4 + j] = sumf[j];
        }
    }
}

void ggml_gemv_q6_K_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemv_q6_K_NxM_q8_K_generic_impl<4, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemv_q6_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemv_q6_K_NxM_q8_K_generic_impl<8, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemv_iq4_nl_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 4;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[4];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_iq4_nlx4 * b_ptr = (const block_iq4_nlx4 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                        const int v1 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2]));
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_iq4_nl_8x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[8];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_iq4_nlx8 * b_ptr = (const block_iq4_nlx8 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                        const int v1 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2]));
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_mxfp4_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 4;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[4];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_mxfp4x4 * b_ptr = (const block_mxfp4x4 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = kvalues_mxfp4[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                        const int v1 = kvalues_mxfp4[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2]));
                    }
                    sumf[j] += sumi * GGML_CPU_E8M0_TO_FP32_HALF(b_ptr[l].e[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_mxfp4_8x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[8];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_mxfp4x8 * b_ptr = (const block_mxfp4x8 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = kvalues_mxfp4[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                        const int v1 = kvalues_mxfp4[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2]));
                    }
                    sumf[j] += sumi * GGML_CPU_E8M0_TO_FP32_HALF(b_ptr[l].e[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_q8_0_4x4_q8_0_generic(int                        n,
                                     float * GGML_RESTRICT      s,
                                     size_t                     bs,
                                     const void * GGML_RESTRICT vx,
                                     const void * GGML_RESTRICT vy,
                                     int                        nr,
                                     int                        nc) {
    const int qk                = QK8_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen          = 4;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[4];
    int   sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q8_0x4 * b_ptr = (const block_q8_0x4 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0;
        }
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / blocklen); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i];
                        sumi += v0 * a_ptr[l].qs[k * blocklen + i];
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j];
        }
    }
}

void ggml_gemv_q8_0_4x8_q8_0_generic(int                        n,
                                     float * GGML_RESTRICT      s,
                                     size_t                     bs,
                                     const void * GGML_RESTRICT vx,
                                     const void * GGML_RESTRICT vy,
                                     int                        nr,
                                     int                        nc) {
    const int qk                = QK8_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen          = 8;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[4];
    int   sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q8_0x4 * b_ptr = (const block_q8_0x4 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0;
        }
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / blocklen); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i];
                        sumi += v0 * a_ptr[l].qs[k * blocklen + i];
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j];
        }
    }
}

void ggml_gemv_q1_0_4x4_q8_0_generic(int                        n,
                                     float * GGML_RESTRICT      s,
                                     size_t                     bs,
                                     const void * GGML_RESTRICT vx,
                                     const void * GGML_RESTRICT vy,
                                     int                        nr,
                                     int                        nc) {
    const int qk                = QK1_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 4;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[4];

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q1_0x4 * b_ptr = (const block_q1_0x4 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0;
        }

        for (int l = 0; l < nb; l++) {
            const float d0[4] = {
                GGML_CPU_FP16_TO_FP32(b_ptr[l].d[0]),
                GGML_CPU_FP16_TO_FP32(b_ptr[l].d[1]),
                GGML_CPU_FP16_TO_FP32(b_ptr[l].d[2]),
                GGML_CPU_FP16_TO_FP32(b_ptr[l].d[3]),
            };

            for (int k = 0; k < QK1_0 / QK8_0; ++k) {
                const block_q8_0 * GGML_RESTRICT a_blk = a_ptr + l * (QK1_0 / QK8_0) + k;
                const float d1 = GGML_CPU_FP16_TO_FP32(a_blk->d);
                const float scale[4] = { d0[0] * d1, d0[1] * d1, d0[2] * d1, d0[3] * d1 };

                for (int tile = 0; tile < QK8_0 / 4; ++tile) {
                    const uint8_t bits_lo = b_ptr[l].qs[k * 16 + 2 * tile + 0];
                    const uint8_t bits_hi = b_ptr[l].qs[k * 16 + 2 * tile + 1];

                    for (int p = 0; p < 4; ++p) {
                        const float q = (float) a_blk->qs[tile * 4 + p];

                        sumf[0] += ((bits_lo & (1u << p))       ? scale[0] : -scale[0]) * q;
                        sumf[1] += ((bits_lo & (1u << (4 + p))) ? scale[1] : -scale[1]) * q;
                        sumf[2] += ((bits_hi & (1u << p))       ? scale[2] : -scale[2]) * q;
                        sumf[3] += ((bits_hi & (1u << (4 + p))) ? scale[3] : -scale[3]) * q;
                    }
                }
            }
        }

        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j];
        }
    }
}

void ggml_gemv_q1_0_4x8_q8_0_generic(int                        n,
                                     float * GGML_RESTRICT      s,
                                     size_t                     bs,
                                     const void * GGML_RESTRICT vx,
                                     const void * GGML_RESTRICT vy,
                                     int                        nr,
                                     int                        nc) {
    const int qk                = QK1_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen          = 8;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[4];

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q1_0x4 * b_ptr = (const block_q1_0x4 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0f;
        }

        for (int l = 0; l < nb; l++) {
            const float d0[4] = {
                GGML_CPU_FP16_TO_FP32(b_ptr[l].d[0]),
                GGML_CPU_FP16_TO_FP32(b_ptr[l].d[1]),
                GGML_CPU_FP16_TO_FP32(b_ptr[l].d[2]),
                GGML_CPU_FP16_TO_FP32(b_ptr[l].d[3]),
            };

            for (int k = 0; k < qk / blocklen; ++k) {
                const block_q8_0 * GGML_RESTRICT a_blk = a_ptr + l * (qk / QK8_0) + k / (QK8_0 / blocklen);
                const float d1 = GGML_CPU_FP16_TO_FP32(a_blk->d);
                const float scale[4] = { d0[0] * d1, d0[1] * d1, d0[2] * d1, d0[3] * d1 };
                const uint8_t bits0 = b_ptr[l].qs[k * ncols_interleaved + 0];
                const uint8_t bits1 = b_ptr[l].qs[k * ncols_interleaved + 1];
                const uint8_t bits2 = b_ptr[l].qs[k * ncols_interleaved + 2];
                const uint8_t bits3 = b_ptr[l].qs[k * ncols_interleaved + 3];
                const int q_offset = (k % (QK8_0 / blocklen)) * blocklen;

                for (int p = 0; p < blocklen; ++p) {
                    const float q = (float) a_blk->qs[q_offset + p];

                    sumf[0] += ((bits0 & (1u << p)) ? scale[0] : -scale[0]) * q;
                    sumf[1] += ((bits1 & (1u << p)) ? scale[1] : -scale[1]) * q;
                    sumf[2] += ((bits2 & (1u << p)) ? scale[2] : -scale[2]) * q;
                    sumf[3] += ((bits3 & (1u << p)) ? scale[3] : -scale[3]) * q;
                }
            }
        }

        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j];
        }
    }
}

// Only enable these for RISC-V.
#if defined __riscv_zvfh
void ggml_gemv_q4_0_16x1_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 16;
    const int blocklen = 1;

    assert (n % qk == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[16];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q4_0x16 * b_ptr = (const block_q4_0x16 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] << 4);
                        const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF0);
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2])) >> 4;
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_q4_K_16x1_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 16;
    const int blocklen = 1;
    assert (n % qk == 0);
    assert (nc % ncols_interleaved == 0);
    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);
    float sumf[16];
    float sum_minf[16];
    uint8_t scales[128];
    uint8_t mins[128];
    int sumi1;
    int sumi2;
    int sumi;
    const block_q8_K * a_ptr = (const block_q8_K *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q4_Kx16 * b_ptr = (const block_q4_Kx16 *) vx + (x * nb);
        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0f;
            sum_minf[j] = 0.0f;
        }
        for (int l = 0; l < nb; l++) {
            for (int i = 0; i < 128; i++) {
                scales[i] = b_ptr[l].scales[i] & 0x0F;
                mins[i] = b_ptr[l].scales[i] >> 4;
            }
            for (int i = 0; i < 64; i++) {
                scales[i] |= (b_ptr[l].scales[128 + i] & 0x03) << 4;
                mins[i] |= (b_ptr[l].scales[128 + i] & 0x0C) << 2;
                scales[i + 64] |= (b_ptr[l].scales[128 + i] & 0x30);
                mins[i + 64] |= (b_ptr[l].scales[128 + i] & 0xC0) >> 2;
            }
            for (int sb = 0; sb < 8; sb++) {
                uint8_t *min = &mins[sb * 16];
                for (int j = 0; j < ncols_interleaved; j++) {
                    sum_minf[j] += min[j] * (a_ptr[l].bsums[sb * 2] + a_ptr[l].bsums[sb * 2 + 1]) * GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d;
                }
            }
            for (int sb = 0; sb < 8; sb += 2) {
                uint8_t *scales_0 = &scales[sb * 16];
                uint8_t *scales_1 = &scales[(sb + 1) * 16];
                for (int i = 0; i < QK4_0; i++) {
                    for (int j = 0; j < ncols_interleaved; j++) {
                        sumi1 = 0;
                        sumi2 = 0;
                        sumi = 0;
                        const int v0 = (int8_t) (b_ptr[l].qs[sb * 256 + i * 16 + j] & 0xF);
                        const int v1 = (int8_t) (b_ptr[l].qs[sb * 256 + i * 16 + j] >> 4);
                        sumi1 = (v0 * a_ptr[l].qs[sb * 32 + i]);
                        sumi2 = (v1 * a_ptr[l].qs[sb * 32 + 32 + i]);
                        sumi1 = sumi1 * scales_0[j];
                        sumi2 = sumi2 * scales_1[j];
                        sumi += sumi1 + sumi2;
                        sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d;
                    }
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j] - sum_minf[j];
        }
    }
}

void ggml_gemv_iq4_nl_16x1_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 16;
    const int blocklen = 1;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[16];
    int sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_iq4_nlx16 * b_ptr = (const block_iq4_nlx16 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) sumf[j] = 0.0;
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                        const int v1 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                        sumi += ((v0 * a_ptr[l].qs[k * blocklen + i]) + (v1 * a_ptr[l].qs[k * blocklen + i + qk / 2]));
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) s[x * ncols_interleaved + j] = sumf[j];
    }
}

void ggml_gemv_q8_0_16x1_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk                = QK8_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 16;
    const int blocklen          = 1;

    assert(nr == 1);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    UNUSED(bs);
    UNUSED(nr);

    float sumf[16];
    int   sumi;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / ncols_interleaved; x++) {
        const block_q8_0x16 * b_ptr = (const block_q8_0x16 *) vx + (x * nb);

        for (int j = 0; j < ncols_interleaved; j++) {
            sumf[j] = 0.0;
        }
        for (int l = 0; l < nb; l++) {
            for (int k = 0; k < (qk / blocklen); k++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumi = 0;
                    for (int i = 0; i < blocklen; ++i) {
                        const int v0 = b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i];
                        sumi += v0 * a_ptr[l].qs[k * blocklen + i];
                    }
                    sumf[j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d);
                }
            }
        }
        for (int j = 0; j < ncols_interleaved; j++) {
            s[x * ncols_interleaved + j] = sumf[j];
        }
    }
}

void ggml_gemv_q2_K_16x1_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    assert(n % QK_K == 0);
    assert(nr == 1);
    assert(nc % 16 == 0);

    UNUSED(bs);
    UNUSED(nr);

    const int nb = n / QK_K;
    const block_q2_Kx16 * x = (const block_q2_Kx16 *)vx;
    const block_q8_K    * y = (const block_q8_K *)vy;

    // Layout: Even-Low(0,2,4,6), Odd-Low(1,3,5,7), Even-High(8...), Odd-High(9...)
    const int sb_perm[16] = {
        0, 4, 1, 5, 2, 6, 3, 7,  // 0-7
        8, 12, 9, 13, 10, 14, 11, 15 // 8-15
    };

    for (int col_tile = 0; col_tile < nc; col_tile += 16) {
        const block_q2_Kx16 * x_ptr = x + (col_tile / 16) * nb;
        const block_q8_K    * y_ptr = y;

        float sumf[16] = {0};

        // Loop over K-blocks
        for (int k_block = 0; k_block < nb; ++k_block) {
            int32_t isum[16]  = {0};
            int32_t summs[16] = {0};

            const uint8_t * qs_rhs = x_ptr[k_block].qs;
            const uint8_t * sc_rhs = x_ptr[k_block].scales;
            const int8_t  * qs_lhs = y_ptr[k_block].qs;
            const int16_t * bs_lhs = y_ptr[k_block].bsums;

            // Iterate over sub-blocks 0..15
            for (int sb = 0; sb < 16; ++sb) {
                // Correction Term
                int16_t bsum = bs_lhs[sb];
                int scale_offset = sb_perm[sb] * 16;

                for (int col = 0; col < 16; ++col) {
                    uint8_t sc_val = sc_rhs[scale_offset + col];
                    summs[col] += bsum * (sc_val >> 4); // Min is high 4 bits
                }

                // Main Dot Product
                // Calculate base offsets for Q2 unpacking based on SB
                int byte_base;
                if (sb < 8) byte_base = (sb % 2 == 0) ? 0 : 16;
                else        byte_base = (sb % 2 == 0) ? 32 : 48;

                int shift = ((sb / 2) % 4) * 2;

                for (int col = 0; col < 16; ++col) {
                    uint8_t sc_val = sc_rhs[scale_offset + col];
                    int32_t d_sb = sc_val & 0xF; // Scale is low 4 bits

                    // Process 16 elements (l=0..15)
                    for (int l = 0; l < 16; ++l) {
                        // Q2: Interleaved by column. Byte `l` contains 4 k-values.
                        int qs_idx = (byte_base + l) * 16 + col;
                        uint8_t q2_val = (qs_rhs[qs_idx] >> shift) & 3;

                        // Q8: Linear access
                        int k = sb * 16 + l;
                        int8_t q8_val = qs_lhs[k];

                        isum[col] += q8_val * q2_val * d_sb;
                    }
                }
            }

            // Finalize K-Block
            for (int col = 0; col < 16; ++col) {
                float d_lhs = y_ptr[k_block].d;
                float d_rhs = GGML_FP16_TO_FP32(x_ptr[k_block].d[col]);
                float dm_rhs = GGML_FP16_TO_FP32(x_ptr[k_block].dmin[col]);

                float d_all = d_lhs * d_rhs;
                float d_min = d_lhs * dm_rhs;

                sumf[col] += (isum[col] * d_all) - (summs[col] * d_min);
            }
        }

        for (int col = 0; col < 16; ++col) {
            s[col_tile + col] = sumf[col];
        }
    }
}
#endif

void ggml_gemm_q4_0_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 4;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    {
        float sumf[4][4];
        int sumi;

        for (int y = 0; y < nr / 4; y++) {
            const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
            for (int x = 0; x < nc / ncols_interleaved; x++) {
                const block_q4_0x4 * b_ptr = (const block_q4_0x4 *) vx + (x * nb);
                for (int m = 0; m < 4; m++) {
                    for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
                }
                for (int l = 0; l < nb; l++) {
                    for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                        for (int m = 0; m < 4; m++) {
                            for (int j = 0; j < ncols_interleaved; j++) {
                                sumi = 0;
                                for (int i = 0; i < blocklen; ++i) {
                                    const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] << 4);
                                    const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF0);
                                    sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                            (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + qk / 2 * 4])) >> 4;
                                }
                                sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                            }
                        }
                    }
                }
                for (int m = 0; m < 4; m++) {
                    for (int j = 0; j < ncols_interleaved; j++)
                        s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_q4_0_4x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 8;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[4][4];
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q4_0x4 * b_ptr = (const block_q4_0x4 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] << 4);
                                const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF0);
                                sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                        (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + qk / 2 * 4])) >> 4;
                            }
                            sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++)
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
            }
        }
    }
}

void ggml_gemm_q4_0_8x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[4][8];
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q4_0x8 * b_ptr = (const block_q4_0x8 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] << 4);
                                const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF0);
                                sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                         (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + qk / 2 * 4])) >> 4;
                            }
                            sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++)
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
            }
        }
    }
}

void ggml_gemm_q4_K_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 4;
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[4][8];
    float sum_minf[4][8];
    uint32_t utmp[32];
    int sumi1;
    int sumi2;
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * a_ptr = (const block_q8_Kx4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q4_Kx8 * b_ptr = (const block_q4_Kx8 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0;
                    sum_minf[m][j] = 0.0;
                }
            }
            for (int l = 0; l < nb; l++) {
                for (int sb = 0; sb < 8; sb++) {
                    memcpy(utmp + sb * 4, b_ptr[l].scales + sb * 12, 12);
                    utmp[sb * 4 + 3] = ((utmp[sb * 4 + 2] >> 4) & kmask2) | (((utmp[sb * 4 + 1] >> 6) & kmask3) << 4);
                    const uint32_t uaux_0 = utmp[sb * 4 + 1] & kmask1;
                    utmp[sb * 4 + 1] = (utmp[sb * 4 + 2] & kmask2) | (((utmp[sb * 4 + 0] >> 6) & kmask3) << 4);
                    utmp[sb * 4 + 2] = uaux_0;
                    utmp[sb * 4 + 0] &= kmask1;
                }
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    uint8_t * scales_0 = (uint8_t *) utmp + (k / 8) * 32;
                    uint8_t * scales_1 = (uint8_t *) utmp + (k / 8) * 32 + 16;
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi1 = 0;
                            sumi2 = 0;
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF);
                                const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4);
                                sumi1 = (v0 * a_ptr[l].qs[(k / 8) * 256 + (k % 8) * 4 * blocklen + m * blocklen + i]);
                                sumi2 = (v1 * a_ptr[l].qs[(k / 8) * 256 + (k % 8) * 4 * blocklen + m * blocklen + i + 128]);
                                sumi1 = sumi1 * scales_0[j];
                                sumi2 = sumi2 * scales_1[j];
                                sumi += sumi1 + sumi2;
                            }
                            sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d[m];
                        }
                    }
                }
                for (int sb = 0; sb < 8; sb++) {
                    uint8_t * mins = (uint8_t *) utmp + 8 + sb * 16;
                    for(int m = 0; m < 4; m++) {
                        const int16_t * bsums = a_ptr[l].bsums + (sb * 8) + (m * 4) - ((sb % 2) * 6);
                        for(int j = 0; j < ncols_interleaved; j++) {
                            sum_minf[m][j] += mins[j] * (bsums[0] + bsums[1]) * GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d[m];
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j] - sum_minf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_q3_K_4x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 4;

    assert(nr % 4 == 0);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    const block_q8_Kx4 * a_ptr_start = (const block_q8_Kx4 *) vy;
    for (int y = 0; y < nr / 4; ++y) {
        const block_q8_Kx4 * a_ptr = a_ptr_start + (size_t) y * nb;
        for (int x = 0; x < nc / ncols_interleaved; ++x) {
            const block_q3_Kx4 * b_ptr = (const block_q3_Kx4 *) vx + (size_t) x * nb;
            float sumf[4][4] = {};
            for (int l = 0; l < nb; ++l) {
                int sumi[4][4] = {};
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc_raw[12];
                    for (int g = 0; g < 3; ++g) {
                        for (int i = 0; i < 4; ++i) {
                            sc_raw[g * 4 + i] = b_ptr[l].scales[g * 16 + i * 4 + j];
                        }
                    }
                    uint32_t aux[3];
                    std::memcpy(aux, sc_raw, 12);
                    const uint32_t kmask1 = 0x03030303u;
                    const uint32_t kmask2 = 0x0f0f0f0fu;
                    const uint32_t words[4] = {
                        (aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4),
                        (aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4),
                        ((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4),
                        ((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4),
                    };
                    int8_t sc[16];
                    for (int w = 0; w < 4; ++w) {
                        for (int k = 0; k < 4; ++k) {
                            sc[w * 4 + k] = (int8_t) ((int) ((words[w] >> (k * 8)) & 0xFFu) - 32);
                        }
                    }

                    for (int half = 0; half < 2; ++half) {
                        for (int g = 0; g < 4; ++g) {
                            const int bit = half * 4 + g;
                            for (int sub = 0; sub < 2; ++sub) {
                                const int sb = half * 8 + g * 2 + sub;
                                for (int m = 0; m < 4; ++m) {
                                    int sub_sum = 0;
                                    for (int ck = 0; ck < 4; ++ck) {
                                        const uint8_t * qp = b_ptr[l].qs    + (half * 8 + sub * 4 + ck) * 16 + j * 4;
                                        const uint8_t * hp = b_ptr[l].hmask + (           sub * 4 + ck) * 16 + j * 4;
                                        const int8_t  * ap = a_ptr[l].qs    + (sb * 4 + ck) * 16 + m * 4;
                                        for (int i = 0; i < blocklen; ++i) {
                                            const int q2 = (qp[i] >> (2 * g)) & 3;
                                            const int hb = (hp[i] & (1u << bit)) ? 0 : 4;
                                            sub_sum += (q2 - hb) * ap[i];
                                        }
                                    }
                                    sumi[m][j] += sub_sum * sc[sb];
                                }
                            }
                        }
                    }
                }
                for (int m = 0; m < 4; ++m) {
                    const float da = a_ptr[l].d[m];
                    for (int j = 0; j < 4; ++j) {
                        sumf[m][j] += (float) sumi[m][j] * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * da;
                    }
                }
            }
            for (int m = 0; m < 4; ++m) {
                for (int j = 0; j < 4; ++j) {
                    s[(size_t) (y * 4 + m) * bs + (size_t) x * 4 + j] = sumf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_q4_K_4x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 4;

    assert(nr % 4 == 0);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    const block_q8_Kx4 * a_ptr_start = (const block_q8_Kx4 *) vy;
    for (int y = 0; y < nr / 4; ++y) {
        const block_q8_Kx4 * a_ptr = a_ptr_start + (size_t) y * nb;
        for (int x = 0; x < nc / ncols_interleaved; ++x) {
            const block_q4_Kx4 * b_ptr = (const block_q4_Kx4 *) vx + (size_t) x * nb;
            float sumf[4][4] = {};
            float sum_minf[4][4] = {};

            for (int l = 0; l < nb; ++l) {
                uint8_t sc[4][8], mn[4][8];
                for (int j = 0; j < 4; ++j) {
                    for (int i = 0; i < 4; ++i) {
                        const uint8_t s03 = b_ptr[l].scales[i * 4 + j];
                        const uint8_t m03 = b_ptr[l].scales[16 + i * 4 + j];
                        const uint8_t sm8 = b_ptr[l].scales[32 + i * 4 + j];
                        sc[j][i]     = s03 & 63;
                        mn[j][i]     = m03 & 63;
                        sc[j][i + 4] = uint8_t(((s03 & 192) >> 2) | (sm8 & 15));
                        mn[j][i + 4] = uint8_t(((m03 & 192) >> 2) | ((sm8 & 240) >> 4));
                    }
                }
                for (int sb = 0; sb < 4; ++sb) {
                    int sumi[4][4] = {};
                    for (int sub = 0; sub < 8; ++sub) {
                        for (int j = 0; j < 4; ++j) {
                            for (int i = 0; i < blocklen; ++i) {
                                const uint8_t q = b_ptr[l].qs[sb * 128 + sub * 16 + j * 4 + i];
                                const int v0 = (int)(q & 0xF);
                                const int v1 = (int)(q >> 4);
                                for (int m = 0; m < 4; ++m) {
                                    sumi[m][j] += v0 * (int)a_ptr[l].qs[sb * 256 + sub * 16 + m * 4 + i]       * (int)sc[j][sb * 2];
                                    sumi[m][j] += v1 * (int)a_ptr[l].qs[sb * 256 + sub * 16 + m * 4 + i + 128] * (int)sc[j][sb * 2 + 1];
                                }
                            }
                        }
                    }
                    for (int m = 0; m < 4; ++m) {
                        const int16_t * bsm = a_ptr[l].bsums + sb * 16 + m * 4;
                        const int bs0 = (int)bsm[0] + (int)bsm[1];
                        const int bs1 = (int)bsm[2] + (int)bsm[3];
                        for (int j = 0; j < 4; ++j) {
                            sumf[m][j]     += (float)sumi[m][j] * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d[m];
                            sum_minf[m][j] += (float)(mn[j][sb * 2] * bs0 + mn[j][sb * 2 + 1] * bs1)
                                              * GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d[m];
                        }
                    }
                }
            }
            for (int m = 0; m < 4; ++m) {
                for (int j = 0; j < 4; ++j) {
                    s[(size_t)(y * 4 + m) * bs + (size_t)x * 4 + j] = sumf[m][j] - sum_minf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_q4_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(bs);

    float sumf[4][8];
    float sum_minf[4][8];
    uint32_t utmp[32];
    int sumi1;
    int sumi2;
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * a_ptr = (const block_q8_Kx4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q4_Kx8 * b_ptr = (const block_q4_Kx8 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0;
                    sum_minf[m][j] = 0.0;
                }
            }
            for (int l = 0; l < nb; l++) {
                for (int sb = 0; sb < 8; sb++) {
                    memcpy(utmp + sb * 4, b_ptr[l].scales + sb * 12, 12);
                    utmp[sb * 4 + 3] = ((utmp[sb * 4 + 2] >> 4) & kmask2) | (((utmp[sb * 4 + 1] >> 6) & kmask3) << 4);
                    const uint32_t uaux_0 = utmp[sb * 4 + 1] & kmask1;
                    utmp[sb * 4 + 1] = (utmp[sb * 4 + 2] & kmask2) | (((utmp[sb * 4 + 0] >> 6) & kmask3) << 4);
                    utmp[sb * 4 + 2] = uaux_0;
                    utmp[sb * 4 + 0] &= kmask1;
                }
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    uint8_t *scales_0 = (uint8_t*) utmp + (k / 4) * 32;
                    uint8_t *scales_1 = (uint8_t*) utmp + (k / 4) * 32 + 16;
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi1 = 0;
                            sumi2 = 0;
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF);
                                const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4);
                                sumi1 = (v0 * a_ptr[l].qs[(k >> 2) * 256 + (k % 4) * 4 * blocklen + m * blocklen + i]);
                                sumi2 = (v1 * a_ptr[l].qs[(k >> 2) * 256 + (k % 4) * 4 * blocklen + m * blocklen + i + 128]);
                                sumi1 = sumi1 * scales_0[j];
                                sumi2 = sumi2 * scales_1[j];
                                sumi += sumi1 + sumi2;
                            }
                            sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d[m];
                        }
                    }
                }
                for (int sb = 0; sb < 8; sb++) {
                    uint8_t *mins = (uint8_t*) utmp + 8 + sb * 16;
                    for(int m = 0; m < 4; m++) {
                        const int16_t *bsums = a_ptr[l].bsums + (sb * 8) + (m * 4) - ((sb % 2) * 6);
                        for(int j = 0; j < ncols_interleaved; j++) {
                            sum_minf[m][j] += mins[j] * (bsums[0] + bsums[1]) * GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d[m];
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j] - sum_minf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_q2_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[4][8];
    float sum_minf[4][8];
    int sumi1, sumi2, sumi3, sumi4;
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * a_ptr = (const block_q8_Kx4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q2_Kx8 * b_ptr = (const block_q2_Kx8 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0;
                    sum_minf[m][j] = 0.0;
                }
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (4 * blocklen)); k++) {

                    const uint8_t *scales_0 = b_ptr[l].scales + (k / 4) * 64 ;
                    const uint8_t *scales_1 = b_ptr[l].scales + (k / 4) * 64 + 16;
                    const uint8_t *scales_2 = b_ptr[l].scales + (k / 4) * 64 + 32;
                    const uint8_t *scales_3 = b_ptr[l].scales + (k / 4) * 64 + 48;
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi1 = 0;
                            sumi2 = 0;
                            sumi3 = 0;
                            sumi4 = 0;
                            sumi = 0;
                            int offset = ((k / 2) % 2) + j * 2;
                            for (int i = 0; i < blocklen; ++i){
                                const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 3);
                                const int v1 = (int8_t) ((b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 2 ) & 3);
                                const int v2 = (int8_t) ((b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4 ) & 3);
                                const int v3 = (int8_t) ((b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 6 ) & 3);
                                sumi1 = (v0 * a_ptr[l].qs[(k >> 2) * 512 + (k % 4) * 4 * blocklen + m * blocklen + i]);
                                sumi2 = (v1 * a_ptr[l].qs[(k >> 2) * 512  + (k % 4) * 4 * blocklen + m * blocklen + i + 128]);
                                sumi3 = (v2 * a_ptr[l].qs[(k >> 2) * 512  + (k % 4) * 4 * blocklen + m * blocklen + i + 256]);
                                sumi4 = (v3 * a_ptr[l].qs[(k >> 2) * 512  + (k % 4) * 4 * blocklen + m * blocklen + i + 384]);
                                sumi1 = sumi1 * (scales_0[offset] & 0xF);
                                sumi2 = sumi2 * (scales_1[offset] & 0xF);
                                sumi3 = sumi3 * (scales_2[offset] & 0xF);
                                sumi4 = sumi4 * (scales_3[offset] & 0xF);
                                sumi += sumi1 + sumi2 + sumi3 + sumi4;
                            }
                            sumf[m][j] += sumi * GGML_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d[m];
                        }
                    }
                }
                for(int sb = 0; sb < 8; sb++) {
                    const uint8_t *mins = b_ptr[l].scales + sb * 16;
                    for(int m = 0; m < 4; m++) {
                        const int16_t *bsums = a_ptr[l].bsums + (sb * 8) + (m * 4) - ((sb % 2) *  6);
                        for(int j = 0; j < ncols_interleaved; j++) {
                            int mins_prod = ((mins[j * 2] >> 4) * bsums[0] + (mins[(j * 2)+ 1] >> 4) * bsums[1]);
                            sum_minf[m][j] += (mins_prod) * GGML_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d[m];
                        }
                    }
                }
            }

            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j] - sum_minf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_q5_K_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemm_q5_K_NxM_q8_K_generic_impl<4, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemm_q5_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemm_q5_K_NxM_q8_K_generic_impl<8, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemm_q6_K_4x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 4;

    assert(nr % 4 == 0);
    assert(n % qk == 0);
    assert(nc % ncols_interleaved == 0);

    const block_q8_Kx4 * a_ptr_start = (const block_q8_Kx4 *) vy;
    for (int y = 0; y < nr / 4; ++y) {
        const block_q8_Kx4 * a_ptr = a_ptr_start + (size_t) y * nb;
        for (int x = 0; x < nc / ncols_interleaved; ++x) {
            const block_q6_Kx4 * b_ptr = (const block_q6_Kx4 *) vx + (size_t) x * nb;
            float sumf[4][4] = {};
            for (int l = 0; l < nb; ++l) {
                int sumi[4][4] = {};
                for (int half = 0; half < 2; ++half) {
                    for (int sub = 0; sub < 8; ++sub) {
                        const int sb0 = half * 8 + (sub >= 4 ? 1 : 0);
                        for (int j = 0; j < 4; ++j) {
                            const int8_t sc0 = b_ptr[l].scales[(sb0 + 0) * 4 + j];
                            const int8_t sc1 = b_ptr[l].scales[(sb0 + 2) * 4 + j];
                            const int8_t sc2 = b_ptr[l].scales[(sb0 + 4) * 4 + j];
                            const int8_t sc3 = b_ptr[l].scales[(sb0 + 6) * 4 + j];
                            const uint8_t * ql0 = b_ptr[l].ql + (half * 16 + sub) * 16 + j * 4;
                            const uint8_t * ql1 = b_ptr[l].ql + (half * 16 + 8 + sub) * 16 + j * 4;
                            const uint8_t * qh  = b_ptr[l].qh + (half * 8 + sub) * 16 + j * 4;
                            for (int m = 0; m < 4; ++m) {
                                // In block_q8_Kx4 (4x4), element idx = half*128 + quarter*32 + sub*4 + i maps to:
                                //   chunk64 = idx / 64 (0..3), offset_within_64 = idx % 64 -> chunk16 = offset / 16, rem = idx % 4.
                                // Look: for half=0, quarter 0..1 share chunk64=0; quarter 2..3 share chunk64=1;
                                // for half=1, quarter 0..1 share chunk64=2; quarter 2..3 share chunk64=3.
                                const int8_t * a0 = a_ptr[l].qs + (half * 2 + 0) * 256 + (0 + sub) * 16 + m * 4;
                                const int8_t * a1 = a_ptr[l].qs + (half * 2 + 0) * 256 + (8 + sub) * 16 + m * 4;
                                const int8_t * a2 = a_ptr[l].qs + (half * 2 + 1) * 256 + (0 + sub) * 16 + m * 4;
                                const int8_t * a3 = a_ptr[l].qs + (half * 2 + 1) * 256 + (8 + sub) * 16 + m * 4;
                                for (int i = 0; i < blocklen; ++i) {
                                    const int q0 = (int)((ql0[i] & 0x0F) | ((qh[i] & 0x03) << 4)) - 32;
                                    const int q1 = (int)((ql1[i] & 0x0F) | ((qh[i] & 0x0C) << 2)) - 32;
                                    const int q2 = (int)((ql0[i] >> 4)   | ((qh[i] & 0x30)))      - 32;
                                    const int q3 = (int)((ql1[i] >> 4)   | ((qh[i] & 0xC0) >> 2)) - 32;
                                    sumi[m][j] += q0 * a0[i] * sc0;
                                    sumi[m][j] += q1 * a1[i] * sc1;
                                    sumi[m][j] += q2 * a2[i] * sc2;
                                    sumi[m][j] += q3 * a3[i] * sc3;
                                }
                            }
                        }
                    }
                }
                for (int m = 0; m < 4; ++m) {
                    for (int j = 0; j < 4; ++j) {
                        sumf[m][j] += (float) sumi[m][j] * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d[m];
                    }
                }
            }
            for (int m = 0; m < 4; ++m) {
                for (int j = 0; j < 4; ++j) {
                    s[(size_t)(y * 4 + m) * bs + (size_t)x * 4 + j] = sumf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_q6_K_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    ggml_gemm_q6_K_NxM_q8_K_generic_impl<4, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemm_q6_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
   ggml_gemm_q6_K_NxM_q8_K_generic_impl<8, 8>(n, s, bs, vx, vy, nr, nc);
}

void ggml_gemm_iq4_nl_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 4;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    {
        float sumf[4][4];
        int sumi;

        for (int y = 0; y < nr / 4; y++) {
            const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
            for (int x = 0; x < nc / ncols_interleaved; x++) {
                const block_iq4_nlx4 * b_ptr = (const block_iq4_nlx4 *) vx + (x * nb);
                for (int m = 0; m < 4; m++) {
                    for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
                }
                for (int l = 0; l < nb; l++) {
                    for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                        for (int m = 0; m < 4; m++) {
                            for (int j = 0; j < ncols_interleaved; j++) {
                                sumi = 0;
                                for (int i = 0; i < blocklen; ++i) {
                                    const int v0 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                                    const int v1 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                                    sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                            (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + qk / 2 * 4]));
                                }
                                sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                            }
                        }
                    }
                }
                for (int m = 0; m < 4; m++) {
                    for (int j = 0; j < ncols_interleaved; j++)
                        s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_iq4_nl_8x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][8];
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_iq4_nlx8 * b_ptr = (const block_iq4_nlx8 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                                const int v1 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                                sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                         (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + qk / 2 * 4]));
                            }
                            sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++)
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
            }
        }
    }
}

void ggml_gemm_mxfp4_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen = 4;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][4];
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_mxfp4x4 * b_ptr = (const block_mxfp4x4 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = kvalues_mxfp4[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                                const int v1 = kvalues_mxfp4[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                                sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                         (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + qk / 2 * 4]));
                            }
                            sumf[m][j] += sumi * GGML_CPU_E8M0_TO_FP32_HALF(b_ptr[l].e[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++)
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
            }
        }
    }
}

void ggml_gemm_mxfp4_8x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 8;
    const int blocklen = 8;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][8];
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_mxfp4x8 * b_ptr = (const block_mxfp4x8 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = kvalues_mxfp4[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                                const int v1 = kvalues_mxfp4[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                                sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                         (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + qk / 2 * 4]));
                            }
                            sumf[m][j] += sumi * GGML_CPU_E8M0_TO_FP32_HALF(b_ptr[l].e[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++)
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
            }
        }
    }
}

void ggml_gemm_q8_0_4x4_q8_0_generic(int                        n,
                                     float * GGML_RESTRICT      s,
                                     size_t                     bs,
                                     const void * GGML_RESTRICT vx,
                                     const void * GGML_RESTRICT vy,
                                     int                        nr,
                                     int                        nc) {
    const int qk                = QK8_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen          = 4;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][4];
    int   sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q8_0x4 * b_ptr = (const block_q8_0x4 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0;
                }
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / blocklen); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i];
                                sumi += v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i];
                            }
                            sumf[m][j] +=
                                sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
                }
            }
        }
    }
}



void ggml_gemm_q8_0_4x8_q8_0_generic(int                        n,
                                     float * GGML_RESTRICT      s,
                                     size_t                     bs,
                                     const void * GGML_RESTRICT vx,
                                     const void * GGML_RESTRICT vy,
                                     int                        nr,
                                     int                        nc) {
    const int qk                = QK8_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen          = 8;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][4];
    int   sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q8_0x4 * b_ptr = (const block_q8_0x4 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0;
                }
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / blocklen); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i];
                                sumi += v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i];
                            }
                            sumf[m][j] +=
                                sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_q1_0_4x4_q8_0_generic(int                        n,
                                     float * GGML_RESTRICT      s,
                                     size_t                     bs,
                                     const void * GGML_RESTRICT vx,
                                     const void * GGML_RESTRICT vy,
                                     int                        nr,
                                     int                        nc) {
    const int qk                = QK1_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 4;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][4];

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (4 * y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q1_0x4 * b_ptr = (const block_q1_0x4 *) vx + (x * nb);

            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0;
                }
            }

            for (int l = 0; l < nb; l++) {
                const float d0[4] = {
                    GGML_CPU_FP16_TO_FP32(b_ptr[l].d[0]),
                    GGML_CPU_FP16_TO_FP32(b_ptr[l].d[1]),
                    GGML_CPU_FP16_TO_FP32(b_ptr[l].d[2]),
                    GGML_CPU_FP16_TO_FP32(b_ptr[l].d[3]),
                };

                for (int k = 0; k < QK1_0 / QK8_0; ++k) {
                    const block_q8_0x4 * GGML_RESTRICT a_blk = a_ptr + 4 * l + k;
                    const float a_d[4] = {
                        GGML_CPU_FP16_TO_FP32(a_blk->d[0]),
                        GGML_CPU_FP16_TO_FP32(a_blk->d[1]),
                        GGML_CPU_FP16_TO_FP32(a_blk->d[2]),
                        GGML_CPU_FP16_TO_FP32(a_blk->d[3]),
                    };

                    for (int tile = 0; tile < QK8_0 / 4; ++tile) {
                        const uint8_t bits_lo = b_ptr[l].qs[k * 16 + 2 * tile + 0];
                        const uint8_t bits_hi = b_ptr[l].qs[k * 16 + 2 * tile + 1];
                        const int tile_offset = tile * 16;

                        for (int p = 0; p < 4; ++p) {
                            const int8_t q_row[4] = {
                                a_blk->qs[tile_offset + 0 * 4 + p],
                                a_blk->qs[tile_offset + 1 * 4 + p],
                                a_blk->qs[tile_offset + 2 * 4 + p],
                                a_blk->qs[tile_offset + 3 * 4 + p],
                            };
                            const int sign[4] = {
                                (bits_lo & (1u << p))       ? 1 : -1,
                                (bits_lo & (1u << (4 + p))) ? 1 : -1,
                                (bits_hi & (1u << p))       ? 1 : -1,
                                (bits_hi & (1u << (4 + p))) ? 1 : -1,
                            };

                            for (int m = 0; m < 4; ++m) {
                                const float row_scale = a_d[m];
                                sumf[m][0] += sign[0] * q_row[m] * d0[0] * row_scale;
                                sumf[m][1] += sign[1] * q_row[m] * d0[1] * row_scale;
                                sumf[m][2] += sign[2] * q_row[m] * d0[2] * row_scale;
                                sumf[m][3] += sign[3] * q_row[m] * d0[3] * row_scale;
                            }
                        }
                    }
                }
            }

            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_q1_0_4x8_q8_0_generic(int                        n,
                                     float * GGML_RESTRICT      s,
                                     size_t                     bs,
                                     const void * GGML_RESTRICT vx,
                                     const void * GGML_RESTRICT vy,
                                     int                        nr,
                                     int                        nc) {
    const int qk                = QK1_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 4;
    const int blocklen          = 8;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][4];

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (4 * y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q1_0x4 * b_ptr = (const block_q1_0x4 *) vx + (x * nb);

            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0f;
                }
            }

            for (int l = 0; l < nb; l++) {
                const float d0[4] = {
                    GGML_CPU_FP16_TO_FP32(b_ptr[l].d[0]),
                    GGML_CPU_FP16_TO_FP32(b_ptr[l].d[1]),
                    GGML_CPU_FP16_TO_FP32(b_ptr[l].d[2]),
                    GGML_CPU_FP16_TO_FP32(b_ptr[l].d[3]),
                };

                for (int k = 0; k < qk / blocklen; ++k) {
                    const block_q8_0x4 * GGML_RESTRICT a_blk = a_ptr + 4 * l + k / (QK8_0 / blocklen);
                    const float a_d[4] = {
                        GGML_CPU_FP16_TO_FP32(a_blk->d[0]),
                        GGML_CPU_FP16_TO_FP32(a_blk->d[1]),
                        GGML_CPU_FP16_TO_FP32(a_blk->d[2]),
                        GGML_CPU_FP16_TO_FP32(a_blk->d[3]),
                    };
                    const uint8_t bits0 = b_ptr[l].qs[k * ncols_interleaved + 0];
                    const uint8_t bits1 = b_ptr[l].qs[k * ncols_interleaved + 1];
                    const uint8_t bits2 = b_ptr[l].qs[k * ncols_interleaved + 2];
                    const uint8_t bits3 = b_ptr[l].qs[k * ncols_interleaved + 3];
                    const int q_offset = (k % (QK8_0 / blocklen)) * 4 * blocklen;

                    for (int p = 0; p < blocklen; ++p) {
                        const int8_t q_row[4] = {
                            a_blk->qs[q_offset + 0 * blocklen + p],
                            a_blk->qs[q_offset + 1 * blocklen + p],
                            a_blk->qs[q_offset + 2 * blocklen + p],
                            a_blk->qs[q_offset + 3 * blocklen + p],
                        };
                        const int sign[4] = {
                            (bits0 & (1u << p)) ? 1 : -1,
                            (bits1 & (1u << p)) ? 1 : -1,
                            (bits2 & (1u << p)) ? 1 : -1,
                            (bits3 & (1u << p)) ? 1 : -1,
                        };

                        for (int m = 0; m < 4; ++m) {
                            const float row_scale = a_d[m];
                            sumf[m][0] += sign[0] * q_row[m] * d0[0] * row_scale;
                            sumf[m][1] += sign[1] * q_row[m] * d0[1] * row_scale;
                            sumf[m][2] += sign[2] * q_row[m] * d0[2] * row_scale;
                            sumf[m][3] += sign[3] * q_row[m] * d0[3] * row_scale;
                        }
                    }
                }
            }

            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
                }
            }
        }
    }
}

// Only enable these for RISC-V.
#if defined __riscv_zvfh
void ggml_gemm_q4_0_16x1_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 16;
    const int blocklen = 1;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[4][16];
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q4_0x16 * b_ptr = (const block_q4_0x16 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] << 4);
                                const int v1 = (int8_t) (b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0xF0);
                                sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                         (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + qk / 2 * 4])) >> 4;
                            }
                            sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++)
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
            }
        }
    }
}

void ggml_gemm_q4_K_16x1_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK_K;
    const int nb = n / qk;
    const int ncols_interleaved = 16;
    const int blocklen = 1;

    assert (n % qk == 0);
    assert (nr % 4 == 0);
    assert (nc % ncols_interleaved == 0);

    UNUSED(s);
    UNUSED(bs);
    UNUSED(vx);
    UNUSED(vy);
    UNUSED(nr);
    UNUSED(nc);
    UNUSED(nb);
    UNUSED(ncols_interleaved);
    UNUSED(blocklen);

    float sumf[4][16];
    float sum_minf[4][16];
    uint8_t scales[128];
    uint8_t mins[128];
    int sumi1;
    int sumi2;
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_Kx4 * a_ptr = (const block_q8_Kx4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q4_Kx16 * b_ptr = (const block_q4_Kx16 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0;
                    sum_minf[m][j] = 0.0;
                }
            }
            for (int l = 0; l < nb; l++) {
                for (int i = 0; i < 128; i++) {
                    scales[i] = b_ptr[l].scales[i] & 0x0F;
                    mins[i] = b_ptr[l].scales[i] >> 4;
                }
                for (int i = 0; i < 64; i++) {
                    scales[i] |= (b_ptr[l].scales[128 + i] & 0x03) << 4;
                    mins[i] |= (b_ptr[l].scales[128 + i] & 0x0C) << 2;
                    scales[i + 64] |= (b_ptr[l].scales[128 + i] & 0x30);
                    mins[i + 64] |= (b_ptr[l].scales[128 + i] & 0xC0) >> 2;
                }

                for (int sb = 0; sb < 8; sb++) {
                    uint8_t *min = &mins[sb * 16];
                    for(int m = 0; m < 4; m++) {
                        const int16_t bsums = a_ptr[l].bsums[sb * 8 + m] + a_ptr[l].bsums[sb * 8 + m + 4];
                        for(int j = 0; j < ncols_interleaved; j++) {
                            sum_minf[m][j] += min[j] * bsums * GGML_CPU_FP16_TO_FP32(b_ptr[l].dmin[j]) * a_ptr[l].d[m];
                        }
                    }
                }

                for (int sb = 0; sb < 8; sb += 2) {
                    uint8_t *scales_0 = &scales[sb * 16];
                    uint8_t *scales_1 = &scales[(sb + 1) * 16];

                    for (int i = 0; i < QK4_0; i++) {
                        for (int m = 0; m < 4; m++) {
                            for (int j = 0; j < ncols_interleaved; j++) {
                                sumi1 = 0;
                                sumi2 = 0;
                                sumi = 0;

                                const int v0 = (int8_t) (b_ptr[l].qs[sb * 256 + i * 16 + j] & 0xF);
                                const int v1 = (int8_t) (b_ptr[l].qs[sb * 256 + i * 16 + j] >> 4);
                                sumi1 = (v0 * a_ptr[l].qs[sb * 4 * 32 + i * 4 + m]);
                                sumi2 = (v1 * a_ptr[l].qs[sb * 4 * 32 + 32 * 4 + i * 4 + m]);
                                sumi1 = sumi1 * scales_0[j];
                                sumi2 = sumi2 * scales_1[j];
                                sumi += sumi1 + sumi2;

                                sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * a_ptr[l].d[m];
                            }
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j] - sum_minf[m][j];
                }
            }
        }
    }
}

void ggml_gemm_iq4_nl_16x1_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk = QK8_0;
    const int nb = n / qk;
    const int ncols_interleaved = 16;
    const int blocklen = 1;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][16];
    int sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_iq4_nlx16 * b_ptr = (const block_iq4_nlx16 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) sumf[m][j] = 0.0;
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / (2 * blocklen)); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] & 0x0F];
                                const int v1 = kvalues_iq4nl[b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i] >> 4];
                                sumi += ((v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i]) +
                                         (v1 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i + (qk / 2) * 4]));
                            }
                            sumf[m][j] += sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++)
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
            }
        }
    }
}

void ggml_gemm_q8_0_16x1_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    const int qk                = QK8_0;
    const int nb                = n / qk;
    const int ncols_interleaved = 16;
    const int blocklen          = 1;

    assert(n % qk == 0);
    assert(nr % 4 == 0);
    assert(nc % ncols_interleaved == 0);

    float sumf[4][16];
    int   sumi;

    for (int y = 0; y < nr / 4; y++) {
        const block_q8_0x4 * a_ptr = (const block_q8_0x4 *) vy + (y * nb);
        for (int x = 0; x < nc / ncols_interleaved; x++) {
            const block_q8_0x16 * b_ptr = (const block_q8_0x16 *) vx + (x * nb);
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    sumf[m][j] = 0.0;
                }
            }
            for (int l = 0; l < nb; l++) {
                for (int k = 0; k < (qk / blocklen); k++) {
                    for (int m = 0; m < 4; m++) {
                        for (int j = 0; j < ncols_interleaved; j++) {
                            sumi = 0;
                            for (int i = 0; i < blocklen; ++i) {
                                const int v0 = b_ptr[l].qs[k * ncols_interleaved * blocklen + j * blocklen + i];
                                sumi += v0 * a_ptr[l].qs[k * 4 * blocklen + m * blocklen + i];
                            }
                            sumf[m][j] +=
                                sumi * GGML_CPU_FP16_TO_FP32(b_ptr[l].d[j]) * GGML_CPU_FP16_TO_FP32(a_ptr[l].d[m]);
                        }
                    }
                }
            }
            for (int m = 0; m < 4; m++) {
                for (int j = 0; j < ncols_interleaved; j++) {
                    s[(y * 4 + m) * bs + x * ncols_interleaved + j] = sumf[m][j];
                }
            }
        }
    }
}


void ggml_gemm_q2_K_16x1_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
    assert(n % QK_K == 0);
    assert(nr % 4 == 0);
    assert(nc % 16 == 0);
    const int nb = n / QK_K;
    const block_q2_Kx16 * x = (const block_q2_Kx16 *)vx;
    const block_q8_Kx4  * y = (const block_q8_Kx4 *)vy;

    const int sb_perm[16] = {
        0, 4, 1, 5, 2, 6, 3, 7,
        8, 12, 9, 13, 10, 14, 11, 15
    };

    // Iterate Rows in tiles of 4
    for (int row_tile = 0; row_tile < nr; row_tile += 4) {
        // Iterate Columns in tiles of 16
        for (int col_tile = 0; col_tile < nc; col_tile += 16) {

            const block_q2_Kx16 * x_ptr = x + (col_tile / 16) * nb;
            const block_q8_Kx4  * y_ptr = y + (row_tile / 4) * nb;

            float sumf[4][16];
            memset(sumf, 0, sizeof(sumf));

            for (int k_block = 0; k_block < nb; ++k_block) {
                int32_t isum[4][16];
                int32_t summs[4][16];
                memset(isum, 0, sizeof(isum));
                memset(summs, 0, sizeof(summs));

                const uint8_t * qs_rhs = x_ptr[k_block].qs;
                const uint8_t * sc_rhs = x_ptr[k_block].scales;
                const int8_t  * qs_lhs = y_ptr[k_block].qs;
                const int16_t * bs_lhs = y_ptr[k_block].bsums;

                for (int sb = 0; sb < 16; ++sb) {
                    int scale_offset = sb_perm[sb] * 16;

                    int byte_base;
                    if (sb < 8) byte_base = (sb % 2 == 0) ? 0 : 16;
                    else        byte_base = (sb % 2 == 0) ? 32 : 48;
                    int shift = ((sb / 2) % 4) * 2;

                    for (int col = 0; col < 16; ++col) {
                        uint8_t sc_val = sc_rhs[scale_offset + col];
                        int32_t d_sb = sc_val & 0xF;
                        int32_t m_sb = sc_val >> 4;

                        // Correction Term
                        for (int r = 0; r < 4; ++r) {
                            int bsum_idx = (sb / 4) * 16 + r * 4 + (sb % 4);
                            summs[r][col] += bs_lhs[bsum_idx] * m_sb;
                        }

                        // Main Dot Product
                        for (int l = 0; l < 16; ++l) {
                            int qs_idx = (byte_base + l) * 16 + col;
                            uint8_t q2_val = (qs_rhs[qs_idx] >> shift) & 3;

                            // Calculate Q8 index for this specific k and row
                            int k = sb * 16 + l;
                            int q8_idx = (k / 4) * 16 + (k % 4);

                            for (int r = 0; r < 4; ++r) {
                                // Add r*4 to jump to the correct row within the 4x4 chunk
                                int8_t q8_val = qs_lhs[q8_idx + r * 4];
                                isum[r][col] += q8_val * q2_val * d_sb;
                            }
                        }
                    }
                }

                // Finalize K-Block
                for (int col = 0; col < 16; ++col) {
                    float d_rhs = GGML_FP16_TO_FP32(x_ptr[k_block].d[col]);
                    float dm_rhs = GGML_FP16_TO_FP32(x_ptr[k_block].dmin[col]);

                    for (int r = 0; r < 4; ++r) {
                        float d_lhs = y_ptr[k_block].d[r];
                        float d_all = d_lhs * d_rhs;
                        float d_min = d_lhs * dm_rhs;
                        sumf[r][col] += (isum[r][col] * d_all) - (summs[r][col] * d_min);
                    }
                }
            }

            for (int r = 0; r < 4; ++r) {
                for (int col = 0; col < 16; ++col) {
                    s[(row_tile + r) * bs + (col_tile + col)] = sumf[r][col];
                }
            }
        }
    }
}
#endif

} // extern "C"

static block_q8_0x4 make_block_q8_0x4(block_q8_0 * in, unsigned int blck_size_interleave) {
    block_q8_0x4 out;

    for (int i = 0; i < 4; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK8_0 * 4 / blck_size_interleave;
    for (int i = 0; i < end; ++i) {
        int src_id     = i % 4;
        int src_offset = (i / 4) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;
        memcpy(&out.qs[dst_offset], &in[src_id].qs[src_offset], blck_size_interleave);
    }
    return out;
}

static block_q1_0x4 make_block_q1_0x4(block_q1_0 * in, unsigned int blck_size_interleave) {
    block_q1_0x4 out;

    for (int i = 0; i < 4; i++) {
        out.d[i] = in[i].d;
    }

    GGML_ASSERT(blck_size_interleave == 4 || blck_size_interleave == 8);

    if (blck_size_interleave == 4) {
        for (int k = 0; k < QK1_0 / QK8_0; ++k) {
            for (int tile = 0; tile < QK8_0 / 4; ++tile) {
                uint8_t packed_lo = 0;
                uint8_t packed_hi = 0;

                const int weight_base = k * QK8_0 + tile * 4;
                for (int pos = 0; pos < 4; ++pos) {
                    const int weight_idx = weight_base + pos;
                    const int byte_idx   = weight_idx / 8;
                    const int bit_idx    = weight_idx % 8;

                    packed_lo |= ((in[0].qs[byte_idx] >> bit_idx) & 1u) << pos;
                    packed_lo |= ((in[1].qs[byte_idx] >> bit_idx) & 1u) << (4 + pos);
                    packed_hi |= ((in[2].qs[byte_idx] >> bit_idx) & 1u) << pos;
                    packed_hi |= ((in[3].qs[byte_idx] >> bit_idx) & 1u) << (4 + pos);
                }

                out.qs[k * 16 + 2 * tile + 0] = packed_lo;
                out.qs[k * 16 + 2 * tile + 1] = packed_hi;
            }
        }
        return out;
    }

    for (int byte_idx = 0; byte_idx < QK1_0 / 8; ++byte_idx) {
        out.qs[byte_idx * 4 + 0] = in[0].qs[byte_idx];
        out.qs[byte_idx * 4 + 1] = in[1].qs[byte_idx];
        out.qs[byte_idx * 4 + 2] = in[2].qs[byte_idx];
        out.qs[byte_idx * 4 + 3] = in[3].qs[byte_idx];
    }

    return out;
}

static block_q4_0x4 make_block_q4_0x4(block_q4_0 * in, int blck_size_interleave) {
    block_q4_0x4 out;

    for (int i = 0; i < 4; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK4_0 * 2 / blck_size_interleave;

    if (blck_size_interleave == 8) {
        const uint64_t xor_mask = 0x8888888888888888ULL;
        for (int i = 0; i < end; ++i) {
            int src_id = i % 4;
            int src_offset = (i / 4) * blck_size_interleave;
            int dst_offset = i * blck_size_interleave;

            uint64_t elems;
            // Using memcpy to avoid unaligned memory accesses
            memcpy(&elems, &in[src_id].qs[src_offset], sizeof(uint64_t));
            elems ^= xor_mask;
            memcpy(&out.qs[dst_offset], &elems, sizeof(uint64_t));
        }
    } else if (blck_size_interleave == 4) {
        const uint32_t xor_mask = 0x88888888;
        for (int i = 0; i < end; ++i) {
            int src_id = i % 4;
            int src_offset = (i / 4) * blck_size_interleave;
            int dst_offset = i * blck_size_interleave;

            uint32_t elems;
            memcpy(&elems, &in[src_id].qs[src_offset], sizeof(uint32_t));
            elems ^= xor_mask;
            memcpy(&out.qs[dst_offset], &elems, sizeof(uint32_t));
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

// interleave 8 block_q4_0s in blocks of blck_size_interleave
// returns an interleaved block_q4_0x8
// in the interleaved block_q4_0x8, place deltas for 8 block_q4_0 blocks
// first, then interleave quants from 8 block_q4_0s in blocks of blck_size_interleave
static block_q4_0x8 make_block_q4_0x8(block_q4_0 * in, unsigned int blck_size_interleave) {
    block_q4_0x8 out;

    for (int i = 0; i < 8; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK4_0 * 4 / blck_size_interleave;
    const uint64_t xor_mask = 0x8888888888888888ULL;

    for (int i = 0; i < end; ++i) {
        int src_id = i % 8;
        int src_offset = (i / 8) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        uint64_t elems;
        memcpy(&elems, &in[src_id].qs[src_offset], sizeof(uint64_t));
        elems ^= xor_mask;
        memcpy(&out.qs[dst_offset], &elems, sizeof(uint64_t));
    }

    return out;
}

static block_q4_0x16 make_block_q4_0x16(block_q4_0 * in, unsigned int blck_size_interleave) {
    block_q4_0x16 out;

    for (int i = 0; i < 16; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK4_0 * 8 / blck_size_interleave;

    if (blck_size_interleave == 1) {
        const uint8_t xor_mask = 0x88;
        for (int i = 0; i < end; ++i) {
            int src_id = i % 16;
            int src_offset = i / 16;
            int dst_offset = i;

            out.qs[dst_offset] = in[src_id].qs[src_offset] ^ xor_mask;
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

static block_q3_Kx4 make_block_q3_Kx4(const block_q3_K * in, unsigned int blck_size_interleave) {
    assert(blck_size_interleave == 4);
    UNUSED(blck_size_interleave);
    block_q3_Kx4 out;
    for (int col = 0; col < 4; ++col) {
        out.d[col] = in[col].d;
    }
    for (int g = 0; g < 3; ++g) {
        for (int i = 0; i < 4; ++i) {
            for (int col = 0; col < 4; ++col) {
                out.scales[g * 16 + i * 4 + col] = in[col].scales[g * 4 + i];
            }
        }
    }
    for (int c = 0; c < QK_K / 16; ++c) { // 16 chunks of 4 bytes per col
        for (int col = 0; col < 4; ++col) {
            std::memcpy(&out.qs[c * 16 + col * 4], &in[col].qs[c * 4], 4);
        }
    }
    for (int c = 0; c < QK_K / 32; ++c) { // 8 chunks of 4 bytes per col
        for (int col = 0; col < 4; ++col) {
            std::memcpy(&out.hmask[c * 16 + col * 4], &in[col].hmask[c * 4], 4);
        }
    }
    return out;
}

static int repack_q3_K_to_q3_K_4_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q3_K);
    GGML_ASSERT(interleave_block == 4);
    constexpr int nrows_interleaved = 4;

    block_q3_Kx4 * dst = (block_q3_Kx4 *) t->data;
    const block_q3_K * src = (const block_q3_K *) data;
    block_q3_K dst_tmp[4];
    const int nrow = ggml_nrows(t);
    const int nblocks = t->ne[0] / QK_K;

    GGML_ASSERT(data_size == (size_t) nrow * nblocks * sizeof(block_q3_K));

    if (t->ne[1] % nrows_interleaved != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; ++x) {
            for (int i = 0; i < nrows_interleaved; ++i) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_q3_Kx4(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;
}

static block_q4_Kx4 make_block_q4_Kx4(block_q4_K * in, unsigned int blck_size_interleave) {
    assert(blck_size_interleave == 4);
    UNUSED(blck_size_interleave);
    block_q4_Kx4 out;
    for (int m = 0; m < 4; ++m) {
        out.d[m]    = in[m].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
        out.dmin[m] = in[m].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
    }
    for (int i = 0; i < 4; ++i) {
        for (int m = 0; m < 4; ++m) {
            out.scales[     i * 4 + m] = in[m].scales[i];
            out.scales[16 + i * 4 + m] = in[m].scales[4 + i];
            out.scales[32 + i * 4 + m] = in[m].scales[8 + i];
        }
    }
    for (int sb = 0; sb < 4; ++sb) {
        for (int sub = 0; sub < 8; ++sub) {
            for (int m = 0; m < 4; ++m) {
                std::memcpy(out.qs + sb * 128 + sub * 16 + m * 4, in[m].qs + sb * 32 + sub * 4, 4);
            }
        }
    }
    return out;
}

static block_q4_Kx8 make_block_q4_Kx8(block_q4_K * in, unsigned int blck_size_interleave) {
    block_q4_Kx8 out;
    //Delta(scale) and dmin values of the eight Q4_K structures are copied onto the output interleaved structure
    for (int i = 0; i < 8; i++) {
        out.d[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
    }

    for (int i = 0; i < 8; i++) {
        out.dmin[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
    }

    const int end = QK_K * 4 / blck_size_interleave;

    // Interleave Q4_K quants by taking 8 bytes at a time
    for (int i = 0; i < end; ++i) {
        int src_id = i % 8;
        int src_offset = (i / 8) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        // buffer large enough for the max interleave block size (8 bytes)
        uint64_t elems;
        memcpy(&elems, &in[src_id].qs[src_offset], blck_size_interleave);
        memcpy(&out.qs[dst_offset], &elems, blck_size_interleave);
    }

    // The below logic is designed so as to unpack and rearrange scales and mins values in Q4_K
    // Currently the Q4_K structure has 8 scales and 8 mins packed in 12 bytes ( 6 bits for each value)
    // The output Q4_Kx8 structure has 96 bytes
    // Every 12 byte is packed such that it contains scales and mins for corresponding sub blocks from Q4_K structure
    // For eg - First 12 bytes contains 8 scales and 8 mins - each of first sub block from different Q4_K structures
    uint8_t s[8], m[8];

    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) {
            s[j] = in[j].scales[i] & 63;
            m[j] = in[j].scales[i + 4] & 63;
        }

        out.scales[i * 12]      = (s[0] & 63) + ((s[4] & 48) << 2);
        out.scales[i * 12 + 1]  = (s[1] & 63) + ((s[5] & 48) << 2);
        out.scales[i * 12 + 2]  = (s[2] & 63) + ((s[6] & 48) << 2);
        out.scales[i * 12 + 3]  = (s[3] & 63) + ((s[7] & 48) << 2);
        out.scales[i * 12 + 4]  = (m[0] & 63) + ((m[4] & 48) << 2);
        out.scales[i * 12 + 5]  = (m[1] & 63) + ((m[5] & 48) << 2);
        out.scales[i * 12 + 6]  = (m[2] & 63) + ((m[6] & 48) << 2);
        out.scales[i * 12 + 7]  = (m[3] & 63) + ((m[7] & 48) << 2);
        out.scales[i * 12 + 8]  = (s[4] & 15) + ((m[4] & 15) << 4);
        out.scales[i * 12 + 9]  = (s[5] & 15) + ((m[5] & 15) << 4);
        out.scales[i * 12 + 10] = (s[6] & 15) + ((m[6] & 15) << 4);
        out.scales[i * 12 + 11] = (s[7] & 15) + ((m[7] & 15) << 4);

    }

    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) {
            s[j] = ((in[j].scales[i] & 192) >> 2) | (in[j].scales[i+8] & 15);
            m[j] = ((in[j].scales[i + 4] & 192) >> 2) | ((in[j].scales[i+8] & 240) >> 4);
        }

        out.scales[i * 12 + 48] = (s[0] & 63) + ((s[4] & 48) << 2);
        out.scales[i * 12 + 49] = (s[1] & 63) + ((s[5] & 48) << 2);
        out.scales[i * 12 + 50] = (s[2] & 63) + ((s[6] & 48) << 2);
        out.scales[i * 12 + 51] = (s[3] & 63) + ((s[7] & 48) << 2);
        out.scales[i * 12 + 52] = (m[0] & 63) + ((m[4] & 48) << 2);
        out.scales[i * 12 + 53] = (m[1] & 63) + ((m[5] & 48) << 2);
        out.scales[i * 12 + 54] = (m[2] & 63) + ((m[6] & 48) << 2);
        out.scales[i * 12 + 55] = (m[3] & 63) + ((m[7] & 48) << 2);
        out.scales[i * 12 + 56] = (s[4] & 15) + ((m[4] & 15) << 4);
        out.scales[i * 12 + 57] = (s[5] & 15) + ((m[5] & 15) << 4);
        out.scales[i * 12 + 58] = (s[6] & 15) + ((m[6] & 15) << 4);
        out.scales[i * 12 + 59] = (s[7] & 15) + ((m[7] & 15) << 4);

    }

    return out;
}

static block_q4_Kx16 make_block_q4_Kx16(block_q4_K * in, unsigned int blck_size_interleave) {
    block_q4_Kx16 out;
    //Delta(scale) and dmin values of the 16 Q4_K structures are copied onto the output interleaved structure
    for (int i = 0; i < 16; i++) {
        out.d[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
    }

    for (int i = 0; i < 16; i++) {
        out.dmin[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
    }

    const int end = QK_K * 8 / blck_size_interleave;

    if (blck_size_interleave == 1) {
        for (int i = 0; i < end; ++i) {
            int src_id = i % 16;
            int src_offset = i / 16;
            int dst_offset = i;

            out.qs[dst_offset] = in[src_id].qs[src_offset];
        }

        // RVV repacking.
        //
        // Extract sums and mins for all 8 sub-blocks for each block of Q4_K.
        uint8_t s[128], m[128];
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 16; j++) {
                s[i * 16 + j] = in[j].scales[i] & 63;
                m[i * 16 + j] = in[j].scales[i + 4] & 63;
            }
        }
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 16; j++) {
                s[64 + i * 16 + j] = ((in[j].scales[i] & 192) >> 2) | (in[j].scales[i+8] & 15);
                m[64 + i * 16 + j] = ((in[j].scales[i + 4] & 192) >> 2) | ((in[j].scales[i+8] & 240) >> 4);
            }
        }

        for (int i = 0; i < 128; i++) {
            out.scales[i] = (s[i] & 15) | ((m[i] & 15) << 4);
        }
        for (int i = 0; i < 64; i++) {
            out.scales[128 + i] = ((s[i] & 48) >> 4) | ((m[i] & 48) >> 2) | (s[64 + i] & 48) | ((m[64 + i] & 48) << 2);
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

static block_q2_Kx8 make_block_q2_Kx8(block_q2_K * in, unsigned int blck_size_interleave) {
    block_q2_Kx8 out;

    // Delta(scale) and dmin values of the eight Q2_K structures are copied onto the output interleaved structure
    for (int i = 0; i < 8; i++) {
        out.d[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
    }

    for (int i = 0; i < 8; i++) {
        out.dmin[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
    }

    const int end = QK_K * 2 / blck_size_interleave;

    // Interleave Q2_K quants by taking 8 bytes at a time
    for (int i = 0; i < end; ++i) {
        int src_id = i % 8;
        int src_offset = (i / 8) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        uint64_t elems;
        memcpy(&elems, &in[src_id].qs[src_offset], sizeof(uint64_t));
        memcpy(&out.qs[dst_offset], &elems, sizeof(uint64_t));
    }

    // The below logic is designed so as to unpack and rearrange scales and mins values in Q2_K
    // Currently the Q2_K structure has 16 scales and 16 mins packed in 16 bytes ( 4 bits for each value)
    // The output Q2_Kx8 structure has 128 bytes for storing scales and mins
    // Every 16 byte is packed such that it contains scales and mins for corresponding sub blocks from Q2_K structure
    // For eg - First 16 bytes contains 16 scales and 16 mins - each of first and second sub blocks from different Q2_K structures

    for (int i = 0; i < 128; i++) {
        // Index for selecting which q2k super block
        int src1 = (i % 16) / 2;
        // Index for selecting scale
        int src2 = ((i / 16) * 2) + (i % 2);

        out.scales[i] = in[src1].scales[src2];
    }
    return out;
}

static block_q5_Kx8 make_block_q5_Kx8(block_q5_K * in, unsigned int blck_size_interleave) {
    block_q5_Kx8 out;
    //Delta(scale) and dmin values of the eight Q5_K structures are copied onto the output interleaved structure
    for (int i = 0; i < 8; i++) {
        out.d[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
    }

    for (int i = 0; i < 8; i++) {
        out.dmin[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
    }

    const int end = QK_K * 4 / blck_size_interleave;

    // Interleave Q5_K quants by taking blck_size_interleave bytes at a time
    for (int i = 0; i < end; ++i) {
        int src_id     = i % 8;
        int src_offset = (i / 8) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        memcpy(&out.qs[dst_offset], &in[src_id].qs[src_offset], blck_size_interleave);
    }

    // Repeat for high bits with the same chunk size, since
    // the high bits are interleaved in Q5_K and the index is
    // qh_idx = (qs_idx % 32);
    // qh_val = qh[qh_idx] >> (qs_idx / 32);
    for (int i = 0; i < end / 4; ++i) {
        int src_id     = i % 8;
        int src_offset = (i / 8) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        memcpy(&out.qh[dst_offset], &in[src_id].qh[src_offset], blck_size_interleave);
    }

    // The below logic is copied over from Q4_K
    // The point is to unpack all the scales and mins for each sub block every time we load 12 bytes.
    // Currently the Q5_K structure has 8 scales and 8 mins packed in 12 bytes ( 6 bits for each value)
    // The output Q5_Kx8 structure has 96 bytes
    // Every 12 byte is packed such that it contains scales and mins for corresponding sub blocks from Q5_K structure
    // For eg - First 12 bytes contains 8 scales and 8 mins - each of first sub block from different Q5_K structures
    uint8_t s[8], m[8];

    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) {
            s[j] = in[j].scales[i] & 63;
            m[j] = in[j].scales[i + 4] & 63;
        }

        out.scales[i * 12]      = (s[0] & 63) + ((s[4] & 48) << 2);
        out.scales[i * 12 + 1]  = (s[1] & 63) + ((s[5] & 48) << 2);
        out.scales[i * 12 + 2]  = (s[2] & 63) + ((s[6] & 48) << 2);
        out.scales[i * 12 + 3]  = (s[3] & 63) + ((s[7] & 48) << 2);
        out.scales[i * 12 + 4]  = (m[0] & 63) + ((m[4] & 48) << 2);
        out.scales[i * 12 + 5]  = (m[1] & 63) + ((m[5] & 48) << 2);
        out.scales[i * 12 + 6]  = (m[2] & 63) + ((m[6] & 48) << 2);
        out.scales[i * 12 + 7]  = (m[3] & 63) + ((m[7] & 48) << 2);
        out.scales[i * 12 + 8]  = (s[4] & 15) + ((m[4] & 15) << 4);
        out.scales[i * 12 + 9]  = (s[5] & 15) + ((m[5] & 15) << 4);
        out.scales[i * 12 + 10] = (s[6] & 15) + ((m[6] & 15) << 4);
        out.scales[i * 12 + 11] = (s[7] & 15) + ((m[7] & 15) << 4);
    }

    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) {
            s[j] = ((in[j].scales[i] & 192) >> 2) | (in[j].scales[i + 8] & 15);
            m[j] = ((in[j].scales[i + 4] & 192) >> 2) | ((in[j].scales[i + 8] & 240) >> 4);
        }

        out.scales[i * 12 + 48] = (s[0] & 63) + ((s[4] & 48) << 2);
        out.scales[i * 12 + 49] = (s[1] & 63) + ((s[5] & 48) << 2);
        out.scales[i * 12 + 50] = (s[2] & 63) + ((s[6] & 48) << 2);
        out.scales[i * 12 + 51] = (s[3] & 63) + ((s[7] & 48) << 2);
        out.scales[i * 12 + 52] = (m[0] & 63) + ((m[4] & 48) << 2);
        out.scales[i * 12 + 53] = (m[1] & 63) + ((m[5] & 48) << 2);
        out.scales[i * 12 + 54] = (m[2] & 63) + ((m[6] & 48) << 2);
        out.scales[i * 12 + 55] = (m[3] & 63) + ((m[7] & 48) << 2);
        out.scales[i * 12 + 56] = (s[4] & 15) + ((m[4] & 15) << 4);
        out.scales[i * 12 + 57] = (s[5] & 15) + ((m[5] & 15) << 4);
        out.scales[i * 12 + 58] = (s[6] & 15) + ((m[6] & 15) << 4);
        out.scales[i * 12 + 59] = (s[7] & 15) + ((m[7] & 15) << 4);
    }

    return out;
}

static block_q6_Kx4 make_block_q6_Kx4(block_q6_K * in, unsigned int blck_size_interleave) {
    assert(blck_size_interleave == 4);
    UNUSED(blck_size_interleave);
    block_q6_Kx4 out;
    constexpr int n_blocks = 4;
    for (int i = 0; i < n_blocks; i++) {
        out.d[i] = in[i].d;
    }
    const int end_ls = QK_K * 2 / 4; // 128 chunks of 4 bytes
    for (int i = 0; i < end_ls; ++i) {
        const int src_id     = i % n_blocks;
        const int src_offset = (i / n_blocks) * 4;
        const int dst_offset = i * 4;
        std::memcpy(&out.ql[dst_offset], &in[src_id].ql[src_offset], 4);
    }
    const int end_hs = end_ls / 2; // 64 chunks of 4 bytes
    for (int i = 0; i < end_hs; ++i) {
        const int src_id     = i % n_blocks;
        const int src_offset = (i / n_blocks) * 4;
        const int dst_offset = i * 4;
        std::memcpy(&out.qh[dst_offset], &in[src_id].qh[src_offset], 4);
    }
    constexpr int n_scales = QK_K / 16;
    for (int i = 0; i < n_blocks; i++) {
        for (int j = 0; j < n_scales; j++) {
            out.scales[j * n_blocks + i] = in[i].scales[j];
        }
    }
    return out;
}

static block_q6_Kx8 make_block_q6_Kx8(block_q6_K * in, unsigned int blck_size_interleave) {
    block_q6_Kx8  out;
    constexpr int n_blocks = 8;  // Kx8
    for (int i = 0; i < n_blocks; i++) {
        out.d[i] = in[i].d;
    }

    const int end_ls = QK_K * 4 / blck_size_interleave;
    // Interleave Q6_K quants by taking blck_size_interleave bytes at a time
    for (int i = 0; i < end_ls; ++i) {
        int src_id     = i % n_blocks;
        int src_offset = (i / n_blocks) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        uint64_t elem_ls;
        memcpy(&elem_ls, &in[src_id].ql[src_offset], blck_size_interleave);
        memcpy(&out.ql[dst_offset], &elem_ls, blck_size_interleave);
    }

    // Interleave high bits using same chunk size as low bits
    const int end_hs = end_ls / 2;
    for (int i = 0; i < end_hs; ++i) {
        int src_id     = i % n_blocks;
        int src_offset = (i / n_blocks) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;

        uint64_t elem_hs;
        memcpy(&elem_hs, &in[src_id].qh[src_offset], blck_size_interleave);
        memcpy(&out.qh[dst_offset], &elem_hs, blck_size_interleave);
    }

    // The below logic is designed so as to unpack and rearrange scales in Q6_K
    // The output Q6_Kx8 structure interleaves the 8 bit scales in the same fashion as the quants
    // Q6_K structure has an 8-bit scale per 16 elements -> 16 scales
    // scales: [0 bl0 0 bl1 ... 0 bl7][1 bl0 ... 1 bl7] ... [15 bl0 ... 15 bl7]  (bl = block)
    constexpr int n_scales = QK_K / 16;

    for (int i = 0; i < n_blocks; i++) {
        for (int j = 0; j < n_scales; j++) {
            out.scales[j * n_blocks + i] = in[i].scales[j];
        }
    }

    return out;
}

static block_q2_Kx16 make_block_q2_Kx16(const block_q2_K * in, unsigned int blck_size_interleave) {
    block_q2_Kx16 out;
    constexpr int N_COLS = 16;

    // 1. Copy Super-Scales (d) and Super-Mins (dmin)
    for (int i = 0; i < N_COLS; i++) {
        out.d[i]    = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d;
        out.dmin[i] = in[i].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin;
    }

    // 2. Interleave Q2_K Data
    const int bytes_per_col = 64;
    const int total_bytes = N_COLS * bytes_per_col;
    const int end = total_bytes / blck_size_interleave;

    for (int i = 0; i < end; ++i) {
        int src_col_id = i % N_COLS;
        int src_offset = (i / N_COLS) * blck_size_interleave;
        int dst_offset = i * blck_size_interleave;
        memcpy(&out.qs[dst_offset], &in[src_col_id].qs[src_offset], blck_size_interleave);
    }

    // 3. Repack Scales into the Optimized "Sequential-Parallel" Layout
    int out_idx = 0;

    // Arrays define the sub-block order for each group
    const int even_low_sbs[]  = {0, 2, 4, 6};
    const int odd_low_sbs[]   = {1, 3, 5, 7};
    const int even_high_sbs[] = {8, 10, 12, 14};
    const int odd_high_sbs[]  = {9, 11, 13, 15};

    // Pack Group 1: Even-Low
    for (int sb : even_low_sbs) {
        for (int col = 0; col < N_COLS; col++) {
            out.scales[out_idx++] = in[col].scales[sb];
        }
    }

    // Pack Group 2: Odd-Low
    for (int sb : odd_low_sbs) {
        for (int col = 0; col < N_COLS; col++) {
            out.scales[out_idx++] = in[col].scales[sb];
        }
    }

    // Pack Group 3: Even-High
    for (int sb : even_high_sbs) {
        for (int col = 0; col < N_COLS; col++) {
            out.scales[out_idx++] = in[col].scales[sb];
        }
    }

    // Pack Group 4: Odd-High
    for (int sb : odd_high_sbs) {
        for (int col = 0; col < N_COLS; col++) {
            out.scales[out_idx++] = in[col].scales[sb];
        }
    }

    return out;
}

static int repack_q4_0_to_q4_0_4_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q4_0);
    GGML_ASSERT(interleave_block == 4 || interleave_block == 8);
    constexpr int nrows_interleaved = 4;

    block_q4_0x4 * dst = (block_q4_0x4 *)t->data;
    const block_q4_0 * src = (const block_q4_0 *)data;
    block_q4_0 dst_tmp[4];
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK4_0;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q4_0));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_q4_0x4(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

static int repack_q4_K_to_q4_K_4_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q4_K);
    GGML_ASSERT(interleave_block == 4);
    constexpr int nrows_interleaved = 4;

    block_q4_Kx4 * dst = (block_q4_Kx4 *) t->data;
    const block_q4_K * src = (const block_q4_K *) data;
    block_q4_K dst_tmp[4];
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK_K;

    GGML_ASSERT(data_size == (size_t)nrow * nblocks * sizeof(block_q4_K));

    if (t->ne[1] % nrows_interleaved != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_q4_Kx4(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

static int repack_q4_K_to_q4_K_8_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q4_K);
    GGML_ASSERT(interleave_block == 8 || interleave_block == 4);
    constexpr int nrows_interleaved = 8;

    block_q4_Kx8 * dst = (block_q4_Kx8*)t->data;
    const block_q4_K * src = (const block_q4_K*) data;
    block_q4_K dst_tmp[8];
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK_K;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q4_K));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i  = 0; i < nrows_interleaved; i++ ) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_q4_Kx8(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

static int repack_q4_K_to_q4_K_16_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q4_K);
    constexpr int nrows_interleaved = 16;

    block_q4_Kx16 * dst = (block_q4_Kx16*)t->data;
    const block_q4_K * src = (const block_q4_K*) data;
    block_q4_K dst_tmp[16];
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK_K;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q4_K));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i  = 0; i < nrows_interleaved; i++ ) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_q4_Kx16(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

static int repack_q2_K_to_q2_K_8_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q2_K);
    GGML_ASSERT(interleave_block == 8);
    constexpr int nrows_interleaved = 8;

    block_q2_Kx8 * dst = (block_q2_Kx8*)t->data;
    const block_q2_K * src = (const block_q2_K*) data;
    block_q2_K dst_tmp[8];
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK_K;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q2_K));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_q2_Kx8(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

static int repack_q2_K_to_q2_K_16_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q2_K);
    constexpr int nrows_interleaved = 16;

    block_q2_Kx16 * dst = (block_q2_Kx16*)t->data;
    const block_q2_K * src = (const block_q2_K*) data;

    block_q2_K dst_tmp[nrows_interleaved];

    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK_K;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q2_K));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            // This loop gathers 16 separate blocks (one from each column)
            // that correspond to the same K-dimension chunk.
            for (int i  = 0; i < nrows_interleaved; i++ ) {
                dst_tmp[i] = src[x + i * nblocks];
            }

            *dst++ = make_block_q2_Kx16(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

static int repack_q4_0_to_q4_0_16_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q4_0);
    constexpr int nrows_interleaved = 16;

    block_q4_0x16 * dst = (block_q4_0x16*)t->data;
    const block_q4_0 * src = (const block_q4_0*) data;
    block_q4_0 dst_tmp[16];
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK4_0;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q4_0));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i  = 0; i < nrows_interleaved; i++ ) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_q4_0x16(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

static int repack_q5_K_to_q5_K_8_bl(struct ggml_tensor *       t,
                                    int                        interleave_block,
                                    const void * GGML_RESTRICT data,
                                    size_t                     data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q5_K);
    GGML_ASSERT(interleave_block == 4 || interleave_block == 8);
    constexpr int nrows_interleaved = 8;

    block_q5_Kx8 *     dst = (block_q5_Kx8 *) t->data;
    const block_q5_K * src = (const block_q5_K *) data;
    block_q5_K         dst_tmp[8];
    int                nrow    = ggml_nrows(t);
    int                nblocks = t->ne[0] / QK_K;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q5_K));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_q5_Kx8(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;
}

static int repack_q6_K_to_q6_K_4_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q6_K);
    GGML_ASSERT(interleave_block == 4);
    constexpr int nrows_interleaved = 4;

    block_q6_Kx4 * dst = (block_q6_Kx4 *)t->data;
    const block_q6_K * src = (const block_q6_K *) data;
    block_q6_K dst_tmp[4];
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK_K;

    GGML_ASSERT(data_size == (size_t)nrow * nblocks * sizeof(block_q6_K));

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        const int rem = std::min(nrows_interleaved, nrow - b);
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < rem; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            for (int i = rem; i < nrows_interleaved; i++) {
                std::memset(&dst_tmp[i], 0, sizeof(block_q6_K));
            }
            *dst++ = make_block_q6_Kx4(dst_tmp, interleave_block);
        }
        src += (size_t)rem * nblocks;
    }
    return 0;
}

static int repack_q6_K_to_q6_K_8_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q6_K);
    GGML_ASSERT(interleave_block == 4 || interleave_block == 8);
    constexpr int nrows_interleaved = 8;

    block_q6_Kx8 * dst = (block_q6_Kx8 *)t->data;
    const block_q6_K * src = (const block_q6_K *) data;
    block_q6_K dst_tmp[8];
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK_K;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q6_K));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_q6_Kx8(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;
}

static int repack_q4_0_to_q4_0_8_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q4_0);
    GGML_ASSERT(interleave_block == 8);
    constexpr int nrows_interleaved = 8;

    block_q4_0x8 * dst = (block_q4_0x8*)t->data;
    const block_q4_0 * src = (const block_q4_0*) data;
    block_q4_0 dst_tmp[8];
    int nrow = ggml_nrows(t);
    int nblocks = t->ne[0] / QK4_0;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q4_0));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i  = 0; i < nrows_interleaved; i++ ) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_q4_0x8(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

static int repack_q8_0_to_q8_0_4_bl(struct ggml_tensor *       t,
                                    int                        interleave_block,
                                    const void * GGML_RESTRICT data,
                                    size_t                     data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(interleave_block == 4 || interleave_block == 8);
    constexpr int nrows_interleaved = 4;

    block_q8_0x4 *     dst = (block_q8_0x4 *) t->data;
    const block_q8_0 * src = (const block_q8_0 *) data;
    block_q8_0         dst_tmp[4];
    int                nrow    = ggml_nrows(t);
    int                nblocks = t->ne[0] / QK8_0;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q8_0));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_q8_0x4(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;
}

static int repack_q1_0_to_q1_0_4_bl(struct ggml_tensor *       t,
                                    int                        interleave_block,
                                    const void * GGML_RESTRICT data,
                                    size_t                     data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q1_0);
    GGML_ASSERT(interleave_block == 4 || interleave_block == 8);
    constexpr int nrows_interleaved = 4;

    block_q1_0x4 *     dst = (block_q1_0x4 *) t->data;
    const block_q1_0 * src = (const block_q1_0 *) data;
    block_q1_0         dst_tmp[4];
    int                nrow    = ggml_nrows(t);
    int                nblocks = t->ne[0] / QK1_0;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q1_0));

    if (t->ne[1] % nrows_interleaved != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_q1_0x4(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;
}

static block_q8_0x16 make_block_q8_0x16(block_q8_0 * in, unsigned int blck_size_interleave) {
    block_q8_0x16 out;

    for (int i = 0; i < 16; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK8_0 * 16 / blck_size_interleave;

    if (blck_size_interleave == 1) {
        for (int i = 0; i < end; ++i) {
            int src_id     = i % 16;
            int src_offset = i / 16;
            int dst_offset = i;
            out.qs[dst_offset] = in[src_id].qs[src_offset];
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

static int repack_q8_0_to_q8_0_16_bl(struct ggml_tensor *       t,
                                    int                        interleave_block,
                                    const void * GGML_RESTRICT data,
                                    size_t                     data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_Q8_0);
    constexpr int nrows_interleaved = 16;

    block_q8_0x16 *     dst = (block_q8_0x16 *) t->data;
    const block_q8_0 * src = (const block_q8_0 *) data;
    block_q8_0         dst_tmp[16];
    int                nrow    = ggml_nrows(t);
    int                nblocks = t->ne[0] / QK8_0;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_q8_0));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_q8_0x16(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;
}

static block_iq4_nlx4 make_block_iq4_nlx4(block_iq4_nl * in, unsigned int blck_size_interleave) {
    block_iq4_nlx4 out;

    for (int i = 0; i < 4; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK4_NL * 2 / blck_size_interleave;

    // TODO: this branch seems wrong
    //if (blck_size_interleave == 8) {
    //    for (int i = 0; i < end; ++i) {
    //        int src_id = i % 4;
    //        int src_offset = (i / 4) * blck_size_interleave;
    //        int dst_offset = i * blck_size_interleave;

    //        // Using memcpy to avoid unaligned memory accesses
    //        memcpy(&out.qs[dst_offset], &in[src_id].qs[src_offset], sizeof(uint64_t));
    //    }
    //} else
    if (blck_size_interleave == 4) {
        for (int i = 0; i < end; ++i) {
            int src_id = i % 4;
            int src_offset = (i / 4) * blck_size_interleave;
            int dst_offset = i * blck_size_interleave;

            memcpy(&out.qs[dst_offset], &in[src_id].qs[src_offset], sizeof(uint32_t));
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

static int repack_iq4_nl_to_iq4_nl_4_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_IQ4_NL);
    GGML_ASSERT(interleave_block == 4);

    const block_iq4_nl   * src = (const block_iq4_nl   *)data;
          block_iq4_nlx4 * dst = (      block_iq4_nlx4 *)t->data;

    block_iq4_nl dst_tmp[4];

    int nrow = ggml_nrows(t);
    int nrows_interleaved = 4;
    int nblocks = t->ne[0] / QK4_NL;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_iq4_nl));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_iq4_nlx4(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

static block_iq4_nlx8 make_block_iq4_nlx8(block_iq4_nl * in, unsigned int blck_size_interleave) {
    block_iq4_nlx8 out;

    for (int i = 0; i < 8; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK4_NL * 4 / blck_size_interleave;

    if (blck_size_interleave == 8) {
        for (int i = 0; i < end; ++i) {
            int src_id = i % 8;
            int src_offset = (i / 8) * blck_size_interleave;
            int dst_offset = i * blck_size_interleave;

            memcpy(&out.qs[dst_offset], &in[src_id].qs[src_offset], sizeof(uint64_t));
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

static int repack_iq4_nl_to_iq4_nl_8_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_IQ4_NL);
    GGML_ASSERT(interleave_block == 8);

    const block_iq4_nl   * src = (const block_iq4_nl   *)data;
          block_iq4_nlx8 * dst = (      block_iq4_nlx8 *)t->data;

    block_iq4_nl dst_tmp[8];

    int nrow = ggml_nrows(t);
    int nrows_interleaved = 8;
    int nblocks = t->ne[0] / QK4_NL;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_iq4_nl));

    if (t->ne[1] % nrows_interleaved != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_iq4_nlx8(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

static block_iq4_nlx16 make_block_iq4_nlx16(block_iq4_nl * in, unsigned int blck_size_interleave) {
    block_iq4_nlx16 out;

    for (int i = 0; i < 16; i++) {
        out.d[i] = in[i].d;
    }

    const int end = QK4_NL * 8 / blck_size_interleave;

    if (blck_size_interleave == 1) {
        for (int i = 0; i < end; ++i) {
            int src_id = i % 16;
            int src_offset = i / 16;
            int dst_offset = i;

            out.qs[dst_offset] = in[src_id].qs[src_offset];
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

static int repack_iq4_nl_to_iq4_nl_16_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_IQ4_NL);
    GGML_ASSERT(interleave_block == 1);

    const block_iq4_nl    * src = (const block_iq4_nl   *)data;
          block_iq4_nlx16 * dst = (      block_iq4_nlx16 *)t->data;

    block_iq4_nl dst_tmp[16];

    int nrow = ggml_nrows(t);
    int nrows_interleaved = 16;
    int nblocks = t->ne[0] / QK4_NL;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_iq4_nl));

    if (t->ne[1] % nrows_interleaved != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_iq4_nlx16(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

static block_mxfp4x4 make_block_mxfp4x4(block_mxfp4 * in, unsigned int blck_size_interleave) {
    block_mxfp4x4 out;

    for (int i = 0; i < 4; i++) {
        out.e[i] = in[i].e;
    }

    const int end = QK_MXFP4 * 2 / blck_size_interleave;

    if (blck_size_interleave == 4) {
        for (int i = 0; i < end; ++i) {
            int src_id = i % 4;
            int src_offset = (i / 4) * blck_size_interleave;
            int dst_offset = i * blck_size_interleave;

            memcpy(&out.qs[dst_offset], &in[src_id].qs[src_offset], sizeof(uint32_t));
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

static int repack_mxfp4_to_mxfp4_4_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_MXFP4);
    GGML_ASSERT(interleave_block == 4);

    const block_mxfp4   * src = (const block_mxfp4   *)data;
          block_mxfp4x4 * dst = (      block_mxfp4x4 *)t->data;

    block_mxfp4 dst_tmp[4];

    int nrow = ggml_nrows(t);
    int nrows_interleaved = 4;
    int nblocks = t->ne[0] / QK_MXFP4;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_mxfp4));

    if (t->ne[1] % nrows_interleaved != 0 || t->ne[0] % 8 != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_mxfp4x4(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

static block_mxfp4x8 make_block_mxfp4x8(block_mxfp4 * in, unsigned int blck_size_interleave) {
    block_mxfp4x8 out;

    for (int i = 0; i < 8; i++) {
        out.e[i] = in[i].e;
    }

    const int end = QK_MXFP4 * 4 / blck_size_interleave;

    if (blck_size_interleave == 8) {
        for (int i = 0; i < end; ++i) {
            int src_id = i % 8;
            int src_offset = (i / 8) * blck_size_interleave;
            int dst_offset = i * blck_size_interleave;

            memcpy(&out.qs[dst_offset], &in[src_id].qs[src_offset], sizeof(uint64_t));
        }
    } else {
        GGML_ASSERT(false);
    }

    return out;
}

static int repack_mxfp4_to_mxfp4_8_bl(struct ggml_tensor * t, int interleave_block, const void * GGML_RESTRICT data, size_t data_size) {
    GGML_ASSERT(t->type == GGML_TYPE_MXFP4);
    GGML_ASSERT(interleave_block == 8);

    const block_mxfp4   * src = (const block_mxfp4   *)data;
          block_mxfp4x8 * dst = (      block_mxfp4x8 *)t->data;

    block_mxfp4 dst_tmp[8];

    int nrow = ggml_nrows(t);
    int nrows_interleaved = 8;
    int nblocks = t->ne[0] / QK_MXFP4;

    GGML_ASSERT(data_size == nrow * nblocks * sizeof(block_mxfp4));

    if (t->ne[1] % nrows_interleaved != 0) {
        return -1;
    }

    for (int b = 0; b < nrow; b += nrows_interleaved) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < nrows_interleaved; i++) {
                dst_tmp[i] = src[x + i * nblocks];
            }
            *dst++ = make_block_mxfp4x8(dst_tmp, interleave_block);
        }
        src += nrows_interleaved * nblocks;
    }
    return 0;

    GGML_UNUSED(data_size);
}

namespace ggml::cpu::repack {
// repack
template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS>
int repack(struct ggml_tensor *, const void *, size_t);

// TODO: generalise.
template <> int repack<block_q1_0, 4, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q1_0_to_q1_0_4_bl(t, 4, data, data_size);
}

template <> int repack<block_q1_0, 8, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q1_0_to_q1_0_4_bl(t, 8, data, data_size);
}

template <> int repack<block_q4_0, 4, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q4_0_to_q4_0_4_bl(t, 4, data, data_size);
}

template <> int repack<block_q4_0, 8, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q4_0_to_q4_0_4_bl(t, 8, data, data_size);
}

template <> int repack<block_q4_0, 8, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q4_0_to_q4_0_8_bl(t, 8, data, data_size);
}

template <> int repack<block_q3_K, 4, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q3_K_to_q3_K_4_bl(t, 4, data, data_size);
}

template <> int repack<block_q4_K, 4, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q4_K_to_q4_K_4_bl(t, 4, data, data_size);
}

template <> int repack<block_q4_K, 8, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q4_K_to_q4_K_8_bl(t, 8, data, data_size);
}

template <> int repack<block_q4_K, 4, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q4_K_to_q4_K_8_bl(t, 4, data, data_size);
}

template <> int repack<block_q2_K, 8, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q2_K_to_q2_K_8_bl(t, 8, data, data_size);
}

template <> int repack<block_q5_K, 4, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q5_K_to_q5_K_8_bl(t, 4, data, data_size);
}

template <> int repack<block_q5_K, 8, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q5_K_to_q5_K_8_bl(t, 8, data, data_size);
}

template <> int repack<block_q6_K, 4, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q6_K_to_q6_K_4_bl(t, 4, data, data_size);
}

template <> int repack<block_q6_K, 4, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q6_K_to_q6_K_8_bl(t, 4, data, data_size);
}

template <> int repack<block_q6_K, 8, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q6_K_to_q6_K_8_bl(t, 8, data, data_size);
}

template <> int repack<block_iq4_nl, 4, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_iq4_nl_to_iq4_nl_4_bl(t, 4, data, data_size);
}

// TODO: needs to be revisited
//template <> int repack<block_iq4_nl, 8, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
//    return repack_iq4_nl_to_iq4_nl_4_bl(t, 8, data, data_size);
//}

template <> int repack<block_iq4_nl, 8, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_iq4_nl_to_iq4_nl_8_bl(t, 8, data, data_size);
}

template <> int repack<block_mxfp4, 4, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_mxfp4_to_mxfp4_4_bl(t, 4, data, data_size);
}

template <> int repack<block_mxfp4, 8, 8>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_mxfp4_to_mxfp4_8_bl(t, 8, data, data_size);
}

template <> int repack<block_q8_0, 4, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q8_0_to_q8_0_4_bl(t, 4, data, data_size);
}

template <> int repack<block_q8_0, 8, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q8_0_to_q8_0_4_bl(t, 8, data, data_size);
}

template <> int repack<block_q2_0, 4, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    const int64_t nrow = ggml_nrows(t);
    const int64_t nb   = t->ne[0] / QK2_0;
    if (data_size != (size_t) nrow * nb * sizeof(block_q2_0) || nrow % 4 != 0) return -1;
    const block_q2_0 * src = (const block_q2_0 *) data;
    block_q2_0x4 * dst = (block_q2_0x4 *) t->data;
    for (int64_t r = 0; r < nrow; r += 4) {
        for (int64_t l = 0; l < nb; ++l) wukong_pack_q2_0x4(src + r * nb + l, nb, dst++);
    }
    return 0;
}

template <> int repack<block_pq2_0, 4, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    const int64_t nrow = ggml_nrows(t);
    const int64_t nb   = t->ne[0] / QK_PQ2_0;
    if (data_size != (size_t) nrow * nb * sizeof(block_pq2_0) || nrow % 4 != 0) return -1;
    const block_pq2_0 * src = (const block_pq2_0 *) data;
    block_pq2_0x4 * dst = (block_pq2_0x4 *) t->data;
    for (int64_t r = 0; r < nrow; r += 4) {
        for (int64_t l = 0; l < nb; ++l) wukong_pack_pq2_0x4(src + r * nb + l, nb, dst++);
    }
    return 0;
}

template <> int repack<block_tq2_0, 4, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    const int64_t nrow = ggml_nrows(t);
    const int64_t nb   = t->ne[0] / QK_K;
    if (data_size != (size_t) nrow * nb * sizeof(block_tq2_0) || nrow % 4 != 0) return -1;
    const block_tq2_0 * src = (const block_tq2_0 *) data;
    block_tq2_0x4 * dst = (block_tq2_0x4 *) t->data;
    for (int64_t r = 0; r < nrow; r += 4) {
        for (int64_t l = 0; l < nb; ++l) wukong_pack_tq2_0x4(src + r * nb + l, nb, dst++);
    }
    return 0;
}

template <> int repack<block_ptq1_0, 4, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    const int64_t nrow = ggml_nrows(t);
    const int64_t nb   = t->ne[0] / QK_PTQ1_0;
    if (data_size != (size_t) nrow * nb * sizeof(block_ptq1_0) || nrow % 4 != 0) return -1;
    const block_ptq1_0 * src = (const block_ptq1_0 *) data;
    block_ptq1_0x4 * dst = (block_ptq1_0x4 *) t->data;
    for (int64_t r = 0; r < nrow; r += 4) {
        for (int64_t l = 0; l < nb; ++l) wukong_pack_ptq1_0x4(src + r * nb + l, nb, dst++);
    }
    return 0;
}

template <> int repack<block_tq1_0, 4, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    const int64_t nrow = ggml_nrows(t);
    const int64_t nb   = t->ne[0] / QK_K;
    if (data_size != (size_t) nrow * nb * sizeof(block_tq1_0) || nrow % 4 != 0) return -1;
    const block_tq1_0 * src = (const block_tq1_0 *) data;
    block_tq1_0x4 * dst = (block_tq1_0x4 *) t->data;
    for (int64_t r = 0; r < nrow; r += 4) {
        for (int64_t l = 0; l < nb; ++l) wukong_pack_tq1_0x4(src + r * nb + l, nb, dst++);
    }
    return 0;
}

template <> int repack<block_q2_0, 8, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    const int64_t nrow = ggml_nrows(t);
    const int64_t nb   = t->ne[0] / QK2_0;
    if (data_size != (size_t) nrow * nb * sizeof(block_q2_0) || nrow % 4 != 0) return -1;
    const block_q2_0 * src = (const block_q2_0 *) data;
    block_q2_0x8 * dst = (block_q2_0x8 *) t->data;
    for (int64_t r = 0; r < nrow; r += 4) {
        for (int64_t l = 0; l < nb; ++l) wukong_pack_q2_0x8(src + r * nb + l, nb, dst++);
    }
    return 0;
}

template <> int repack<block_pq2_0, 8, 4>(struct ggml_tensor * t, const void * data, size_t data_size) {
    const int64_t nrow = ggml_nrows(t);
    const int64_t nb   = t->ne[0] / QK_PQ2_0;
    if (data_size != (size_t) nrow * nb * sizeof(block_pq2_0) || nrow % 4 != 0) return -1;
    const block_pq2_0 * src = (const block_pq2_0 *) data;
    block_pq2_0x8 * dst = (block_pq2_0x8 *) t->data;
    for (int64_t r = 0; r < nrow; r += 4) {
        for (int64_t l = 0; l < nb; ++l) wukong_pack_pq2_0x8(src + r * nb + l, nb, dst++);
    }
    return 0;
}

#if defined __riscv_zvfh
template <> int repack<block_q4_0, 1, 16>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q4_0_to_q4_0_16_bl(t, 1, data, data_size);
}

template <> int repack<block_q4_K, 1, 16>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q4_K_to_q4_K_16_bl(t, 1, data, data_size);
}

template <> int repack<block_iq4_nl, 1, 16>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_iq4_nl_to_iq4_nl_16_bl(t, 1, data, data_size);
}

template <> int repack<block_q8_0, 1, 16>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q8_0_to_q8_0_16_bl(t, 1, data, data_size);
}

template <> int repack<block_q2_K, 1, 16>(struct ggml_tensor * t, const void * data, size_t data_size) {
    return repack_q2_K_to_q2_K_16_bl(t, 1, data, data_size);
}
#endif

// gemv
template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS, ggml_type PARAM_TYPE>
void gemv(int, float *, size_t, const void *, const void *, int, int);

template <> void gemv<block_q1_0, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q1_0_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q1_0, 8, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q1_0_4x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q4_0, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q4_0_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q4_0, 8, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q4_0_4x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q4_0, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q4_0_8x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <>
void gemv<block_q2_K, 8, 8, GGML_TYPE_Q8_K>(int          n,
                                            float *      s,
                                            size_t       bs,
                                            const void * vx,
                                            const void * vy,
                                            int          nr,
                                            int          nc) {
    ggml_gemv_q2_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q3_K, 4, 4, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q3_K_4x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q4_K, 4, 4, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
#if defined(GGML_WUKONG_BDVER2_ASM)
    if (ggml_wukong_cpu_q8_0_bdver2_asm_enabled()) {
        ggml_gemv_q4_K_4x4_bdver2_asm(n, s, bs, vx, vy, nr, nc);
        return;
    }
#endif
    ggml_gemv_q4_K_4x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q4_K, 4, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q4_K_8x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q4_K, 8, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q4_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q5_K, 4, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q5_K_8x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q5_K, 8, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q5_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q6_K, 4, 4, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q6_K_4x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q6_K, 4, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q6_K_8x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q6_K, 8, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q6_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_iq4_nl, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_iq4_nl_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_iq4_nl, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_iq4_nl_8x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_mxfp4, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_mxfp4_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_mxfp4, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_mxfp4_8x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q8_0, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
#if defined(GGML_WUKONG_BDVER2_ASM)
    if (ggml_wukong_cpu_q8_0_bdver2_asm_enabled()) {
        ggml_gemv_q8_0_4x4_bdver2_asm(n, s, bs, vx, vy, nr, nc);
        return;
    }
#endif
#if defined(GGML_WUKONG_ASM)
    if (ggml_wukong_cpu_q8_0_asm_variant() == 4) {
        ggml_gemv_q8_0_4x4_asm(n, s, bs, vx, vy, nr, nc);
        return;
    }
#endif
    ggml_gemv_q8_0_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q8_0, 8, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
#if defined(GGML_WUKONG_ASM)
    if (ggml_wukong_cpu_q8_0_asm_variant() == 8) {
        ggml_gemv_q8_0_4x8_asm(n, s, bs, vx, vy, nr, nc);
        return;
    }
#endif
    ggml_gemv_q8_0_4x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q2_0, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q2_0_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_pq2_0, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_pq2_0_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_tq2_0, 4, 4, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_tq2_0_4x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_ptq1_0, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_ptq1_0_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_tq1_0, 4, 4, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_tq1_0_4x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q2_0, 8, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q2_0_4x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_pq2_0, 8, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_pq2_0_4x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

#if defined __riscv_zvfh
template <> void gemv<block_q4_0, 1, 16, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q4_0_16x1_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q4_K, 1, 16, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q4_K_16x1_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_iq4_nl, 1, 16, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_iq4_nl_16x1_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q8_0, 1, 16, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q8_0_16x1_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemv<block_q2_K, 1, 16, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemv_q2_K_16x1_q8_K(n, s, bs, vx, vy, nr, nc);
}
#endif

// gemm
template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS, ggml_type PARAM_TYPE>
void gemm(int, float *, size_t, const void *, const void *, int, int);

template <> void gemm<block_q1_0, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q1_0_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q1_0, 8, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q1_0_4x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q4_0, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q4_0_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q4_0, 8, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q4_0_4x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <>
void gemm<block_q4_0, 8, 8, GGML_TYPE_Q8_0>(int          n,
                                            float *      s,
                                            size_t       bs,
                                            const void * vx,
                                            const void * vy,
                                            int          nr,
                                            int          nc) {
    ggml_gemm_q4_0_8x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q2_K, 8, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q2_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q3_K, 4, 4, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q3_K_4x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q4_K, 4, 4, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q4_K_4x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q4_K, 4, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q4_K_8x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q4_K, 8, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q4_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q5_K, 4, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q5_K_8x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q5_K, 8, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q5_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q6_K, 4, 4, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q6_K_4x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q6_K, 4, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q6_K_8x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q6_K, 8, 8, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q6_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_iq4_nl, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_iq4_nl_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_iq4_nl, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_iq4_nl_8x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_mxfp4, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_mxfp4_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_mxfp4, 8, 8, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_mxfp4_8x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q8_0, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
#if defined(GGML_WUKONG_BDVER2_ASM)
    if (ggml_wukong_cpu_q8_0_bdver2_asm_enabled()) {
        ggml_gemm_q8_0_4x4_bdver2_asm(n, s, bs, vx, vy, nr, nc);
        return;
    }
#endif
    ggml_gemm_q8_0_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q8_0, 8, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q8_0_4x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q2_0, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q2_0_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_pq2_0, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_pq2_0_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_tq2_0, 4, 4, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_tq2_0_4x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_ptq1_0, 4, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_ptq1_0_4x4_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_tq1_0, 4, 4, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_tq1_0_4x4_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q2_0, 8, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q2_0_4x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_pq2_0, 8, 4, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_pq2_0_4x8_q8_0(n, s, bs, vx, vy, nr, nc);
}

#if defined __riscv_zvfh
template <> void gemm<block_q4_0, 1, 16, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q4_0_16x1_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q4_K, 1, 16, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q4_K_16x1_q8_K(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_iq4_nl, 1, 16, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_iq4_nl_16x1_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q8_0, 1, 16, GGML_TYPE_Q8_0>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q8_0_16x1_q8_0(n, s, bs, vx, vy, nr, nc);
}

template <> void gemm<block_q2_K, 1, 16, GGML_TYPE_Q8_K>(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    ggml_gemm_q2_K_16x1_q8_K(n, s, bs, vx, vy, nr, nc);
}
#endif

static void wukong_vlut_try_register_sidecar(const struct ggml_tensor * t, const void * data, size_t data_size);
static bool wukong_vlut_try_work_size(const struct ggml_tensor * op, size_t & size, int64_t st_panels, bool x16_avail);
static bool wukong_vlut_try_mul_mat(struct ggml_compute_params * params, struct ggml_tensor * op, int64_t st_panels, bool is_x16_c27, bool is_x16_c14, bool is_x16_c16);

class tensor_traits_base : public ggml::cpu::tensor_traits {
  public:
    virtual int repack(struct ggml_tensor * t, const void * data, size_t data_size) = 0;
    virtual int64_t nb_cols() const = 0;
    virtual int64_t super_tile_rows() const { return 1; }
    virtual size_t repacked_row_bytes(const struct ggml_tensor * t) const {
        return ggml_row_size(t->type, t->ne[0]);
    }
    virtual bool supports_get_rows() const { return false; }
    // Reconstruct canonical GGUF bytes for get_tensor/copy/serialization.
    // Return false when this layout has no canonical inverse (fail closed).
    virtual bool to_native(const struct ggml_tensor * t, void * data, size_t data_size) const = 0;
};

template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS, ggml_type PARAM_TYPE, int64_t ST_PANELS = 1> class tensor_traits : public tensor_traits_base {
    static constexpr int64_t ST_ROWS = ST_PANELS > 1 ? ST_PANELS * NB_COLS : NB_COLS;

    int64_t nb_cols() const override {
        return NB_COLS;
    }
    int64_t super_tile_rows() const override {
        return ST_PANELS > 1 ? ST_ROWS : 1;
    }
    bool supports_get_rows() const override {
        return std::is_same<BLOC_TYPE, block_q6_K>::value && INTER_SIZE == 4 && NB_COLS == 4;
    }

    bool work_size(int /* n_threads */, const struct ggml_tensor * op, size_t & size) override {
        // not realy a GGML_TYPE_Q8_0 but same size.
        switch (op->op) {
            case GGML_OP_MUL_MAT:
                {
                    size = ggml_row_size(PARAM_TYPE, ggml_nelements(op->src[1]));
                    if constexpr (std::is_same<BLOC_TYPE, block_pq2_0>::value || std::is_same<BLOC_TYPE, block_q2_0>::value) {
                        wukong_vlut_try_work_size(op, size, ST_PANELS, false);
                    }
                    return true;
                }
            case GGML_OP_MUL_MAT_ID:
                {
                    size = ggml_row_size(PARAM_TYPE, ggml_nelements(op->src[1]));
                    size = GGML_PAD(size, sizeof(int64_t)); // + padding for next block.

                    const int64_t ne02 = op->src[0]->ne[2]; // n_as, n_expert
                    const int64_t ne12 = op->src[1]->ne[2]; // n_tokens

                    const size_t sizeof_mmid_row_mapping = sizeof(int64_t);

                    size += sizeof_mmid_row_mapping*ne02*(ne12 + 1);

                    return true;
                }
            case GGML_OP_GET_ROWS:
                {
                    if constexpr (std::is_same<BLOC_TYPE, block_q6_K>::value && INTER_SIZE == 4 && NB_COLS == 4) {
                        size = 0;
                        return true;
                    }
                    break;
                }
            default:
                // GGML_ABORT("fatal error");
                break;
        }
        return false;
    }

    void forward_get_rows_q6k_4x4(ggml_compute_params * params, ggml_tensor * op) {
        if constexpr (std::is_same<BLOC_TYPE, block_q6_K>::value && INTER_SIZE == 4 && NB_COLS == 4) {
            const ggml_tensor * src0 = op->src[0];
            const ggml_tensor * src1 = op->src[1];
            ggml_tensor *       dst  = op;

            GGML_TENSOR_BINARY_OP_LOCALS

            const int64_t nc = ne00;
            const int64_t nr = ggml_nelements(src1);
            const int64_t nblocks = nc / QK_K;
            ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float;

            const int ith = params->ith;
            const int nth = params->nth;
            const int64_t dr  = (nr + nth - 1) / nth;
            const int64_t ir0 = dr * ith;
            const int64_t ir1 = MIN(ir0 + dr, nr);

            std::vector<block_q6_K> row_blocks((size_t) nblocks);
            std::vector<float> tmp(dst->type == GGML_TYPE_F32 ? 0 : (size_t) nc);

            for (int64_t i = ir0; i < ir1; ++i) {
                const int64_t i12 = i / (ne11 * ne10);
                const int64_t i11 = (i - i12 * ne11 * ne10) / ne10;
                const int64_t i10 = (i - i12 * ne11 * ne10 - i11 * ne10);
                const int64_t row_idx = *(const int32_t *) ((const char *) src1->data + i10 * nb10 + i11 * nb11 + i12 * nb12);
                GGML_ASSERT(row_idx >= 0 && row_idx < ne01);

                const int64_t g   = row_idx / 4;
                const int     col = (int) (row_idx % 4);
                const block_q6_Kx4 * base_q6 = (const block_q6_Kx4 *) ((const char *) src0->data + i11 * nb02 + i12 * nb03);
                const int64_t full_st_rows = (ST_PANELS == 8) ? (ne01 / ST_ROWS) * ST_ROWS : 0;
                const bool in_st = (ST_PANELS == 8) && (row_idx < full_st_rows);
                const int64_t st = g / 8;
                const int64_t pi = g % 8;
                const block_q6_Kx4 * packed = in_st ? (base_q6 + st * nblocks * 8) : (base_q6 + g * nblocks);

                for (int64_t l = 0; l < nblocks; ++l) {
                    const block_q6_Kx4 & s = in_st ? packed[l * 8 + pi] : packed[l];
                    block_q6_K & d = row_blocks[l];
                    d.d = s.d[col];
                    for (int sb = 0; sb < 16; ++sb) {
                        d.scales[sb] = s.scales[sb * 4 + col];
                    }
                    for (int c = 0; c < 32; ++c) {
                        std::memcpy(&d.ql[c * 4], &s.ql[(c * 4 + col) * 4], 4);
                    }
                    for (int c = 0; c < 16; ++c) {
                        std::memcpy(&d.qh[c * 4], &s.qh[(c * 4 + col) * 4], 4);
                    }
                }

                void * dst_row = (char *) dst->data + i10 * nb1 + i11 * nb2 + i12 * nb3;
                if (dst->type == GGML_TYPE_F32) {
                    dequantize_row_q(row_blocks.data(), (float *) dst_row, nc);
                } else {
                    dequantize_row_q(row_blocks.data(), tmp.data(), nc);
                    if (dst->type == GGML_TYPE_F16) {
                        ggml_cpu_fp32_to_fp16(tmp.data(), (ggml_fp16_t *) dst_row, nc);
                    } else {
                        ggml_cpu_fp32_to_bf16(tmp.data(), (ggml_bf16_t *) dst_row, nc);
                    }
                }
            }
        } else {
            UNUSED(params);
            UNUSED(op);
        }
    }

    bool compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op) override {
        switch (op->op) {
            case GGML_OP_MUL_MAT:
                if constexpr (std::is_same<BLOC_TYPE, block_pq2_0>::value || std::is_same<BLOC_TYPE, block_q2_0>::value) {
                    if (wukong_vlut_try_mul_mat(params, op, ST_PANELS, false, false, false)) {
                        return true;
                    }
                }
                forward_mul_mat(params, op);
                return true;
            case GGML_OP_MUL_MAT_ID:
                forward_mul_mat_id(params, op);
                return true;
            case GGML_OP_GET_ROWS:
                if constexpr (std::is_same<BLOC_TYPE, block_q6_K>::value && INTER_SIZE == 4 && NB_COLS == 4) {
                    forward_get_rows_q6k_4x4(params, op);
                    return true;
                }
                break;
            default:
                // GGML_ABORT("fatal error");
                break;
        }
        return false;
    }

    void forward_mul_mat_one_chunk(ggml_compute_params * params,
                                   ggml_tensor *         op,
                                   int64_t               src0_start,
                                   int64_t               src0_end,
                                   int64_t               src1_start,
                                   int64_t               src1_end) {
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        ggml_tensor *       dst  = op;

        GGML_TENSOR_BINARY_OP_LOCALS

        const size_t src1_col_stride = ggml_row_size(PARAM_TYPE, ne10);

        GGML_ASSERT(ne03 == 1 && ne13 == 1);
        GGML_ASSERT(ne12 % ne02 == 0);
        const int64_t r2 = ne12 / ne02;

        const int64_t i12 = src1_start / ne1;
        const int64_t i11 = src1_start - i12 * ne1;

        // Determine batch index
        const int64_t i02 = i12 / r2;

        const int64_t i1 = i11;
        const int64_t i2 = i12;

        const char * src0_ptr = (const char *) src0->data + i02 * nb02;
        const char * src1_ptr = (const char *) params->wdata + (i11 + i12 * ne11) * src1_col_stride;
        char *       dst_ptr  = ((char *) dst->data + (i1 * nb1 + i2 * nb2));

        const int64_t nrows = src1_end - src1_start;
        const int64_t ncols = src0_end - src0_start;

        GGML_ASSERT(src1_ptr + src1_col_stride * nrows <= (const char *) params->wdata + params->wsize);

        int64_t sparse_n_rows = 0;
        const uint32_t * sparse_mask = ggml_topology_get_sparse_row_mask(dst, &sparse_n_rows);
        if (sparse_mask != nullptr && sparse_n_rows == ne01 && nrows == 1 && ne12 == 1 && dst->type == GGML_TYPE_F32) {
            float * dst_f = (float *) dst_ptr;
            for (int64_t r = src0_start; r < src0_end; ++r) {
                dst_f[r] = -INFINITY;
            }
            float tmp_tile[16];
            for (int64_t col = src0_start; col < src0_end; col += NB_COLS) {
                const int64_t rem = std::min<int64_t>(NB_COLS, src0_end - col);
                bool any_active = false;
                for (int64_t k = 0; k < rem; ++k) {
                    const int64_t r = col + k;
                    if ((sparse_mask[r >> 5] & (1u << (r & 31))) != 0) {
                        any_active = true;
                        break;
                    }
                }
                if (!any_active) {
                    continue;
                }
                gemv<BLOC_TYPE, INTER_SIZE, NB_COLS, PARAM_TYPE>(
                    ne00, tmp_tile, NB_COLS, src0_ptr + col * nb01, src1_ptr, 1, (int) NB_COLS);
                for (int64_t k = 0; k < rem; ++k) {
                    const int64_t r = col + k;
                    dst_f[r] = ((sparse_mask[r >> 5] & (1u << (r & 31))) != 0) ? tmp_tile[k] : -INFINITY;
                }
            }
            return;
        }

        if (nrows == 1 && ncols >= 8 &&
            ggml_threadpool_cmt_helper_mode(params->threadpool) == GGML_CMT_HELPER_PREFETCH) {
            ggml_threadpool_cmt_prefetch(params->threadpool, params->ith, src0_ptr + src0_start * nb01, nb01, ncols, 64);
        }

        const bool lmhead_stream = (ne01 >= 32768 && ggml_topology_lmhead_stream_enabled());
        const int64_t full_st_rows = (ST_PANELS == 8) ? (ne01 / ST_ROWS) * ST_ROWS : 0;
        int64_t st_cols = 0;
        if constexpr (ST_PANELS == 8 && INTER_SIZE == 4 && NB_COLS == 4 &&
                      (std::is_same<BLOC_TYPE, block_q4_K>::value ||
                       std::is_same<BLOC_TYPE, block_q6_K>::value ||
                       std::is_same<BLOC_TYPE, block_pq2_0>::value ||
                       std::is_same<BLOC_TYPE, block_q2_0>::value)) {
            if (src0_start < full_st_rows && (src0_start % ST_ROWS) == 0) {
                const int64_t st_end = MIN(src0_end, full_st_rows);
                st_cols = ((st_end - src0_start) / ST_ROWS) * ST_ROWS;
            }
        }
        const int64_t tail_start = src0_start + st_cols;
        const int64_t tail_ncols = src0_end - tail_start;
        const int64_t full_cols  = (tail_ncols / NB_COLS) * NB_COLS;
        const int64_t rem_cols   = tail_ncols - full_cols;

        if (st_cols > 0) {
            if (nrows > 3) {
                const int gemm_rows = (int) (nrows - (nrows % 4));
                if constexpr (std::is_same<BLOC_TYPE, block_q4_K>::value && INTER_SIZE == 4 && NB_COLS == 4 && ST_PANELS == 8) {
                    wukong_gemm_q4_K_4x4_st8_q8_K((int) ne00, (float *) (dst_ptr) + src0_start, nb1 / nb0,
                                                  src0_ptr + src0_start * nb01, src1_ptr, gemm_rows, (int) st_cols);
                } else if constexpr (std::is_same<BLOC_TYPE, block_q6_K>::value && INTER_SIZE == 4 && NB_COLS == 4 && ST_PANELS == 8) {
                    wukong_gemm_q6_K_4x4_st8_q8_K((int) ne00, (float *) (dst_ptr) + src0_start, nb1 / nb0,
                                                  src0_ptr + src0_start * nb01, src1_ptr, gemm_rows, (int) st_cols);
                } else if constexpr (std::is_same<BLOC_TYPE, block_pq2_0>::value && INTER_SIZE == 4 && NB_COLS == 4 && ST_PANELS == 8) {
                    wukong_gemm_pq2_0_4x4_st8_q8_0((int) ne00, (float *) (dst_ptr) + src0_start, nb1 / nb0,
                                                   src0_ptr + src0_start * nb01, src1_ptr, gemm_rows, (int) st_cols);
                } else if constexpr (std::is_same<BLOC_TYPE, block_q2_0>::value && INTER_SIZE == 4 && NB_COLS == 4 && ST_PANELS == 8) {
                    wukong_gemm_q2_0_4x4_st8_q8_0((int) ne00, (float *) (dst_ptr) + src0_start, nb1 / nb0,
                                                  src0_ptr + src0_start * nb01, src1_ptr, gemm_rows, (int) st_cols);
                }
            }
            for (int iter = nrows - (nrows % 4); iter < nrows; iter++) {
                if constexpr (std::is_same<BLOC_TYPE, block_q4_K>::value && INTER_SIZE == 4 && NB_COLS == 4 && ST_PANELS == 8) {
                    wukong_gemv_q4_K_4x4_st8_q8_K((int) ne00, (float *) (dst_ptr + (iter * nb1)) + src0_start,
                                                  ne01, src0_ptr + src0_start * nb01,
                                                  src1_ptr + (src1_col_stride * iter), 1, (int) st_cols, lmhead_stream ? 1 : 0);
                } else if constexpr (std::is_same<BLOC_TYPE, block_q6_K>::value && INTER_SIZE == 4 && NB_COLS == 4 && ST_PANELS == 8) {
                    wukong_gemv_q6_K_4x4_st8_q8_K((int) ne00, (float *) (dst_ptr + (iter * nb1)) + src0_start,
                                                  ne01, src0_ptr + src0_start * nb01,
                                                  src1_ptr + (src1_col_stride * iter), 1, (int) st_cols, lmhead_stream ? 1 : 0);
                } else if constexpr (std::is_same<BLOC_TYPE, block_pq2_0>::value && INTER_SIZE == 4 && NB_COLS == 4 && ST_PANELS == 8) {
                    wukong_gemv_pq2_0_4x4_st8_q8_0((int) ne00, (float *) (dst_ptr + (iter * nb1)) + src0_start,
                                                   ne01, src0_ptr + src0_start * nb01,
                                                   src1_ptr + (src1_col_stride * iter), 1, (int) st_cols, lmhead_stream ? 1 : 0);
                } else if constexpr (std::is_same<BLOC_TYPE, block_q2_0>::value && INTER_SIZE == 4 && NB_COLS == 4 && ST_PANELS == 8) {
                    wukong_gemv_q2_0_4x4_st8_q8_0((int) ne00, (float *) (dst_ptr + (iter * nb1)) + src0_start,
                                                  ne01, src0_ptr + src0_start * nb01,
                                                  src1_ptr + (src1_col_stride * iter), 1, (int) st_cols, lmhead_stream ? 1 : 0);
                }
            }
        }

        // If there are more than three rows in src1, use gemm; otherwise, use gemv.
        if (nrows > 3 && full_cols > 0) {
            gemm<BLOC_TYPE, INTER_SIZE, NB_COLS, PARAM_TYPE>(ne00, (float *) (dst_ptr) + tail_start, nb1 / nb0,
                                                             src0_ptr + tail_start * nb01, src1_ptr,
                                                             nrows - (nrows % 4), full_cols);
        }
        if (nrows > 3 && rem_cols > 0) {
            const int gemm_rows = nrows - (nrows % 4);
            float rem_tmp[64];
            for (int r0 = 0; r0 < gemm_rows; r0 += 4) {
                gemm<BLOC_TYPE, INTER_SIZE, NB_COLS, PARAM_TYPE>(ne00, rem_tmp, NB_COLS,
                                                                 src0_ptr + (tail_start + full_cols) * nb01,
                                                                 src1_ptr + (size_t) r0 * src1_col_stride,
                                                                 4, (int) NB_COLS);
                for (int m = 0; m < 4; ++m) {
                    std::memcpy((float *) (dst_ptr + (size_t)(r0 + m) * nb1) + tail_start + full_cols,
                                rem_tmp + (size_t) m * NB_COLS, (size_t) rem_cols * sizeof(float));
                }
            }
        }
        for (int iter = nrows - (nrows % 4); iter < nrows; iter++) {
            if (full_cols > 0) {
                gemv<BLOC_TYPE, INTER_SIZE, NB_COLS, PARAM_TYPE>(ne00, (float *) (dst_ptr + (iter * nb1)) + tail_start,
                                                                 ne01, src0_ptr + tail_start * nb01,
                                                                 src1_ptr + (src1_col_stride * iter), 1 /* nrows */, full_cols);
            }
            if (rem_cols > 0) {
                float rem_tmp[16];
                gemv<BLOC_TYPE, INTER_SIZE, NB_COLS, PARAM_TYPE>(ne00, rem_tmp, NB_COLS,
                                                                 src0_ptr + (tail_start + full_cols) * nb01,
                                                                 src1_ptr + (src1_col_stride * iter), 1 /* nrows */, (int) NB_COLS);
                std::memcpy((float *) (dst_ptr + (iter * nb1)) + tail_start + full_cols,
                            rem_tmp, (size_t) rem_cols * sizeof(float));
            }
        }
    }

    void forward_mul_mat(ggml_compute_params * params, ggml_tensor * op) {
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        ggml_tensor *       dst  = op;

        GGML_TENSOR_BINARY_OP_LOCALS

        const int ith = params->ith;
        const int nth = params->nth;

        GGML_ASSERT(ne0 == ne01);
        GGML_ASSERT(ne1 == ne11);
        GGML_ASSERT(ne2 == ne12);
        GGML_ASSERT(ne3 == ne13);

        // dst cannot be transposed or permuted
        GGML_ASSERT(nb0 == sizeof(float));
        GGML_ASSERT(nb0 <= nb1);
        GGML_ASSERT(nb1 <= nb2);
        GGML_ASSERT(nb2 <= nb3);

        // TODO: General batched mul mat for 4D tensors
        // Currently only supports 3D tensors
        GGML_ASSERT(ne03 == 1);
        GGML_ASSERT(ne13 == 1);
        GGML_ASSERT(ne3 == 1);

        GGML_ASSERT(src1->type == GGML_TYPE_F32);

        GGML_ASSERT(ggml_n_dims(op->src[0]) == 2);
        // GGML_ASSERT(ggml_n_dims(op->src[1]) == 2);

        char *       wdata = static_cast<char *>(params->wdata);
        const size_t nbw1  = ggml_row_size(PARAM_TYPE, ne10);
        const size_t nbw2  = nbw1 * ne11;

        assert(params->wsize >= nbw2 * ne12);

        const ggml_from_float_t from_float = ggml_get_type_traits_cpu(PARAM_TYPE)->from_float;

        const int64_t nr0 = ggml_nrows(op->src[0]);

        // Scheduler-aligned NUMA sharding: disable atomic work-stealing on 2D matrices when
        // NUMA-local weight placement is active so each worker stays on its local node slice.
        const bool disable_chunking =
            ggml_is_numa() || (ggml_topology_numa_shard_enabled() && ne12 == 1 && nr0 >= nth * NB_COLS);

        const char * lqb_env = std::getenv("BEEHIVE_LOCAL_QUANT_BARRIER");
        const bool use_local_q_no_barrier =
            (lqb_env && lqb_env[0] == '1') &&
            disable_chunking &&
            ne11 == 1 && ne12 == 1 &&
            nbw1 <= 32768;

        const uint16_t node_plan = ggml_threadpool_cur_node_plan(params->threadpool, ith);

        // Exp F3: Megatron Column-Split (Col) execution across NUMA nodes for repacked weights.
        if ((node_plan & GGML_NODE_PLAN_COL_SPLIT) != 0 && !params->use_ref &&
            ne11 == 1 && ne12 == 1 && !op->src[2] && (ne01 % NB_COLS) == 0 &&
            params->threadpool) {
            int slot = 0, local_ith = 0, local_nth = 1;
            int dummy_slot = 0, n_numa = 0;
            if (ggml_threadpool_numa_info(params->threadpool, ith, &dummy_slot, &n_numa) && n_numa > 1 &&
                ggml_threadpool_numa_local_rank(params->threadpool, ith, &slot, &local_ith, &local_nth)) {
                const bool worker_grouped = ggml_threadpool_col_split_worker_grouped(params->threadpool, op->src[0]);
                const int64_t ne00_s = worker_grouped ? (ne00 / nth) * (int64_t)local_nth : (ne00 / n_numa);
                const size_t row_bytes_full = ggml_row_size(op->src[0]->type, ne00);
                void * col_shard = ggml_threadpool_get_col_shard(params->threadpool, op->src[0], slot, NB_COLS, row_bytes_full, worker_grouped);
                float * col_partial = ggml_threadpool_get_col_partial(params->threadpool, slot, (size_t)ne01 * sizeof(float));
                const size_t q_bytes_s = ggml_row_size(PARAM_TYPE, ne00_s);
                void * wdata_s = ggml_threadpool_get_wdata_numa(params->threadpool, ith, q_bytes_s);
                if (col_shard && col_partial && (wdata_s || q_bytes_s <= 32768)) {
                    alignas(64) uint8_t col_local_q[32768];
                    if (wdata_s) {
                        if (worker_grouped) {
                            const int64_t chunk_elems = ne00 / nth;
                            const size_t chunk_q_bytes = ggml_row_size(PARAM_TYPE, chunk_elems);
                            const int w_ith = ggml_threadpool_node_worker_ith(params->threadpool, slot, local_ith);
                            if (w_ith >= 0) {
                                const float * s_ptr = (const float *)((const char *)src1->data + (size_t)w_ith * (size_t)chunk_elems * nb10);
                                from_float(s_ptr, (char *)wdata_s + (size_t)local_ith * chunk_q_bytes, chunk_elems);
                            }
                        } else {
                            const int64_t k_off = (int64_t)slot * ne00_s;
                            const float * src1_slice = (const float *)((const char *)src1->data + (size_t)k_off * nb10);
                            const int64_t bs = ggml_blck_size(PARAM_TYPE);
                            const size_t nbw0 = ggml_type_size(PARAM_TYPE);
                            const int64_t nblk_s = ne00_s / bs;
                            const int64_t b0 = (local_ith * nblk_s) / local_nth;
                            const int64_t b1 = ((local_ith + 1) * nblk_s) / local_nth;
                            if (b1 > b0) {
                                from_float(src1_slice + b0 * bs, (char *)wdata_s + b0 * nbw0, (b1 - b0) * bs);
                            }
                        }
                        ggml_barrier_numa_local(params->threadpool, ith);
                    } else {
                        wdata_s = col_local_q;
                        if (worker_grouped) {
                            const int64_t chunk_elems = ne00 / nth;
                            const size_t chunk_q_bytes = ggml_row_size(PARAM_TYPE, chunk_elems);
                            for (int li = 0; li < local_nth; ++li) {
                                const int w_ith = ggml_threadpool_node_worker_ith(params->threadpool, slot, li);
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

                    struct ggml_tensor col_src0 = *op->src[0];
                    col_src0.data  = col_shard;
                    col_src0.ne[0] = ne00_s;
                    col_src0.nb[1] = worker_grouped ? (row_bytes_full / (size_t)nth) * (size_t)local_nth : (row_bytes_full / (size_t)n_numa);
                    col_src0.nb[2] = col_src0.nb[1] * (size_t)ne01;
                    col_src0.nb[3] = col_src0.nb[2];

                    struct ggml_tensor col_src1 = *src1;
                    col_src1.data  = (void *)src1->data;
                    col_src1.ne[0] = ne00_s;

                    struct ggml_tensor col_dst = *op;
                    col_dst.data   = col_partial;
                    col_dst.src[0] = &col_src0;
                    col_dst.src[1] = &col_src1;
                    col_dst.src[2] = nullptr;

                    ggml_compute_params col_params = *params;
                    col_params.wdata = wdata_s;
                    col_params.wsize = q_bytes_s;

                    const int64_t n_groups = ne01 / NB_COLS;
                    const char * steal_env = std::getenv("BEEHIVE_INTRA_NUMA_STEAL");
                    const bool use_col_steal = !(steal_env && steal_env[0] == '0') &&
                        local_nth > 1 && n_groups >= local_nth * 4;
                    if (use_col_steal) {
                        const int mm_seq = ggml_threadpool_next_mm_seq(params->threadpool, ith);
                        const int n_sub  = ggml_threadpool_intra_steal_subs();
                        ggml_threadpool_numa_steal_init(params->threadpool, ith, mm_seq, n_sub);
                        int owner = ith;
                        int sub   = 0;
                        while ((sub = ggml_threadpool_numa_steal_next(params->threadpool, ith, mm_seq, &owner)) >= 0) {
                            int o_local = 0;
                            ggml_threadpool_numa_local_rank(params->threadpool, owner, nullptr, &o_local, nullptr);
                            const int64_t g_start = (o_local * n_groups) / local_nth;
                            const int64_t g_end   = ((o_local + 1) * n_groups) / local_nth;
                            if (g_start >= g_end) continue;
                            const int64_t sub_g = ((g_end - g_start) + n_sub - 1) / n_sub;
                            const int64_t g0 = g_start + sub * sub_g;
                            const int64_t g1 = MIN(g0 + sub_g, g_end);
                            const int64_t r0 = g0 * NB_COLS;
                            const int64_t r1 = g1 * NB_COLS;
                            if (r0 < r1) {
                                forward_mul_mat_one_chunk(&col_params, &col_dst, r0, r1, 0, 1);
                            }
                        }
                    } else {
                        const int64_t g0 = (local_ith * n_groups) / local_nth;
                        const int64_t g1 = ((local_ith + 1) * n_groups) / local_nth;
                        const int64_t r0 = g0 * NB_COLS;
                        const int64_t r1 = g1 * NB_COLS;
                        if (r0 < r1) {
                            forward_mul_mat_one_chunk(&col_params, &col_dst, r0, r1, 0, 1);
                        }
                    }
                    if ((node_plan & GGML_NODE_PLAN_COL_DEFER_REDUCE) == 0) {
                        ggml_barrier(params->threadpool);
                        ggml_threadpool_col_reduce_to_dst(params->threadpool, ith, nth, (float *)op->data, ne01);
                    }
                    return;
                }
            }
        }

        void * src1_cache_ptr = (ne11 == 1 && ne12 == 1)
            ? ggml_threadpool_get_src1_q_cache_worker(params->threadpool, ith, nbw1)
            : nullptr;
        const bool src1_cache_store = (src1_cache_ptr != nullptr) && ((node_plan & GGML_NODE_PLAN_SRC1_CACHE_STORE) != 0);
        const bool src1_cache_load  = (src1_cache_ptr != nullptr) && ((node_plan & GGML_NODE_PLAN_SRC1_CACHE_LOAD)  != 0);

        alignas(64) uint8_t local_q_buf[32768];
        ggml_compute_params local_params = *params;
        ggml_compute_params * eff_params = params;
        void * wdata_numa_ptr = (!params->use_ref && !src1_cache_load && !src1_cache_store && !use_local_q_no_barrier)
            ? ggml_threadpool_get_wdata_numa(params->threadpool, ith, nbw2 * (size_t)ne12)
            : nullptr;
        bool used_wdata_numa = false;

        if (src1_cache_load) {
            local_params.wdata = src1_cache_ptr;
            local_params.wsize = nbw1;
            eff_params = &local_params;
        } else if (src1_cache_store) {
            int slot = 0, local_ith = 0, local_nth = 1;
            if ((ggml_threadpool_numa_act_repl_enabled(params->threadpool) ||
                 ggml_threadpool_numa_col_split_enabled(params->threadpool)) &&
                ggml_threadpool_numa_local_rank(params->threadpool, ith, &slot, &local_ith, &local_nth)) {
                const int64_t bs = ggml_blck_size(PARAM_TYPE);
                const size_t nbw0 = ggml_type_size(PARAM_TYPE);
                const int64_t b0 = (local_ith * (ne10 / bs)) / local_nth;
                const int64_t b1 = ((local_ith + 1) * (ne10 / bs)) / local_nth;
                if (b1 > b0) {
                    from_float((const float *)((const char *)src1->data + b0 * bs * nb10),
                               (char *)src1_cache_ptr + b0 * nbw0,
                               (b1 - b0) * bs);
                }
            } else if (ith == 0) {
                from_float((const float *) src1->data, src1_cache_ptr, ne10);
            }
            local_params.wdata = src1_cache_ptr;
            local_params.wsize = nbw1;
            eff_params = &local_params;
        } else if (use_local_q_no_barrier) {
            from_float((const float *) src1->data, local_q_buf, ne10);
            local_params.wdata = local_q_buf;
            local_params.wsize = sizeof(local_q_buf);
            eff_params = &local_params;
        } else if (wdata_numa_ptr != nullptr) {
            int slot = 0, local_ith = 0, local_nth = 1;
            ggml_threadpool_numa_local_rank(params->threadpool, ith, &slot, &local_ith, &local_nth);
            if (ggml_threadpool_cmt_helper_mode(params->threadpool) == GGML_CMT_HELPER_QUANT &&
                ne11 == 1 && ne12 == 1 && local_nth == 1 &&
                ggml_threadpool_has_cmt_helper(params->threadpool, ith)) {
                ggml_threadpool_cmt_quant_q8(params->threadpool, ith, (const float *)src1->data, wdata_numa_ptr, ne10, PARAM_TYPE);
                ggml_threadpool_cmt_wait_quant(params->threadpool, ith);
            } else {
                const int64_t bs = ggml_blck_size(PARAM_TYPE);
                const size_t nbw0 = ggml_type_size(PARAM_TYPE);
                for (int64_t i12 = 0; i12 < ne12; i12++) {
                    char * data_ptr  = (char *) src1->data + i12 * nb12;
                    char * wdata_ptr = (char *) wdata_numa_ptr + i12 * nbw2;
                    if (ne11 >= 4 && (ne10 / bs) >= local_nth) {
                        for (int64_t i11 = local_ith * 4; i11 < ne11 - ne11 % 4; i11 += local_nth * 4) {
                            ggml_quantize_mat_t<INTER_SIZE, PARAM_TYPE>((float *) (data_ptr + i11 * nb11),
                                                                        (void *) (wdata_ptr + i11 * nbw1), 4, ne10);
                        }
                        const int64_t i11_processed = ne11 - ne11 % 4;
                        for (int64_t i11 = i11_processed + local_ith; i11 < ne11; i11 += local_nth) {
                            from_float((float *) (data_ptr + i11 * nb11), (void *) (wdata_ptr + i11 * nbw1), ne10);
                        }
                    } else {
                        for (int64_t i11 = 0; i11 < ne11; ++i11) {
                            const int64_t b0 = (local_ith * (ne10 / bs)) / local_nth;
                            const int64_t b1 = ((local_ith + 1) * (ne10 / bs)) / local_nth;
                            if (b1 > b0) {
                                from_float((float *)(data_ptr + i11 * nb11) + b0 * bs,
                                           wdata_ptr + i11 * nbw1 + b0 * nbw0,
                                           (b1 - b0) * bs);
                            }
                        }
                    }
                }
                ggml_barrier_numa_local(params->threadpool, ith);
            }
            local_params.wdata = wdata_numa_ptr;
            local_params.wsize = nbw2 * (size_t)ne12;
            eff_params = &local_params;
            used_wdata_numa = true;
        } else {
            // INFO: Quantization is done in planes to avoid extra complexity in chunking.
            for (int64_t i12 = 0; i12 < ne12; i12++) {
                char * data_ptr  = (char *) src1->data + i12 * nb12;
                char * wdata_ptr = wdata + i12 * nbw2;

                for (int64_t i11 = ith * 4; i11 < ne11 - ne11 % 4; i11 += nth * 4) {
                    ggml_quantize_mat_t<INTER_SIZE, PARAM_TYPE>((float *) (data_ptr + i11 * nb11),
                                                                (void *) (wdata_ptr + i11 * nbw1), 4, ne10);
                }

                const int64_t i11_processed = ne11 - ne11 % 4;
                for (int64_t i11 = i11_processed + ith; i11 < ne11; i11 += nth) {
                    from_float((float *) (data_ptr + i11 * nb11), (void *) (wdata_ptr + i11 * nbw1), ne10);
                }
            }
        }

        // Intra-NUMA-node dynamic work stealing on sharded 2D tensors (0 cross-NUMA weight reads!).
        const char * steal_env = std::getenv("BEEHIVE_INTRA_NUMA_STEAL");
        const bool enable_intra_steal = !(steal_env && steal_env[0] == '0');
        int node_slot = 0, n_numa_nodes = 0;
        if (enable_intra_steal &&
            disable_chunking && ne12 == 1 && nr0 >= nth * ST_ROWS * 4 &&
            ggml_threadpool_numa_info(params->threadpool, ith, &node_slot, &n_numa_nodes) &&
            n_numa_nodes > 1) {
            if (!use_local_q_no_barrier && !src1_cache_load && !used_wdata_numa) {
                ggml_barrier(params->threadpool);
            }
            const int mm_seq = ggml_threadpool_next_mm_seq(params->threadpool, ith);
            const int n_sub  = ggml_threadpool_intra_steal_subs();
            const int64_t dr0_worker = (nr0 + nth - 1) / nth;
            ggml_threadpool_numa_steal_init(params->threadpool, ith, mm_seq, n_sub);
            int owner = ith;
            int sub   = 0;
            while ((sub = ggml_threadpool_numa_steal_next(params->threadpool, ith, mm_seq, &owner)) >= 0) {
                int64_t w_start = dr0_worker * owner;
                int64_t w_end   = MIN(w_start + dr0_worker, nr0);
                w_start = (w_start % ST_ROWS) ? w_start + ST_ROWS - (w_start % ST_ROWS) : w_start;
                w_end   = (w_end   % ST_ROWS) ? w_end   + ST_ROWS - (w_end   % ST_ROWS) : w_end;
                w_end   = MIN(w_end, ne01);
                if (w_start >= w_end) continue;

                const int64_t n_tiles   = (w_end - w_start + ST_ROWS - 1) / ST_ROWS;
                const int64_t sub_tiles = (n_tiles + n_sub - 1) / n_sub;
                const int64_t s0 = w_start + (int64_t) sub * sub_tiles * ST_ROWS;
                const int64_t e0 = MIN(s0 + sub_tiles * ST_ROWS, w_end);
                if (s0 >= e0) continue;
                forward_mul_mat_one_chunk(eff_params, op, s0, e0, 0, ne11);
            }
            return;
        }

        // 4x chunks per thread
        int     nth_scaled  = nth * 4;
        int64_t chunk_size0 = (nr0 + nth_scaled - 1) / nth_scaled;
        int64_t nchunk0     = (nr0 + chunk_size0 - 1) / chunk_size0;

        // src1 is chunked only by full planes.
        // When we flatten we need to address dimensions not multiple of the q8 INTER_SIZE
        // to route them thorugh GEMV.
        // nchunk1 = ne12 also avoids messing the chunking for models with no 3d tensors
        // to avoid affecting their performance
        int64_t nchunk1 = ne12;

        // Ensure minimum chunk size to avoid alignment issues with high thread counts
        // Minimum chunk size should be at least ST_ROWS to prevent overlapping chunks after alignment
        const int64_t min_chunk_size = ST_ROWS;
        if (nchunk0 > 0 && (nr0 / nchunk0) < min_chunk_size && nr0 >= min_chunk_size) {
            nchunk0 = (nr0 + min_chunk_size - 1) / min_chunk_size;
        }

        int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
        // Only increase nchunk0 to nth if it won't make chunks too small
        if (nth == 1 || ((nchunk0 < nth || disable_chunking || src1_cache_load) && (nr0 + nth - 1) / nth >= min_chunk_size)) {
            nchunk0 = nth;
            dr0 = (nr0 + nchunk0 - 1) / nchunk0;
        }

        // Ensure nchunk doesn't exceed the number of rows divided by minimum chunk size
        // This prevents creating too many tiny chunks that could overlap after alignment
        const int64_t max_nchunk = (nr0 + min_chunk_size - 1) / min_chunk_size;
        nchunk0                  = MIN(nchunk0, max_nchunk);

        if (!use_local_q_no_barrier && !src1_cache_load) {
            if (ith == 0) {
                // Every thread starts at ith, so the first unprocessed chunk is nth.  This save a bit of coordination right at the start.
                ggml_threadpool_chunk_set(params->threadpool, nth);
            }

            if (!used_wdata_numa || !disable_chunking || (nchunk0 * nchunk1 > nth)) {
                ggml_barrier(params->threadpool);
            }
        }

        // The first chunk comes from our thread_id, the rest will get auto-assigned.
        int current_chunk = ith;

        while (current_chunk < nchunk0 * nchunk1) {
            const int64_t ith0 = current_chunk % nchunk0;
            const int64_t ith1 = current_chunk / nchunk0;

            int64_t src0_start = dr0 * ith0;
            int64_t src0_end   = MIN(src0_start + dr0, nr0);

            // full-plane range for src1
            int64_t src1_start = ith1 * ne11;
            int64_t src1_end = (ith1 + 1) * ne11;

            // Align boundaries to ST_ROWS - round up to ensure all data is included
            // The chunk size limiting above ensures chunks are large enough to prevent overlaps
            src0_start = (src0_start % ST_ROWS) ? src0_start + ST_ROWS - (src0_start % ST_ROWS) : src0_start;
            src0_end   = (src0_end % ST_ROWS) ? src0_end + ST_ROWS - (src0_end % ST_ROWS) : src0_end;
            src0_end   = MIN(src0_end, ne01);

            // Make sure current plane is the last one before exiting
            if (src0_start >= src0_end) {
                if (nth >= nchunk0 * nchunk1) {
                    break;
                }
                current_chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
                continue;
            }

            forward_mul_mat_one_chunk(eff_params, dst, src0_start, src0_end, src1_start, src1_end);

            if (nth >= nchunk0 * nchunk1) {
                break;
            }
            current_chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
        }
    }

    void forward_mul_mat_id(ggml_compute_params * params, ggml_tensor * op) {
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        const ggml_tensor * ids  = op->src[2];
        ggml_tensor *       dst  = op;

        GGML_TENSOR_BINARY_OP_LOCALS

        const int ith = params->ith;
        const int nth = params->nth;

        const ggml_from_float_t from_float = ggml_get_type_traits_cpu(PARAM_TYPE)->from_float;

        // we don't support permuted src0 or src1
        GGML_ASSERT(nb00 == ggml_type_size(src0->type));
        GGML_ASSERT(nb10 == ggml_type_size(src1->type));

        // dst cannot be transposed or permuted
        GGML_ASSERT(nb0 == sizeof(float));
        GGML_ASSERT(nb0 <= nb1);
        GGML_ASSERT(nb1 <= nb2);
        GGML_ASSERT(nb2 <= nb3);

        GGML_ASSERT(ne03 == 1);
        GGML_ASSERT(ne13 == 1);
        GGML_ASSERT(ne3  == 1);

        GGML_ASSERT(src1->type == GGML_TYPE_F32);

        // row groups
        const int n_ids = ids->ne[0]; // n_expert_used
        const int n_as  = ne02;       // n_expert

        const size_t nbw1 = ggml_row_size(PARAM_TYPE, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        struct mmid_row_mapping {
            int32_t i1;
            int32_t i2;
        };

        GGML_ASSERT(params->wsize >=
                (GGML_PAD(nbw3, sizeof(int64_t)) +
                 n_as*(ne12 + 1)*sizeof(mmid_row_mapping))
                );

        auto * wdata          = (char *)params->wdata;
        auto * wdata_src1_end = (char *)wdata + GGML_PAD(nbw3, sizeof(int64_t));

        // total of [n_as][ne12 + 1] elements of type mmid_row_mapping (2*int32_t = int64_t)
        auto * matrix_row_counts = (int64_t *) (wdata_src1_end);                                        // [n_as]
        struct mmid_row_mapping * matrix_rows = (struct mmid_row_mapping *) (matrix_row_counts + n_as); // [n_as][ne12]

        // src1: float32 => param type
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            for (int64_t i11 = ith; i11 < ne11; i11 += nth) {
                from_float((float *)((char *) src1->data + i12 * nb12 + i11 * nb11),
                           (void *)               (wdata + i12 * nbw2 + i11 * nbw1),
                           ne10);
            }
        }

#define MMID_MATRIX_ROW(row_id, i1) matrix_rows[(row_id) * ne12 + (i1)]

        if (ith == 0) {
            // initialize matrix_row_counts
            memset(matrix_row_counts, 0, n_as * sizeof(int64_t));

            // group rows by src0 matrix
            for (int32_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
                for (int32_t id = 0; id < n_ids; ++id) {
                    const int32_t i02 =
                        *(const int32_t *) ((const char *) ids->data + iid1 * ids->nb[1] + id * ids->nb[0]);

                    GGML_ASSERT(i02 == -1 || (i02 >= 0 && i02 < n_as));

                    if (i02 == -1) {
                        memset((char *) dst->data + id*nb1 + iid1*nb2, 0, ne0*sizeof(float));
                        continue;
                    }

                    MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = { id, iid1 };
                    matrix_row_counts[i02] += 1;
                }
            }
        }

        ggml_barrier(params->threadpool);

        // compute each matrix multiplication in sequence
        for (int cur_a = 0; cur_a < n_as; ++cur_a) {
            const int64_t cne1 = matrix_row_counts[cur_a];

            if (cne1 == 0) {
                continue;
            }

            const auto * src0_cur = (const char *) src0->data + cur_a*nb02;

            //const int64_t nr0 = ne01; // src0 rows
            const int64_t nr1 = cne1; // src1 rows

            int64_t src0_cur_start = (ith * ne01) / nth;
            int64_t src0_cur_end   = ((ith + 1) * ne01) / nth;

            // Align boundaries to NB_COLS - round up to ensure all data is included
            src0_cur_start = (src0_cur_start % NB_COLS) ? src0_cur_start + NB_COLS - (src0_cur_start % NB_COLS) : src0_cur_start;
            src0_cur_end   = (src0_cur_end   % NB_COLS) ? src0_cur_end   + NB_COLS - (src0_cur_end   % NB_COLS) : src0_cur_end;
            if (src0_cur_end > ne01) {
                src0_cur_end = ne01;
            }

            if (src0_cur_start >= src0_cur_end) {
                return;
            }

            for (int ir1 = 0; ir1 < nr1; ir1++) {
                struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir1);

                const int id = row_mapping.i1;  // selected expert index

                const int64_t i11 = id % ne11;
                const int64_t i12 = row_mapping.i2;  // row index in src1

                const int64_t i1 = id;               // selected expert index
                const int64_t i2 = i12;              // row

                const auto * src1_col = (const char *) wdata + (i11 * nbw1 + i12 * nbw2);

                gemv<BLOC_TYPE, INTER_SIZE, NB_COLS, PARAM_TYPE>(
                    ne00, (float *) ((char *) dst->data + (i1 * nb1 + i2 * nb2)) + src0_cur_start, ne01,
                    src0_cur + src0_cur_start * nb01, src1_col, 1, src0_cur_end - src0_cur_start);
            }
        }
#undef MMID_MATRIX_ROW
    }

    int repack(struct ggml_tensor * t, const void * data, size_t data_size) override {
        GGML_LOG_DEBUG("%s: repack tensor %s with %s_%dx%d_st%d\n", __func__, t->name, ggml_type_name(t->type),
                       (int) NB_COLS, (int) INTER_SIZE, (int) ST_PANELS);
        if constexpr (ST_PANELS == 8 && INTER_SIZE == 4 && NB_COLS == 4 &&
                      std::is_same<BLOC_TYPE, block_q4_K>::value) {
            const int64_t nrow = ggml_nrows(t);
            const int64_t nb   = t->ne[0] / QK_K;
            if (data_size != (size_t) nrow * nb * sizeof(block_q4_K) || nrow % 4 != 0) {
                return -1;
            }
            const int64_t full_st_rows = (nrow / ST_ROWS) * ST_ROWS;
            const block_q4_K * src = (const block_q4_K *) data;
            block_q4_Kx4 * dst = (block_q4_Kx4 *) t->data;
            block_q4_K tmp[4];
            for (int64_t st_r = 0; st_r < full_st_rows; st_r += ST_ROWS) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                        const int64_t r = st_r + pi * 4;
                        for (int m = 0; m < 4; ++m) tmp[m] = src[(r + m) * nb + l];
                        *dst++ = make_block_q4_Kx4(tmp, 4);
                    }
                }
            }
            for (int64_t r = full_st_rows; r < nrow; r += 4) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int m = 0; m < 4; ++m) tmp[m] = src[(r + m) * nb + l];
                    *dst++ = make_block_q4_Kx4(tmp, 4);
                }
            }
            return 0;
        } else if constexpr (ST_PANELS == 8 && INTER_SIZE == 4 && NB_COLS == 4 &&
                             std::is_same<BLOC_TYPE, block_q6_K>::value) {
            const int64_t nrow = ggml_nrows(t);
            const int64_t nb   = t->ne[0] / QK_K;
            if (data_size != (size_t) nrow * nb * sizeof(block_q6_K)) {
                return -1;
            }
            const int64_t full_st_rows = (nrow / ST_ROWS) * ST_ROWS;
            const block_q6_K * src = (const block_q6_K *) data;
            block_q6_Kx4 * dst = (block_q6_Kx4 *) t->data;
            block_q6_K tmp[4];
            for (int64_t st_r = 0; st_r < full_st_rows; st_r += ST_ROWS) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                        const int64_t r = st_r + pi * 4;
                        for (int m = 0; m < 4; ++m) tmp[m] = src[(r + m) * nb + l];
                        *dst++ = make_block_q6_Kx4(tmp, 4);
                    }
                }
            }
            for (int64_t r = full_st_rows; r < nrow; r += 4) {
                const int rem = (int) std::min<int64_t>(4, nrow - r);
                for (int64_t l = 0; l < nb; ++l) {
                    for (int m = 0; m < rem; ++m) tmp[m] = src[(r + m) * nb + l];
                    for (int m = rem; m < 4; ++m) std::memset(&tmp[m], 0, sizeof(block_q6_K));
                    *dst++ = make_block_q6_Kx4(tmp, 4);
                }
            }
            return 0;
        } else if constexpr (ST_PANELS == 8 && INTER_SIZE == 4 && NB_COLS == 4 &&
                             std::is_same<BLOC_TYPE, block_pq2_0>::value) {
            const int64_t nrow = ggml_nrows(t);
            const int64_t nb   = t->ne[0] / QK_PQ2_0;
            if (data_size != (size_t) nrow * nb * sizeof(block_pq2_0) || nrow % 4 != 0) {
                return -1;
            }
            const int64_t full_st_rows = (nrow / ST_ROWS) * ST_ROWS;
            const block_pq2_0 * src = (const block_pq2_0 *) data;
            block_pq2_0x4 * dst = (block_pq2_0x4 *) t->data;
            for (int64_t st_r = 0; st_r < full_st_rows; st_r += ST_ROWS) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                        wukong_pack_pq2_0x4(src + (st_r + pi * 4) * nb + l, nb, dst++);
                    }
                }
            }
            for (int64_t r = full_st_rows; r < nrow; r += 4) {
                for (int64_t l = 0; l < nb; ++l) {
                    wukong_pack_pq2_0x4(src + r * nb + l, nb, dst++);
                }
            }
            wukong_vlut_try_register_sidecar(t, data, data_size);
            return 0;
        } else if constexpr (ST_PANELS == 8 && INTER_SIZE == 4 && NB_COLS == 4 &&
                             std::is_same<BLOC_TYPE, block_q2_0>::value) {
            const int64_t nrow = ggml_nrows(t);
            const int64_t nb   = t->ne[0] / QK2_0;
            if (data_size != (size_t) nrow * nb * sizeof(block_q2_0) || nrow % 4 != 0) {
                return -1;
            }
            const int64_t full_st_rows = (nrow / ST_ROWS) * ST_ROWS;
            const block_q2_0 * src = (const block_q2_0 *) data;
            block_q2_0x4 * dst = (block_q2_0x4 *) t->data;
            for (int64_t st_r = 0; st_r < full_st_rows; st_r += ST_ROWS) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                        wukong_pack_q2_0x4(src + (st_r + pi * 4) * nb + l, nb, dst++);
                    }
                }
            }
            for (int64_t r = full_st_rows; r < nrow; r += 4) {
                for (int64_t l = 0; l < nb; ++l) {
                    wukong_pack_q2_0x4(src + r * nb + l, nb, dst++);
                }
            }
            wukong_vlut_try_register_sidecar(t, data, data_size);
            return 0;
        }
        const int rc = ggml::cpu::repack::repack<BLOC_TYPE, INTER_SIZE, NB_COLS>(t, data, data_size);
        if (rc == 0 && (std::is_same<BLOC_TYPE, block_pq2_0>::value || std::is_same<BLOC_TYPE, block_q2_0>::value)) {
            wukong_vlut_try_register_sidecar(t, data, data_size);
        }
        return rc;
    }

    bool to_native(const struct ggml_tensor * t, void * data, size_t data_size) const override {
        if constexpr (PARAM_TYPE == GGML_TYPE_Q8_0 && std::is_same<BLOC_TYPE, block_q8_0>::value) {
            if (data_size != ggml_nbytes(t) || ggml_nrows(t) % 4 != 0) {
                return false;
            }
            const int64_t nb = t->ne[0] / QK8_0;
            const int64_t ngroups = ggml_nrows(t) / 4;
            const block_q8_0x4 * src = (const block_q8_0x4 *) t->data;
            block_q8_0 * dst = (block_q8_0 *) data;
            constexpr int end = QK8_0 / INTER_SIZE;
            for (int64_t g = 0; g < ngroups; ++g) {
                for (int64_t l = 0; l < nb; ++l) {
                    const block_q8_0x4 & s = src[g * nb + l];
                    for (int m = 0; m < 4; ++m) {
                        block_q8_0 & d = dst[(g * 4 + m) * nb + l];
                        d.d = s.d[m];
                        for (int k = 0; k < end; ++k) {
                            std::memcpy(d.qs + k * INTER_SIZE, s.qs + (4 * k + m) * INTER_SIZE, INTER_SIZE);
                        }
                    }
                }
            }
            return true;
        } else if constexpr (PARAM_TYPE == GGML_TYPE_Q8_K && std::is_same<BLOC_TYPE, block_q3_K>::value &&
                             INTER_SIZE == 4 && NB_COLS == 4) {
            if (data_size != ggml_nbytes(t) || ggml_nrows(t) % 4 != 0) {
                return false;
            }
            const int64_t nb = t->ne[0] / QK_K;
            const int64_t ngroups = ggml_nrows(t) / 4;
            const block_q3_Kx4 * src = (const block_q3_Kx4 *) t->data;
            block_q3_K * dst = (block_q3_K *) data;
            for (int64_t g = 0; g < ngroups; ++g) {
                for (int64_t l = 0; l < nb; ++l) {
                    const block_q3_Kx4 & s = src[g * nb + l];
                    block_q3_K tmp[4];
                    for (int col = 0; col < 4; ++col) {
                        tmp[col].d = s.d[col];
                    }
                    for (int sg = 0; sg < 3; ++sg) {
                        for (int i = 0; i < 4; ++i) {
                            for (int col = 0; col < 4; ++col) {
                                tmp[col].scales[sg * 4 + i] = s.scales[sg * 16 + i * 4 + col];
                            }
                        }
                    }
                    for (int c = 0; c < QK_K / 16; ++c) {
                        for (int col = 0; col < 4; ++col) {
                            std::memcpy(&tmp[col].qs[c * 4], &s.qs[c * 16 + col * 4], 4);
                        }
                    }
                    for (int c = 0; c < QK_K / 32; ++c) {
                        for (int col = 0; col < 4; ++col) {
                            std::memcpy(&tmp[col].hmask[c * 4], &s.hmask[c * 16 + col * 4], 4);
                        }
                    }
                    for (int col = 0; col < 4; ++col) {
                        dst[(g * 4 + col) * nb + l] = tmp[col];
                    }
                }
            }
            return true;
        } else if constexpr (PARAM_TYPE == GGML_TYPE_Q8_K && std::is_same<BLOC_TYPE, block_q4_K>::value &&
                             INTER_SIZE == 4 && NB_COLS == 4) {
            if (data_size != ggml_nbytes(t) || ggml_nrows(t) % 4 != 0) {
                return false;
            }
            const int64_t nb = t->ne[0] / QK_K;
            const int64_t nrow = ggml_nrows(t);
            const int64_t full_st_rows = (ST_PANELS == 8) ? (nrow / ST_ROWS) * ST_ROWS : 0;
            const block_q4_Kx4 * src = (const block_q4_Kx4 *) t->data;
            block_q4_K * dst = (block_q4_K *) data;
            auto unpack_q4k_4 = [&](const block_q4_Kx4 & s, int64_t row_base, int64_t l) {
                block_q4_K tmp[4];
                for (int m = 0; m < 4; ++m) {
                    tmp[m].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d    = s.d[m];
                    tmp[m].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin = s.dmin[m];
                }
                for (int i = 0; i < 4; ++i) {
                    for (int m = 0; m < 4; ++m) {
                        tmp[m].scales[i]     = s.scales[     i * 4 + m];
                        tmp[m].scales[4 + i] = s.scales[16 + i * 4 + m];
                        tmp[m].scales[8 + i] = s.scales[32 + i * 4 + m];
                    }
                }
                for (int sb = 0; sb < 4; ++sb) {
                    for (int sub = 0; sub < 8; ++sub) {
                        for (int m = 0; m < 4; ++m) {
                            std::memcpy(tmp[m].qs + sb * 32 + sub * 4, s.qs + sb * 128 + sub * 16 + m * 4, 4);
                        }
                    }
                }
                for (int m = 0; m < 4; ++m) {
                    dst[(row_base + m) * nb + l] = tmp[m];
                }
            };
            if constexpr (ST_PANELS == 8) {
                for (int64_t st_r = 0; st_r < full_st_rows; st_r += ST_ROWS) {
                    for (int64_t l = 0; l < nb; ++l) {
                        for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                            unpack_q4k_4(*src++, st_r + pi * 4, l);
                        }
                    }
                }
            }
            for (int64_t r = full_st_rows; r < nrow; r += 4) {
                for (int64_t l = 0; l < nb; ++l) {
                    unpack_q4k_4(*src++, r, l);
                }
            }
            return true;
        } else if constexpr (PARAM_TYPE == GGML_TYPE_Q8_K && std::is_same<BLOC_TYPE, block_q6_K>::value &&
                             INTER_SIZE == 4 && NB_COLS == 4) {
            if (data_size != ggml_nbytes(t)) {
                return false;
            }
            const int64_t nb      = t->ne[0] / QK_K;
            const int64_t nrow    = ggml_nrows(t);
            const int64_t full_st_rows = (ST_PANELS == 8) ? (nrow / ST_ROWS) * ST_ROWS : 0;
            const block_q6_Kx4 * src = (const block_q6_Kx4 *) t->data;
            block_q6_K * dst = (block_q6_K *) data;
            auto unpack_q6k_4 = [&](const block_q6_Kx4 & s, int64_t row_base, int64_t rem, int64_t l) {
                block_q6_K tmp[4];
                for (int64_t m = 0; m < rem; ++m) {
                    tmp[m].d = s.d[m];
                }
                for (int i = 0; i < 128; ++i) {
                    const int src_id  = i % 4;
                    const int src_off = (i / 4) * 4;
                    if (src_id < rem) {
                        std::memcpy(&tmp[src_id].ql[src_off], &s.ql[i * 4], 4);
                    }
                }
                for (int i = 0; i < 64; ++i) {
                    const int src_id  = i % 4;
                    const int src_off = (i / 4) * 4;
                    if (src_id < rem) {
                        std::memcpy(&tmp[src_id].qh[src_off], &s.qh[i * 4], 4);
                    }
                }
                for (int64_t m = 0; m < rem; ++m) {
                    for (int sb = 0; sb < 16; ++sb) {
                        tmp[m].scales[sb] = s.scales[sb * 4 + m];
                    }
                    dst[(row_base + m) * nb + l] = tmp[m];
                }
            };
            if constexpr (ST_PANELS == 8) {
                for (int64_t st_r = 0; st_r < full_st_rows; st_r += ST_ROWS) {
                    for (int64_t l = 0; l < nb; ++l) {
                        for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                            unpack_q6k_4(*src++, st_r + pi * 4, 4, l);
                        }
                    }
                }
            }
            for (int64_t r = full_st_rows; r < nrow; r += 4) {
                const int64_t rem = std::min<int64_t>(4, nrow - r);
                for (int64_t l = 0; l < nb; ++l) {
                    unpack_q6k_4(*src++, r, rem, l);
                }
            }
            return true;
        } else if constexpr (PARAM_TYPE == GGML_TYPE_Q8_K && std::is_same<BLOC_TYPE, block_q4_K>::value &&
                             INTER_SIZE == 8 && NB_COLS == 8) {
            if (data_size != ggml_nbytes(t) || ggml_nrows(t) % 8 != 0) {
                return false;
            }
            const int64_t nb = t->ne[0] / QK_K;
            const int64_t ngroups = ggml_nrows(t) / 8;
            const block_q4_Kx8 * src = (const block_q4_Kx8 *) t->data;
            block_q4_K * dst = (block_q4_K *) data;
            for (int64_t g = 0; g < ngroups; ++g) {
                for (int64_t l = 0; l < nb; ++l) {
                    const block_q4_Kx8 & s = src[g * nb + l];
                    block_q4_K tmp[8];
                    for (int m = 0; m < 8; ++m) {
                        tmp[m].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d = s.d[m];
                        tmp[m].GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin = s.dmin[m];
                    }
                    for (int i = 0; i < QK_K * 4 / 8; ++i) {
                        const int src_id = i % 8;
                        const int src_offset = (i / 8) * 8;
                        const int dst_offset = i * 8;
                        std::memcpy(tmp[src_id].qs + src_offset, s.qs + dst_offset, 8);
                    }
                    for (int i = 0; i < 4; ++i) {
                        uint8_t sf[8], mf[8], ss[8], ms[8];
                        const auto unpack12 = [](const uint8_t * p, uint8_t * out_s, uint8_t * out_m) {
                            for (int k = 0; k < 4; ++k) {
                                out_s[k] = p[k] & 63;
                                out_m[k] = p[4 + k] & 63;
                                out_s[4 + k] = uint8_t(((p[k] >> 6) << 4) | (p[8 + k] & 15));
                                out_m[4 + k] = uint8_t(((p[4 + k] >> 6) << 4) | ((p[8 + k] >> 4) & 15));
                            }
                        };
                        unpack12(s.scales + i * 12, sf, mf);
                        unpack12(s.scales + i * 12 + 48, ss, ms);
                        for (int j = 0; j < 8; ++j) {
                            tmp[j].scales[i]     = uint8_t((sf[j] & 63) | ((ss[j] & 48) << 2));
                            tmp[j].scales[i + 4] = uint8_t((mf[j] & 63) | ((ms[j] & 48) << 2));
                            tmp[j].scales[i + 8] = uint8_t((ss[j] & 15) | ((ms[j] & 15) << 4));
                        }
                    }
                    for (int m = 0; m < 8; ++m) {
                        dst[(g * 8 + m) * nb + l] = tmp[m];
                    }
                }
            }
            return true;
        } else if constexpr (PARAM_TYPE == GGML_TYPE_Q8_0 && std::is_same<BLOC_TYPE, block_q2_0>::value &&
                             INTER_SIZE == 4 && NB_COLS == 4) {
            if (data_size != ggml_nbytes(t) || ggml_nrows(t) % 4 != 0) return false;
            const int64_t nb = t->ne[0] / QK2_0;
            const int64_t nrow = ggml_nrows(t);
            const int64_t full_st_rows = (ST_PANELS == 8) ? (nrow / ST_ROWS) * ST_ROWS : 0;
            const block_q2_0x4 * src = (const block_q2_0x4 *) t->data;
            block_q2_0 * dst = (block_q2_0 *) data;
            if constexpr (ST_PANELS == 8) {
                for (int64_t st_r = 0; st_r < full_st_rows; st_r += ST_ROWS) {
                    for (int64_t l = 0; l < nb; ++l) {
                        for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                            wukong_unpack_q2_0x4(src++, dst + (st_r + pi * 4) * nb + l, nb);
                        }
                    }
                }
            }
            for (int64_t r = full_st_rows; r < nrow; r += 4) {
                for (int64_t l = 0; l < nb; ++l) wukong_unpack_q2_0x4(src++, dst + r * nb + l, nb);
            }
            return true;
        } else if constexpr (PARAM_TYPE == GGML_TYPE_Q8_0 && std::is_same<BLOC_TYPE, block_pq2_0>::value &&
                             INTER_SIZE == 4 && NB_COLS == 4) {
            if (data_size != ggml_nbytes(t) || ggml_nrows(t) % 4 != 0) return false;
            const int64_t nb = t->ne[0] / QK_PQ2_0;
            const int64_t nrow = ggml_nrows(t);
            const int64_t full_st_rows = (ST_PANELS == 8) ? (nrow / ST_ROWS) * ST_ROWS : 0;
            const block_pq2_0x4 * src = (const block_pq2_0x4 *) t->data;
            block_pq2_0 * dst = (block_pq2_0 *) data;
            if constexpr (ST_PANELS == 8) {
                for (int64_t st_r = 0; st_r < full_st_rows; st_r += ST_ROWS) {
                    for (int64_t l = 0; l < nb; ++l) {
                        for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                            wukong_unpack_pq2_0x4(src++, dst + (st_r + pi * 4) * nb + l, nb);
                        }
                    }
                }
            }
            for (int64_t r = full_st_rows; r < nrow; r += 4) {
                for (int64_t l = 0; l < nb; ++l) wukong_unpack_pq2_0x4(src++, dst + r * nb + l, nb);
            }
            return true;
        } else if constexpr (PARAM_TYPE == GGML_TYPE_Q8_K && std::is_same<BLOC_TYPE, block_tq2_0>::value &&
                             INTER_SIZE == 4 && NB_COLS == 4) {
            if (data_size != ggml_nbytes(t) || ggml_nrows(t) % 4 != 0) return false;
            const int64_t nb = t->ne[0] / QK_K;
            const int64_t ngroups = ggml_nrows(t) / 4;
            const block_tq2_0x4 * src = (const block_tq2_0x4 *) t->data;
            block_tq2_0 * dst = (block_tq2_0 *) data;
            for (int64_t g = 0; g < ngroups; ++g) {
                for (int64_t l = 0; l < nb; ++l) wukong_unpack_tq2_0x4(src++, dst + (g * 4) * nb + l, nb);
            }
            return true;
        } else if constexpr (PARAM_TYPE == GGML_TYPE_Q8_0 && std::is_same<BLOC_TYPE, block_ptq1_0>::value &&
                             INTER_SIZE == 4 && NB_COLS == 4) {
            if (data_size != ggml_nbytes(t) || ggml_nrows(t) % 4 != 0) return false;
            const int64_t nb = t->ne[0] / QK_PTQ1_0;
            const int64_t ngroups = ggml_nrows(t) / 4;
            const block_ptq1_0x4 * src = (const block_ptq1_0x4 *) t->data;
            block_ptq1_0 * dst = (block_ptq1_0 *) data;
            for (int64_t g = 0; g < ngroups; ++g) {
                for (int64_t l = 0; l < nb; ++l) wukong_unpack_ptq1_0x4(src++, dst + (g * 4) * nb + l, nb);
            }
            return true;
        } else if constexpr (PARAM_TYPE == GGML_TYPE_Q8_K && std::is_same<BLOC_TYPE, block_tq1_0>::value &&
                             INTER_SIZE == 4 && NB_COLS == 4) {
            if (data_size != ggml_nbytes(t) || ggml_nrows(t) % 4 != 0) return false;
            const int64_t nb = t->ne[0] / QK_K;
            const int64_t ngroups = ggml_nrows(t) / 4;
            const block_tq1_0x4 * src = (const block_tq1_0x4 *) t->data;
            block_tq1_0 * dst = (block_tq1_0 *) data;
            for (int64_t g = 0; g < ngroups; ++g) {
                for (int64_t l = 0; l < nb; ++l) wukong_unpack_tq1_0x4(src++, dst + (g * 4) * nb + l, nb);
            }
            return true;
        } else if constexpr (PARAM_TYPE == GGML_TYPE_Q8_0 && std::is_same<BLOC_TYPE, block_q2_0>::value &&
                             INTER_SIZE == 8 && NB_COLS == 4) {
            if (data_size != ggml_nbytes(t) || ggml_nrows(t) % 4 != 0) return false;
            const int64_t nb = t->ne[0] / QK2_0;
            const int64_t ngroups = ggml_nrows(t) / 4;
            const block_q2_0x8 * src = (const block_q2_0x8 *) t->data;
            block_q2_0 * dst = (block_q2_0 *) data;
            for (int64_t g = 0; g < ngroups; ++g) {
                for (int64_t l = 0; l < nb; ++l) wukong_unpack_q2_0x8(src++, dst + (g * 4) * nb + l, nb);
            }
            return true;
        } else if constexpr (PARAM_TYPE == GGML_TYPE_Q8_0 && std::is_same<BLOC_TYPE, block_pq2_0>::value &&
                             INTER_SIZE == 8 && NB_COLS == 4) {
            if (data_size != ggml_nbytes(t) || ggml_nrows(t) % 4 != 0) return false;
            const int64_t nb = t->ne[0] / QK_PQ2_0;
            const int64_t ngroups = ggml_nrows(t) / 4;
            const block_pq2_0x8 * src = (const block_pq2_0x8 *) t->data;
            block_pq2_0 * dst = (block_pq2_0 *) data;
            for (int64_t g = 0; g < ngroups; ++g) {
                for (int64_t l = 0; l < nb; ++l) wukong_unpack_pq2_0x8(src++, dst + (g * 4) * nb + l, nb);
            }
            return true;
        }
        return false;
    }
};

// T-MAC-inspired bit-plane LUT tensor traits (16-row tile, zero memory expansion vs GGUF Q4_K / Q3_K).
template <typename BLOC_TYPE>
class tmac_tensor_traits : public tensor_traits_base {
    bool work_size(int n_threads, const struct ggml_tensor * op, size_t & size) override {
        switch (op->op) {
            case GGML_OP_MUL_MAT: {
                const int64_t ne10 = op->src[1]->ne[0];
                const int64_t ne11 = op->src[1]->ne[1];
                const int64_t ne12 = op->src[1]->ne[2];
                const int64_t ne13 = op->src[1]->ne[3];
                const int64_t nb   = ne10 / QK_K;
                const size_t q_bytes = ggml_row_size(GGML_TYPE_Q8_K, ne10) * (size_t) ne11 * ne12 * ne13;
                const size_t lut_bytes = (size_t) nb * sizeof(wukong_tmac_q8k_lut);
                size = q_bytes + lut_bytes + 64;
                GGML_UNUSED(n_threads);
                return true;
            }
            default:
                return false;
        }
    }

    bool compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op) override {
        if (op->op != GGML_OP_MUL_MAT) return false;
        const struct ggml_tensor * src0 = op->src[0];
        const struct ggml_tensor * src1 = op->src[1];
        struct ggml_tensor * dst = op;
        GGML_TENSOR_BINARY_OP_LOCALS

        const int ith = params->ith;
        const int nth = params->nth;
        const int64_t nb = ne10 / QK_K;
        const size_t q_bytes = ggml_row_size(GGML_TYPE_Q8_K, ne10);

        // Allocate quantized activation + LUT in wdata for ne11 == 1; multi-row falls back to per-row LUT.
        char * wdata = (char *) params->wdata;
        const size_t total_q = q_bytes * (size_t) ne11 * ne12 * ne13;
        GGML_ASSERT(params->wsize >= total_q + (size_t) nb * sizeof(wukong_tmac_q8k_lut));

        ggml_from_float_t from_float = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            for (int64_t i11 = ith; i11 < ne11; i11 += nth) {
                const float * sp = (const float *) ((const char *) src1->data + i11 * nb11 + i12 * nb12);
                void        * dp = wdata + (i12 * ne11 + i11) * q_bytes;
                from_float(sp, dp, ne10);
            }
        }
        wukong_tmac_q8k_lut * lut = (wukong_tmac_q8k_lut *) (wdata + ((total_q + 63) & ~size_t(63)));
        if (ne11 == 1 && ne12 == 1 && ne13 == 1) {
            ggml_barrier(params->threadpool);
            if (ith == 0) {
                wukong_tmac_build_lut_q8k((const block_q8_K *) wdata, (int) nb, lut);
            }
        }
        ggml_barrier(params->threadpool);

        const int64_t dr0 = ((ne01 + nth - 1) / nth + 15) / 16 * 16;
        const int64_t s0  = std::min<int64_t>(dr0 * ith, ne01);
        const int64_t e0  = std::min<int64_t>(s0 + dr0, ne01);
        if (s0 >= e0) return true;
        const int ncols = (int) (e0 - s0);
        const bool use_vpperm = ggml_cpu_has_xop();

        if (ne11 == 1 && ne12 == 1 && ne13 == 1) {
            if constexpr (std::is_same<BLOC_TYPE, block_q4_K>::value) {
                const block_tmac_q4_Kx16 * wx = (const block_tmac_q4_Kx16 *) src0->data + (size_t) (s0 / 16) * nb;
                wukong_tmac_gemv_q4_Kx16_simd((int) ne00, (float *) dst->data + s0, wx, (const block_q8_K *) wdata, lut, ncols, use_vpperm);
            } else {
                const block_tmac_q3_Kx16 * wx = (const block_tmac_q3_Kx16 *) src0->data + (size_t) (s0 / 16) * nb;
                wukong_tmac_gemv_q3_Kx16_simd((int) ne00, (float *) dst->data + s0, wx, (const block_q8_K *) wdata, lut, ncols, use_vpperm);
            }
        } else {
            std::vector<wukong_tmac_q8k_lut> row_lut((size_t) nb);
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    const block_q8_K * ap = (const block_q8_K *) (wdata + (i12 * ne11 + i11) * q_bytes);
                    wukong_tmac_build_lut_q8k(ap, (int) nb, row_lut.data());
                    float * dp = (float *) ((char *) dst->data + i11 * nb1 + i12 * nb2) + s0;
                    if constexpr (std::is_same<BLOC_TYPE, block_q4_K>::value) {
                        const block_tmac_q4_Kx16 * wx = (const block_tmac_q4_Kx16 *) src0->data + (size_t) (s0 / 16) * nb;
                        wukong_tmac_gemv_q4_Kx16_simd((int) ne00, dp, wx, ap, row_lut.data(), ncols, use_vpperm);
                    } else {
                        const block_tmac_q3_Kx16 * wx = (const block_tmac_q3_Kx16 *) src0->data + (size_t) (s0 / 16) * nb;
                        wukong_tmac_gemv_q3_Kx16_simd((int) ne00, dp, wx, ap, row_lut.data(), ncols, use_vpperm);
                    }
                }
            }
        }
        return true;
    }

    int64_t nb_cols() const override {
        return 16;
    }

    int repack(struct ggml_tensor * t, const void * data, size_t data_size) override {
        const int64_t nrow = ggml_nrows(t);
        const int64_t nb   = t->ne[0] / QK_K;
        if (nrow % 16 != 0) return -1;
        if constexpr (std::is_same<BLOC_TYPE, block_q4_K>::value) {
            GGML_ASSERT(data_size == (size_t) nrow * nb * sizeof(block_q4_K));
            const block_q4_K * src = (const block_q4_K *) data;
            block_tmac_q4_Kx16 * dst = (block_tmac_q4_Kx16 *) t->data;
            for (int64_t r = 0; r < nrow; r += 16) {
                for (int64_t l = 0; l < nb; ++l) {
                    wukong_tmac_pack_q4_Kx16(src + r * nb + l, nb, dst++);
                }
            }
            return 0;
        } else {
            GGML_ASSERT(data_size == (size_t) nrow * nb * sizeof(block_q3_K));
            const block_q3_K * src = (const block_q3_K *) data;
            block_tmac_q3_Kx16 * dst = (block_tmac_q3_Kx16 *) t->data;
            for (int64_t r = 0; r < nrow; r += 16) {
                for (int64_t l = 0; l < nb; ++l) {
                    wukong_tmac_pack_q3_Kx16(src + r * nb + l, nb, dst++);
                }
            }
            return 0;
        }
    }

    bool to_native(const struct ggml_tensor * t, void * data, size_t data_size) const override {
        const int64_t nrow = ggml_nrows(t);
        const int64_t nb   = t->ne[0] / QK_K;
        if (data_size != ggml_nbytes(t) || nrow % 16 != 0) return false;
        if constexpr (std::is_same<BLOC_TYPE, block_q4_K>::value) {
            const block_tmac_q4_Kx16 * src = (const block_tmac_q4_Kx16 *) t->data;
            block_q4_K * dst = (block_q4_K *) data;
            for (int64_t r = 0; r < nrow; r += 16) {
                for (int64_t l = 0; l < nb; ++l) {
                    wukong_tmac_unpack_q4_Kx16(src++, dst + r * nb + l, nb);
                }
            }
            return true;
        } else {
            const block_tmac_q3_Kx16 * src = (const block_tmac_q3_Kx16 *) t->data;
            block_q3_K * dst = (block_q3_K *) data;
            for (int64_t r = 0; r < nrow; r += 16) {
                for (int64_t l = 0; l < nb; ++l) {
                    wukong_tmac_unpack_q3_Kx16(src++, dst + r * nb + l, nb);
                }
            }
            return true;
        }
    }
};

// Strategy C: Native XOP VPPERM C-27 (3^3=27) & C-16 (4^2=16) x16 LUT tensor traits
template <typename BLOC_TYPE, int64_t ST_PANELS = 1>
class ternary_tmac_tensor_traits : public tensor_traits_base {
    static constexpr int64_t ST_ROWS = ST_PANELS * 16;
    static constexpr bool is_ptq1 = std::is_same<BLOC_TYPE, block_ptq1_0>::value;
    static constexpr bool is_tq1  = std::is_same<BLOC_TYPE, block_tq1_0>::value;
    static constexpr bool is_q2   = std::is_same<BLOC_TYPE, block_q2_0>::value;
    static constexpr bool is_pq2  = std::is_same<BLOC_TYPE, block_pq2_0>::value;
    static constexpr bool is_tq2  = std::is_same<BLOC_TYPE, block_tq2_0>::value;
    static constexpr bool uses_q8_0 = (is_ptq1 || is_q2 || is_pq2);
    static constexpr bool is_c27    = (is_ptq1 || is_tq1);

    static constexpr int64_t qk_w() {
        if constexpr (is_q2) return QK2_0;
        if constexpr (is_pq2 || is_ptq1) return QK_PQ2_0;
        return QK_K;
    }

    static constexpr size_t packed_block_bytes_x16() {
        if constexpr (is_ptq1) return sizeof(block_ptq1_0_c27x16);
        if constexpr (is_tq1)  return sizeof(block_tq1_0_c27x16);
        if constexpr (is_q2)   return sizeof(block_q2_0_c16x16);
        if constexpr (is_pq2)  return sizeof(block_pq2_0_c16x16);
        return sizeof(block_tq2_0_c16x16);
    }

    static size_t lut_stride_for_k(int64_t ne00) {
        size_t base = 0;
        if constexpr (is_ptq1)      base = (size_t) (ne00 / QK_PTQ1_0) * 44;
        else if constexpr (is_tq1)  base = (size_t) (ne00 / QK_K) * 86;
        else if constexpr (is_q2)   base = (size_t) (ne00 / QK2_0) * 32;
        else if constexpr (is_pq2)  base = (size_t) (ne00 / QK_PQ2_0) * 64;
        else                        base = (size_t) (ne00 / QK_K) * 128;
        if (ggml_topology_gdn_stride_pad_enabled()) {
            const size_t elem_sz = is_c27 ? sizeof(wukong_c27_triplet_lut) : sizeof(wukong_c16_pair_lut);
            const size_t cf_bytes = ggml_topology_conflict_free_stride(base * elem_sz, elem_sz);
            return cf_bytes / elem_sz;
        }
        return base;
    }

  public:
    size_t repacked_row_bytes(const struct ggml_tensor * t) const override {
        const int64_t nb = t->ne[0] / qk_w();
        return (size_t) nb * (packed_block_bytes_x16() / 16);
    }

    int64_t nb_cols() const override {
        return 16;
    }

    int64_t super_tile_rows() const override {
        return ST_PANELS > 1 ? ST_ROWS : 16;
    }

    bool work_size(int n_threads, const struct ggml_tensor * op, size_t & size) override {
        GGML_UNUSED(n_threads);
        if (op->op != GGML_OP_MUL_MAT) return false;
        const int64_t ne10 = op->src[1]->ne[0];
        const int64_t ne11 = op->src[1]->ne[1];
        const int64_t ne12 = op->src[1]->ne[2];
        const int64_t ne13 = op->src[1]->ne[3];
        const enum ggml_type param_type = uses_q8_0 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q8_K;
        const size_t q_bytes = ggml_row_size(param_type, ne10) * (size_t) ne11 * ne12 * ne13;
        const size_t lut_elem_sz = is_c27 ? sizeof(wukong_c27_triplet_lut) : sizeof(wukong_c16_pair_lut);
        const size_t lut_rows = (size_t) std::min<int64_t>(ne11, 8);
        const size_t lut_bytes = lut_rows * lut_stride_for_k(ne10) * lut_elem_sz;
        size = q_bytes + lut_bytes + 64;
        wukong_vlut_try_work_size(op, size, ST_PANELS, true);
        return true;
    }

    bool compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op) override {
        if (op->op != GGML_OP_MUL_MAT) return false;
        if (wukong_vlut_try_mul_mat(params, op, ST_PANELS, is_c27, false, !is_c27)) {
            return true;
        }
        const struct ggml_tensor * src0 = op->src[0];
        const struct ggml_tensor * src1 = op->src[1];
        struct ggml_tensor * dst = op;
        GGML_TENSOR_BINARY_OP_LOCALS

        const int ith = params->ith;
        const int nth = params->nth;
        const enum ggml_type param_type = uses_q8_0 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q8_K;
        const size_t q_row_bytes = ggml_row_size(param_type, ne10);
        const size_t total_q     = q_row_bytes * (size_t) ne11 * ne12 * ne13;
        const size_t lut_stride  = lut_stride_for_k(ne10);
        const int64_t nb_w       = ne00 / qk_w();
        const int64_t nb_act     = ne10 / (uses_q8_0 ? QK8_0 : QK_K);

        const uint16_t node_plan = ggml_threadpool_cur_node_plan(params->threadpool, ith);
        void * src1_cache_ptr = (!params->use_ref && ne11 == 1 && ne12 == 1 && ne13 == 1)
            ? ggml_threadpool_get_src1_q_cache_worker(params->threadpool, ith, q_row_bytes)
            : nullptr;
        const bool src1_cache_store = (src1_cache_ptr != nullptr) && ((node_plan & GGML_NODE_PLAN_SRC1_CACHE_STORE) != 0);
        const bool src1_cache_load  = (src1_cache_ptr != nullptr) && ((node_plan & GGML_NODE_PLAN_SRC1_CACHE_LOAD)  != 0);

        char * wdata = (char *) params->wdata;
        const char * q_act_base = wdata;
        ggml_from_float_t from_float = ggml_get_type_traits_cpu(param_type)->from_float;
        if (src1_cache_load) {
            q_act_base = (const char *) src1_cache_ptr;
        } else if (src1_cache_store) {
            int slot = 0, local_ith = 0, local_nth = 1;
            if ((ggml_threadpool_numa_act_repl_enabled(params->threadpool) ||
                 ggml_threadpool_numa_col_split_enabled(params->threadpool)) &&
                ggml_threadpool_numa_local_rank(params->threadpool, ith, &slot, &local_ith, &local_nth)) {
                const int64_t bs_q = ggml_blck_size(param_type);
                const size_t nbw0 = ggml_type_size(param_type);
                const int64_t b0 = (local_ith * (ne10 / bs_q)) / local_nth;
                const int64_t b1 = ((local_ith + 1) * (ne10 / bs_q)) / local_nth;
                if (b1 > b0) {
                    from_float((const float *) ((const char *) src1->data + b0 * bs_q * nb10),
                               (char *) src1_cache_ptr + b0 * nbw0,
                               (b1 - b0) * bs_q);
                }
            } else if (ith == 0) {
                from_float((const float *) src1->data, src1_cache_ptr, ne10);
            }
            q_act_base = (const char *) src1_cache_ptr;
        } else {
            for (int64_t i13 = 0; i13 < ne13; ++i13) {
                for (int64_t i12 = 0; i12 < ne12; ++i12) {
                    for (int64_t i11 = ith; i11 < ne11; i11 += nth) {
                        const float * sp = (const float *) ((const char *) src1->data + i11 * nb11 + i12 * nb12 + i13 * nb13);
                        void        * dp = wdata + (((i13 * ne12 + i12) * ne11) + i11) * q_row_bytes;
                        from_float(sp, dp, ne10);
                    }
                }
            }
        }
        char * lut_raw = wdata + ((total_q + 63) & ~size_t(63));

        const char * steal_env = std::getenv("BEEHIVE_INTRA_NUMA_STEAL");
        const bool enable_intra_steal = !(steal_env && steal_env[0] == '0');
        int node_slot = 0, n_numa_nodes = 0;
        const bool use_numa_steal = enable_intra_steal && ne12 == 1 && ne13 == 1 && ne01 >= nth * ST_ROWS * 4 &&
                                    ggml_threadpool_numa_info(params->threadpool, ith, &node_slot, &n_numa_nodes) &&
                                    n_numa_nodes > 1;

        const int64_t dr0 = ((ne01 + nth - 1) / nth + ST_ROWS - 1) / ST_ROWS * ST_ROWS;
        const int64_t s0  = std::min<int64_t>(dr0 * ith, ne01);
        const int64_t e0  = std::min<int64_t>(s0 + dr0, ne01);
        const int lmhead_stream = (ne01 >= 32768 && ggml_topology_lmhead_stream_enabled()) ? 1 : 0;

        auto run_chunk = [&](int64_t col0, int64_t col1, int64_t i13, int64_t i12, int64_t r0, int nr_chunk) {
            const int ncols = (int) (col1 - col0);
            if (ncols <= 0) return;
            const char * ap_base = q_act_base + (((i13 * ne12 + i12) * ne11) + r0) * q_row_bytes;
            float * dp_base = (float *) ((char *) dst->data + r0 * nb1 + i12 * nb2 + i13 * nb3) + col0;
            const size_t bs = nb1 / sizeof(float);

            if constexpr (is_ptq1) {
                const block_ptq1_0_c27x16 * wx = (const block_ptq1_0_c27x16 *) src0->data + (size_t) (col0 / 16) * nb_w;
                const wukong_c27_triplet_lut * luts = (const wukong_c27_triplet_lut *) lut_raw;
                if constexpr (ST_PANELS == 4) {
                    if (nr_chunk == 1) {
                        wukong_c27_gemv_ptq1_0_x16_st4((int) ne00, dp_base, wx, (const block_q8_0 *) ap_base, luts, ncols, lmhead_stream);
                    } else {
                        wukong_c27_gemm_ptq1_0_x16_st4((int) ne00, dp_base, bs, wx, (const block_q8_0 *) ap_base, (size_t) nb_act, luts, lut_stride, nr_chunk, ncols);
                    }
                } else {
                    if (nr_chunk == 1) {
                        wukong_c27_gemv_ptq1_0_x16((int) ne00, dp_base, wx, (const block_q8_0 *) ap_base, luts, ncols);
                    } else {
                        wukong_c27_gemm_ptq1_0_x16((int) ne00, dp_base, bs, wx, (const block_q8_0 *) ap_base, (size_t) nb_act, luts, lut_stride, nr_chunk, ncols);
                    }
                }
            } else if constexpr (is_tq1) {
                const block_tq1_0_c27x16 * wx = (const block_tq1_0_c27x16 *) src0->data + (size_t) (col0 / 16) * nb_w;
                const wukong_c27_triplet_lut * luts = (const wukong_c27_triplet_lut *) lut_raw;
                if constexpr (ST_PANELS == 4) {
                    if (nr_chunk == 1) {
                        wukong_c27_gemv_tq1_0_x16_st4((int) ne00, dp_base, wx, (const block_q8_K *) ap_base, luts, ncols, lmhead_stream);
                    } else {
                        wukong_c27_gemm_tq1_0_x16_st4((int) ne00, dp_base, bs, wx, (const block_q8_K *) ap_base, (size_t) nb_act, luts, lut_stride, nr_chunk, ncols);
                    }
                } else {
                    if (nr_chunk == 1) {
                        wukong_c27_gemv_tq1_0_x16((int) ne00, dp_base, wx, (const block_q8_K *) ap_base, luts, ncols);
                    } else {
                        wukong_c27_gemm_tq1_0_x16((int) ne00, dp_base, bs, wx, (const block_q8_K *) ap_base, (size_t) nb_act, luts, lut_stride, nr_chunk, ncols);
                    }
                }
            } else if constexpr (is_q2) {
                const block_q2_0_c16x16 * wx = (const block_q2_0_c16x16 *) src0->data + (size_t) (col0 / 16) * nb_w;
                const wukong_c16_pair_lut * luts = (const wukong_c16_pair_lut *) lut_raw;
                if constexpr (ST_PANELS == 4) {
                    if (nr_chunk == 1) {
                        wukong_c16_gemv_q2_0_x16_st4((int) ne00, dp_base, wx, (const block_q8_0 *) ap_base, luts, ncols, lmhead_stream);
                    } else {
                        wukong_c16_gemm_q2_0_x16_st4((int) ne00, dp_base, bs, wx, (const block_q8_0 *) ap_base, (size_t) nb_act, luts, lut_stride, nr_chunk, ncols);
                    }
                } else {
                    if (nr_chunk == 1) {
                        wukong_c16_gemv_q2_0_x16((int) ne00, dp_base, wx, (const block_q8_0 *) ap_base, luts, ncols);
                    } else {
                        wukong_c16_gemm_q2_0_x16((int) ne00, dp_base, bs, wx, (const block_q8_0 *) ap_base, (size_t) nb_act, luts, lut_stride, nr_chunk, ncols);
                    }
                }
            } else if constexpr (is_pq2) {
                const block_pq2_0_c16x16 * wx = (const block_pq2_0_c16x16 *) src0->data + (size_t) (col0 / 16) * nb_w;
                const wukong_c16_pair_lut * luts = (const wukong_c16_pair_lut *) lut_raw;
                if constexpr (ST_PANELS == 4) {
                    if (nr_chunk == 1) {
                        wukong_c16_gemv_pq2_0_x16_st4((int) ne00, dp_base, wx, (const block_q8_0 *) ap_base, luts, ncols, lmhead_stream);
                    } else {
                        wukong_c16_gemm_pq2_0_x16_st4((int) ne00, dp_base, bs, wx, (const block_q8_0 *) ap_base, (size_t) nb_act, luts, lut_stride, nr_chunk, ncols);
                    }
                } else {
                    if (nr_chunk == 1) {
                        wukong_c16_gemv_pq2_0_x16((int) ne00, dp_base, wx, (const block_q8_0 *) ap_base, luts, ncols);
                    } else {
                        wukong_c16_gemm_pq2_0_x16((int) ne00, dp_base, bs, wx, (const block_q8_0 *) ap_base, (size_t) nb_act, luts, lut_stride, nr_chunk, ncols);
                    }
                }
            } else {
                const block_tq2_0_c16x16 * wx = (const block_tq2_0_c16x16 *) src0->data + (size_t) (col0 / 16) * nb_w;
                const wukong_c16_pair_lut * luts = (const wukong_c16_pair_lut *) lut_raw;
                if constexpr (ST_PANELS == 4) {
                    if (nr_chunk == 1) {
                        wukong_c16_gemv_tq2_0_x16_st4((int) ne00, dp_base, wx, (const block_q8_K *) ap_base, luts, ncols, lmhead_stream);
                    } else {
                        wukong_c16_gemm_tq2_0_x16_st4((int) ne00, dp_base, bs, wx, (const block_q8_K *) ap_base, (size_t) nb_act, luts, lut_stride, nr_chunk, ncols);
                    }
                } else {
                    if (nr_chunk == 1) {
                        wukong_c16_gemv_tq2_0_x16((int) ne00, dp_base, wx, (const block_q8_K *) ap_base, luts, ncols);
                    } else {
                        wukong_c16_gemm_tq2_0_x16((int) ne00, dp_base, bs, wx, (const block_q8_K *) ap_base, (size_t) nb_act, luts, lut_stride, nr_chunk, ncols);
                    }
                }
            }
        };

        for (int64_t i13 = 0; i13 < ne13; ++i13) {
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            for (int64_t r0 = 0; r0 < ne11; r0 += 8) {
                const int nr_chunk = (int) std::min<int64_t>(8, ne11 - r0);
                if (!src1_cache_load) {
                    ggml_barrier(params->threadpool);
                }
                for (int t = ith; t < nr_chunk; t += nth) {
                    const char * ap = q_act_base + (((i13 * ne12 + i12) * ne11) + r0 + t) * q_row_bytes;
                    if constexpr (is_c27) {
                        wukong_c27_triplet_lut * dst_lut = (wukong_c27_triplet_lut *) lut_raw + (size_t) t * lut_stride;
                        if constexpr (uses_q8_0) {
                            wukong_c27_build_lut_q8_0((const block_q8_0 *) ap, (int) nb_act, dst_lut);
                        } else {
                            wukong_c27_build_lut_q8_K((const block_q8_K *) ap, (int) nb_act, dst_lut);
                        }
                    } else {
                        wukong_c16_pair_lut * dst_lut = (wukong_c16_pair_lut *) lut_raw + (size_t) t * lut_stride;
                        if constexpr (uses_q8_0) {
                            wukong_c16_build_lut_q8_0((const block_q8_0 *) ap, (int) nb_act, dst_lut);
                        } else {
                            wukong_c16_build_lut_q8_K((const block_q8_K *) ap, (int) nb_act, dst_lut);
                        }
                    }
                }
                ggml_barrier(params->threadpool);

                if (use_numa_steal) {
                    const int mm_seq = ggml_threadpool_next_mm_seq(params->threadpool, ith);
                    const int n_sub  = 4;
                    const int64_t dr0_worker = (ne01 + nth - 1) / nth;
                    ggml_threadpool_numa_steal_init(params->threadpool, ith, mm_seq, n_sub);
                    int owner = ith;
                    int sub   = 0;
                    while ((sub = ggml_threadpool_numa_steal_next(params->threadpool, ith, mm_seq, &owner)) >= 0) {
                        int64_t w_start = dr0_worker * owner;
                        int64_t w_end   = std::min<int64_t>(w_start + dr0_worker, ne01);
                        w_start = (w_start % ST_ROWS) ? w_start + ST_ROWS - (w_start % ST_ROWS) : w_start;
                        w_end   = (w_end   % ST_ROWS) ? w_end   + ST_ROWS - (w_end   % ST_ROWS) : w_end;
                        w_end   = std::min<int64_t>(w_end, ne01);
                        if (w_start >= w_end) continue;
                        const int64_t n_tiles   = (w_end - w_start + ST_ROWS - 1) / ST_ROWS;
                        const int64_t sub_tiles = (n_tiles + n_sub - 1) / n_sub;
                        const int64_t c0 = w_start + (int64_t) sub * sub_tiles * ST_ROWS;
                        const int64_t c1 = std::min<int64_t>(c0 + sub_tiles * ST_ROWS, w_end);
                        if (c0 < c1) run_chunk(c0, c1, i13, i12, r0, nr_chunk);
                    }
                } else if (s0 < e0) {
                    run_chunk(s0, e0, i13, i12, r0, nr_chunk);
                }
            }
        }
        }
        return true;
    }

    int repack(struct ggml_tensor * t, const void * data, size_t data_size) override {
        const int64_t nrow = ggml_nrows(t);
        const int64_t nb   = t->ne[0] / qk_w();
        if (nrow % ST_ROWS != 0) return -1;
        GGML_LOG_DEBUG("repack: repack tensor %s with %s_c%dx16_st%d\n", t->name, ggml_type_name(t->type), is_c27 ? 27 : 16, (int) ST_PANELS);
        GGML_ASSERT(data_size == (size_t) nrow * nb * sizeof(BLOC_TYPE));
        const BLOC_TYPE * src = (const BLOC_TYPE *) data;
        if constexpr (is_ptq1) {
            block_ptq1_0_c27x16 * dst = (block_ptq1_0_c27x16 *) t->data;
            for (int64_t r = 0; r < nrow; r += ST_ROWS) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                        wukong_pack_ptq1_0_c27x16(src + (r + pi * 16) * nb + l, nb, dst++);
                    }
                }
            }
        } else if constexpr (is_tq1) {
            block_tq1_0_c27x16 * dst = (block_tq1_0_c27x16 *) t->data;
            for (int64_t r = 0; r < nrow; r += ST_ROWS) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                        wukong_pack_tq1_0_c27x16(src + (r + pi * 16) * nb + l, nb, dst++);
                    }
                }
            }
        } else if constexpr (is_q2) {
            block_q2_0_c16x16 * dst = (block_q2_0_c16x16 *) t->data;
            for (int64_t r = 0; r < nrow; r += ST_ROWS) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                        wukong_pack_q2_0_c16x16(src + (r + pi * 16) * nb + l, nb, dst++);
                    }
                }
            }
        } else if constexpr (is_pq2) {
            block_pq2_0_c16x16 * dst = (block_pq2_0_c16x16 *) t->data;
            for (int64_t r = 0; r < nrow; r += ST_ROWS) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                        wukong_pack_pq2_0_c16x16(src + (r + pi * 16) * nb + l, nb, dst++);
                    }
                }
            }
        } else {
            block_tq2_0_c16x16 * dst = (block_tq2_0_c16x16 *) t->data;
            for (int64_t r = 0; r < nrow; r += ST_ROWS) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                        wukong_pack_tq2_0_c16x16(src + (r + pi * 16) * nb + l, nb, dst++);
                    }
                }
            }
        }
        wukong_vlut_try_register_sidecar(t, data, data_size);
        return 0;
    }

    bool to_native(const struct ggml_tensor * t, void * data, size_t data_size) const override {
        const int64_t nrow = ggml_nrows(t);
        const int64_t nb   = t->ne[0] / qk_w();
        if (data_size != ggml_nbytes(t) || nrow % ST_ROWS != 0) return false;
        BLOC_TYPE * dst = (BLOC_TYPE *) data;
        if constexpr (is_ptq1) {
            const block_ptq1_0_c27x16 * src = (const block_ptq1_0_c27x16 *) t->data;
            for (int64_t r = 0; r < nrow; r += ST_ROWS) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                        wukong_unpack_ptq1_0_c27x16(src++, dst + (r + pi * 16) * nb + l, nb);
                    }
                }
            }
        } else if constexpr (is_tq1) {
            const block_tq1_0_c27x16 * src = (const block_tq1_0_c27x16 *) t->data;
            for (int64_t r = 0; r < nrow; r += ST_ROWS) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                        wukong_unpack_tq1_0_c27x16(src++, dst + (r + pi * 16) * nb + l, nb);
                    }
                }
            }
        } else if constexpr (is_q2) {
            const block_q2_0_c16x16 * src = (const block_q2_0_c16x16 *) t->data;
            for (int64_t r = 0; r < nrow; r += ST_ROWS) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                        wukong_unpack_q2_0_c16x16(src++, dst + (r + pi * 16) * nb + l, nb);
                    }
                }
            }
        } else if constexpr (is_pq2) {
            const block_pq2_0_c16x16 * src = (const block_pq2_0_c16x16 *) t->data;
            for (int64_t r = 0; r < nrow; r += ST_ROWS) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                        wukong_unpack_pq2_0_c16x16(src++, dst + (r + pi * 16) * nb + l, nb);
                    }
                }
            }
        } else {
            const block_tq2_0_c16x16 * src = (const block_tq2_0_c16x16 *) t->data;
            for (int64_t r = 0; r < nrow; r += ST_ROWS) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                        wukong_unpack_tq2_0_c16x16(src++, dst + (r + pi * 16) * nb + l, nb);
                    }
                }
            }
        }
        return true;
    }
};

// Geometric C-14: Canonical Antipodal x16 LUT tensor traits (STRICTLY for PTQ1_0, TQ1_0, TQ2_0 ONLY)
enum wukong_c14_variant {
    WUKONG_C14_VARIANT_PSIGNW = 0,
    WUKONG_C14_VARIANT_XOR    = 1,
    WUKONG_C14_VARIANT_VPCMOV = 2,
    WUKONG_C14_VARIANT_GEO    = 3,
};

struct wukong_c14_dual_entry {
    void * c14_ptr = nullptr;
    size_t bytes   = 0;
};

static std::mutex & wukong_c14_dual_mutex() {
    static std::mutex mu;
    return mu;
}

static std::unordered_map<const void *, wukong_c14_dual_entry> & wukong_c14_dual_map() {
    static std::unordered_map<const void *, wukong_c14_dual_entry> m;
    return m;
}

static size_t & wukong_c14_dual_bytes_used() {
    static size_t used = 0;
    return used;
}

static void * wukong_c14_dual_lookup(const void * c27_ptr) {
    std::lock_guard<std::mutex> lk(wukong_c14_dual_mutex());
    auto & m = wukong_c14_dual_map();
    auto it = m.find(c27_ptr);
    return (it != m.end()) ? it->second.c14_ptr : nullptr;
}

static void wukong_c14_dual_register(const void * c27_ptr, void * c14_ptr, size_t bytes) {
    std::lock_guard<std::mutex> lk(wukong_c14_dual_mutex());
    auto & m = wukong_c14_dual_map();
    auto & used = wukong_c14_dual_bytes_used();
    auto it = m.find(c27_ptr);
    if (it != m.end()) {
        if (it->second.c14_ptr) {
            ggml_aligned_free(it->second.c14_ptr, it->second.bytes);
            used -= it->second.bytes;
        }
        it->second.c14_ptr = c14_ptr;
        it->second.bytes   = bytes;
        used += bytes;
    } else {
        m.emplace(c27_ptr, wukong_c14_dual_entry{c14_ptr, bytes});
        used += bytes;
    }
}

static void wukong_c14_dual_release_range(const void * base, size_t size) {
    if (!base || size == 0) return;
    const uintptr_t lo = (uintptr_t) base;
    const uintptr_t hi = lo + size;
    std::lock_guard<std::mutex> lk(wukong_c14_dual_mutex());
    auto & m = wukong_c14_dual_map();
    auto & used = wukong_c14_dual_bytes_used();
    for (auto it = m.begin(); it != m.end(); ) {
        const uintptr_t p = (uintptr_t) it->first;
        if (p >= lo && p < hi) {
            if (it->second.c14_ptr) {
                ggml_aligned_free(it->second.c14_ptr, it->second.bytes);
                used = (used >= it->second.bytes) ? (used - it->second.bytes) : 0;
            }
            it = m.erase(it);
        } else {
            ++it;
        }
    }
}

// Vec-LUT streamed 1-to-N lookup sidecar for batched prefill / verification GEMM (P0-C)
enum beehive_vlut_mode_e {
    BEEHIVE_VLUT_MODE_OFF   = 0,
    BEEHIVE_VLUT_MODE_X16   = 1,
    BEEHIVE_VLUT_MODE_TILED = 2,
};

static beehive_vlut_mode_e beehive_vlut_mode() {
    const char * env = std::getenv("BEEHIVE_VLUT");
    if (!env || !*env || std::strcmp(env, "auto") == 0 || std::strcmp(env, "1") == 0 ||
        std::strcmp(env, "on") == 0 || std::strcmp(env, "tiled") == 0) {
        return BEEHIVE_VLUT_MODE_TILED;
    }
    if (std::strcmp(env, "x16") == 0) {
        return BEEHIVE_VLUT_MODE_X16;
    }
    return BEEHIVE_VLUT_MODE_OFF;
}

static size_t beehive_vlut_dual_budget_bytes() {
    if (beehive_vlut_mode() != BEEHIVE_VLUT_MODE_TILED) return 0;
    const char * env = std::getenv("BEEHIVE_VLUT_DUAL_MB");
    if (env && *env) {
        const long mb = std::atol(env);
        return mb > 0 ? (size_t) mb * 1024u * 1024u : 0;
    }
    return (size_t) 1024u * 1024u * 1024u;
}

static int64_t beehive_vlut_min_m(enum ggml_type src_type) {
    const char * env = std::getenv("BEEHIVE_VLUT_MIN_M");
    if (env && *env) {
        const long m = std::atol(env);
        if (m > 0) return (int64_t) m;
    }
    if (src_type == GGML_TYPE_TQ1_0 || src_type == GGML_TYPE_TQ2_0) {
        return 16;
    }
    return 8;
}

struct wukong_vlut_dual_entry {
    void * vlut_ptr = nullptr;
    size_t bytes    = 0;
    enum wukong_vlut_encoding enc = WUKONG_VLUT_ENC_C14_TILED;
};

static std::mutex & wukong_vlut_dual_mutex() {
    static std::mutex mu;
    return mu;
}

static std::unordered_map<const void *, wukong_vlut_dual_entry> & wukong_vlut_dual_map() {
    static std::unordered_map<const void *, wukong_vlut_dual_entry> m;
    return m;
}

static size_t & wukong_vlut_dual_bytes_used() {
    static size_t used = 0;
    return used;
}

static bool wukong_vlut_dual_lookup(const void * key_ptr, wukong_vlut_dual_entry & out) {
    std::lock_guard<std::mutex> lk(wukong_vlut_dual_mutex());
    auto & m = wukong_vlut_dual_map();
    auto it = m.find(key_ptr);
    if (it == m.end() || !it->second.vlut_ptr) return false;
    out = it->second;
    return true;
}

static void wukong_vlut_dual_release_range(const void * base, size_t size) {
    if (!base || size == 0) return;
    const uintptr_t lo = (uintptr_t) base;
    const uintptr_t hi = lo + size;
    std::lock_guard<std::mutex> lk(wukong_vlut_dual_mutex());
    auto & m = wukong_vlut_dual_map();
    auto & used = wukong_vlut_dual_bytes_used();
    for (auto it = m.begin(); it != m.end(); ) {
        const uintptr_t p = (uintptr_t) it->first;
        if (p >= lo && p < hi) {
            if (it->second.vlut_ptr) {
                ggml_aligned_free(it->second.vlut_ptr, it->second.bytes);
                used = (used >= it->second.bytes) ? (used - it->second.bytes) : 0;
            }
            it = m.erase(it);
        } else {
            ++it;
        }
    }
}

static void wukong_vlut_try_register_sidecar(const struct ggml_tensor * t, const void * data, size_t data_size) {
    if (!t || !data || data_size == 0) return;
    const size_t budget = beehive_vlut_dual_budget_bytes();
    if (budget == 0 || ggml_n_dims(t) != 2 || t->ne[1] >= 32768 || (t->ne[1] % 64) != 0 || (t->ne[0] % 32) != 0) {
        return;
    }
    enum wukong_vlut_encoding enc;
    if (t->type == GGML_TYPE_PTQ1_0 || t->type == GGML_TYPE_TQ1_0 || t->type == GGML_TYPE_TQ2_0) {
        const char * venc = std::getenv("BEEHIVE_VLUT_ENC");
        enc = (venc && std::strcmp(venc, "c14") == 0) ? WUKONG_VLUT_ENC_C14_TILED : WUKONG_VLUT_ENC_C27_TILED;
    } else if (t->type == GGML_TYPE_PQ2_0 || t->type == GGML_TYPE_Q2_0) {
        enc = WUKONG_VLUT_ENC_C16_TILED;
    } else {
        return;
    }
    if (!wukong_vlut_supports_type(t->type, enc)) return;
    const size_t sidecar_bytes = wukong_vlut_packed_size(t->type, enc, t->ne[1], t->ne[0]);
    if (sidecar_bytes == 0) return;
    {
        std::lock_guard<std::mutex> lk(wukong_vlut_dual_mutex());
        if (wukong_vlut_dual_bytes_used() + sidecar_bytes > budget) {
            return;
        }
    }
    void * sidecar = ggml_aligned_malloc(sidecar_bytes);
    if (!sidecar) return;
    if (wukong_vlut_pack(t->type, enc, data, data_size, sidecar, sidecar_bytes, t->ne[1], t->ne[0]) != 0) {
        ggml_aligned_free(sidecar, sidecar_bytes);
        return;
    }
    if (ggml_topology_numa_shard_enabled() && sidecar_bytes >= 65536) {
        ggml_topology_bind_tensor_numa_shards_ex(sidecar, t->ne[1], sidecar_bytes / (size_t) t->ne[1], 64, 64);
    }
    std::lock_guard<std::mutex> lk(wukong_vlut_dual_mutex());
    auto & m = wukong_vlut_dual_map();
    auto & used = wukong_vlut_dual_bytes_used();
    auto it = m.find(t->data);
    if (it != m.end()) {
        if (it->second.vlut_ptr) {
            ggml_aligned_free(it->second.vlut_ptr, it->second.bytes);
            used -= it->second.bytes;
        }
        it->second = wukong_vlut_dual_entry{sidecar, sidecar_bytes, enc};
    } else {
        m.emplace(t->data, wukong_vlut_dual_entry{sidecar, sidecar_bytes, enc});
    }
    used += sidecar_bytes;
}

static bool wukong_vlut_eligible_op(const struct ggml_tensor * op) {
    if (!op || op->op != GGML_OP_MUL_MAT || op->src[2] != nullptr) return false;
    if (beehive_vlut_mode() == BEEHIVE_VLUT_MODE_OFF) return false;
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    if (!src0 || !src1) return false;
    if (ggml_n_dims(src0) != 2 || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    if (src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
    if (src1->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
    if (op->nb[1] != (size_t) src0->ne[1] * sizeof(float)) return false;
    if (src1->ne[1] < beehive_vlut_min_m(src0->type)) return false;
    return src0->type == GGML_TYPE_PTQ1_0 || src0->type == GGML_TYPE_TQ1_0 ||
           src0->type == GGML_TYPE_TQ2_0 || src0->type == GGML_TYPE_PQ2_0 || src0->type == GGML_TYPE_Q2_0;
}

static bool wukong_vlut_try_work_size(const struct ggml_tensor * op, size_t & size, int64_t st_panels, bool x16_avail) {
    if (!wukong_vlut_eligible_op(op)) return false;
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    wukong_vlut_dual_entry entry;
    bool have_vlut = wukong_vlut_dual_lookup(src0->data, entry);
    if (!have_vlut && beehive_vlut_mode() == BEEHIVE_VLUT_MODE_X16 && x16_avail && st_panels == 1) {
        have_vlut = true;
        entry.enc = (src0->type == GGML_TYPE_PQ2_0 || src0->type == GGML_TYPE_Q2_0 || src0->type == GGML_TYPE_TQ2_0)
            ? WUKONG_VLUT_ENC_C16_X16
            : WUKONG_VLUT_ENC_C27_X16;
    }
    if (!have_vlut) return false;
    const enum wukong_vlut_act_type act_type = wukong_vlut_default_act_type(src0->type);
    const int tile_m = wukong_vlut_select_tile_m(src1->ne[1], entry.enc);
    const size_t act_bytes = wukong_vlut_act_size(act_type, src1->ne[1], src1->ne[0], tile_m) + 64;
    if (act_bytes > size) size = act_bytes;
    return true;
}

static bool wukong_vlut_try_mul_mat(
        struct ggml_compute_params * params,
        struct ggml_tensor * op,
        int64_t st_panels,
        bool is_x16_c27,
        bool is_x16_c14,
        bool is_x16_c16) {
    if (params->use_ref || !wukong_vlut_eligible_op(op)) return false;
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    struct ggml_tensor * dst = op;
    wukong_vlut_dual_entry entry;
    const void * vx = nullptr;
    if (wukong_vlut_dual_lookup(src0->data, entry)) {
        vx = entry.vlut_ptr;
    } else if (beehive_vlut_mode() == BEEHIVE_VLUT_MODE_X16 && st_panels == 1) {
        if (is_x16_c14 && (src0->type == GGML_TYPE_PTQ1_0 || src0->type == GGML_TYPE_TQ1_0 || src0->type == GGML_TYPE_TQ2_0)) {
            entry.enc = WUKONG_VLUT_ENC_C14_X16;
            vx = src0->data;
        } else if (is_x16_c27 && (src0->type == GGML_TYPE_PTQ1_0 || src0->type == GGML_TYPE_TQ1_0)) {
            entry.enc = WUKONG_VLUT_ENC_C27_X16;
            vx = src0->data;
        } else if (is_x16_c16 && (src0->type == GGML_TYPE_PQ2_0 || src0->type == GGML_TYPE_Q2_0 || src0->type == GGML_TYPE_TQ2_0)) {
            entry.enc = WUKONG_VLUT_ENC_C16_X16;
            vx = src0->data;
        }
    }
    if (!vx) return false;

    const enum wukong_vlut_act_type act_type = wukong_vlut_default_act_type(src0->type);
    const int tile_m = wukong_vlut_select_tile_m(src1->ne[1], entry.enc);
    const size_t need_bytes = wukong_vlut_act_size(act_type, src1->ne[1], src1->ne[0], tile_m);
    if (params->wsize < need_bytes) return false;

    const int ith = params->ith;
    const int nth = params->nth;
    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne11 = src1->ne[1];
    const int64_t align_cols = (entry.enc == WUKONG_VLUT_ENC_C14_X16 ||
                                entry.enc == WUKONG_VLUT_ENC_C27_X16 ||
                                entry.enc == WUKONG_VLUT_ENC_C16_X16) ? 16 : 64;

    wukong_vlut_quantize_act(
        act_type, (const float *) src1->data, src1->nb[1] / sizeof(float),
        params->wdata, ne11, ne00, tile_m, ith, nth);
    ggml_barrier(params->threadpool);

    const int64_t dr0 = ((ne01 + nth - 1) / nth + align_cols - 1) / align_cols * align_cols;
    const int64_t s0  = std::min<int64_t>(dr0 * ith, ne01);
    const int64_t e0  = std::min<int64_t>(s0 + dr0, ne01);
    if (s0 < e0) {
        wukong_vlut_gemm(
            src0->type, entry.enc, act_type,
            ne00, (float *) dst->data, dst->nb[1] / sizeof(float),
            vx, params->wdata, ne11, ne01, s0, e0, tile_m, WUKONG_VLUT_SIGN_AUTO);
    }
    return true;
}

template <typename BLOC_TYPE, enum wukong_c14_variant Variant, int ST_PANELS = 1>
class ternary_c14_tensor_traits : public tensor_traits_base {
    static constexpr int64_t ST_ROWS = ST_PANELS * 16;
    static constexpr bool is_ptq1   = std::is_same<BLOC_TYPE, block_ptq1_0>::value;
    static constexpr bool is_tq1    = std::is_same<BLOC_TYPE, block_tq1_0>::value;
    static constexpr bool is_tq2    = std::is_same<BLOC_TYPE, block_tq2_0>::value;
    static_assert(is_ptq1 || is_tq1 || is_tq2,
                  "C-14 antipodal symmetry is strictly for PTQ1_0, TQ1_0, and TQ2_0 (never Q2_0/PQ2_0)");
    static_assert(ST_PANELS == 1 || (ST_PANELS == 4 && Variant == WUKONG_C14_VARIANT_PSIGNW),
                  "ST_PANELS=4 C-14 supertiling uses PSIGNW kernels");
    static constexpr bool uses_q8_0 = is_ptq1;

    static constexpr int64_t qk_w() {
        return is_ptq1 ? QK_PTQ1_0 : QK_K;
    }

    static constexpr size_t packed_block_bytes_x16() {
        if constexpr (is_ptq1) return sizeof(block_ptq1_0_c14x16);
        if constexpr (is_tq1)  return sizeof(block_tq1_0_c14x16);
        return sizeof(block_tq2_0_c14x16);
    }

    static size_t lut_stride_for_k(int64_t ne00) {
        size_t base = 0;
        if constexpr (is_ptq1) base = (size_t) (ne00 / QK_PTQ1_0) * 44;
        else                   base = (size_t) (ne00 / QK_K) * 86;
        if (ggml_topology_gdn_stride_pad_enabled()) {
            const size_t cf_bytes = ggml_topology_conflict_free_stride(
                base * sizeof(wukong_c14_triplet_lut), sizeof(wukong_c14_triplet_lut));
            return cf_bytes / sizeof(wukong_c14_triplet_lut);
        }
        return base;
    }

  public:
    size_t repacked_row_bytes(const struct ggml_tensor * t) const override {
        const int64_t nb = t->ne[0] / qk_w();
        return (size_t) nb * (packed_block_bytes_x16() / 16);
    }

    int64_t nb_cols() const override {
        return 16;
    }

    int64_t super_tile_rows() const override {
        return ST_PANELS > 1 ? ST_ROWS : 16;
    }

    bool work_size(int n_threads, const struct ggml_tensor * op, size_t & size) override {
        GGML_UNUSED(n_threads);
        if (op->op != GGML_OP_MUL_MAT) return false;
        const int64_t ne10 = op->src[1]->ne[0];
        const int64_t ne11 = op->src[1]->ne[1];
        const int64_t ne12 = op->src[1]->ne[2];
        const int64_t ne13 = op->src[1]->ne[3];
        const enum ggml_type param_type = uses_q8_0 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q8_K;
        const size_t q_bytes = ggml_row_size(param_type, ne10) * (size_t) ne11 * ne12 * ne13;
        const size_t lut_rows = (Variant == WUKONG_C14_VARIANT_GEO && ne11 == 1 && ne12 == 1 && ne13 == 1)
            ? 0
            : (size_t) std::min<int64_t>(ne11, 8);
        const size_t lut_bytes = lut_rows * lut_stride_for_k(ne10) * sizeof(wukong_c14_triplet_lut);
        size = q_bytes + lut_bytes + 64;
        wukong_vlut_try_work_size(op, size, ST_PANELS, true);
        return true;
    }

    bool compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op) override {
        if (op->op != GGML_OP_MUL_MAT) return false;
        if (wukong_vlut_try_mul_mat(params, op, ST_PANELS, false, true, false)) {
            return true;
        }
        const struct ggml_tensor * src0 = op->src[0];
        const struct ggml_tensor * src1 = op->src[1];
        struct ggml_tensor * dst = op;
        GGML_TENSOR_BINARY_OP_LOCALS

        const int ith = params->ith;
        const int nth = params->nth;
        const enum ggml_type param_type = uses_q8_0 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q8_K;
        const size_t q_row_bytes = ggml_row_size(param_type, ne10);
        const size_t total_q     = q_row_bytes * (size_t) ne11 * ne12 * ne13;
        const size_t lut_stride  = lut_stride_for_k(ne10);
        const int64_t nb_w       = ne00 / qk_w();
        const int64_t nb_act     = ne10 / (uses_q8_0 ? QK8_0 : QK_K);

        const uint16_t node_plan = ggml_threadpool_cur_node_plan(params->threadpool, ith);
        void * src1_cache_ptr = (!params->use_ref && ne11 == 1 && ne12 == 1 && ne13 == 1)
            ? ggml_threadpool_get_src1_q_cache_worker(params->threadpool, ith, q_row_bytes)
            : nullptr;
        const bool src1_cache_store = (src1_cache_ptr != nullptr) && ((node_plan & GGML_NODE_PLAN_SRC1_CACHE_STORE) != 0);
        const bool src1_cache_load  = (src1_cache_ptr != nullptr) && ((node_plan & GGML_NODE_PLAN_SRC1_CACHE_LOAD)  != 0);

        char * wdata = (char *) params->wdata;
        const char * q_act_base = wdata;
        ggml_from_float_t from_float = ggml_get_type_traits_cpu(param_type)->from_float;
        if (src1_cache_load) {
            q_act_base = (const char *) src1_cache_ptr;
        } else if (src1_cache_store) {
            int slot = 0, local_ith = 0, local_nth = 1;
            if ((ggml_threadpool_numa_act_repl_enabled(params->threadpool) ||
                 ggml_threadpool_numa_col_split_enabled(params->threadpool)) &&
                ggml_threadpool_numa_local_rank(params->threadpool, ith, &slot, &local_ith, &local_nth)) {
                const int64_t bs_q = ggml_blck_size(param_type);
                const size_t nbw0 = ggml_type_size(param_type);
                const int64_t b0 = (local_ith * (ne10 / bs_q)) / local_nth;
                const int64_t b1 = ((local_ith + 1) * (ne10 / bs_q)) / local_nth;
                if (b1 > b0) {
                    from_float((const float *) ((const char *) src1->data + b0 * bs_q * nb10),
                               (char *) src1_cache_ptr + b0 * nbw0,
                               (b1 - b0) * bs_q);
                }
            } else if (ith == 0) {
                from_float((const float *) src1->data, src1_cache_ptr, ne10);
            }
            q_act_base = (const char *) src1_cache_ptr;
        } else {
            for (int64_t i13 = 0; i13 < ne13; ++i13) {
                for (int64_t i12 = 0; i12 < ne12; ++i12) {
                    for (int64_t i11 = ith; i11 < ne11; i11 += nth) {
                        const float * sp = (const float *) ((const char *) src1->data + i11 * nb11 + i12 * nb12 + i13 * nb13);
                        void        * dp = wdata + (((i13 * ne12 + i12) * ne11) + i11) * q_row_bytes;
                        from_float(sp, dp, ne10);
                    }
                }
            }
        }
        char * lut_raw = wdata + ((total_q + 63) & ~size_t(63));

        const char * steal_env = std::getenv("BEEHIVE_INTRA_NUMA_STEAL");
        const bool enable_intra_steal = !(steal_env && steal_env[0] == '0');
        int node_slot = 0, n_numa_nodes = 0;
        const bool use_numa_steal = enable_intra_steal && ne12 == 1 && ne13 == 1 && ne01 >= nth * ST_ROWS * 4 &&
                                    ggml_threadpool_numa_info(params->threadpool, ith, &node_slot, &n_numa_nodes) &&
                                    n_numa_nodes > 1;

        const int64_t dr0 = ((ne01 + nth - 1) / nth + ST_ROWS - 1) / ST_ROWS * ST_ROWS;
        const int64_t s0  = std::min<int64_t>(dr0 * ith, ne01);
        const int64_t e0  = std::min<int64_t>(s0 + dr0, ne01);
        const int lmhead_stream = (ne01 >= 32768 && ggml_topology_lmhead_stream_enabled()) ? 1 : 0;

        auto run_chunk = [&](int64_t col0, int64_t col1, int64_t i13, int64_t i12, int64_t r0, int nr_chunk) {
            const int ncols = (int) (col1 - col0);
            if (ncols <= 0) return;
            const char * ap_base = q_act_base + (((i13 * ne12 + i12) * ne11) + r0) * q_row_bytes;
            float * dp_base = (float *) ((char *) dst->data + r0 * nb1 + i12 * nb2 + i13 * nb3) + col0;
            const size_t bs = nb1 / sizeof(float);
            const wukong_c14_triplet_lut * luts = (const wukong_c14_triplet_lut *) lut_raw;

            if constexpr (is_ptq1) {
                const block_ptq1_0_c14x16 * wx = (const block_ptq1_0_c14x16 *) src0->data + (size_t) (col0 / 16) * nb_w;
                if constexpr (ST_PANELS == 4) {
                    if (nr_chunk == 1) {
                        wukong_c14_psignw_gemv_ptq1_0_x16_st4((int) ne00, dp_base, wx, (const block_q8_0 *) ap_base, luts, ncols, lmhead_stream);
                    } else {
                        wukong_c14_psignw_gemm_ptq1_0_x16_st4((int) ne00, dp_base, bs, wx, (const block_q8_0 *) ap_base, (size_t) nb_act, luts, lut_stride, nr_chunk, ncols);
                    }
                } else if (nr_chunk == 1) {
                    if constexpr (Variant == WUKONG_C14_VARIANT_GEO) {
                        wukong_c14_geo_gemv_ptq1_0_x16((int) ne00, dp_base, wx, (const block_q8_0 *) ap_base, ncols);
                    } else if constexpr (Variant == WUKONG_C14_VARIANT_XOR) {
                        wukong_c14_xor_gemv_ptq1_0_x16((int) ne00, dp_base, wx, (const block_q8_0 *) ap_base, luts, ncols);
                    } else if constexpr (Variant == WUKONG_C14_VARIANT_VPCMOV) {
                        wukong_c14_vpcmov_gemv_ptq1_0_x16((int) ne00, dp_base, wx, (const block_q8_0 *) ap_base, luts, ncols);
                    } else {
                        wukong_c14_psignw_gemv_ptq1_0_x16((int) ne00, dp_base, wx, (const block_q8_0 *) ap_base, luts, ncols);
                    }
                } else {
                    if constexpr (Variant == WUKONG_C14_VARIANT_XOR) {
                        wukong_c14_xor_gemm_ptq1_0_x16((int) ne00, dp_base, bs, wx, (const block_q8_0 *) ap_base, (size_t) nb_act, luts, lut_stride, nr_chunk, ncols);
                    } else if constexpr (Variant == WUKONG_C14_VARIANT_VPCMOV) {
                        wukong_c14_vpcmov_gemm_ptq1_0_x16((int) ne00, dp_base, bs, wx, (const block_q8_0 *) ap_base, (size_t) nb_act, luts, lut_stride, nr_chunk, ncols);
                    } else {
                        wukong_c14_psignw_gemm_ptq1_0_x16((int) ne00, dp_base, bs, wx, (const block_q8_0 *) ap_base, (size_t) nb_act, luts, lut_stride, nr_chunk, ncols);
                    }
                }
            } else if constexpr (is_tq1) {
                const block_tq1_0_c14x16 * wx = (const block_tq1_0_c14x16 *) src0->data + (size_t) (col0 / 16) * nb_w;
                if constexpr (ST_PANELS == 4) {
                    if (nr_chunk == 1) {
                        wukong_c14_psignw_gemv_tq1_0_x16_st4((int) ne00, dp_base, wx, (const block_q8_K *) ap_base, luts, ncols, lmhead_stream);
                    } else {
                        wukong_c14_psignw_gemm_tq1_0_x16_st4((int) ne00, dp_base, bs, wx, (const block_q8_K *) ap_base, (size_t) nb_act, luts, lut_stride, nr_chunk, ncols);
                    }
                } else if (nr_chunk == 1) {
                    if constexpr (Variant == WUKONG_C14_VARIANT_GEO) {
                        wukong_c14_geo_gemv_tq1_0_x16((int) ne00, dp_base, wx, (const block_q8_K *) ap_base, ncols);
                    } else if constexpr (Variant == WUKONG_C14_VARIANT_XOR) {
                        wukong_c14_xor_gemv_tq1_0_x16((int) ne00, dp_base, wx, (const block_q8_K *) ap_base, luts, ncols);
                    } else if constexpr (Variant == WUKONG_C14_VARIANT_VPCMOV) {
                        wukong_c14_vpcmov_gemv_tq1_0_x16((int) ne00, dp_base, wx, (const block_q8_K *) ap_base, luts, ncols);
                    } else {
                        wukong_c14_psignw_gemv_tq1_0_x16((int) ne00, dp_base, wx, (const block_q8_K *) ap_base, luts, ncols);
                    }
                } else {
                    if constexpr (Variant == WUKONG_C14_VARIANT_XOR) {
                        wukong_c14_xor_gemm_tq1_0_x16((int) ne00, dp_base, bs, wx, (const block_q8_K *) ap_base, (size_t) nb_act, luts, lut_stride, nr_chunk, ncols);
                    } else if constexpr (Variant == WUKONG_C14_VARIANT_VPCMOV) {
                        wukong_c14_vpcmov_gemm_tq1_0_x16((int) ne00, dp_base, bs, wx, (const block_q8_K *) ap_base, (size_t) nb_act, luts, lut_stride, nr_chunk, ncols);
                    } else {
                        wukong_c14_psignw_gemm_tq1_0_x16((int) ne00, dp_base, bs, wx, (const block_q8_K *) ap_base, (size_t) nb_act, luts, lut_stride, nr_chunk, ncols);
                    }
                }
            } else {
                const block_tq2_0_c14x16 * wx = (const block_tq2_0_c14x16 *) src0->data + (size_t) (col0 / 16) * nb_w;
                if constexpr (ST_PANELS == 4) {
                    if (nr_chunk == 1) {
                        wukong_c14_psignw_gemv_tq2_0_x16_st4((int) ne00, dp_base, wx, (const block_q8_K *) ap_base, luts, ncols, lmhead_stream);
                    } else {
                        wukong_c14_psignw_gemm_tq2_0_x16_st4((int) ne00, dp_base, bs, wx, (const block_q8_K *) ap_base, (size_t) nb_act, luts, lut_stride, nr_chunk, ncols);
                    }
                } else if (nr_chunk == 1) {
                    if constexpr (Variant == WUKONG_C14_VARIANT_GEO) {
                        wukong_c14_geo_gemv_tq2_0_x16((int) ne00, dp_base, wx, (const block_q8_K *) ap_base, ncols);
                    } else if constexpr (Variant == WUKONG_C14_VARIANT_XOR) {
                        wukong_c14_xor_gemv_tq2_0_x16((int) ne00, dp_base, wx, (const block_q8_K *) ap_base, luts, ncols);
                    } else if constexpr (Variant == WUKONG_C14_VARIANT_VPCMOV) {
                        wukong_c14_vpcmov_gemv_tq2_0_x16((int) ne00, dp_base, wx, (const block_q8_K *) ap_base, luts, ncols);
                    } else {
                        wukong_c14_psignw_gemv_tq2_0_x16((int) ne00, dp_base, wx, (const block_q8_K *) ap_base, luts, ncols);
                    }
                } else {
                    if constexpr (Variant == WUKONG_C14_VARIANT_XOR) {
                        wukong_c14_xor_gemm_tq2_0_x16((int) ne00, dp_base, bs, wx, (const block_q8_K *) ap_base, (size_t) nb_act, luts, lut_stride, nr_chunk, ncols);
                    } else if constexpr (Variant == WUKONG_C14_VARIANT_VPCMOV) {
                        wukong_c14_vpcmov_gemm_tq2_0_x16((int) ne00, dp_base, bs, wx, (const block_q8_K *) ap_base, (size_t) nb_act, luts, lut_stride, nr_chunk, ncols);
                    } else {
                        wukong_c14_psignw_gemm_tq2_0_x16((int) ne00, dp_base, bs, wx, (const block_q8_K *) ap_base, (size_t) nb_act, luts, lut_stride, nr_chunk, ncols);
                    }
                }
            }
        };

        for (int64_t i13 = 0; i13 < ne13; ++i13) {
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            for (int64_t r0 = 0; r0 < ne11; r0 += 8) {
                const int nr_chunk = (int) std::min<int64_t>(8, ne11 - r0);
                if (!src1_cache_load) {
                    ggml_barrier(params->threadpool);
                }
                if constexpr (Variant == WUKONG_C14_VARIANT_GEO) {
                    if (nr_chunk > 1) {
                        for (int t = ith; t < nr_chunk; t += nth) {
                            const char * ap = q_act_base + (((i13 * ne12 + i12) * ne11) + r0 + t) * q_row_bytes;
                            wukong_c14_triplet_lut * dst_lut = (wukong_c14_triplet_lut *) lut_raw + (size_t) t * lut_stride;
                            if constexpr (uses_q8_0) {
                                wukong_c14_build_lut_q8_0_geo((const block_q8_0 *) ap, (int) nb_act, dst_lut);
                            } else {
                                wukong_c14_build_lut_q8_K_geo((const block_q8_K *) ap, (int) nb_act, dst_lut);
                            }
                        }
                        ggml_barrier(params->threadpool);
                    }
                } else {
                    for (int t = ith; t < nr_chunk; t += nth) {
                        const char * ap = q_act_base + (((i13 * ne12 + i12) * ne11) + r0 + t) * q_row_bytes;
                        wukong_c14_triplet_lut * dst_lut = (wukong_c14_triplet_lut *) lut_raw + (size_t) t * lut_stride;
                        if constexpr (uses_q8_0) {
                            wukong_c14_build_lut_q8_0((const block_q8_0 *) ap, (int) nb_act, dst_lut);
                        } else {
                            wukong_c14_build_lut_q8_K((const block_q8_K *) ap, (int) nb_act, dst_lut);
                        }
                    }
                    ggml_barrier(params->threadpool);
                }

                if (use_numa_steal) {
                    const int mm_seq = ggml_threadpool_next_mm_seq(params->threadpool, ith);
                    const int n_sub  = 4;
                    const int64_t dr0_worker = (ne01 + nth - 1) / nth;
                    ggml_threadpool_numa_steal_init(params->threadpool, ith, mm_seq, n_sub);
                    int owner = ith;
                    int sub   = 0;
                    while ((sub = ggml_threadpool_numa_steal_next(params->threadpool, ith, mm_seq, &owner)) >= 0) {
                        int64_t w_start = dr0_worker * owner;
                        int64_t w_end   = std::min<int64_t>(w_start + dr0_worker, ne01);
                        w_start = (w_start % ST_ROWS) ? w_start + ST_ROWS - (w_start % ST_ROWS) : w_start;
                        w_end   = (w_end   % ST_ROWS) ? w_end   + ST_ROWS - (w_end   % ST_ROWS) : w_end;
                        w_end   = std::min<int64_t>(w_end, ne01);
                        if (w_start >= w_end) continue;
                        const int64_t n_tiles   = (w_end - w_start + ST_ROWS - 1) / ST_ROWS;
                        const int64_t sub_tiles = (n_tiles + n_sub - 1) / n_sub;
                        const int64_t c0 = w_start + (int64_t) sub * sub_tiles * ST_ROWS;
                        const int64_t c1 = std::min<int64_t>(c0 + sub_tiles * ST_ROWS, w_end);
                        if (c0 < c1) run_chunk(c0, c1, i13, i12, r0, nr_chunk);
                    }
                } else if (s0 < e0) {
                    run_chunk(s0, e0, i13, i12, r0, nr_chunk);
                }
            }
        }
        }
        return true;
    }

    int repack(struct ggml_tensor * t, const void * data, size_t data_size) override {
        const int64_t nrow = ggml_nrows(t);
        const int64_t nb   = t->ne[0] / qk_w();
        if (nrow % ST_ROWS != 0) return -1;
        GGML_LOG_DEBUG("repack: repack tensor %s with %s_c14x16%s (variant=%d)\n",
                       t->name, ggml_type_name(t->type), ST_PANELS > 1 ? "_st4" : "", (int) Variant);
        GGML_ASSERT(data_size == (size_t) nrow * nb * sizeof(BLOC_TYPE));
        const BLOC_TYPE * src = (const BLOC_TYPE *) data;
        if constexpr (is_ptq1) {
            block_ptq1_0_c14x16 * dst = (block_ptq1_0_c14x16 *) t->data;
            for (int64_t r = 0; r < nrow; r += ST_ROWS) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                        wukong_pack_ptq1_0_c14x16(src + (r + pi * 16) * nb + l, nb, dst++);
                    }
                }
            }
        } else if constexpr (is_tq1) {
            block_tq1_0_c14x16 * dst = (block_tq1_0_c14x16 *) t->data;
            for (int64_t r = 0; r < nrow; r += ST_ROWS) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                        wukong_pack_tq1_0_c14x16(src + (r + pi * 16) * nb + l, nb, dst++);
                    }
                }
            }
        } else {
            block_tq2_0_c14x16 * dst = (block_tq2_0_c14x16 *) t->data;
            for (int64_t r = 0; r < nrow; r += ST_ROWS) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                        wukong_pack_tq2_0_c14x16(src + (r + pi * 16) * nb + l, nb, dst++);
                    }
                }
            }
        }
        wukong_vlut_try_register_sidecar(t, data, data_size);
        return 0;
    }

    bool to_native(const struct ggml_tensor * t, void * data, size_t data_size) const override {
        const int64_t nrow = ggml_nrows(t);
        const int64_t nb   = t->ne[0] / qk_w();
        if (data_size != ggml_nbytes(t) || nrow % ST_ROWS != 0) return false;
        BLOC_TYPE * dst = (BLOC_TYPE *) data;
        if constexpr (is_ptq1) {
            const block_ptq1_0_c14x16 * src = (const block_ptq1_0_c14x16 *) t->data;
            for (int64_t r = 0; r < nrow; r += ST_ROWS) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                        wukong_unpack_ptq1_0_c14x16(src++, dst + (r + pi * 16) * nb + l, nb);
                    }
                }
            }
        } else if constexpr (is_tq1) {
            const block_tq1_0_c14x16 * src = (const block_tq1_0_c14x16 *) t->data;
            for (int64_t r = 0; r < nrow; r += ST_ROWS) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                        wukong_unpack_tq1_0_c14x16(src++, dst + (r + pi * 16) * nb + l, nb);
                    }
                }
            }
        } else {
            const block_tq2_0_c14x16 * src = (const block_tq2_0_c14x16 *) t->data;
            for (int64_t r = 0; r < nrow; r += ST_ROWS) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                        wukong_unpack_tq2_0_c14x16(src++, dst + (r + pi * 16) * nb + l, nb);
                    }
                }
            }
        }
        return true;
    }
};

// Workload-aware Hybrid C-27 / C-14 traits:
// Primary tensor->data holds C-27 x16(_st4) for peak decode GEMV (nr < 4) and canonical to_native().
// Within BEEHIVE_TERNARY_DUAL_MB budget (and strictly non-lmhead ne[1] < 32768), a secondary
// C-14 x16(_st4) sidecar is packed for nr >= 4 prefill GEMM dispatch (+5.8% pp128).
template <typename BLOC_TYPE, int ST_PANELS = 4>
class ternary_c27_c14_hybrid_tensor_traits : public tensor_traits_base {
    static constexpr int64_t ST_ROWS = ST_PANELS * 16;
    static constexpr bool is_ptq1   = std::is_same<BLOC_TYPE, block_ptq1_0>::value;
    static constexpr bool is_tq1    = std::is_same<BLOC_TYPE, block_tq1_0>::value;
    static_assert(is_ptq1 || is_tq1, "Hybrid C-27/C-14 is for PTQ1_0 and TQ1_0");
    static constexpr bool uses_q8_0 = is_ptq1;

    static constexpr int64_t qk_w() {
        return is_ptq1 ? QK_PTQ1_0 : QK_K;
    }

    static constexpr size_t packed_block_bytes_x16() {
        return is_ptq1 ? sizeof(block_ptq1_0_c27x16) : sizeof(block_tq1_0_c27x16);
    }

    static size_t c27_lut_stride_for_k(int64_t ne00) {
        const size_t base = is_ptq1 ? (size_t) (ne00 / QK_PTQ1_0) * 44 : (size_t) (ne00 / QK_K) * 86;
        if (ggml_topology_gdn_stride_pad_enabled()) {
            return ggml_topology_conflict_free_stride(
                base * sizeof(wukong_c27_triplet_lut), sizeof(wukong_c27_triplet_lut)) / sizeof(wukong_c27_triplet_lut);
        }
        return base;
    }

    static size_t c14_lut_stride_for_k(int64_t ne00) {
        const size_t base = is_ptq1 ? (size_t) (ne00 / QK_PTQ1_0) * 44 : (size_t) (ne00 / QK_K) * 86;
        if (ggml_topology_gdn_stride_pad_enabled()) {
            return ggml_topology_conflict_free_stride(
                base * sizeof(wukong_c14_triplet_lut), sizeof(wukong_c14_triplet_lut)) / sizeof(wukong_c14_triplet_lut);
        }
        return base;
    }

  public:
    size_t repacked_row_bytes(const struct ggml_tensor * t) const override {
        const int64_t nb = t->ne[0] / qk_w();
        return (size_t) nb * (packed_block_bytes_x16() / 16);
    }

    int64_t nb_cols() const override { return 16; }

    int64_t super_tile_rows() const override { return ST_PANELS > 1 ? ST_ROWS : 16; }

    bool work_size(int n_threads, const struct ggml_tensor * op, size_t & size) override {
        GGML_UNUSED(n_threads);
        if (op->op != GGML_OP_MUL_MAT) return false;
        const int64_t ne10 = op->src[1]->ne[0];
        const int64_t ne11 = op->src[1]->ne[1];
        const int64_t ne12 = op->src[1]->ne[2];
        const int64_t ne13 = op->src[1]->ne[3];
        const enum ggml_type param_type = uses_q8_0 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q8_K;
        const size_t q_bytes = ggml_row_size(param_type, ne10) * (size_t) ne11 * ne12 * ne13;
        const size_t lut_rows = (size_t) std::min<int64_t>(ne11, 8);
        const size_t b_c27 = lut_rows * c27_lut_stride_for_k(ne10) * sizeof(wukong_c27_triplet_lut);
        const size_t b_c14 = lut_rows * c14_lut_stride_for_k(ne10) * sizeof(wukong_c14_triplet_lut);
        size = q_bytes + std::max(b_c27, b_c14) + 64;
        wukong_vlut_try_work_size(op, size, ST_PANELS, true);
        return true;
    }

    bool compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op) override {
        if (op->op != GGML_OP_MUL_MAT) return false;
        if (wukong_vlut_try_mul_mat(params, op, ST_PANELS, true, false, false)) {
            return true;
        }
        const struct ggml_tensor * src0 = op->src[0];
        const struct ggml_tensor * src1 = op->src[1];
        struct ggml_tensor * dst = op;
        GGML_TENSOR_BINARY_OP_LOCALS

        const int ith = params->ith;
        const int nth = params->nth;
        const enum ggml_type param_type = uses_q8_0 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q8_K;
        const size_t q_row_bytes = ggml_row_size(param_type, ne10);
        const size_t total_q     = q_row_bytes * (size_t) ne11 * ne12 * ne13;
        const int64_t nb_w       = ne00 / qk_w();
        const int64_t nb_act     = ne10 / (uses_q8_0 ? QK8_0 : QK_K);
        const void * c14_sidecar = (ne11 >= 4) ? wukong_c14_dual_lookup(src0->data) : nullptr;
        const bool use_c14_gemm  = (c14_sidecar != nullptr);

        const uint16_t node_plan = ggml_threadpool_cur_node_plan(params->threadpool, ith);
        void * src1_cache_ptr = (!params->use_ref && ne11 == 1 && ne12 == 1 && ne13 == 1)
            ? ggml_threadpool_get_src1_q_cache_worker(params->threadpool, ith, q_row_bytes)
            : nullptr;
        const bool src1_cache_store = (src1_cache_ptr != nullptr) && ((node_plan & GGML_NODE_PLAN_SRC1_CACHE_STORE) != 0);
        const bool src1_cache_load  = (src1_cache_ptr != nullptr) && ((node_plan & GGML_NODE_PLAN_SRC1_CACHE_LOAD)  != 0);

        char * wdata = (char *) params->wdata;
        const char * q_act_base = wdata;
        ggml_from_float_t from_float = ggml_get_type_traits_cpu(param_type)->from_float;
        if (src1_cache_load) {
            q_act_base = (const char *) src1_cache_ptr;
        } else if (src1_cache_store) {
            int slot = 0, local_ith = 0, local_nth = 1;
            if ((ggml_threadpool_numa_act_repl_enabled(params->threadpool) ||
                 ggml_threadpool_numa_col_split_enabled(params->threadpool)) &&
                ggml_threadpool_numa_local_rank(params->threadpool, ith, &slot, &local_ith, &local_nth)) {
                const int64_t bs_q = ggml_blck_size(param_type);
                const size_t nbw0 = ggml_type_size(param_type);
                const int64_t b0 = (local_ith * (ne10 / bs_q)) / local_nth;
                const int64_t b1 = ((local_ith + 1) * (ne10 / bs_q)) / local_nth;
                if (b1 > b0) {
                    from_float((const float *) ((const char *) src1->data + b0 * bs_q * nb10),
                               (char *) src1_cache_ptr + b0 * nbw0,
                               (b1 - b0) * bs_q);
                }
            } else if (ith == 0) {
                from_float((const float *) src1->data, src1_cache_ptr, ne10);
            }
            q_act_base = (const char *) src1_cache_ptr;
        } else {
            for (int64_t i13 = 0; i13 < ne13; ++i13) {
                for (int64_t i12 = 0; i12 < ne12; ++i12) {
                    for (int64_t i11 = ith; i11 < ne11; i11 += nth) {
                        const float * sp = (const float *) ((const char *) src1->data + i11 * nb11 + i12 * nb12 + i13 * nb13);
                        void        * dp = wdata + (((i13 * ne12 + i12) * ne11) + i11) * q_row_bytes;
                        from_float(sp, dp, ne10);
                    }
                }
            }
        }
        char * lut_raw = wdata + ((total_q + 63) & ~size_t(63));

        const char * steal_env = std::getenv("BEEHIVE_INTRA_NUMA_STEAL");
        const bool enable_intra_steal = !(steal_env && steal_env[0] == '0');
        int node_slot = 0, n_numa_nodes = 0;
        const bool use_numa_steal = enable_intra_steal && ne12 == 1 && ne13 == 1 && ne01 >= nth * ST_ROWS * 4 &&
                                    ggml_threadpool_numa_info(params->threadpool, ith, &node_slot, &n_numa_nodes) &&
                                    n_numa_nodes > 1;

        const int64_t dr0 = ((ne01 + nth - 1) / nth + ST_ROWS - 1) / ST_ROWS * ST_ROWS;
        const int64_t s0  = std::min<int64_t>(dr0 * ith, ne01);
        const int64_t e0  = std::min<int64_t>(s0 + dr0, ne01);
        const int lmhead_stream = (ne01 >= 32768 && ggml_topology_lmhead_stream_enabled()) ? 1 : 0;

        auto run_chunk = [&](int64_t col0, int64_t col1, int64_t i13, int64_t i12, int64_t r0, int nr_chunk, bool chunk_c14, size_t chunk_lut_stride) {
            const int ncols = (int) (col1 - col0);
            if (ncols <= 0) return;
            const char * ap_base = q_act_base + (((i13 * ne12 + i12) * ne11) + r0) * q_row_bytes;
            float * dp_base = (float *) ((char *) dst->data + r0 * nb1 + i12 * nb2 + i13 * nb3) + col0;
            const size_t bs = nb1 / sizeof(float);

            if (chunk_c14) {
                const wukong_c14_triplet_lut * luts = (const wukong_c14_triplet_lut *) lut_raw;
                if constexpr (is_ptq1) {
                    const block_ptq1_0_c14x16 * wx = (const block_ptq1_0_c14x16 *) c14_sidecar + (size_t) (col0 / 16) * nb_w;
                    if constexpr (ST_PANELS == 4) {
                        wukong_c14_psignw_gemm_ptq1_0_x16_st4((int) ne00, dp_base, bs, wx, (const block_q8_0 *) ap_base, (size_t) nb_act, luts, chunk_lut_stride, nr_chunk, ncols);
                    } else {
                        wukong_c14_psignw_gemm_ptq1_0_x16((int) ne00, dp_base, bs, wx, (const block_q8_0 *) ap_base, (size_t) nb_act, luts, chunk_lut_stride, nr_chunk, ncols);
                    }
                } else {
                    const block_tq1_0_c14x16 * wx = (const block_tq1_0_c14x16 *) c14_sidecar + (size_t) (col0 / 16) * nb_w;
                    if constexpr (ST_PANELS == 4) {
                        wukong_c14_psignw_gemm_tq1_0_x16_st4((int) ne00, dp_base, bs, wx, (const block_q8_K *) ap_base, (size_t) nb_act, luts, chunk_lut_stride, nr_chunk, ncols);
                    } else {
                        wukong_c14_psignw_gemm_tq1_0_x16((int) ne00, dp_base, bs, wx, (const block_q8_K *) ap_base, (size_t) nb_act, luts, chunk_lut_stride, nr_chunk, ncols);
                    }
                }
            } else {
                const wukong_c27_triplet_lut * luts = (const wukong_c27_triplet_lut *) lut_raw;
                if constexpr (is_ptq1) {
                    const block_ptq1_0_c27x16 * wx = (const block_ptq1_0_c27x16 *) src0->data + (size_t) (col0 / 16) * nb_w;
                    if constexpr (ST_PANELS == 4) {
                        if (nr_chunk == 1) wukong_c27_gemv_ptq1_0_x16_st4((int) ne00, dp_base, wx, (const block_q8_0 *) ap_base, luts, ncols, lmhead_stream);
                        else               wukong_c27_gemm_ptq1_0_x16_st4((int) ne00, dp_base, bs, wx, (const block_q8_0 *) ap_base, (size_t) nb_act, luts, chunk_lut_stride, nr_chunk, ncols);
                    } else {
                        if (nr_chunk == 1) wukong_c27_gemv_ptq1_0_x16((int) ne00, dp_base, wx, (const block_q8_0 *) ap_base, luts, ncols);
                        else               wukong_c27_gemm_ptq1_0_x16((int) ne00, dp_base, bs, wx, (const block_q8_0 *) ap_base, (size_t) nb_act, luts, chunk_lut_stride, nr_chunk, ncols);
                    }
                } else {
                    const block_tq1_0_c27x16 * wx = (const block_tq1_0_c27x16 *) src0->data + (size_t) (col0 / 16) * nb_w;
                    if constexpr (ST_PANELS == 4) {
                        if (nr_chunk == 1) wukong_c27_gemv_tq1_0_x16_st4((int) ne00, dp_base, wx, (const block_q8_K *) ap_base, luts, ncols, lmhead_stream);
                        else               wukong_c27_gemm_tq1_0_x16_st4((int) ne00, dp_base, bs, wx, (const block_q8_K *) ap_base, (size_t) nb_act, luts, chunk_lut_stride, nr_chunk, ncols);
                    } else {
                        if (nr_chunk == 1) wukong_c27_gemv_tq1_0_x16((int) ne00, dp_base, wx, (const block_q8_K *) ap_base, luts, ncols);
                        else               wukong_c27_gemm_tq1_0_x16((int) ne00, dp_base, bs, wx, (const block_q8_K *) ap_base, (size_t) nb_act, luts, chunk_lut_stride, nr_chunk, ncols);
                    }
                }
            }
        };

        for (int64_t i13 = 0; i13 < ne13; ++i13) {
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            for (int64_t r0 = 0; r0 < ne11; r0 += 8) {
                const int nr_chunk = (int) std::min<int64_t>(8, ne11 - r0);
                const bool chunk_c14 = use_c14_gemm && (nr_chunk >= 4);
                const size_t chunk_lut_stride = chunk_c14 ? c14_lut_stride_for_k(ne10) : c27_lut_stride_for_k(ne10);
                if (!src1_cache_load) {
                    ggml_barrier(params->threadpool);
                }
                for (int t = ith; t < nr_chunk; t += nth) {
                    const char * ap = q_act_base + (((i13 * ne12 + i12) * ne11) + r0 + t) * q_row_bytes;
                    if (chunk_c14) {
                        wukong_c14_triplet_lut * dst_lut = (wukong_c14_triplet_lut *) lut_raw + (size_t) t * chunk_lut_stride;
                        if constexpr (uses_q8_0) wukong_c14_build_lut_q8_0((const block_q8_0 *) ap, (int) nb_act, dst_lut);
                        else                     wukong_c14_build_lut_q8_K((const block_q8_K *) ap, (int) nb_act, dst_lut);
                    } else {
                        wukong_c27_triplet_lut * dst_lut = (wukong_c27_triplet_lut *) lut_raw + (size_t) t * chunk_lut_stride;
                        if constexpr (uses_q8_0) wukong_c27_build_lut_q8_0((const block_q8_0 *) ap, (int) nb_act, dst_lut);
                        else                     wukong_c27_build_lut_q8_K((const block_q8_K *) ap, (int) nb_act, dst_lut);
                    }
                }
                ggml_barrier(params->threadpool);

                if (use_numa_steal) {
                    const int mm_seq = ggml_threadpool_next_mm_seq(params->threadpool, ith);
                    const int n_sub  = 4;
                    const int64_t dr0_worker = (ne01 + nth - 1) / nth;
                    ggml_threadpool_numa_steal_init(params->threadpool, ith, mm_seq, n_sub);
                    int owner = ith, sub = 0;
                    while ((sub = ggml_threadpool_numa_steal_next(params->threadpool, ith, mm_seq, &owner)) >= 0) {
                        int64_t w_start = dr0_worker * owner;
                        int64_t w_end   = std::min<int64_t>(w_start + dr0_worker, ne01);
                        w_start = (w_start % ST_ROWS) ? w_start + ST_ROWS - (w_start % ST_ROWS) : w_start;
                        w_end   = (w_end   % ST_ROWS) ? w_end   + ST_ROWS - (w_end   % ST_ROWS) : w_end;
                        w_end   = std::min<int64_t>(w_end, ne01);
                        if (w_start >= w_end) continue;
                        const int64_t n_tiles   = (w_end - w_start + ST_ROWS - 1) / ST_ROWS;
                        const int64_t sub_tiles = (n_tiles + n_sub - 1) / n_sub;
                        const int64_t c0 = w_start + (int64_t) sub * sub_tiles * ST_ROWS;
                        const int64_t c1 = std::min<int64_t>(c0 + sub_tiles * ST_ROWS, w_end);
                        if (c0 < c1) run_chunk(c0, c1, i13, i12, r0, nr_chunk, chunk_c14, chunk_lut_stride);
                    }
                } else if (s0 < e0) {
                    run_chunk(s0, e0, i13, i12, r0, nr_chunk, chunk_c14, chunk_lut_stride);
                }
            }
        }
        }
        return true;
    }

    int repack(struct ggml_tensor * t, const void * data, size_t data_size) override {
        const int64_t nrow = ggml_nrows(t);
        const int64_t nb   = t->ne[0] / qk_w();
        if (nrow % ST_ROWS != 0) return -1;
        GGML_ASSERT(data_size == (size_t) nrow * nb * sizeof(BLOC_TYPE));
        const BLOC_TYPE * src = (const BLOC_TYPE *) data;
        if constexpr (is_ptq1) {
            block_ptq1_0_c27x16 * dst = (block_ptq1_0_c27x16 *) t->data;
            for (int64_t r = 0; r < nrow; r += ST_ROWS) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                        wukong_pack_ptq1_0_c27x16(src + (r + pi * 16) * nb + l, nb, dst++);
                    }
                }
            }
        } else {
            block_tq1_0_c27x16 * dst = (block_tq1_0_c27x16 *) t->data;
            for (int64_t r = 0; r < nrow; r += ST_ROWS) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                        wukong_pack_tq1_0_c27x16(src + (r + pi * 16) * nb + l, nb, dst++);
                    }
                }
            }
        }

        const size_t budget        = ggml_beehive_get_ternary_dual_budget_bytes();
        const size_t sidecar_bytes = (size_t) nrow * repacked_row_bytes(t);
        if (budget > 0 && t->ne[1] < 32768 && sidecar_bytes > 0) {
            bool can_alloc = false;
            {
                std::lock_guard<std::mutex> lk(wukong_c14_dual_mutex());
                if (wukong_c14_dual_bytes_used() + sidecar_bytes <= budget) {
                    can_alloc = true;
                }
            }
            if (can_alloc) {
                void * sidecar = ggml_aligned_malloc(sidecar_bytes);
                if (sidecar) {
                    if constexpr (is_ptq1) {
                        block_ptq1_0_c14x16 * dst14 = (block_ptq1_0_c14x16 *) sidecar;
                        for (int64_t r = 0; r < nrow; r += ST_ROWS) {
                            for (int64_t l = 0; l < nb; ++l) {
                                for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                                    wukong_pack_ptq1_0_c14x16(src + (r + pi * 16) * nb + l, nb, dst14++);
                                }
                            }
                        }
                    } else {
                        block_tq1_0_c14x16 * dst14 = (block_tq1_0_c14x16 *) sidecar;
                        for (int64_t r = 0; r < nrow; r += ST_ROWS) {
                            for (int64_t l = 0; l < nb; ++l) {
                                for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                                    wukong_pack_tq1_0_c14x16(src + (r + pi * 16) * nb + l, nb, dst14++);
                                }
                            }
                        }
                    }
                    if (ggml_topology_numa_shard_enabled() && sidecar_bytes >= 65536) {
                        ggml_topology_bind_tensor_numa_shards_ex(
                            sidecar, t->ne[1], repacked_row_bytes(t), nb_cols(), super_tile_rows());
                    }
                    wukong_c14_dual_register(t->data, sidecar, sidecar_bytes);
                }
            }
        }
        wukong_vlut_try_register_sidecar(t, data, data_size);
        return 0;
    }

    bool to_native(const struct ggml_tensor * t, void * data, size_t data_size) const override {
        const int64_t nrow = ggml_nrows(t);
        const int64_t nb   = t->ne[0] / qk_w();
        if (data_size != ggml_nbytes(t) || nrow % ST_ROWS != 0) return false;
        BLOC_TYPE * dst = (BLOC_TYPE *) data;
        if constexpr (is_ptq1) {
            const block_ptq1_0_c27x16 * src = (const block_ptq1_0_c27x16 *) t->data;
            for (int64_t r = 0; r < nrow; r += ST_ROWS) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                        wukong_unpack_ptq1_0_c27x16(src++, dst + (r + pi * 16) * nb + l, nb);
                    }
                }
            }
        } else {
            const block_tq1_0_c27x16 * src = (const block_tq1_0_c27x16 *) t->data;
            for (int64_t r = 0; r < nrow; r += ST_ROWS) {
                for (int64_t l = 0; l < nb; ++l) {
                    for (int64_t pi = 0; pi < ST_PANELS; ++pi) {
                        wukong_unpack_tq1_0_c27x16(src++, dst + (r + pi * 16) * nb + l, nb);
                    }
                }
            }
        }
        return true;
    }
};

}  // namespace ggml::cpu::repack

// Return policy for Q4_K repacking:
//   0 = native Q4_K (no repack)
//   1 = Q4_Kx4 (4-col x 4-byte, 128-bit Piledriver/AVX+FMA+XOP optimized)
//   2 = Q4_Kx8 (8-col x 8-byte, AVX2 optimized)
// Measures both GEMV (decode) and GEMM (prefill) separately once at model load.
template <typename Fn>
static ggml_wukong_autotune_stats wukong_measure_samples_us(Fn && fn, int base_samples = 7, int max_samples = 11, int iters = 128) {
    for (int i = 0; i < 2; ++i) {
        fn();
    }
    double samples[16] = {};
    const int n_base = std::min(base_samples, 16);
    const int n_max  = std::min(max_samples, 16);
    int n_cur = 0;
    for (; n_cur < n_base; ++n_cur) {
        const int64_t t0 = ggml_time_us();
        for (int i = 0; i < iters; ++i) {
            fn();
        }
        const int64_t t1 = ggml_time_us();
        samples[n_cur] = (double) std::max<int64_t>(t1 - t0, 1) / (double) iters;
    }
    ggml_wukong_autotune_stats st = {};
    ggml_wukong_autotune_compute_stats(samples, n_cur, &st);
    if (st.rel_mad > 0.12 && n_max > n_cur) {
        for (; n_cur < n_max; ++n_cur) {
            const int64_t t0 = ggml_time_us();
            for (int i = 0; i < iters; ++i) {
                fn();
            }
            const int64_t t1 = ggml_time_us();
            samples[n_cur] = (double) std::max<int64_t>(t1 - t0, 1) / (double) iters;
        }
        ggml_wukong_autotune_compute_stats(samples, n_cur, &st);
    }
    return st;
}

static int ggml_cpu_repack_q4_K_auto_policy(const struct ggml_tensor * cur) {
    static int decision = -1;
    if (decision >= 0) {
        return decision;
    }
    decision = 0;

    const char * env = std::getenv("GGML_WUKONG_Q4K");
    if (env && env[0]) {
        if (std::strcmp(env, "off") == 0 || std::strcmp(env, "0") == 0 || std::strcmp(env, "native") == 0) {
            return (decision = 0);
        }
        if (std::strcmp(env, "4x4") == 0) {
            return (decision = 1);
        }
        if (std::strcmp(env, "8x8") == 0) {
            return (decision = 2);
        }
    }

    const bool can_repack =
        ggml_cpu_has_avx2() ||
        (ggml_cpu_has_avx() && ggml_cpu_has_fma() && ggml_cpu_has_f16c() && ggml_cpu_has_ssse3());
    if (!can_repack || cur->ne[0] < QK_K || cur->ne[1] < 8) {
        return 0;
    }

    const int64_t n = std::min<int64_t>(cur->ne[0], 4096) / QK_K * QK_K;
    const int64_t nb = n / QK_K;
    if (nb <= 0) {
        return 0;
    }

    char cache_key[64];
    std::snprintf(cache_key, sizeof(cache_key), "Q4_K:%lld", (long long) n);
    int cached_dec = -1;
    if (ggml_wukong_autotune_cache_lookup(cache_key, &cached_dec) && cached_dec >= 0 && cached_dec <= 2) {
        decision = cached_dec;
        GGML_LOG_INFO("cpu-repack: Q4_K auto (cached) n=%lld choose=%s\n",
                      (long long) n, decision == 2 ? "repack_8x8" : (decision == 1 ? "repack_4x4" : "native"));
        return decision;
    }

    std::vector<float> src((size_t) n * 8);
    std::vector<float> act((size_t) n * 4);
    for (int64_t i = 0; i < n * 8; ++i) {
        src[i] = std::sin((float) (i + 1) * 0.017f) * 0.5f;
    }
    for (int64_t i = 0; i < n * 4; ++i) {
        act[i] = std::cos((float) (i + 3) * 0.013f) * 0.25f;
    }

    std::vector<block_q4_K> w((size_t) nb * 8);
    std::vector<block_q8_K> a((size_t) nb);
    std::vector<block_q8_K> a4((size_t) nb * 4);
    std::vector<block_q8_Kx4> a4x4((size_t) nb);
    std::vector<block_q8_Kx4> a4x8((size_t) nb);
    for (int m = 0; m < 8; ++m) {
        quantize_row_q4_K_ref(src.data() + (size_t) m * n, w.data() + (size_t) m * nb, n);
    }
    quantize_row_q8_K_ref(act.data(), a.data(), n);
    for (int r = 0; r < 4; ++r) {
        quantize_row_q8_K_ref(act.data() + (size_t) r * n, a4.data() + (size_t) r * nb, n);
    }
    ggml_quantize_mat_q8_K_4x4(act.data(), a4x4.data(), n);
    ggml_quantize_mat_q8_K_4x8(act.data(), a4x8.data(), n);

    std::vector<block_q4_Kx4> packed4((size_t) nb * 2);
    for (int g = 0; g < 2; ++g) {
        for (int64_t l = 0; l < nb; ++l) {
            block_q4_K tmp[4];
            for (int m = 0; m < 4; ++m) tmp[m] = w[(size_t) (g * 4 + m) * nb + l];
            packed4[(size_t) g * nb + l] = make_block_q4_Kx4(tmp, 4);
        }
    }

    std::vector<block_q4_Kx8> packed8((size_t) nb);
    for (int64_t l = 0; l < nb; ++l) {
        block_q4_K tmp[8];
        for (int m = 0; m < 8; ++m) tmp[m] = w[(size_t) m * nb + l];
        packed8[l] = make_block_q4_Kx8(tmp, 8);
    }

    float sink = 0.0f;
    float out[32] = {};
    auto run_native_gemv = [&]() {
        for (int m = 0; m < 8; ++m) {
            ggml_vec_dot_q4_K_q8_K((int) n, out, 0, w.data() + (size_t) m * nb, 0, a.data(), 0, 1);
            sink += out[0];
        }
    };
    auto run_4x4_gemv = [&]() {
        ggml_gemv_q4_K_4x4_q8_K((int) n, out, 0, packed4.data(), a.data(), 1, 8);
        sink += out[0];
    };
    auto run_8x8_gemv = [&]() {
        ggml_gemv_q4_K_8x8_q8_K((int) n, out, 0, packed8.data(), a.data(), 1, 8);
        sink += out[0];
    };
    auto run_native_gemm = [&]() {
        for (int r = 0; r < 4; ++r) {
            for (int m = 0; m < 8; ++m) {
                ggml_vec_dot_q4_K_q8_K((int) n, out, 0, w.data() + (size_t) m * nb, 0, a4.data() + (size_t) r * nb, 0, 1);
                sink += out[0];
            }
        }
    };
    auto run_4x4_gemm = [&]() {
        ggml_gemm_q4_K_4x4_q8_K((int) n, out, 8, packed4.data(), a4x4.data(), 4, 8);
        sink += out[0];
    };
    auto run_8x8_gemm = [&]() {
        ggml_gemm_q4_K_8x8_q8_K((int) n, out, 8, packed8.data(), a4x8.data(), 4, 8);
        sink += out[0];
    };

    // Warm up all kernels once before interleaved multi-sample measurement
    run_native_gemv(); run_4x4_gemv(); run_8x8_gemv();
    run_native_gemm(); run_4x4_gemm(); run_8x8_gemm();

    const ggml_wukong_autotune_stats st_nat_gemv = wukong_measure_samples_us(run_native_gemv);
    const ggml_wukong_autotune_stats st_4x4_gemv = wukong_measure_samples_us(run_4x4_gemv);
    const ggml_wukong_autotune_stats st_8x8_gemv = wukong_measure_samples_us(run_8x8_gemv);
    const ggml_wukong_autotune_stats st_nat_gemm = wukong_measure_samples_us(run_native_gemm);
    const ggml_wukong_autotune_stats st_4x4_gemm = wukong_measure_samples_us(run_4x4_gemm);
    const ggml_wukong_autotune_stats st_8x8_gemm = wukong_measure_samples_us(run_8x8_gemm);

    double s4_cand = 0.0, s4_base = 0.0, m4 = 0.0;
    double s8_cand = 0.0, s8_base = 0.0, m8 = 0.0;
    const bool ok_4x4 = ggml_wukong_autotune_candidate_wins(
        &st_4x4_gemv, &st_4x4_gemm, &st_nat_gemv, &st_nat_gemm, 0.60, 4.0, 0.005, &s4_cand, &s4_base, &m4) != 0;
    const bool ok_8x8 = ggml_wukong_autotune_candidate_wins(
        &st_8x8_gemv, &st_8x8_gemm, &st_nat_gemv, &st_nat_gemm, 0.60, 4.0, 0.005, &s8_cand, &s8_base, &m8) != 0;

    if (!ggml_cpu_has_avx2()) {
        // On non-AVX2 Piledriver, Q4_Kx8 (AVX2 8-col) spills 128-bit XMM registers in GEMM prefill.
        // Only promote 8x8 over 4x4 if 8x8 beats 4x4 cleanly across both GEMV and weighted GEMV+GEMM.
        double s84_c = 0.0, s84_b = 0.0, m84 = 0.0;
        const bool ok_8_over_4 = ggml_wukong_autotune_candidate_wins(
            &st_8x8_gemv, &st_8x8_gemm, &st_4x4_gemv, &st_4x4_gemm, 0.60, 4.0, 0.005, &s84_c, &s84_b, &m84) != 0 &&
            st_8x8_gemm.median_us < st_4x4_gemm.median_us * 0.95;
        if (ok_4x4 && !ok_8_over_4) {
            decision = 1;
        } else if (ok_8x8 && (!ok_4x4 || ok_8_over_4)) {
            decision = 2;
        } else {
            decision = 0;
        }
    } else {
        if (ok_8x8 && (!ok_4x4 || s8_cand < s4_cand)) {
            decision = 2;
        } else if (ok_4x4) {
            decision = 1;
        } else {
            decision = 0;
        }
    }

    const double chosen_score = (decision == 2) ? s8_cand : s4_cand;
    GGML_LOG_INFO("cpu-repack: Q4_K auto n=%lld gemv(nat=%.3fus±%.1f%% 4x4=%.3fus±%.1f%% 8x8=%.3fus±%.1f%%) "
                  "gemm(nat=%.3fus 4x4=%.3fus 8x8=%.3fus) score(cand=%.3f base=%.3f margin=%.1f%%) choose=%s sink=%.3f\n",
                  (long long) n,
                  st_nat_gemv.median_us, st_nat_gemv.rel_mad * 100.0,
                  st_4x4_gemv.median_us, st_4x4_gemv.rel_mad * 100.0,
                  st_8x8_gemv.median_us, st_8x8_gemv.rel_mad * 100.0,
                  st_nat_gemm.median_us, st_4x4_gemm.median_us, st_8x8_gemm.median_us,
                  chosen_score, s4_base, m4 * 100.0,
                  decision == 2 ? "repack_8x8" : (decision == 1 ? "repack_4x4" : "native"), sink);
    ggml_wukong_autotune_cache_store(cache_key, decision, chosen_score, s4_base);
    return decision;
}

static int ggml_cpu_repack_q6_K_auto_policy(const struct ggml_tensor * cur) {
    static int decision = -1;
    if (decision >= 0) {
        return decision;
    }
    decision = 0;

    const char * env = std::getenv("GGML_WUKONG_Q6K");
    if (env && env[0]) {
        if (std::strcmp(env, "off") == 0 || std::strcmp(env, "0") == 0 || std::strcmp(env, "native") == 0) {
            return (decision = 0);
        }
        if (std::strcmp(env, "4x4") == 0) {
            return (decision = 1);
        }
    }

    const bool can_repack =
        !ggml_cpu_has_avx2() &&
        ggml_cpu_has_avx() && ggml_cpu_has_fma() && ggml_cpu_has_f16c() && ggml_cpu_has_ssse3();
    if (!can_repack || cur->ne[0] < QK_K || cur->ne[1] < 4) {
        return 0;
    }

    const int64_t n = std::min<int64_t>(cur->ne[0], 4096) / QK_K * QK_K;
    const int64_t nb = n / QK_K;
    if (nb <= 0) {
        return 0;
    }

    char cache_key[64];
    std::snprintf(cache_key, sizeof(cache_key), "Q6_K:%lld", (long long) n);
    int cached_dec = -1;
    if (ggml_wukong_autotune_cache_lookup(cache_key, &cached_dec) && (cached_dec == 0 || cached_dec == 1)) {
        decision = cached_dec;
        GGML_LOG_INFO("cpu-repack: Q6_K auto (cached) n=%lld choose=%s\n",
                      (long long) n, decision == 1 ? "repack_4x4" : "native");
        return decision;
    }

    std::vector<float> src((size_t) n * 4);
    std::vector<float> act((size_t) n * 4);
    for (int64_t i = 0; i < n * 4; ++i) {
        src[i] = std::sin((float) (i + 1) * 0.019f) * 0.5f;
        act[i] = std::cos((float) (i + 3) * 0.013f) * 0.25f;
    }

    std::vector<block_q6_K> w((size_t) nb * 4);
    std::vector<block_q8_K> a((size_t) nb);
    std::vector<block_q8_K> a4((size_t) nb * 4);
    std::vector<block_q8_Kx4> a4x4((size_t) nb);
    for (int m = 0; m < 4; ++m) {
        quantize_row_q6_K_ref(src.data() + (size_t) m * n, w.data() + (size_t) m * nb, n);
    }
    quantize_row_q8_K_ref(act.data(), a.data(), n);
    for (int r = 0; r < 4; ++r) {
        quantize_row_q8_K_ref(act.data() + (size_t) r * n, a4.data() + (size_t) r * nb, n);
    }
    ggml_quantize_mat_q8_K_4x4(act.data(), a4x4.data(), n);

    std::vector<block_q6_Kx4> packed4((size_t) nb);
    for (int64_t l = 0; l < nb; ++l) {
        block_q6_K tmp[4];
        for (int m = 0; m < 4; ++m) tmp[m] = w[(size_t) m * nb + l];
        packed4[l] = make_block_q6_Kx4(tmp, 4);
    }

    float sink = 0.0f;
    float out[16] = {};
    auto run_native_gemv = [&]() {
        for (int m = 0; m < 4; ++m) {
            ggml_vec_dot_q6_K_q8_K((int) n, out, 0, w.data() + (size_t) m * nb, 0, a.data(), 0, 1);
            sink += out[0];
        }
    };
    auto run_4x4_gemv = [&]() {
        ggml_gemv_q6_K_4x4_q8_K((int) n, out, 0, packed4.data(), a.data(), 1, 4);
        sink += out[0];
    };
    auto run_native_gemm = [&]() {
        for (int r = 0; r < 4; ++r) {
            for (int m = 0; m < 4; ++m) {
                ggml_vec_dot_q6_K_q8_K((int) n, out, 0, w.data() + (size_t) m * nb, 0, a4.data() + (size_t) r * nb, 0, 1);
                sink += out[0];
            }
        }
    };
    auto run_4x4_gemm = [&]() {
        ggml_gemm_q6_K_4x4_q8_K((int) n, out, 4, packed4.data(), a4x4.data(), 4, 4);
        sink += out[0];
    };

    run_native_gemv(); run_4x4_gemv(); run_native_gemm(); run_4x4_gemm();
    const ggml_wukong_autotune_stats st_nat_gemv = wukong_measure_samples_us(run_native_gemv);
    const ggml_wukong_autotune_stats st_4x4_gemv = wukong_measure_samples_us(run_4x4_gemv);
    const ggml_wukong_autotune_stats st_nat_gemm = wukong_measure_samples_us(run_native_gemm);
    const ggml_wukong_autotune_stats st_4x4_gemm = wukong_measure_samples_us(run_4x4_gemm);

    double cand_score = 0.0, base_score = 0.0, margin = 0.0;
    const bool use_4x4 = ggml_wukong_autotune_candidate_wins(
        &st_4x4_gemv, &st_4x4_gemm, &st_nat_gemv, &st_nat_gemm, 0.70, 4.0, 0.005, &cand_score, &base_score, &margin) != 0;
    decision = use_4x4 ? 1 : 0;

    GGML_LOG_INFO("cpu-repack: Q6_K auto n=%lld gemv(nat=%.3fus±%.1f%% 4x4=%.3fus±%.1f%%) gemm(nat=%.3fus 4x4=%.3fus) "
                  "score(cand=%.3f base=%.3f margin=%.1f%%) choose=%s sink=%.3f\n",
                  (long long) n,
                  st_nat_gemv.median_us, st_nat_gemv.rel_mad * 100.0,
                  st_4x4_gemv.median_us, st_4x4_gemv.rel_mad * 100.0,
                  st_nat_gemm.median_us, st_4x4_gemm.median_us,
                  cand_score, base_score, margin * 100.0,
                  use_4x4 ? "repack_4x4" : "native", sink);
    ggml_wukong_autotune_cache_store(cache_key, decision, cand_score, base_score);
    return decision;
}

static int ggml_cpu_repack_q3_K_auto_policy(const struct ggml_tensor * cur) {
    static int decision = -1;
    if (decision >= 0) {
        return decision;
    }
    decision = 0;

    const char * env = std::getenv("GGML_WUKONG_Q3K");
    if (env && env[0]) {
        if (std::strcmp(env, "off") == 0 || std::strcmp(env, "0") == 0 || std::strcmp(env, "native") == 0) {
            return (decision = 0);
        }
        if (std::strcmp(env, "4x4") == 0 || std::strcmp(env, "on") == 0 || std::strcmp(env, "1") == 0) {
            return (decision = 1);
        }
    }

    const bool can_repack = !ggml_cpu_has_avx2() &&
        ggml_cpu_has_avx() && ggml_cpu_has_fma() && ggml_cpu_has_f16c() && ggml_cpu_has_ssse3();
    if (!can_repack || cur->ne[0] < QK_K || cur->ne[1] < 4) {
        return 0;
    }

    const int64_t n  = std::min<int64_t>(cur->ne[0], 2048) / QK_K * QK_K;
    const int64_t nb = n / QK_K;
    if (nb <= 0) return 0;

    char cache_key[64];
    std::snprintf(cache_key, sizeof(cache_key), "Q3_K:%lld", (long long) n);
    int cached_dec = -1;
    if (ggml_wukong_autotune_cache_lookup(cache_key, &cached_dec) && (cached_dec == 0 || cached_dec == 1)) {
        decision = cached_dec;
        GGML_LOG_INFO("cpu-repack: Q3_K auto (cached) n=%lld choose=%s\n",
                      (long long) n, decision == 1 ? "repack_4x4" : "native");
        return decision;
    }

    std::vector<float> src((size_t) n * 4);
    std::vector<float> act((size_t) n * 4);
    for (int64_t i = 0; i < n * 4; ++i) {
        src[i] = std::sin((float) (i + 1) * 0.017f) * 0.5f;
        act[i] = std::cos((float) (i + 3) * 0.011f) * 0.25f;
    }

    std::vector<block_q3_K> w((size_t) nb * 4);
    std::vector<block_q8_K> a((size_t) nb);
    std::vector<block_q8_K> a4((size_t) nb * 4);
    std::vector<block_q8_Kx4> a4x4((size_t) nb);
    for (int m = 0; m < 4; ++m) {
        quantize_row_q3_K_ref(src.data() + (size_t) m * n, w.data() + (size_t) m * nb, n);
    }
    quantize_row_q8_K_ref(act.data(), a.data(), n);
    for (int r = 0; r < 4; ++r) {
        quantize_row_q8_K_ref(act.data() + (size_t) r * n, a4.data() + (size_t) r * nb, n);
    }
    ggml_quantize_mat_q8_K_4x4(act.data(), a4x4.data(), n);

    std::vector<block_q3_Kx4> packed4((size_t) nb);
    for (int64_t l = 0; l < nb; ++l) {
        block_q3_K tmp[4];
        for (int m = 0; m < 4; ++m) tmp[m] = w[(size_t) m * nb + l];
        packed4[l] = make_block_q3_Kx4(tmp, 4);
    }

    float sink = 0.0f;
    float out[16] = {};
    auto run_native_gemv = [&]() {
        for (int m = 0; m < 4; ++m) {
            ggml_vec_dot_q3_K_q8_K((int) n, out, 0, w.data() + (size_t) m * nb, 0, a.data(), 0, 1);
            sink += out[0];
        }
    };
    auto run_4x4_gemv = [&]() {
        ggml_gemv_q3_K_4x4_q8_K((int) n, out, 0, packed4.data(), a.data(), 1, 4);
        sink += out[0];
    };
    auto run_native_gemm = [&]() {
        for (int r = 0; r < 4; ++r) {
            for (int m = 0; m < 4; ++m) {
                ggml_vec_dot_q3_K_q8_K((int) n, out, 0, w.data() + (size_t) m * nb, 0, a4.data() + (size_t) r * nb, 0, 1);
                sink += out[0];
            }
        }
    };
    auto run_4x4_gemm = [&]() {
        ggml_gemm_q3_K_4x4_q8_K((int) n, out, 4, packed4.data(), a4x4.data(), 4, 4);
        sink += out[0];
    };

    run_native_gemv(); run_4x4_gemv(); run_native_gemm(); run_4x4_gemm();
    const ggml_wukong_autotune_stats st_nat_gemv = wukong_measure_samples_us(run_native_gemv);
    const ggml_wukong_autotune_stats st_4x4_gemv = wukong_measure_samples_us(run_4x4_gemv);
    const ggml_wukong_autotune_stats st_nat_gemm = wukong_measure_samples_us(run_native_gemm);
    const ggml_wukong_autotune_stats st_4x4_gemm = wukong_measure_samples_us(run_4x4_gemm);

    double cand_score = 0.0, base_score = 0.0, margin = 0.0;
    const bool use_4x4 = ggml_wukong_autotune_candidate_wins(
        &st_4x4_gemv, &st_4x4_gemm, &st_nat_gemv, &st_nat_gemm, 0.60, 4.0, 0.005, &cand_score, &base_score, &margin) != 0;
    decision = use_4x4 ? 1 : 0;

    GGML_LOG_INFO("cpu-repack: Q3_K auto n=%lld gemv(nat=%.3fus±%.1f%% 4x4=%.3fus±%.1f%%) gemm(nat=%.3fus 4x4=%.3fus) "
                  "score(cand=%.3f base=%.3f margin=%.1f%%) choose=%s sink=%.3f\n",
                  (long long) n,
                  st_nat_gemv.median_us, st_nat_gemv.rel_mad * 100.0,
                  st_4x4_gemv.median_us, st_4x4_gemv.rel_mad * 100.0,
                  st_nat_gemm.median_us, st_4x4_gemm.median_us,
                  cand_score, base_score, margin * 100.0,
                  use_4x4 ? "repack_4x4" : "native", sink);
    ggml_wukong_autotune_cache_store(cache_key, decision, cand_score, base_score);
    return decision;
}

static int ggml_cpu_repack_q4_0_auto_policy(const struct ggml_tensor * cur) {
    static int decision = -1;
    if (decision >= 0) {
        return decision;
    }
    decision = 2; // default 8x8

    const char * env = std::getenv("GGML_WUKONG_Q40");
    if (env && env[0]) {
        if (std::strcmp(env, "off") == 0 || std::strcmp(env, "0") == 0 || std::strcmp(env, "native") == 0) {
            return (decision = 0);
        }
        if (std::strcmp(env, "4x4") == 0) {
            return (decision = 1);
        }
        if (std::strcmp(env, "8x8") == 0) {
            return (decision = 2);
        }
    }

    if (ggml_cpu_has_avx2()) {
        return (decision = 2);
    }
    if (!(ggml_cpu_has_avx() && ggml_cpu_has_fma() && ggml_cpu_has_f16c() && ggml_cpu_has_ssse3()) || cur->ne[0] < QK4_0 || cur->ne[1] < 8) {
        return (decision = 2);
    }

    const int64_t n = std::min<int64_t>(cur->ne[0], 2048) / QK4_0 * QK4_0;
    const int64_t nb = n / QK4_0;
    if (nb <= 0) return 2;

    char cache_key[64];
    std::snprintf(cache_key, sizeof(cache_key), "Q4_0:%lld", (long long) n);
    int cached_dec = -1;
    if (ggml_wukong_autotune_cache_lookup(cache_key, &cached_dec) && cached_dec >= 0 && cached_dec <= 2) {
        decision = cached_dec;
        GGML_LOG_INFO("cpu-repack: Q4_0 auto (cached) n=%lld choose=%s\n",
                      (long long) n, decision == 1 ? "repack_4x4" : (decision == 2 ? "repack_8x8" : "native"));
        return decision;
    }
    std::vector<float> src((size_t) n * 8);
    std::vector<float> act((size_t) n);
    for (size_t i = 0; i < src.size(); ++i) src[i] = std::sin((float)(i + 1) * 0.021f) * 0.5f;
    for (size_t i = 0; i < act.size(); ++i) act[i] = std::cos((float)(i + 3) * 0.017f) * 0.25f;

    std::vector<block_q4_0> w((size_t) nb * 8);
    std::vector<block_q8_0> a((size_t) nb);
    for (int m = 0; m < 8; ++m) quantize_row_q4_0_ref(src.data() + (size_t) m * n, w.data() + (size_t) m * nb, n);
    quantize_row_q8_0_ref(act.data(), a.data(), n);

    std::vector<block_q4_0x4> p4((size_t) nb * 2);
    std::vector<block_q4_0x8> p8((size_t) nb);
    for (int g = 0; g < 2; ++g) {
        for (int64_t l = 0; l < nb; ++l) {
            block_q4_0 tmp[4];
            for (int m = 0; m < 4; ++m) tmp[m] = w[(size_t)(g * 4 + m) * nb + l];
            p4[(size_t) g * nb + l] = make_block_q4_0x4(tmp, 4);
        }
    }
    for (int64_t l = 0; l < nb; ++l) {
        block_q4_0 tmp[8];
        for (int m = 0; m < 8; ++m) tmp[m] = w[(size_t) m * nb + l];
        p8[l] = make_block_q4_0x8(tmp, 8);
    }

    float out[8] = {};
    float sink = 0.0f;
    auto run_4x4 = [&]() { ggml_gemv_q4_0_4x4_q8_0((int) n, out, 0, p4.data(), a.data(), 1, 8); sink += out[0]; };
    auto run_8x8 = [&]() { ggml_gemv_q4_0_8x8_q8_0((int) n, out, 0, p8.data(), a.data(), 1, 8); sink += out[0]; };
    run_4x4(); run_8x8();
    const ggml_wukong_autotune_stats st_4x4 = wukong_measure_samples_us(run_4x4, 7, 11, 64);
    const ggml_wukong_autotune_stats st_8x8 = wukong_measure_samples_us(run_8x8, 7, 11, 64);
    double s4 = 0.0, s8 = 0.0, margin = 0.0;
    const bool pick_4x4 = ggml_wukong_autotune_candidate_wins(
        &st_4x4, nullptr, &st_8x8, nullptr, 1.0, 1.0, 0.0, &s4, &s8, &margin) != 0;
    decision = pick_4x4 ? 1 : 2;
    GGML_LOG_INFO("cpu-repack: Q4_0 auto n=%lld gemv(4x4=%.3fus±%.1f%% 8x8=%.3fus±%.1f%% margin=%.1f%%) choose=%s sink=%.3f\n",
                  (long long) n,
                  st_4x4.median_us, st_4x4.rel_mad * 100.0,
                  st_8x8.median_us, st_8x8.rel_mad * 100.0,
                  margin * 100.0,
                  decision == 1 ? "repack_4x4" : "repack_8x8", sink);
    ggml_wukong_autotune_cache_store(cache_key, decision, decision == 1 ? s4 : s8, s8);
    return decision;
}
static const ggml::cpu::tensor_traits * ggml_repack_get_optimal_repack_type(const struct ggml_tensor * cur) {
    // instance for Q1_0
    static const ggml::cpu::repack::tensor_traits<block_q1_0, 4, 4, GGML_TYPE_Q8_0> q1_0_4x4_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_q1_0, 8, 4, GGML_TYPE_Q8_0> q1_0_4x8_q8_0;

    // instance for Q4
    static const ggml::cpu::repack::tensor_traits<block_q4_0, 4, 4, GGML_TYPE_Q8_0> q4_0_4x4_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_q4_0, 8, 4, GGML_TYPE_Q8_0> q4_0_4x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_q4_0, 8, 8, GGML_TYPE_Q8_0> q4_0_8x8_q8_0;

    // instance for Q3_K
    static const ggml::cpu::repack::tensor_traits<block_q3_K, 4, 4, GGML_TYPE_Q8_K> q3_K_4x4_q8_K;
    static const ggml::cpu::repack::tmac_tensor_traits<block_q3_K> q3_K_tmac_x16;

    // instance for Q4_K
    static const ggml::cpu::repack::tensor_traits<block_q4_K, 4, 4, GGML_TYPE_Q8_K>    q4_K_4x4_q8_K;
    static const ggml::cpu::repack::tensor_traits<block_q4_K, 4, 4, GGML_TYPE_Q8_K, 8> q4_K_4x4_st8_q8_K;
    static const ggml::cpu::repack::tmac_tensor_traits<block_q4_K> q4_K_tmac_x16;
    static const ggml::cpu::repack::tensor_traits<block_q4_K, 4, 8, GGML_TYPE_Q8_K> q4_K_8x4_q8_K;
    static const ggml::cpu::repack::tensor_traits<block_q4_K, 8, 8, GGML_TYPE_Q8_K> q4_K_8x8_q8_K;

    // instance for Q5_K
    static const ggml::cpu::repack::tensor_traits<block_q5_K, 4, 8, GGML_TYPE_Q8_K> q5_K_8x4_q8_K;
    static const ggml::cpu::repack::tensor_traits<block_q5_K, 8, 8, GGML_TYPE_Q8_K> q5_K_8x8_q8_K;

    // instance for Q6_K
    static const ggml::cpu::repack::tensor_traits<block_q6_K, 4, 4, GGML_TYPE_Q8_K>    q6_K_4x4_q8_K;
    static const ggml::cpu::repack::tensor_traits<block_q6_K, 4, 4, GGML_TYPE_Q8_K, 8> q6_K_4x4_st8_q8_K;
    static const ggml::cpu::repack::tensor_traits<block_q6_K, 4, 8, GGML_TYPE_Q8_K> q6_K_8x4_q8_K;
    static const ggml::cpu::repack::tensor_traits<block_q6_K, 8, 8, GGML_TYPE_Q8_K> q6_K_8x8_q8_K;

    // instance for Q2
    static const ggml::cpu::repack::tensor_traits<block_q2_K, 8, 8, GGML_TYPE_Q8_K> q2_K_8x8_q8_K;

    // instance for IQ4
    static const ggml::cpu::repack::tensor_traits<block_iq4_nl, 4, 4, GGML_TYPE_Q8_0> iq4_nl_4x4_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_iq4_nl, 8, 8, GGML_TYPE_Q8_0> iq4_nl_8x8_q8_0;

    // instance for MXFP4
    static const ggml::cpu::repack::tensor_traits<block_mxfp4, 4, 4, GGML_TYPE_Q8_0> mxfp4_4x4_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_mxfp4, 8, 8, GGML_TYPE_Q8_0> mxfp4_8x8_q8_0;

    // instance for Q8_0
    static const ggml::cpu::repack::tensor_traits<block_q8_0, 4, 4, GGML_TYPE_Q8_0> q8_0_4x4_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_q8_0, 8, 4, GGML_TYPE_Q8_0> q8_0_4x8_q8_0;

    // instances for ternary & 2-bit (Strategies A, B, C + 4x8 ablation + N-D super-tiled st4/st8)
    static const ggml::cpu::repack::tensor_traits<block_q2_0,   4, 4, GGML_TYPE_Q8_0>    q2_0_4x4_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_pq2_0,  4, 4, GGML_TYPE_Q8_0>    pq2_0_4x4_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_q2_0,   4, 4, GGML_TYPE_Q8_0, 8> q2_0_4x4_st8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_pq2_0,  4, 4, GGML_TYPE_Q8_0, 8> pq2_0_4x4_st8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_q2_0,   8, 4, GGML_TYPE_Q8_0>    q2_0_4x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_pq2_0,  8, 4, GGML_TYPE_Q8_0>    pq2_0_4x8_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_tq2_0,  4, 4, GGML_TYPE_Q8_K>    tq2_0_4x4_q8_K;
    static const ggml::cpu::repack::tensor_traits<block_ptq1_0, 4, 4, GGML_TYPE_Q8_0>    ptq1_0_4x4_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_tq1_0,  4, 4, GGML_TYPE_Q8_K>    tq1_0_4x4_q8_K;

    static const ggml::cpu::repack::ternary_tmac_tensor_traits<block_ptq1_0, 1> ptq1_0_c27_x16;
    static const ggml::cpu::repack::ternary_tmac_tensor_traits<block_tq1_0,  1> tq1_0_c27_x16;
    static const ggml::cpu::repack::ternary_tmac_tensor_traits<block_q2_0,   1> q2_0_c16_x16;
    static const ggml::cpu::repack::ternary_tmac_tensor_traits<block_pq2_0,  1> pq2_0_c16_x16;
    static const ggml::cpu::repack::ternary_tmac_tensor_traits<block_tq2_0,  1> tq2_0_c16_x16;

    static const ggml::cpu::repack::ternary_tmac_tensor_traits<block_ptq1_0, 4> ptq1_0_c27_x16_st4;
    static const ggml::cpu::repack::ternary_tmac_tensor_traits<block_tq1_0,  4> tq1_0_c27_x16_st4;
    static const ggml::cpu::repack::ternary_tmac_tensor_traits<block_q2_0,   4> q2_0_c16_x16_st4;
    static const ggml::cpu::repack::ternary_tmac_tensor_traits<block_pq2_0,  4> pq2_0_c16_x16_st4;
    static const ggml::cpu::repack::ternary_tmac_tensor_traits<block_tq2_0,  4> tq2_0_c16_x16_st4;

    static const ggml::cpu::repack::ternary_c14_tensor_traits<block_ptq1_0, ggml::cpu::repack::WUKONG_C14_VARIANT_PSIGNW, 4> ptq1_0_c14_psignw_x16_st4;
    static const ggml::cpu::repack::ternary_c14_tensor_traits<block_tq1_0,  ggml::cpu::repack::WUKONG_C14_VARIANT_PSIGNW, 4> tq1_0_c14_psignw_x16_st4;
    static const ggml::cpu::repack::ternary_c14_tensor_traits<block_tq2_0,  ggml::cpu::repack::WUKONG_C14_VARIANT_PSIGNW, 4> tq2_0_c14_psignw_x16_st4;

    static const ggml::cpu::repack::ternary_c27_c14_hybrid_tensor_traits<block_ptq1_0, 1> ptq1_0_c27_c14_hybrid_x16;
    static const ggml::cpu::repack::ternary_c27_c14_hybrid_tensor_traits<block_ptq1_0, 4> ptq1_0_c27_c14_hybrid_x16_st4;
    static const ggml::cpu::repack::ternary_c27_c14_hybrid_tensor_traits<block_tq1_0,  1> tq1_0_c27_c14_hybrid_x16;
    static const ggml::cpu::repack::ternary_c27_c14_hybrid_tensor_traits<block_tq1_0,  4> tq1_0_c27_c14_hybrid_x16_st4;

    static const ggml::cpu::repack::ternary_c14_tensor_traits<block_ptq1_0, ggml::cpu::repack::WUKONG_C14_VARIANT_PSIGNW> ptq1_0_c14_psignw_x16;
    static const ggml::cpu::repack::ternary_c14_tensor_traits<block_ptq1_0, ggml::cpu::repack::WUKONG_C14_VARIANT_XOR>    ptq1_0_c14_xor_x16;
    static const ggml::cpu::repack::ternary_c14_tensor_traits<block_ptq1_0, ggml::cpu::repack::WUKONG_C14_VARIANT_VPCMOV> ptq1_0_c14_vpcmov_x16;
    static const ggml::cpu::repack::ternary_c14_tensor_traits<block_ptq1_0, ggml::cpu::repack::WUKONG_C14_VARIANT_GEO>    ptq1_0_c14_geo_x16;

    static const ggml::cpu::repack::ternary_c14_tensor_traits<block_tq1_0,  ggml::cpu::repack::WUKONG_C14_VARIANT_PSIGNW> tq1_0_c14_psignw_x16;
    static const ggml::cpu::repack::ternary_c14_tensor_traits<block_tq1_0,  ggml::cpu::repack::WUKONG_C14_VARIANT_XOR>    tq1_0_c14_xor_x16;
    static const ggml::cpu::repack::ternary_c14_tensor_traits<block_tq1_0,  ggml::cpu::repack::WUKONG_C14_VARIANT_VPCMOV> tq1_0_c14_vpcmov_x16;
    static const ggml::cpu::repack::ternary_c14_tensor_traits<block_tq1_0,  ggml::cpu::repack::WUKONG_C14_VARIANT_GEO>    tq1_0_c14_geo_x16;

    static const ggml::cpu::repack::ternary_c14_tensor_traits<block_tq2_0,  ggml::cpu::repack::WUKONG_C14_VARIANT_PSIGNW> tq2_0_c14_psignw_x16;
    static const ggml::cpu::repack::ternary_c14_tensor_traits<block_tq2_0,  ggml::cpu::repack::WUKONG_C14_VARIANT_XOR>    tq2_0_c14_xor_x16;
    static const ggml::cpu::repack::ternary_c14_tensor_traits<block_tq2_0,  ggml::cpu::repack::WUKONG_C14_VARIANT_VPCMOV> tq2_0_c14_vpcmov_x16;
    static const ggml::cpu::repack::ternary_c14_tensor_traits<block_tq2_0,  ggml::cpu::repack::WUKONG_C14_VARIANT_GEO>    tq2_0_c14_geo_x16;

    // instances for RISC-V
    //
    // These implement outer-product style matrix multiplication kernels with
    // an interleave of 1.
#if defined __riscv_zvfh
    static const ggml::cpu::repack::tensor_traits<block_q4_0, 1, 16, GGML_TYPE_Q8_0> q4_0_16x1_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_q4_K, 1, 16, GGML_TYPE_Q8_K> q4_K_16x1_q8_K;
    static const ggml::cpu::repack::tensor_traits<block_iq4_nl, 1, 16, GGML_TYPE_Q8_0> iq4_nl_16x1_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_q8_0, 1, 16, GGML_TYPE_Q8_0> q8_0_16x1_q8_0;
    static const ggml::cpu::repack::tensor_traits<block_q2_K, 1, 16, GGML_TYPE_Q8_K> q2_K_16x1_q8_K;
#endif

    const bool x86_piledriver_simd =
        ggml_cpu_has_avx() && ggml_cpu_has_fma() && ggml_cpu_has_f16c() && ggml_cpu_has_ssse3();
    const char * cs_env = std::getenv("BEEHIVE_NUMA_COL_SPLIT");
    const bool col_split_on = (cs_env && cs_env[0] == '1');
    const bool use_supertile = ggml_topology_panel_supertile_enabled() && !col_split_on && ggml_n_dims(cur) == 2;
    const char * dst_env = std::getenv("BEEHIVE_DENSE_SUPERTILE");
    const bool dense_st_q4k = use_supertile && dst_env && (std::strcmp(dst_env, "1") == 0 || std::strcmp(dst_env, "all") == 0);
    const bool dense_st_q6k = use_supertile && dst_env &&
        (std::strcmp(dst_env, "1") == 0 || std::strcmp(dst_env, "all") == 0 || std::strcmp(dst_env, "q6k") == 0);

    if (cur->type == GGML_TYPE_Q4_0) {
        if (x86_piledriver_simd && !ggml_cpu_has_avx2()) {
            const int policy = ggml_cpu_repack_q4_0_auto_policy(cur);
            if (policy == 1 && cur->ne[1] % 4 == 0) {
                return &q4_0_4x4_q8_0;
            }
            if (policy == 2 && cur->ne[1] % 8 == 0) {
                return &q4_0_8x8_q8_0;
            }
            if (policy == 0) {
                return nullptr;
            }
        }
        if (ggml_cpu_has_avx2() || (ggml_cpu_has_sve() && ggml_cpu_has_matmul_int8() && ggml_cpu_get_sve_cnt() == QK8_0)) {
            if (cur->ne[1] % 8 == 0) {
                return &q4_0_8x8_q8_0;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_matmul_int8()) {
            if (cur->ne[1] % 4 == 0) {
                return &q4_0_4x8_q8_0;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 4 == 0) {
                return &q4_0_4x4_q8_0;
            }
        }
#if defined(__aarch64__) && !defined(__APPLE__)
        // no dotprod (e.g. Cortex-A53): AArch64 only, on 32-bit ARM the 4x8 kernels run scalar code
        // not on Apple: repacked weights cannot go to BLAS (Accelerate), which is faster there for large batches
        if (ggml_cpu_has_neon() && !ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 4 == 0) {
                return &q4_0_4x8_q8_0;
            }
        }
#endif
        if (ggml_cpu_has_vxe()) {
            if (cur->ne[1] % 4 == 0) {
                return &q4_0_4x4_q8_0;
            }
        }
        if (ggml_cpu_has_riscv_v()) {
            #if defined __riscv_zvfh
            switch (__riscv_vlenb() * 8) {
                case 128:  { break; } // TODO
                case 256:  { if (cur->ne[1] % 16 == 0) { return &q4_0_16x1_q8_0; } break; }
                case 512:  { break; } // TODO
                case 1024: { break; } // TODO
                default:   { return nullptr; }
            }
            #endif
        }
    } else if (cur->type == GGML_TYPE_Q3_K) {
        if (x86_piledriver_simd && !ggml_cpu_has_avx2()) {
            static int tmac_q3k = -1;
            if (tmac_q3k < 0) {
                tmac_q3k = wukong_tmac_autotune_beats_4x4(GGML_TYPE_Q3_K, 2048, 2048, nullptr, nullptr) ? 1 : 0;
            }
            if (tmac_q3k == 1 && ggml_n_dims(cur) == 2 && cur->ne[1] % 16 == 0) {
                return &q3_K_tmac_x16;
            }
            if (cur->ne[1] % 4 == 0 && ggml_cpu_repack_q3_K_auto_policy(cur) == 1) {
                return &q3_K_4x4_q8_K;
            }
        }
    } else if (cur->type == GGML_TYPE_Q4_K) {
        // Measure the representative Q4_K matrix once, at model load, and
        // choose the faster representation automatically. No opt-in switch.
        if (x86_piledriver_simd && !ggml_cpu_has_avx2()) {
            static int tmac_q4k = -1;
            if (tmac_q4k < 0) {
                tmac_q4k = wukong_tmac_autotune_beats_4x4(GGML_TYPE_Q4_K, 2048, 2048, nullptr, nullptr) ? 1 : 0;
            }
            if (tmac_q4k == 1 && ggml_n_dims(cur) == 2 && cur->ne[1] % 16 == 0) {
                return &q4_K_tmac_x16;
            }
        }
        if (ggml_cpu_has_avx2() || x86_piledriver_simd) {
            const int policy = ggml_cpu_repack_q4_K_auto_policy(cur);
            if (policy == 1 && cur->ne[1] % 4 == 0) {
                if (dense_st_q4k && cur->ne[1] >= 32) {
                    return &q4_K_4x4_st8_q8_K;
                }
                return &q4_K_4x4_q8_K;
            }
            if (policy == 2 && cur->ne[1] % 8 == 0) {
                return &q4_K_8x8_q8_K;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_matmul_int8()) {
            if (cur->ne[1] % 8 == 0) {
                return &q4_K_8x8_q8_K;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 8 == 0) {
                return &q4_K_8x4_q8_K;
            }
        }
        if (ggml_cpu_has_riscv_v()) {
            #if defined __riscv_zvfh
            switch (__riscv_vlenb() * 8) {
                case 128:  { break; } // TODO
                case 256:  { if (cur->ne[1] % 16 == 0) { return &q4_K_16x1_q8_K; } break; }
                case 512:  { break; } // TODO
                case 1024: { break; } // TODO
                default:   { return nullptr; }
            }
            #endif
        }
    } else if (cur->type == GGML_TYPE_Q2_K) {
        if (ggml_cpu_has_avx512()) {
            if (cur->ne[1] % 8 == 0) {
                return &q2_K_8x8_q8_K;
            }
        }
        if (ggml_cpu_has_riscv_v()) {
            #if defined __riscv_zvfh
            switch (__riscv_vlenb() * 8) {
                case 128:  { break; } // TODO
                case 256:  { if (cur->ne[1] % 16 == 0) { return &q2_K_16x1_q8_K; } break; }
                case 512:  { break; } // TODO
                case 1024: { break; } // TODO
                default:   { return nullptr; }
            }
            #endif
        }
    } else if (cur->type == GGML_TYPE_Q5_K) {
        if (ggml_cpu_has_neon() && ggml_cpu_has_matmul_int8()) {
            if (cur->ne[1] % 8 == 0) {
                return &q5_K_8x8_q8_K;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 8 == 0) {
                return &q5_K_8x4_q8_K;
            }
        }
    } else if (cur->type == GGML_TYPE_Q6_K) {
        if (x86_piledriver_simd && !ggml_cpu_has_avx2()) {
            const bool rows_ok = ggml_n_dims(cur) == 2 ? (cur->ne[1] >= 4) : (cur->ne[1] % 4 == 0);
            if (rows_ok && ggml_cpu_repack_q6_K_auto_policy(cur) == 1) {
                if (dense_st_q6k && cur->ne[1] >= 32) {
                    return &q6_K_4x4_st8_q8_K;
                }
                return &q6_K_4x4_q8_K;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_matmul_int8()) {
            if (cur->ne[1] % 8 == 0) {
                return &q6_K_8x8_q8_K;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 8 == 0) {
                return &q6_K_8x4_q8_K;
            }
        }
    } else if (cur->type == GGML_TYPE_IQ4_NL) {
        if (ggml_cpu_has_avx2()) {
            if (cur->ne[1] % 8 == 0) {
                return &iq4_nl_8x8_q8_0;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 4 == 0) {
                return &iq4_nl_4x4_q8_0;
            }
        }
        if (ggml_cpu_has_riscv_v()) {
            #if defined __riscv_zvfh
            switch (__riscv_vlenb() * 8) {
                case 128:  { break; } // TODO
                case 256:  { if (cur->ne[1] % 16 == 0) { return &iq4_nl_16x1_q8_0; } break; }
                case 512:  { break; } // TODO
                case 1024: { break; } // TODO
                default:   { return nullptr; }
            }
            #endif
        }
    } else if (cur->type == GGML_TYPE_MXFP4) {
        if (ggml_cpu_has_avx2()) {
            if (cur->ne[1] % 8 == 0) {
                return &mxfp4_8x8_q8_0;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 4 == 0) {
                return &mxfp4_4x4_q8_0;
            }
        }
    } else if (cur->type == GGML_TYPE_Q8_0) {
        // Wukong CPU specialization: the same-size Q8_0 4-row interleave already
        // owned by CPU_REPACK, with SIMD gemv/gemm added for x86 AVX2/VNNI and
        // native 128-bit Piledriver/AVX+FMA+F16C+SSSE3 kernels (without AVX2).
        const bool x86_wukong_simd =
            ggml_cpu_has_avx2() ||
            (ggml_cpu_has_avx() && ggml_cpu_has_fma() && ggml_cpu_has_f16c() && ggml_cpu_has_ssse3());
        if (x86_wukong_simd) {
            const int blocklen = ggml_wukong_cpu_q8_0_blocklen();
            if (blocklen != 0 && cur->ne[1] % 4 == 0) {
                const bool vnni_no_int8 =
                    ggml_cpu_has_avx_vnni() && !ggml_cpu_has_avx_vnni_int8();
                const bool vnni_fallback =
                    (blocklen == 4 && vnni_no_int8 && !ggml_wukong_cpu_q8_0_4x4_forced()) ||
                    (blocklen == 8 && vnni_no_int8 && !ggml_wukong_cpu_q8_0_forced());
                if (vnni_fallback) {
                    ggml_wukong_cpu_q8_0_dispatch_note(
                        "fallback: VNNI stays native; set repack4x4 or repack4x8 to force",
                        "native-gguf");
                } else {
                    ggml_wukong_cpu_q8_0_dispatch_note(blocklen == 8
                        ? "selected q8_0 4x8 CPU_REPACK kernel"
                        : "selected q8_0 4x4 CPU_REPACK kernel",
                        ggml_wukong_cpu_q8_0_kernel_name(blocklen));
                    if (blocklen == 8) {
                        return &q8_0_4x8_q8_0;
                    }
                    return &q8_0_4x4_q8_0;
                }
            }
            if (blocklen != 0 && cur->ne[1] % 4 != 0) {
                ggml_wukong_cpu_q8_0_dispatch_note("fallback: Q8_0 rows are not a multiple of 4", "native-gguf");
            }
            if (blocklen == 0 && ggml_wukong_cpu_is_explicit()) {
                ggml_wukong_cpu_q8_0_dispatch_note("native-gguf (GGML_WUKONG_CPU=off)", "native-gguf");
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_matmul_int8()) {
            if (cur->ne[1] % 4 == 0) {
                return &q8_0_4x8_q8_0;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 4 == 0) {
                return &q8_0_4x4_q8_0;
            }
        }
#if defined(__aarch64__) && !defined(__APPLE__)
        // no dotprod (e.g. Cortex-A53): AArch64 only, on 32-bit ARM the 4x8 kernels run scalar code
        // not on Apple: repacked weights cannot go to BLAS (Accelerate), which is faster there for large batches
        if (ggml_cpu_has_neon() && !ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 4 == 0) {
                return &q8_0_4x8_q8_0;
            }
        }
#endif
        if (ggml_cpu_has_riscv_v()) {
            #if defined __riscv_zvfh
            switch (__riscv_vlenb() * 8) {
                case 128:  { break; } // TODO
                case 256:  { if (cur->ne[1] % 16 == 0) { return &q8_0_16x1_q8_0; } break; }
                case 512:  { break; } // TODO
                case 1024: { break; } // TODO
                default:   { return nullptr; }
            }
            #endif
        }
    } else if (cur->type == GGML_TYPE_Q1_0) {
        if (ggml_cpu_has_neon() && ggml_cpu_has_matmul_int8()) {
            if (cur->ne[1] % 4 == 0) {
                return &q1_0_4x8_q8_0;
            }
        }
        if (ggml_cpu_has_neon() && ggml_cpu_has_dotprod()) {
            if (cur->ne[1] % 4 == 0) {
                return &q1_0_4x4_q8_0;
            }
        }
    } else if (ggml_n_dims(cur) == 2 &&
               (cur->type == GGML_TYPE_Q2_0 || cur->type == GGML_TYPE_PQ2_0 || cur->type == GGML_TYPE_TQ2_0 ||
                cur->type == GGML_TYPE_PTQ1_0 || cur->type == GGML_TYPE_TQ1_0)) {
        const ggml_beehive_ternary_mode mode = ggml_beehive_get_ternary_mode_for_type(cur->type);
        const ggml_beehive_ternary_workload wl = ggml_beehive_get_ternary_workload();
        const ggml_wukong_ternary_repack pol = ggml_wukong_get_ternary_repack_policy();
        if (mode != BEEHIVE_TERNARY_GENERIC && pol != WUKONG_TERNARY_REPACK_OFF &&
            (x86_piledriver_simd || ggml_cpu_has_ssse3())) {
            const bool is_lmhead = (cur->ne[1] >= 32768);
            const bool is_c14_mode = (mode >= BEEHIVE_TERNARY_C14 && mode <= BEEHIVE_TERNARY_C14_GEO);
            const bool is_hybrid_mode = (mode == BEEHIVE_TERNARY_HYBRID) ||
                                        (!is_c14_mode && wl == BEEHIVE_TERNARY_WL_HYBRID &&
                                         (cur->type == GGML_TYPE_PTQ1_0 || cur->type == GGML_TYPE_TQ1_0));
            const bool is_prefill_wl = (!is_c14_mode && !is_hybrid_mode && wl == BEEHIVE_TERNARY_WL_PREFILL &&
                                        (cur->type == GGML_TYPE_PTQ1_0 || cur->type == GGML_TYPE_TQ1_0 || cur->type == GGML_TYPE_TQ2_0));
            const bool want_x16 = (pol == WUKONG_TERNARY_REPACK_X16) ||
                                  (pol == WUKONG_TERNARY_REPACK_AUTO && (mode == BEEHIVE_TERNARY_C || is_c14_mode || is_hybrid_mode || is_prefill_wl));
            const bool want_4x8 = (pol == WUKONG_TERNARY_REPACK_4X8);
            const bool want_4x4 = (pol == WUKONG_TERNARY_REPACK_4X4) ||
                                  (pol == WUKONG_TERNARY_REPACK_AUTO && (mode == BEEHIVE_TERNARY_A || mode == BEEHIVE_TERNARY_B));
            const bool st4_ok = use_supertile && cur->ne[1] >= 64 && cur->ne[1] % 64 == 0;
            if (want_x16 && cur->ne[1] % 16 == 0) {
                // lm_head (ne[1] >= 32768) only ever runs nr==1 GEMV: on !AVX2 (Piledriver) keep C-27 x16_st4
                // with zero C-14/dual bloat; on AVX2, 256-bit C-14 x16_st4 beats C-27 on both GEMV and GEMM.
                const bool allow_c14_here = !is_lmhead || ggml_cpu_has_avx2();
                if (!is_lmhead && is_hybrid_mode && (cur->type == GGML_TYPE_PTQ1_0 || cur->type == GGML_TYPE_TQ1_0)) {
                    if (cur->type == GGML_TYPE_PTQ1_0) return st4_ok ? (const ggml::cpu::tensor_traits *)&ptq1_0_c27_c14_hybrid_x16_st4 : (const ggml::cpu::tensor_traits *)&ptq1_0_c27_c14_hybrid_x16;
                    return st4_ok ? (const ggml::cpu::tensor_traits *)&tq1_0_c27_c14_hybrid_x16_st4 : (const ggml::cpu::tensor_traits *)&tq1_0_c27_c14_hybrid_x16;
                }
                if (allow_c14_here && (is_c14_mode || is_prefill_wl)) {
                    const ggml_beehive_ternary_mode eff_c14 = is_c14_mode ? mode : BEEHIVE_TERNARY_C14;
                    switch (cur->type) {
                        case GGML_TYPE_PTQ1_0:
                            if (eff_c14 == BEEHIVE_TERNARY_C14_XOR)    return &ptq1_0_c14_xor_x16;
                            if (eff_c14 == BEEHIVE_TERNARY_C14_VPCMOV) return &ptq1_0_c14_vpcmov_x16;
                            if (eff_c14 == BEEHIVE_TERNARY_C14_GEO)    return &ptq1_0_c14_geo_x16;
                            return st4_ok ? (const ggml::cpu::tensor_traits *)&ptq1_0_c14_psignw_x16_st4 : (const ggml::cpu::tensor_traits *)&ptq1_0_c14_psignw_x16;
                        case GGML_TYPE_TQ1_0:
                            if (eff_c14 == BEEHIVE_TERNARY_C14_XOR)    return &tq1_0_c14_xor_x16;
                            if (eff_c14 == BEEHIVE_TERNARY_C14_VPCMOV) return &tq1_0_c14_vpcmov_x16;
                            if (eff_c14 == BEEHIVE_TERNARY_C14_GEO)    return &tq1_0_c14_geo_x16;
                            return st4_ok ? (const ggml::cpu::tensor_traits *)&tq1_0_c14_psignw_x16_st4 : (const ggml::cpu::tensor_traits *)&tq1_0_c14_psignw_x16;
                        case GGML_TYPE_TQ2_0:
                            if (eff_c14 == BEEHIVE_TERNARY_C14_XOR)    return &tq2_0_c14_xor_x16;
                            if (eff_c14 == BEEHIVE_TERNARY_C14_VPCMOV) return &tq2_0_c14_vpcmov_x16;
                            if (eff_c14 == BEEHIVE_TERNARY_C14_GEO)    return &tq2_0_c14_geo_x16;
                            return st4_ok ? (const ggml::cpu::tensor_traits *)&tq2_0_c14_psignw_x16_st4 : (const ggml::cpu::tensor_traits *)&tq2_0_c14_psignw_x16;
                        default: break;
                    }
                }
                if (use_supertile && cur->ne[1] >= 64 && cur->ne[1] % 64 == 0) {
                    switch (cur->type) {
                        case GGML_TYPE_PTQ1_0: return &ptq1_0_c27_x16_st4;
                        case GGML_TYPE_TQ1_0:  return &tq1_0_c27_x16_st4;
                        case GGML_TYPE_Q2_0:   return &q2_0_c16_x16_st4;
                        case GGML_TYPE_PQ2_0:  return &pq2_0_c16_x16_st4;
                        case GGML_TYPE_TQ2_0:  return &tq2_0_c16_x16_st4;
                        default: break;
                    }
                }
                switch (cur->type) {
                    case GGML_TYPE_PTQ1_0: return &ptq1_0_c27_x16;
                    case GGML_TYPE_TQ1_0:  return &tq1_0_c27_x16;
                    case GGML_TYPE_Q2_0:   return &q2_0_c16_x16;
                    case GGML_TYPE_PQ2_0:  return &pq2_0_c16_x16;
                    case GGML_TYPE_TQ2_0:  return &tq2_0_c16_x16;
                    default: break;
                }
            }
            if (want_4x8 && cur->ne[1] % 4 == 0) {
                switch (cur->type) {
                    case GGML_TYPE_Q2_0:   return &q2_0_4x8_q8_0;
                    case GGML_TYPE_PQ2_0:  return &pq2_0_4x8_q8_0;
                    default: break;
                }
            }
            if ((want_4x4 || want_4x8 || want_x16) && cur->ne[1] % 4 == 0) {
                if (dense_st_q4k && cur->ne[1] >= 32) {
                    switch (cur->type) {
                        case GGML_TYPE_Q2_0:   return &q2_0_4x4_st8_q8_0;
                        case GGML_TYPE_PQ2_0:  return &pq2_0_4x4_st8_q8_0;
                        default: break;
                    }
                }
                switch (cur->type) {
                    case GGML_TYPE_Q2_0:   return &q2_0_4x4_q8_0;
                    case GGML_TYPE_PQ2_0:  return &pq2_0_4x4_q8_0;
                    case GGML_TYPE_TQ2_0:  return &tq2_0_4x4_q8_K;
                    case GGML_TYPE_PTQ1_0: return &ptq1_0_4x4_q8_0;
                    case GGML_TYPE_TQ1_0:  return &tq1_0_4x4_q8_K;
                    default: break;
                }
            }
        }
    }

    return nullptr;
}

static enum ggml_status ggml_backend_cpu_repack_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    tensor->extra = (void *) const_cast<ggml::cpu::tensor_traits *>(ggml_repack_get_optimal_repack_type(tensor));

    GGML_UNUSED(buffer);
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cpu_repack_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor,
                                                       const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(size == ggml_nbytes(tensor));

    auto tensor_traits = (ggml::cpu::repack::tensor_traits_base *) tensor->extra;
    GGML_ASSERT(tensor_traits != nullptr);
    auto OK            = tensor_traits->repack(tensor, data, size);

    GGML_ASSERT(OK == 0);
    if (ggml_topology_numa_shard_enabled() &&
        ggml_n_dims(tensor) == 2 && tensor->ne[2] == 1 && tensor->ne[3] == 1 && size >= 65536) {
        ggml_topology_bind_tensor_numa_shards_ex(
            tensor->data,
            tensor->ne[1],
            tensor_traits->repacked_row_bytes(tensor),
            tensor_traits->nb_cols(),
            tensor_traits->super_tile_rows());
    }
    GGML_UNUSED(buffer);
}

static const char * ggml_backend_cpu_repack_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_REPACK";

    GGML_UNUSED(buft);
}

static void ggml_backend_cpu_repack_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    auto * traits = (ggml::cpu::repack::tensor_traits_base *) tensor->extra;
    if (offset == 0 && size == ggml_nbytes(tensor) && traits != nullptr &&
        traits->to_native(tensor, data, size)) {
        return;
    }
    GGML_ABORT("CPU_REPACK: refusing to expose packed storage as canonical GGUF bytes");

    GGML_UNUSED(buffer);
}

static void (*g_repack_orig_free_buffer)(ggml_backend_buffer_t) = nullptr;

static void ggml_backend_cpu_repack_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    if (buffer) {
        void * base = ggml_backend_buffer_get_base(buffer);
        size_t size = ggml_backend_buffer_get_size(buffer);
        ggml::cpu::repack::wukong_c14_dual_release_range(base, size);
        ggml::cpu::repack::wukong_vlut_dual_release_range(base, size);
        if (g_repack_orig_free_buffer) {
            g_repack_orig_free_buffer(buffer);
        }
    }
}

static ggml_backend_buffer_t ggml_backend_cpu_repack_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);

    if (buffer == nullptr) {
        return nullptr;
    }

    if (!ggml_topology_numa_shard_enabled() && size >= 65536) {
        void * base = ggml_backend_buffer_get_base(buffer);
        if (base != nullptr) {
            ggml_topology_interleave_memory(base, size);
        }
    }

    if (!g_repack_orig_free_buffer && buffer->iface.free_buffer) {
        g_repack_orig_free_buffer = buffer->iface.free_buffer;
    }
    buffer->buft              = buft;
    buffer->iface.free_buffer = ggml_backend_cpu_repack_buffer_free_buffer;
    buffer->iface.init_tensor = ggml_backend_cpu_repack_buffer_init_tensor;
    buffer->iface.set_tensor  = ggml_backend_cpu_repack_buffer_set_tensor;
    buffer->iface.get_tensor  = ggml_backend_cpu_repack_buffer_get_tensor;
    buffer->iface.cpy_tensor  = nullptr;
    return buffer;
}

static size_t ggml_backend_cpu_repack_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return TENSOR_ALIGNMENT;

    GGML_UNUSED(buft);
}

static bool ggml_backend_cpu_repack_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return true;
}

namespace ggml::cpu::repack {
class extra_buffer_type : ggml::cpu::extra_buffer_type {
    bool supports_op(ggml_backend_dev_t, const struct ggml_tensor * op) override {
        if (    op->op == GGML_OP_MUL_MAT &&
                op->src[0]->buffer &&
                (ggml_n_dims(op->src[0]) == 2) &&
                op->src[0]->buffer->buft == ggml_backend_cpu_repack_buffer_type() &&
                ggml_repack_get_optimal_repack_type(op->src[0])
                ) {
            if (op->src[1]->buffer && !ggml_backend_buft_is_host(op->src[1]->buffer->buft)) {
                return false;
            }
            if (op->src[1]->type == GGML_TYPE_F32) {
                return true;
            }
            //if (op->src[1]->type == GGML_TYPE_Q8_0) {
            //    return true;
            //}
            // may be possible if Q8_0 packed...
        } else if (op->op == GGML_OP_MUL_MAT_ID
                && op->src[0]->buffer
                && (ggml_n_dims(op->src[0]) == 3)
                && op->src[0]->buffer->buft == ggml_backend_cpu_repack_buffer_type()
                && ggml_repack_get_optimal_repack_type(op->src[0])
                ) {
            if (op->src[1]->buffer && !ggml_backend_buft_is_host(op->src[1]->buffer->buft)) {
                return false;
            }
            if (op->src[1]->type == GGML_TYPE_F32) {
                return true;
            }
            //if (op->src[1]->type == GGML_TYPE_Q8_0) {
            //    return true;
            //}
        } else if (op->op == GGML_OP_GET_ROWS
                && op->src[0]->buffer
                && op->src[0]->type == GGML_TYPE_Q6_K
                && (ggml_n_dims(op->src[0]) == 2)
                && op->src[0]->buffer->buft == ggml_backend_cpu_repack_buffer_type()
                && op->src[0]->extra
                && ((const ggml::cpu::repack::tensor_traits_base *)op->src[0]->extra)->supports_get_rows()
                && (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16)) {
            if (op->src[1]->buffer && !ggml_backend_buft_is_host(op->src[1]->buffer->buft)) {
                return false;
            }
            return true;
        }
        return false;
    }

    ggml::cpu::tensor_traits * get_tensor_traits(const struct ggml_tensor * op) override {
        if (op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID || op->op == GGML_OP_GET_ROWS) {
            if (op->src[0]->buffer && op->src[0]->buffer->buft == ggml_backend_cpu_repack_buffer_type()) {
                return (ggml::cpu::tensor_traits *) op->src[0]->extra;
            }
        }
        return nullptr;
    }
};
}  // namespace ggml::cpu::repack

static size_t ggml_backend_cpu_repack_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    GGML_UNUSED(buft);
    if (tensor && tensor->type == GGML_TYPE_Q6_K && ggml_n_dims(tensor) == 2 && (tensor->ne[1] % 4 != 0)) {
        if (ggml_repack_get_optimal_repack_type(tensor) != nullptr) {
            const int64_t padded_rows = ((tensor->ne[1] + 3) / 4) * 4;
            return (size_t) padded_rows * ggml_row_size(tensor->type, tensor->ne[0]) * (size_t) tensor->ne[2] * (size_t) tensor->ne[3];
        }
    }
    if (tensor && (tensor->type == GGML_TYPE_PTQ1_0 || tensor->type == GGML_TYPE_TQ1_0) && ggml_n_dims(tensor) == 2) {
        const auto * traits = (const ggml::cpu::repack::tensor_traits_base *) ggml_repack_get_optimal_repack_type(tensor);
        if (traits != nullptr) {
            const size_t repacked_bytes = traits->repacked_row_bytes(tensor) * (size_t) tensor->ne[1] * (size_t) tensor->ne[2] * (size_t) tensor->ne[3];
            return std::max<size_t>(ggml_nbytes(tensor), repacked_bytes);
        }
    }
    return ggml_nbytes(tensor);
}

ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type_repack = {
        /* .iface    = */ {
                           /* .get_name             = */ ggml_backend_cpu_repack_buffer_type_get_name,
                           /* .alloc_buffer         = */ ggml_backend_cpu_repack_buffer_type_alloc_buffer,
                           /* .alloc_buffer_n       = */ nullptr,
                           /* .get_alignment        = */ ggml_backend_cpu_repack_buffer_type_get_alignment,
                           /* .get_max_size         = */ nullptr,  // defaults to SIZE_MAX
                           /* .get_alloc_size       = */ ggml_backend_cpu_repack_buffer_type_get_alloc_size,
                           /* .get_alloc_size_n     = */ NULL,
                           /* .is_host              = */ ggml_backend_cpu_repack_buffer_type_is_host,
                           },
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ new ggml::cpu::repack::extra_buffer_type(),
    };

    return &ggml_backend_cpu_buffer_type_repack;
}
