// Exercise the Prism quantization ABI from C, including non-MSVC compilers.
#include "ggml-quants.h"

#include <stddef.h>
#include <stdio.h>
#include <string.h>

static_assert(QK_PQ2_0 == 128, "PQ2_0 group width changed");
static_assert(QK_PTQ1_0 == 128, "PTQ1_0 group width changed");
static_assert(QK2_0 == 64, "Q2_0 group width changed");
static_assert(sizeof(block_q2_0) == 18, "Q2_0 GGUF block layout changed");
static_assert(sizeof(block_pq2_0) == 34, "PQ2_0 GGUF block layout changed");
static_assert(sizeof(block_ptq1_0) == 28, "PTQ1_0 GGUF block layout changed");
static_assert(sizeof(block_tq1_0) == 54, "TQ1_0 GGUF block layout changed");
static_assert(sizeof(block_tq2_0) == 66, "TQ2_0 GGUF block layout changed");
static_assert(offsetof(block_pq2_0, qs) == 2, "PQ2_0 code offset changed");
static_assert(offsetof(block_ptq1_0, d) == 26, "PTQ1_0 scale offset changed");

int main(void) {
    float input[2 * QK_K];
    float output[2 * QK_K];
    block_q2_0  q2[4];
    block_pq2_0 pq[2];
    block_ptq1_0 ptq[2];
    block_tq1_0 tq1[2];
    block_tq2_0 tq2[2];

    // Two independently scaled ternary blocks must round-trip exactly.
    for (int i = 0; i < 2 * QK_PQ2_0; ++i) {
        input[i] = (float) (i % 3 - 1) * (i < QK_PQ2_0 ? 1.0f : 2.0f);
    }

    quantize_row_pq2_0_ref(input, pq, 2 * QK_PQ2_0);
    dequantize_row_pq2_0(pq, output, 2 * QK_PQ2_0);
    for (int i = 0; i < 2 * QK_PQ2_0; ++i) {
        if (output[i] != input[i]) {
            fprintf(stderr, "PQ2_0 round-trip failed at %d\n", i);
            return 1;
        }
    }

    quantize_row_ptq1_0_ref(input, ptq, 2 * QK_PTQ1_0);
    dequantize_row_ptq1_0(ptq, output, 2 * QK_PTQ1_0);
    for (int i = 0; i < 2 * QK_PTQ1_0; ++i) {
        if (output[i] != input[i]) {
            fprintf(stderr, "PTQ1_0 round-trip failed at %d\n", i);
            return 1;
        }
    }

    // Exhaustive 243 (3^5) trit-tuple roundtrip across all 128 positions of PTQ1_0,
    // plus PQ2_0 and group-64 Q2_0 lossless ternary checks across varied scales.
    {
        const float scales[] = { 1.0f, 0.5f, 0.0625f, 2.5f, 0.0f };
        for (size_t s = 0; s < sizeof(scales) / sizeof(scales[0]); ++s) {
            const float sc = scales[s];
            float t_in[256];
            float t_out[256];
            block_ptq1_0 b_ptq[2];
            block_pq2_0  b_pq2[2];
            block_q2_0   b_q2[4];

            for (int base = 0; base < 243; base += 24) {
                for (int blk = 0; blk < 2; ++blk) {
                    // Fill 24 5-trit groups (120 trits) + 8 tail trits in qh (2 4-trit groups)
                    for (int g = 0; g < 24; ++g) {
                        int code = (base + g + blk * 7) % 243;
                        for (int k = 0; k < 5; ++k) {
                            const int trit = (code % 3) - 1;
                            t_in[blk * QK_PTQ1_0 + g * 5 + k] = (float) trit * sc;
                            code /= 3;
                        }
                    }
                    for (int g = 0; g < 2; ++g) {
                        int code = (base + g * 13 + blk * 17) % 81;
                        for (int k = 0; k < 4; ++k) {
                            const int trit = (code % 3) - 1;
                            t_in[blk * QK_PTQ1_0 + 120 + g * 4 + k] = (float) trit * sc;
                            code /= 3;
                        }
                    }
                }

                quantize_row_ptq1_0_ref(t_in, b_ptq, 256);
                dequantize_row_ptq1_0(b_ptq, t_out, 256);
                for (int i = 0; i < 256; ++i) {
                    if (t_out[i] != t_in[i]) {
                        fprintf(stderr, "PTQ1_0 exhaustive round-trip failed at base=%d scale=%g i=%d: got=%g exp=%g\n",
                                base, sc, i, t_out[i], t_in[i]);
                        return 1;
                    }
                }

                quantize_row_pq2_0_ref(t_in, b_pq2, 256);
                dequantize_row_pq2_0(b_pq2, t_out, 256);
                for (int i = 0; i < 256; ++i) {
                    if (t_out[i] != t_in[i]) {
                        fprintf(stderr, "PQ2_0 exhaustive round-trip failed at base=%d scale=%g i=%d: got=%g exp=%g\n",
                                base, sc, i, t_out[i], t_in[i]);
                        return 1;
                    }
                }

                quantize_row_q2_0_ref(t_in, b_q2, 256);
                dequantize_row_q2_0(b_q2, t_out, 256);
                for (int i = 0; i < 256; ++i) {
                    if (t_out[i] != t_in[i]) {
                        fprintf(stderr, "Q2_0 ternary round-trip failed at base=%d scale=%g i=%d: got=%g exp=%g\n",
                                base, sc, i, t_out[i], t_in[i]);
                        return 1;
                    }
                }
            }
        }
    }

    // Q2_0 and PQ2_0 must preserve all 4 codes {0,1,2,3} -> {-1, 0, +1, +2}*d, including code 3 (+2).
    // Note: quantize_row_q2_0_ref sets d=amax, so test raw code 3 (byte 0xE4 = 0,1,2,3) directly.
    for (int b = 0; b < 4; ++b) {
        q2[b].d = ggml_fp32_to_fp16(b < 2 ? 1.0f : 1.5f);
        memset(q2[b].qs, 0xE4, sizeof(q2[b].qs));
    }
    dequantize_row_q2_0(q2, output, 4 * QK2_0);
    for (int i = 0; i < 4 * QK2_0; ++i) {
        const float expected = (float) ((i % 4) - 1) * (i < 2 * QK2_0 ? 1.0f : 1.5f);
        if (output[i] != expected) {
            fprintf(stderr, "Q2_0 4-level (+2) dequant failed at %d (got=%g exp=%g)\n", i, output[i], expected);
            return 1;
        }
    }
    for (int b = 0; b < 2; ++b) {
        pq[b].d = ggml_fp32_to_fp16(b == 0 ? 1.0f : 1.5f);
        memset(pq[b].qs, 0xE4, sizeof(pq[b].qs));
    }
    dequantize_row_pq2_0(pq, output, 2 * QK_PQ2_0);
    for (int i = 0; i < 2 * QK_PQ2_0; ++i) {
        const float expected = (float) ((i % 4) - 1) * (i < QK_PQ2_0 ? 1.0f : 1.5f);
        if (output[i] != expected) {
            fprintf(stderr, "PQ2_0 4-level (+2) dequant failed at %d (got=%g exp=%g)\n", i, output[i], expected);
            return 1;
        }
    }

    // TQ1_0 and TQ2_0 exact ternary round-trip (2 * QK_K = 512 elements).
    for (int i = 0; i < 2 * QK_K; ++i) {
        input[i] = (float) ((i % 3) - 1) * (i < QK_K ? 1.0f : 2.0f);
    }
    quantize_row_tq1_0_ref(input, tq1, 2 * QK_K);
    dequantize_row_tq1_0(tq1, output, 2 * QK_K);
    for (int i = 0; i < 2 * QK_K; ++i) {
        if (output[i] != input[i]) {
            fprintf(stderr, "TQ1_0 round-trip failed at %d\n", i);
            return 1;
        }
    }
    quantize_row_tq2_0_ref(input, tq2, 2 * QK_K);
    dequantize_row_tq2_0(tq2, output, 2 * QK_K);
    for (int i = 0; i < 2 * QK_K; ++i) {
        if (output[i] != input[i]) {
            fprintf(stderr, "TQ2_0 round-trip failed at %d\n", i);
            return 1;
        }
    }

    // Antipodal symmetry f(-w) = -f(w) strictly holds for PTQ1_0, TQ1_0, and TQ2_0 (including odd block count nb=3),
    // while Q2_0 and PQ2_0 must remain asymmetric for code 3 (+2).
    {
        const int nb_odd = 3;
        float pos_ptq[3 * QK_PTQ1_0], neg_ptq[3 * QK_PTQ1_0], out_pos[3 * QK_K], out_neg[3 * QK_K];
        block_ptq1_0 b_pos_ptq[3], b_neg_ptq[3];
        for (int i = 0; i < nb_odd * QK_PTQ1_0; ++i) {
            const int trit = (i % 3) - 1;
            const float sc = 0.5f * (float) (1 + i / QK_PTQ1_0);
            pos_ptq[i] = (float) trit * sc;
            neg_ptq[i] = -pos_ptq[i];
        }
        quantize_row_ptq1_0_ref(pos_ptq, b_pos_ptq, nb_odd * QK_PTQ1_0);
        quantize_row_ptq1_0_ref(neg_ptq, b_neg_ptq, nb_odd * QK_PTQ1_0);
        dequantize_row_ptq1_0(b_pos_ptq, out_pos, nb_odd * QK_PTQ1_0);
        dequantize_row_ptq1_0(b_neg_ptq, out_neg, nb_odd * QK_PTQ1_0);
        for (int i = 0; i < nb_odd * QK_PTQ1_0; ++i) {
            if (out_pos[i] != pos_ptq[i] || out_neg[i] != -out_pos[i]) {
                fprintf(stderr, "PTQ1_0 antipodal symmetry failed at %d\n", i);
                return 1;
            }
        }

        float pos_k[3 * QK_K], neg_k[3 * QK_K];
        block_tq1_0 b_pos_tq1[3], b_neg_tq1[3];
        block_tq2_0 b_pos_tq2[3], b_neg_tq2[3];
        for (int i = 0; i < nb_odd * QK_K; ++i) {
            const int trit = ((i * 7) % 3) - 1;
            const float sc = 0.25f * (float) (1 + i / QK_K);
            pos_k[i] = (float) trit * sc;
            neg_k[i] = -pos_k[i];
        }
        quantize_row_tq1_0_ref(pos_k, b_pos_tq1, nb_odd * QK_K);
        quantize_row_tq1_0_ref(neg_k, b_neg_tq1, nb_odd * QK_K);
        dequantize_row_tq1_0(b_pos_tq1, out_pos, nb_odd * QK_K);
        dequantize_row_tq1_0(b_neg_tq1, out_neg, nb_odd * QK_K);
        for (int i = 0; i < nb_odd * QK_K; ++i) {
            if (out_pos[i] != pos_k[i] || out_neg[i] != -out_pos[i]) {
                fprintf(stderr, "TQ1_0 antipodal symmetry failed at %d\n", i);
                return 1;
            }
        }

        quantize_row_tq2_0_ref(pos_k, b_pos_tq2, nb_odd * QK_K);
        quantize_row_tq2_0_ref(neg_k, b_neg_tq2, nb_odd * QK_K);
        dequantize_row_tq2_0(b_pos_tq2, out_pos, nb_odd * QK_K);
        dequantize_row_tq2_0(b_neg_tq2, out_neg, nb_odd * QK_K);
        for (int i = 0; i < nb_odd * QK_K; ++i) {
            if (out_pos[i] != pos_k[i] || out_neg[i] != -out_pos[i]) {
                fprintf(stderr, "TQ2_0 antipodal symmetry failed at %d\n", i);
                return 1;
            }
        }
    }

    printf("test-prism-quants: OK (PQ2_0, PTQ1_0, Q2_0, TQ1_0, TQ2_0 roundtrips + antipodal verified)\n");
    return 0;
}
