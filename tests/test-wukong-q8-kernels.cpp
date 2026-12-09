// Correctness tests for the Wukong Q8_0 CPU_REPACK kernels.
//
// The test builds the exact block_q8_0x4 interleave consumed by CPU_REPACK,
// calls the public gemv/gemm entry points (native SIMD on AVX2, generic
// otherwise), and compares every output against a scalar reference computed
// from the original block_q8_0 rows.
//
// It covers random values, signed extremes (-127/+127), zero scales, tiny and
// large scales, K values that are not a multiple of four blocks, and both the
// 4x4 and 4x8 interleave layouts.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-topology.h"

#include "../ggml/src/ggml-quants.h"
#include "../ggml/src/ggml-cpu/repack.h"
#include "../ggml/src/ggml-cpu/wukong-cpu.h"
#include "../ggml/src/ggml-cpu/wukong-tmac.h"
#include "../ggml/src/ggml-cpu/wukong-ternary.h"
#include "../ggml/src/ggml-cpu/wukong-vlut.h"

#undef NDEBUG
#ifdef _WIN32
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#endif
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <random>
#include <vector>

namespace {

struct tensor_q8 {
    int nrows = 0;
    int nblocks = 0;
    std::vector<block_q8_0> data; // row-major [nrows][nblocks]
};

static tensor_q8 make_tensor(int nrows, int nblocks, std::mt19937 & rng, int mode) {
    tensor_q8 t;
    t.nrows = nrows;
    t.nblocks = nblocks;
    t.data.resize((size_t) nrows * nblocks);

    std::uniform_int_distribution<int> qdist(-127, 127);
    std::uniform_int_distribution<int> qdist_full(-128, 127);
    std::uniform_int_distribution<int> qext(-1, 1);

    float fixed_scale = -1.0f;
    if (mode == 1) {
        fixed_scale = 0.0f;
    } else if (mode == 2) {
        fixed_scale = 1e-8f;
    } else if (mode == 3) {
        fixed_scale = 1e4f;
    }

    std::uniform_real_distribution<float> ddist(0.001f, 0.05f);

    for (int r = 0; r < nrows; ++r) {
        for (int b = 0; b < nblocks; ++b) {
            block_q8_0 & blk = t.data[(size_t) r * nblocks + b];
            blk.d = ggml_fp32_to_fp16(fixed_scale >= 0.0f ? fixed_scale : ddist(rng));
            for (int j = 0; j < QK8_0; ++j) {
                if (mode == 4) {
                    // Alternating signed extremes.
                    blk.qs[j] = (int8_t) ((j & 1) ? -127 : 127) * (int8_t) qext(rng);
                } else if (mode == 5) {
                    // Complete representable int8 range, including -128.
                    blk.qs[j] = (int8_t) qdist_full(rng);
                } else if (mode == 6) {
                    // -128/127/0 checkerboard: the -128 x -128 correction path.
                    blk.qs[j] = (int8_t) ((j % 3) == 0 ? -128 : ((j % 3) == 1 ? 127 : 0));
                } else if (mode == 7) {
                    // All -128 on both sides: worst-case pair saturation.
                    blk.qs[j] = (int8_t) -128;
                } else {
                    blk.qs[j] = (int8_t) qdist(rng);
                }
            }
        }
    }
    return t;
}

static void pack_q8_0x4(const tensor_q8 & t, int blocklen, std::vector<block_q8_0x4> & out) {
    assert(t.nrows % 4 == 0);
    const int ngroups = t.nrows / 4;
    out.assign((size_t) ngroups * t.nblocks, block_q8_0x4{});

    for (int g = 0; g < ngroups; ++g) {
        for (int l = 0; l < t.nblocks; ++l) {
            block_q8_0x4 & dst = out[(size_t) g * t.nblocks + l];
            for (int i = 0; i < 4; ++i) {
                dst.d[i] = t.data[(size_t) (g * 4 + i) * t.nblocks + l].d;
            }

            const int end = QK8_0 * 4 / blocklen;
            for (int i = 0; i < end; ++i) {
                const int src_id  = i % 4;
                const int src_off = (i / 4) * blocklen;
                const int dst_off = i * blocklen;
                std::memcpy(dst.qs + dst_off,
                            t.data[(size_t) (g * 4 + src_id) * t.nblocks + l].qs + src_off,
                            (size_t) blocklen);
            }
        }
    }
}

static float ref_dot(const block_q8_0 * w, const block_q8_0 * a, int nblocks, float & abs_sum) {
    float sum = 0.0f;
    abs_sum = 0.0f;
    for (int l = 0; l < nblocks; ++l) {
        int sumi = 0;
        for (int j = 0; j < QK8_0; ++j) {
            sumi += (int) w[l].qs[j] * (int) a[l].qs[j];
        }
        const float scale = ggml_fp16_to_fp32(w[l].d) * ggml_fp16_to_fp32(a[l].d);
        const float term = (float) sumi * scale;
        sum += term;
        abs_sum += std::fabs(term);
    }
    return sum;
}

static bool close_enough(float got, float ref, float tol, float & worst_abs, float & worst_rel) {
    const float abs_err = std::fabs(got - ref);
    const float rel_err = abs_err / std::fmax(1.0f, std::fabs(ref));
    worst_abs = std::fmax(worst_abs, abs_err);
    worst_rel = std::fmax(worst_rel, rel_err);
    return abs_err <= tol;
}

static int run_case(int nblocks, int nc, int nr, int seed, int mode, int blocklen, int asm_kind = 0) {
    std::mt19937 rng((unsigned) seed);
    const int K = nblocks * QK8_0;

    tensor_q8 w = make_tensor(nc, nblocks, rng, mode);
    tensor_q8 a_gemv = make_tensor(1, nblocks, rng, mode);
    tensor_q8 a_gemm = make_tensor(nr, nblocks, rng, mode);

    std::vector<block_q8_0x4> w_packed;
    std::vector<block_q8_0x4> a_packed;
    pack_q8_0x4(w, blocklen, w_packed);
    pack_q8_0x4(a_gemm, blocklen, a_packed);

    float worst_abs = 0.0f;
    float worst_rel = 0.0f;
    int failures = 0;

    // gemv: one activation row, nc output rows
    {
        std::vector<float> out((size_t) nc, 0.0f);
        if (asm_kind == 1) {
#ifdef GGML_WUKONG_ASM
            if (blocklen == 8) {
                ggml_gemv_q8_0_4x8_asm(K, out.data(), 0, w_packed.data(), a_gemv.data.data(), 1, nc);
            } else {
                ggml_gemv_q8_0_4x4_asm(K, out.data(), 0, w_packed.data(), a_gemv.data.data(), 1, nc);
            }
#else
            std::fprintf(stderr, "ASM test requested but GGML_WUKONG_ASM is not defined\n");
            return 1;
#endif
        } else if (asm_kind == 2) {
#ifdef GGML_WUKONG_BDVER2_ASM
            if (blocklen != 4) {
                std::fprintf(stderr, "bdver2_asm only supports blocklen=4\n");
                return 1;
            }
            ggml_gemv_q8_0_4x4_bdver2_asm(K, out.data(), 0, w_packed.data(), a_gemv.data.data(), 1, nc);
#else
            std::fprintf(stderr, "bdver2_asm test requested but GGML_WUKONG_BDVER2_ASM is not defined\n");
            return 1;
#endif
        } else if (blocklen == 8) {
            ggml_gemv_q8_0_4x8_q8_0(K, out.data(), 0, w_packed.data(), a_gemv.data.data(), 1, nc);
        } else {
            ggml_gemv_q8_0_4x4_q8_0(K, out.data(), 0, w_packed.data(), a_gemv.data.data(), 1, nc);
        }
        for (int j = 0; j < nc; ++j) {
            float ref_abs = 0.0f;
            const float ref = ref_dot(w.data.data() + (size_t) j * nblocks, a_gemv.data.data(), nblocks, ref_abs);
            const float tol = 1e-5f * (1.0f + ref_abs) + 1e-6f;
            if (!close_enough(out[j], ref, tol, worst_abs, worst_rel)) {
                ++failures;
                std::fprintf(stderr, "  gemv mismatch asm=%d mode=%d blocklen=%d nc=%d K=%d row=%d got=%.8g ref=%.8g\n",
                             asm_kind, mode, blocklen, nc, K, j, out[j], ref);
            }
        }
    }

    // gemm: nr activation rows x nc output rows
    {
        std::vector<float> out((size_t) nr * nc, 0.0f);
        if (asm_kind == 2) {
#ifdef GGML_WUKONG_BDVER2_ASM
            ggml_gemm_q8_0_4x4_bdver2_asm(K, out.data(), (size_t) nc, w_packed.data(), a_packed.data(), nr, nc);
#else
            std::fprintf(stderr, "bdver2_asm test requested but GGML_WUKONG_BDVER2_ASM is not defined\n");
            return 1;
#endif
        } else if (blocklen == 8) {
            ggml_gemm_q8_0_4x8_q8_0(K, out.data(), (size_t) nc, w_packed.data(), a_packed.data(), nr, nc);
        } else {
            ggml_gemm_q8_0_4x4_q8_0(K, out.data(), (size_t) nc, w_packed.data(), a_packed.data(), nr, nc);
        }
        for (int m = 0; m < nr; ++m) {
            for (int j = 0; j < nc; ++j) {
                float ref_abs = 0.0f;
                const float ref = ref_dot(w.data.data() + (size_t) j * nblocks,
                                          a_gemm.data.data() + (size_t) m * nblocks, nblocks, ref_abs);
                const float tol = 1e-5f * (1.0f + ref_abs) + 1e-6f;
                const float got = out[(size_t) m * nc + j];
                if (!close_enough(got, ref, tol, worst_abs, worst_rel)) {
                    ++failures;
                    std::fprintf(stderr, "  gemm mismatch asm=%d blocklen=%d nr=%d nc=%d K=%d m=%d j=%d got=%.8g ref=%.8g\n",
                                 asm_kind, blocklen, nr, nc, K, m, j, got, ref);
                }
            }
        }
    }

    const char * tag = asm_kind == 2 ? "bdver2_asm" : (asm_kind == 1 ? "asm" : "cpp");
    std::printf("  %s blocklen=%d K=%-6d nc=%-4d nr=%-3d mode=%d worst_abs=%.3e worst_rel=%.3e %s\n",
                tag, blocklen, K, nc, nr, mode, worst_abs, worst_rel, failures == 0 ? "OK" : "FAILED");
    return failures;
}

int test_q4_0_and_q4_k_8x8() {
    int failures = 0;
    std::mt19937 rng(20261204u);

    // 1. Q4_0_8x8 GEMV & GEMM vs generic reference (including -128 / 127 activations).
    for (int K : {32, 64, 256, 1024}) {
        const int nb = K / QK8_0;
        const int nc = 16;
        const int nr = 8;
        std::vector<block_q4_0x8> wx((size_t)(nc / 8) * nb);
        std::vector<block_q8_0>   ay((size_t)nb);
        std::vector<block_q8_0x4> ay_gemm((size_t)(nr / 4) * nb);

        for (auto & b : wx) {
            for (int j = 0; j < 8; ++j) {
                b.d[j] = GGML_FP32_TO_FP16(((int)(rng() % 21) - 10) * 0.05f);
            }
            for (size_t i = 0; i < sizeof(b.qs); ++i) {
                b.qs[i] = (int8_t)(rng() & 0xFFu);
            }
        }
        for (size_t l = 0; l < ay.size(); ++l) {
            ay[l].d = GGML_FP32_TO_FP16(((int)(rng() % 17) - 8) * 0.06f);
            for (int i = 0; i < QK8_0; ++i) {
                ay[l].qs[i] = (i == 0) ? (int8_t)-128 : (i == 1 ? (int8_t)127 : (int8_t)((int)(rng() % 256) - 128));
            }
        }
        for (auto & b : ay_gemm) {
            for (int m = 0; m < 4; ++m) b.d[m] = GGML_FP32_TO_FP16(((int)(rng() % 17) - 8) * 0.05f);
            for (size_t i = 0; i < sizeof(b.qs); ++i) {
                b.qs[i] = (i % 7 == 0) ? (int8_t)-128 : (int8_t)((int)(rng() % 256) - 128);
            }
        }

        std::vector<float> got_v(nc, 0.0f), ref_v(nc, 0.0f);
        ggml_gemv_q4_0_8x8_q8_0(K, got_v.data(), 0, wx.data(), ay.data(), 1, nc);
        ggml_gemv_q4_0_8x8_q8_0_generic(K, ref_v.data(), 0, wx.data(), ay.data(), 1, nc);
        for (int j = 0; j < nc; ++j) {
            float wa = 0, wr = 0;
            if (!close_enough(got_v[j], ref_v[j], 1e-4f * (1.0f + std::fabs(ref_v[j])), wa, wr)) {
                ++failures;
                std::fprintf(stderr, "  q4_0_8x8 gemv mismatch K=%d j=%d got=%.6g ref=%.6g\n", K, j, got_v[j], ref_v[j]);
            }
        }

        std::vector<float> got_m((size_t)nr * nc, 0.0f), ref_m((size_t)nr * nc, 0.0f);
        ggml_gemm_q4_0_8x8_q8_0(K, got_m.data(), (size_t)nc, wx.data(), ay_gemm.data(), nr, nc);
        ggml_gemm_q4_0_8x8_q8_0_generic(K, ref_m.data(), (size_t)nc, wx.data(), ay_gemm.data(), nr, nc);
        for (size_t i = 0; i < got_m.size(); ++i) {
            float wa = 0, wr = 0;
            if (!close_enough(got_m[i], ref_m[i], 1e-4f * (1.0f + std::fabs(ref_m[i])), wa, wr)) {
                ++failures;
                std::fprintf(stderr, "  q4_0_8x8 gemm mismatch K=%d idx=%zu got=%.6g ref=%.6g\n", K, i, got_m[i], ref_m[i]);
            }
        }
    }

    // 2. Q4_K_8x8 GEMV & GEMM vs generic reference (including non-zero dmin/scales and -128/127 q8_K).
    for (int K : {256, 512, 1024}) {
        const int nb = K / QK_K;
        const int nc = 16;
        const int nr = 8;
        std::vector<block_q4_Kx8> wx((size_t)(nc / 8) * nb);
        std::vector<block_q8_K>   ay((size_t)nb);
        std::vector<block_q8_Kx4> ay_gemm((size_t)(nr / 4) * nb);

        for (auto & b : wx) {
            for (int j = 0; j < 8; ++j) {
                b.d[j]    = GGML_FP32_TO_FP16(((int)(rng() % 15) + 1) * 0.02f);
                b.dmin[j] = GGML_FP32_TO_FP16(((int)(rng() % 15) + 1) * 0.015f);
            }
            for (size_t i = 0; i < sizeof(b.scales); ++i) b.scales[i] = (uint8_t)(rng() & 0xFFu);
            for (size_t i = 0; i < sizeof(b.qs);     ++i) b.qs[i]     = (uint8_t)(rng() & 0xFFu);
        }
        for (auto & a : ay) {
            a.d = ((int)(rng() % 17) - 8) * 0.04f;
            for (int i = 0; i < QK_K; ++i) {
                a.qs[i] = (i == 0) ? (int8_t)-128 : (i == 1 ? (int8_t)127 : (int8_t)((int)(rng() % 256) - 128));
            }
            for (int i = 0; i < QK_K / 16; ++i) {
                int sum = 0;
                for (int k = 0; k < 16; ++k) sum += a.qs[i * 16 + k];
                a.bsums[i] = (int16_t)sum;
            }
        }
        for (auto & a : ay_gemm) {
            for (int m = 0; m < 4; ++m) a.d[m] = ((int)(rng() % 17) - 8) * 0.04f;
            for (size_t i = 0; i < sizeof(a.qs); ++i) a.qs[i] = (int8_t)((int)(rng() % 256) - 128);
            std::memset(a.bsums, 0, sizeof(a.bsums));
            // Compute exact bsums matching block_q8_Kx4 layout (4x4 interleave: 4 64-elem super-groups x 4 cols x 4 16-elem bsums)
            for (int sb = 0; sb < 4; ++sb) {
                for (int b16 = 0; b16 < 4; ++b16) {
                    for (int sub = 0; sub < 4; ++sub) {
                        for (int m = 0; m < 4; ++m) {
                            for (int i = 0; i < 4; ++i) {
                                a.bsums[sb * 16 + m * 4 + b16] += a.qs[sb * 256 + (b16 * 4 + sub) * 16 + m * 4 + i];
                            }
                        }
                    }
                }
            }
        }

        std::vector<float> got_v(nc, 0.0f), ref_v(nc, 0.0f);
        ggml_gemv_q4_K_8x8_q8_K(K, got_v.data(), 0, wx.data(), ay.data(), 1, nc);
        ggml_gemv_q4_K_8x8_q8_K_generic(K, ref_v.data(), 0, wx.data(), ay.data(), 1, nc);
        for (int j = 0; j < nc; ++j) {
            float wa = 0, wr = 0;
            if (!close_enough(got_v[j], ref_v[j], 1e-3f * (1.0f + std::fabs(ref_v[j])), wa, wr)) {
                ++failures;
                std::fprintf(stderr, "  q4_K_8x8 gemv mismatch K=%d j=%d got=%.6g ref=%.6g\n", K, j, got_v[j], ref_v[j]);
            }
        }

        std::vector<float> got_m((size_t)nr * nc, 0.0f), ref_m((size_t)nr * nc, 0.0f);
        ggml_gemm_q4_K_8x8_q8_K(K, got_m.data(), (size_t)nc, wx.data(), ay_gemm.data(), nr, nc);
        ggml_gemm_q4_K_8x8_q8_K_generic(K, ref_m.data(), (size_t)nc, wx.data(), ay_gemm.data(), nr, nc);
        for (size_t i = 0; i < got_m.size(); ++i) {
            float wa = 0, wr = 0;
            if (!close_enough(got_m[i], ref_m[i], 1e-3f * (1.0f + std::fabs(ref_m[i])), wa, wr)) {
                ++failures;
                std::fprintf(stderr, "  q4_K_8x8 gemm mismatch K=%d idx=%zu got=%.6g ref=%.6g\n", K, i, got_m[i], ref_m[i]);
            }
        }

        // 3. Q4_K_4x4 GEMV & GEMM vs generic reference.
        std::vector<block_q4_Kx4> wx4((size_t)(nc / 4) * nb);
        for (auto & b : wx4) {
            for (int j = 0; j < 4; ++j) {
                b.d[j]    = GGML_FP32_TO_FP16(((int)(rng() % 15) + 1) * 0.02f);
                b.dmin[j] = GGML_FP32_TO_FP16(((int)(rng() % 15) + 1) * 0.015f);
            }
            for (size_t i = 0; i < sizeof(b.scales); ++i) b.scales[i] = (uint8_t)(rng() & 0xFFu);
            for (size_t i = 0; i < sizeof(b.qs);     ++i) b.qs[i]     = (uint8_t)(rng() & 0xFFu);
        }
        std::vector<float> got_v4(nc, 0.0f), ref_v4(nc, 0.0f);
        ggml_gemv_q4_K_4x4_q8_K(K, got_v4.data(), 0, wx4.data(), ay.data(), 1, nc);
        ggml_gemv_q4_K_4x4_q8_K_generic(K, ref_v4.data(), 0, wx4.data(), ay.data(), 1, nc);
        for (int j = 0; j < nc; ++j) {
            float wa = 0, wr = 0;
            if (!close_enough(got_v4[j], ref_v4[j], 1e-4f * (1.0f + std::fabs(ref_v4[j])), wa, wr)) {
                ++failures;
                std::fprintf(stderr, "  q4_K_4x4 gemv mismatch K=%d j=%d got=%.6g ref=%.6g\n", K, j, got_v4[j], ref_v4[j]);
            }
        }
#ifdef GGML_WUKONG_BDVER2_ASM
        {
            const ggml_topology_isa_caps & isa = ggml_topology_get_isa_caps();
            if (isa.xop && isa.fma4 && isa.f16c) {
                std::vector<float> asm_v4(nc, 0.0f);
                ggml_gemv_q4_K_4x4_bdver2_asm(K, asm_v4.data(), 0, wx4.data(), ay.data(), 1, nc);
                for (int j = 0; j < nc; ++j) {
                    float wa = 0, wr = 0;
                    if (!close_enough(asm_v4[j], ref_v4[j], 1e-4f * (1.0f + std::fabs(ref_v4[j])), wa, wr)) {
                        ++failures;
                        std::fprintf(stderr, "  q4_K_4x4_bdver2_asm gemv mismatch K=%d j=%d got=%.6g ref=%.6g\n", K, j, asm_v4[j], ref_v4[j]);
                    }
                }
            }
        }
#endif
        std::vector<float> got_m4((size_t)nr * nc, 0.0f), ref_m4((size_t)nr * nc, 0.0f);
        ggml_gemm_q4_K_4x4_q8_K(K, got_m4.data(), (size_t)nc, wx4.data(), ay_gemm.data(), nr, nc);
        ggml_gemm_q4_K_4x4_q8_K_generic(K, ref_m4.data(), (size_t)nc, wx4.data(), ay_gemm.data(), nr, nc);
        for (size_t i = 0; i < got_m4.size(); ++i) {
            float wa = 0, wr = 0;
            if (!close_enough(got_m4[i], ref_m4[i], 1e-4f * (1.0f + std::fabs(ref_m4[i])), wa, wr)) {
                ++failures;
                std::fprintf(stderr, "  q4_K_4x4 gemm mismatch K=%d idx=%zu got=%.6g ref=%.6g\n", K, i, got_m4[i], ref_m4[i]);
            }
        }

        // 4. Q6_K_4x4 GEMV & GEMM vs generic reference (including -128/127 q8_K).
        std::vector<block_q6_Kx4> wx6((size_t)(nc / 4) * nb);
        for (auto & b : wx6) {
            for (int j = 0; j < 4; ++j) {
                b.d[j] = GGML_FP32_TO_FP16(((int)(rng() % 17) - 8) * 0.015f);
            }
            for (size_t i = 0; i < sizeof(b.scales); ++i) b.scales[i] = (int8_t)((int)(rng() % 256) - 128);
            for (size_t i = 0; i < sizeof(b.ql);     ++i) b.ql[i]     = (uint8_t)(rng() & 0xFFu);
            for (size_t i = 0; i < sizeof(b.qh);     ++i) b.qh[i]     = (uint8_t)(rng() & 0xFFu);
        }
        std::vector<float> got_v6(nc, 0.0f), ref_v6(nc, 0.0f);
        ggml_gemv_q6_K_4x4_q8_K(K, got_v6.data(), 0, wx6.data(), ay.data(), 1, nc);
        ggml_gemv_q6_K_4x4_q8_K_generic(K, ref_v6.data(), 0, wx6.data(), ay.data(), 1, nc);
        for (int j = 0; j < nc; ++j) {
            float wa = 0, wr = 0;
            if (!close_enough(got_v6[j], ref_v6[j], 1e-3f * (1.0f + std::fabs(ref_v6[j])), wa, wr)) {
                ++failures;
                std::fprintf(stderr, "  q6_K_4x4 gemv mismatch K=%d j=%d got=%.6g ref=%.6g\n", K, j, got_v6[j], ref_v6[j]);
            }
        }
        std::vector<float> got_m6((size_t)nr * nc, 0.0f), ref_m6((size_t)nr * nc, 0.0f);
        ggml_gemm_q6_K_4x4_q8_K(K, got_m6.data(), (size_t)nc, wx6.data(), ay_gemm.data(), nr, nc);
        ggml_gemm_q6_K_4x4_q8_K_generic(K, ref_m6.data(), (size_t)nc, wx6.data(), ay_gemm.data(), nr, nc);
        for (size_t i = 0; i < got_m6.size(); ++i) {
            float wa = 0, wr = 0;
            if (!close_enough(got_m6[i], ref_m6[i], 1e-3f * (1.0f + std::fabs(ref_m6[i])), wa, wr)) {
                ++failures;
                std::fprintf(stderr, "  q6_K_4x4 gemm mismatch K=%d idx=%zu got=%.6g ref=%.6g\n", K, i, got_m6[i], ref_m6[i]);
            }
        }
    }

    std::printf("  q4_0_8x8, q4_K_4x4, q4_K_8x8 & q6_K_4x4 GEMV/GEMM vs scalar reference: %s\n", failures == 0 ? "OK" : "FAILED");
    return failures;
}

static int test_repack_odd_rows_get_rows_and_roundtrip() {
    int failures = 0;
    std::mt19937 rng(20261205u);

    ggml_backend_t cpu_backend = ggml_backend_cpu_init();
    assert(cpu_backend != nullptr);
    ggml_backend_cpu_set_n_threads(cpu_backend, 4);

    ggml_backend_buffer_type_t buft_native = ggml_backend_cpu_buffer_type();
    ggml_backend_buffer_type_t buft_repack = ggml_backend_cpu_repack_buffer_type();

    // 1. Q6_K 4x4 odd row counts (13, 17, 29): MUL_MAT (GEMV nr=1, GEMM nr=5), GET_ROWS, sparse mask, and to_native() round-trip.
    for (int nc : {13, 17, 29}) {
        const int K  = 512;
        const int nr = 5; // tests 4-row GEMM + 1-row GEMV remainder
        const size_t nbytes_w = ggml_row_size(GGML_TYPE_Q6_K, K) * (size_t) nc;
        std::vector<uint8_t> raw_w(nbytes_w);
        {
            const int nb = K / QK_K;
            std::vector<float> f32((size_t) nc * K);
            for (size_t i = 0; i < f32.size(); ++i) {
                f32[i] = std::sin((float) (i + 1) * 0.031f) * 0.6f;
            }
            const auto * traits = ggml_get_type_traits(GGML_TYPE_Q6_K);
            traits->from_float_ref(f32.data(), raw_w.data(), (int64_t) nc * K);
            (void) nb;
        }

        std::vector<float> act_f32((size_t) nr * K);
        for (size_t i = 0; i < act_f32.size(); ++i) {
            act_f32[i] = std::cos((float) (i + 7) * 0.019f) * 0.35f;
        }

        // Allocate non-weight tensors on CPU host buffer while keeping weight in w_buft for realistic repack path.
        auto run_split = [&](ggml_backend_buffer_type_t w_buft, int run_nr, bool do_get_rows, bool do_sparse,
                             std::vector<float> & out_mm, std::vector<float> & out_gr, bool & used_repack) {
            struct ggml_init_params ip = { 4 * 1024 * 1024, nullptr, true };
            struct ggml_context * ctx_w = ggml_init(ip);
            struct ggml_context * ctx_g = ggml_init(ip);

            struct ggml_tensor * w   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q6_K, K, nc);
            struct ggml_tensor * a   = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, K, run_nr);
            struct ggml_tensor * idx = ggml_new_tensor_1d(ctx_g, GGML_TYPE_I32, 4);

            struct ggml_tensor * mm = ggml_mul_mat(ctx_g, w, a);
            struct ggml_tensor * gr = do_get_rows ? ggml_get_rows(ctx_g, w, idx) : nullptr;

            struct ggml_cgraph * gf = ggml_new_graph(ctx_g);
            ggml_build_forward_expand(gf, mm);
            if (gr) ggml_build_forward_expand(gf, gr);

            ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, w_buft);
            ggml_backend_buffer_t buf_g = ggml_backend_alloc_ctx_tensors_from_buft(ctx_g, buft_native);

            used_repack = (w->extra != nullptr);
            if (w_buft == buft_repack && !used_repack) {
                ggml_backend_buffer_free(buf_g);
                ggml_backend_buffer_free(buf_w);
                ggml_free(ctx_g);
                ggml_free(ctx_w);
                return;
            }

            ggml_backend_tensor_set(w, raw_w.data(), 0, nbytes_w);
            ggml_backend_tensor_set(a, act_f32.data(), 0, (size_t) run_nr * K * sizeof(float));
            const int32_t row_ids[4] = { 0, nc / 2, nc - 2, nc - 1 };
            ggml_backend_tensor_set(idx, row_ids, 0, sizeof(row_ids));

            if (used_repack && w_buft == buft_repack) {
                std::vector<uint8_t> roundtrip(nbytes_w + 16, 0xA5);
                ggml_backend_tensor_get(w, roundtrip.data(), 0, nbytes_w);
                if (std::memcmp(raw_w.data(), roundtrip.data(), nbytes_w) != 0) {
                    ++failures;
                    std::fprintf(stderr, "  q6_K 4x4 to_native roundtrip mismatch nc=%d\n", nc);
                }
                for (size_t guard = 0; guard < 16; ++guard) {
                    if (roundtrip[nbytes_w + guard] != 0xA5) {
                        ++failures;
                        std::fprintf(stderr, "  q6_K 4x4 to_native sentinel overwrite nc=%d\n", nc);
                        break;
                    }
                }
            }

            uint32_t mask_bits[1] = { 0 };
            if (do_sparse) {
                mask_bits[0] = (1u << 0) | (1u << 5) | (1u << (nc - 1));
                ggml_topology_set_sparse_row_mask(mm, mask_bits, nc);
            }

            ggml_backend_graph_compute(cpu_backend, gf);

            if (do_sparse) {
                ggml_topology_set_sparse_row_mask(mm, nullptr, 0);
            }

            out_mm.resize((size_t) run_nr * nc);
            ggml_backend_tensor_get(mm, out_mm.data(), 0, out_mm.size() * sizeof(float));
            if (gr) {
                out_gr.resize((size_t) 4 * K);
                ggml_backend_tensor_get(gr, out_gr.data(), 0, out_gr.size() * sizeof(float));
            }

            ggml_backend_buffer_free(buf_g);
            ggml_backend_buffer_free(buf_w);
            ggml_free(ctx_g);
            ggml_free(ctx_w);
        };

        std::vector<float> ref_mm1, rep_mm1, ref_gr, rep_gr;
        std::vector<float> ref_mm5, rep_mm5, dummy_gr;
        std::vector<float> rep_sparse, dummy_gr2;
        bool used_ref = false, used_rep = false;

        run_split(buft_native, 1, true,  false, ref_mm1, ref_gr, used_ref);
        run_split(buft_repack, 1, true,  false, rep_mm1, rep_gr, used_rep);
        if (used_rep) {
            run_split(buft_native, nr, false, false, ref_mm5, dummy_gr, used_ref);
            run_split(buft_repack, nr, false, false, rep_mm5, dummy_gr, used_rep);
            run_split(buft_repack, 1, false, true,  rep_sparse, dummy_gr2, used_rep);

            for (size_t i = 0; i < ref_mm1.size(); ++i) {
                float wa = 0, wr = 0;
                if (!close_enough(rep_mm1[i], ref_mm1[i], 2e-3f * (1.0f + std::fabs(ref_mm1[i])), wa, wr)) {
                    ++failures;
                    std::fprintf(stderr, "  q6_K odd-row GEMV mismatch nc=%d i=%zu got=%.6g ref=%.6g\n", nc, i, rep_mm1[i], ref_mm1[i]);
                }
            }
            for (size_t i = 0; i < ref_mm5.size(); ++i) {
                float wa = 0, wr = 0;
                if (!close_enough(rep_mm5[i], ref_mm5[i], 2e-3f * (1.0f + std::fabs(ref_mm5[i])), wa, wr)) {
                    ++failures;
                    std::fprintf(stderr, "  q6_K odd-row GEMM mismatch nc=%d i=%zu got=%.6g ref=%.6g\n", nc, i, rep_mm5[i], ref_mm5[i]);
                }
            }
            for (size_t i = 0; i < ref_gr.size(); ++i) {
                if (rep_gr[i] != ref_gr[i]) {
                    ++failures;
                    std::fprintf(stderr, "  q6_K odd-row GET_ROWS mismatch nc=%d i=%zu got=%.6g ref=%.6g\n", nc, i, rep_gr[i], ref_gr[i]);
                    break;
                }
            }
            for (int r = 0; r < nc; ++r) {
                const bool active = (r == 0 || r == 5 || r == nc - 1);
                if (active) {
                    float wa = 0, wr = 0;
                    if (!close_enough(rep_sparse[r], rep_mm1[r], 1e-5f, wa, wr)) {
                        ++failures;
                        std::fprintf(stderr, "  q6_K sparse active logit mismatch nc=%d r=%d got=%.6g dense=%.6g\n",
                                     nc, r, rep_sparse[r], rep_mm1[r]);
                    }
                } else if (rep_sparse[r] != -INFINITY) {
                    ++failures;
                    std::fprintf(stderr, "  q6_K sparse inactive logit not -INF nc=%d r=%d got=%.6g\n", nc, r, rep_sparse[r]);
                }
            }
        }
        std::printf("  q6_K odd-row nc=%-2d repack=%d GEMV/GEMM/GET_ROWS/sparse/to_native: %s\n",
                    nc, (int) used_rep, failures == 0 ? "OK" : "FAILED");
    }

    // 2. Q4_K & Q6_K CPU_REPACK full-tensor MUL_MAT parity (K=2048 & K=8192, outlier/biased act, nr=1,6,16) + to_native roundtrip.
    for (ggml_type wt : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        for (int K : {2048, 8192}) {
        const int nc = 32;
        const size_t nbytes_w = ggml_row_size(wt, K) * (size_t) nc;
        std::vector<uint8_t> raw_w(nbytes_w);
        std::vector<float> f32((size_t) nc * K);
        for (size_t i = 0; i < f32.size(); ++i) f32[i] = 0.25f + std::cos((float) (i + 3) * 0.023f) * 1.5f;
        ggml_get_type_traits(wt)->from_float_ref(f32.data(), raw_w.data(), (int64_t) nc * K);

        for (int run_nr : {1, 6, 20}) {
            auto run_mm = [&](ggml_backend_buffer_type_t buft, std::vector<float> & out, bool & rep) {
                struct ggml_init_params ip = { 8 * 1024 * 1024, nullptr, true };
                struct ggml_context * cw = ggml_init(ip), * cg = ggml_init(ip);
                struct ggml_tensor * w = ggml_new_tensor_2d(cw, wt, K, nc);
                struct ggml_tensor * a = ggml_new_tensor_2d(cg, GGML_TYPE_F32, K, run_nr);
                struct ggml_tensor * mm = ggml_mul_mat(cg, w, a);
                struct ggml_cgraph * gf = ggml_new_graph(cg);
                ggml_build_forward_expand(gf, mm);
                ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, buft);
                ggml_backend_buffer_t bg = ggml_backend_alloc_ctx_tensors_from_buft(cg, buft_native);
                rep = (w->extra != nullptr);
                if (buft == buft_repack && !rep) {
                    ggml_backend_buffer_free(bg); ggml_backend_buffer_free(bw); ggml_free(cg); ggml_free(cw); return;
                }
                ggml_backend_tensor_set(w, raw_w.data(), 0, nbytes_w);
                std::vector<float> act_m((size_t) run_nr * K);
                for (size_t i = 0; i < act_m.size(); ++i) act_m[i] = 4.0f + std::sin((float)(i + 7) * 0.019f) * 12.0f;
                ggml_backend_tensor_set(a, act_m.data(), 0, act_m.size() * sizeof(float));
                if (buft == buft_repack && rep && run_nr == 1 && K == 2048) {
                    std::vector<uint8_t> roundtrip(nbytes_w, 0);
                    ggml_backend_tensor_get(w, roundtrip.data(), 0, nbytes_w);
                    if (std::memcmp(raw_w.data(), roundtrip.data(), nbytes_w) != 0) {
                        ++failures;
                        std::fprintf(stderr, "  %s to_native roundtrip mismatch\n", ggml_type_name(wt));
                    }
                }
                ggml_backend_graph_compute(cpu_backend, gf);
                out.resize((size_t) run_nr * nc);
                ggml_backend_tensor_get(mm, out.data(), 0, out.size() * sizeof(float));
                ggml_backend_buffer_free(bg); ggml_backend_buffer_free(bw); ggml_free(cg); ggml_free(cw);
            };
            std::vector<float> out_ref, out_rep;
            bool u_ref = false, u_rep = false;
            run_mm(buft_native, out_ref, u_ref);
            run_mm(buft_repack, out_rep, u_rep);
            if (u_rep) {
                float wa = 0, wr = 0;
                for (size_t i = 0; i < out_ref.size(); ++i) {
                    if (!close_enough(out_rep[i], out_ref[i], 2e-3f * (1.0f + std::fabs(out_ref[i])), wa, wr)) {
                        ++failures;
                        std::fprintf(stderr, "  %s CPU_REPACK K=%d nr=%d mismatch i=%zu got=%.6g ref=%.6g\n",
                                     ggml_type_name(wt), K, run_nr, i, out_rep[i], out_ref[i]);
                    }
                }
                std::printf("  %s CPU_REPACK K=%d nr=%d worst_abs=%.3e worst_rel=%.3e: %s\n",
                            ggml_type_name(wt), K, run_nr, wa, wr, failures == 0 ? "OK" : "FAILED");
                std::fflush(stdout);
            }
        }
        }
    }

    // 3. Q3_K_4x4 GEMV/GEMM vs scalar reference + CPU_REPACK roundtrip.
    {
        for (int K : {256, 512}) {
            const int nc = 16;
            const int nr = 4;
            const int nb = K / QK_K;
            std::vector<block_q3_Kx4> wx((size_t) (nc / 4) * nb);
            for (auto & b : wx) {
                for (int j = 0; j < 4; ++j) b.d[j] = ggml_fp32_to_fp16(((int)(rng() % 19) - 9) * 0.04f);
                for (size_t i = 0; i < sizeof(b.scales); ++i) b.scales[i] = (uint8_t)(rng() & 0xFFu);
                for (size_t i = 0; i < sizeof(b.qs); ++i)     b.qs[i]     = (uint8_t)(rng() & 0xFFu);
                for (size_t i = 0; i < sizeof(b.hmask); ++i)  b.hmask[i]  = (uint8_t)(rng() & 0xFFu);
            }
            std::vector<block_q8_K> ay(nb);
            for (int l = 0; l < nb; ++l) {
                ay[l].d = ((int)(rng() % 17) - 8) * 0.05f;
                for (int j = 0; j < QK_K; ++j) ay[l].qs[j] = (j == 0) ? (int8_t)-128 : (int8_t)((int)(rng() % 255) - 127);
                for (int g = 0; g < QK_K / 16; ++g) {
                    int16_t sum = 0;
                    for (int k = 0; k < 16; ++k) sum += ay[l].qs[g * 16 + k];
                    ay[l].bsums[g] = sum;
                }
            }
            std::vector<float> got_v(nc, 0.0f), ref_v(nc, 0.0f);
            ggml_gemv_q3_K_4x4_q8_K(K, got_v.data(), 0, wx.data(), ay.data(), 1, nc);
            ggml_gemv_q3_K_4x4_q8_K_generic(K, ref_v.data(), 0, wx.data(), ay.data(), 1, nc);
            for (int j = 0; j < nc; ++j) {
                float wa = 0, wr = 0;
                if (!close_enough(got_v[j], ref_v[j], 1e-2f * (1.0f + std::fabs(ref_v[j])), wa, wr)) {
                    ++failures;
                    std::fprintf(stderr, "  q3_K_4x4 gemv mismatch K=%d j=%d got=%.6g ref=%.6g\n", K, j, got_v[j], ref_v[j]);
                }
            }

            std::vector<float> act_f((size_t) nr * K);
            for (size_t i = 0; i < act_f.size(); ++i) act_f[i] = std::sin((float)(i + 5) * 0.017f) * 0.4f;
            std::vector<block_q8_Kx4> ay4(nb);
            ggml_quantize_mat_q8_K_4x4(act_f.data(), ay4.data(), K);
            std::vector<float> got_m((size_t) nr * nc, 0.0f), ref_m((size_t) nr * nc, 0.0f);
            ggml_gemm_q3_K_4x4_q8_K(K, got_m.data(), nc, wx.data(), ay4.data(), nr, nc);
            ggml_gemm_q3_K_4x4_q8_K_generic(K, ref_m.data(), nc, wx.data(), ay4.data(), nr, nc);
            for (size_t i = 0; i < got_m.size(); ++i) {
                float wa = 0, wr = 0;
                if (!close_enough(got_m[i], ref_m[i], 1e-2f * (1.0f + std::fabs(ref_m[i])), wa, wr)) {
                    ++failures;
                    std::fprintf(stderr, "  q3_K_4x4 gemm mismatch K=%d i=%zu got=%.6g ref=%.6g\n", K, i, got_m[i], ref_m[i]);
                }
            }
        }
        // Full tensor Q3_K CPU_REPACK MUL_MAT + to_native roundtrip.
        const int K = 512, nc = 16;
        const size_t nbytes_w = ggml_row_size(GGML_TYPE_Q3_K, K) * (size_t) nc;
        std::vector<uint8_t> raw_w(nbytes_w);
        std::vector<float> f32((size_t) nc * K), act((size_t) K);
        for (size_t i = 0; i < f32.size(); ++i) f32[i] = std::sin((float)(i + 1) * 0.029f) * 0.5f;
        for (size_t i = 0; i < act.size(); ++i) act[i] = std::cos((float)(i + 2) * 0.037f) * 0.3f;
        ggml_get_type_traits(GGML_TYPE_Q3_K)->from_float_ref(f32.data(), raw_w.data(), (int64_t) nc * K);

        auto run_q3k = [&](ggml_backend_buffer_type_t buft, int run_nr, std::vector<float> & out, bool & rep) {
            struct ggml_init_params ip = { 2 * 1024 * 1024, nullptr, true };
            struct ggml_context * cw = ggml_init(ip), * cg = ggml_init(ip);
            struct ggml_tensor * w = ggml_new_tensor_2d(cw, GGML_TYPE_Q3_K, K, nc);
            struct ggml_tensor * a = ggml_new_tensor_2d(cg, GGML_TYPE_F32, K, run_nr);
            struct ggml_tensor * mm = ggml_mul_mat(cg, w, a);
            struct ggml_cgraph * gf = ggml_new_graph(cg);
            ggml_build_forward_expand(gf, mm);
            ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, buft);
            ggml_backend_buffer_t bg = ggml_backend_alloc_ctx_tensors_from_buft(cg, buft_native);
            rep = (w->extra != nullptr);
            if (buft == buft_repack && !rep) {
                ggml_backend_buffer_free(bg); ggml_backend_buffer_free(bw); ggml_free(cg); ggml_free(cw); return;
            }
            ggml_backend_tensor_set(w, raw_w.data(), 0, nbytes_w);
            std::vector<float> act_m((size_t) run_nr * K);
            for (size_t i = 0; i < act_m.size(); ++i) act_m[i] = std::cos((float)(i + 2) * 0.037f) * 0.3f;
            ggml_backend_tensor_set(a, act_m.data(), 0, act_m.size() * sizeof(float));
            if (buft == buft_repack && rep && run_nr == 1) {
                std::vector<uint8_t> rt(nbytes_w, 0);
                ggml_backend_tensor_get(w, rt.data(), 0, nbytes_w);
                if (std::memcmp(raw_w.data(), rt.data(), nbytes_w) != 0) {
                    ++failures; std::fprintf(stderr, "  q3_K to_native roundtrip mismatch\n");
                }
            }
            ggml_backend_graph_compute(cpu_backend, gf);
            out.resize((size_t) run_nr * nc);
            ggml_backend_tensor_get(mm, out.data(), 0, out.size() * sizeof(float));
            ggml_backend_buffer_free(bg); ggml_backend_buffer_free(bw); ggml_free(cg); ggml_free(cw);
        };
        bool u_rep_any = false;
        for (int run_nr : {1, 6}) {
            std::vector<float> ref_q3, rep_q3;
            bool u_ref = false, u_rep = false;
            run_q3k(buft_native, run_nr, ref_q3, u_ref);
            run_q3k(buft_repack, run_nr, rep_q3, u_rep);
            u_rep_any |= u_rep;
            if (u_rep) {
                float wa = 0, wr = 0;
                for (size_t j = 0; j < ref_q3.size(); ++j) {
                    if (!close_enough(rep_q3[j], ref_q3[j], 2e-3f * (1.0f + std::fabs(ref_q3[j])), wa, wr)) {
                        ++failures; std::fprintf(stderr, "  q3_K CPU_REPACK MUL_MAT nr=%d mismatch j=%zu got=%.6g ref=%.6g\n", run_nr, j, rep_q3[j], ref_q3[j]);
                    }
                }
                std::printf("  q3_K CPU_REPACK nr=%d worst_abs=%.3e worst_rel=%.3e\n", run_nr, wa, wr);
            }
        }
        std::printf("  q3_K_4x4 GEMV/GEMM/to_native (repack=%d): %s\n", (int) u_rep_any, failures == 0 ? "OK" : "FAILED");
        std::fflush(stdout);
    }

    // 4. Q4_0_4x4 GEMV/GEMM vs scalar reference (including -128 / 127 activations).
    {
        const int K = 256, nc = 16, nr = 4, nb = K / QK4_0;
        std::vector<block_q4_0x4> wx((size_t)(nc / 4) * nb);
        for (auto & b : wx) {
            for (int j = 0; j < 4; ++j) b.d[j] = ggml_fp32_to_fp16(((int)(rng() % 19) - 9) * 0.05f);
            for (size_t i = 0; i < sizeof(b.qs); ++i) b.qs[i] = (uint8_t)(rng() & 0xFFu);
        }
        std::vector<block_q8_0> ay(nb);
        for (int l = 0; l < nb; ++l) {
            ay[l].d = ggml_fp32_to_fp16(((int)(rng() % 17) - 8) * 0.06f);
            for (int j = 0; j < QK8_0; ++j) ay[l].qs[j] = (j == 0) ? (int8_t)-128 : (int8_t)((int)(rng() % 255) - 127);
        }
        std::vector<float> got_v(nc, 0.0f), ref_v(nc, 0.0f);
        ggml_gemv_q4_0_4x4_q8_0(K, got_v.data(), 0, wx.data(), ay.data(), 1, nc);
        ggml_gemv_q4_0_4x4_q8_0_generic(K, ref_v.data(), 0, wx.data(), ay.data(), 1, nc);
        for (int j = 0; j < nc; ++j) {
            float wa = 0, wr = 0;
            if (!close_enough(got_v[j], ref_v[j], 1e-2f * (1.0f + std::fabs(ref_v[j])), wa, wr)) {
                ++failures; std::fprintf(stderr, "  q4_0_4x4 gemv mismatch j=%d got=%.6g ref=%.6g\n", j, got_v[j], ref_v[j]);
            }
        }
        std::vector<float> act_f((size_t) nr * K);
        for (size_t i = 0; i < act_f.size(); ++i) act_f[i] = std::cos((float)(i + 3) * 0.023f) * 0.4f;
        std::vector<block_q8_0x4> ay4(nb);
        ggml_quantize_mat_q8_0_4x4(act_f.data(), ay4.data(), K);
        std::vector<float> got_m((size_t) nr * nc, 0.0f), ref_m((size_t) nr * nc, 0.0f);
        ggml_gemm_q4_0_4x4_q8_0(K, got_m.data(), nc, wx.data(), ay4.data(), nr, nc);
        ggml_gemm_q4_0_4x4_q8_0_generic(K, ref_m.data(), nc, wx.data(), ay4.data(), nr, nc);
        for (size_t i = 0; i < got_m.size(); ++i) {
            float wa = 0, wr = 0;
            if (!close_enough(got_m[i], ref_m[i], 1e-2f * (1.0f + std::fabs(ref_m[i])), wa, wr)) {
                ++failures; std::fprintf(stderr, "  q4_0_4x4 gemm mismatch i=%zu got=%.6g ref=%.6g\n", i, got_m[i], ref_m[i]);
            }
        }
        std::printf("  q4_0_4x4 GEMV/GEMM vs scalar reference: %s\n", failures == 0 ? "OK" : "FAILED");
        std::fflush(stdout);
    }

    // 5. T-MAC bit-plane LUT: lossless pack/unpack + scalar vs SIMD (VPSHUFB/VPPERM) + autotune vs XOP 4x4.
    {
        const int K = 512, nc = 32, nb = K / QK_K;
        std::vector<float> f32((size_t) nc * K), act(K);
        for (size_t i = 0; i < f32.size(); ++i) f32[i] = std::sin((float)(i + 1) * 0.017f) * 0.5f;
        for (size_t i = 0; i < act.size(); ++i) act[i] = std::cos((float)(i + 3) * 0.023f) * 0.3f;
        std::vector<block_q8_K> a(nb);
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(act.data(), a.data(), K);

        std::vector<wukong_tmac_q8k_lut> lut_ref(nb), lut_simd(nb);
        wukong_tmac_build_lut_q8k_ref(a.data(), nb, lut_ref.data());
        wukong_tmac_build_lut_q8k(a.data(), nb, lut_simd.data());
        if (std::memcmp(lut_ref.data(), lut_simd.data(), (size_t) nb * sizeof(wukong_tmac_q8k_lut)) != 0) {
            ++failures;
            std::fprintf(stderr, "  tmac lut_q8k SIMD vs ref mismatch\n");
        }

        // Q4_K T-MAC lossless roundtrip + ref vs SIMD (VPSHUFB & VPPERM) + native dot parity
        {
            std::vector<block_q4_K> w((size_t) nc * nb), w_rt((size_t) nc * nb);
            ggml_get_type_traits(GGML_TYPE_Q4_K)->from_float_ref(f32.data(), w.data(), (int64_t) nc * K);
            std::vector<block_tmac_q4_Kx16> tm((size_t)(nc / 16) * nb);
            for (int r = 0; r < nc; r += 16) {
                for (int l = 0; l < nb; ++l) {
                    wukong_tmac_pack_q4_Kx16(&w[(size_t) r * nb + l], nb, &tm[(size_t)(r / 16) * nb + l]);
                    wukong_tmac_unpack_q4_Kx16(&tm[(size_t)(r / 16) * nb + l], &w_rt[(size_t) r * nb + l], nb);
                }
            }
            if (std::memcmp(w.data(), w_rt.data(), w.size() * sizeof(block_q4_K)) != 0) {
                ++failures; std::fprintf(stderr, "  tmac Q4_K pack/unpack roundtrip mismatch\n");
            }
            std::vector<float> out_ref(nc), out_shuf(nc), out_perm(nc), out_nat(nc);
            wukong_tmac_gemv_q4_Kx16_ref(K, out_ref.data(), tm.data(), a.data(), lut_simd.data(), nc);
            wukong_tmac_gemv_q4_Kx16_simd(K, out_shuf.data(), tm.data(), a.data(), lut_simd.data(), nc, false);
            wukong_tmac_gemv_q4_Kx16_simd(K, out_perm.data(), tm.data(), a.data(), lut_simd.data(), nc, true);
            const auto * q4_traits = ggml_get_type_traits_cpu(GGML_TYPE_Q4_K);
            if (!q4_traits || !q4_traits->vec_dot) {
                ++failures; std::fprintf(stderr, "  missing Q4_K cpu traits\n");
            } else {
                for (int r = 0; r < nc; ++r) {
                    q4_traits->vec_dot(K, &out_nat[r], 0, &w[(size_t) r * nb], 0, a.data(), 0, 1);
                    float wa = 0, wr = 0;
                    if (!close_enough(out_shuf[r], out_ref[r], 1e-4f, wa, wr) ||
                        !close_enough(out_perm[r], out_ref[r], 1e-4f, wa, wr) ||
                        !close_enough(out_shuf[r], out_nat[r], 2e-3f * (1.0f + std::fabs(out_nat[r])), wa, wr)) {
                        ++failures;
                        std::fprintf(stderr, "  tmac Q4_K mismatch r=%d ref=%.6g shuf=%.6g perm=%.6g nat=%.6g\n",
                                     r, out_ref[r], out_shuf[r], out_perm[r], out_nat[r]);
                    }
                }
            }
        }

        // Q3_K T-MAC lossless roundtrip + ref vs SIMD (VPSHUFB & VPPERM) + native dot parity
        {
            std::vector<block_q3_K> w((size_t) nc * nb), w_rt((size_t) nc * nb);
            ggml_get_type_traits(GGML_TYPE_Q3_K)->from_float_ref(f32.data(), w.data(), (int64_t) nc * K);
            std::vector<block_tmac_q3_Kx16> tm((size_t)(nc / 16) * nb);
            for (int r = 0; r < nc; r += 16) {
                for (int l = 0; l < nb; ++l) {
                    wukong_tmac_pack_q3_Kx16(&w[(size_t) r * nb + l], nb, &tm[(size_t)(r / 16) * nb + l]);
                    wukong_tmac_unpack_q3_Kx16(&tm[(size_t)(r / 16) * nb + l], &w_rt[(size_t) r * nb + l], nb);
                }
            }
            if (std::memcmp(w.data(), w_rt.data(), w.size() * sizeof(block_q3_K)) != 0) {
                ++failures; std::fprintf(stderr, "  tmac Q3_K pack/unpack roundtrip mismatch\n");
            }
            std::vector<float> out_ref(nc), out_shuf(nc), out_perm(nc), out_nat(nc);
            wukong_tmac_gemv_q3_Kx16_ref(K, out_ref.data(), tm.data(), a.data(), lut_simd.data(), nc);
            wukong_tmac_gemv_q3_Kx16_simd(K, out_shuf.data(), tm.data(), a.data(), lut_simd.data(), nc, false);
            wukong_tmac_gemv_q3_Kx16_simd(K, out_perm.data(), tm.data(), a.data(), lut_simd.data(), nc, true);
            for (int r = 0; r < nc; ++r) {
                ggml_get_type_traits_cpu(GGML_TYPE_Q3_K)->vec_dot(K, &out_nat[r], 0, &w[(size_t) r * nb], 0, a.data(), 0, 1);
                float wa = 0, wr = 0;
                if (!close_enough(out_shuf[r], out_ref[r], 1e-4f, wa, wr) ||
                    !close_enough(out_perm[r], out_ref[r], 1e-4f, wa, wr) ||
                    !close_enough(out_shuf[r], out_nat[r], 2e-3f * (1.0f + std::fabs(out_nat[r])), wa, wr)) {
                    ++failures;
                    std::fprintf(stderr, "  tmac Q3_K mismatch r=%d ref=%.6g shuf=%.6g perm=%.6g nat=%.6g\n",
                                 r, out_ref[r], out_shuf[r], out_perm[r], out_nat[r]);
                }
            }
        }

        double tmac_q4 = 0, xop_q4 = 0, tmac_q3 = 0, xop_q3 = 0;
        wukong_tmac_autotune_beats_4x4(GGML_TYPE_Q4_K, 2048, 1024, &tmac_q4, &xop_q4);
        wukong_tmac_autotune_beats_4x4(GGML_TYPE_Q3_K, 2048, 1024, &tmac_q3, &xop_q3);
        std::printf("  T-MAC bit-plane LUT Q4_K/Q3_K parity + roundtrip (tmac_q4=%.1fus vs xop4x4=%.1fus, tmac_q3=%.1fus vs xop4x4=%.1fus): %s\n",
                    tmac_q4, xop_q4, tmac_q3, xop_q3, failures == 0 ? "OK" : "FAILED");
        std::fflush(stdout);
    }

    // 6. FlashAttention GQA-batched decode, split-KV, Q8_0/Q4_0/asym KV, F16/F32, SWA mask, ALiBi, softcap, sinks, and tiled prefill parity.
    {
        struct fa_case {
            ggml_type k_type;
            ggml_type v_type;
            int n_q;
            int n_kv;
            int n_q_head;
            int n_kv_head;
            int swa_win;
            float max_bias;
            float softcap;
            bool use_sinks;
        };
        const fa_case cases[] = {
            { GGML_TYPE_F16,  GGML_TYPE_F16,   1,  128, 24, 8,    0, 0.0f,  0.0f, false },
            { GGML_TYPE_F16,  GGML_TYPE_F16,   1,  600, 24, 8,  256, 0.0f,  0.0f, false },
            { GGML_TYPE_F16,  GGML_TYPE_F16,   1, 1031, 24, 8,  512, 8.0f, 30.0f, true  },
            { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,  1,  128, 24, 8,    0, 0.0f,  0.0f, false },
            { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,  1,  600, 24, 8,  256, 0.0f,  0.0f, false },
            { GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,  1,  600, 24, 8,  256, 0.0f,  0.0f, false },
            { GGML_TYPE_Q8_0, GGML_TYPE_F16,   1,  600, 24, 8,  256, 0.0f,  0.0f, false },
            { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0,  1,  600, 24, 8,  256, 0.0f,  0.0f, false },
            { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0,  1,  600, 24, 8,  256, 0.0f,  0.0f, false },
            { GGML_TYPE_F16,  GGML_TYPE_Q8_0,  1,  600, 24, 8,  256, 0.0f,  0.0f, false },
            { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,  1,  600, 16, 4,  256, 0.0f,  0.0f, false },
            { GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,  1,  600, 16, 4,  256, 0.0f,  0.0f, false },
            { GGML_TYPE_F32,  GGML_TYPE_F32,   1,  600, 16, 4,    0, 0.0f,  0.0f, false },
            { GGML_TYPE_F16,  GGML_TYPE_F16,  32,  256, 24, 8,  128, 0.0f,  0.0f, false },
            { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 32,  256, 24, 8,  128, 0.0f,  0.0f, false },
            { GGML_TYPE_Q8_0, GGML_TYPE_F16,  32,  256, 24, 8,  128, 0.0f,  0.0f, false },
            { GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 32,  256, 24, 8,  128, 0.0f,  0.0f, false },
            { GGML_TYPE_F16,  GGML_TYPE_F16,  80,  320, 24, 8,  128, 4.0f, 25.0f, true  },
        };
        for (const auto & tc : cases) {
            const int D = 128;
            auto run_fa = [&](bool force_ref, std::vector<float> & out) {
                struct ggml_init_params ip = { 32 * 1024 * 1024, nullptr, true };
                struct ggml_context * ctx = ggml_init(ip);
                struct ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, tc.n_q, tc.n_q_head, 1);
                struct ggml_tensor * k = ggml_new_tensor_4d(ctx, tc.k_type,    D, tc.n_kv, tc.n_kv_head, 1);
                struct ggml_tensor * v = ggml_new_tensor_4d(ctx, tc.v_type,    D, tc.n_kv, tc.n_kv_head, 1);
                struct ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16,  tc.n_kv, tc.n_q, 1, 1);
                struct ggml_tensor * s = tc.use_sinks ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, tc.n_q_head) : nullptr;
                struct ggml_tensor * fa = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / std::sqrt((float)D), tc.max_bias, tc.softcap);
                if (s) {
                    ggml_flash_attn_ext_add_sinks(fa, s);
                }
                struct ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, fa);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft_native);

                std::vector<float> qf((size_t) D * tc.n_q * tc.n_q_head);
                std::vector<float> kf((size_t) D * tc.n_kv * tc.n_kv_head);
                std::vector<float> vf((size_t) D * tc.n_kv * tc.n_kv_head);
                for (size_t i = 0; i < qf.size(); ++i) qf[i] = std::sin((float)(i + 1) * 0.013f) * 0.6f;
                for (size_t i = 0; i < kf.size(); ++i) kf[i] = std::cos((float)(i + 5) * 0.017f) * 0.5f;
                for (size_t i = 0; i < vf.size(); ++i) vf[i] = std::sin((float)(i + 9) * 0.019f) * 0.4f;
                ggml_backend_tensor_set(q, qf.data(), 0, qf.size() * sizeof(float));

                if (tc.k_type == GGML_TYPE_F32) {
                    ggml_backend_tensor_set(k, kf.data(), 0, kf.size() * sizeof(float));
                } else {
                    const size_t nbk = ggml_nbytes(k);
                    std::vector<uint8_t> kq(nbk);
                    ggml_get_type_traits(tc.k_type)->from_float_ref(kf.data(), kq.data(), (int64_t) kf.size());
                    ggml_backend_tensor_set(k, kq.data(), 0, nbk);
                }
                if (tc.v_type == GGML_TYPE_F32) {
                    ggml_backend_tensor_set(v, vf.data(), 0, vf.size() * sizeof(float));
                } else {
                    const size_t nbv = ggml_nbytes(v);
                    std::vector<uint8_t> vq(nbv);
                    ggml_get_type_traits(tc.v_type)->from_float_ref(vf.data(), vq.data(), (int64_t) vf.size());
                    ggml_backend_tensor_set(v, vq.data(), 0, nbv);
                }

                std::vector<ggml_fp16_t> mf((size_t) tc.n_kv * tc.n_q);
                for (int tq = 0; tq < tc.n_q; ++tq) {
                    const int cur_pos = tc.n_kv - tc.n_q + tq;
                    for (int tk = 0; tk < tc.n_kv; ++tk) {
                        const bool masked = (tk > cur_pos) || (tc.swa_win > 0 && (cur_pos - tk) >= tc.swa_win);
                        mf[(size_t) tq * tc.n_kv + tk] = masked ? ggml_fp32_to_fp16(-INFINITY) : ggml_fp32_to_fp16(0.0f);
                    }
                }
                ggml_backend_tensor_set(m, mf.data(), 0, mf.size() * sizeof(ggml_fp16_t));
                if (s) {
                    std::vector<float> sf(tc.n_q_head);
                    for (int h = 0; h < tc.n_q_head; ++h) sf[h] = -0.5f + 0.1f * h;
                    ggml_backend_tensor_set(s, sf.data(), 0, sf.size() * sizeof(float));
                }

                ggml_backend_cpu_set_use_ref(cpu_backend, force_ref);
                ggml_backend_cpu_set_n_threads(cpu_backend, force_ref ? 1 : 8);
                ggml_backend_graph_compute(cpu_backend, gf);
                ggml_backend_cpu_set_use_ref(cpu_backend, false);
                ggml_backend_cpu_set_n_threads(cpu_backend, 4);

                out.resize((size_t) D * tc.n_q_head * tc.n_q);
                ggml_backend_tensor_get(fa, out.data(), 0, out.size() * sizeof(float));
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            };
            std::vector<float> ref_out, opt_out;
            run_fa(true,  ref_out);
            run_fa(false, opt_out);
            float wa = 0, wr = 0;
            const float tol = (tc.n_q > 1 && (tc.k_type != GGML_TYPE_F32 && tc.k_type != GGML_TYPE_F16)) ? 5e-3f :
                              (tc.k_type == GGML_TYPE_Q4_0 || tc.k_type == GGML_TYPE_Q8_0) ? 3e-2f : 2e-3f;
            for (size_t i = 0; i < ref_out.size(); ++i) {
                if (!close_enough(opt_out[i], ref_out[i], tol * (1.0f + std::fabs(ref_out[i])), wa, wr)) {
                    ++failures;
                    std::fprintf(stderr, "  FA GQA mismatch k=%s v=%s nq=%d nkv=%d i=%zu got=%.6g ref=%.6g\n",
                                 ggml_type_name(tc.k_type), ggml_type_name(tc.v_type), tc.n_q, tc.n_kv, i, opt_out[i], ref_out[i]);
                    break;
                }
            }
            std::printf("  FA GQA parity k=%-4s v=%-4s nq=%2d nkv=%4d swa=%3d bias=%.0f cap=%.0f sinks=%d worst_abs=%.3e worst_rel=%.3e: %s\n",
                        ggml_type_name(tc.k_type), ggml_type_name(tc.v_type), tc.n_q, tc.n_kv, tc.swa_win, tc.max_bias, tc.softcap, (int)tc.use_sinks,
                        wa, wr, failures == 0 ? "OK" : "FAILED");
            std::fflush(stdout);
        }

        // G3: BEEHIVE_FA_PV_INT8 modes 1 & 2 parity (Q8_0/Q4_0, rk2=3 & rk2=4, -128 extremes & negative vd fallback)
        auto set_env_var = [](const char * k, const char * v) {
#ifdef _WIN32
            _putenv_s(k, v ? v : "");
#else
            if (v) setenv(k, v, 1); else unsetenv(k);
#endif
        };
        const fa_case pv_cases[] = {
            { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 1, 256, 24, 8, 128, 0.0f, 0.0f, false },
            { GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 1, 256, 24, 8, 128, 0.0f, 0.0f, false },
            { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 1, 256, 16, 4,   0, 0.0f, 0.0f, false },
            { GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 1, 256, 16, 4,   0, 0.0f, 0.0f, false },
        };
        for (const char * mode : { "1", "2" }) {
            set_env_var("BEEHIVE_FA_PV_INT8", mode);
            for (const auto & tc : pv_cases) {
                const int D = 128;
                auto run_pv_extreme = [&](bool force_ref, bool extreme_i8, std::vector<float> & out) {
                    struct ggml_init_params ip = { 32 * 1024 * 1024, nullptr, true };
                    struct ggml_context * ctx = ggml_init(ip);
                    struct ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, tc.n_q, tc.n_q_head, 1);
                    struct ggml_tensor * k = ggml_new_tensor_4d(ctx, tc.k_type,    D, tc.n_kv, tc.n_kv_head, 1);
                    struct ggml_tensor * v = ggml_new_tensor_4d(ctx, tc.v_type,    D, tc.n_kv, tc.n_kv_head, 1);
                    struct ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16,  tc.n_kv, tc.n_q, 1, 1);
                    struct ggml_tensor * fa = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / std::sqrt((float)D), 0.0f, 0.0f);
                    struct ggml_cgraph * gf = ggml_new_graph(ctx);
                    ggml_build_forward_expand(gf, fa);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft_native);

                    std::vector<float> qf((size_t) D * tc.n_q * tc.n_q_head);
                    std::vector<float> kf((size_t) D * tc.n_kv * tc.n_kv_head);
                    std::vector<float> vf((size_t) D * tc.n_kv * tc.n_kv_head);
                    for (size_t i = 0; i < qf.size(); ++i) qf[i] = std::sin((float)(i + 1) * 0.013f) * 0.6f;
                    for (size_t i = 0; i < kf.size(); ++i) kf[i] = std::cos((float)(i + 5) * 0.017f) * 0.5f;
                    for (size_t i = 0; i < vf.size(); ++i) vf[i] = std::sin((float)(i + 9) * 0.019f) * 0.4f;
                    ggml_backend_tensor_set(q, qf.data(), 0, qf.size() * sizeof(float));

                    const size_t nbk = ggml_nbytes(k);
                    std::vector<uint8_t> kq(nbk);
                    ggml_get_type_traits(tc.k_type)->from_float_ref(kf.data(), kq.data(), (int64_t) kf.size());
                    ggml_backend_tensor_set(k, kq.data(), 0, nbk);

                    const size_t nbv = ggml_nbytes(v);
                    std::vector<uint8_t> vq(nbv);
                    ggml_get_type_traits(tc.v_type)->from_float_ref(vf.data(), vq.data(), (int64_t) vf.size());
                    if (extreme_i8 && tc.v_type == GGML_TYPE_Q8_0) {
                        auto * vb = (block_q8_0 *) vq.data();
                        const size_t nb = nbv / sizeof(block_q8_0);
                        for (size_t bi = 0; bi < nb; ++bi) {
                            if ((bi % 17) == 0) {
                                vb[bi].d = ggml_fp32_to_fp16(-0.25f); // test negative vd[b] fallback
                            }
                            for (int j = 0; j < QK8_0; ++j) {
                                vb[bi].qs[j] = (j & 1) ? (int8_t) -128 : (int8_t) 127;
                            }
                        }
                    }
                    ggml_backend_tensor_set(v, vq.data(), 0, nbv);

                    std::vector<ggml_fp16_t> mf((size_t) tc.n_kv * tc.n_q, ggml_fp32_to_fp16(0.0f));
                    ggml_backend_tensor_set(m, mf.data(), 0, mf.size() * sizeof(ggml_fp16_t));

                    ggml_backend_cpu_set_use_ref(cpu_backend, force_ref);
                    ggml_backend_cpu_set_n_threads(cpu_backend, force_ref ? 1 : 8);
                    ggml_backend_graph_compute(cpu_backend, gf);
                    ggml_backend_cpu_set_use_ref(cpu_backend, false);
                    ggml_backend_cpu_set_n_threads(cpu_backend, 4);

                    out.resize((size_t) D * tc.n_q_head * tc.n_q);
                    ggml_backend_tensor_get(fa, out.data(), 0, out.size() * sizeof(float));
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                };

                for (bool ext : { false, true }) {
                    if (ext && tc.v_type != GGML_TYPE_Q8_0) continue;
                    std::vector<float> ref_out, opt_out;
                    run_pv_extreme(true, ext, ref_out);
                    run_pv_extreme(false, ext, opt_out);
                    float wa = 0, wr = 0;
                    const float tol = 3e-2f;
                    for (size_t i = 0; i < ref_out.size(); ++i) {
                        if (!close_enough(opt_out[i], ref_out[i], tol * (1.0f + std::fabs(ref_out[i])), wa, wr)) {
                            ++failures;
                            std::fprintf(stderr, "  FA PV_INT8=%s ext=%d mismatch k=%s qh=%d kvh=%d i=%zu got=%.6g ref=%.6g\n",
                                         mode, (int) ext, ggml_type_name(tc.k_type), tc.n_q_head, tc.n_kv_head, i, opt_out[i], ref_out[i]);
                            break;
                        }
                    }
                    std::printf("  FA PV_INT8=%s ext=%d k=%-4s qh=%2d kvh=%2d worst_abs=%.3e worst_rel=%.3e: %s\n",
                                mode, (int) ext, ggml_type_name(tc.k_type), tc.n_q_head, tc.n_kv_head, wa, wr, failures == 0 ? "OK" : "FAILED");
                }
            }
        }
        set_env_var("BEEHIVE_FA_PV_INT8", "0");
    }

    // 7. G4: quantize_row_q8_K exact d / qs / bsums parity vs quantize_row_q8_K_ref
    {
        const auto * q8k_cpu = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
        if (!q8k_cpu || !q8k_cpu->from_float) {
            ++failures;
            std::fprintf(stderr, "  missing Q8_K cpu from_float trait\n");
        } else {
            const int K = 1024; // 4 blocks of 256
            std::vector<float> x(K, 0.0f);
            // Block 0: all zero; Block 1: all negative; Block 2: symmetric +/- max; Block 3: mixed sine
            for (int j = 0; j < 256; ++j) x[256 + j] = -0.5f - (float) (j % 37) * 0.1f;
            for (int j = 0; j < 256; ++j) x[512 + j] = (j & 1) ? 12.7f : -12.7f;
            for (int j = 0; j < 256; ++j) x[768 + j] = std::sin((float) j * 0.173f) * 3.3f;

            std::vector<block_q8_K> y_ref(K / QK_K), y_simd(K / QK_K);
            std::memset(y_ref.data(),  0, y_ref.size()  * sizeof(block_q8_K));
            std::memset(y_simd.data(), 0, y_simd.size() * sizeof(block_q8_K));
            quantize_row_q8_K_ref(x.data(), y_ref.data(), K);
            q8k_cpu->from_float(x.data(), y_simd.data(), K);

            for (int b = 0; b < K / QK_K; ++b) {
                const int sign_flip = (y_ref[b].d * y_simd[b].d < 0.0f &&
                    std::fabs(std::fabs(y_ref[b].d) - std::fabs(y_simd[b].d)) <= 1e-6f * std::fabs(y_ref[b].d)) ? -1 : 1;
                if (std::fabs(y_ref[b].d - (float) sign_flip * y_simd[b].d) > 1e-6f * (1.0f + std::fabs(y_ref[b].d))) {
                    ++failures;
                    std::fprintf(stderr, "  Q8_K d mismatch blk=%d ref=%.8g simd=%.8g\n", b, y_ref[b].d, y_simd[b].d);
                }
                for (int j = 0; j < QK_K; ++j) {
                    if (std::abs((int) y_ref[b].qs[j] - sign_flip * (int) y_simd[b].qs[j]) > 1) {
                        ++failures;
                        std::fprintf(stderr, "  Q8_K qs mismatch blk=%d j=%d ref=%d simd=%d\n", b, j, (int) y_ref[b].qs[j], (int) y_simd[b].qs[j]);
                        break;
                    }
                }
                for (int g = 0; g < QK_K / 16; ++g) {
                    int32_t exact_sum = 0;
                    for (int ii = 0; ii < 16; ++ii) exact_sum += y_simd[b].qs[g * 16 + ii];
                    if (y_simd[b].bsums[g] != exact_sum) {
                        ++failures;
                        std::fprintf(stderr, "  Q8_K bsum mismatch blk=%d g=%d got=%d expected=%d\n", b, g, (int) y_simd[b].bsums[g], exact_sum);
                        break;
                    }
                }
            }
            std::vector<float> dq_ref(K), dq_simd(K);
            dequantize_row_q8_K(y_ref.data(),  dq_ref.data(),  K);
            dequantize_row_q8_K(y_simd.data(), dq_simd.data(), K);
            float wa = 0, wr = 0;
            for (int j = 0; j < K; ++j) {
                if (!close_enough(dq_simd[j], dq_ref[j], 1e-3f * (1.0f + std::fabs(dq_ref[j])), wa, wr)) {
                    ++failures;
                    std::fprintf(stderr, "  Q8_K dequant mismatch j=%d got=%.6g ref=%.6g\n", j, dq_simd[j], dq_ref[j]);
                    break;
                }
            }
            std::printf("  Q8_K SIMD quantization d/qs/bsums/dequant parity (worst_abs=%.3e worst_rel=%.3e): %s\n",
                        wa, wr, failures == 0 ? "OK" : "FAILED");
        }
    }

    ggml_backend_free(cpu_backend);
    (void) rng;
    return failures;
}

static void wt_set_env(const char * key, const char * val) {
#if defined(_WIN32)
    _putenv_s(key, val ? val : "");
#else
    if (val && val[0]) {
        setenv(key, val, 1);
    } else {
        unsetenv(key);
    }
#endif
}

static int test_ternary_strategies_and_roundtrips() {
    int failures = 0;
    std::mt19937 rng(20261205);
    std::printf("  Testing ternary/2-bit Strategies A, B, C + lossless to_native + adversarial bounds...\n");
    std::fflush(stdout);

    // 1. Direct pack/unpack lossless roundtrips with 16-byte 0xA5 sentinels for all 10 repacked layouts
    {
        const int nc = 16, K = 256;
        std::vector<float> f32_4lvl((size_t) nc * K), f32_3lvl((size_t) nc * K);
        for (size_t i = 0; i < f32_4lvl.size(); ++i) {
            const float row_scale = 0.5f + 0.25f * (float) ((i / K) % 5);
            f32_4lvl[i] = (float) ((int) (i % 4) - 1) * row_scale; // exercises {-1, 0, +1, +2}
            f32_3lvl[i] = (float) ((int) (i % 3) - 1) * row_scale; // exercises {-1, 0, +1}
        }

        auto check_sentinel = [&](const std::vector<uint8_t> & buf, const char * label) {
            for (size_t i = 0; i < 16; ++i) {
                if (buf[i] != 0xA5 || buf[buf.size() - 16 + i] != 0xA5) {
                    ++failures;
                    std::fprintf(stderr, "  sentinel overwrite in %s at %zu\n", label, i);
                    break;
                }
            }
        };

        // Q2_0 (4x4 & C-16 x16)
        {
            const int nb = K / QK2_0;
            std::vector<block_q2_0> raw((size_t) nc * nb);
            ggml_get_type_traits(GGML_TYPE_Q2_0)->from_float_ref(f32_4lvl.data(), raw.data(), (int64_t) nc * K);

            std::vector<uint8_t> x4_buf(32 + (size_t) (nc / 4) * nb * sizeof(block_q2_0x4), 0xA5);
            auto * x4 = (block_q2_0x4 *) (x4_buf.data() + 16);
            for (int r = 0; r < nc; r += 4)
                for (int l = 0; l < nb; ++l)
                    wukong_pack_q2_0x4(&raw[(size_t) r * nb + l], nb, &x4[(size_t) (r / 4) * nb + l]);
            check_sentinel(x4_buf, "q2_0x4");

            std::vector<block_q2_0> rt(raw.size());
            for (int r = 0; r < nc; r += 4)
                for (int l = 0; l < nb; ++l)
                    wukong_unpack_q2_0x4(&x4[(size_t) (r / 4) * nb + l], &rt[(size_t) r * nb + l], nb);
            if (std::memcmp(raw.data(), rt.data(), raw.size() * sizeof(block_q2_0)) != 0) {
                ++failures; std::fprintf(stderr, "  q2_0x4 roundtrip mismatch\n");
            }

            std::vector<uint8_t> c16_buf(32 + (size_t) (nc / 16) * nb * sizeof(block_q2_0_c16x16), 0xA5);
            auto * c16 = (block_q2_0_c16x16 *) (c16_buf.data() + 16);
            for (int l = 0; l < nb; ++l) wukong_pack_q2_0_c16x16(&raw[l], nb, &c16[l]);
            check_sentinel(c16_buf, "q2_0_c16x16");
            std::fill(rt.begin(), rt.end(), block_q2_0{});
            for (int l = 0; l < nb; ++l) wukong_unpack_q2_0_c16x16(&c16[l], &rt[l], nb);
            if (std::memcmp(raw.data(), rt.data(), raw.size() * sizeof(block_q2_0)) != 0) {
                ++failures; std::fprintf(stderr, "  q2_0_c16x16 roundtrip mismatch\n");
            }
        }

        // PQ2_0 (4x4 & C-16 x16)
        {
            const int nb = K / QK_PQ2_0;
            std::vector<block_pq2_0> raw((size_t) nc * nb);
            ggml_get_type_traits(GGML_TYPE_PQ2_0)->from_float_ref(f32_4lvl.data(), raw.data(), (int64_t) nc * K);

            std::vector<uint8_t> x4_buf(32 + (size_t) (nc / 4) * nb * sizeof(block_pq2_0x4), 0xA5);
            auto * x4 = (block_pq2_0x4 *) (x4_buf.data() + 16);
            for (int r = 0; r < nc; r += 4)
                for (int l = 0; l < nb; ++l)
                    wukong_pack_pq2_0x4(&raw[(size_t) r * nb + l], nb, &x4[(size_t) (r / 4) * nb + l]);
            check_sentinel(x4_buf, "pq2_0x4");
            std::vector<block_pq2_0> rt(raw.size());
            for (int r = 0; r < nc; r += 4)
                for (int l = 0; l < nb; ++l)
                    wukong_unpack_pq2_0x4(&x4[(size_t) (r / 4) * nb + l], &rt[(size_t) r * nb + l], nb);
            if (std::memcmp(raw.data(), rt.data(), raw.size() * sizeof(block_pq2_0)) != 0) {
                ++failures; std::fprintf(stderr, "  pq2_0x4 roundtrip mismatch\n");
            }

            std::vector<uint8_t> c16_buf(32 + (size_t) (nc / 16) * nb * sizeof(block_pq2_0_c16x16), 0xA5);
            auto * c16 = (block_pq2_0_c16x16 *) (c16_buf.data() + 16);
            for (int l = 0; l < nb; ++l) wukong_pack_pq2_0_c16x16(&raw[l], nb, &c16[l]);
            check_sentinel(c16_buf, "pq2_0_c16x16");
            std::fill(rt.begin(), rt.end(), block_pq2_0{});
            for (int l = 0; l < nb; ++l) wukong_unpack_pq2_0_c16x16(&c16[l], &rt[l], nb);
            if (std::memcmp(raw.data(), rt.data(), raw.size() * sizeof(block_pq2_0)) != 0) {
                ++failures; std::fprintf(stderr, "  pq2_0_c16x16 roundtrip mismatch\n");
            }
        }

        // TQ2_0 (4x4 & C-16 x16)
        {
            const int nb = K / QK_K;
            std::vector<block_tq2_0> raw((size_t) nc * nb);
            ggml_get_type_traits(GGML_TYPE_TQ2_0)->from_float_ref(f32_3lvl.data(), raw.data(), (int64_t) nc * K);

            std::vector<uint8_t> x4_buf(32 + (size_t) (nc / 4) * nb * sizeof(block_tq2_0x4), 0xA5);
            auto * x4 = (block_tq2_0x4 *) (x4_buf.data() + 16);
            for (int r = 0; r < nc; r += 4)
                for (int l = 0; l < nb; ++l)
                    wukong_pack_tq2_0x4(&raw[(size_t) r * nb + l], nb, &x4[(size_t) (r / 4) * nb + l]);
            check_sentinel(x4_buf, "tq2_0x4");
            std::vector<block_tq2_0> rt(raw.size());
            for (int r = 0; r < nc; r += 4)
                for (int l = 0; l < nb; ++l)
                    wukong_unpack_tq2_0x4(&x4[(size_t) (r / 4) * nb + l], &rt[(size_t) r * nb + l], nb);
            if (std::memcmp(raw.data(), rt.data(), raw.size() * sizeof(block_tq2_0)) != 0) {
                ++failures; std::fprintf(stderr, "  tq2_0x4 roundtrip mismatch\n");
            }

            std::vector<uint8_t> c16_buf(32 + (size_t) (nc / 16) * nb * sizeof(block_tq2_0_c16x16), 0xA5);
            auto * c16 = (block_tq2_0_c16x16 *) (c16_buf.data() + 16);
            for (int l = 0; l < nb; ++l) wukong_pack_tq2_0_c16x16(&raw[l], nb, &c16[l]);
            check_sentinel(c16_buf, "tq2_0_c16x16");
            std::fill(rt.begin(), rt.end(), block_tq2_0{});
            for (int l = 0; l < nb; ++l) wukong_unpack_tq2_0_c16x16(&c16[l], &rt[l], nb);
            if (std::memcmp(raw.data(), rt.data(), raw.size() * sizeof(block_tq2_0)) != 0) {
                ++failures; std::fprintf(stderr, "  tq2_0_c16x16 roundtrip mismatch\n");
            }
        }

        // PTQ1_0 (4x4 & C-27 x16)
        {
            const int nb = K / QK_PTQ1_0;
            std::vector<block_ptq1_0> raw((size_t) nc * nb);
            ggml_get_type_traits(GGML_TYPE_PTQ1_0)->from_float_ref(f32_3lvl.data(), raw.data(), (int64_t) nc * K);

            std::vector<uint8_t> x4_buf(32 + (size_t) (nc / 4) * nb * sizeof(block_ptq1_0x4), 0xA5);
            auto * x4 = (block_ptq1_0x4 *) (x4_buf.data() + 16);
            for (int r = 0; r < nc; r += 4)
                for (int l = 0; l < nb; ++l)
                    wukong_pack_ptq1_0x4(&raw[(size_t) r * nb + l], nb, &x4[(size_t) (r / 4) * nb + l]);
            check_sentinel(x4_buf, "ptq1_0x4");
            std::vector<block_ptq1_0> rt(raw.size());
            for (int r = 0; r < nc; r += 4)
                for (int l = 0; l < nb; ++l)
                    wukong_unpack_ptq1_0x4(&x4[(size_t) (r / 4) * nb + l], &rt[(size_t) r * nb + l], nb);
            if (std::memcmp(raw.data(), rt.data(), raw.size() * sizeof(block_ptq1_0)) != 0) {
                ++failures; std::fprintf(stderr, "  ptq1_0x4 roundtrip mismatch\n");
            }

            std::vector<uint8_t> c27_buf(32 + (size_t) (nc / 16) * nb * sizeof(block_ptq1_0_c27x16), 0xA5);
            auto * c27 = (block_ptq1_0_c27x16 *) (c27_buf.data() + 16);
            for (int l = 0; l < nb; ++l) wukong_pack_ptq1_0_c27x16(&raw[l], nb, &c27[l]);
            check_sentinel(c27_buf, "ptq1_0_c27x16");
            std::fill(rt.begin(), rt.end(), block_ptq1_0{});
            for (int l = 0; l < nb; ++l) wukong_unpack_ptq1_0_c27x16(&c27[l], &rt[l], nb);
            if (std::memcmp(raw.data(), rt.data(), raw.size() * sizeof(block_ptq1_0)) != 0) {
                ++failures; std::fprintf(stderr, "  ptq1_0_c27x16 roundtrip mismatch\n");
            }
        }

        // TQ1_0 (4x4 & C-27 x16)
        {
            const int nb = K / QK_K;
            std::vector<block_tq1_0> raw((size_t) nc * nb);
            ggml_get_type_traits(GGML_TYPE_TQ1_0)->from_float_ref(f32_3lvl.data(), raw.data(), (int64_t) nc * K);

            std::vector<uint8_t> x4_buf(32 + (size_t) (nc / 4) * nb * sizeof(block_tq1_0x4), 0xA5);
            auto * x4 = (block_tq1_0x4 *) (x4_buf.data() + 16);
            for (int r = 0; r < nc; r += 4)
                for (int l = 0; l < nb; ++l)
                    wukong_pack_tq1_0x4(&raw[(size_t) r * nb + l], nb, &x4[(size_t) (r / 4) * nb + l]);
            check_sentinel(x4_buf, "tq1_0x4");
            std::vector<block_tq1_0> rt(raw.size());
            for (int r = 0; r < nc; r += 4)
                for (int l = 0; l < nb; ++l)
                    wukong_unpack_tq1_0x4(&x4[(size_t) (r / 4) * nb + l], &rt[(size_t) r * nb + l], nb);
            if (std::memcmp(raw.data(), rt.data(), raw.size() * sizeof(block_tq1_0)) != 0) {
                ++failures; std::fprintf(stderr, "  tq1_0x4 roundtrip mismatch\n");
            }

            std::vector<uint8_t> c27_buf(32 + (size_t) (nc / 16) * nb * sizeof(block_tq1_0_c27x16), 0xA5);
            auto * c27 = (block_tq1_0_c27x16 *) (c27_buf.data() + 16);
            for (int l = 0; l < nb; ++l) wukong_pack_tq1_0_c27x16(&raw[l], nb, &c27[l]);
            check_sentinel(c27_buf, "tq1_0_c27x16");
            std::fill(rt.begin(), rt.end(), block_tq1_0{});
            for (int l = 0; l < nb; ++l) wukong_unpack_tq1_0_c27x16(&c27[l], &rt[l], nb);
            if (std::memcmp(raw.data(), rt.data(), raw.size() * sizeof(block_tq1_0)) != 0) {
                ++failures; std::fprintf(stderr, "  tq1_0_c27x16 roundtrip mismatch\n");
            }
        }

        // Geometric C-14 lossless roundtrips + 0xA5 sentinels (PTQ1_0, TQ1_0, TQ2_0; odd nb=3)
        for (int nc_c14 : { 16, 32 }) {
            for (int nb_odd : { 1, 2, 3 }) {
                // PTQ1_0 C-14
                {
                    const int K_c14 = nb_odd * QK_PTQ1_0;
                    std::vector<float> f32((size_t) nc_c14 * K_c14);
                    for (size_t i = 0; i < f32.size(); ++i) {
                        const float rs = 0.25f + 0.25f * (float) ((i / K_c14) % 5);
                        f32[i] = (float) (((int) ((i * 7 + rng()) % 3)) - 1) * rs;
                    }
                    std::vector<block_ptq1_0> raw((size_t) nc_c14 * nb_odd), rt(raw.size());
                    ggml_get_type_traits(GGML_TYPE_PTQ1_0)->from_float_ref(f32.data(), raw.data(), (int64_t) nc_c14 * K_c14);
                    std::vector<uint8_t> c14_buf(32 + (size_t) (nc_c14 / 16) * nb_odd * sizeof(block_ptq1_0_c14x16), 0xA5);
                    auto * c14 = (block_ptq1_0_c14x16 *) (c14_buf.data() + 16);
                    for (int r = 0; r < nc_c14; r += 16)
                        for (int l = 0; l < nb_odd; ++l)
                            wukong_pack_ptq1_0_c14x16(&raw[(size_t) r * nb_odd + l], nb_odd, &c14[(size_t) (r / 16) * nb_odd + l]);
                    check_sentinel(c14_buf, "ptq1_0_c14x16");
                    for (int r = 0; r < nc_c14; r += 16)
                        for (int l = 0; l < nb_odd; ++l)
                            wukong_unpack_ptq1_0_c14x16(&c14[(size_t) (r / 16) * nb_odd + l], &rt[(size_t) r * nb_odd + l], nb_odd);
                    if (std::memcmp(raw.data(), rt.data(), raw.size() * sizeof(block_ptq1_0)) != 0) {
                        ++failures; std::fprintf(stderr, "  ptq1_0_c14x16 roundtrip mismatch nb=%d nc=%d\n", nb_odd, nc_c14);
                    }
                }
                // TQ1_0 C-14
                {
                    const int K_c14 = nb_odd * QK_K;
                    std::vector<float> f32((size_t) nc_c14 * K_c14);
                    for (size_t i = 0; i < f32.size(); ++i) {
                        const float rs = 0.5f + 0.25f * (float) ((i / K_c14) % 5);
                        f32[i] = (float) (((int) ((i * 5 + rng()) % 3)) - 1) * rs;
                    }
                    std::vector<block_tq1_0> raw((size_t) nc_c14 * nb_odd), rt(raw.size());
                    ggml_get_type_traits(GGML_TYPE_TQ1_0)->from_float_ref(f32.data(), raw.data(), (int64_t) nc_c14 * K_c14);
                    std::vector<uint8_t> c14_buf(32 + (size_t) (nc_c14 / 16) * nb_odd * sizeof(block_tq1_0_c14x16), 0xA5);
                    auto * c14 = (block_tq1_0_c14x16 *) (c14_buf.data() + 16);
                    for (int r = 0; r < nc_c14; r += 16)
                        for (int l = 0; l < nb_odd; ++l)
                            wukong_pack_tq1_0_c14x16(&raw[(size_t) r * nb_odd + l], nb_odd, &c14[(size_t) (r / 16) * nb_odd + l]);
                    check_sentinel(c14_buf, "tq1_0_c14x16");
                    for (int r = 0; r < nc_c14; r += 16)
                        for (int l = 0; l < nb_odd; ++l)
                            wukong_unpack_tq1_0_c14x16(&c14[(size_t) (r / 16) * nb_odd + l], &rt[(size_t) r * nb_odd + l], nb_odd);
                    if (std::memcmp(raw.data(), rt.data(), raw.size() * sizeof(block_tq1_0)) != 0) {
                        ++failures; std::fprintf(stderr, "  tq1_0_c14x16 roundtrip mismatch nb=%d nc=%d\n", nb_odd, nc_c14);
                    }
                }
                // TQ2_0 C-14
                {
                    const int K_c14 = nb_odd * QK_K;
                    std::vector<float> f32((size_t) nc_c14 * K_c14);
                    for (size_t i = 0; i < f32.size(); ++i) {
                        const float rs = 0.5f + 0.25f * (float) ((i / K_c14) % 5);
                        f32[i] = (float) (((int) ((i * 11 + rng()) % 3)) - 1) * rs;
                    }
                    std::vector<block_tq2_0> raw((size_t) nc_c14 * nb_odd), rt(raw.size());
                    ggml_get_type_traits(GGML_TYPE_TQ2_0)->from_float_ref(f32.data(), raw.data(), (int64_t) nc_c14 * K_c14);
                    std::vector<uint8_t> c14_buf(32 + (size_t) (nc_c14 / 16) * nb_odd * sizeof(block_tq2_0_c14x16), 0xA5);
                    auto * c14 = (block_tq2_0_c14x16 *) (c14_buf.data() + 16);
                    for (int r = 0; r < nc_c14; r += 16)
                        for (int l = 0; l < nb_odd; ++l)
                            wukong_pack_tq2_0_c14x16(&raw[(size_t) r * nb_odd + l], nb_odd, &c14[(size_t) (r / 16) * nb_odd + l]);
                    check_sentinel(c14_buf, "tq2_0_c14x16");
                    for (int r = 0; r < nc_c14; r += 16)
                        for (int l = 0; l < nb_odd; ++l)
                            wukong_unpack_tq2_0_c14x16(&c14[(size_t) (r / 16) * nb_odd + l], &rt[(size_t) r * nb_odd + l], nb_odd);
                    if (std::memcmp(raw.data(), rt.data(), raw.size() * sizeof(block_tq2_0)) != 0) {
                        ++failures; std::fprintf(stderr, "  tq2_0_c14x16 roundtrip mismatch nb=%d nc=%d\n", nb_odd, nc_c14);
                    }
                }
            }
        }
    }

    // 2. Adversarial -128 q8_0/q8_K + code=3 (+2) + K=256 (+32768 int16 flush boundary) + C-14 antipodal f(-w) = -f(w) parity
    {
        // 2a. Verify c14_build_lut == c14_build_lut_geo bit-for-bit on extreme -128 / +127 / 0 activations
        {
            std::vector<block_q8_0> q8_ext(4);
            std::vector<block_q8_K> q8k_ext(2);
            for (int b = 0; b < 4; ++b) {
                q8_ext[b].d = ggml_fp32_to_fp16(0.125f);
                for (int j = 0; j < QK8_0; ++j) {
                    q8_ext[b].qs[j] = (b == 0) ? (int8_t) -128 : (b == 1 ? (int8_t) 127 : (int8_t) ((j & 1) ? -128 : 127));
                }
            }
            for (int b = 0; b < 2; ++b) {
                q8k_ext[b].d = 0.125f;
                for (int j = 0; j < QK_K; ++j) {
                    q8k_ext[b].qs[j] = (b == 0) ? (int8_t) -128 : (int8_t) ((j % 3 == 0) ? -128 : ((j % 3 == 1) ? 127 : 0));
                }
            }
            std::vector<wukong_c14_triplet_lut> lut_std(44), lut_geo(44);
            wukong_c14_build_lut_q8_0(q8_ext.data(), 4, lut_std.data());
            wukong_c14_build_lut_q8_0_geo(q8_ext.data(), 4, lut_geo.data());
            if (std::memcmp(lut_std.data(), lut_geo.data(), lut_std.size() * sizeof(wukong_c14_triplet_lut)) != 0) {
                ++failures; std::fprintf(stderr, "  c14_build_lut_q8_0 vs _geo mismatch\n");
            }
            std::vector<wukong_c14_triplet_lut> klut_std(172), klut_geo(172);
            wukong_c14_build_lut_q8_K(q8k_ext.data(), 2, klut_std.data());
            wukong_c14_build_lut_q8_K_geo(q8k_ext.data(), 2, klut_geo.data());
            if (std::memcmp(klut_std.data(), klut_geo.data(), klut_std.size() * sizeof(wukong_c14_triplet_lut)) != 0) {
                ++failures; std::fprintf(stderr, "  c14_build_lut_q8_K vs _geo mismatch\n");
            }
        }
        const int K = 256, nc = 16;
        std::vector<block_q8_0> adv_q8_0(K / QK8_0);
        std::vector<block_q8_K> adv_q8_K(K / QK_K);
        for (int b = 0; b < K / QK8_0; ++b) {
            adv_q8_0[b].d = ggml_fp32_to_fp16(0.125f);
            for (int j = 0; j < QK8_0; ++j) adv_q8_0[b].qs[j] = (j % 3 == 0) ? -128 : 127;
        }
        adv_q8_K[0].d = 0.125f;
        for (int g = 0; g < 16; ++g) {
            int16_t bs = 0;
            for (int j = 0; j < 16; ++j) {
                const int idx = g * 16 + j;
                const int8_t val = -128; // worst-case all -128 -> -1*-128*256 = +32768
                adv_q8_K[0].qs[idx] = val;
                bs += val;
            }
            adv_q8_K[0].bsums[g] = bs;
        }

        // Check PTQ1_0 & TQ1_0 & TQ2_0 & Q2_0 & PQ2_0 vec_dot + Strategy A/B/C vs generic
        const ggml_type types[5] = { GGML_TYPE_Q2_0, GGML_TYPE_PQ2_0, GGML_TYPE_TQ2_0, GGML_TYPE_PTQ1_0, GGML_TYPE_TQ1_0 };
        for (ggml_type tp : types) {
            const auto * traits = ggml_get_type_traits(tp);
            const auto * cpu_tr = ggml_get_type_traits_cpu(tp);
            const bool is_q8k = (tp == GGML_TYPE_TQ1_0 || tp == GGML_TYPE_TQ2_0);
            const bool is_4lvl = (tp == GGML_TYPE_Q2_0 || tp == GGML_TYPE_PQ2_0);
            std::vector<float> f32((size_t) nc * K);
            for (size_t i = 0; i < f32.size(); ++i) {
                if (is_4lvl) f32[i] = (i < (size_t) K) ? 2.0f : (float) (((int)(i % 4)) - 1);
                else         f32[i] = (i < (size_t) K) ? -1.0f : (float) (((int)(i % 3)) - 1);
            }
            const size_t row_sz = ggml_row_size(tp, K);
            std::vector<uint8_t> w_raw((size_t) nc * row_sz);
            traits->from_float_ref(f32.data(), w_raw.data(), (int64_t) nc * K);

            std::vector<float> ref_dot(nc);
            wt_set_env("BEEHIVE_TERNARY_MODE", "generic");
            for (int r = 0; r < nc; ++r) {
                cpu_tr->vec_dot(K, &ref_dot[r], 0, w_raw.data() + (size_t) r * row_sz, 0,
                                is_q8k ? (const void *) adv_q8_K.data() : (const void *) adv_q8_0.data(), 0, 1);
            }

            const char * modes[3] = { "a", "b", "c" };
            for (const char * m : modes) {
                wt_set_env("BEEHIVE_TERNARY_MODE", m);
                wt_set_env("GGML_WUKONG_TERNARY", "auto");
                for (int r = 0; r < nc; ++r) {
                    float got = 0.0f;
                    cpu_tr->vec_dot(K, &got, 0, w_raw.data() + (size_t) r * row_sz, 0,
                                    is_q8k ? (const void *) adv_q8_K.data() : (const void *) adv_q8_0.data(), 0, 1);
                    float wa = 0, wr = 0;
                    if (!close_enough(got, ref_dot[r], 1e-4f * (1.0f + std::fabs(ref_dot[r])), wa, wr)) {
                        ++failures;
                        std::fprintf(stderr, "  adv vec_dot mismatch type=%s mode=%s r=%d got=%.6g ref=%.6g\n",
                                     ggml_type_name(tp), m, r, got, ref_dot[r]);
                    }
                }
            }

            // Also verify Strategy C x16 LUT kernel directly against ref_dot on adversarial -128
            wt_set_env("BEEHIVE_TERNARY_MODE", "c");
            std::vector<float> got_c(nc, 0.0f);
            if (tp == GGML_TYPE_PTQ1_0) {
                const int nb = K / QK_PTQ1_0;
                std::vector<block_ptq1_0_c27x16> wx(nb);
                for (int l = 0; l < nb; ++l) wukong_pack_ptq1_0_c27x16(((const block_ptq1_0 *) w_raw.data()) + l, nb, &wx[l]);
                std::vector<wukong_c27_triplet_lut> lut(nb * 44);
                wukong_c27_build_lut_q8_0(adv_q8_0.data(), K / QK8_0, lut.data());
                wukong_c27_gemv_ptq1_0_x16(K, got_c.data(), wx.data(), adv_q8_0.data(), lut.data(), nc);
            } else if (tp == GGML_TYPE_TQ1_0) {
                const int nb = K / QK_K;
                std::vector<block_tq1_0_c27x16> wx(nb);
                for (int l = 0; l < nb; ++l) wukong_pack_tq1_0_c27x16(((const block_tq1_0 *) w_raw.data()) + l, nb, &wx[l]);
                std::vector<wukong_c27_triplet_lut> lut(nb * 86);
                wukong_c27_build_lut_q8_K(adv_q8_K.data(), nb, lut.data());
                wukong_c27_gemv_tq1_0_x16(K, got_c.data(), wx.data(), adv_q8_K.data(), lut.data(), nc);
            } else if (tp == GGML_TYPE_Q2_0) {
                const int nb = K / QK2_0;
                std::vector<block_q2_0_c16x16> wx(nb);
                for (int l = 0; l < nb; ++l) wukong_pack_q2_0_c16x16(((const block_q2_0 *) w_raw.data()) + l, nb, &wx[l]);
                std::vector<wukong_c16_pair_lut> lut(nb * 32);
                wukong_c16_build_lut_q8_0(adv_q8_0.data(), K / QK8_0, lut.data());
                wukong_c16_gemv_q2_0_x16(K, got_c.data(), wx.data(), adv_q8_0.data(), lut.data(), nc);
            } else if (tp == GGML_TYPE_PQ2_0) {
                const int nb = K / QK_PQ2_0;
                std::vector<block_pq2_0_c16x16> wx(nb);
                for (int l = 0; l < nb; ++l) wukong_pack_pq2_0_c16x16(((const block_pq2_0 *) w_raw.data()) + l, nb, &wx[l]);
                std::vector<wukong_c16_pair_lut> lut(nb * 64);
                wukong_c16_build_lut_q8_0(adv_q8_0.data(), K / QK8_0, lut.data());
                wukong_c16_gemv_pq2_0_x16(K, got_c.data(), wx.data(), adv_q8_0.data(), lut.data(), nc);
            } else {
                const int nb = K / QK_K;
                std::vector<block_tq2_0_c16x16> wx(nb);
                for (int l = 0; l < nb; ++l) wukong_pack_tq2_0_c16x16(((const block_tq2_0 *) w_raw.data()) + l, nb, &wx[l]);
                std::vector<wukong_c16_pair_lut> lut(nb * 128);
                wukong_c16_build_lut_q8_K(adv_q8_K.data(), nb, lut.data());
                wukong_c16_gemv_tq2_0_x16(K, got_c.data(), wx.data(), adv_q8_K.data(), lut.data(), nc);
            }
            for (int r = 0; r < nc; ++r) {
                float wa = 0, wr = 0;
                if (!close_enough(got_c[r], ref_dot[r], 1e-4f * (1.0f + std::fabs(ref_dot[r])), wa, wr)) {
                    ++failures;
                    std::fprintf(stderr, "  adv C-x16 mismatch type=%s r=%d got=%.6g ref=%.6g\n",
                                 ggml_type_name(tp), r, got_c[r], ref_dot[r]);
                }
            }

            // Verify all C-14 variants directly + antipodal f(-w) = -f(w) on -128 extreme activations
            if (tp == GGML_TYPE_PTQ1_0 || tp == GGML_TYPE_TQ1_0 || tp == GGML_TYPE_TQ2_0) {
                std::vector<float> f32_neg((size_t) nc * K);
                for (size_t i = 0; i < f32.size(); ++i) f32_neg[i] = -f32[i];
                std::vector<uint8_t> w_neg((size_t) nc * row_sz);
                traits->from_float_ref(f32_neg.data(), w_neg.data(), (int64_t) nc * K);

                if (tp == GGML_TYPE_PTQ1_0) {
                    const int nb = K / QK_PTQ1_0;
                    std::vector<block_ptq1_0_c14x16> wx(nb), wx_neg(nb);
                    for (int l = 0; l < nb; ++l) {
                        wukong_pack_ptq1_0_c14x16(((const block_ptq1_0 *) w_raw.data()) + l, nb, &wx[l]);
                        wukong_pack_ptq1_0_c14x16(((const block_ptq1_0 *) w_neg.data()) + l, nb, &wx_neg[l]);
                    }
                    std::vector<wukong_c14_triplet_lut> lut(nb * 44);
                    wukong_c14_build_lut_q8_0_geo(adv_q8_0.data(), K / QK8_0, lut.data());
                    std::vector<float> g_ps(nc), g_xr(nc), g_cm(nc), g_ge(nc), g_neg(nc);
                    wukong_c14_psignw_gemv_ptq1_0_x16(K, g_ps.data(), wx.data(), adv_q8_0.data(), lut.data(), nc);
                    wukong_c14_xor_gemv_ptq1_0_x16   (K, g_xr.data(), wx.data(), adv_q8_0.data(), lut.data(), nc);
                    wukong_c14_vpcmov_gemv_ptq1_0_x16(K, g_cm.data(), wx.data(), adv_q8_0.data(), lut.data(), nc);
                    wukong_c14_geo_gemv_ptq1_0_x16   (K, g_ge.data(), wx.data(), adv_q8_0.data(), nc);
                    wukong_c14_xor_gemv_ptq1_0_x16   (K, g_neg.data(), wx_neg.data(), adv_q8_0.data(), lut.data(), nc);
                    for (int r = 0; r < nc; ++r) {
                        float wa = 0, wr = 0;
                        const float tol = 1e-4f * (1.0f + std::fabs(ref_dot[r]));
                        if (!close_enough(g_ps[r], ref_dot[r], tol, wa, wr) ||
                            !close_enough(g_xr[r], ref_dot[r], tol, wa, wr) ||
                            !close_enough(g_cm[r], ref_dot[r], tol, wa, wr) ||
                            !close_enough(g_ge[r], ref_dot[r], tol, wa, wr) ||
                            !close_enough(g_neg[r], -ref_dot[r], tol, wa, wr)) {
                            ++failures;
                            std::fprintf(stderr, "  adv C-14 PTQ1_0 mismatch r=%d ref=%.6g ps=%.6g xr=%.6g cm=%.6g ge=%.6g neg=%.6g\n",
                                         r, ref_dot[r], g_ps[r], g_xr[r], g_cm[r], g_ge[r], g_neg[r]);
                        }
                    }
                } else if (tp == GGML_TYPE_TQ1_0) {
                    const int nb = K / QK_K;
                    std::vector<block_tq1_0_c14x16> wx(nb), wx_neg(nb);
                    for (int l = 0; l < nb; ++l) {
                        wukong_pack_tq1_0_c14x16(((const block_tq1_0 *) w_raw.data()) + l, nb, &wx[l]);
                        wukong_pack_tq1_0_c14x16(((const block_tq1_0 *) w_neg.data()) + l, nb, &wx_neg[l]);
                    }
                    std::vector<wukong_c14_triplet_lut> lut(nb * 86);
                    wukong_c14_build_lut_q8_K_geo(adv_q8_K.data(), nb, lut.data());
                    std::vector<float> g_ps(nc), g_xr(nc), g_cm(nc), g_ge(nc), g_neg(nc);
                    wukong_c14_psignw_gemv_tq1_0_x16(K, g_ps.data(), wx.data(), adv_q8_K.data(), lut.data(), nc);
                    wukong_c14_xor_gemv_tq1_0_x16   (K, g_xr.data(), wx.data(), adv_q8_K.data(), lut.data(), nc);
                    wukong_c14_vpcmov_gemv_tq1_0_x16(K, g_cm.data(), wx.data(), adv_q8_K.data(), lut.data(), nc);
                    wukong_c14_geo_gemv_tq1_0_x16   (K, g_ge.data(), wx.data(), adv_q8_K.data(), nc);
                    wukong_c14_xor_gemv_tq1_0_x16   (K, g_neg.data(), wx_neg.data(), adv_q8_K.data(), lut.data(), nc);
                    for (int r = 0; r < nc; ++r) {
                        float wa = 0, wr = 0;
                        const float tol = 1e-4f * (1.0f + std::fabs(ref_dot[r]));
                        if (!close_enough(g_ps[r], ref_dot[r], tol, wa, wr) ||
                            !close_enough(g_xr[r], ref_dot[r], tol, wa, wr) ||
                            !close_enough(g_cm[r], ref_dot[r], tol, wa, wr) ||
                            !close_enough(g_ge[r], ref_dot[r], tol, wa, wr) ||
                            !close_enough(g_neg[r], -ref_dot[r], tol, wa, wr)) {
                            ++failures;
                            std::fprintf(stderr, "  adv C-14 TQ1_0 mismatch r=%d ref=%.6g ps=%.6g xr=%.6g cm=%.6g ge=%.6g neg=%.6g\n",
                                         r, ref_dot[r], g_ps[r], g_xr[r], g_cm[r], g_ge[r], g_neg[r]);
                        }
                    }
                } else {
                    const int nb = K / QK_K;
                    std::vector<block_tq2_0_c14x16> wx(nb), wx_neg(nb);
                    for (int l = 0; l < nb; ++l) {
                        wukong_pack_tq2_0_c14x16(((const block_tq2_0 *) w_raw.data()) + l, nb, &wx[l]);
                        wukong_pack_tq2_0_c14x16(((const block_tq2_0 *) w_neg.data()) + l, nb, &wx_neg[l]);
                    }
                    std::vector<wukong_c14_triplet_lut> lut(nb * 86);
                    wukong_c14_build_lut_q8_K_geo(adv_q8_K.data(), nb, lut.data());
                    std::vector<float> g_ps(nc), g_xr(nc), g_cm(nc), g_ge(nc), g_neg(nc);
                    wukong_c14_psignw_gemv_tq2_0_x16(K, g_ps.data(), wx.data(), adv_q8_K.data(), lut.data(), nc);
                    wukong_c14_xor_gemv_tq2_0_x16   (K, g_xr.data(), wx.data(), adv_q8_K.data(), lut.data(), nc);
                    wukong_c14_vpcmov_gemv_tq2_0_x16(K, g_cm.data(), wx.data(), adv_q8_K.data(), lut.data(), nc);
                    wukong_c14_geo_gemv_tq2_0_x16   (K, g_ge.data(), wx.data(), adv_q8_K.data(), nc);
                    wukong_c14_xor_gemv_tq2_0_x16   (K, g_neg.data(), wx_neg.data(), adv_q8_K.data(), lut.data(), nc);
                    for (int r = 0; r < nc; ++r) {
                        float wa = 0, wr = 0;
                        const float tol = 1e-4f * (1.0f + std::fabs(ref_dot[r]));
                        if (!close_enough(g_ps[r], ref_dot[r], tol, wa, wr) ||
                            !close_enough(g_xr[r], ref_dot[r], tol, wa, wr) ||
                            !close_enough(g_cm[r], ref_dot[r], tol, wa, wr) ||
                            !close_enough(g_ge[r], ref_dot[r], tol, wa, wr) ||
                            !close_enough(g_neg[r], -ref_dot[r], tol, wa, wr)) {
                            ++failures;
                            std::fprintf(stderr, "  adv C-14 TQ2_0 mismatch r=%d ref=%.6g ps=%.6g xr=%.6g cm=%.6g ge=%.6g neg=%.6g\n",
                                         r, ref_dot[r], g_ps[r], g_xr[r], g_cm[r], g_ge[r], g_neg[r]);
                        }
                    }
                }
            } else {
                // Q2_0 and PQ2_0 MUST NEVER use C-14 antipodal symmetry (must still preserve +2)
                for (const char * c14m : { "c14", "c14_xor", "c14_vpcmov", "c14_geo" }) {
                    wt_set_env("BEEHIVE_TERNARY_MODE", c14m);
                    if (ggml_beehive_get_ternary_mode_for_type(tp) != BEEHIVE_TERNARY_A) {
                        ++failures;
                        std::fprintf(stderr, "  SECURITY/CORRECTNESS: %s returned non-A mode for %s under %s\n",
                                     ggml_type_name(tp), ggml_type_name(tp), c14m);
                    }
                }
            }
        }
    }

    // 3. Full ggml graph CPU_REPACK parity (MUL_MAT nr=1,4,5; odd nc=13,17,29,32,64; K=256,512) + to_native
    {
        ggml_backend_t cpu_backend = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(cpu_backend, 4);
        ggml_backend_buffer_type_t repack_buft = ggml_backend_cpu_repack_buffer_type();

        const ggml_type types[5] = { GGML_TYPE_Q2_0, GGML_TYPE_PQ2_0, GGML_TYPE_TQ2_0, GGML_TYPE_PTQ1_0, GGML_TYPE_TQ1_0 };
        const int ncs[7] = { 13, 16, 17, 20, 32, 48, 64 };
        const int nrs[5] = { 1, 4, 5, 8, 9 };

        for (ggml_type tp : types) {
            const int K_list[2] = {
                (tp == GGML_TYPE_TQ1_0 || tp == GGML_TYPE_TQ2_0) ? 512 : 256,
                (tp == GGML_TYPE_TQ1_0 || tp == GGML_TYPE_TQ2_0) ? 768 : (tp == GGML_TYPE_Q2_0 ? 192 : 384), // odd nb=3
            };
            const auto * traits = ggml_get_type_traits(tp);
            const bool is_4lvl = (tp == GGML_TYPE_Q2_0 || tp == GGML_TYPE_PQ2_0);

            for (int K : K_list) {
            for (int nc : ncs) {
                std::vector<float> w_f32((size_t) nc * K);
                for (size_t i = 0; i < w_f32.size(); ++i) {
                    const float rs = 0.3f + 0.1f * (float) ((i / K) % 7);
                    w_f32[i] = is_4lvl ? (float) (((int) ((i * 7 + rng()) % 4)) - 1) * rs
                                       : (float) (((int) ((i * 5 + rng()) % 3)) - 1) * rs;
                }
                const size_t w_bytes = ggml_row_size(tp, K) * (size_t) nc;
                std::vector<uint8_t> w_raw(w_bytes);
                traits->from_float_ref(w_f32.data(), w_raw.data(), (int64_t) nc * K);

                for (int nr : nrs) {
                    std::vector<float> act_f32((size_t) nr * K);
                    for (size_t i = 0; i < act_f32.size(); ++i) {
                        act_f32[i] = std::sin((float) (i + 1) * 0.037f) * 0.6f;
                    }

                    auto run_graph = [&](const char * tmode, const char * trep, bool want_repack, std::vector<float> & out, bool check_rt) {
                        wt_set_env("BEEHIVE_TERNARY_MODE", tmode);
                        wt_set_env("GGML_WUKONG_TERNARY", trep);
                        ggml_init_params gp = { 1024 * 1024, nullptr, true };
                        ggml_context * ctx = ggml_init(gp);
                        ggml_tensor * w_t = ggml_new_tensor_2d(ctx, tp, K, nc);
                        ggml_tensor * a_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, nr);
                        ggml_tensor * c_t = ggml_mul_mat(ctx, w_t, a_t);

                        const bool is_base3 = (tp == GGML_TYPE_PTQ1_0 || tp == GGML_TYPE_TQ1_0);
                        const bool can_repack = want_repack && (ggml_cpu_has_ssse3() || ggml_cpu_has_xop()) && (nc % 4 == 0) &&
                            (std::strcmp(tmode, "auto") == 0 ||
                             std::strncmp(tmode, "c14", 3) == 0 ||
                             (is_base3 ? (std::strcmp(tmode, "a") != 0) : (std::strcmp(tmode, "b") != 0)));
                        ggml_backend_buffer_type_t w_buft = can_repack ? repack_buft : ggml_backend_cpu_buffer_type();
                        ggml_backend_buffer_t w_buf = ggml_backend_buft_alloc_buffer(
                            w_buft, ggml_backend_buft_get_alloc_size(w_buft, w_t));
                        if (w_buf->iface.init_tensor) {
                            w_buf->iface.init_tensor(w_buf, w_t);
                        }
                        if (can_repack && w_t->extra == nullptr) {
                            ++failures;
                            std::fprintf(stderr, "  expected CPU_REPACK traits for type=%s mode=%s rep=%s nc=%d\n",
                                         ggml_type_name(tp), tmode, trep, nc);
                        }
                        w_t->data = ggml_backend_buffer_get_base(w_buf);
                        w_t->buffer = w_buf;

                        ggml_backend_buffer_t act_buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
                        ggml_backend_tensor_set(w_t, w_raw.data(), 0, w_bytes);
                        ggml_backend_tensor_set(a_t, act_f32.data(), 0, act_f32.size() * sizeof(float));

                        if (check_rt && can_repack) {
                            std::vector<uint8_t> rt(w_bytes, 0);
                            ggml_backend_tensor_get(w_t, rt.data(), 0, w_bytes);
                            if (std::memcmp(w_raw.data(), rt.data(), w_bytes) != 0) {
                                ++failures;
                                std::fprintf(stderr, "  CPU_REPACK to_native mismatch type=%s mode=%s nc=%d K=%d\n",
                                             ggml_type_name(tp), tmode, nc, K);
                            }
                        }

                        ggml_cgraph * gf = ggml_new_graph(ctx);
                        ggml_build_forward_expand(gf, c_t);
                        ggml_backend_graph_compute(cpu_backend, gf);

                        out.resize((size_t) nc * nr);
                        ggml_backend_tensor_get(c_t, out.data(), 0, out.size() * sizeof(float));

                        ggml_backend_buffer_free(act_buf);
                        ggml_backend_buffer_free(w_buf);
                        ggml_free(ctx);
                    };

                    std::vector<float> ref_out;
                    run_graph("generic", "off", false, ref_out, false);

                    struct strat_cfg { const char * mode; const char * rep; bool repack; const char * vphadd; };
                    const strat_cfg cfgs[11] = {
                        { "auto",       "auto", true,  "0" },
                        { "a",          "off",  false, "0" },
                        { "a",          "4x4",  true,  "0" },
                        { "a",          "4x4",  true,  "1" },
                        { "a",          "4x8",  true,  "0" },
                        { "b",          "4x4",  true,  "0" },
                        { "c",          "x16",  true,  "0" },
                        { "c14",        "x16",  true,  "0" },
                        { "c14_xor",    "x16",  true,  "0" },
                        { "c14_vpcmov", "x16",  true,  "0" },
                        { "c14_geo",    "x16",  true,  "0" },
                    };
                    for (const auto & sc : cfgs) {
                        wt_set_env("BEEHIVE_WUKONG_VPHADDWD", sc.vphadd);
                        std::vector<float> got_out;
                        run_graph(sc.mode, sc.rep, sc.repack, got_out, nr == 1 && sc.repack);
                        for (size_t i = 0; i < ref_out.size(); ++i) {
                            float wa = 0, wr = 0;
                            if (!close_enough(got_out[i], ref_out[i], 5e-3f * (1.0f + std::fabs(ref_out[i])), wa, wr)) {
                                ++failures;
                                std::fprintf(stderr, "  graph parity mismatch type=%s mode=%s rep=%s vph=%s nc=%d nr=%d K=%d i=%zu got=%.6g ref=%.6g\n",
                                             ggml_type_name(tp), sc.mode, sc.rep, sc.vphadd, nc, nr, K, i, got_out[i], ref_out[i]);
                                break;
                            }
                        }
                    }
                    wt_set_env("BEEHIVE_WUKONG_VPHADDWD", "0");
                }
            }
            }
        }
        ggml_backend_free(cpu_backend);
    }

    wt_set_env("BEEHIVE_TERNARY_MODE", "auto");
    wt_set_env("GGML_WUKONG_TERNARY", "auto");
    std::printf("  Ternary/2-bit Strategies A/B/C + lossless to_native + adversarial tests: %s\n",
                failures == 0 ? "OK" : "FAILED");
    std::fflush(stdout);
    return failures;
}

static int test_supertile_roundtrip_and_parity() {
    int failures = 0;
    ggml_backend_t cpu_backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu_backend, 4);
    ggml_backend_buffer_type_t repack_buft = ggml_backend_cpu_repack_buffer_type();

    struct case_cfg {
        ggml_type tp;
        int K;
        int N;
        const char * ternary_mode;
        const char * ternary_repack;
    };
    const case_cfg cases[] = {
        { GGML_TYPE_PTQ1_0, 256, 64,  "c", "x16" },
        { GGML_TYPE_PTQ1_0, 512, 128, "c", "x16" },
        { GGML_TYPE_PQ2_0,  256, 64,  "c", "x16" },
        { GGML_TYPE_PQ2_0,  256, 64,  "a", "4x4" },
        { GGML_TYPE_Q2_0,   256, 64,  "c", "x16" },
        { GGML_TYPE_Q2_0,   256, 64,  "a", "4x4" },
        { GGML_TYPE_Q4_K,   512, 64,  "a", "auto" },
        { GGML_TYPE_Q4_K,   512, 40,  "a", "auto" },
        { GGML_TYPE_Q6_K,   512, 64,  "a", "auto" },
        { GGML_TYPE_Q6_K,   512, 45,  "a", "auto" },
    };

    const int nrs[3] = { 1, 4, 5 };
    wt_set_env("BEEHIVE_DENSE_SUPERTILE", "1");

    for (const auto & tc : cases) {
        const auto * traits = ggml_get_type_traits(tc.tp);
        std::vector<float> fw((size_t) tc.N * tc.K);
        for (size_t i = 0; i < fw.size(); ++i) {
            if (tc.tp == GGML_TYPE_PTQ1_0) {
                fw[i] = (float) (((int) ((i * 7 + 3) % 3)) - 1) * (0.25f + 0.05f * (float)(i % 5));
            } else if (tc.tp == GGML_TYPE_PQ2_0 || tc.tp == GGML_TYPE_Q2_0) {
                fw[i] = (float) (((int) ((i * 5 + 1) % 4)) - 1) * 0.25f;
            } else {
                fw[i] = std::sin((float) (i % 97) * 0.13f) * 0.5f;
            }
        }
        const size_t w_nbytes = (size_t) tc.N * ggml_row_size(tc.tp, tc.K);
        std::vector<uint8_t> w_raw(w_nbytes);
        traits->from_float_ref(fw.data(), w_raw.data(), (int64_t) tc.N * tc.K);

        auto run_layout = [&](const char * phys_mode, int nr, std::vector<float> & out_mul, std::vector<float> & out_rows) -> bool {
            wt_set_env("BEEHIVE_PHYS_LAYOUT", phys_mode);
            wt_set_env("BEEHIVE_TERNARY_MODE", tc.ternary_mode);
            wt_set_env("GGML_WUKONG_TERNARY", tc.ternary_repack);
            ggml_topology_reset_phys_policy_for_test();

            struct ggml_init_params gp = { ggml_tensor_overhead() * 16 + 4 * 1024 * 1024, nullptr, true };
            struct ggml_context * wctx = ggml_init(gp);
            struct ggml_tensor * w = ggml_new_tensor_2d(wctx, tc.tp, tc.K, tc.N);
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, repack_buft);
            if (!w->extra) {
                ggml_backend_buffer_free(wbuf);
                ggml_free(wctx);
                return false;
            }
            ggml_backend_tensor_set(w, w_raw.data(), 0, w_nbytes);

            // 1. Verify bit-exact to_native() roundtrip via ggml_backend_tensor_get
            std::vector<uint8_t> rt(w_nbytes, 0xCC);
            ggml_backend_tensor_get(w, rt.data(), 0, w_nbytes);
            if (std::memcmp(rt.data(), w_raw.data(), w_nbytes) != 0) {
                ++failures;
                std::fprintf(stderr, "  to_native bit-exact mismatch type=%s K=%d N=%d phys=%s\n",
                             ggml_type_name(tc.tp), tc.K, tc.N, phys_mode);
            }

            // 2. Verify MUL_MAT (GEMV nr=1 & GEMM nr=5)
            struct ggml_context * gctx = ggml_init(gp);
            struct ggml_tensor * act = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, tc.K, nr);
            struct ggml_tensor * res = ggml_mul_mat(gctx, w, act);
            struct ggml_tensor * row_ids = nullptr;
            struct ggml_tensor * rows_out = nullptr;
            const int32_t ids_arr[4] = { 0, 17, tc.N - 2, tc.N - 1 };
            if (tc.tp == GGML_TYPE_Q6_K) {
                row_ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 4);
                rows_out = ggml_get_rows(gctx, w, row_ids);
            }
            ggml_backend_buffer_t act_buf = ggml_backend_alloc_ctx_tensors(gctx, cpu_backend);
            std::vector<float> fa((size_t) nr * tc.K);
            for (size_t i = 0; i < fa.size(); ++i) {
                fa[i] = std::cos((float) (i % 71) * 0.09f) * 0.75f;
            }
            ggml_backend_tensor_set(act, fa.data(), 0, fa.size() * sizeof(float));
            if (row_ids) {
                ggml_backend_tensor_set(row_ids, ids_arr, 0, sizeof(ids_arr));
            }

            struct ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, res);
            if (rows_out) {
                ggml_build_forward_expand(gf, rows_out);
            }
            ggml_backend_graph_compute(cpu_backend, gf);

            out_mul.resize((size_t) nr * tc.N);
            ggml_backend_tensor_get(res, out_mul.data(), 0, out_mul.size() * sizeof(float));
            if (rows_out) {
                out_rows.resize((size_t) 4 * tc.K);
                ggml_backend_tensor_get(rows_out, out_rows.data(), 0, out_rows.size() * sizeof(float));
            }

            ggml_backend_buffer_free(act_buf);
            ggml_free(gctx);
            ggml_backend_buffer_free(wbuf);
            ggml_free(wctx);
            return true;
        };

        for (int nr : nrs) {
            std::vector<float> off_mul, off_rows, nd_mul, nd_rows;
            if (!run_layout("off",  nr, off_mul, off_rows) ||
                !run_layout("auto", nr, nd_mul,  nd_rows)) {
                continue;
            }
            for (size_t i = 0; i < off_mul.size(); ++i) {
                float wa = 0, wr = 0;
                if (!close_enough(nd_mul[i], off_mul[i], 1e-4f * (1.0f + std::fabs(off_mul[i])), wa, wr)) {
                    ++failures;
                    std::fprintf(stderr, "  supertile MUL_MAT mismatch type=%s K=%d N=%d nr=%d idx=%zu got=%.6g ref=%.6g\n",
                                 ggml_type_name(tc.tp), tc.K, tc.N, nr, i, nd_mul[i], off_mul[i]);
                    break;
                }
            }
            for (size_t i = 0; i < off_rows.size(); ++i) {
                if (nd_rows[i] != off_rows[i]) {
                    ++failures;
                    std::fprintf(stderr, "  supertile GET_ROWS mismatch type=%s N=%d idx=%zu got=%.6g ref=%.6g\n",
                                 ggml_type_name(tc.tp), tc.N, i, nd_rows[i], off_rows[i]);
                    break;
                }
            }
        }
    }

    // Direct Q4_Kx4 & Q6_Kx4 st8 super-tile kernel parity (runs unconditionally on all x86 hosts)
    {
        const int K = 512;
        const int N = 64;
        const int nb = K / QK_K;
        const int nr_gemm = 4;
        std::mt19937 rng_st8(20261206u);

        std::vector<block_q8_K> a_q8k((size_t) nb);
        std::vector<block_q8_Kx4> a_q8kx4((size_t) nb);
        for (auto & a : a_q8k) {
            a.d = ((int) (rng_st8() % 15) + 1) * 0.03f;
            for (int i = 0; i < QK_K; ++i) a.qs[i] = (int8_t) ((int) (rng_st8() % 256) - 128);
            for (int i = 0; i < QK_K / 16; ++i) {
                int sum = 0;
                for (int k = 0; k < 16; ++k) sum += a.qs[i * 16 + k];
                a.bsums[i] = (int16_t) sum;
            }
        }
        for (auto & a : a_q8kx4) {
            for (int m = 0; m < 4; ++m) a.d[m] = ((int) (rng_st8() % 15) + 1) * 0.03f;
            for (size_t i = 0; i < sizeof(a.qs); ++i) a.qs[i] = (int8_t) ((int) (rng_st8() % 256) - 128);
            std::memset(a.bsums, 0, sizeof(a.bsums));
            for (int sb = 0; sb < 4; ++sb) {
                for (int b16 = 0; b16 < 4; ++b16) {
                    for (int sub = 0; sub < 4; ++sub) {
                        for (int m = 0; m < 4; ++m) {
                            for (int i = 0; i < 4; ++i) {
                                a.bsums[sb * 16 + m * 4 + b16] += a.qs[sb * 256 + (b16 * 4 + sub) * 16 + m * 4 + i];
                            }
                        }
                    }
                }
            }
        }

        // Q4_Kx4 flat vs st8
        {
            std::vector<block_q4_Kx4> flat((size_t) (N / 4) * nb);
            std::vector<block_q4_Kx4> st8((size_t) (N / 4) * nb);
            for (int g = 0; g < N / 4; ++g) {
                for (int l = 0; l < nb; ++l) {
                    block_q4_Kx4 blk {};
                    for (int m = 0; m < 4; ++m) {
                        blk.d[m]    = GGML_FP32_TO_FP16(((int) (rng_st8() % 15) + 1) * 0.02f);
                        blk.dmin[m] = GGML_FP32_TO_FP16(((int) (rng_st8() % 15) + 1) * 0.01f);
                    }
                    for (size_t i = 0; i < sizeof(blk.scales); ++i) blk.scales[i] = (uint8_t) (rng_st8() & 0xFFu);
                    for (size_t i = 0; i < sizeof(blk.qs); ++i) blk.qs[i] = (uint8_t) (rng_st8() & 0xFFu);
                    flat[(size_t) g * nb + l] = blk;
                    const int st = g / 8, pi = g % 8;
                    st8[((size_t) st * nb + l) * 8 + pi] = blk;
                }
            }
            std::vector<float> s_flat_v(N, 0.0f), s_st8_v(N, 0.0f);
            ggml_gemv_q4_K_4x4_q8_K(K, s_flat_v.data(), N, flat.data(), a_q8k.data(), 1, N);
            wukong_gemv_q4_K_4x4_st8_q8_K(K, s_st8_v.data(), N, st8.data(), a_q8k.data(), 1, N, 1);
            for (int i = 0; i < N; ++i) {
                float wa = 0, wr = 0;
                if (!close_enough(s_st8_v[i], s_flat_v[i], 1e-3f * (1.0f + std::fabs(s_flat_v[i])), wa, wr)) {
                    ++failures;
                    std::fprintf(stderr, "  direct Q4_K_4x4_st8 GEMV mismatch i=%d got=%.6g ref=%.6g\n", i, s_st8_v[i], s_flat_v[i]);
                    break;
                }
            }
            std::vector<float> s_flat_m((size_t) nr_gemm * N, 0.0f), s_st8_m((size_t) nr_gemm * N, 0.0f);
            ggml_gemm_q4_K_4x4_q8_K(K, s_flat_m.data(), N, flat.data(), a_q8kx4.data(), nr_gemm, N);
            wukong_gemm_q4_K_4x4_st8_q8_K(K, s_st8_m.data(), N, st8.data(), a_q8kx4.data(), nr_gemm, N);
            for (size_t i = 0; i < s_flat_m.size(); ++i) {
                float wa = 0, wr = 0;
                if (!close_enough(s_st8_m[i], s_flat_m[i], 1e-3f * (1.0f + std::fabs(s_flat_m[i])), wa, wr)) {
                    ++failures;
                    std::fprintf(stderr, "  direct Q4_K_4x4_st8 GEMM mismatch i=%zu got=%.6g ref=%.6g\n", i, s_st8_m[i], s_flat_m[i]);
                    break;
                }
            }
        }

        // Q6_Kx4 flat vs st8
        {
            std::vector<block_q6_Kx4> flat((size_t) (N / 4) * nb);
            std::vector<block_q6_Kx4> st8((size_t) (N / 4) * nb);
            for (int g = 0; g < N / 4; ++g) {
                for (int l = 0; l < nb; ++l) {
                    block_q6_Kx4 blk {};
                    for (int m = 0; m < 4; ++m) blk.d[m] = GGML_FP32_TO_FP16(((int) (rng_st8() % 15) + 1) * 0.02f);
                    for (size_t i = 0; i < sizeof(blk.scales); ++i) blk.scales[i] = (int8_t) ((int) (rng_st8() % 64) - 32);
                    for (size_t i = 0; i < sizeof(blk.ql); ++i) blk.ql[i] = (uint8_t) (rng_st8() & 0xFFu);
                    for (size_t i = 0; i < sizeof(blk.qh); ++i) blk.qh[i] = (uint8_t) (rng_st8() & 0xFFu);
                    flat[(size_t) g * nb + l] = blk;
                    const int st = g / 8, pi = g % 8;
                    st8[((size_t) st * nb + l) * 8 + pi] = blk;
                }
            }
            std::vector<float> s_flat_v(N, 0.0f), s_st8_v(N, 0.0f);
            ggml_gemv_q6_K_4x4_q8_K(K, s_flat_v.data(), N, flat.data(), a_q8k.data(), 1, N);
            wukong_gemv_q6_K_4x4_st8_q8_K(K, s_st8_v.data(), N, st8.data(), a_q8k.data(), 1, N, 1);
            for (int i = 0; i < N; ++i) {
                float wa = 0, wr = 0;
                if (!close_enough(s_st8_v[i], s_flat_v[i], 1e-3f * (1.0f + std::fabs(s_flat_v[i])), wa, wr)) {
                    ++failures;
                    std::fprintf(stderr, "  direct Q6_K_4x4_st8 GEMV mismatch i=%d got=%.6g ref=%.6g\n", i, s_st8_v[i], s_flat_v[i]);
                    break;
                }
            }
            std::vector<float> s_flat_m((size_t) nr_gemm * N, 0.0f), s_st8_m((size_t) nr_gemm * N, 0.0f);
            ggml_gemm_q6_K_4x4_q8_K(K, s_flat_m.data(), N, flat.data(), a_q8kx4.data(), nr_gemm, N);
            wukong_gemm_q6_K_4x4_st8_q8_K(K, s_st8_m.data(), N, st8.data(), a_q8kx4.data(), nr_gemm, N);
            for (size_t i = 0; i < s_flat_m.size(); ++i) {
                float wa = 0, wr = 0;
                if (!close_enough(s_st8_m[i], s_flat_m[i], 1e-3f * (1.0f + std::fabs(s_flat_m[i])), wa, wr)) {
                    ++failures;
                    std::fprintf(stderr, "  direct Q6_K_4x4_st8 GEMM mismatch i=%zu got=%.6g ref=%.6g\n", i, s_st8_m[i], s_flat_m[i]);
                    break;
                }
            }
        }
    }

    wt_set_env("BEEHIVE_PHYS_LAYOUT", "auto");
    wt_set_env("BEEHIVE_DENSE_SUPERTILE", "0");
    wt_set_env("BEEHIVE_TERNARY_MODE", "auto");
    wt_set_env("GGML_WUKONG_TERNARY", "auto");
    ggml_topology_reset_phys_policy_for_test();
    ggml_backend_free(cpu_backend);
    std::printf("test_supertile_roundtrip_and_parity: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures;
}

static int test_workload_c14_c27_and_noise_aware_autotune() {
    int failures = 0;

    // 1. P0-D.3: Noise-aware autotune stats, weighted GEMV+GEMM scoring, and key invalidation
    {
        const double clean_base_gemv[7] = { 1.00, 1.01, 0.99, 1.00, 1.02, 1.00, 1.35 }; // outlier spike at index 6
        const double clean_cand_gemv[7] = { 0.94, 0.95, 0.94, 0.96, 0.95, 0.94, 0.95 }; // ~5% GEMV win
        const double clean_base_gemm[7] = { 4.20, 4.22, 4.18, 4.20, 4.21, 4.19, 4.20 };
        const double clean_cand_gemm[7] = { 2.40, 2.41, 2.39, 2.40, 2.42, 2.40, 2.41 }; // ~43% GEMM win

        ggml_wukong_autotune_stats sb_v{}, sc_v{}, sb_m{}, sc_m{};
        ggml_wukong_autotune_compute_stats(clean_base_gemv, 7, &sb_v);
        ggml_wukong_autotune_compute_stats(clean_cand_gemv, 7, &sc_v);
        ggml_wukong_autotune_compute_stats(clean_base_gemm, 7, &sb_m);
        ggml_wukong_autotune_compute_stats(clean_cand_gemm, 7, &sc_m);

        // Outlier spike must not skew median
        if (std::fabs(sb_v.median_us - 1.00) > 1e-9 || sb_v.samples != 7) {
            std::fprintf(stderr, "  autotune median failed under outlier: %.6f\n", sb_v.median_us);
            ++failures;
        }
        double cs = 0.0, bs = 0.0, req = 0.0;
        if (ggml_wukong_autotune_candidate_wins(&sc_v, &sc_m, &sb_v, &sb_m, 0.60, 4.0, 0.005, &cs, &bs, &req) != 1) {
            std::fprintf(stderr, "  autotune should pass credible >=5%% GEMV + GEMM win (cs=%.4f bs=%.4f margin=%.4f)\n", cs, bs, req);
            ++failures;
        }

        // High-jitter noisy case (~2% difference, ~8% MAD) must fail closed
        const double noisy_base[7] = { 0.90, 1.12, 0.98, 1.05, 0.91, 1.09, 1.00 };
        const double noisy_cand[7] = { 0.88, 1.10, 0.96, 1.03, 0.89, 1.07, 0.98 };
        ggml_wukong_autotune_stats sn_b{}, sn_c{};
        ggml_wukong_autotune_compute_stats(noisy_base, 7, &sn_b);
        ggml_wukong_autotune_compute_stats(noisy_cand, 7, &sn_c);
        if (ggml_wukong_autotune_candidate_wins(&sn_c, nullptr, &sn_b, nullptr, 1.0, 1.0, 0.005, &cs, &bs, &req) != 0) {
            std::fprintf(stderr, "  autotune must fail closed on noisy tie (cs=%.4f bs=%.4f margin=%.4f)\n", cs, bs, req);
            ++failures;
        }

        // Cache key invalidation check across layout/policy changes
        char k1[512] = {}, k2[512] = {};
        wt_set_env("BEEHIVE_DENSE_SUPERTILE", "0");
        ggml_wukong_autotune_build_key("Q4_K:2048", k1, sizeof(k1));
        wt_set_env("BEEHIVE_DENSE_SUPERTILE", "all");
        ggml_wukong_autotune_build_key("Q4_K:2048", k2, sizeof(k2));
        wt_set_env("BEEHIVE_DENSE_SUPERTILE", "0");
        if (std::strncmp(k1, "WUKONG_AUTOTUNE_V3|", 19) != 0 || std::strcmp(k1, k2) == 0) {
            std::fprintf(stderr, "  autotune key invalidation failed: k1='%s' k2='%s'\n", k1, k2);
            ++failures;
        }
    }

    // 2. P0-D.2: C-14 st4 + Hybrid C-27/C-14 workload-aware dispatch parity & round-trip
    {
        ggml_backend_t cpu_backend = ggml_backend_cpu_init();
        ggml_backend_buffer_type_t repack_buft = ggml_backend_cpu_repack_buffer_type();
        if (!cpu_backend || !repack_buft) {
            std::fprintf(stderr, "  failed to init cpu/repack backend\n");
            if (cpu_backend) ggml_backend_free(cpu_backend);
            return failures + 1;
        }
        ggml_backend_cpu_set_n_threads(cpu_backend, 2);

        const int K = 256;
        const int N = 128; // divisible by 64 (ST_ROWS=64)
        std::mt19937 rng_d2(77331);
        std::vector<float> w_f32((size_t) N * K);
        for (size_t i = 0; i < w_f32.size(); ++i) w_f32[i] = std::sin((float) (i + 1) * 0.13f);
        std::vector<float> a_f32((size_t) 6 * K);
        for (size_t i = 0; i < a_f32.size(); ++i) a_f32[i] = std::cos((float) (i + 5) * 0.07f) * 0.5f;

        for (enum ggml_type qtype : { GGML_TYPE_PTQ1_0, GGML_TYPE_TQ1_0 }) {
            const auto * qtraits = ggml_get_type_traits(qtype);
            const size_t w_bytes = ggml_row_size(qtype, K) * (size_t) N;
            std::vector<uint8_t> w_native(w_bytes);
            qtraits->from_float_ref(w_f32.data(), w_native.data(), (int64_t) N * K);

            for (const char * mode_str : { "c14", "hybrid" }) {
                wt_set_env("BEEHIVE_PHYS_LAYOUT", "all");
                wt_set_env("BEEHIVE_TERNARY_MODE", mode_str);
                wt_set_env("BEEHIVE_TERNARY_WORKLOAD", mode_str);
                wt_set_env("BEEHIVE_TERNARY_DUAL_MB", std::strcmp(mode_str, "hybrid") == 0 ? "16" : "0");
                wt_set_env("GGML_WUKONG_TERNARY", "auto");
                ggml_topology_reset_phys_policy_for_test();

                ggml_init_params wparams = { ggml_tensor_overhead() * 16 + 4 * 1024 * 1024, nullptr, true };
                ggml_context * wctx = ggml_init(wparams);
                ggml_tensor * W = ggml_new_tensor_2d(wctx, qtype, K, N);
                ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, repack_buft);
                ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                ggml_backend_tensor_set(W, w_native.data(), 0, w_bytes);

                // Round-trip canonical to_native()
                std::vector<uint8_t> w_rt(w_bytes, 0);
                ggml_backend_tensor_get(W, w_rt.data(), 0, w_bytes);
                if (std::memcmp(w_rt.data(), w_native.data(), w_bytes) != 0) {
                    std::fprintf(stderr, "  %s %s round-trip mismatch!\n", ggml_type_name(qtype), mode_str);
                    ++failures;
                }

                // Compare GEMV (nr=1) and GEMM (nr=6) against non-repacked reference buffer
                ggml_context * rctx = ggml_init(wparams);
                ggml_tensor * Wr = ggml_new_tensor_2d(rctx, qtype, K, N);
                ggml_backend_buffer_t rbuf = ggml_backend_alloc_ctx_tensors(rctx, cpu_backend);
                ggml_backend_tensor_set(Wr, w_native.data(), 0, w_bytes);

                for (int nr : { 1, 6 }) {
                    ggml_init_params gparams = { ggml_tensor_overhead() * 64 + 8 * 1024 * 1024, nullptr, true };
                    ggml_context * gctx = ggml_init(gparams);
                    ggml_tensor * A = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, nr);
                    ggml_tensor * Y = ggml_mul_mat(gctx, W, A);
                    ggml_tensor * Yr = ggml_mul_mat(gctx, Wr, A);
                    ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors(gctx, cpu_backend);
                    ggml_cgraph * gf = ggml_new_graph(gctx);
                    ggml_build_forward_expand(gf, Y);
                    ggml_build_forward_expand(gf, Yr);
                    ggml_backend_tensor_set(A, a_f32.data(), 0, (size_t) nr * K * sizeof(float));
                    if (ggml_backend_graph_compute(cpu_backend, gf) != GGML_STATUS_SUCCESS) {
                        std::fprintf(stderr, "  compute failed %s %s nr=%d\n", ggml_type_name(qtype), mode_str, nr);
                        ++failures;
                    } else {
                        std::vector<float> got((size_t) nr * N), ref((size_t) nr * N);
                        ggml_backend_tensor_get(Y, got.data(), 0, got.size() * sizeof(float));
                        ggml_backend_tensor_get(Yr, ref.data(), 0, ref.size() * sizeof(float));
                        for (size_t i = 0; i < got.size(); ++i) {
                            float wa = 0, wr = 0;
                            if (!close_enough(got[i], ref[i], 2e-2f * (1.0f + std::fabs(ref[i])), wa, wr)) {
                                std::fprintf(stderr, "  %s %s nr=%d mismatch i=%zu got=%.6g ref=%.6g\n",
                                             ggml_type_name(qtype), mode_str, nr, i, got[i], ref[i]);
                                ++failures;
                                break;
                            }
                        }
                    }
                    ggml_backend_buffer_free(gbuf);
                    ggml_free(gctx);
                }

                ggml_backend_buffer_free(rbuf);
                ggml_free(rctx);
                ggml_backend_buffer_free(wbuf);
                ggml_free(wctx);
            }
        }

        wt_set_env("BEEHIVE_PHYS_LAYOUT", "auto");
        wt_set_env("BEEHIVE_TERNARY_MODE", "auto");
        wt_set_env("BEEHIVE_TERNARY_WORKLOAD", "auto");
        wt_set_env("BEEHIVE_TERNARY_DUAL_MB", "0");
        wt_set_env("GGML_WUKONG_TERNARY", "auto");
        ggml_topology_reset_phys_policy_for_test();

        const enum ggml_beehive_ternary_mode expected_base3_auto =
            ggml_cpu_has_avx2() ? BEEHIVE_TERNARY_C14 :
            (ggml_cpu_has_xop() ? BEEHIVE_TERNARY_C : BEEHIVE_TERNARY_B);
        if (ggml_beehive_get_ternary_mode_for_type(GGML_TYPE_PTQ1_0) != expected_base3_auto ||
            ggml_beehive_get_ternary_mode_for_type(GGML_TYPE_TQ1_0) != expected_base3_auto) {
            std::fprintf(stderr, "  auto ternary mode mismatch: got=%d/%d expected=%d\n",
                         (int) ggml_beehive_get_ternary_mode_for_type(GGML_TYPE_PTQ1_0),
                         (int) ggml_beehive_get_ternary_mode_for_type(GGML_TYPE_TQ1_0),
                         (int) expected_base3_auto);
            ++failures;
        }
        ggml_backend_free(cpu_backend);
    }

    std::printf("test_workload_c14_c27_and_noise_aware_autotune: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures;
}

static int test_vlut_repack_mul_mat_parity() {
    int failures = 0;
    struct vlut_case { enum ggml_type tp; int K; int N; };
    const vlut_case cases[] = {
        { GGML_TYPE_PTQ1_0, 256, 128 },
        { GGML_TYPE_TQ1_0,  256, 128 },
        { GGML_TYPE_PQ2_0,  256, 128 },
        { GGML_TYPE_Q2_0,   256, 128 },
    };
    const int m_vals[] = { 1, 8, 16, 32 };
    ggml_backend_t cpu_backend = ggml_backend_cpu_init();
    ggml_backend_buffer_type_t repack_buft = ggml_backend_cpu_repack_buffer_type();
    if (!cpu_backend || !repack_buft) return 0;

    for (const auto & tc : cases) {
        const auto * qtraits = ggml_get_type_traits(tc.tp);
        const size_t w_nbytes = ggml_row_size(tc.tp, tc.K) * (size_t) tc.N;
        std::vector<uint8_t> raw(w_nbytes);
        std::mt19937 rng(20261207u + (uint32_t) tc.tp);
        std::vector<float> wf((size_t) tc.N * tc.K);
        for (size_t i = 0; i < wf.size(); ++i) {
            if (tc.tp == GGML_TYPE_PTQ1_0) {
                wf[i] = (float) (((int) (rng() % 3)) - 1) * 0.125f;
            } else if (tc.tp == GGML_TYPE_PQ2_0 || tc.tp == GGML_TYPE_Q2_0) {
                wf[i] = (float) (((int) (rng() % 4)) - 1) * 0.125f;
            } else {
                wf[i] = std::sin((float) (i % 97) * 0.13f) * 0.5f;
            }
        }
        qtraits->from_float_ref(wf.data(), raw.data(), (int64_t) tc.N * tc.K);

        auto run_vlut_mode = [&](const char * vlut_mode, int M, std::vector<float> & out) {
            wt_set_env("BEEHIVE_VLUT", vlut_mode);
            ggml_init_params wp = { ggml_tensor_overhead() * 8 + 4 * 1024 * 1024, nullptr, true };
            ggml_context * wctx = ggml_init(wp);
            ggml_tensor * w = ggml_new_tensor_2d(wctx, tc.tp, tc.K, tc.N);
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, repack_buft);
            if (!w->extra) {
                ggml_backend_buffer_free(wbuf);
                ggml_free(wctx);
                out.clear();
                return;
            }
            ggml_backend_tensor_set(w, raw.data(), 0, raw.size());

            std::vector<float> act((size_t) M * tc.K);
            for (size_t i = 0; i < act.size(); ++i) act[i] = 0.1f * std::sin(0.07f * (float) i);

            ggml_init_params gp = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * x = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, tc.K, M);
            ggml_tensor * y = ggml_mul_mat(gctx, w, x);
            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, y);

            ggml_backend_buffer_t abuf = ggml_backend_alloc_ctx_tensors(gctx, cpu_backend);
            ggml_backend_tensor_set(x, act.data(), 0, act.size() * sizeof(float));
            ggml_backend_cpu_set_n_threads(cpu_backend, 4);
            ggml_backend_graph_compute(cpu_backend, gf);

            out.resize((size_t) M * tc.N);
            ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));

            ggml_backend_buffer_free(abuf);
            ggml_free(gctx);
            ggml_backend_buffer_free(wbuf);
            ggml_free(wctx);
        };

        for (int M : m_vals) {
            std::vector<float> ref, got;
            run_vlut_mode("off", M, ref);
            run_vlut_mode("tiled", M, got);
            if (ref.empty() || got.empty()) continue;
            for (size_t i = 0; i < ref.size(); ++i) {
                float wa = 0, wr = 0;
                if (!close_enough(got[i], ref[i], 5e-4f * (1.0f + std::fabs(ref[i])), wa, wr)) {
                    ++failures;
                    std::fprintf(stderr, "  vlut repack MUL_MAT mismatch type=%s M=%d idx=%zu got=%.6g ref=%.6g\n",
                                 ggml_type_name(tc.tp), M, i, got[i], ref[i]);
                    break;
                }
            }
        }
    }
    wt_set_env("BEEHIVE_VLUT", "auto");
    ggml_backend_free(cpu_backend);
    std::printf("test_vlut_repack_mul_mat_parity: %s\n", failures == 0 ? "PASS" : "FAILED");
    return failures;
}

static bool pin_to_arl_pcore(int * out_group, int * out_cpu, int * out_eff) {
#ifdef _WIN32
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) return false;
    std::vector<uint8_t> buf(len);
    auto * info = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data();
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, info, &len)) return false;

    int best_eff = -1;
    GROUP_AFFINITY best_ga = {};
    int best_cpu = 0;
    size_t off = 0;
    while (off < len) {
        auto * cur = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) (buf.data() + off);
        if (cur->Relationship == RelationProcessorCore && cur->Processor.GroupCount > 0) {
            const int eff = (int) cur->Processor.EfficiencyClass;
            if (eff > best_eff) {
                best_eff = eff;
                best_ga = cur->Processor.GroupMask[0];
                // isolate lowest set bit to pin to exactly ONE logical core
                KAFFINITY low = best_ga.Mask & (~best_ga.Mask + 1);
                best_ga.Mask = low;
                int bit = 0;
                while (((low >> bit) & 1ULL) == 0 && bit < 64) ++bit;
                best_cpu = bit;
            }
        }
        off += cur->Size;
    }
    if (best_eff < 0) return false;
    GROUP_AFFINITY prev = {};
    if (!SetThreadGroupAffinity(GetCurrentThread(), &best_ga, &prev)) return false;
    if (out_group) *out_group = (int) best_ga.Group;
    if (out_cpu)   *out_cpu   = best_cpu;
    if (out_eff)   *out_eff   = best_eff;
    return true;
#else
    if (out_group) *out_group = 0;
    if (out_cpu)   *out_cpu   = 0;
    if (out_eff)   *out_eff   = 0;
    return false;
#endif
}

template <typename Fn>
static double bench_median_us(Fn && fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

static int bench_arl_pcore() {
    int grp = 0, cpu = 0, eff = 0;
    const bool pinned = pin_to_arl_pcore(&grp, &cpu, &eff);
    const char * isa_tag =
#if defined(__AVXVNNIINT8__)
        "AVX-VNNI-INT8 (VPDPBSSD)";
#elif defined(__AVXVNNI__)
        "AVX-VNNI (VPDPBUSD)";
#elif defined(__AVX2__)
        "AVX2 (VPMADDUBSW)";
#else
        "128-bit (!AVX2)";
#endif
    std::printf("\n=== ARL Lion Cove P-Core Single-Thread Benchmark ===\n");
    std::printf("ISA=%s | pinned=%d (group=%d cpu=%d effClass=%d)\n", isa_tag, (int) pinned, grp, cpu, eff);

    const int K = 2048;
    const int N = 2048;
    const int M = 32;
    const int warmup = 8;
    const int iters  = 41;
    std::mt19937 rng(424242);

    std::vector<float> dst(std::max(1, M) * N, 0.0f);
    volatile float sink = 0.0f;

    auto report = [&](const char * name, int m_rows, double us) {
        const double ops  = 2.0 * (double) m_rows * (double) N * (double) K;
        const double gops = ops / (us * 1e3);
        std::printf("  %-26s M=%-2d K=%d N=%d : %8.2f us  (%6.2f GOPS)\n", name, m_rows, K, N, us, gops);
        std::fflush(stdout);
    };

    // 1. Q8_0 4x4 & 4x8
    {
        const int nb = K / QK8_0;
        std::vector<block_q8_0x4> wx((size_t) (N / 4) * nb);
        for (auto & b : wx) {
            for (int j = 0; j < 4; ++j) b.d[j] = ggml_fp32_to_fp16(0.02f);
            for (size_t i = 0; i < sizeof(b.qs); ++i) b.qs[i] = (int8_t) ((int) (rng() % 251) - 125);
        }
        std::vector<block_q8_0> ay1(nb);
        for (auto & b : ay1) {
            b.d = ggml_fp32_to_fp16(0.03f);
            for (int i = 0; i < QK8_0; ++i) b.qs[i] = (int8_t) ((int) (rng() % 251) - 125);
        }
        std::vector<block_q8_0x4> ayM((size_t) (M / 4) * nb);
        for (auto & b : ayM) {
            for (int j = 0; j < 4; ++j) b.d[j] = ggml_fp32_to_fp16(0.03f);
            for (size_t i = 0; i < sizeof(b.qs); ++i) b.qs[i] = (int8_t) ((int) (rng() % 251) - 125);
        }
        report("Q8_0_4x4 GEMV", 1, bench_median_us([&]() { ggml_gemv_q8_0_4x4_q8_0(K, dst.data(), N, wx.data(), ay1.data(), 1, N); sink += dst[0]; }, warmup, iters));
        report("Q8_0_4x4 GEMM", M, bench_median_us([&]() { ggml_gemm_q8_0_4x4_q8_0(K, dst.data(), N, wx.data(), ayM.data(), M, N); sink += dst[0]; }, warmup, iters));
        report("Q8_0_4x8 GEMV", 1, bench_median_us([&]() { ggml_gemv_q8_0_4x8_q8_0(K, dst.data(), N, wx.data(), ay1.data(), 1, N); sink += dst[0]; }, warmup, iters));
        report("Q8_0_4x8 GEMM", M, bench_median_us([&]() { ggml_gemm_q8_0_4x8_q8_0(K, dst.data(), N, wx.data(), ayM.data(), M, N); sink += dst[0]; }, warmup, iters));
    }

    // 2. Q4_K 8x8
    {
        const int nb = K / QK_K;
        std::vector<block_q4_Kx8> wx((size_t) (N / 8) * nb);
        for (auto & b : wx) {
            for (int j = 0; j < 8; ++j) {
                b.d[j]    = ggml_fp32_to_fp16(0.02f);
                b.dmin[j] = ggml_fp32_to_fp16(0.01f);
            }
            for (size_t i = 0; i < sizeof(b.scales); ++i) b.scales[i] = (uint8_t) (rng() & 0xFFu);
            for (size_t i = 0; i < sizeof(b.qs);     ++i) b.qs[i]     = (uint8_t) (rng() & 0xFFu);
        }
        std::vector<block_q8_K> ay1(nb);
        for (auto & b : ay1) {
            b.d = 0.03f;
            for (int i = 0; i < QK_K; ++i) b.qs[i] = (int8_t) ((int) (rng() % 251) - 125);
            for (int i = 0; i < QK_K / 16; ++i) b.bsums[i] = 10;
        }
        std::vector<block_q8_Kx4> ayM((size_t) (M / 4) * nb);
        for (auto & b : ayM) {
            for (int j = 0; j < 4; ++j) b.d[j] = 0.03f;
            for (size_t i = 0; i < sizeof(b.qs); ++i) b.qs[i] = (int8_t) ((int) (rng() % 251) - 125);
            for (int i = 0; i < QK_K / 4; ++i) b.bsums[i] = 10;
        }
        report("Q4_K_8x8 GEMV", 1, bench_median_us([&]() { ggml_gemv_q4_K_8x8_q8_K(K, dst.data(), N, wx.data(), ay1.data(), 1, N); sink += dst[0]; }, warmup, iters));
        report("Q4_K_8x8 GEMM", M, bench_median_us([&]() { ggml_gemm_q4_K_8x8_q8_K(K, dst.data(), N, wx.data(), ayM.data(), M, N); sink += dst[0]; }, warmup, iters));
    }

    // 2b. Q4_0 8x8
    {
        const int nb = K / QK4_0;
        std::vector<block_q4_0x8> wx((size_t) (N / 8) * nb);
        for (auto & b : wx) {
            for (int j = 0; j < 8; ++j) b.d[j] = ggml_fp32_to_fp16(0.02f);
            for (size_t i = 0; i < sizeof(b.qs); ++i) b.qs[i] = (uint8_t) (rng() & 0xFFu);
        }
        std::vector<block_q8_0> ay1(nb);
        for (auto & b : ay1) {
            b.d = ggml_fp32_to_fp16(0.03f);
            for (int i = 0; i < QK8_0; ++i) b.qs[i] = (int8_t) ((int) (rng() % 251) - 125);
        }
        std::vector<block_q8_0x4> ayM((size_t) (M / 4) * nb);
        for (auto & b : ayM) {
            for (int j = 0; j < 4; ++j) b.d[j] = ggml_fp32_to_fp16(0.03f);
            for (size_t i = 0; i < sizeof(b.qs); ++i) b.qs[i] = (int8_t) ((int) (rng() % 251) - 125);
        }
        report("Q4_0_8x8 GEMV", 1, bench_median_us([&]() { ggml_gemv_q4_0_8x8_q8_0(K, dst.data(), N, wx.data(), ay1.data(), 1, N); sink += dst[0]; }, warmup, iters));
        report("Q4_0_8x8 GEMM", M, bench_median_us([&]() { ggml_gemm_q4_0_8x8_q8_0(K, dst.data(), N, wx.data(), ayM.data(), M, N); sink += dst[0]; }, warmup, iters));
    }

    // 3. PQ2_0 (4x4, 4x8, 4x4_st8)
    {
        const int nb = K / QK_PQ2_0;
        std::vector<block_pq2_0x4> wx4((size_t) (N / 4) * nb);
        for (auto & b : wx4) {
            for (int j = 0; j < 4; ++j) b.d[j] = ggml_fp32_to_fp16(0.02f);
            for (size_t i = 0; i < sizeof(b.qs); ++i) b.qs[i] = (uint8_t) (rng() & 0xFFu);
        }
        std::vector<block_pq2_0x8> wx8((size_t) (N / 4) * nb);
        for (auto & b : wx8) {
            for (int j = 0; j < 4; ++j) b.d[j] = ggml_fp32_to_fp16(0.02f);
            for (size_t i = 0; i < sizeof(b.qs); ++i) b.qs[i] = (uint8_t) (rng() & 0xFFu);
        }
        const int nb_q8 = K / QK8_0;
        std::vector<block_q8_0> ay1(nb_q8);
        for (auto & b : ay1) {
            b.d = ggml_fp32_to_fp16(0.03f);
            for (int i = 0; i < QK8_0; ++i) b.qs[i] = (int8_t) ((int) (rng() % 251) - 125);
        }
        std::vector<block_q8_0x4> ayM((size_t) (M / 4) * nb_q8);
        for (auto & b : ayM) {
            for (int j = 0; j < 4; ++j) b.d[j] = ggml_fp32_to_fp16(0.03f);
            for (size_t i = 0; i < sizeof(b.qs); ++i) b.qs[i] = (int8_t) ((int) (rng() % 251) - 125);
        }
        report("PQ2_0_4x4 GEMV",     1, bench_median_us([&]() { ggml_gemv_pq2_0_4x4_q8_0(K, dst.data(), N, wx4.data(), ay1.data(), 1, N); sink += dst[0]; }, warmup, iters));
        report("PQ2_0_4x4 GEMM",     M, bench_median_us([&]() { ggml_gemm_pq2_0_4x4_q8_0(K, dst.data(), N, wx4.data(), ayM.data(), M, N); sink += dst[0]; }, warmup, iters));
        report("PQ2_0_4x8 GEMV",     1, bench_median_us([&]() { ggml_gemv_pq2_0_4x8_q8_0(K, dst.data(), N, wx8.data(), ay1.data(), 1, N); sink += dst[0]; }, warmup, iters));
        report("PQ2_0_4x8 GEMM",     M, bench_median_us([&]() { ggml_gemm_pq2_0_4x8_q8_0(K, dst.data(), N, wx8.data(), ayM.data(), M, N); sink += dst[0]; }, warmup, iters));
        report("PQ2_0_4x4_st8 GEMV", 1, bench_median_us([&]() { wukong_gemv_pq2_0_4x4_st8_q8_0(K, dst.data(), N, wx4.data(), ay1.data(), 1, N, 0); sink += dst[0]; }, warmup, iters));
        report("PQ2_0_4x4_st8 GEMM", M, bench_median_us([&]() { wukong_gemm_pq2_0_4x4_st8_q8_0(K, dst.data(), N, wx4.data(), ayM.data(), M, N); sink += dst[0]; }, warmup, iters));
    }

    // 4. Q2_0 (4x4, 4x8, 4x4_st8)
    {
        const int nb = K / QK2_0;
        std::vector<block_q2_0x4> wx4((size_t) (N / 4) * nb);
        for (auto & b : wx4) {
            for (int j = 0; j < 4; ++j) b.d[j] = ggml_fp32_to_fp16(0.02f);
            for (size_t i = 0; i < sizeof(b.qs); ++i) b.qs[i] = (uint8_t) (rng() & 0xFFu);
        }
        std::vector<block_q2_0x8> wx8((size_t) (N / 4) * nb);
        for (auto & b : wx8) {
            for (int j = 0; j < 4; ++j) b.d[j] = ggml_fp32_to_fp16(0.02f);
            for (size_t i = 0; i < sizeof(b.qs); ++i) b.qs[i] = (uint8_t) (rng() & 0xFFu);
        }
        const int nb_q8 = K / QK8_0;
        std::vector<block_q8_0> ay1(nb_q8);
        for (auto & b : ay1) {
            b.d = ggml_fp32_to_fp16(0.03f);
            for (int i = 0; i < QK8_0; ++i) b.qs[i] = (int8_t) ((int) (rng() % 251) - 125);
        }
        std::vector<block_q8_0x4> ayM((size_t) (M / 4) * nb_q8);
        for (auto & b : ayM) {
            for (int j = 0; j < 4; ++j) b.d[j] = ggml_fp32_to_fp16(0.03f);
            for (size_t i = 0; i < sizeof(b.qs); ++i) b.qs[i] = (int8_t) ((int) (rng() % 251) - 125);
        }
        report("Q2_0_4x4 GEMV",      1, bench_median_us([&]() { ggml_gemv_q2_0_4x4_q8_0(K, dst.data(), N, wx4.data(), ay1.data(), 1, N); sink += dst[0]; }, warmup, iters));
        report("Q2_0_4x4 GEMM",      M, bench_median_us([&]() { ggml_gemm_q2_0_4x4_q8_0(K, dst.data(), N, wx4.data(), ayM.data(), M, N); sink += dst[0]; }, warmup, iters));
        report("Q2_0_4x8 GEMV",      1, bench_median_us([&]() { ggml_gemv_q2_0_4x8_q8_0(K, dst.data(), N, wx8.data(), ay1.data(), 1, N); sink += dst[0]; }, warmup, iters));
        report("Q2_0_4x8 GEMM",      M, bench_median_us([&]() { ggml_gemm_q2_0_4x8_q8_0(K, dst.data(), N, wx8.data(), ayM.data(), M, N); sink += dst[0]; }, warmup, iters));
        report("Q2_0_4x4_st8 GEMV",  1, bench_median_us([&]() { wukong_gemv_q2_0_4x4_st8_q8_0(K, dst.data(), N, wx4.data(), ay1.data(), 1, N, 0); sink += dst[0]; }, warmup, iters));
        report("Q2_0_4x4_st8 GEMM",  M, bench_median_us([&]() { wukong_gemm_q2_0_4x4_st8_q8_0(K, dst.data(), N, wx4.data(), ayM.data(), M, N); sink += dst[0]; }, warmup, iters));
    }

    // 5. PTQ1_0 C-14 x16_st4
    {
        const int nb = K / QK_PTQ1_0;
        const int nb_q8 = K / QK8_0;
        std::vector<block_ptq1_0_c14x16> wx((size_t) (N / 16) * nb);
        std::memset(wx.data(), 0, wx.size() * sizeof(block_ptq1_0_c14x16));
        for (auto & b : wx) {
            for (int j = 0; j < 16; ++j) b.d[j] = ggml_fp32_to_fp16(0.02f);
            for (int o = 0; o < 5; ++o) {
                for (int p = 0; p < 4; ++p) for (int r = 0; r < 16; ++r) b.octs[o].nib[p][r] = 0x55u;
                for (int r = 0; r < 16; ++r) b.octs[o].sgn[r] = (uint8_t) (rng() & 0xFFu);
            }
            for (int p = 0; p < 2; ++p) for (int r = 0; r < 16; ++r) b.tail4.nib[p][r] = 0x55u;
        }
        std::vector<block_q8_0> ayM((size_t) M * nb_q8);
        for (auto & b : ayM) {
            b.d = ggml_fp32_to_fp16(0.03f);
            for (int i = 0; i < QK8_0; ++i) b.qs[i] = (int8_t) ((int) (rng() % 251) - 125);
        }
        const size_t lut_stride = (size_t) nb * 44;
        std::vector<wukong_c14_triplet_lut> luts((size_t) M * lut_stride);
        for (int m = 0; m < M; ++m) {
            wukong_c14_build_lut_q8_0(&ayM[(size_t) m * nb_q8], nb_q8, &luts[(size_t) m * lut_stride]);
        }
        report("PTQ1_0_C14_x16_st4 GEMV", 1, bench_median_us([&]() {
            wukong_c14_build_lut_q8_0(ayM.data(), nb_q8, luts.data());
            wukong_c14_psignw_gemv_ptq1_0_x16_st4(K, dst.data(), wx.data(), ayM.data(), luts.data(), N, 0);
            sink += dst[0];
        }, warmup, iters));
        report("PTQ1_0_C14_x16_st4 GEMM", M, bench_median_us([&]() {
            for (int m = 0; m < M; ++m) wukong_c14_build_lut_q8_0(&ayM[(size_t) m * nb_q8], nb_q8, &luts[(size_t) m * lut_stride]);
            wukong_c14_psignw_gemm_ptq1_0_x16_st4(K, dst.data(), N, wx.data(), ayM.data(), nb_q8, luts.data(), lut_stride, M, N);
            sink += dst[0];
        }, warmup, iters));
    }

    // 6. Vec-LUT PQ2_0 C16_TILED (B=4 and B=8)
    {
        const size_t raw_bytes = (size_t) N * (K / QK_PQ2_0) * sizeof(block_pq2_0);
        std::vector<uint8_t> raw_w(raw_bytes, 0x55);
        const size_t packed_sz = wukong_vlut_packed_size(GGML_TYPE_PQ2_0, WUKONG_VLUT_ENC_C16_TILED, N, K);
        std::vector<uint8_t> vx(packed_sz);
        wukong_vlut_pack(GGML_TYPE_PQ2_0, WUKONG_VLUT_ENC_C16_TILED, raw_w.data(), raw_bytes, vx.data(), packed_sz, N, K);
        std::vector<float> act_f32((size_t) 8 * K, 0.1f);
        std::vector<uint8_t> act4(wukong_vlut_act_size(WUKONG_VLUT_ACT_Q8_0, 4, K, 4));
        std::vector<uint8_t> act8(wukong_vlut_act_size(WUKONG_VLUT_ACT_Q8_0, 8, K, 8));
        wukong_vlut_quantize_act(WUKONG_VLUT_ACT_Q8_0, act_f32.data(), K, act4.data(), 4, K, 4, 0, 1);
        wukong_vlut_quantize_act(WUKONG_VLUT_ACT_Q8_0, act_f32.data(), K, act8.data(), 8, K, 8, 0, 1);
        report("VLUT_PQ2_C16_TILED B=4", 4, bench_median_us([&]() {
            wukong_vlut_gemm(GGML_TYPE_PQ2_0, WUKONG_VLUT_ENC_C16_TILED, WUKONG_VLUT_ACT_Q8_0, K, dst.data(), N, vx.data(), act4.data(), 4, N, 0, N, 4, WUKONG_VLUT_SIGN_AUTO);
            sink += dst[0];
        }, warmup, iters));
        report("VLUT_PQ2_C16_TILED B=8", 8, bench_median_us([&]() {
            wukong_vlut_gemm(GGML_TYPE_PQ2_0, WUKONG_VLUT_ENC_C16_TILED, WUKONG_VLUT_ACT_Q8_0, K, dst.data(), N, vx.data(), act8.data(), 8, N, 0, N, 8, WUKONG_VLUT_SIGN_AUTO);
            sink += dst[0];
        }, warmup, iters));
    }

    (void) sink;
    return 0;
}

 } // namespace

int main(int argc, char ** argv) {
    ggml_cpu_init(); // initialize the FP16 lookup tables used by GGML_CPU_FP16_TO_FP32

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench-arl") == 0) {
            return bench_arl_pcore();
        }
    }

    std::printf("Wukong Q8_0 CPU_REPACK kernel tests\n");

    int failures = 0;
    for (int blocklen : {4, 8}) {
        for (int mode = 0; mode <= 7; ++mode) {
            failures += run_case(1,   4,  4, 1000 + mode, mode, blocklen);
            failures += run_case(3,   8,  4, 2000 + mode, mode, blocklen);
            failures += run_case(32,  12, 8, 3000 + mode, mode, blocklen);
            failures += run_case(96,  64, 8, 4000 + mode, mode, blocklen);
            failures += run_case(31,  4,  4, 5000 + mode, mode, blocklen);
#ifdef GGML_WUKONG_ASM
            failures += run_case(1,   4,  4, 1000 + mode, mode, blocklen, 1);
            failures += run_case(3,   8,  4, 2000 + mode, mode, blocklen, 1);
            failures += run_case(32,  12, 8, 3000 + mode, mode, blocklen, 1);
            failures += run_case(96,  64, 8, 4000 + mode, mode, blocklen, 1);
            failures += run_case(31,  4,  4, 5000 + mode, mode, blocklen, 1);
#endif
        }
    }

#ifdef GGML_WUKONG_BDVER2_ASM
    {
        const ggml_topology_isa_caps & isa = ggml_topology_get_isa_caps();
        if (isa.xop && isa.fma4 && isa.f16c) {
            for (int mode = 0; mode <= 7; ++mode) {
                failures += run_case(1,   4,  4, 1000 + mode, mode, 4, 2);
                failures += run_case(3,   8,  4, 2000 + mode, mode, 4, 2);
                failures += run_case(32,  12, 8, 3000 + mode, mode, 4, 2);
                failures += run_case(96,  64, 8, 4000 + mode, mode, 4, 2);
                failures += run_case(31,  4,  4, 5000 + mode, mode, 4, 2);
            }
        } else {
            std::printf("  SKIP bdver2_asm runtime parity (host lacks XOP+FMA4+F16C: xop=%d fma4=%d f16c=%d)\n",
                        (int) isa.xop, (int) isa.fma4, (int) isa.f16c);
        }
    }
#endif

    failures += test_q4_0_and_q4_k_8x8();
    failures += test_repack_odd_rows_get_rows_and_roundtrip();
    failures += test_ternary_strategies_and_roundtrips();
    failures += test_supertile_roundtrip_and_parity();
    failures += test_workload_c14_c27_and_noise_aware_autotune();
    failures += test_vlut_repack_mul_mat_parity();

    if (failures != 0) {
        std::fprintf(stderr, "FAILED: %d output(s) outside tolerance\n", failures);
        return 1;
    }
    std::printf("OK: all Wukong Q8_0 kernel outputs match the scalar reference\n");
    return 0;
}
