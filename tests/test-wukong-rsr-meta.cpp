#include "ggml.h"
#include "ggml-topology.h"
#include "../ggml/src/ggml-quants.h"
#include "../ggml/src/ggml-cpu/wukong-rsr-meta.h"

#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <vector>

#define CHECK(cond) \
    do { \
        if (!(cond)) { \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::abort(); \
        } \
    } while (0)

namespace {

static ggml_topology_isa_caps make_piledriver_isa() {
    ggml_topology_isa_caps isa {};
    isa.has_cpuid      = true;
    std::snprintf(isa.vendor, sizeof(isa.vendor), "AuthenticAMD");
    isa.family         = 0x15u;
    isa.model          = 0x02u;
    isa.max_basic_leaf = 0x0Du;
    isa.max_ext_leaf   = 0x8000001Eu;
    isa.osxsave        = true;
    isa.xcr0           = 0x7u;
    isa.sse3           = true;
    isa.ssse3          = true;
    isa.sse41          = true;
    isa.sse42          = true;
    isa.sse4a          = true;
    isa.avx            = true;
    isa.f16c           = true;
    isa.fma            = true;
    isa.fma4           = true;
    isa.xop            = true;
    isa.topoext        = true;
    return isa;
}

static void quantize_ref_dispatch(ggml_type type, const float * src, void * dst, int64_t n) {
    switch (type) {
        case GGML_TYPE_PTQ1_0: quantize_row_ptq1_0_ref(src, static_cast<block_ptq1_0 *>(dst), n); break;
        case GGML_TYPE_TQ1_0:  quantize_row_tq1_0_ref (src, static_cast<block_tq1_0  *>(dst), n); break;
        case GGML_TYPE_TQ2_0:  quantize_row_tq2_0_ref (src, static_cast<block_tq2_0  *>(dst), n); break;
        case GGML_TYPE_PQ2_0:  quantize_row_pq2_0_ref (src, static_cast<block_pq2_0  *>(dst), n); break;
        case GGML_TYPE_Q2_0:   quantize_row_q2_0_ref  (src, static_cast<block_q2_0   *>(dst), n); break;
        default: CHECK(false);
    }
}

static void dequantize_ref_dispatch(ggml_type type, const void * src, float * dst, int64_t n) {
    switch (type) {
        case GGML_TYPE_PTQ1_0: dequantize_row_ptq1_0(static_cast<const block_ptq1_0 *>(src), dst, n); break;
        case GGML_TYPE_TQ1_0:  dequantize_row_tq1_0 (static_cast<const block_tq1_0  *>(src), dst, n); break;
        case GGML_TYPE_TQ2_0:  dequantize_row_tq2_0 (static_cast<const block_tq2_0  *>(src), dst, n); break;
        case GGML_TYPE_PQ2_0:  dequantize_row_pq2_0 (static_cast<const block_pq2_0  *>(src), dst, n); break;
        case GGML_TYPE_Q2_0:   dequantize_row_q2_0  (static_cast<const block_q2_0   *>(src), dst, n); break;
        default: CHECK(false);
    }
}

static void test_scale_compatibility() {
    CHECK(wukong_rsr_type_supported(GGML_TYPE_PTQ1_0));
    CHECK(wukong_rsr_type_supported(GGML_TYPE_TQ1_0));
    CHECK(wukong_rsr_type_supported(GGML_TYPE_TQ2_0));
    CHECK(wukong_rsr_type_supported(GGML_TYPE_PQ2_0));
    CHECK(wukong_rsr_type_supported(GGML_TYPE_Q2_0));
    CHECK(!wukong_rsr_type_supported(GGML_TYPE_Q4_K));

    // PTQ1_0: qk=128 -> 32,64,128 compatible; 256 incompatible
    CHECK(wukong_rsr_max_scale_compatible_tile(GGML_TYPE_PTQ1_0) == 128);
    CHECK(wukong_rsr_is_scale_compatible(GGML_TYPE_PTQ1_0, 32));
    CHECK(wukong_rsr_is_scale_compatible(GGML_TYPE_PTQ1_0, 64));
    CHECK(wukong_rsr_is_scale_compatible(GGML_TYPE_PTQ1_0, 128));
    CHECK(!wukong_rsr_is_scale_compatible(GGML_TYPE_PTQ1_0, 256));
    CHECK(!wukong_rsr_is_scale_compatible(GGML_TYPE_PTQ1_0, 48));

    // PQ2_0: qk=128, has_plus2=true
    struct wukong_rsr_type_info pq_info {};
    CHECK(wukong_rsr_get_type_info(GGML_TYPE_PQ2_0, &pq_info));
    CHECK(pq_info.qk == 128);
    CHECK(!pq_info.is_ternary);
    CHECK(pq_info.has_plus2);
    CHECK(wukong_rsr_is_scale_compatible(GGML_TYPE_PQ2_0, 128));
    CHECK(!wukong_rsr_is_scale_compatible(GGML_TYPE_PQ2_0, 256));

    // Q2_0: qk=64, has_plus2=true -> 32,64 compatible; 128,256 incompatible
    CHECK(wukong_rsr_max_scale_compatible_tile(GGML_TYPE_Q2_0) == 64);
    CHECK(wukong_rsr_is_scale_compatible(GGML_TYPE_Q2_0, 32));
    CHECK(wukong_rsr_is_scale_compatible(GGML_TYPE_Q2_0, 64));
    CHECK(!wukong_rsr_is_scale_compatible(GGML_TYPE_Q2_0, 128));
    CHECK(!wukong_rsr_is_scale_compatible(GGML_TYPE_Q2_0, 256));

    // TQ1_0 & TQ2_0: qk=256 -> 32,64,128,256 compatible
    CHECK(wukong_rsr_is_scale_compatible(GGML_TYPE_TQ1_0, 256));
    CHECK(wukong_rsr_is_scale_compatible(GGML_TYPE_TQ2_0, 256));
}

static void test_block_decode_and_plus2_preservation() {
    std::mt19937 rng(12345);
    std::uniform_int_distribution<int> tdist(-1, 1);
    std::uniform_int_distribution<int> q2dist(-1, 2);
    std::uniform_real_distribution<float> sdist(0.005f, 0.25f);

    const ggml_type types[] = {
        GGML_TYPE_PTQ1_0, GGML_TYPE_TQ1_0, GGML_TYPE_TQ2_0, GGML_TYPE_PQ2_0, GGML_TYPE_Q2_0
    };

    for (ggml_type tp : types) {
        struct wukong_rsr_type_info info {};
        CHECK(wukong_rsr_get_type_info(tp, &info));
        const int64_t ncols = info.qk * 3;
        std::vector<float> src_f32(ncols);
        for (int64_t b = 0; b < 3; ++b) {
            const float d = (b == 1) ? 0.0f : sdist(rng);
            for (int32_t j = 0; j < info.qk; ++j) {
                const int code = info.has_plus2 ? q2dist(rng) : tdist(rng);
                src_f32[b * info.qk + j] = static_cast<float>(code) * d;
            }
        }
        // Force explicit +2 values in PQ2_0 / Q2_0 block 0 (never silent map to ternary).
        if (info.has_plus2) {
            const float d0 = 0.125f;
            src_f32[0] = -1.0f * d0;
            src_f32[1] =  0.0f;
            src_f32[2] =  1.0f * d0;
            src_f32[3] =  2.0f * d0;
            // Ensure remaining elements in block 0 don't exceed amax=d0? Wait: quantize_row_pq2_0_ref sets d=amax=2*d0!
            // If amax = 2*d0, then w*id for 2*d0 is 1.0 (+1), whereas for +2 in PQ2_0/Q2_0 the scale d is amax/2 or raw block qs=3!
        }

        std::vector<uint8_t> raw(ggml_row_size(tp, ncols));
        quantize_ref_dispatch(tp, src_f32.data(), raw.data(), ncols);

        // Explicitly inject raw code 3 (+2) into block 0 of PQ2_0/Q2_0 to verify preservation!
        if (tp == GGML_TYPE_PQ2_0) {
            auto * b0 = reinterpret_cast<block_pq2_0 *>(raw.data());
            b0->d = ggml_fp32_to_fp16(0.25f);
            b0->qs[0] = 0xE4u; // 00 (-1), 01 (0), 10 (+1), 11 (+2)
        } else if (tp == GGML_TYPE_Q2_0) {
            auto * b0 = reinterpret_cast<block_q2_0 *>(raw.data());
            b0->d = ggml_fp32_to_fp16(0.25f);
            b0->qs[0] = 0xE4u; // -1, 0, +1, +2
        }

        std::vector<float> ref_f32(ncols);
        dequantize_ref_dispatch(tp, raw.data(), ref_f32.data(), ncols);

        std::vector<int8_t> codes(ncols);
        std::vector<ggml_half> scales(3);
        CHECK(wukong_rsr_decode_row_codes(tp, raw.data(), ncols, codes.data(), scales.data()));

        if (info.has_plus2) {
            CHECK(codes[0] == -1);
            CHECK(codes[1] ==  0);
            CHECK(codes[2] ==  1);
            CHECK(codes[3] ==  2);
        }

        for (int64_t b = 0; b < 3; ++b) {
            const float d = ggml_fp16_to_fp32(scales[b]);
            for (int32_t j = 0; j < info.qk; ++j) {
                const float recon = static_cast<float>(codes[b * info.qk + j]) * d;
                CHECK(recon == ref_f32[b * info.qk + j]);
            }
        }
    }
}

static void test_tile_encode_decode_roundtrip() {
    std::mt19937 rng(98765);
    const int32_t ks[]     = { 2, 3, 4, 5, 6, 7, 8, 10, 12, 16 };
    const int32_t ktiles[] = { 32, 64, 128, 256 };
    const wukong_rsr_encoding encs[] = {
        WUKONG_RSR_ENC_U16_EXPLICIT,
        WUKONG_RSR_ENC_PACKED_U8,
        WUKONG_RSR_ENC_DELTA_VARINT
    };

    for (int32_t k : ks) {
        for (int32_t kt : ktiles) {
            for (int mode = 0; mode < 4; ++mode) {
                // mode 0: mixed ternary
                // mode 1: all-zero tile
                // mode 2: 4-valued with +2 mixed with ternary
                // mode 3: sparse single column
                std::vector<int8_t> codes(static_cast<size_t>(k) * kt, 0);
                std::uniform_int_distribution<int> tdist(-1, 1);
                std::uniform_int_distribution<int> q2dist(-1, 2);
                for (int32_t r = 0; r < k; ++r) {
                    for (int32_t c = 0; c < kt; ++c) {
                        if (mode == 0) {
                            codes[r * kt + c] = static_cast<int8_t>(tdist(rng));
                        } else if (mode == 2) {
                            codes[r * kt + c] = static_cast<int8_t>(q2dist(rng));
                        } else if (mode == 3 && c == kt - 1) {
                            codes[r * kt + c] = (r & 1) ? 2 : -1;
                        }
                    }
                }

                std::vector<ggml_half> scales(k);
                for (int32_t r = 0; r < k; ++r) {
                    scales[r] = ggml_fp32_to_fp16(0.01f * static_cast<float>(r + 1));
                }

                for (bool anti : { false, true }) {
                    for (wukong_rsr_encoding enc : encs) {
                        size_t req_bytes = 0;
                        struct wukong_rsr_tile_stats stats {};
                        CHECK(wukong_rsr_encode_tile(
                            codes.data(), kt, scales.data(), k, kt, enc, anti,
                            nullptr, 0, &req_bytes, &stats));

                        std::vector<uint8_t> blob(req_bytes);
                        size_t written = 0;
                        CHECK(wukong_rsr_encode_tile(
                            codes.data(), kt, scales.data(), k, kt, enc, anti,
                            blob.data(), blob.size(), &written, nullptr));
                        CHECK(written == req_bytes);

                        std::vector<int8_t> dec_codes(static_cast<size_t>(k) * kt, 99);
                        std::vector<ggml_half> dec_scales(k, 0);
                        CHECK(wukong_rsr_decode_tile(
                            blob.data(), blob.size(), k, kt, enc, anti,
                            dec_codes.data(), kt, dec_scales.data()));

                        CHECK(std::memcmp(codes.data(), dec_codes.data(), codes.size()) == 0);
                        CHECK(std::memcmp(scales.data(), dec_scales.data(), scales.size() * sizeof(ggml_half)) == 0);

                        // Also check stats byte-size consistency (excluding scales).
                        const size_t no_scale_bytes = req_bytes - static_cast<size_t>(k) * sizeof(ggml_half);
                        if (enc == WUKONG_RSR_ENC_U16_EXPLICIT) CHECK(no_scale_bytes == stats.bytes_u16_explicit);
                        if (enc == WUKONG_RSR_ENC_PACKED_U8)    CHECK(no_scale_bytes == stats.bytes_packed_u8);
                        if (enc == WUKONG_RSR_ENC_DELTA_VARINT) CHECK(no_scale_bytes == stats.bytes_delta_varint);
                    }
                }
            }
        }
    }
}

static void test_gemv_parity_and_numa_sharding() {
    const ggml_topology_isa_caps isa = make_piledriver_isa();
    ggml_topology_snapshot snap {};
    const bool have_syn = ggml_topology_probe_synthetic_for_test("package:2 node:2 l2cache:2 core:2 pu:1", &isa, &snap);
    CHECK(have_syn);
    CHECK(snap.n_numa_nodes == 4);
    CHECK(snap.n_cus == 8);

    struct case_cfg {
        ggml_type           type;
        int64_t             nrows;
        int64_t             ncols;
        int32_t             k_rows;
        int32_t             k_tile;
        wukong_rsr_encoding enc;
        bool                antipodal;
    };
    const case_cfg cases[] = {
        { GGML_TYPE_PTQ1_0, 131, 512, 4,  128, WUKONG_RSR_ENC_PACKED_U8,    true  },
        { GGML_TYPE_PTQ1_0, 128, 512, 4,  64,  WUKONG_RSR_ENC_DELTA_VARINT, true  },
        { GGML_TYPE_PQ2_0,  129, 256, 6,  128, WUKONG_RSR_ENC_U16_EXPLICIT, true  },
        { GGML_TYPE_Q2_0,   64,  256, 4,  64,  WUKONG_RSR_ENC_PACKED_U8,    false },
        { GGML_TYPE_TQ1_0,  128, 512, 8,  256, WUKONG_RSR_ENC_DELTA_VARINT, true  },
        { GGML_TYPE_TQ2_0,  64,  512, 12, 256, WUKONG_RSR_ENC_PACKED_U8,    true  },
    };

    std::mt19937 rng(5555);
    std::uniform_real_distribution<float> xdist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> sdist(0.01f, 0.2f);
    std::uniform_int_distribution<int> tdist(-1, 1);

    for (const auto & tc : cases) {
        struct wukong_rsr_type_info info {};
        CHECK(wukong_rsr_get_type_info(tc.type, &info));
        const size_t row_bytes = ggml_row_size(tc.type, tc.ncols);
        std::vector<uint8_t> raw(static_cast<size_t>(tc.nrows) * row_bytes);

        std::vector<float> tmp(tc.ncols);
        for (int64_t r = 0; r < tc.nrows; ++r) {
            const int64_t nb = tc.ncols / info.qk;
            for (int64_t b = 0; b < nb; ++b) {
                const float d = sdist(rng);
                for (int32_t j = 0; j < info.qk; ++j) {
                    tmp[b * info.qk + j] = static_cast<float>(tdist(rng)) * d;
                }
            }
            uint8_t * dst_r = raw.data() + static_cast<size_t>(r) * row_bytes;
            quantize_ref_dispatch(tc.type, tmp.data(), dst_r, tc.ncols);

            // Inject explicit +2 codes for PQ2_0 / Q2_0 to prove GEMV preserves +2!
            if (tc.type == GGML_TYPE_PQ2_0) {
                auto * b0 = reinterpret_cast<block_pq2_0 *>(dst_r);
                b0->qs[r % 32] = 0xFFu; // four +2 values
            } else if (tc.type == GGML_TYPE_Q2_0) {
                auto * b0 = reinterpret_cast<block_q2_0 *>(dst_r);
                b0->qs[r % 16] = 0xFFu;
            }
        }

        wukong_rsr_encoded_matrix mat;
        wukong_rsr_screen_summary sum {};
        CHECK(wukong_rsr_build_numa_matrix(
            tc.type, raw.data(), tc.nrows, tc.ncols, tc.k_rows, tc.k_tile,
            tc.enc, tc.antipodal, &snap, &mat, &sum));
        CHECK(sum.scale_compatible);
        CHECK(!mat.slices.empty());

        // Check NUMA distribution across all 4 nodes when n_panels >= 8.
        if (mat.n_panels >= 8) {
            std::set<int32_t> nodes_seen;
            for (const auto & sl : mat.slices) {
                CHECK(sl.slab_ptr != nullptr);
                CHECK((sl.slab_capacity % 4096u) == 0);
                nodes_seen.insert(sl.numa_node_id);
            }
            CHECK(nodes_seen.size() == 4);
        }

        std::vector<float> x(tc.ncols);
        for (int64_t i = 0; i < tc.ncols; ++i) x[i] = xdist(rng);

        std::vector<float> y_rsr(tc.nrows, 0.0f);
        CHECK(wukong_rsr_matrix_gemv_ref(mat, x.data(), y_rsr.data()));

        std::vector<float> f32_row(tc.ncols);
        for (int64_t r = 0; r < tc.nrows; ++r) {
            dequantize_ref_dispatch(tc.type, raw.data() + static_cast<size_t>(r) * row_bytes, f32_row.data(), tc.ncols);
            double acc = 0.0;
            for (int64_t c = 0; c < tc.ncols; ++c) {
                acc += static_cast<double>(f32_row[c]) * static_cast<double>(x[c]);
            }
            const double diff = std::abs(static_cast<double>(y_rsr[r]) - acc);
            const double tol  = 1e-4 * std::max(1.0, std::abs(acc));
            if (diff > tol) {
                std::fprintf(stderr, "GEMV mismatch type=%s r=%lld got=%g ref=%g diff=%g\n",
                             info.name, static_cast<long long>(r), y_rsr[r], acc, diff);
                std::abort();
            }
        }
    }

    // Exercise uniform shard wrapper (returns false on single-node Windows host or true on multi-node Linux).
    std::vector<uint8_t> uniform_buf(4096 * 8, 0);
    (void) wukong_rsr_bind_uniform_shards(uniform_buf.data(), 16, 4, 2048);
}

} // namespace

int main() {
    test_scale_compatibility();
    test_block_decode_and_plus2_preservation();
    test_tile_encode_decode_roundtrip();
    test_gemv_parity_and_numa_sharding();
    std::printf("test-wukong-rsr-meta: ALL PASS\n");
    return 0;
}
