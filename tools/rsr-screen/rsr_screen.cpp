#include "wukong-rsr-meta.h"

#include "ggml.h"
#include "gguf.h"
#include "ggml-topology.h"
#include "../../ggml/src/ggml-quants.h"

#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#    define _CRT_SECURE_NO_WARNINGS 1
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

struct shape_spec {
    const char * label;
    int64_t      ncols; // ne[0] (inner K dimension)
    int64_t      nrows; // ne[1] (output rows)
};

static const shape_spec k_bonsai_shapes[] = {
    { "bonsai2b_ffn_gate_2048x6144",   2048, 6144   },
    { "bonsai2b_ffn_down_6144x2048",   6144, 2048   },
    { "bonsai2b_embd_2048x248320",     2048, 248320 },
    { "bonsai4b_attn_qkv_2560x8192",   2560, 8192   },
    { "bonsai4b_ffn_down_9216x2560",   9216, 2560   },
};

static const int32_t k_default_ks[]     = { 2, 3, 4, 5, 6, 7, 8, 10, 12 };
static const int32_t k_default_ktiles[] = { 32, 64, 128, 256 };

static void fill_realistic_quantized(
        enum ggml_type          type,
        int64_t                 nrows,
        int64_t                 ncols,
        double                  zero_prob,
        double                  plus2_prob,
        uint32_t                seed,
        std::vector<uint8_t>  * out_bytes) {
    struct wukong_rsr_type_info info {};
    wukong_rsr_get_type_info(type, &info);
    const size_t row_bytes = ggml_row_size(type, ncols);
    out_bytes->resize(static_cast<size_t>(nrows) * row_bytes);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    // Match real Bonsai-2 PTQ1_0 per-block FP16 scale distribution (~0.005..0.032).
    std::uniform_real_distribution<float> scale_dist(0.0052f, 0.0318f);

    const double eff_plus2 = info.has_plus2 ? std::max(0.0, std::min(plus2_prob, 1.0 - zero_prob)) : 0.0;
    const double non_zero_rem = std::max(0.0, 1.0 - zero_prob - eff_plus2);
    const double p_neg = zero_prob + non_zero_rem * 0.5;
    const double p_pos = p_neg + non_zero_rem * 0.5;

    std::vector<float> f32_row(static_cast<size_t>(ncols));
    const int64_t nb = ncols / info.qk;

    for (int64_t r = 0; r < nrows; ++r) {
        for (int64_t ib = 0; ib < nb; ++ib) {
            const float d = scale_dist(rng);
            for (int32_t j = 0; j < info.qk; ++j) {
                const double u = u01(rng);
                int8_t code = 0;
                if (u < zero_prob) {
                    code = 0;
                } else if (u < p_neg) {
                    code = -1;
                } else if (u < p_pos) {
                    code = 1;
                } else {
                    code = 2;
                }
                f32_row[static_cast<size_t>(ib) * info.qk + j] = static_cast<float>(code) * d;
            }
        }
        uint8_t * dst_row = out_bytes->data() + static_cast<size_t>(r) * row_bytes;
        switch (type) {
            case GGML_TYPE_PTQ1_0: quantize_row_ptq1_0_ref(f32_row.data(), reinterpret_cast<block_ptq1_0 *>(dst_row), ncols); break;
            case GGML_TYPE_TQ1_0:  quantize_row_tq1_0_ref (f32_row.data(), reinterpret_cast<block_tq1_0  *>(dst_row), ncols); break;
            case GGML_TYPE_TQ2_0:  quantize_row_tq2_0_ref (f32_row.data(), reinterpret_cast<block_tq2_0  *>(dst_row), ncols); break;
            case GGML_TYPE_PQ2_0:  quantize_row_pq2_0_ref (f32_row.data(), reinterpret_cast<block_pq2_0  *>(dst_row), ncols); break;
            case GGML_TYPE_Q2_0:   quantize_row_q2_0_ref  (f32_row.data(), reinterpret_cast<block_q2_0   *>(dst_row), ncols); break;
            default: break;
        }
    }
}

static const char * status_flag_str(const wukong_rsr_screen_summary & s) {
    if (!s.scale_compatible) {
        return "INCOMPAT_SCALE_TILE";
    }
    if (s.arith_savings_negative && s.traffic_exceeds_baseline) {
        return "FAIL_ARITH+TRAFFIC";
    }
    if (s.traffic_exceeds_baseline) {
        return "FLAG_TRAFFIC>BASE";
    }
    if (s.arith_savings_negative) {
        return "FLAG_ARITH<=1.0";
    }
    return "NET_GEMV_WIN";
}

static void print_header() {
    std::printf(
        "%-28s %-7s %3s %5s %4s %5s | %6s/%-6s %5s %6s %5s | %6s %6s %6s %6s | %7s %8s | %s\n",
        "shape", "type", "k", "ktile", "anti", "sc_ok",
        "uniq", "maxU", "occ", "reuse", "anti%",
        "u16_b", "u8_b", "dv_b", "tot_b",
        "prep_ms", "tmp_KiB", "verdict (gemm_be)");
    std::printf(
        "---------------------------- ------- --- ----- ---- ----- | ------------- ----- ------ ----- | ------ ------ ------ ------ | ------- -------- | -----------------\n");
}

static void print_summary_row(const char * label, const wukong_rsr_screen_summary & s) {
    struct wukong_rsr_type_info info {};
    wukong_rsr_get_type_info(s.type, &info);
    std::printf(
        "%-28.28s %-7s %3d %5d %4d %5s | %6.1f/%-6llu %5.2f %6.2f %5.1f | %6.3f %6.3f %6.3f %6.3f | %7.2f %8.1f | %s (M>=%d)\n",
        label,
        info.name,
        s.k_rows,
        s.k_tile,
        s.antipodal ? 1 : 0,
        s.scale_compatible ? "YES" : "NO",
        s.mean_unique_patterns,
        static_cast<unsigned long long>(std::min<uint64_t>(s.max_theoretical_patterns, 999999ULL)),
        s.mean_group_occupancy,
        s.aggregate_reuse_ratio,
        s.antipodal_merge_fraction * 100.0,
        s.bpw_u16_explicit,
        s.bpw_packed_u8,
        s.bpw_delta_varint,
        s.bpw_total,
        s.preprocess_ms,
        static_cast<double>(s.peak_temp_bytes) / 1024.0,
        status_flag_str(s),
        s.gemm_breakeven_m);
}

static void print_json_record(const char * label, const wukong_rsr_screen_summary & s, bool first) {
    struct wukong_rsr_type_info info {};
    wukong_rsr_get_type_info(s.type, &info);
    if (!first) {
        std::printf(",\n");
    }
    std::printf(
        "  {\"shape\":\"%s\",\"type\":\"%s\",\"nrows\":%lld,\"ncols\":%lld,\"k\":%d,\"k_tile\":%d,"
        "\"antipodal\":%s,\"scale_compatible\":%s,\"qk\":%d,\"unique_mean\":%.3f,\"unique_min\":%u,"
        "\"unique_max\":%u,\"max_theoretical\":%llu,\"occupancy\":%.3f,\"zero_col_frac\":%.4f,"
        "\"antipodal_merge_frac\":%.4f,\"reuse_ratio\":%.4f,\"dense_op_ratio\":%.4f,"
        "\"bpw_baseline\":%.4f,\"bpw_u16\":%.4f,\"bpw_u8\":%.4f,\"bpw_delta_varint\":%.4f,"
        "\"bpw_scales\":%.4f,\"bpw_total\":%.4f,\"traffic_exceeds_baseline\":%s,"
        "\"traffic_exceeds_158\":%s,\"arith_savings_negative\":%s,\"gemv_net_win\":%s,"
        "\"gemm_breakeven_m\":%d,\"preprocess_ms\":%.3f,\"peak_temp_bytes\":%zu}",
        label, info.name,
        static_cast<long long>(s.nrows), static_cast<long long>(s.ncols),
        s.k_rows, s.k_tile,
        s.antipodal ? "true" : "false",
        s.scale_compatible ? "true" : "false",
        s.qk,
        s.mean_unique_patterns,
        s.min_unique_patterns,
        s.max_unique_patterns,
        static_cast<unsigned long long>(s.max_theoretical_patterns),
        s.mean_group_occupancy,
        s.zero_col_fraction,
        s.antipodal_merge_fraction,
        s.aggregate_reuse_ratio,
        s.dense_op_ratio,
        s.bpw_baseline,
        s.bpw_u16_explicit,
        s.bpw_packed_u8,
        s.bpw_delta_varint,
        s.bpw_scales,
        s.bpw_total,
        s.traffic_exceeds_baseline ? "true" : "false",
        s.traffic_exceeds_158 ? "true" : "false",
        s.arith_savings_negative ? "true" : "false",
        s.gemv_net_win ? "true" : "false",
        s.gemm_breakeven_m,
        s.preprocess_ms,
        s.peak_temp_bytes);
}

static bool parse_csv_ints(const char * s, std::vector<int32_t> * out) {
    out->clear();
    const char * p = s;
    while (*p) {
        char * end = nullptr;
        long v = std::strtol(p, &end, 10);
        if (end == p) {
            return false;
        }
        out->push_back(static_cast<int32_t>(v));
        if (*end == ',') {
            p = end + 1;
        } else if (*end == '\0') {
            break;
        } else {
            return false;
        }
    }
    return !out->empty();
}

static void print_usage(const char * argv0) {
    std::printf(
        "Usage: %s [options]\n"
        "Options:\n"
        "  --gguf <path>         Load real PTQ1_0/TQ1_0/TQ2_0/PQ2_0/Q2_0 tensors from GGUF\n"
        "  --tensor <substr>     Filter GGUF tensor names by substring\n"
        "  --max-rows <N>        Cap rows scanned per huge tensor (default 4096 for vocab; 0 = unlimited)\n"
        "  --full-vocab          Scan all 248,320 rows of token_embd\n"
        "  --synthetic           Screen realistic Bonsai-2 2B/4B matrices (default when --gguf omitted)\n"
        "  --types <csv>         Types: ptq1_0,tq1_0,pq2_0,q2_0,tq2_0 (default ptq1_0,tq1_0,pq2_0)\n"
        "  --k <csv>             Sweep k values (default 2,3,4,5,6,7,8,10,12)\n"
        "  --ktile <csv>         Sweep k_tile values (default 32,64,128,256)\n"
        "  --zero-prob <p>       Zero weight fraction for synthetic matrices (default 0.333)\n"
        "  --plus2-prob <p>      +2 weight fraction for PQ2_0/Q2_0 (default 0.08)\n"
        "  --sparsity-sweep      Also run sparsity sweep (0.33, 0.50, 0.70, 0.85, 0.92) at k=4,8\n"
        "  --antipodal-ab        Compare antipodal=1 vs antipodal=0\n"
        "  --verify-numa         Verify NUMA slab sharding + GEMV parity on synthetic 4-node Opteron\n"
        "  --json                Emit machine-readable JSON array\n"
        "  -h, --help            Show help\n",
        argv0);
}

static ggml_type parse_type_name(const std::string & s) {
    if (s == "ptq1_0" || s == "PTQ1_0") return GGML_TYPE_PTQ1_0;
    if (s == "tq1_0"  || s == "TQ1_0")  return GGML_TYPE_TQ1_0;
    if (s == "tq2_0"  || s == "TQ2_0")  return GGML_TYPE_TQ2_0;
    if (s == "pq2_0"  || s == "PQ2_0")  return GGML_TYPE_PQ2_0;
    if (s == "q2_0"   || s == "Q2_0")   return GGML_TYPE_Q2_0;
    return GGML_TYPE_COUNT;
}

static void run_numa_check() {
    ggml_topology_isa_caps isa {};
    isa.has_cpuid = true;
    std::snprintf(isa.vendor, sizeof(isa.vendor), "AuthenticAMD");
    isa.family = 0x15u;
    isa.model  = 0x02u;
    isa.avx = isa.fma = isa.fma4 = isa.xop = isa.f16c = isa.topoext = true;

    ggml_topology_snapshot snap {};
    const bool ok_snap = ggml_topology_probe_synthetic_for_test("package:2 node:2 l2cache:2 core:2 pu:1", &isa, &snap);

    std::vector<uint8_t> weights;
    const int64_t nrows = 512, ncols = 512;
    fill_realistic_quantized(GGML_TYPE_PTQ1_0, nrows, ncols, 0.333, 0.0, 42u, &weights);

    wukong_rsr_encoded_matrix mat;
    wukong_rsr_screen_summary sum {};
    const bool ok_build = wukong_rsr_build_numa_matrix(
        GGML_TYPE_PTQ1_0, weights.data(), nrows, ncols, 4, 128,
        WUKONG_RSR_ENC_PACKED_U8, true, ok_snap ? &snap : nullptr, &mat, &sum);

    std::vector<float> x(ncols), y_rsr(nrows), y_ref(nrows, 0.0f);
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> xdist(-1.5f, 1.5f);
    for (int64_t i = 0; i < ncols; ++i) x[i] = xdist(rng);

    const bool ok_gemv = ok_build && wukong_rsr_matrix_gemv_ref(mat, x.data(), y_rsr.data());

    const size_t row_bytes = ggml_row_size(GGML_TYPE_PTQ1_0, ncols);
    std::vector<float> f32_row(ncols);
    double max_err = 0.0;
    for (int64_t r = 0; r < nrows; ++r) {
        dequantize_row_ptq1_0(reinterpret_cast<const block_ptq1_0 *>(weights.data() + r * row_bytes), f32_row.data(), ncols);
        double acc = 0.0;
        for (int64_t c = 0; c < ncols; ++c) acc += static_cast<double>(f32_row[c]) * static_cast<double>(x[c]);
        y_ref[r] = static_cast<float>(acc);
        max_err = std::max(max_err, std::abs(static_cast<double>(y_rsr[r]) - static_cast<double>(y_ref[r])));
    }

    std::printf("\n[NUMA & Parity Verification]\n");
    std::printf("  Synthetic Opteron 6328 snap: ok=%d nodes=%d cus=%d\n",
                ok_snap ? 1 : 0, snap.n_numa_nodes, snap.n_cus);
    std::printf("  Encoded matrix slices=%zu GEMV_ref ok=%d max_abs_err=%.3e\n",
                mat.slices.size(), ok_gemv ? 1 : 0, max_err);
    for (const auto & sl : mat.slices) {
        std::printf("    worker=%d node=%d panels=[%lld,%lld) rows=[%lld,%lld) slab=%zu B (cap=%zu B)\n",
                    sl.worker_idx, sl.numa_node_id,
                    static_cast<long long>(sl.panel_begin), static_cast<long long>(sl.panel_end),
                    static_cast<long long>(sl.row_begin), static_cast<long long>(sl.row_end),
                    sl.slab_bytes, sl.slab_capacity);
    }
}

} // namespace

int main(int argc, char ** argv) {
    std::string gguf_path;
    std::string tensor_filter;
    int64_t     max_rows     = 4096;
    bool        full_vocab   = false;
    bool        json_mode    = false;
    bool        antipodal_ab = false;
    bool        sparsity_swp = false;
    bool        verify_numa  = false;
    double      zero_prob    = 0.333;
    double      plus2_prob   = 0.08;

    std::vector<ggml_type> types = { GGML_TYPE_PTQ1_0, GGML_TYPE_TQ1_0, GGML_TYPE_PQ2_0 };
    std::vector<int32_t> ks(std::begin(k_default_ks), std::end(k_default_ks));
    std::vector<int32_t> ktiles(std::begin(k_default_ktiles), std::end(k_default_ktiles));

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (a == "--gguf" && i + 1 < argc) {
            gguf_path = argv[++i];
        } else if (a == "--tensor" && i + 1 < argc) {
            tensor_filter = argv[++i];
        } else if (a == "--max-rows" && i + 1 < argc) {
            max_rows = std::strtoll(argv[++i], nullptr, 10);
        } else if (a == "--full-vocab") {
            full_vocab = true;
            max_rows = 0;
        } else if (a == "--synthetic") {
            gguf_path.clear();
        } else if (a == "--types" && i + 1 < argc) {
            types.clear();
            std::string csv = argv[++i];
            size_t pos = 0;
            while (pos < csv.size()) {
                size_t comma = csv.find(',', pos);
                if (comma == std::string::npos) comma = csv.size();
                ggml_type t = parse_type_name(csv.substr(pos, comma - pos));
                if (t == GGML_TYPE_COUNT) {
                    std::fprintf(stderr, "Unknown type in --types\n");
                    return 2;
                }
                types.push_back(t);
                pos = comma + 1;
            }
        } else if (a == "--k" && i + 1 < argc) {
            if (!parse_csv_ints(argv[++i], &ks)) return 2;
        } else if (a == "--ktile" && i + 1 < argc) {
            if (!parse_csv_ints(argv[++i], &ktiles)) return 2;
        } else if (a == "--zero-prob" && i + 1 < argc) {
            zero_prob = std::strtod(argv[++i], nullptr);
        } else if (a == "--plus2-prob" && i + 1 < argc) {
            plus2_prob = std::strtod(argv[++i], nullptr);
        } else if (a == "--sparsity-sweep") {
            sparsity_swp = true;
        } else if (a == "--antipodal-ab") {
            antipodal_ab = true;
        } else if (a == "--verify-numa") {
            verify_numa = true;
        } else if (a == "--json") {
            json_mode = true;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return 2;
        }
    }

    if (json_mode) {
        std::printf("[\n");
    } else {
        print_header();
    }

    bool first_json = true;

    auto sweep_matrix = [&](const char * label, ggml_type type, const void * data, int64_t nrows, int64_t ncols) {
        struct wukong_rsr_type_info info {};
        wukong_rsr_get_type_info(type, &info);
        for (int32_t kt : ktiles) {
            if (ncols < kt || (ncols % kt) != 0) {
                continue;
            }
            for (int32_t k : ks) {
                if (k <= 0 || k > WUKONG_RSR_MAX_K_ROWS) {
                    continue;
                }
                for (int pass = 0; pass < (antipodal_ab ? 2 : 1); ++pass) {
                    const bool anti = (pass == 0);
                    wukong_rsr_screen_summary sum {};
                    if (!wukong_rsr_screen_tensor(
                            type, data, nrows, ncols, k, kt,
                            WUKONG_RSR_ENC_DELTA_VARINT, anti, &sum)) {
                        continue;
                    }
                    if (json_mode) {
                        print_json_record(label, sum, first_json);
                        first_json = false;
                    } else {
                        print_summary_row(label, sum);
                    }
                }
            }
        }
    };

    if (!gguf_path.empty()) {
        struct gguf_init_params params {};
        params.no_alloc = true;
        params.ctx = nullptr;
        struct gguf_context * gctx = gguf_init_from_file(gguf_path.c_str(), params);
        if (!gctx) {
            std::fprintf(stderr, "Failed to open GGUF: %s\n", gguf_path.c_str());
            return 1;
        }
        FILE * fp = std::fopen(gguf_path.c_str(), "rb");
        if (!fp) {
            gguf_free(gctx);
            std::fprintf(stderr, "Failed to fopen GGUF: %s\n", gguf_path.c_str());
            return 1;
        }
        const size_t data_off = gguf_get_data_offset(gctx);
        const int64_t nt = gguf_get_n_tensors(gctx);
        int matched = 0;
        for (int64_t tid = 0; tid < nt; ++tid) {
            const char * tname = gguf_get_tensor_name(gctx, tid);
            const ggml_type ttype = gguf_get_tensor_type(gctx, tid);
            if (!wukong_rsr_type_supported(ttype)) {
                continue;
            }
            if (!tensor_filter.empty() && std::string(tname).find(tensor_filter) == std::string::npos) {
                continue;
            }
            const int64_t * ne = gguf_get_tensor_ne(gctx, tid);
            const int64_t ncols = ne[0];
            int64_t nrows = ne[1];
            if (ne[2] != 1 || ne[3] != 1 || nrows <= 0 || ncols <= 0) {
                continue;
            }
            if (max_rows > 0 && nrows > max_rows) {
                nrows = max_rows;
            }
            const size_t row_bytes = ggml_row_size(ttype, ncols);
            const size_t read_bytes = static_cast<size_t>(nrows) * row_bytes;
            std::vector<uint8_t> buf(read_bytes);
            const uint64_t foff = static_cast<uint64_t>(data_off) + gguf_get_tensor_offset(gctx, tid);
#if defined(_WIN32)
            _fseeki64(fp, static_cast<__int64>(foff), SEEK_SET);
#else
            fseeko(fp, static_cast<off_t>(foff), SEEK_SET);
#endif
            if (std::fread(buf.data(), 1, read_bytes, fp) != read_bytes) {
                std::fprintf(stderr, "Failed reading tensor %s\n", tname);
                continue;
            }
            ++matched;
            sweep_matrix(tname, ttype, buf.data(), nrows, ncols);
        }
        std::fclose(fp);
        gguf_free(gctx);
        if (matched == 0) {
            std::fprintf(stderr, "No supported tensors matched in GGUF.\n");
            return 1;
        }
    } else {
        for (const auto & sh : k_bonsai_shapes) {
            int64_t use_rows = sh.nrows;
            std::string lbl = sh.label;
            if (!full_vocab && max_rows > 0 && use_rows > max_rows) {
                use_rows = max_rows;
                lbl += "_s" + std::to_string(use_rows);
            }
            for (ggml_type tp : types) {
                struct wukong_rsr_type_info info {};
                wukong_rsr_get_type_info(tp, &info);
                if ((sh.ncols % info.qk) != 0) {
                    continue;
                }
                std::vector<uint8_t> data;
                fill_realistic_quantized(tp, use_rows, sh.ncols, zero_prob, plus2_prob, 20261207u, &data);
                sweep_matrix(lbl.c_str(), tp, data.data(), use_rows, sh.ncols);
            }
        }
        if (sparsity_swp) {
            const double sparsities[] = { 0.333, 0.50, 0.70, 0.85, 0.92 };
            const int32_t sp_ks[] = { 4, 8 };
            for (double zp : sparsities) {
                std::vector<uint8_t> data;
                fill_realistic_quantized(GGML_TYPE_PTQ1_0, 2048, 2048, zp, 0.0, 777u, &data);
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "sparsity_z%02d_2048x2048", static_cast<int>(zp * 100.0 + 0.5));
                for (int32_t k : sp_ks) {
                    wukong_rsr_screen_summary sum {};
                    if (wukong_rsr_screen_tensor(GGML_TYPE_PTQ1_0, data.data(), 2048, 2048, k, 128, WUKONG_RSR_ENC_DELTA_VARINT, true, &sum)) {
                        if (json_mode) {
                            print_json_record(lbl, sum, first_json);
                            first_json = false;
                        } else {
                            print_summary_row(lbl, sum);
                        }
                    }
                }
            }
        }
    }

    if (json_mode) {
        std::printf("\n]\n");
    } else if (verify_numa) {
        run_numa_check();
    }

    return 0;
}
