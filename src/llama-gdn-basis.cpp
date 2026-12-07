#include "llama-gdn-basis.h"

#include "ggml-topology.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

static inline size_t align_up_sz(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

static uint64_t fnv1a_64(const uint8_t * data, size_t size, uint64_t seed = 14695981039346656037ULL) {
    uint64_t h = seed;
    for (size_t i = 0; i < size; ++i) {
        h ^= (uint64_t) data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

// Symmetric n x n FP64 Jacobi eigensolver; returns eigenvalues sorted descending
// and eigenvectors in column-major V[col * n + row].
static void jacobi_eigh_desc_f64(
        int32_t               n,
        std::vector<double> & A,
        std::vector<double> & out_evals,
        std::vector<double> & out_evecs_col_major) {
    out_evals.assign((size_t) n, 0.0);
    out_evecs_col_major.assign((size_t) n * n, 0.0);

    double max_abs = 0.0;
    for (int32_t i = 0; i < n * n; ++i) {
        const double v = std::fabs(A[i]);
        if (v > max_abs) max_abs = v;
    }

    std::vector<double> V((size_t) n * n, 0.0);
    for (int32_t i = 0; i < n; ++i) {
        V[(size_t) i * n + i] = 1.0;
    }

    if (max_abs > 0.0) {
        const double inv_scale = 1.0 / max_abs;
        for (int32_t i = 0; i < n * n; ++i) {
            A[i] *= inv_scale;
        }
        // Symmetrize
        for (int32_t i = 0; i < n; ++i) {
            for (int32_t j = i + 1; j < n; ++j) {
                const double sym = 0.5 * (A[(size_t) i * n + j] + A[(size_t) j * n + i]);
                A[(size_t) i * n + j] = A[(size_t) j * n + i] = sym;
            }
        }

        const int max_sweeps = (n <= 24) ? 30 : 40;
        for (int sweep = 0; sweep < max_sweeps; ++sweep) {
            double max_off = 0.0;
            for (int32_t p = 0; p < n - 1; ++p) {
                for (int32_t q = p + 1; q < n; ++q) {
                    const double apq = A[(size_t) p * n + q];
                    const double abs_apq = std::fabs(apq);
                    if (abs_apq > max_off) max_off = abs_apq;
                    if (abs_apq <= 1e-15) continue;

                    const double app = A[(size_t) p * n + p];
                    const double aqq = A[(size_t) q * n + q];
                    const double tau = (aqq - app) / (2.0 * apq);
                    const double t   = (tau >= 0.0)
                        ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                    const double c = 1.0 / std::sqrt(1.0 + t * t);
                    const double s = t * c;

                    A[(size_t) p * n + p] = app - t * apq;
                    A[(size_t) q * n + q] = aqq + t * apq;
                    A[(size_t) p * n + q] = 0.0;
                    A[(size_t) q * n + p] = 0.0;

                    for (int32_t k = 0; k < n; ++k) {
                        if (k == p || k == q) continue;
                        const double akp = A[(size_t) k * n + p];
                        const double akq = A[(size_t) k * n + q];
                        const double nkp = c * akp - s * akq;
                        const double nkq = s * akp + c * akq;
                        A[(size_t) k * n + p] = A[(size_t) p * n + k] = nkp;
                        A[(size_t) k * n + q] = A[(size_t) q * n + k] = nkq;
                    }
                    for (int32_t k = 0; k < n; ++k) {
                        const double vkp = V[(size_t) k * n + p];
                        const double vkq = V[(size_t) k * n + q];
                        V[(size_t) k * n + p] = c * vkp - s * vkq;
                        V[(size_t) k * n + q] = s * vkp + c * vkq;
                    }
                }
            }
            if (max_off <= 1e-13) break;
        }
    }

    std::vector<int32_t> order((size_t) n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        return A[(size_t) a * n + a] > A[(size_t) b * n + b];
    });

    for (int32_t j = 0; j < n; ++j) {
        const int32_t col = order[j];
        out_evals[j] = A[(size_t) col * n + col] * max_abs;
        double n2 = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            const double val = V[(size_t) i * n + col];
            out_evecs_col_major[(size_t) j * n + i] = val;
            n2 += val * val;
        }
        const double inv = n2 > 0.0 ? (1.0 / std::sqrt(n2)) : 1.0;
        for (int32_t i = 0; i < n; ++i) {
            out_evecs_col_major[(size_t) j * n + i] *= inv;
        }
    }
}

// Two-pass Modified Gram-Schmidt orthogonalization in FP64 with coordinate-vector repair
// (Giraud et al. 2005 / Appendix B Endpoint fit).
static void orth_cols_against_E_f64(
        int32_t               d_v,
        int32_t               c_e,
        const float         * E,
        int32_t               E_stride,
        int32_t               ncols,
        std::vector<double> & cols_col_major,
        double                rel_tol) {
    if (ncols <= 0) return;

    double max_col_norm = 0.0;
    for (int32_t j = 0; j < ncols; ++j) {
        double n2 = 0.0;
        const double * col = cols_col_major.data() + (size_t) j * d_v;
        for (int32_t i = 0; i < d_v; ++i) n2 += col[i] * col[i];
        max_col_norm = std::max(max_col_norm, std::sqrt(n2));
    }
    const double abs_tol = std::max(1e-12, rel_tol * max_col_norm);

    auto project_one = [&](int32_t j, double * vec) -> double {
        for (int pass = 0; pass < 2; ++pass) {
            if (c_e > 0 && E) {
                for (int32_t e = 0; e < c_e; ++e) {
                    const float * ecol = E + (size_t) e * E_stride;
                    double dot = 0.0;
                    for (int32_t i = 0; i < d_v; ++i) dot += vec[i] * (double) ecol[i];
                    for (int32_t i = 0; i < d_v; ++i) vec[i] -= dot * (double) ecol[i];
                }
            }
            for (int32_t p = 0; p < j; ++p) {
                const double * pcol = cols_col_major.data() + (size_t) p * d_v;
                double dot = 0.0;
                for (int32_t i = 0; i < d_v; ++i) dot += vec[i] * pcol[i];
                for (int32_t i = 0; i < d_v; ++i) vec[i] -= dot * pcol[i];
            }
        }
        double n2 = 0.0;
        for (int32_t i = 0; i < d_v; ++i) n2 += vec[i] * vec[i];
        return std::sqrt(n2);
    };

    for (int32_t j = 0; j < ncols; ++j) {
        double * col = cols_col_major.data() + (size_t) j * d_v;
        double nrm   = project_one(j, col);
        if (nrm <= abs_tol || !std::isfinite(nrm)) {
            // Replace with the standard coordinate vector having the largest projected norm
            double  best_nrm = -1.0;
            int32_t best_coord = 0;
            std::vector<double> cand((size_t) d_v, 0.0);
            for (int32_t coord = 0; coord < d_v; ++coord) {
                std::fill(cand.begin(), cand.end(), 0.0);
                cand[coord] = 1.0;
                const double cn = project_one(j, cand.data());
                if (cn > best_nrm) {
                    best_nrm   = cn;
                    best_coord = coord;
                }
            }
            std::fill(col, col + d_v, 0.0);
            col[best_coord] = 1.0;
            nrm = project_one(j, col);
        }
        const double inv = nrm > 0.0 ? (1.0 / nrm) : 1.0;
        for (int32_t i = 0; i < d_v; ++i) {
            col[i] *= inv;
        }
    }
}

} // namespace

// ============================================================================
// llama_gdn_basis_bank
// ============================================================================

llama_gdn_basis_bank::llama_gdn_basis_bank(const llama_gdn_basis_params & params) {
    init_default_orthogonal(params);
}

bool llama_gdn_basis_bank::init_default_orthogonal(const llama_gdn_basis_params & params) {
    if (params.n_layers <= 0 || params.n_heads_v <= 0 || params.d_v <= 0 ||
        params.rank_shared < 0 || params.rank_shared > params.d_v) {
        return false;
    }
    params_            = params;
    col_stride_floats_ = (int32_t) align_up_sz((size_t) params_.d_v, 4);

    const size_t total = (size_t) params_.n_groups() * group_basis_stride_floats();
    data_.assign(total, 0.0f);

    if (params_.rank_shared > 0) {
        for (int32_t g = 0; g < params_.n_groups(); ++g) {
            for (int32_t h = 0; h < params_.n_heads_v; ++h) {
                float * E = get_basis_for_group_mut(g, h);
                for (int32_t j = 0; j < params_.rank_shared; ++j) {
                    E[(size_t) j * col_stride_floats_ + j] = 1.0f;
                }
            }
        }
    }
    return true;
}

const float * llama_gdn_basis_bank::get_basis_for_group(int32_t group, int32_t head_v) const {
    if (group < 0 || group >= params_.n_groups() || head_v < 0 || head_v >= params_.n_heads_v) {
        return nullptr;
    }
    if (params_.rank_shared == 0) {
        return nullptr;
    }
    return data_.data() + (size_t) group * group_basis_stride_floats() + (size_t) head_v * head_basis_stride_floats();
}

float * llama_gdn_basis_bank::get_basis_for_group_mut(int32_t group, int32_t head_v) {
    if (group < 0 || group >= params_.n_groups() || head_v < 0 || head_v >= params_.n_heads_v) {
        return nullptr;
    }
    if (params_.rank_shared == 0) {
        return nullptr;
    }
    return data_.data() + (size_t) group * group_basis_stride_floats() + (size_t) head_v * head_basis_stride_floats();
}

const float * llama_gdn_basis_bank::get_basis_for_layer(int32_t layer, int32_t head_v) const {
    return get_basis_for_group(params_.group_for_layer(layer), head_v);
}

const float * llama_gdn_basis_bank::get_group_base(int32_t group) const {
    if (group < 0 || group >= params_.n_groups() || params_.rank_shared == 0) {
        return nullptr;
    }
    return data_.data() + (size_t) group * group_basis_stride_floats();
}

size_t llama_gdn_basis_bank::shared_bytes(bool int8_basis) const {
    const size_t n_gh = (size_t) params_.n_groups() * (size_t) params_.n_heads_v;
    const size_t c    = (size_t) params_.rank_shared;
    const size_t dv   = (size_t) params_.d_v;
    if (c == 0) return 0;
    if (!int8_basis) {
        return n_gh * dv * c * sizeof(float);
    }
    // INT8 codes [d_v * c] + FP32 column scales [c] + FP32 triangular QR correction [c * (c + 1) / 2]
    return n_gh * (dv * c * sizeof(int8_t) + c * sizeof(float) + (c * (c + 1) / 2) * sizeof(float));
}

double llama_gdn_basis_bank::max_orthonormality_error() const {
    if (params_.rank_shared <= 0) return 0.0;
    double max_err = 0.0;
    const int32_t c  = params_.rank_shared;
    const int32_t dv = params_.d_v;
    for (int32_t g = 0; g < params_.n_groups(); ++g) {
        for (int32_t h = 0; h < params_.n_heads_v; ++h) {
            const float * E = get_basis_for_group(g, h);
            for (int32_t j0 = 0; j0 < c; ++j0) {
                const float * e0 = E + (size_t) j0 * col_stride_floats_;
                for (int32_t j1 = j0; j1 < c; ++j1) {
                    const float * e1 = E + (size_t) j1 * col_stride_floats_;
                    double dot = 0.0;
                    for (int32_t i = 0; i < dv; ++i) {
                        dot += (double) e0[i] * (double) e1[i];
                    }
                    const double err = std::fabs(dot - (j0 == j1 ? 1.0 : 0.0));
                    if (err > max_err) max_err = err;
                }
            }
        }
    }
    return max_err;
}

namespace {
struct basis_file_header {
    char     magic[4]; // "BGEB"
    uint32_t version;  // 1
    int32_t  n_layers;
    int32_t  n_heads_v;
    int32_t  n_heads_k;
    int32_t  d_k;
    int32_t  d_v;
    int32_t  group_size;
    int32_t  rank_shared;
    int32_t  rank_res;
    int32_t  col_stride_floats;
    uint32_t reserved;
    uint64_t payload_bytes;
    uint64_t checksum;
};
} // namespace

bool llama_gdn_basis_bank::save_bytes(std::vector<uint8_t> & out) const {
    const size_t payload_sz = data_.size() * sizeof(float);
    basis_file_header hdr{};
    memcpy(hdr.magic, "BGEB", 4);
    hdr.version           = 1;
    hdr.n_layers          = params_.n_layers;
    hdr.n_heads_v         = params_.n_heads_v;
    hdr.n_heads_k         = params_.n_heads_k;
    hdr.d_k               = params_.d_k;
    hdr.d_v               = params_.d_v;
    hdr.group_size        = params_.group_size;
    hdr.rank_shared       = params_.rank_shared;
    hdr.rank_res          = params_.rank_res;
    hdr.col_stride_floats = col_stride_floats_;
    hdr.payload_bytes     = (uint64_t) payload_sz;
    hdr.checksum          = fnv1a_64(reinterpret_cast<const uint8_t *>(data_.data()), payload_sz);

    out.resize(sizeof(hdr) + payload_sz);
    memcpy(out.data(), &hdr, sizeof(hdr));
    if (payload_sz > 0) {
        memcpy(out.data() + sizeof(hdr), data_.data(), payload_sz);
    }
    return true;
}

bool llama_gdn_basis_bank::load_bytes(const uint8_t * data, size_t size) {
    if (!data || size < sizeof(basis_file_header)) {
        return false;
    }
    basis_file_header hdr{};
    memcpy(&hdr, data, sizeof(hdr));
    if (memcmp(hdr.magic, "BGEB", 4) != 0 || hdr.version != 1) {
        return false;
    }
    if (hdr.n_layers <= 0 || hdr.n_heads_v <= 0 || hdr.d_v <= 0 ||
        hdr.rank_shared < 0 || hdr.rank_shared > hdr.d_v ||
        hdr.col_stride_floats < hdr.d_v) {
        return false;
    }
    if (size != sizeof(hdr) + (size_t) hdr.payload_bytes) {
        return false;
    }
    const uint8_t * payload = data + sizeof(hdr);
    if (fnv1a_64(payload, (size_t) hdr.payload_bytes) != hdr.checksum) {
        return false;
    }

    llama_gdn_basis_params p;
    p.n_layers    = hdr.n_layers;
    p.n_heads_v   = hdr.n_heads_v;
    p.n_heads_k   = hdr.n_heads_k;
    p.d_k         = hdr.d_k;
    p.d_v         = hdr.d_v;
    p.group_size  = hdr.group_size;
    p.rank_shared = hdr.rank_shared;
    p.rank_res    = hdr.rank_res;

    const size_t expected_floats =
        (size_t) p.n_groups() * (size_t) p.n_heads_v * (size_t) p.rank_shared * (size_t) hdr.col_stride_floats;
    if ((size_t) hdr.payload_bytes != expected_floats * sizeof(float)) {
        return false;
    }

    params_            = p;
    col_stride_floats_ = hdr.col_stride_floats;
    data_.resize(expected_floats);
    if (hdr.payload_bytes > 0) {
        memcpy(data_.data(), payload, (size_t) hdr.payload_bytes);
    }
    return true;
}

// ============================================================================
// llama_gdn_calib_accumulator
// ============================================================================

llama_gdn_calib_accumulator::llama_gdn_calib_accumulator(const llama_gdn_basis_params & params)
    : params_(params) {
    reset();
}

void llama_gdn_calib_accumulator::reset() {
    const size_t n_gh = (size_t) params_.n_groups() * (size_t) params_.n_heads_v;
    moments_.assign(n_gh * (size_t) params_.d_v * (size_t) params_.d_v, 0.0);
    counts_.assign(n_gh, 0);
}

void llama_gdn_calib_accumulator::add_readout(int32_t layer, int32_t head_v, const float * y_dv) {
    add_readout_batch(layer, head_v, y_dv, 1, params_.d_v);
}

void llama_gdn_calib_accumulator::add_readout_batch(
        int32_t layer, int32_t head_v, const float * ys, int64_t n_vecs, int64_t stride_floats) {
    if (!ys || n_vecs <= 0 || layer < 0 || layer >= params_.n_layers || head_v < 0 || head_v >= params_.n_heads_v) {
        return;
    }
    const int32_t g  = params_.group_for_layer(layer);
    const int32_t dv = params_.d_v;
    const size_t  gh = (size_t) g * (size_t) params_.n_heads_v + (size_t) head_v;
    double * M       = moments_.data() + gh * (size_t) dv * dv;

    for (int64_t t = 0; t < n_vecs; ++t) {
        const float * y = ys + (size_t) t * (size_t) stride_floats;
        for (int32_t i = 0; i < dv; ++i) {
            const double yi = (double) y[i];
            if (yi == 0.0) continue;
            double * row = M + (size_t) i * dv;
            for (int32_t j = i; j < dv; ++j) {
                row[j] += yi * (double) y[j];
            }
        }
    }
    counts_[gh] += (uint64_t) n_vecs;
}

uint64_t llama_gdn_calib_accumulator::sample_count(int32_t group, int32_t head_v) const {
    if (group < 0 || group >= params_.n_groups() || head_v < 0 || head_v >= params_.n_heads_v) {
        return 0;
    }
    return counts_[(size_t) group * (size_t) params_.n_heads_v + (size_t) head_v];
}

bool llama_gdn_calib_accumulator::finalize(llama_gdn_basis_bank & out_bank) const {
    if (!out_bank.init_default_orthogonal(params_)) {
        return false;
    }
    if (params_.rank_shared == 0) {
        return true;
    }

    const int32_t dv = params_.d_v;
    const int32_t c  = params_.rank_shared;
    const int32_t ng = params_.n_groups();
    const int32_t nh = params_.n_heads_v;

    std::vector<double> A((size_t) dv * dv);
    std::vector<double> evals((size_t) dv);
    std::vector<double> evecs((size_t) dv * dv);
    std::vector<double> E_cols((size_t) c * dv);

    for (int32_t g = 0; g < ng; ++g) {
        for (int32_t h = 0; h < nh; ++h) {
            const size_t gh = (size_t) g * nh + h;
            if (counts_[gh] == 0) {
                continue;
            }
            const double * M = moments_.data() + gh * (size_t) dv * dv;
            for (int32_t i = 0; i < dv; ++i) {
                for (int32_t j = i; j < dv; ++j) {
                    const double v = M[(size_t) i * dv + j];
                    A[(size_t) i * dv + j] = A[(size_t) j * dv + i] = v;
                }
            }

            jacobi_eigh_desc_f64(dv, A, evals, evecs);

            for (int32_t j = 0; j < c; ++j) {
                memcpy(E_cols.data() + (size_t) j * dv, evecs.data() + (size_t) j * dv, (size_t) dv * sizeof(double));
            }
            orth_cols_against_E_f64(dv, 0, nullptr, 0, c, E_cols, 1e-10);

            float * dst = out_bank.get_basis_for_group_mut(g, h);
            for (int32_t j = 0; j < c; ++j) {
                float * dst_col = dst + (size_t) j * out_bank.col_stride_floats();
                for (int32_t i = 0; i < dv; ++i) {
                    dst_col[i] = (float) E_cols[(size_t) j * dv + i];
                }
            }
        }
    }

    return true;
}

// ============================================================================
// Endpoint Fit (Prompt Processing -> Compressed Factors)
// ============================================================================

static void compute_C_and_R(
        int32_t               d_k,
        int32_t               d_v,
        int32_t               c,
        const float         * S_T,
        bool                  s_is_dv_by_dk,
        const float         * E,
        int32_t               E_stride,
        float               * C_out,
        int32_t               C_stride,
        std::vector<double> & R_row_major) {
    R_row_major.resize((size_t) d_k * d_v);
    for (int32_t k = 0; k < d_k; ++k) {
        double * r_row = R_row_major.data() + (size_t) k * d_v;
        for (int32_t v = 0; v < d_v; ++v) {
            r_row[v] = (double) (s_is_dv_by_dk ? S_T[(size_t) v * d_k + k] : S_T[(size_t) k * d_v + v]);
        }
        if (c > 0 && E) {
            for (int32_t j = 0; j < c; ++j) {
                const float * ej = E + (size_t) j * E_stride;
                double dot = 0.0;
                for (int32_t v = 0; v < d_v; ++v) {
                    dot += r_row[v] * (double) ej[v];
                }
                if (C_out) {
                    C_out[(size_t) j * C_stride + k] = (float) dot;
                }
                for (int32_t v = 0; v < d_v; ++v) {
                    r_row[v] -= dot * (double) ej[v];
                }
            }
        }
    }
}

bool llama_gdn_fit_endpoint_randomized(
        int32_t       d_k,
        int32_t       d_v,
        int32_t       c,
        int32_t       r,
        const float * S_T,
        bool          s_is_dv_by_dk,
        const float * E,
        int32_t       E_col_stride_floats,
        float       * C_out,
        int32_t       C_col_stride_floats,
        float       * B_out,
        int32_t       B_col_stride_floats,
        float       * U_out,
        int32_t       U_col_stride_floats,
        uint32_t      seed,
        int32_t       oversample,
        int32_t       n_power_it) {
    if (!S_T || d_k <= 0 || d_v <= 0 || c < 0 || r < 0 || c + r > d_v) {
        return false;
    }
    if (c > 0 && (!E || E_col_stride_floats < d_v || !C_out || C_col_stride_floats < d_k)) {
        return false;
    }
    if (r > 0 && (!B_out || B_col_stride_floats < d_k || !U_out || U_col_stride_floats < d_v)) {
        return false;
    }

    std::vector<double> R;
    compute_C_and_R(d_k, d_v, c, S_T, s_is_dv_by_dk, E, E_col_stride_floats, C_out, C_col_stride_floats, R);

    if (r == 0) {
        return true;
    }

    constexpr double kEpsFp32 = 1.1920928955078125e-7;
    const double rel_tol      = 8.0 * kEpsFp32;
    const int32_t q_width     = std::min<int32_t>(d_v, r + std::max<int32_t>(0, oversample));

    // 1. Gaussian sketch Omega [d_v x q_width] (column-major)
    std::mt19937 rng(seed);
    std::normal_distribution<double> ndist(0.0, 1.0);
    std::vector<double> Omega((size_t) q_width * d_v);
    for (double & x : Omega) {
        x = ndist(rng);
    }

    // 2. Q_0 = orth(R^T * Omega) [d_v x q_width]
    std::vector<double> Y((size_t) q_width * d_k, 0.0); // R * Q [d_k x q_width]
    std::vector<double> Q((size_t) q_width * d_v, 0.0);
    // First compute R_T_Omega = R^T * (R * Omega) or directly Q_0 = R^T * Omega (Wait: Appendix B Eq: Q_0 = orth(R^T Omega) or Y_0 = R Omega -> orth?)
    // Wait: R has shape [d_k x d_v], so R^T * Omega requires Omega in R^{d_k x q_width} OR R * Omega requires Omega in R^{d_v x q_width}.
    // For d_k = d_v = 128 they match; for general (d_k, d_v), right-subspace sketch uses Omega in R^{d_k x q_width}: Q_0 = orth(R^T * Omega).
    std::vector<double> Omega_k((size_t) q_width * d_k);
    if (d_k == d_v) {
        Omega_k = Omega;
    } else {
        for (double & x : Omega_k) x = ndist(rng);
    }

    for (int32_t col = 0; col < q_width; ++col) {
        const double * om = Omega_k.data() + (size_t) col * d_k;
        double * qcol     = Q.data() + (size_t) col * d_v;
        for (int32_t k = 0; k < d_k; ++k) {
            const double w = om[k];
            const double * r_row = R.data() + (size_t) k * d_v;
            for (int32_t v = 0; v < d_v; ++v) {
                qcol[v] += r_row[v] * w;
            }
        }
    }
    orth_cols_against_E_f64(d_v, c, E, E_col_stride_floats, q_width, Q, rel_tol);

    // 3. Power iterations: Y = R * Q, Q = orth(R^T * Y)
    for (int32_t it = 0; it < n_power_it; ++it) {
        std::fill(Y.begin(), Y.end(), 0.0);
        for (int32_t col = 0; col < q_width; ++col) {
            const double * qcol = Q.data() + (size_t) col * d_v;
            double * ycol       = Y.data() + (size_t) col * d_k;
            for (int32_t k = 0; k < d_k; ++k) {
                const double * r_row = R.data() + (size_t) k * d_v;
                double dot = 0.0;
                for (int32_t v = 0; v < d_v; ++v) dot += r_row[v] * qcol[v];
                ycol[k] = dot;
            }
        }
        std::fill(Q.begin(), Q.end(), 0.0);
        for (int32_t col = 0; col < q_width; ++col) {
            const double * ycol = Y.data() + (size_t) col * d_k;
            double * qcol       = Q.data() + (size_t) col * d_v;
            for (int32_t k = 0; k < d_k; ++k) {
                const double w = ycol[k];
                const double * r_row = R.data() + (size_t) k * d_v;
                for (int32_t v = 0; v < d_v; ++v) {
                    qcol[v] += r_row[v] * w;
                }
            }
        }
        orth_cols_against_E_f64(d_v, c, E, E_col_stride_floats, q_width, Q, rel_tol);
    }

    // 4. Z = R * Q [d_k x q_width]
    std::fill(Y.begin(), Y.end(), 0.0);
    for (int32_t col = 0; col < q_width; ++col) {
        const double * qcol = Q.data() + (size_t) col * d_v;
        double * zcol       = Y.data() + (size_t) col * d_k;
        for (int32_t k = 0; k < d_k; ++k) {
            const double * r_row = R.data() + (size_t) k * d_v;
            double dot = 0.0;
            for (int32_t v = 0; v < d_v; ++v) dot += r_row[v] * qcol[v];
            zcol[k] = dot;
        }
    }

    // 5. Symmetrized G_Z = Z^T * Z [q_width x q_width]
    std::vector<double> Gz((size_t) q_width * q_width, 0.0);
    for (int32_t a = 0; a < q_width; ++a) {
        const double * za = Y.data() + (size_t) a * d_k;
        for (int32_t b = a; b < q_width; ++b) {
            const double * zb = Y.data() + (size_t) b * d_k;
            double dot = 0.0;
            for (int32_t k = 0; k < d_k; ++k) dot += za[k] * zb[k];
            Gz[(size_t) a * q_width + b] = Gz[(size_t) b * q_width + a] = dot;
        }
    }
    std::vector<double> evals, Vr;
    jacobi_eigh_desc_f64(q_width, Gz, evals, Vr);

    // 6. Map back U = Q * Vr[:, 0:r-1], project against E and orthonormalize
    std::vector<double> U_cols((size_t) r * d_v, 0.0);
    for (int32_t j = 0; j < r; ++j) {
        const double * vr_col = Vr.data() + (size_t) j * q_width;
        double * u_col        = U_cols.data() + (size_t) j * d_v;
        for (int32_t col = 0; col < q_width; ++col) {
            const double w      = vr_col[col];
            const double * qcol = Q.data() + (size_t) col * d_v;
            for (int32_t v = 0; v < d_v; ++v) {
                u_col[v] += qcol[v] * w;
            }
        }
    }
    orth_cols_against_E_f64(d_v, c, E, E_col_stride_floats, r, U_cols, rel_tol);

    // 7. Store U_out and refit B_out = R * U
    for (int32_t j = 0; j < r; ++j) {
        const double * u_col = U_cols.data() + (size_t) j * d_v;
        float * u_dst        = U_out + (size_t) j * U_col_stride_floats;
        float * b_dst        = B_out + (size_t) j * B_col_stride_floats;
        for (int32_t v = 0; v < d_v; ++v) {
            u_dst[v] = (float) u_col[v];
        }
        for (int32_t k = 0; k < d_k; ++k) {
            const double * r_row = R.data() + (size_t) k * d_v;
            double dot = 0.0;
            for (int32_t v = 0; v < d_v; ++v) {
                dot += r_row[v] * (double) u_dst[v];
            }
            b_dst[k] = (float) dot;
        }
    }

    return true;
}

bool llama_gdn_fit_endpoint_exact(
        int32_t       d_k,
        int32_t       d_v,
        int32_t       c,
        int32_t       r,
        const float * S_T,
        bool          s_is_dv_by_dk,
        const float * E,
        int32_t       E_col_stride_floats,
        float       * C_out,
        int32_t       C_col_stride_floats,
        float       * B_out,
        int32_t       B_col_stride_floats,
        float       * U_out,
        int32_t       U_col_stride_floats) {
    if (!S_T || d_k <= 0 || d_v <= 0 || c < 0 || r < 0 || c + r > d_v) {
        return false;
    }
    if (c > 0 && (!E || E_col_stride_floats < d_v || !C_out || C_col_stride_floats < d_k)) {
        return false;
    }
    if (r > 0 && (!B_out || B_col_stride_floats < d_k || !U_out || U_col_stride_floats < d_v)) {
        return false;
    }

    std::vector<double> R;
    compute_C_and_R(d_k, d_v, c, S_T, s_is_dv_by_dk, E, E_col_stride_floats, C_out, C_col_stride_floats, R);

    if (r == 0) {
        return true;
    }

    // Form G_R = R^T * R [d_v x d_v]
    std::vector<double> Gr((size_t) d_v * d_v, 0.0);
    for (int32_t k = 0; k < d_k; ++k) {
        const double * r_row = R.data() + (size_t) k * d_v;
        for (int32_t i = 0; i < d_v; ++i) {
            const double ri = r_row[i];
            if (ri == 0.0) continue;
            for (int32_t j = i; j < d_v; ++j) {
                Gr[(size_t) i * d_v + j] += ri * r_row[j];
            }
        }
    }
    for (int32_t i = 0; i < d_v; ++i) {
        for (int32_t j = i + 1; j < d_v; ++j) {
            Gr[(size_t) j * d_v + i] = Gr[(size_t) i * d_v + j];
        }
    }

    std::vector<double> evals, evecs;
    jacobi_eigh_desc_f64(d_v, Gr, evals, evecs);

    std::vector<double> U_cols((size_t) r * d_v);
    for (int32_t j = 0; j < r; ++j) {
        memcpy(U_cols.data() + (size_t) j * d_v, evecs.data() + (size_t) j * d_v, (size_t) d_v * sizeof(double));
    }
    orth_cols_against_E_f64(d_v, c, E, E_col_stride_floats, r, U_cols, 1e-10);

    for (int32_t j = 0; j < r; ++j) {
        const double * u_col = U_cols.data() + (size_t) j * d_v;
        float * u_dst        = U_out + (size_t) j * U_col_stride_floats;
        float * b_dst        = B_out + (size_t) j * B_col_stride_floats;
        for (int32_t v = 0; v < d_v; ++v) {
            u_dst[v] = (float) u_col[v];
        }
        for (int32_t k = 0; k < d_k; ++k) {
            const double * r_row = R.data() + (size_t) k * d_v;
            double dot = 0.0;
            for (int32_t v = 0; v < d_v; ++v) {
                dot += r_row[v] * (double) u_dst[v];
            }
            b_dst[k] = (float) dot;
        }
    }

    return true;
}

// ============================================================================
// Memory Accounting (Eq. 5 of arXiv:2612.02307)
// ============================================================================

llama_gdn_memory_report llama_gdn_compute_memory_report(
        const llama_gdn_basis_params & params,
        int32_t                        batch_size,
        int32_t                        coeff_fmt,
        bool                           u_fp16,
        bool                           e_int8) {
    llama_gdn_memory_report rep{};
    const size_t N  = (size_t) std::max(1, batch_size);
    const size_t L  = (size_t) params.n_layers;
    const size_t H  = (size_t) params.n_heads_v;
    const size_t G  = (size_t) params.n_groups();
    const size_t dk = (size_t) params.d_k;
    const size_t dv = (size_t) params.d_v;
    const size_t c  = (size_t) params.rank_shared;
    const size_t r  = (size_t) params.rank_res;

    rep.dense_fp32_bytes = N * L * H * dk * dv * sizeof(float);

    size_t c_bytes_per_head = 0;
    size_t b_bytes_per_head = 0;
    switch (coeff_fmt) {
        case 0: // FP32
            c_bytes_per_head = dk * c * 4;
            b_bytes_per_head = dk * r * 4;
            break;
        case 1: // FP16
            c_bytes_per_head = dk * c * 2;
            b_bytes_per_head = dk * r * 2;
            break;
        case 2: // INT8
            c_bytes_per_head = dk * c * 1 + c * 4;
            b_bytes_per_head = dk * r * 1 + r * 4;
            break;
        case 3: // MIXED FP16 C / INT8 B
            c_bytes_per_head = dk * c * 2;
            b_bytes_per_head = dk * r * 1 + r * 4;
            break;
        case 4: // MIXED INT8 C / FP16 B
        default:
            c_bytes_per_head = dk * c * 1 + c * 4;
            b_bytes_per_head = dk * r * 2;
            break;
    }

    const size_t u_bytes_per_head = dv * r * (u_fp16 ? 2u : 4u);
    rep.compressed_private_bytes = N * L * H * (c_bytes_per_head + b_bytes_per_head + u_bytes_per_head);

    if (c == 0) {
        rep.compressed_shared_bytes = 0;
    } else if (!e_int8) {
        rep.compressed_shared_bytes = G * H * dv * c * sizeof(float);
    } else {
        rep.compressed_shared_bytes = G * H * (dv * c + c * 4 + (c * (c + 1) / 2) * 4);
    }

    rep.compressed_total_bytes = rep.compressed_private_bytes + rep.compressed_shared_bytes;
    rep.compression_ratio      = rep.compressed_total_bytes > 0
        ? (double) rep.dense_fp32_bytes / (double) rep.compressed_total_bytes
        : 0.0;
    return rep;
}

// ============================================================================
// llama_gdn_comp_checkpoint_store
// ============================================================================

llama_gdn_comp_checkpoint_store::~llama_gdn_comp_checkpoint_store() = default;

bool llama_gdn_comp_checkpoint_store::init(
        const llama_gdn_basis_params & params,
        uint32_t                       n_seqs,
        uint32_t                       n_rs_seq,
        size_t                         head_stride_bytes,
        size_t                         head_logical_bytes,
        int32_t                        coeff_fmt,
        int32_t                        update_mode,
        uint32_t                       comp_flags) {
    if (params.n_layers <= 0 || params.n_heads_v <= 0 || n_seqs == 0 ||
        head_stride_bytes == 0 || head_logical_bytes == 0 || head_logical_bytes > head_stride_bytes) {
        return false;
    }

    params_             = params;
    n_seqs_             = n_seqs;
    n_rs_seq_           = n_rs_seq;
    head_stride_bytes_  = head_stride_bytes;
    head_logical_bytes_ = head_logical_bytes;
    coeff_fmt_          = coeff_fmt;
    update_mode_        = update_mode;
    comp_flags_         = comp_flags;

    const size_t n_rows_per_layer = (size_t) n_seqs_ * n_slots_per_seq();
    const size_t row_bytes        = (size_t) params_.n_heads_v * head_stride_bytes_;
    const size_t layer_bytes      = n_rows_per_layer * row_bytes;

    ring_head_.assign(n_seqs_, 0);
    rs_avail_.assign(n_seqs_, 0);
    data_.assign((size_t) params_.n_layers * layer_bytes, 0);

    // Bind recurrent heads across NUMA nodes when supported
    for (int32_t il = 0; il < params_.n_layers; ++il) {
        uint8_t * lbase = data_.data() + (size_t) il * layer_bytes;
        ggml_topology_bind_recurrent_numa_heads(
            lbase, (int64_t) n_rows_per_layer, row_bytes,
            (int64_t) params_.n_heads_v, head_stride_bytes_);
    }

    return true;
}

void llama_gdn_comp_checkpoint_store::clear(bool zero_data) {
    std::fill(ring_head_.begin(), ring_head_.end(), 0);
    std::fill(rs_avail_.begin(), rs_avail_.end(), 0);
    if (zero_data && !data_.empty()) {
        memset(data_.data(), 0, data_.size());
    }
}

uint32_t llama_gdn_comp_checkpoint_store::active_slot(uint32_t seq_id) const {
    return seq_id < n_seqs_ ? ring_head_[seq_id] : 0;
}

uint32_t llama_gdn_comp_checkpoint_store::available_rollbacks(uint32_t seq_id) const {
    return seq_id < n_seqs_ ? rs_avail_[seq_id] : 0;
}

void * llama_gdn_comp_checkpoint_store::head_ptr(uint32_t seq_id, uint32_t slot, int32_t layer, int32_t head_v) {
    if (seq_id >= n_seqs_ || slot >= n_slots_per_seq() ||
        layer < 0 || layer >= params_.n_layers || head_v < 0 || head_v >= params_.n_heads_v) {
        return nullptr;
    }
    const size_t n_rows_per_layer = (size_t) n_seqs_ * n_slots_per_seq();
    const size_t row_bytes        = (size_t) params_.n_heads_v * head_stride_bytes_;
    const size_t row_idx          = (size_t) seq_id * n_slots_per_seq() + slot;
    return data_.data() + ((size_t) layer * n_rows_per_layer + row_idx) * row_bytes + (size_t) head_v * head_stride_bytes_;
}

const void * llama_gdn_comp_checkpoint_store::head_ptr(uint32_t seq_id, uint32_t slot, int32_t layer, int32_t head_v) const {
    return const_cast<llama_gdn_comp_checkpoint_store *>(this)->head_ptr(seq_id, slot, layer, head_v);
}

void * llama_gdn_comp_checkpoint_store::active_head_ptr(uint32_t seq_id, int32_t layer, int32_t head_v) {
    return head_ptr(seq_id, active_slot(seq_id), layer, head_v);
}

const void * llama_gdn_comp_checkpoint_store::active_head_ptr(uint32_t seq_id, int32_t layer, int32_t head_v) const {
    return head_ptr(seq_id, active_slot(seq_id), layer, head_v);
}

void * llama_gdn_comp_checkpoint_store::active_layer_base(uint32_t seq_id, int32_t layer) {
    return head_ptr(seq_id, active_slot(seq_id), layer, 0);
}

bool llama_gdn_comp_checkpoint_store::snapshot_advance(uint32_t seq_id) {
    if (seq_id >= n_seqs_) {
        return false;
    }
    if (n_rs_seq_ == 0) {
        return true;
    }
    const uint32_t M        = n_slots_per_seq();
    const uint32_t cur_slot = ring_head_[seq_id];
    const uint32_t nxt_slot = (cur_slot + 1u) % M;
    const size_t   row_bytes = (size_t) params_.n_heads_v * head_stride_bytes_;

    for (int32_t il = 0; il < params_.n_layers; ++il) {
        const void * src = head_ptr(seq_id, cur_slot, il, 0);
        void *       dst = head_ptr(seq_id, nxt_slot, il, 0);
        memcpy(dst, src, row_bytes);
    }

    ring_head_[seq_id] = nxt_slot;
    if (rs_avail_[seq_id] < n_rs_seq_) {
        rs_avail_[seq_id]++;
    }
    return true;
}

bool llama_gdn_comp_checkpoint_store::rollback(uint32_t seq_id, uint32_t rollback_steps) {
    if (seq_id >= n_seqs_ || rollback_steps == 0 || rollback_steps > rs_avail_[seq_id]) {
        return false;
    }
    const uint32_t M   = n_slots_per_seq();
    ring_head_[seq_id] = (ring_head_[seq_id] + M - (rollback_steps % M)) % M;
    rs_avail_[seq_id] -= rollback_steps;
    return true;
}

namespace {
struct ckpt_file_header {
    char     magic[4]; // "BGDN"
    uint32_t version;  // 1
    int32_t  n_layers;
    int32_t  n_heads_v;
    int32_t  n_heads_k;
    int32_t  d_k;
    int32_t  d_v;
    int32_t  group_size;
    int32_t  rank_shared;
    int32_t  rank_res;
    int32_t  coeff_fmt;
    int32_t  update_mode;
    uint32_t comp_flags;
    uint32_t n_rs_seq;
    uint32_t rs_avail;
    uint32_t ring_slots_saved; // 1 + rs_avail
    uint64_t head_stride_bytes;
    uint64_t payload_bytes;
    uint64_t checksum;
};
} // namespace

bool llama_gdn_comp_checkpoint_store::serialize_seq(uint32_t seq_id, std::vector<uint8_t> & out) const {
    if (seq_id >= n_seqs_) {
        return false;
    }

    const uint32_t M        = n_slots_per_seq();
    const uint32_t avail    = rs_avail_[seq_id];
    const uint32_t n_saved  = 1u + avail;
    const size_t   row_bytes = (size_t) params_.n_heads_v * head_stride_bytes_;
    const size_t   payload_sz = (size_t) n_saved * (size_t) params_.n_layers * row_bytes;

    ckpt_file_header hdr{};
    memcpy(hdr.magic, "BGDN", 4);
    hdr.version           = 1;
    hdr.n_layers          = params_.n_layers;
    hdr.n_heads_v         = params_.n_heads_v;
    hdr.n_heads_k         = params_.n_heads_k;
    hdr.d_k               = params_.d_k;
    hdr.d_v               = params_.d_v;
    hdr.group_size        = params_.group_size;
    hdr.rank_shared       = params_.rank_shared;
    hdr.rank_res          = params_.rank_res;
    hdr.coeff_fmt         = coeff_fmt_;
    hdr.update_mode       = update_mode_;
    hdr.comp_flags        = comp_flags_;
    hdr.n_rs_seq          = n_rs_seq_;
    hdr.rs_avail          = avail;
    hdr.ring_slots_saved  = n_saved;
    hdr.head_stride_bytes = (uint64_t) head_stride_bytes_;
    hdr.payload_bytes     = (uint64_t) payload_sz;

    out.resize(sizeof(hdr) + payload_sz);
    uint8_t * dst = out.data() + sizeof(hdr);

    // Save slots from oldest retained rollback -> active slot (so slot 0 is oldest, slot avail is active)
    const uint32_t cur = ring_head_[seq_id];
    for (uint32_t s = 0; s < n_saved; ++s) {
        const uint32_t age  = avail - s;
        const uint32_t slot = (cur + M - (age % M)) % M;
        for (int32_t il = 0; il < params_.n_layers; ++il) {
            const void * src = head_ptr(seq_id, slot, il, 0);
            memcpy(dst, src, row_bytes);
            dst += row_bytes;
        }
    }

    hdr.checksum = fnv1a_64(out.data() + sizeof(hdr), payload_sz);
    memcpy(out.data(), &hdr, sizeof(hdr));
    return true;
}

bool llama_gdn_comp_checkpoint_store::deserialize_seq(uint32_t seq_id, const uint8_t * data, size_t size) {
    if (seq_id >= n_seqs_ || !data || size < sizeof(ckpt_file_header)) {
        return false;
    }

    ckpt_file_header hdr{};
    memcpy(&hdr, data, sizeof(hdr));
    if (memcmp(hdr.magic, "BGDN", 4) != 0 || hdr.version != 1) {
        return false;
    }
    if (hdr.n_layers != params_.n_layers || hdr.n_heads_v != params_.n_heads_v ||
        hdr.d_k != params_.d_k || hdr.d_v != params_.d_v ||
        hdr.rank_shared != params_.rank_shared || hdr.rank_res != params_.rank_res ||
        hdr.coeff_fmt != coeff_fmt_ || hdr.update_mode != update_mode_ ||
        hdr.comp_flags != comp_flags_ ||
        hdr.head_stride_bytes != (uint64_t) head_stride_bytes_) {
        return false;
    }
    if (hdr.ring_slots_saved == 0 || hdr.rs_avail + 1u != hdr.ring_slots_saved ||
        hdr.rs_avail > n_rs_seq_) {
        return false;
    }

    const size_t row_bytes  = (size_t) params_.n_heads_v * head_stride_bytes_;
    const size_t expected_sz = (size_t) hdr.ring_slots_saved * (size_t) params_.n_layers * row_bytes;
    if (hdr.payload_bytes != (uint64_t) expected_sz || size != sizeof(hdr) + expected_sz) {
        return false;
    }

    const uint8_t * payload = data + sizeof(hdr);
    if (fnv1a_64(payload, expected_sz) != hdr.checksum) {
        return false;
    }

    const uint8_t * src = payload;
    for (uint32_t s = 0; s < hdr.ring_slots_saved; ++s) {
        for (int32_t il = 0; il < params_.n_layers; ++il) {
            void * dst = head_ptr(seq_id, s, il, 0);
            memcpy(dst, src, row_bytes);
            src += row_bytes;
        }
    }

    ring_head_[seq_id] = hdr.rs_avail;
    rs_avail_[seq_id]  = hdr.rs_avail;
    return true;
}
