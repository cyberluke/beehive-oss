#include "wukong-rsr-meta.h"

#include "ggml-impl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr uint8_t k_u16_flag_antipodal  = 1u << 0;
constexpr uint8_t k_u16_flag_has_plus2  = 1u << 1;
constexpr uint8_t k_u16_flag_has_scales = 1u << 2;

constexpr uint8_t k_u8_flag_antipodal  = 1u << 1;
constexpr uint8_t k_u8_flag_has_plus2  = 1u << 2;
constexpr uint8_t k_u8_flag_has_scales = 1u << 3;

inline uint32_t popcnt_u16(uint16_t v) {
    uint32_t x = v;
    x = x - ((x >> 1) & 0x5555u);
    x = (x & 0x3333u) + ((x >> 2) & 0x3333u);
    x = (x + (x >> 4)) & 0x0F0Fu;
    return (x + (x >> 8)) & 0x1Fu;
}

inline size_t varint4_bits(uint32_t v) {
    if (v < 15u) {
        return 4u;
    }
    if (v - 15u < 255u) {
        return 12u;
    }
    return 28u;
}

struct bit_writer {
    uint8_t * dst = nullptr;
    size_t    cap_bytes = 0;
    size_t    bit_pos = 0;
    bool      overflow = false;

    void write_bits(uint32_t val, int nbits) {
        for (int b = 0; b < nbits; ++b) {
            const size_t byte_i = bit_pos >> 3;
            const size_t bit_i  = bit_pos & 7u;
            if (dst && byte_i < cap_bytes) {
                if (bit_i == 0) {
                    dst[byte_i] = 0;
                }
                if ((val >> b) & 1u) {
                    dst[byte_i] |= static_cast<uint8_t>(1u << bit_i);
                }
            } else if (dst) {
                overflow = true;
            }
            ++bit_pos;
        }
    }

    void write_varint4(uint32_t v) {
        if (v < 15u) {
            write_bits(v, 4);
        } else if (v - 15u < 255u) {
            write_bits(15u, 4);
            write_bits(v - 15u, 8);
        } else {
            write_bits(15u, 4);
            write_bits(255u, 8);
            write_bits(v - 15u - 255u, 16);
        }
    }

    size_t byte_size() const {
        return (bit_pos + 7u) >> 3;
    }
};

struct bit_reader {
    const uint8_t * src = nullptr;
    size_t          size_bytes = 0;
    size_t          bit_pos = 0;
    bool            ok = true;

    uint32_t read_bits(int nbits) {
        uint32_t val = 0;
        for (int b = 0; b < nbits; ++b) {
            const size_t byte_i = bit_pos >> 3;
            const size_t bit_i  = bit_pos & 7u;
            if (byte_i >= size_bytes) {
                ok = false;
                return 0;
            }
            if ((src[byte_i] >> bit_i) & 1u) {
                val |= (1u << b);
            }
            ++bit_pos;
        }
        return val;
    }

    uint32_t read_varint4() {
        const uint32_t first = read_bits(4);
        if (!ok) {
            return 0;
        }
        if (first < 15u) {
            return first;
        }
        const uint32_t second = read_bits(8);
        if (!ok) {
            return 0;
        }
        if (second < 255u) {
            return 15u + second;
        }
        const uint32_t third = read_bits(16);
        return 15u + 255u + third;
    }
};

struct col_pattern_entry {
    uint64_t key;
    uint16_t col;
    uint8_t  sign_neg;
};

static uint64_t pow_u64(uint64_t base, int exp) {
    uint64_t r = 1;
    for (int i = 0; i < exp; ++i) {
        if (r > UINT64_MAX / base) {
            return UINT64_MAX;
        }
        r *= base;
    }
    return r;
}

static size_t align_up(size_t x, size_t a) {
    return (x + a - 1u) & ~(a - 1u);
}

static bool write_u16_le(uint8_t * dst, size_t cap, size_t & pos, uint16_t v) {
    if (dst) {
        if (pos + 2 > cap) {
            return false;
        }
        std::memcpy(dst + pos, &v, 2);
    }
    pos += 2;
    return true;
}

static bool read_u16_le(const uint8_t * src, size_t len, size_t & pos, uint16_t * out) {
    if (pos + 2 > len) {
        return false;
    }
    std::memcpy(out, src + pos, 2);
    pos += 2;
    return true;
}

static void decode_row_slice(
        enum ggml_type type,
        const void   * src_data,
        int64_t        nrows,
        int64_t        ncols,
        int64_t        row_begin,
        int32_t        k_rows,
        int8_t       * out_codes,
        ggml_half    * out_scales) {
    struct wukong_rsr_type_info info {};
    wukong_rsr_get_type_info(type, &info);
    const int64_t nb_qk = ncols / info.qk;
    const size_t  row_bytes = static_cast<size_t>(nb_qk) * info.block_bytes;
    const uint8_t * base = static_cast<const uint8_t *>(src_data);

    for (int32_t r = 0; r < k_rows; ++r) {
        const int64_t row = row_begin + r;
        int8_t    * dst_c = out_codes + static_cast<size_t>(r) * static_cast<size_t>(ncols);
        ggml_half * dst_s = out_scales + static_cast<size_t>(r) * static_cast<size_t>(nb_qk);
        if (row >= nrows) {
            std::memset(dst_c, 0, static_cast<size_t>(ncols));
            std::memset(dst_s, 0, static_cast<size_t>(nb_qk) * sizeof(ggml_half));
            continue;
        }
        wukong_rsr_decode_row_codes(type, base + static_cast<size_t>(row) * row_bytes, ncols, dst_c, dst_s);
    }
}

} // namespace

extern "C" {

const char * wukong_rsr_encoding_name(enum wukong_rsr_encoding enc) {
    switch (enc) {
        case WUKONG_RSR_ENC_U16_EXPLICIT: return "u16_explicit";
        case WUKONG_RSR_ENC_PACKED_U8:    return "packed_u8";
        case WUKONG_RSR_ENC_DELTA_VARINT: return "delta_varint";
        default:                          return "unknown";
    }
}

bool wukong_rsr_type_supported(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PQ2_0:
        case GGML_TYPE_Q2_0:
            return true;
        default:
            return false;
    }
}

bool wukong_rsr_get_type_info(enum ggml_type type, struct wukong_rsr_type_info * out) {
    if (!out) {
        return false;
    }
    std::memset(out, 0, sizeof(*out));
    out->type = type;
    switch (type) {
        case GGML_TYPE_PTQ1_0:
            out->name         = "PTQ1_0";
            out->qk           = QK_PTQ1_0;
            out->block_bytes  = sizeof(block_ptq1_0);
            out->baseline_bpw = 8.0 * sizeof(block_ptq1_0) / QK_PTQ1_0; // 1.75
            out->is_ternary   = true;
            out->has_plus2    = false;
            return true;
        case GGML_TYPE_TQ1_0:
            out->name         = "TQ1_0";
            out->qk           = QK_K;
            out->block_bytes  = sizeof(block_tq1_0);
            out->baseline_bpw = 8.0 * sizeof(block_tq1_0) / QK_K; // 1.6875
            out->is_ternary   = true;
            out->has_plus2    = false;
            return true;
        case GGML_TYPE_TQ2_0:
            out->name         = "TQ2_0";
            out->qk           = QK_K;
            out->block_bytes  = sizeof(block_tq2_0);
            out->baseline_bpw = 8.0 * sizeof(block_tq2_0) / QK_K; // 2.0625
            out->is_ternary   = true;
            out->has_plus2    = false;
            return true;
        case GGML_TYPE_PQ2_0:
            out->name         = "PQ2_0";
            out->qk           = QK_PQ2_0;
            out->block_bytes  = sizeof(block_pq2_0);
            out->baseline_bpw = 8.0 * sizeof(block_pq2_0) / QK_PQ2_0; // 2.125
            out->is_ternary   = false;
            out->has_plus2    = true;
            return true;
        case GGML_TYPE_Q2_0:
            out->name         = "Q2_0";
            out->qk           = QK2_0;
            out->block_bytes  = sizeof(block_q2_0);
            out->baseline_bpw = 8.0 * sizeof(block_q2_0) / QK2_0; // 2.25
            out->is_ternary   = false;
            out->has_plus2    = true;
            return true;
        default:
            return false;
    }
}

bool wukong_rsr_is_scale_compatible(enum ggml_type type, int32_t k_tile) {
    struct wukong_rsr_type_info info {};
    if (!wukong_rsr_get_type_info(type, &info) || k_tile <= 0) {
        return false;
    }
    return k_tile <= info.qk && (info.qk % k_tile) == 0;
}

int32_t wukong_rsr_max_scale_compatible_tile(enum ggml_type type) {
    struct wukong_rsr_type_info info {};
    if (!wukong_rsr_get_type_info(type, &info)) {
        return 0;
    }
    return info.qk;
}

bool wukong_rsr_decode_block_codes(
        enum ggml_type type,
        const void   * block_ptr,
        int8_t       * out_codes,
        ggml_half    * out_d) {
    if (!block_ptr || !out_codes) {
        return false;
    }

    static const uint8_t pow3[6] = { 1, 3, 9, 27, 81, 243 };

    switch (type) {
        case GGML_TYPE_PTQ1_0: {
            const auto * b = static_cast<const block_ptq1_0 *>(block_ptr);
            if (out_d) {
                *out_d = b->d;
            }
            static const size_t ptq1_0_stages[3] = { 32, 16, 8 };
            size_t j = 0;
            int idx = 0;
            for (size_t s = 0; s < 3; ++s) {
                const size_t c = ptq1_0_stages[s];
                for (; j + c <= sizeof(b->qs); j += c) {
                    for (size_t n = 0; n < 5; ++n) {
                        for (size_t m = 0; m < c; ++m) {
                            const uint8_t q = static_cast<uint8_t>(b->qs[j + m] * pow3[n]);
                            const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3u) >> 8);
                            out_codes[idx++] = static_cast<int8_t>(xi - 1);
                        }
                    }
                }
            }
            for (size_t n = 0; n < 4; ++n) {
                for (size_t h = 0; h < sizeof(b->qh); ++h) {
                    const uint8_t q = static_cast<uint8_t>(b->qh[h] * pow3[n]);
                    const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3u) >> 8);
                    out_codes[idx++] = static_cast<int8_t>(xi - 1);
                }
            }
            return idx == QK_PTQ1_0;
        }
        case GGML_TYPE_TQ1_0: {
            const auto * b = static_cast<const block_tq1_0 *>(block_ptr);
            if (out_d) {
                *out_d = b->d;
            }
            int idx = 0;
            for (size_t j = 0; j < sizeof(b->qs) - sizeof(b->qs) % 32; j += 32) {
                for (size_t n = 0; n < 5; ++n) {
                    for (size_t m = 0; m < 32; ++m) {
                        const uint8_t q = static_cast<uint8_t>(b->qs[j + m] * pow3[n]);
                        const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3u) >> 8);
                        out_codes[idx++] = static_cast<int8_t>(xi - 1);
                    }
                }
            }
            for (size_t j = sizeof(b->qs) - sizeof(b->qs) % 32; j < sizeof(b->qs); j += 16) {
                for (size_t n = 0; n < 5; ++n) {
                    for (size_t m = 0; m < 16; ++m) {
                        const uint8_t q = static_cast<uint8_t>(b->qs[j + m] * pow3[n]);
                        const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3u) >> 8);
                        out_codes[idx++] = static_cast<int8_t>(xi - 1);
                    }
                }
            }
            for (size_t n = 0; n < 4; ++n) {
                for (size_t j = 0; j < sizeof(b->qh); ++j) {
                    const uint8_t q = static_cast<uint8_t>(b->qh[j] * pow3[n]);
                    const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3u) >> 8);
                    out_codes[idx++] = static_cast<int8_t>(xi - 1);
                }
            }
            return idx == QK_K;
        }
        case GGML_TYPE_TQ2_0: {
            const auto * b = static_cast<const block_tq2_0 *>(block_ptr);
            if (out_d) {
                *out_d = b->d;
            }
            int idx = 0;
            for (size_t j = 0; j < sizeof(b->qs); j += 32) {
                for (size_t l = 0; l < 4; ++l) {
                    for (size_t m = 0; m < 32; ++m) {
                        const int8_t q = static_cast<int8_t>((b->qs[j + m] >> (l * 2)) & 3u);
                        out_codes[idx++] = static_cast<int8_t>(q - 1);
                    }
                }
            }
            return idx == QK_K;
        }
        case GGML_TYPE_PQ2_0: {
            const auto * b = static_cast<const block_pq2_0 *>(block_ptr);
            if (out_d) {
                *out_d = b->d;
            }
            for (int j = 0; j < QK_PQ2_0; ++j) {
                const uint8_t q = (b->qs[j / 4] >> ((j % 4) * 2)) & 0x03u;
                out_codes[j] = static_cast<int8_t>(q) - 1;
            }
            return true;
        }
        case GGML_TYPE_Q2_0: {
            const auto * b = static_cast<const block_q2_0 *>(block_ptr);
            if (out_d) {
                *out_d = b->d;
            }
            for (int j = 0; j < QK2_0; ++j) {
                const uint8_t q = (b->qs[j / 4] >> ((j % 4) * 2)) & 0x03u;
                out_codes[j] = static_cast<int8_t>(q) - 1;
            }
            return true;
        }
        default:
            return false;
    }
}

bool wukong_rsr_decode_row_codes(
        enum ggml_type type,
        const void   * row_ptr,
        int64_t        ncols,
        int8_t       * out_codes,
        ggml_half    * out_scales) {
    struct wukong_rsr_type_info info {};
    if (!wukong_rsr_get_type_info(type, &info) || !row_ptr || !out_codes || ncols <= 0 || (ncols % info.qk) != 0) {
        return false;
    }
    const int64_t nb = ncols / info.qk;
    const uint8_t * p = static_cast<const uint8_t *>(row_ptr);
    for (int64_t ib = 0; ib < nb; ++ib) {
        ggml_half d = 0;
        if (!wukong_rsr_decode_block_codes(type, p + static_cast<size_t>(ib) * info.block_bytes, out_codes + ib * info.qk, &d)) {
            return false;
        }
        if (out_scales) {
            out_scales[ib] = d;
        }
    }
    return true;
}

bool wukong_rsr_analyze_tile_codes(
        const int8_t                 * codes,
        int32_t                        codes_stride,
        int32_t                        k_rows,
        int32_t                        k_tile,
        bool                           antipodal,
        struct wukong_rsr_group_desc * out_groups,
        uint16_t                     * out_perm,
        uint8_t                      * out_sign_neg,
        uint16_t                     * out_n_groups,
        uint16_t                     * out_n_nz_cols,
        struct wukong_rsr_tile_stats * out_stats) {
    if (!codes || k_rows <= 0 || k_rows > WUKONG_RSR_MAX_K_ROWS || k_tile <= 0 || k_tile > WUKONG_RSR_MAX_K_TILE || codes_stride < k_tile) {
        return false;
    }

    col_pattern_entry entries[WUKONG_RSR_MAX_K_TILE];
    uint16_t n_nz = 0;
    uint32_t n_flips = 0;
    uint32_t n_plus2_cols = 0;
    uint64_t baseline_nz = 0;
    bool     tile_has_plus2 = false;

    for (int32_t c = 0; c < k_tile; ++c) {
        uint16_t pos = 0;
        uint16_t neg = 0;
        uint16_t two = 0;
        for (int32_t r = 0; r < k_rows; ++r) {
            const int8_t v = codes[static_cast<size_t>(r) * static_cast<size_t>(codes_stride) + c];
            const uint16_t bit = static_cast<uint16_t>(1u << r);
            if (v == 1) {
                pos |= bit;
                ++baseline_nz;
            } else if (v == -1) {
                neg |= bit;
                ++baseline_nz;
            } else if (v == 2) {
                two |= bit;
                ++baseline_nz;
            } else if (v != 0) {
                return false;
            }
        }
        const uint16_t any = static_cast<uint16_t>(pos | neg | two);
        if (any == 0) {
            continue;
        }
        if (two != 0) {
            tile_has_plus2 = true;
            ++n_plus2_cols;
        }
        uint8_t sign_neg = 0;
        if (antipodal && two == 0) {
            const uint16_t nz_pn = static_cast<uint16_t>(pos | neg);
            const uint16_t lsb   = static_cast<uint16_t>(nz_pn & static_cast<uint16_t>(0u - static_cast<unsigned>(nz_pn)));
            if ((neg & lsb) != 0) {
                const uint16_t tmp = pos;
                pos = neg;
                neg = tmp;
                sign_neg = 1;
                ++n_flips;
            }
        }
        const uint64_t key =
            static_cast<uint64_t>(pos) |
            (static_cast<uint64_t>(neg) << 16) |
            (static_cast<uint64_t>(two) << 32);
        entries[n_nz++] = col_pattern_entry{ key, static_cast<uint16_t>(c), sign_neg };
    }

    std::sort(entries, entries + n_nz, [](const col_pattern_entry & a, const col_pattern_entry & b) {
        if (a.key != b.key) {
            return a.key < b.key;
        }
        return a.col < b.col;
    });

    uint16_t n_groups = 0;
    uint32_t n_plus2_groups = 0;
    uint64_t scatter_ops = 0;
    size_t   varint_bits = 16u; // 2-byte header (n_groups, flags)
    size_t   antipodal_sign_cols = 0;

    uint16_t i = 0;
    while (i < n_nz) {
        const uint64_t key = entries[i].key;
        uint16_t j = i + 1;
        while (j < n_nz && entries[j].key == key) {
            ++j;
        }
        const uint16_t cnt = static_cast<uint16_t>(j - i);
        const uint16_t pos = static_cast<uint16_t>(key & 0xFFFFu);
        const uint16_t neg = static_cast<uint16_t>((key >> 16) & 0xFFFFu);
        const uint16_t two = static_cast<uint16_t>((key >> 32) & 0xFFFFu);

        const uint8_t gflags = static_cast<uint8_t>(
            ((antipodal && two == 0) ? WUKONG_RSR_GRP_ANTIPODAL : 0u) |
            ((two != 0) ? WUKONG_RSR_GRP_HAS_TWO : 0u));

        if (out_groups) {
            struct wukong_rsr_group_desc g {};
            g.pos_mask  = pos;
            g.neg_mask  = neg;
            g.two_mask  = two;
            g.col_begin = i;
            g.col_count = cnt;
            g.flags     = gflags;
            out_groups[n_groups] = g;
        }
        if (two != 0) {
            ++n_plus2_groups;
        }

        // Scatter ops: 1 add/sub per non-zero row in pattern (two_mask adds 2*s_g -> 1 shift/add op).
        scatter_ops += popcnt_u16(pos) + popcnt_u16(neg) + popcnt_u16(two);

        // DELTA_VARINT bit accounting:
        //   pos_mask (k_rows bits) + neg_mask (k_rows bits) + optional two_mask (k_rows bits)
        varint_bits += static_cast<size_t>(k_rows) * (tile_has_plus2 ? 3u : 2u);
        varint_bits += varint4_bits(static_cast<uint32_t>(cnt - 1u));
        for (uint16_t t = i; t < j; ++t) {
            const uint32_t delta = (t == i)
                ? static_cast<uint32_t>(entries[t].col)
                : static_cast<uint32_t>(entries[t].col - entries[t - 1].col - 1u);
            varint_bits += varint4_bits(delta);
        }
        if (antipodal && two == 0) {
            antipodal_sign_cols += cnt;
            varint_bits += cnt;
        }

        ++n_groups;
        i = j;
    }

    if (out_perm) {
        for (uint16_t t = 0; t < n_nz; ++t) {
            out_perm[t] = entries[t].col;
        }
    }
    if (out_sign_neg) {
        for (uint16_t t = 0; t < n_nz; ++t) {
            out_sign_neg[t] = entries[t].sign_neg;
        }
    }
    if (out_n_groups) {
        *out_n_groups = n_groups;
    }
    if (out_n_nz_cols) {
        *out_n_nz_cols = n_nz;
    }
    if (out_stats) {
        std::memset(out_stats, 0, sizeof(*out_stats));
        out_stats->k_rows            = k_rows;
        out_stats->k_tile            = k_tile;
        out_stats->n_groups          = n_groups;
        out_stats->n_nz_cols         = n_nz;
        out_stats->n_zero_cols       = static_cast<uint32_t>(k_tile - n_nz);
        out_stats->n_antipodal_flips = n_flips;
        out_stats->n_plus2_cols      = n_plus2_cols;
        out_stats->n_plus2_groups    = n_plus2_groups;
        out_stats->baseline_nz_ops   = baseline_nz;
        out_stats->rsr_reduce_ops    = n_nz;
        out_stats->rsr_scatter_ops   = scatter_ops;

        // U16_EXPLICIT exact byte size (excluding scales)
        const size_t u16_grp_bytes   = tile_has_plus2 ? 8u : 6u;
        const size_t u16_sign_bytes  = antipodal ? ((n_nz + 7u) >> 3) : 0u;
        out_stats->bytes_u16_explicit = 6u + static_cast<size_t>(n_groups) * u16_grp_bytes + static_cast<size_t>(n_nz) * 2u + u16_sign_bytes;

        // PACKED_U8 exact byte size (excluding scales)
        const size_t mask_elem_bytes = (k_rows <= 8) ? 1u : 2u;
        const size_t mask_planes     = tile_has_plus2 ? 3u : 2u;
        const size_t u8_perm_bytes   = (k_tile <= 128)
            ? static_cast<size_t>(n_nz)
            : (static_cast<size_t>(n_nz) + (antipodal ? ((n_nz + 7u) >> 3) : 0u));
        out_stats->bytes_packed_u8 = 2u + static_cast<size_t>(n_groups) * (1u + mask_planes * mask_elem_bytes) + u8_perm_bytes;

        // DELTA_VARINT exact byte size (excluding scales)
        out_stats->bytes_delta_varint = (varint_bits + 7u) >> 3;
        out_stats->bytes_scales       = static_cast<size_t>(k_rows) * sizeof(ggml_half);
        (void) antipodal_sign_cols;
    }
    return true;
}

bool wukong_rsr_encode_tile(
        const int8_t                 * codes,
        int32_t                        codes_stride,
        const ggml_half              * scales_fp16,
        int32_t                        k_rows,
        int32_t                        k_tile,
        enum wukong_rsr_encoding       encoding,
        bool                           antipodal,
        uint8_t                      * out_buf,
        size_t                         out_cap,
        size_t                       * out_bytes,
        struct wukong_rsr_tile_stats * out_stats) {
    struct wukong_rsr_group_desc groups[WUKONG_RSR_MAX_K_TILE];
    uint16_t perm[WUKONG_RSR_MAX_K_TILE];
    uint8_t  sign_neg[WUKONG_RSR_MAX_K_TILE];
    uint16_t n_groups = 0;
    uint16_t n_nz     = 0;
    struct wukong_rsr_tile_stats stats {};

    if (!wukong_rsr_analyze_tile_codes(
            codes, codes_stride, k_rows, k_tile, antipodal,
            groups, perm, sign_neg, &n_groups, &n_nz, &stats)) {
        return false;
    }

    const bool tile_has_plus2 = (stats.n_plus2_groups > 0);
    const bool has_scales     = (scales_fp16 != nullptr);
    const size_t scale_bytes  = has_scales ? (static_cast<size_t>(k_rows) * sizeof(ggml_half)) : 0u;

    if (out_stats) {
        *out_stats = stats;
    }

    size_t pos = 0;
    switch (encoding) {
        case WUKONG_RSR_ENC_U16_EXPLICIT: {
            const size_t req = stats.bytes_u16_explicit + scale_bytes;
            if (out_bytes) {
                *out_bytes = req;
            }
            if (!out_buf) {
                return true;
            }
            if (out_cap < req) {
                return false;
            }
            write_u16_le(out_buf, out_cap, pos, n_groups);
            write_u16_le(out_buf, out_cap, pos, n_nz);
            out_buf[pos++] = static_cast<uint8_t>(
                (antipodal ? k_u16_flag_antipodal : 0u) |
                (tile_has_plus2 ? k_u16_flag_has_plus2 : 0u) |
                (has_scales ? k_u16_flag_has_scales : 0u));
            out_buf[pos++] = 0;
            if (has_scales) {
                std::memcpy(out_buf + pos, scales_fp16, scale_bytes);
                pos += scale_bytes;
            }
            for (uint16_t g = 0; g < n_groups; ++g) {
                write_u16_le(out_buf, out_cap, pos, groups[g].pos_mask);
                write_u16_le(out_buf, out_cap, pos, groups[g].neg_mask);
                if (tile_has_plus2) {
                    write_u16_le(out_buf, out_cap, pos, groups[g].two_mask);
                }
                write_u16_le(out_buf, out_cap, pos, groups[g].col_count);
            }
            for (uint16_t t = 0; t < n_nz; ++t) {
                write_u16_le(out_buf, out_cap, pos, perm[t]);
            }
            if (antipodal) {
                const size_t sb_bytes = (n_nz + 7u) >> 3;
                std::memset(out_buf + pos, 0, sb_bytes);
                for (uint16_t t = 0; t < n_nz; ++t) {
                    if (sign_neg[t]) {
                        out_buf[pos + (t >> 3)] |= static_cast<uint8_t>(1u << (t & 7u));
                    }
                }
                pos += sb_bytes;
            }
            return pos == req;
        }
        case WUKONG_RSR_ENC_PACKED_U8: {
            if (k_tile > 256) {
                return false;
            }
            const size_t req = stats.bytes_packed_u8 + scale_bytes;
            if (out_bytes) {
                *out_bytes = req;
            }
            if (!out_buf) {
                return true;
            }
            if (out_cap < req) {
                return false;
            }
            out_buf[pos++] = static_cast<uint8_t>(n_groups & 0xFFu);
            out_buf[pos++] = static_cast<uint8_t>(
                ((n_groups >> 8) & 1u) |
                (antipodal ? k_u8_flag_antipodal : 0u) |
                (tile_has_plus2 ? k_u8_flag_has_plus2 : 0u) |
                (has_scales ? k_u8_flag_has_scales : 0u));
            if (has_scales) {
                std::memcpy(out_buf + pos, scales_fp16, scale_bytes);
                pos += scale_bytes;
            }
            for (uint16_t g = 0; g < n_groups; ++g) {
                out_buf[pos++] = static_cast<uint8_t>(groups[g].col_count - 1u);
            }
            if (k_rows <= 8) {
                for (uint16_t g = 0; g < n_groups; ++g) {
                    out_buf[pos++] = static_cast<uint8_t>(groups[g].pos_mask);
                }
                for (uint16_t g = 0; g < n_groups; ++g) {
                    out_buf[pos++] = static_cast<uint8_t>(groups[g].neg_mask);
                }
                if (tile_has_plus2) {
                    for (uint16_t g = 0; g < n_groups; ++g) {
                        out_buf[pos++] = static_cast<uint8_t>(groups[g].two_mask);
                    }
                }
            } else {
                for (uint16_t g = 0; g < n_groups; ++g) {
                    write_u16_le(out_buf, out_cap, pos, groups[g].pos_mask);
                }
                for (uint16_t g = 0; g < n_groups; ++g) {
                    write_u16_le(out_buf, out_cap, pos, groups[g].neg_mask);
                }
                if (tile_has_plus2) {
                    for (uint16_t g = 0; g < n_groups; ++g) {
                        write_u16_le(out_buf, out_cap, pos, groups[g].two_mask);
                    }
                }
            }
            if (k_tile <= 128) {
                for (uint16_t t = 0; t < n_nz; ++t) {
                    out_buf[pos++] = static_cast<uint8_t>(
                        (perm[t] & 0x7Fu) | (antipodal && sign_neg[t] ? 0x80u : 0u));
                }
            } else {
                for (uint16_t t = 0; t < n_nz; ++t) {
                    out_buf[pos++] = static_cast<uint8_t>(perm[t] & 0xFFu);
                }
                if (antipodal) {
                    const size_t sb_bytes = (n_nz + 7u) >> 3;
                    std::memset(out_buf + pos, 0, sb_bytes);
                    for (uint16_t t = 0; t < n_nz; ++t) {
                        if (sign_neg[t]) {
                            out_buf[pos + (t >> 3)] |= static_cast<uint8_t>(1u << (t & 7u));
                        }
                    }
                    pos += sb_bytes;
                }
            }
            return pos == req;
        }
        case WUKONG_RSR_ENC_DELTA_VARINT: {
            const size_t req = stats.bytes_delta_varint + scale_bytes;
            if (out_bytes) {
                *out_bytes = req;
            }
            if (!out_buf) {
                return true;
            }
            if (out_cap < req) {
                return false;
            }
            bit_writer bw;
            bw.dst = out_buf;
            bw.cap_bytes = out_cap;
            bw.write_bits(n_groups, 10);
            bw.write_bits(antipodal ? 1u : 0u, 1);
            bw.write_bits(tile_has_plus2 ? 1u : 0u, 1);
            bw.write_bits(has_scales ? 1u : 0u, 1);
            bw.write_bits(0u, 3);
            if (has_scales) {
                for (int32_t r = 0; r < k_rows; ++r) {
                    bw.write_bits(static_cast<uint32_t>(scales_fp16[r]), 16);
                }
            }
            for (uint16_t g = 0; g < n_groups; ++g) {
                bw.write_bits(groups[g].pos_mask, k_rows);
                bw.write_bits(groups[g].neg_mask, k_rows);
                if (tile_has_plus2) {
                    bw.write_bits(groups[g].two_mask, k_rows);
                }
                bw.write_varint4(static_cast<uint32_t>(groups[g].col_count - 1u));
                const uint16_t begin = groups[g].col_begin;
                const uint16_t end   = static_cast<uint16_t>(begin + groups[g].col_count);
                for (uint16_t t = begin; t < end; ++t) {
                    const uint32_t delta = (t == begin)
                        ? static_cast<uint32_t>(perm[t])
                        : static_cast<uint32_t>(perm[t] - perm[t - 1] - 1u);
                    bw.write_varint4(delta);
                }
                if (antipodal && groups[g].two_mask == 0) {
                    for (uint16_t t = begin; t < end; ++t) {
                        bw.write_bits(sign_neg[t] ? 1u : 0u, 1);
                    }
                }
            }
            return !bw.overflow && bw.byte_size() == req;
        }
        default:
            return false;
    }
}

static void scatter_group_to_codes(
        uint16_t pos_mask,
        uint16_t neg_mask,
        uint16_t two_mask,
        uint16_t col,
        bool     negate,
        int32_t  k_rows,
        int8_t * out_codes,
        int32_t  out_stride) {
    const uint16_t p = negate ? neg_mask : pos_mask;
    const uint16_t n = negate ? pos_mask : neg_mask;
    for (int32_t r = 0; r < k_rows; ++r) {
        const uint16_t bit = static_cast<uint16_t>(1u << r);
        int8_t val = 0;
        if (p & bit) {
            val = 1;
        } else if (n & bit) {
            val = -1;
        } else if (two_mask & bit) {
            val = 2;
        }
        if (val != 0) {
            out_codes[static_cast<size_t>(r) * static_cast<size_t>(out_stride) + col] = val;
        }
    }
}

bool wukong_rsr_decode_tile(
        const uint8_t          * blob,
        size_t                   blob_bytes,
        int32_t                  k_rows,
        int32_t                  k_tile,
        enum wukong_rsr_encoding encoding,
        bool                     antipodal,
        int8_t                 * out_codes,
        int32_t                  out_stride,
        ggml_half              * out_scales_fp16) {
    if (!blob || !out_codes || k_rows <= 0 || k_rows > WUKONG_RSR_MAX_K_ROWS || k_tile <= 0 || out_stride < k_tile) {
        return false;
    }
    for (int32_t r = 0; r < k_rows; ++r) {
        std::memset(out_codes + static_cast<size_t>(r) * static_cast<size_t>(out_stride), 0, static_cast<size_t>(k_tile));
    }

    size_t pos = 0;
    switch (encoding) {
        case WUKONG_RSR_ENC_U16_EXPLICIT: {
            uint16_t n_groups = 0;
            uint16_t n_nz     = 0;
            if (!read_u16_le(blob, blob_bytes, pos, &n_groups) ||
                !read_u16_le(blob, blob_bytes, pos, &n_nz) ||
                pos + 2 > blob_bytes) {
                return false;
            }
            const uint8_t flags = blob[pos++];
            ++pos; // pad
            const bool hdr_anti       = (flags & k_u16_flag_antipodal) != 0;
            const bool tile_has_plus2 = (flags & k_u16_flag_has_plus2) != 0;
            const bool has_scales     = (flags & k_u16_flag_has_scales) != 0;
            if (hdr_anti != antipodal) {
                return false;
            }
            if (has_scales) {
                const size_t sb = static_cast<size_t>(k_rows) * sizeof(ggml_half);
                if (pos + sb > blob_bytes) {
                    return false;
                }
                if (out_scales_fp16) {
                    std::memcpy(out_scales_fp16, blob + pos, sb);
                }
                pos += sb;
            } else if (out_scales_fp16) {
                std::memset(out_scales_fp16, 0, static_cast<size_t>(k_rows) * sizeof(ggml_half));
            }

            std::vector<wukong_rsr_group_desc> groups(n_groups);
            uint32_t cur_begin = 0;
            for (uint16_t g = 0; g < n_groups; ++g) {
                uint16_t pm = 0, nm = 0, tm = 0, cnt = 0;
                if (!read_u16_le(blob, blob_bytes, pos, &pm) ||
                    !read_u16_le(blob, blob_bytes, pos, &nm)) {
                    return false;
                }
                if (tile_has_plus2 && !read_u16_le(blob, blob_bytes, pos, &tm)) {
                    return false;
                }
                if (!read_u16_le(blob, blob_bytes, pos, &cnt)) {
                    return false;
                }
                groups[g].pos_mask  = pm;
                groups[g].neg_mask  = nm;
                groups[g].two_mask  = tm;
                groups[g].col_begin = static_cast<uint16_t>(cur_begin);
                groups[g].col_count = cnt;
                cur_begin += cnt;
            }
            if (cur_begin != n_nz || pos + static_cast<size_t>(n_nz) * 2u > blob_bytes) {
                return false;
            }
            const size_t perm_pos = pos;
            pos += static_cast<size_t>(n_nz) * 2u;
            const size_t sb_bytes = antipodal ? ((n_nz + 7u) >> 3) : 0u;
            if (pos + sb_bytes > blob_bytes) {
                return false;
            }
            const uint8_t * sign_bits = antipodal ? (blob + pos) : nullptr;
            for (uint16_t g = 0; g < n_groups; ++g) {
                for (uint16_t k = 0; k < groups[g].col_count; ++k) {
                    const uint16_t t = static_cast<uint16_t>(groups[g].col_begin + k);
                    uint16_t col = 0;
                    std::memcpy(&col, blob + perm_pos + static_cast<size_t>(t) * 2u, 2);
                    if (col >= k_tile) {
                        return false;
                    }
                    const bool neg = antipodal && ((sign_bits[t >> 3] >> (t & 7u)) & 1u) != 0;
                    scatter_group_to_codes(groups[g].pos_mask, groups[g].neg_mask, groups[g].two_mask, col, neg, k_rows, out_codes, out_stride);
                }
            }
            return true;
        }
        case WUKONG_RSR_ENC_PACKED_U8: {
            if (blob_bytes < 2 || k_tile > 256) {
                return false;
            }
            const uint16_t n_groups = static_cast<uint16_t>(blob[0]) | (static_cast<uint16_t>(blob[1] & 1u) << 8);
            const uint8_t  flags    = blob[1];
            pos = 2;
            const bool hdr_anti       = (flags & k_u8_flag_antipodal) != 0;
            const bool tile_has_plus2 = (flags & k_u8_flag_has_plus2) != 0;
            const bool has_scales     = (flags & k_u8_flag_has_scales) != 0;
            if (hdr_anti != antipodal) {
                return false;
            }
            if (has_scales) {
                const size_t sb = static_cast<size_t>(k_rows) * sizeof(ggml_half);
                if (pos + sb > blob_bytes) {
                    return false;
                }
                if (out_scales_fp16) {
                    std::memcpy(out_scales_fp16, blob + pos, sb);
                }
                pos += sb;
            } else if (out_scales_fp16) {
                std::memset(out_scales_fp16, 0, static_cast<size_t>(k_rows) * sizeof(ggml_half));
            }
            if (pos + n_groups > blob_bytes) {
                return false;
            }
            const uint8_t * lens_m1 = blob + pos;
            pos += n_groups;

            std::vector<uint16_t> pos_masks(n_groups), neg_masks(n_groups), two_masks(n_groups, 0);
            if (k_rows <= 8) {
                const size_t planes = tile_has_plus2 ? 3u : 2u;
                if (pos + static_cast<size_t>(n_groups) * planes > blob_bytes) {
                    return false;
                }
                for (uint16_t g = 0; g < n_groups; ++g) {
                    pos_masks[g] = blob[pos + g];
                }
                for (uint16_t g = 0; g < n_groups; ++g) {
                    neg_masks[g] = blob[pos + n_groups + g];
                }
                if (tile_has_plus2) {
                    for (uint16_t g = 0; g < n_groups; ++g) {
                        two_masks[g] = blob[pos + 2u * n_groups + g];
                    }
                }
                pos += static_cast<size_t>(n_groups) * planes;
            } else {
                const size_t planes = tile_has_plus2 ? 3u : 2u;
                if (pos + static_cast<size_t>(n_groups) * 2u * planes > blob_bytes) {
                    return false;
                }
                for (uint16_t g = 0; g < n_groups; ++g) {
                    std::memcpy(&pos_masks[g], blob + pos + static_cast<size_t>(g) * 2u, 2);
                }
                for (uint16_t g = 0; g < n_groups; ++g) {
                    std::memcpy(&neg_masks[g], blob + pos + static_cast<size_t>(n_groups + g) * 2u, 2);
                }
                if (tile_has_plus2) {
                    for (uint16_t g = 0; g < n_groups; ++g) {
                        std::memcpy(&two_masks[g], blob + pos + static_cast<size_t>(2u * n_groups + g) * 2u, 2);
                    }
                }
                pos += static_cast<size_t>(n_groups) * 2u * planes;
            }

            uint32_t n_nz = 0;
            for (uint16_t g = 0; g < n_groups; ++g) {
                n_nz += static_cast<uint32_t>(lens_m1[g]) + 1u;
            }
            if (pos + n_nz > blob_bytes) {
                return false;
            }
            const uint8_t * perm_u8 = blob + pos;
            pos += n_nz;
            const uint8_t * sign_bits = nullptr;
            if (k_tile > 128 && antipodal) {
                const size_t sb_bytes = (n_nz + 7u) >> 3;
                if (pos + sb_bytes > blob_bytes) {
                    return false;
                }
                sign_bits = blob + pos;
            }

            uint32_t t = 0;
            for (uint16_t g = 0; g < n_groups; ++g) {
                const uint32_t cnt = static_cast<uint32_t>(lens_m1[g]) + 1u;
                for (uint32_t k = 0; k < cnt; ++k, ++t) {
                    uint16_t col = 0;
                    bool     neg = false;
                    if (k_tile <= 128) {
                        col = static_cast<uint16_t>(perm_u8[t] & 0x7Fu);
                        neg = antipodal && ((perm_u8[t] & 0x80u) != 0);
                    } else {
                        col = static_cast<uint16_t>(perm_u8[t]);
                        neg = antipodal && ((sign_bits[t >> 3] >> (t & 7u)) & 1u) != 0;
                    }
                    if (col >= k_tile) {
                        return false;
                    }
                    scatter_group_to_codes(pos_masks[g], neg_masks[g], two_masks[g], col, neg, k_rows, out_codes, out_stride);
                }
            }
            return true;
        }
        case WUKONG_RSR_ENC_DELTA_VARINT: {
            bit_reader br;
            br.src = blob;
            br.size_bytes = blob_bytes;
            const uint16_t n_groups       = static_cast<uint16_t>(br.read_bits(10));
            const bool     hdr_anti       = br.read_bits(1) != 0;
            const bool     tile_has_plus2 = br.read_bits(1) != 0;
            const bool     has_scales     = br.read_bits(1) != 0;
            (void) br.read_bits(3);
            if (!br.ok || hdr_anti != antipodal) {
                return false;
            }
            if (has_scales) {
                for (int32_t r = 0; r < k_rows; ++r) {
                    const uint16_t h = static_cast<uint16_t>(br.read_bits(16));
                    if (out_scales_fp16) {
                        out_scales_fp16[r] = h;
                    }
                }
            } else if (out_scales_fp16) {
                std::memset(out_scales_fp16, 0, static_cast<size_t>(k_rows) * sizeof(ggml_half));
            }
            if (!br.ok) {
                return false;
            }
            std::vector<uint16_t> cols;
            for (uint16_t g = 0; g < n_groups; ++g) {
                const uint16_t pm = static_cast<uint16_t>(br.read_bits(k_rows));
                const uint16_t nm = static_cast<uint16_t>(br.read_bits(k_rows));
                const uint16_t tm = tile_has_plus2 ? static_cast<uint16_t>(br.read_bits(k_rows)) : 0u;
                const uint32_t cnt = br.read_varint4() + 1u;
                if (!br.ok || cnt > static_cast<uint32_t>(k_tile)) {
                    return false;
                }
                cols.resize(cnt);
                uint32_t prev = 0;
                for (uint32_t j = 0; j < cnt; ++j) {
                    const uint32_t d = br.read_varint4();
                    if (!br.ok) {
                        return false;
                    }
                    const uint32_t col = (j == 0) ? d : (prev + 1u + d);
                    if (col >= static_cast<uint32_t>(k_tile)) {
                        return false;
                    }
                    cols[j] = static_cast<uint16_t>(col);
                    prev = col;
                }
                for (uint32_t j = 0; j < cnt; ++j) {
                    bool neg = false;
                    if (antipodal && tm == 0) {
                        neg = br.read_bits(1) != 0;
                        if (!br.ok) {
                            return false;
                        }
                    }
                    scatter_group_to_codes(pm, nm, tm, cols[j], neg, k_rows, out_codes, out_stride);
                }
            }
            return br.ok;
        }
        default:
            return false;
    }
}

bool wukong_rsr_tile_gemv_ref(
        const uint8_t          * blob,
        size_t                   blob_bytes,
        int32_t                  k_rows,
        int32_t                  k_tile,
        enum wukong_rsr_encoding encoding,
        bool                     antipodal,
        const ggml_half        * scales_fp16,
        const float            * x,
        float                  * y_accum) {
    if (!blob || !x || !y_accum || k_rows <= 0 || k_rows > WUKONG_RSR_MAX_K_ROWS || k_tile <= 0 || k_tile > WUKONG_RSR_MAX_K_TILE) {
        return false;
    }

    int8_t    codes[WUKONG_RSR_MAX_K_ROWS * WUKONG_RSR_MAX_K_TILE];
    ggml_half embedded_scales[WUKONG_RSR_MAX_K_ROWS];
    if (!wukong_rsr_decode_tile(blob, blob_bytes, k_rows, k_tile, encoding, antipodal, codes, k_tile, embedded_scales)) {
        return false;
    }

    struct wukong_rsr_group_desc groups[WUKONG_RSR_MAX_K_TILE];
    uint16_t perm[WUKONG_RSR_MAX_K_TILE];
    uint8_t  sign_neg[WUKONG_RSR_MAX_K_TILE];
    uint16_t n_groups = 0;
    uint16_t n_nz     = 0;
    if (!wukong_rsr_analyze_tile_codes(codes, k_tile, k_rows, k_tile, antipodal, groups, perm, sign_neg, &n_groups, &n_nz, nullptr)) {
        return false;
    }

    double acc[WUKONG_RSR_MAX_K_ROWS] = {};
    for (uint16_t g = 0; g < n_groups; ++g) {
        double s_g = 0.0;
        const uint16_t end = static_cast<uint16_t>(groups[g].col_begin + groups[g].col_count);
        for (uint16_t t = groups[g].col_begin; t < end; ++t) {
            const float xv = x[perm[t]];
            s_g += (antipodal && sign_neg[t]) ? -static_cast<double>(xv) : static_cast<double>(xv);
        }
        const uint16_t pm = groups[g].pos_mask;
        const uint16_t nm = groups[g].neg_mask;
        const uint16_t tm = groups[g].two_mask;
        for (int32_t r = 0; r < k_rows; ++r) {
            const uint16_t bit = static_cast<uint16_t>(1u << r);
            if (pm & bit) {
                acc[r] += s_g;
            } else if (nm & bit) {
                acc[r] -= s_g;
            } else if (tm & bit) {
                acc[r] += 2.0 * s_g;
            }
        }
    }

    const ggml_half * use_scales = scales_fp16 ? scales_fp16 : embedded_scales;
    for (int32_t r = 0; r < k_rows; ++r) {
        const float d = GGML_FP16_TO_FP32(use_scales[r]);
        y_accum[r] += static_cast<float>(acc[r] * static_cast<double>(d));
    }
    return true;
}

bool wukong_rsr_bind_uniform_shards(
        void    * base,
        int64_t   n_panels,
        int32_t   k_rows,
        size_t    panel_bytes) {
    if (!base || n_panels <= 0 || k_rows <= 0 || panel_bytes == 0) {
        return false;
    }
    if ((panel_bytes % static_cast<size_t>(k_rows)) == 0) {
        return ggml_topology_bind_tensor_numa_shards_ex(
            base,
            n_panels * static_cast<int64_t>(k_rows),
            panel_bytes / static_cast<size_t>(k_rows),
            1,
            k_rows);
    }
    return ggml_topology_bind_tensor_numa_shards_ex(
        base,
        n_panels,
        panel_bytes,
        1,
        1);
}

} // extern "C"

wukong_rsr_encoded_matrix::~wukong_rsr_encoded_matrix() {
    clear();
}

wukong_rsr_encoded_matrix::wukong_rsr_encoded_matrix(wukong_rsr_encoded_matrix && other) noexcept {
    *this = std::move(other);
}

wukong_rsr_encoded_matrix & wukong_rsr_encoded_matrix::operator=(wukong_rsr_encoded_matrix && other) noexcept {
    if (this != &other) {
        clear();
        type             = other.type;
        encoding         = other.encoding;
        nrows            = other.nrows;
        ncols            = other.ncols;
        k_rows           = other.k_rows;
        k_tile           = other.k_tile;
        qk               = other.qk;
        antipodal        = other.antipodal;
        scale_compatible = other.scale_compatible;
        n_panels         = other.n_panels;
        n_tiles_k        = other.n_tiles_k;
        slices           = std::move(other.slices);
        tile_slice_idx   = std::move(other.tile_slice_idx);
        tile_offsets     = std::move(other.tile_offsets);
        tile_sizes       = std::move(other.tile_sizes);
        scales_fp16      = std::move(other.scales_fp16);
        other.slices.clear();
        other.nrows = 0;
        other.ncols = 0;
    }
    return *this;
}

void wukong_rsr_encoded_matrix::clear() {
    for (auto & s : slices) {
        if (s.slab_ptr) {
            ggml_topology_phys_free(s.slab_ptr, s.slab_capacity);
            s.slab_ptr = nullptr;
        }
    }
    slices.clear();
    tile_slice_idx.clear();
    tile_offsets.clear();
    tile_sizes.clear();
    scales_fp16.clear();
    nrows = 0;
    ncols = 0;
    n_panels = 0;
    n_tiles_k = 0;
}

const uint8_t * wukong_rsr_encoded_matrix::tile_ptr(int64_t panel, int64_t kt, size_t * out_bytes) const {
    if (panel < 0 || panel >= n_panels || kt < 0 || kt >= n_tiles_k) {
        return nullptr;
    }
    const size_t idx = static_cast<size_t>(panel * n_tiles_k + kt);
    const uint32_t sidx = tile_slice_idx[idx];
    if (sidx >= slices.size() || !slices[sidx].slab_ptr) {
        return nullptr;
    }
    if (out_bytes) {
        *out_bytes = tile_sizes[idx];
    }
    return static_cast<const uint8_t *>(slices[sidx].slab_ptr) + tile_offsets[idx];
}

const ggml_half * wukong_rsr_encoded_matrix::panel_block_scales(int64_t panel, int64_t qk_blk) const {
    if (panel < 0 || panel >= n_panels || qk <= 0) {
        return nullptr;
    }
    const int64_t nb_qk = ncols / qk;
    if (qk_blk < 0 || qk_blk >= nb_qk) {
        return nullptr;
    }
    const size_t idx = (static_cast<size_t>(panel) * static_cast<size_t>(nb_qk) + static_cast<size_t>(qk_blk)) * static_cast<size_t>(k_rows);
    return &scales_fp16[idx];
}

static bool run_screen_or_build(
        enum ggml_type                 type,
        const void                   * src_data,
        int64_t                        nrows,
        int64_t                        ncols,
        int32_t                        k_rows,
        int32_t                        k_tile,
        enum wukong_rsr_encoding       encoding,
        bool                           antipodal,
        const ggml_topology_snapshot * topo_override,
        wukong_rsr_encoded_matrix    * out_matrix,
        wukong_rsr_screen_summary    * out_summary) {
    struct wukong_rsr_type_info info {};
    if (!wukong_rsr_get_type_info(type, &info) || !src_data) {
        return false;
    }
    if (nrows <= 0 || ncols <= 0 || (ncols % info.qk) != 0 || (ncols % k_tile) != 0) {
        return false;
    }
    if (k_rows <= 0 || k_rows > WUKONG_RSR_MAX_K_ROWS || k_tile <= 0 || k_tile > WUKONG_RSR_MAX_K_TILE) {
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();

    const int64_t n_panels  = (nrows + k_rows - 1) / k_rows;
    const int64_t n_tiles_k = ncols / k_tile;
    const int64_t nb_qk     = ncols / info.qk;
    const bool    scale_ok  = wukong_rsr_is_scale_compatible(type, k_tile);

    std::vector<int8_t>    panel_codes(static_cast<size_t>(k_rows) * static_cast<size_t>(ncols));
    std::vector<ggml_half> panel_scales(static_cast<size_t>(k_rows) * static_cast<size_t>(nb_qk));
    size_t peak_temp = panel_codes.capacity() * sizeof(int8_t) + panel_scales.capacity() * sizeof(ggml_half);

    // Optional NUMA slicing plan when building the encoded matrix.
    std::vector<wukong_rsr_numa_slice_desc> slice_descs;
    std::vector<std::vector<uint8_t>>       slice_staging;
    if (out_matrix) {
        out_matrix->clear();
        out_matrix->type             = type;
        out_matrix->encoding         = encoding;
        out_matrix->nrows            = nrows;
        out_matrix->ncols            = ncols;
        out_matrix->k_rows           = k_rows;
        out_matrix->k_tile           = k_tile;
        out_matrix->qk               = info.qk;
        out_matrix->antipodal        = antipodal;
        out_matrix->scale_compatible = scale_ok;
        out_matrix->n_panels         = n_panels;
        out_matrix->n_tiles_k        = n_tiles_k;
        out_matrix->tile_slice_idx.resize(static_cast<size_t>(n_panels) * static_cast<size_t>(n_tiles_k), 0);
        out_matrix->tile_offsets.resize(static_cast<size_t>(n_panels) * static_cast<size_t>(n_tiles_k), 0);
        out_matrix->tile_sizes.resize(static_cast<size_t>(n_panels) * static_cast<size_t>(n_tiles_k), 0);
        out_matrix->scales_fp16.resize(static_cast<size_t>(n_panels) * static_cast<size_t>(nb_qk) * static_cast<size_t>(k_rows), 0);

        const ggml_topology_snapshot * snap = topo_override ? topo_override : ggml_topology_get_snapshot();
        struct ggml_topology_worker_plan plan {};
        const int32_t req_w = (snap && snap->n_accessible_cus > 0 && snap->policy == GGML_CPU_ARCH_POLICY_AMD_CMT_PILEDRIVER)
            ? snap->n_accessible_cus
            : 0;
        if (snap && ggml_topology_compute_plan(snap, req_w, nullptr, false, false, 0, &plan) && plan.n_workers > 0) {
            const int32_t nth = std::min<int32_t>(plan.n_workers, static_cast<int32_t>(n_panels));
            const int64_t dp  = (n_panels + nth - 1) / nth;
            for (int32_t w = 0; w < nth; ++w) {
                const int64_t pb = static_cast<int64_t>(w) * dp;
                const int64_t pe = std::min<int64_t>(pb + dp, n_panels);
                if (pb >= pe) {
                    continue;
                }
                wukong_rsr_numa_slice_desc d {};
                d.worker_idx   = w;
                d.numa_node_id = plan.workers[w].numa_node_id;
                d.panel_begin  = pb;
                d.panel_end    = pe;
                d.row_begin    = pb * k_rows;
                d.row_end      = std::min<int64_t>(pe * k_rows, nrows);
                slice_descs.push_back(d);
            }
        }
        if (slice_descs.empty()) {
            wukong_rsr_numa_slice_desc d {};
            d.worker_idx   = 0;
            d.numa_node_id = 0;
            d.panel_begin  = 0;
            d.panel_end    = n_panels;
            d.row_begin    = 0;
            d.row_end      = nrows;
            slice_descs.push_back(d);
        }
        slice_staging.resize(slice_descs.size());
    }

    uint64_t total_groups     = 0;
    uint64_t total_nz_cols    = 0;
    uint64_t total_zero_cols  = 0;
    uint64_t total_flips      = 0;
    uint64_t total_base_nz    = 0;
    uint64_t total_red_ops    = 0;
    uint64_t total_scat_ops   = 0;
    uint64_t raw_groups_est   = 0;
    uint32_t min_unique       = UINT32_MAX;
    uint32_t max_unique       = 0;
    size_t   sum_u16_bytes    = 0;
    size_t   sum_u8_bytes     = 0;
    size_t   sum_varint_bytes = 0;

    std::vector<uint8_t> tile_tmp(4096);

    for (int64_t p = 0; p < n_panels; ++p) {
        const int64_t row_begin = p * static_cast<int64_t>(k_rows);
        decode_row_slice(type, src_data, nrows, ncols, row_begin, k_rows, panel_codes.data(), panel_scales.data());

        if (out_matrix) {
            for (int64_t qb = 0; qb < nb_qk; ++qb) {
                ggml_half * dst_sc = &out_matrix->scales_fp16[(static_cast<size_t>(p) * static_cast<size_t>(nb_qk) + static_cast<size_t>(qb)) * static_cast<size_t>(k_rows)];
                for (int32_t r = 0; r < k_rows; ++r) {
                    dst_sc[r] = panel_scales[static_cast<size_t>(r) * static_cast<size_t>(nb_qk) + static_cast<size_t>(qb)];
                }
            }
        }

        uint32_t slice_idx = 0;
        if (out_matrix) {
            for (size_t s = 0; s < slice_descs.size(); ++s) {
                if (p >= slice_descs[s].panel_begin && p < slice_descs[s].panel_end) {
                    slice_idx = static_cast<uint32_t>(s);
                    break;
                }
            }
        }

        for (int64_t kt = 0; kt < n_tiles_k; ++kt) {
            const int8_t * tile_codes = panel_codes.data() + static_cast<size_t>(kt) * static_cast<size_t>(k_tile);
            struct wukong_rsr_tile_stats ts {};

            if (out_matrix) {
                size_t req_bytes = 0;
                if (!wukong_rsr_encode_tile(
                        tile_codes, static_cast<int32_t>(ncols), nullptr, k_rows, k_tile,
                        encoding, antipodal, nullptr, 0, &req_bytes, &ts)) {
                    return false;
                }
                if (tile_tmp.size() < req_bytes) {
                    tile_tmp.resize(req_bytes);
                }
                size_t written = 0;
                if (!wukong_rsr_encode_tile(
                        tile_codes, static_cast<int32_t>(ncols), nullptr, k_rows, k_tile,
                        encoding, antipodal, tile_tmp.data(), tile_tmp.size(), &written, nullptr)) {
                    return false;
                }
                auto & buf = slice_staging[slice_idx];
                const size_t aligned_off = align_up(buf.size(), 8u);
                buf.resize(aligned_off + written);
                std::memcpy(buf.data() + aligned_off, tile_tmp.data(), written);

                const size_t tidx = static_cast<size_t>(p * n_tiles_k + kt);
                out_matrix->tile_slice_idx[tidx] = slice_idx;
                out_matrix->tile_offsets[tidx]   = static_cast<uint32_t>(aligned_off);
                out_matrix->tile_sizes[tidx]     = static_cast<uint32_t>(written);
            } else {
                if (!wukong_rsr_analyze_tile_codes(
                        tile_codes, static_cast<int32_t>(ncols), k_rows, k_tile, antipodal,
                        nullptr, nullptr, nullptr, nullptr, nullptr, &ts)) {
                    return false;
                }
                if (antipodal) {
                    struct wukong_rsr_tile_stats ts_raw {};
                    wukong_rsr_analyze_tile_codes(
                        tile_codes, static_cast<int32_t>(ncols), k_rows, k_tile, false,
                        nullptr, nullptr, nullptr, nullptr, nullptr, &ts_raw);
                    raw_groups_est += ts_raw.n_groups;
                } else {
                    raw_groups_est += ts.n_groups;
                }
            }

            total_groups     += ts.n_groups;
            total_nz_cols    += ts.n_nz_cols;
            total_zero_cols  += ts.n_zero_cols;
            total_flips      += ts.n_antipodal_flips;
            total_base_nz    += ts.baseline_nz_ops;
            total_red_ops    += ts.rsr_reduce_ops;
            total_scat_ops   += ts.rsr_scatter_ops;
            min_unique        = std::min(min_unique, ts.n_groups);
            max_unique        = std::max(max_unique, ts.n_groups);
            sum_u16_bytes    += ts.bytes_u16_explicit;
            sum_u8_bytes     += ts.bytes_packed_u8;
            sum_varint_bytes += ts.bytes_delta_varint;
        }
    }

    if (out_matrix) {
        size_t staging_bytes = 0;
        for (const auto & b : slice_staging) {
            staging_bytes += b.capacity();
        }
        peak_temp += staging_bytes + tile_tmp.capacity();

        for (size_t s = 0; s < slice_descs.size(); ++s) {
            auto & sd = slice_descs[s];
            const size_t raw_sz = std::max<size_t>(64u, slice_staging[s].size());
            // Round slab capacity up to a 4 KiB page boundary so adjacent NUMA slabs never share a 4 KiB page.
            const size_t cap_sz = align_up(raw_sz, 4096u);
            sd.slab_bytes    = slice_staging[s].size();
            sd.slab_capacity = cap_sz;

            uint32_t aflags = GGML_TOPO_ALLOC_COLORED | GGML_TOPO_ALLOC_NOHUGEPAGE;
            if (sd.numa_node_id >= 0) {
                aflags |= GGML_TOPO_ALLOC_BIND_NODE;
            }
            sd.slab_ptr = ggml_topology_phys_alloc(
                cap_sz, 64u, sd.numa_node_id, aflags, static_cast<uint64_t>(s + 1u), &sd.alloc_info);
            if (!sd.slab_ptr) {
                out_matrix->clear();
                return false;
            }
            if (!slice_staging[s].empty()) {
                std::memcpy(sd.slab_ptr, slice_staging[s].data(), slice_staging[s].size());
            }
            if (cap_sz > slice_staging[s].size()) {
                std::memset(static_cast<uint8_t *>(sd.slab_ptr) + slice_staging[s].size(), 0, cap_sz - slice_staging[s].size());
            }
        }
        out_matrix->slices = std::move(slice_descs);
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (out_summary) {
        std::memset(out_summary, 0, sizeof(*out_summary));
        const int64_t n_tiles = n_panels * n_tiles_k;
        const double  total_weights = static_cast<double>(nrows) * static_cast<double>(ncols);
        const double  total_cols    = static_cast<double>(n_tiles) * static_cast<double>(k_tile);

        out_summary->type             = type;
        out_summary->encoding         = encoding;
        out_summary->nrows            = nrows;
        out_summary->ncols            = ncols;
        out_summary->k_rows           = k_rows;
        out_summary->k_tile           = k_tile;
        out_summary->antipodal        = antipodal;
        out_summary->scale_compatible = scale_ok;
        out_summary->qk               = info.qk;
        out_summary->n_panels         = n_panels;
        out_summary->n_tiles          = n_tiles;

        if (info.is_ternary) {
            const uint64_t p_raw = pow_u64(3u, k_rows);
            out_summary->max_theoretical_patterns = (p_raw == UINT64_MAX)
                ? UINT64_MAX
                : (antipodal ? ((p_raw - 1u) / 2u) : (p_raw - 1u));
        } else {
            const uint64_t p_raw = pow_u64(4u, k_rows);
            if (p_raw == UINT64_MAX) {
                out_summary->max_theoretical_patterns = UINT64_MAX;
            } else if (antipodal) {
                const uint64_t t_raw = pow_u64(3u, k_rows);
                out_summary->max_theoretical_patterns = (p_raw - t_raw) + ((t_raw - 1u) / 2u);
            } else {
                out_summary->max_theoretical_patterns = p_raw - 1u;
            }
        }

        out_summary->mean_unique_patterns = n_tiles > 0 ? static_cast<double>(total_groups) / static_cast<double>(n_tiles) : 0.0;
        out_summary->min_unique_patterns  = (n_tiles > 0) ? min_unique : 0u;
        out_summary->max_unique_patterns  = max_unique;
        out_summary->mean_group_occupancy = total_groups > 0 ? static_cast<double>(total_nz_cols) / static_cast<double>(total_groups) : 0.0;
        out_summary->zero_col_fraction    = total_cols > 0.0 ? static_cast<double>(total_zero_cols) / total_cols : 0.0;
        out_summary->antipodal_merge_fraction = (antipodal && raw_groups_est > 0)
            ? static_cast<double>(raw_groups_est - total_groups) / static_cast<double>(raw_groups_est)
            : (total_nz_cols > 0 ? static_cast<double>(total_flips) / static_cast<double>(total_nz_cols) : 0.0);

        const uint64_t rsr_ops = total_red_ops + total_scat_ops;
        const double   dense_ops = static_cast<double>(n_tiles) * static_cast<double>(k_rows) * static_cast<double>(k_tile);
        out_summary->aggregate_reuse_ratio = rsr_ops > 0 ? static_cast<double>(total_base_nz) / static_cast<double>(rsr_ops) : 0.0;
        out_summary->dense_op_ratio        = rsr_ops > 0 ? dense_ops / static_cast<double>(rsr_ops) : 0.0;

        out_summary->bpw_baseline     = info.baseline_bpw;
        out_summary->bpw_u16_explicit = (static_cast<double>(sum_u16_bytes) * 8.0) / total_weights;
        out_summary->bpw_packed_u8    = (static_cast<double>(sum_u8_bytes) * 8.0) / total_weights;
        out_summary->bpw_delta_varint = (static_cast<double>(sum_varint_bytes) * 8.0) / total_weights;
        out_summary->bpw_scales       = 16.0 / static_cast<double>(info.qk);

        switch (encoding) {
            case WUKONG_RSR_ENC_U16_EXPLICIT: out_summary->bpw_meta_only = out_summary->bpw_u16_explicit; break;
            case WUKONG_RSR_ENC_PACKED_U8:    out_summary->bpw_meta_only = out_summary->bpw_packed_u8;    break;
            case WUKONG_RSR_ENC_DELTA_VARINT: out_summary->bpw_meta_only = out_summary->bpw_delta_varint; break;
            default:                          out_summary->bpw_meta_only = out_summary->bpw_packed_u8;    break;
        }
        out_summary->bpw_total                = out_summary->bpw_meta_only + out_summary->bpw_scales;
        out_summary->traffic_exceeds_baseline = out_summary->bpw_total > info.baseline_bpw;
        out_summary->traffic_exceeds_158      = out_summary->bpw_total > 1.5849625;
        out_summary->arith_savings_negative   = out_summary->aggregate_reuse_ratio <= 1.0;
        out_summary->gemv_net_win             = scale_ok && !out_summary->traffic_exceeds_baseline && !out_summary->arith_savings_negative;
        if (!out_summary->arith_savings_negative && scale_ok) {
            const int32_t m_be = static_cast<int32_t>(std::ceil(out_summary->bpw_total / info.baseline_bpw));
            out_summary->gemm_breakeven_m = std::max(1, m_be);
        } else {
            out_summary->gemm_breakeven_m = -1;
        }
        out_summary->preprocess_ms   = elapsed_ms;
        out_summary->peak_temp_bytes = peak_temp;
    }

    return true;
}

bool wukong_rsr_build_numa_matrix(
        enum ggml_type                    type,
        const void                      * src_data,
        int64_t                           nrows,
        int64_t                           ncols,
        int32_t                           k_rows,
        int32_t                           k_tile,
        enum wukong_rsr_encoding          encoding,
        bool                              antipodal,
        const ggml_topology_snapshot    * topo_override,
        wukong_rsr_encoded_matrix       * out_matrix,
        wukong_rsr_screen_summary       * out_summary) {
    if (!out_matrix) {
        return false;
    }
    return run_screen_or_build(
        type, src_data, nrows, ncols, k_rows, k_tile, encoding, antipodal,
        topo_override, out_matrix, out_summary);
}

bool wukong_rsr_screen_tensor(
        enum ggml_type              type,
        const void                * src_data,
        int64_t                     nrows,
        int64_t                     ncols,
        int32_t                     k_rows,
        int32_t                     k_tile,
        enum wukong_rsr_encoding    encoding,
        bool                        antipodal,
        wukong_rsr_screen_summary * out_summary) {
    return run_screen_or_build(
        type, src_data, nrows, ncols, k_rows, k_tile, encoding, antipodal,
        nullptr, nullptr, out_summary);
}

bool wukong_rsr_matrix_gemv_ref(
        const wukong_rsr_encoded_matrix & mat,
        const float                     * x,
        float                           * y) {
    if (!x || !y || mat.nrows <= 0 || mat.ncols <= 0 || !mat.scale_compatible) {
        return false;
    }
    std::memset(y, 0, static_cast<size_t>(mat.nrows) * sizeof(float));

    const int32_t tiles_per_qk = mat.qk / mat.k_tile;
    const int64_t nb_qk        = mat.ncols / mat.qk;
    std::vector<double> blk_acc(static_cast<size_t>(mat.k_rows), 0.0);

    for (int64_t p = 0; p < mat.n_panels; ++p) {
        const int64_t row_base    = p * static_cast<int64_t>(mat.k_rows);
        const int32_t active_rows = static_cast<int32_t>(std::min<int64_t>(mat.k_rows, mat.nrows - row_base));

        for (int64_t qb = 0; qb < nb_qk; ++qb) {
            std::fill(blk_acc.begin(), blk_acc.end(), 0.0);
            for (int32_t st = 0; st < tiles_per_qk; ++st) {
                const int64_t kt = qb * tiles_per_qk + st;
                size_t blob_bytes = 0;
                const uint8_t * blob = mat.tile_ptr(p, kt, &blob_bytes);
                if (!blob) {
                    return false;
                }
                float sub_y[WUKONG_RSR_MAX_K_ROWS] = {};
                // Evaluate unscaled integer dot by passing unit scales (0x3C00 = 1.0f), then apply per-qk-block scale once!
                ggml_half unit_scales[WUKONG_RSR_MAX_K_ROWS];
                for (int32_t r = 0; r < mat.k_rows; ++r) {
                    unit_scales[r] = 0x3C00u;
                }
                if (!wukong_rsr_tile_gemv_ref(
                        blob, blob_bytes, mat.k_rows, mat.k_tile, mat.encoding, mat.antipodal,
                        unit_scales, x + kt * mat.k_tile, sub_y)) {
                    return false;
                }
                for (int32_t r = 0; r < active_rows; ++r) {
                    blk_acc[r] += static_cast<double>(sub_y[r]);
                }
            }
            const ggml_half * bscales = mat.panel_block_scales(p, qb);
            for (int32_t r = 0; r < active_rows; ++r) {
                const float d = GGML_FP16_TO_FP32(bscales[r]);
                y[row_base + r] += static_cast<float>(blk_acc[r] * static_cast<double>(d));
            }
        }
    }
    return true;
}
