#ifndef _CRT_SECURE_NO_WARNINGS
#  define _CRT_SECURE_NO_WARNINGS 1
#endif

#include "win_vnni_race_abi.h"

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <intrin.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

/* ==========================================================================
 * Scalar Reference Oracle (exact mathematical ground truth)
 * ========================================================================== */

static void scalar_q8_0_4x4(
    int n, float * s, const race_block_q8_0x4 * vx,
    const race_block_q8_0 * vy, int nc) {
    const int nb = n / RACE_QK8_0;
    for (int x = 0; x < nc / 4; ++x) {
        const race_block_q8_0x4 * b_ptr = vx + (size_t) x * (size_t) nb;
        float sumf[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int l = 0; l < nb; ++l) {
            const float da = race_fp16_to_fp32(vy[l].d);
            for (int col = 0; col < 4; ++col) {
                int32_t isum = 0;
                for (int k = 0; k < 8; ++k) {
                    for (int j = 0; j < 4; ++j) {
                        isum += (int32_t) b_ptr[l].qs[k * 16 + col * 4 + j] *
                                (int32_t) vy[l].qs[k * 4 + j];
                    }
                }
                sumf[col] += da * race_fp16_to_fp32(b_ptr[l].d[col]) * (float) isum;
            }
        }
        for (int col = 0; col < 4; ++col) {
            s[x * 4 + col] = sumf[col];
        }
    }
}

static void scalar_pq2_0_4x4(
    int n, float * s, const race_block_pq2_0x4 * vx,
    const race_block_q8_0 * vy, int nc) {
    const int nb = n / RACE_QK_PQ2_0;
    for (int col = 0; col < nc; col += 4) {
        const race_block_pq2_0x4 * bx = vx + (size_t) (col / 4) * (size_t) nb;
        float sumf[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int b = 0; b < nb; ++b) {
            for (int sb = 0; sb < 4; ++sb) {
                const race_block_q8_0 * yb = &vy[b * 4 + sb];
                const float d1 = race_fp16_to_fp32(yb->d);
                for (int r = 0; r < 4; ++r) {
                    int32_t isum = 0;
                    for (int j = 0; j < 2; ++j) {
                        const uint8_t * qs = &bx[b].qs[(sb * 2 + j) * 16 + r * 4];
                        for (int q = 0; q < 4; ++q) {
                            const uint8_t byte = qs[q];
                            for (int k = 0; k < 4; ++k) {
                                const int w = (int) ((byte >> (2 * k)) & 3u) - 1;
                                isum += w * (int) yb->qs[j * 16 + q * 4 + k];
                            }
                        }
                    }
                    sumf[r] += race_fp16_to_fp32(bx[b].d[r]) * d1 * (float) isum;
                }
            }
        }
        for (int r = 0; r < 4; ++r) {
            s[col + r] = sumf[r];
        }
    }
}

static void scalar_q4_k_4x4(
    int n, float * s, const race_block_q4_Kx4 * vx,
    const race_block_q8_K * vy, int nc) {
    const int nb = n / RACE_QK_K;
    for (int x = 0; x < nc / 4; ++x) {
        const race_block_q4_Kx4 * b_ptr = vx + (size_t) x * (size_t) nb;
        float sumf[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int l = 0; l < nb; ++l) {
            const float da = vy[l].d;
            uint8_t sc[4][8], mn[4][8];
            for (int col = 0; col < 4; ++col) {
                const uint8_t * s0 = b_ptr[l].scales;
                for (int j = 0; j < 4; ++j) {
                    sc[col][j] = s0[j * 4 + col] & 63u;
                    mn[col][j] = s0[(j + 4) * 4 + col] & 63u;
                }
                for (int j = 0; j < 4; ++j) {
                    sc[col][j + 4] = (uint8_t) ((s0[(j + 8) * 4 + col] & 15u) | ((s0[j * 4 + col] >> 6) << 4));
                    mn[col][j + 4] = (uint8_t) ((s0[(j + 8) * 4 + col] >> 4)  | ((s0[(j + 4) * 4 + col] >> 6) << 4));
                }
            }
            for (int col = 0; col < 4; ++col) {
                const float d  = da * race_fp16_to_fp32(b_ptr[l].d[col]);
                const float dm = da * race_fp16_to_fp32(b_ptr[l].dmin[col]);
                int32_t acc_s = 0;
                int32_t acc_m = 0;
                for (int sb = 0; sb < 4; ++sb) {
                    const uint8_t * qp = b_ptr[l].qs + sb * 128;
                    const int8_t  * ap = vy[l].qs + sb * 64;
                    int32_t sum_lo = 0, sum_hi = 0;
                    for (int k = 0; k < 8; ++k) {
                        for (int j = 0; j < 4; ++j) {
                            const uint8_t b = qp[k * 16 + col * 4 + j];
                            sum_lo += (int32_t) (b & 0x0Fu) * (int32_t) ap[k * 4 + j];
                            sum_hi += (int32_t) (b >> 4)    * (int32_t) ap[32 + k * 4 + j];
                        }
                    }
                    acc_s += sum_lo * (int32_t) sc[col][sb * 2 + 0] +
                             sum_hi * (int32_t) sc[col][sb * 2 + 1];
                    acc_m += ((int32_t) vy[l].bsums[sb * 4 + 0] + (int32_t) vy[l].bsums[sb * 4 + 1]) * (int32_t) mn[col][sb * 2 + 0]
                           + ((int32_t) vy[l].bsums[sb * 4 + 2] + (int32_t) vy[l].bsums[sb * 4 + 3]) * (int32_t) mn[col][sb * 2 + 1];
                }
                sumf[col] += d * (float) acc_s - dm * (float) acc_m;
            }
        }
        for (int col = 0; col < 4; ++col) {
            s[x * 4 + col] = sumf[col];
        }
    }
}

static void scalar_ptq1_0_c14_x16(
    int n, float * s, const race_block_ptq1_0_c14x16 * vx,
    const race_block_q8_0 * vy, const race_c14_triplet_lut * lut, int nc) {
    const int nb = n / RACE_QK_PTQ1_0;
    for (int col = 0; col < nc; col += 16) {
        const race_block_ptq1_0_c14x16 * bx = vx + (size_t) (col / 16) * (size_t) nb;
        float sumf[16] = {};
        for (int b = 0; b < nb; ++b) {
            const race_c14_triplet_lut * blut = lut + (size_t) b * 44;
            const race_block_q8_0 * by = vy + (size_t) b * 4;
            for (int r = 0; r < 16; ++r) {
                const float d0 = race_fp16_to_fp32(bx[b].d[r]);
                uint8_t idx[44];
                uint8_t neg[44];
                for (int o = 0; o < 5; ++o) {
                    const uint8_t sg = bx[b].octs[o].sgn[r];
                    for (int k = 0; k < 8; ++k) {
                        const uint8_t byte = bx[b].octs[o].nib[k >> 1][r];
                        idx[o * 8 + k] = (k & 1) ? (byte >> 4) : (byte & 0x0Fu);
                        neg[o * 8 + k] = (uint8_t) ((sg >> k) & 1u);
                    }
                }
                {
                    const uint8_t sg = bx[b].tail4.sgn[r];
                    for (int k = 0; k < 4; ++k) {
                        const uint8_t byte = bx[b].tail4.nib[k >> 1][r];
                        idx[40 + k] = (k & 1) ? (byte >> 4) : (byte & 0x0Fu);
                        neg[40 + k] = (uint8_t) ((sg >> k) & 1u);
                    }
                }
                for (int sb = 0; sb < 4; ++sb) {
                    int32_t isum = 0;
                    for (int k = 0; k < 11; ++k) {
                        const int t = sb * 11 + k;
                        const race_c14_triplet_lut * L = &blut[t];
                        const uint8_t ix = idx[t];
                        int16_t val = (int16_t) ((uint16_t) L->lo[ix] | ((uint16_t) L->hi[ix] << 8));
                        if (neg[t]) {
                            val = (int16_t) (-val);
                        }
                        isum += (int32_t) val;
                    }
                    sumf[r] += d0 * race_fp16_to_fp32(by[sb].d) * (float) isum;
                }
            }
        }
        for (int r = 0; r < 16; ++r) {
            s[col + r] = sumf[r];
        }
    }
}

static void scalar_fwht_512_q8_0(
    int n_elems, race_block_q8_0 * dst, const float * src, const float * signs) {
    const float kInvSqrt512 = 0.044194173824159216f;
    for (int off = 0; off < n_elems; off += RACE_FWHT_BLK) {
        float tmp[RACE_FWHT_BLK];
        race_block_q8_0 * out_blks = dst + (off / RACE_QK8_0);
        for (int i = 0; i < RACE_FWHT_BLK; ++i) {
            tmp[i] = signs ? (src[off + i] * signs[off + i]) : src[off + i];
        }
        for (int len = 1; len < RACE_FWHT_BLK; len <<= 1) {
            for (int i = 0; i < RACE_FWHT_BLK; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    const float u = tmp[i + j];
                    const float v = tmp[i + j + len];
                    tmp[i + j]       = u + v;
                    tmp[i + j + len] = u - v;
                }
            }
        }
        for (int g = 0; g < 16; ++g) {
            const float * blk = tmp + g * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                amax = std::max(amax, std::fabs(blk[i]));
            }
            const float d  = (amax * kInvSqrt512) / 127.0f;
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            out_blks[g].d = race_fp32_to_fp16(d);
            for (int i = 0; i < 32; ++i) {
                long q = std::lrintf(blk[i] * id);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                out_blks[g].qs[i] = (int8_t) q;
            }
        }
    }
}

static void scalar_gdn_state_128(
    int head_size, float * S, float * attn_out,
    const float * k, const float * v, const float * q,
    float g_exp, float beta, float scale) {
    float kq_dot = 0.0f;
    for (int i = 0; i < head_size; ++i) {
        kq_dot += k[i] * q[i];
    }
    for (int j = 0; j < head_size; ++j) {
        float * row = S + (size_t) j * head_size;
        float sk = 0.0f;
        float sq = 0.0f;
        for (int i = 0; i < head_size; ++i) {
            sk += row[i] * k[i];
            sq += row[i] * q[i];
        }
        const float delta = (v[j] - g_exp * sk) * beta;
        attn_out[j] = (g_exp * sq + delta * kq_dot) * scale;
        for (int i = 0; i < head_size; ++i) {
            row[i] = g_exp * row[i] + delta * k[i];
        }
    }
}

static const beehive_win_vnni_race_v1 g_scalar_kernels = {
    BEEHIVE_WIN_VNNI_RACE_ABI_VERSION,
    "scalar",
    "Scalar C++ Oracle",
    scalar_q8_0_4x4,
    scalar_q8_0_4x4,
    scalar_q8_0_4x4,
    scalar_pq2_0_4x4,
    scalar_pq2_0_4x4,
    scalar_pq2_0_4x4,
    scalar_q4_k_4x4,
    scalar_q4_k_4x4,
    scalar_q4_k_4x4,
    scalar_ptq1_0_c14_x16,
    scalar_fwht_512_q8_0,
    scalar_gdn_state_128,
};

const beehive_win_vnni_race_v1 * scalar_arl_get_kernels(void) {
    return &g_scalar_kernels;
}

/* ==========================================================================
 * Lion Cove P-Core Detection & Pinning (GetLogicalProcessorInformationEx)
 * ========================================================================== */

struct pinned_core_info {
    int      core_index     = -1;
    int      logical_cpu    = -1;
    int      efficiency_cls = -1;
    int      max_efficiency = -1;
    int      total_cores    = 0;
    int      pcore_count    = 0;
    uint64_t affinity_mask  = 0;
    bool     pinned         = false;
};

static pinned_core_info pin_to_lion_cove_pcore(int requested_pcore_idx) {
    pinned_core_info info;
#ifdef _WIN32
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) {
        return info;
    }
    std::vector<uint8_t> buf(len);
    if (!GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
            &len)) {
        return info;
    }

    struct core_entry {
        int      core_idx;
        int      eff_class;
        uint64_t mask;
        int      first_cpu;
    };
    std::vector<core_entry> cores;

    DWORD offset = 0;
    int idx = 0;
    while (offset < len) {
        const auto * rec = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(buf.data() + offset);
        if (rec->Relationship == RelationProcessorCore && rec->Processor.GroupCount > 0) {
            uint64_t mask = static_cast<uint64_t>(rec->Processor.GroupMask[0].Mask);
            int eff = static_cast<int>(rec->Processor.EfficiencyClass);
            int first_cpu = -1;
            for (int b = 0; b < 64; ++b) {
                if ((mask >> b) & 1ULL) {
                    first_cpu = b;
                    break;
                }
            }
            cores.push_back({ idx, eff, mask, first_cpu });
            info.max_efficiency = std::max(info.max_efficiency, eff);
            ++idx;
        }
        offset += rec->Size;
    }
    info.total_cores = static_cast<int>(cores.size());

    std::vector<core_entry> pcores;
    for (const auto & c : cores) {
        if (c.eff_class == info.max_efficiency) {
            pcores.push_back(c);
        }
    }
    info.pcore_count = static_cast<int>(pcores.size());
    if (!pcores.empty()) {
        const int pick = std::min(std::max(requested_pcore_idx, 0), static_cast<int>(pcores.size()) - 1);
        const core_entry & sel = pcores[pick];
        info.core_index     = sel.core_idx;
        info.efficiency_cls = sel.eff_class;
        // Pin to ONE logical processor of that P-core (Lion Cove has no SMT, 1 thread/core)
        info.logical_cpu    = sel.first_cpu;
        info.affinity_mask  = (sel.first_cpu >= 0) ? (1ULL << sel.first_cpu) : sel.mask;

        SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
        if (SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(info.affinity_mask)) != 0) {
            info.pinned = true;
        }
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
        Sleep(0);
    }
#else
    (void) requested_pcore_idx;
#endif
    return info;
}

static inline uint64_t read_rdtscp(unsigned int * aux_out) {
#if defined(_WIN32)
    unsigned int aux = 0;
    const uint64_t t = __rdtscp(&aux);
    if (aux_out) *aux_out = aux;
    return t;
#else
    if (aux_out) *aux_out = 0;
    return 0;
#endif
}

static inline uint64_t read_thread_cycles(void) {
#if defined(_WIN32)
    ULONG64 cyc = 0;
    QueryThreadCycleTime(GetCurrentThread(), &cyc);
    return static_cast<uint64_t>(cyc);
#else
    return 0;
#endif
}

/* ==========================================================================
 * Deterministic Dataset Generation
 * ========================================================================== */

static uint32_t g_rng = 0x13579BDFu;
static inline uint32_t next_u32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}
static inline float next_f32(float lo, float hi) {
    return lo + (hi - lo) * (static_cast<float>(next_u32() & 0xFFFFFFu) / 16777216.0f);
}

static void build_c14_lut_for_q8_0(const race_block_q8_0 * a, int nb_q8, race_c14_triplet_lut * lut) {
    int out = 0;
    for (int b = 0; b < nb_q8; ++b) {
        const int8_t * qs = a[b].qs;
        for (int k = 0; k < 11; ++k) {
            const int a0 = qs[k * 3 + 0];
            const int a1 = (k * 3 + 1 < 32) ? qs[k * 3 + 1] : 0;
            const int a2 = (k * 3 + 2 < 32) ? qs[k * 3 + 2] : 0;
            race_c14_triplet_lut * L = &lut[out++];
            for (int c = 0; c < 14; ++c) {
                const int u  = 13 + c;
                const int w0 = (u % 3) - 1;
                const int w1 = ((u / 3) % 3) - 1;
                const int w2 = (u / 9) - 1;
                const int16_t val = static_cast<int16_t>(w0 * a0 + w1 * a1 + w2 * a2);
                L->lo[c] = static_cast<uint8_t>(static_cast<uint16_t>(val) & 0xFFu);
                L->hi[c] = static_cast<uint8_t>((static_cast<uint16_t>(val) >> 8) & 0xFFu);
            }
            L->lo[14] = 0; L->lo[15] = 0;
            L->hi[14] = 0; L->hi[15] = 0;
        }
    }
}

struct race_dataset {
    int n_gemv  = 2048;
    int nc_gemv = 256;
    int n_fwht  = 2048;
    int gdn_d   = 128;

    std::vector<race_block_q8_0>          y_q8_0;
    std::vector<race_block_q8_K>          y_q8_K;
    std::vector<race_block_q8_0x4>        w_q8_0;
    std::vector<race_block_pq2_0x4>       w_pq2_0;
    std::vector<race_block_q4_Kx4>        w_q4_k;
    std::vector<race_block_ptq1_0_c14x16> w_ptq1_0_c14;
    std::vector<race_c14_triplet_lut>     c14_lut;
    std::vector<float>                    fwht_src;
    std::vector<float>                    fwht_signs;
    std::vector<float>                    gdn_S0;
    std::vector<float>                    gdn_k;
    std::vector<float>                    gdn_v;
    std::vector<float>                    gdn_q;
};

static void init_dataset(race_dataset & ds) {
    g_rng = 0x20261207u;

    ds.y_q8_0.resize(ds.n_gemv / RACE_QK8_0);
    for (auto & b : ds.y_q8_0) {
        b.d = race_fp32_to_fp16(next_f32(0.005f, 0.02f));
        for (int i = 0; i < RACE_QK8_0; ++i) {
            b.qs[i] = static_cast<int8_t>(static_cast<int>(next_u32() % 201u) - 100);
        }
    }

    ds.y_q8_K.resize(ds.n_gemv / RACE_QK_K);
    for (auto & b : ds.y_q8_K) {
        b.d = next_f32(0.002f, 0.01f);
        for (int g = 0; g < RACE_QK_K / 16; ++g) {
            int16_t s = 0;
            for (int j = 0; j < 16; ++j) {
                int8_t q = static_cast<int8_t>(static_cast<int>(next_u32() % 201u) - 100);
                b.qs[g * 16 + j] = q;
                s += q;
            }
            b.bsums[g] = s;
        }
    }

    const int nb_q8 = ds.n_gemv / RACE_QK8_0;
    ds.w_q8_0.resize(static_cast<size_t>(ds.nc_gemv / 4) * nb_q8);
    for (auto & blk : ds.w_q8_0) {
        for (int r = 0; r < 4; ++r) {
            blk.d[r] = race_fp32_to_fp16(next_f32(0.005f, 0.02f));
        }
        for (int i = 0; i < RACE_QK8_0 * 4; ++i) {
            blk.qs[i] = static_cast<int8_t>(static_cast<int>(next_u32() % 201u) - 100);
        }
    }

    const int nb_pq2 = ds.n_gemv / RACE_QK_PQ2_0;
    ds.w_pq2_0.resize(static_cast<size_t>(ds.nc_gemv / 4) * nb_pq2);
    for (auto & blk : ds.w_pq2_0) {
        for (int r = 0; r < 4; ++r) {
            blk.d[r] = race_fp32_to_fp16(next_f32(0.005f, 0.02f));
        }
        for (int i = 0; i < 128; ++i) {
            uint8_t byte = 0;
            for (int k = 0; k < 4; ++k) {
                byte |= static_cast<uint8_t>((next_u32() & 3u) << (2 * k));
            }
            blk.qs[i] = byte;
        }
    }

    const int nb_qk = ds.n_gemv / RACE_QK_K;
    ds.w_q4_k.resize(static_cast<size_t>(ds.nc_gemv / 4) * nb_qk);
    for (auto & blk : ds.w_q4_k) {
        for (int r = 0; r < 4; ++r) {
            blk.d[r]    = race_fp32_to_fp16(next_f32(0.002f, 0.01f));
            blk.dmin[r] = race_fp32_to_fp16(next_f32(0.001f, 0.005f));
        }
        for (int i = 0; i < 48; ++i) {
            blk.scales[i] = static_cast<uint8_t>(next_u32() & 0xFFu);
        }
        for (int i = 0; i < 512; ++i) {
            blk.qs[i] = static_cast<uint8_t>(next_u32() & 0xFFu);
        }
    }

    const int nb_ptq = ds.n_gemv / RACE_QK_PTQ1_0;
    ds.c14_lut.resize(static_cast<size_t>(nb_ptq) * 44);
    build_c14_lut_for_q8_0(ds.y_q8_0.data(), nb_ptq * 4, ds.c14_lut.data());
    ds.w_ptq1_0_c14.resize(static_cast<size_t>(ds.nc_gemv / 16) * nb_ptq);
    for (auto & blk : ds.w_ptq1_0_c14) {
        for (int r = 0; r < 16; ++r) {
            blk.d[r] = race_fp32_to_fp16(next_f32(0.005f, 0.02f));
        }
        for (int o = 0; o < 5; ++o) {
            for (int r = 0; r < 16; ++r) {
                blk.octs[o].sgn[r] = static_cast<uint8_t>(next_u32() & 0xFFu);
                for (int b = 0; b < 4; ++b) {
                    const uint8_t i0 = static_cast<uint8_t>(next_u32() % 14u);
                    const uint8_t i1 = static_cast<uint8_t>(next_u32() % 14u);
                    blk.octs[o].nib[b][r] = static_cast<uint8_t>(i0 | (i1 << 4));
                }
            }
        }
        for (int r = 0; r < 16; ++r) {
            blk.tail4.sgn[r] = static_cast<uint8_t>(next_u32() & 0x0Fu);
            for (int b = 0; b < 2; ++b) {
                const uint8_t i0 = static_cast<uint8_t>(next_u32() % 14u);
                const uint8_t i1 = static_cast<uint8_t>(next_u32() % 14u);
                blk.tail4.nib[b][r] = static_cast<uint8_t>(i0 | (i1 << 4));
            }
        }
    }

    ds.fwht_src.resize(ds.n_fwht);
    ds.fwht_signs.resize(ds.n_fwht);
    for (int i = 0; i < ds.n_fwht; ++i) {
        ds.fwht_src[i]   = next_f32(-0.5f, 0.5f);
        ds.fwht_signs[i] = (next_u32() & 1u) ? 1.0f : -1.0f;
    }

    ds.gdn_S0.resize(static_cast<size_t>(ds.gdn_d) * ds.gdn_d);
    ds.gdn_k.resize(ds.gdn_d);
    ds.gdn_v.resize(ds.gdn_d);
    ds.gdn_q.resize(ds.gdn_d);
    for (float & x : ds.gdn_S0) {
        x = next_f32(-0.2f, 0.2f);
    }
    for (int i = 0; i < ds.gdn_d; ++i) {
        ds.gdn_k[i] = next_f32(-0.15f, 0.15f);
        ds.gdn_v[i] = next_f32(-0.5f, 0.5f);
        ds.gdn_q[i] = next_f32(-0.15f, 0.15f);
    }
}

static float max_abs_diff(const float * a, const float * b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static float fwht_q8_max_abs_diff(const race_block_q8_0 * a, const race_block_q8_0 * b, size_t nb) {
    float mx = 0.0f;
    for (size_t i = 0; i < nb; ++i) {
        const float da = race_fp16_to_fp32(a[i].d);
        const float db = race_fp16_to_fp32(b[i].d);
        for (int j = 0; j < RACE_QK8_0; ++j) {
            const float d = std::fabs(da * a[i].qs[j] - db * b[i].qs[j]);
            if (d > mx) mx = d;
        }
    }
    return mx;
}

/* ==========================================================================
 * Parity & Pinned Hardware Cycle Benchmark
 * ========================================================================== */

struct bench_metrics {
    double core_cycles;
    double tsc_cycles;
    double ns;
};

template <typename Fn>
static bench_metrics measure_median(int iters, Fn && fn) {
    std::vector<double> c_core, c_tsc, c_ns;
    c_core.reserve(9);
    c_tsc.reserve(9);
    c_ns.reserve(9);

    for (int w = 0; w < 3; ++w) {
        fn();
    }

    for (int rep = 0; rep < 9; ++rep) {
        unsigned int aux0 = 0, aux1 = 0;
        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t cyc0 = read_thread_cycles();
        const uint64_t tsc0 = read_rdtscp(&aux0);
        for (int it = 0; it < iters; ++it) {
            fn();
        }
        const uint64_t tsc1 = read_rdtscp(&aux1);
        const uint64_t cyc1 = read_thread_cycles();
        const auto t1 = std::chrono::steady_clock::now();

        c_core.push_back(static_cast<double>(cyc1 - cyc0) / static_cast<double>(iters));
        c_tsc.push_back(static_cast<double>(tsc1 - tsc0) / static_cast<double>(iters));
        c_ns.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(iters));
    }
    std::sort(c_core.begin(), c_core.end());
    std::sort(c_tsc.begin(), c_tsc.end());
    std::sort(c_ns.begin(), c_ns.end());
    return { c_core[c_core.size() / 2], c_tsc[c_tsc.size() / 2], c_ns[c_ns.size() / 2] };
}

static bool verify_all_parity(
    const beehive_win_vnni_race_v1 * ref,
    const std::vector<const beehive_win_vnni_race_v1 *> & providers,
    const race_dataset & ds) {
    bool all_ok = true;
    const float tol = 1e-4f;

    auto check = [&](const char * prov, const char * kname, float err) {
        const bool pass = std::isfinite(err) && err < tol;
        std::printf("  [PARITY] %-8s %-20s max_abs_err=%.3e (tol<%.0e) -> %s\n",
                    prov, kname, err, tol, pass ? "PASS" : "FAIL");
        if (!pass) all_ok = false;
    };

    std::vector<float> r_f(ds.nc_gemv), c_f(ds.nc_gemv);
    std::vector<race_block_q8_0> r_fq(ds.n_fwht / RACE_QK8_0), c_fq(ds.n_fwht / RACE_QK8_0);

    for (const auto * p : providers) {
        std::printf("\nProvider: %s (%s)\n", p->provider_name, p->compiler_info);

        ref->q8_0_4x4_avx2(ds.n_gemv, r_f.data(), ds.w_q8_0.data(), ds.y_q8_0.data(), ds.nc_gemv);
        p->q8_0_4x4_avx2(ds.n_gemv, c_f.data(), ds.w_q8_0.data(), ds.y_q8_0.data(), ds.nc_gemv);
        check(p->provider_name, "q8_0_4x4_avx2", max_abs_diff(r_f.data(), c_f.data(), ds.nc_gemv));

        p->q8_0_4x4_vnni(ds.n_gemv, c_f.data(), ds.w_q8_0.data(), ds.y_q8_0.data(), ds.nc_gemv);
        check(p->provider_name, "q8_0_4x4_vnni", max_abs_diff(r_f.data(), c_f.data(), ds.nc_gemv));

        p->q8_0_4x4_vnni_int8(ds.n_gemv, c_f.data(), ds.w_q8_0.data(), ds.y_q8_0.data(), ds.nc_gemv);
        check(p->provider_name, "q8_0_4x4_vnni_int8", max_abs_diff(r_f.data(), c_f.data(), ds.nc_gemv));

        ref->pq2_0_4x4_avx2(ds.n_gemv, r_f.data(), ds.w_pq2_0.data(), ds.y_q8_0.data(), ds.nc_gemv);
        p->pq2_0_4x4_avx2(ds.n_gemv, c_f.data(), ds.w_pq2_0.data(), ds.y_q8_0.data(), ds.nc_gemv);
        check(p->provider_name, "pq2_0_4x4_avx2", max_abs_diff(r_f.data(), c_f.data(), ds.nc_gemv));

        p->pq2_0_4x4_vnni(ds.n_gemv, c_f.data(), ds.w_pq2_0.data(), ds.y_q8_0.data(), ds.nc_gemv);
        check(p->provider_name, "pq2_0_4x4_vnni", max_abs_diff(r_f.data(), c_f.data(), ds.nc_gemv));

        p->pq2_0_4x4_vnni_int8(ds.n_gemv, c_f.data(), ds.w_pq2_0.data(), ds.y_q8_0.data(), ds.nc_gemv);
        check(p->provider_name, "pq2_0_4x4_vnni_int8", max_abs_diff(r_f.data(), c_f.data(), ds.nc_gemv));

        ref->q4_k_4x4_avx2(ds.n_gemv, r_f.data(), ds.w_q4_k.data(), ds.y_q8_K.data(), ds.nc_gemv);
        p->q4_k_4x4_avx2(ds.n_gemv, c_f.data(), ds.w_q4_k.data(), ds.y_q8_K.data(), ds.nc_gemv);
        check(p->provider_name, "q4_k_4x4_avx2", max_abs_diff(r_f.data(), c_f.data(), ds.nc_gemv));

        p->q4_k_4x4_vnni(ds.n_gemv, c_f.data(), ds.w_q4_k.data(), ds.y_q8_K.data(), ds.nc_gemv);
        check(p->provider_name, "q4_k_4x4_vnni", max_abs_diff(r_f.data(), c_f.data(), ds.nc_gemv));

        p->q4_k_4x4_vnni_int8(ds.n_gemv, c_f.data(), ds.w_q4_k.data(), ds.y_q8_K.data(), ds.nc_gemv);
        check(p->provider_name, "q4_k_4x4_vnni_int8", max_abs_diff(r_f.data(), c_f.data(), ds.nc_gemv));

        ref->ptq1_0_c14_x16(ds.n_gemv, r_f.data(), ds.w_ptq1_0_c14.data(), ds.y_q8_0.data(), ds.c14_lut.data(), ds.nc_gemv);
        p->ptq1_0_c14_x16(ds.n_gemv, c_f.data(), ds.w_ptq1_0_c14.data(), ds.y_q8_0.data(), ds.c14_lut.data(), ds.nc_gemv);
        check(p->provider_name, "ptq1_0_c14_x16", max_abs_diff(r_f.data(), c_f.data(), ds.nc_gemv));

        ref->fwht_512_q8_0(ds.n_fwht, r_fq.data(), ds.fwht_src.data(), ds.fwht_signs.data());
        p->fwht_512_q8_0(ds.n_fwht, c_fq.data(), ds.fwht_src.data(), ds.fwht_signs.data());
        check(p->provider_name, "fwht_512_q8_0", fwht_q8_max_abs_diff(r_fq.data(), c_fq.data(), r_fq.size()));

        std::vector<float> r_S = ds.gdn_S0, c_S = ds.gdn_S0;
        std::vector<float> r_a(ds.gdn_d), c_a(ds.gdn_d);
        ref->gdn_state_128(ds.gdn_d, r_S.data(), r_a.data(), ds.gdn_k.data(), ds.gdn_v.data(),
                           ds.gdn_q.data(), 0.92f, 0.35f, 0.088388f);
        p->gdn_state_128(ds.gdn_d, c_S.data(), c_a.data(), ds.gdn_k.data(), ds.gdn_v.data(),
                         ds.gdn_q.data(), 0.92f, 0.35f, 0.088388f);
        const float gdn_err = std::max(max_abs_diff(r_a.data(), c_a.data(), r_a.size()),
                                       max_abs_diff(r_S.data(), c_S.data(), r_S.size()));
        check(p->provider_name, "gdn_state_128", gdn_err);
    }

    if (providers.size() >= 2) {
        std::printf("\nCross-Compiler Numerical Parity (vs %s):\n", providers[0]->provider_name);
        for (size_t i = 1; i < providers.size(); ++i) {
            const auto * a = providers[0];
            const auto * b = providers[i];

            a->q8_0_4x4_vnni_int8(ds.n_gemv, r_f.data(), ds.w_q8_0.data(), ds.y_q8_0.data(), ds.nc_gemv);
            b->q8_0_4x4_vnni_int8(ds.n_gemv, c_f.data(), ds.w_q8_0.data(), ds.y_q8_0.data(), ds.nc_gemv);
            check(b->provider_name, "xcomp_q8_vnni_int8", max_abs_diff(r_f.data(), c_f.data(), ds.nc_gemv));

            a->pq2_0_4x4_vnni_int8(ds.n_gemv, r_f.data(), ds.w_pq2_0.data(), ds.y_q8_0.data(), ds.nc_gemv);
            b->pq2_0_4x4_vnni_int8(ds.n_gemv, c_f.data(), ds.w_pq2_0.data(), ds.y_q8_0.data(), ds.nc_gemv);
            check(b->provider_name, "xcomp_pq2_vnni_int8", max_abs_diff(r_f.data(), c_f.data(), ds.nc_gemv));

            a->q4_k_4x4_vnni_int8(ds.n_gemv, r_f.data(), ds.w_q4_k.data(), ds.y_q8_K.data(), ds.nc_gemv);
            b->q4_k_4x4_vnni_int8(ds.n_gemv, c_f.data(), ds.w_q4_k.data(), ds.y_q8_K.data(), ds.nc_gemv);
            check(b->provider_name, "xcomp_q4k_vnni_int8", max_abs_diff(r_f.data(), c_f.data(), ds.nc_gemv));

            a->ptq1_0_c14_x16(ds.n_gemv, r_f.data(), ds.w_ptq1_0_c14.data(), ds.y_q8_0.data(), ds.c14_lut.data(), ds.nc_gemv);
            b->ptq1_0_c14_x16(ds.n_gemv, c_f.data(), ds.w_ptq1_0_c14.data(), ds.y_q8_0.data(), ds.c14_lut.data(), ds.nc_gemv);
            check(b->provider_name, "xcomp_ptq1_c14", max_abs_diff(r_f.data(), c_f.data(), ds.nc_gemv));

            a->fwht_512_q8_0(ds.n_fwht, r_fq.data(), ds.fwht_src.data(), ds.fwht_signs.data());
            b->fwht_512_q8_0(ds.n_fwht, c_fq.data(), ds.fwht_src.data(), ds.fwht_signs.data());
            check(b->provider_name, "xcomp_fwht_512_q8", fwht_q8_max_abs_diff(r_fq.data(), c_fq.data(), r_fq.size()));

            std::vector<float> a_S = ds.gdn_S0, b_S = ds.gdn_S0;
            std::vector<float> a_a(ds.gdn_d), b_a(ds.gdn_d);
            a->gdn_state_128(ds.gdn_d, a_S.data(), a_a.data(), ds.gdn_k.data(), ds.gdn_v.data(),
                             ds.gdn_q.data(), 0.92f, 0.35f, 0.088388f);
            b->gdn_state_128(ds.gdn_d, b_S.data(), b_a.data(), ds.gdn_k.data(), ds.gdn_v.data(),
                             ds.gdn_q.data(), 0.92f, 0.35f, 0.088388f);
            check(b->provider_name, "xcomp_gdn_128",
                  std::max(max_abs_diff(a_a.data(), b_a.data(), a_a.size()),
                           max_abs_diff(a_S.data(), b_S.data(), a_S.size())));
        }
    }

    return all_ok;
}

static void run_tournament(
    const std::vector<const beehive_win_vnni_race_v1 *> & providers,
    const race_dataset & ds,
    int gemv_iters,
    int elem_iters) {
    std::vector<float> out(ds.nc_gemv);
    std::vector<race_block_q8_0> fw_q(ds.n_fwht / RACE_QK8_0);
    std::vector<float> S = ds.gdn_S0;
    std::vector<float> attn(ds.gdn_d);

    std::printf("\n====================================================================================================\n");
    std::printf("PINNED LION COVE P-CORE CYCLE TOURNAMENT (QueryThreadCycleTime + RDTSCP, median of 9 trials)\n");
    std::printf("GEMV shape: N=%d, NC=%d (%d iters) | FWHT N=%d (%d iters) | GDN D=%d (%d iters)\n",
                ds.n_gemv, ds.nc_gemv, gemv_iters, ds.n_fwht, elem_iters, ds.gdn_d, elem_iters);
    std::printf("====================================================================================================\n");
    std::printf("%-10s %-22s | %12s | %12s | %10s | %10s\n",
                "Compiler", "Kernel / ISA", "Core Cyc/it", "TSC Cyc/it", "Time (ns)", "Cyc/block");
    std::printf("----------------------------------------------------------------------------------------------------\n");

    auto report = [&](const char * prov, const char * kname, const bench_metrics & m, double units) {
        std::printf("%-10s %-22s | %12.1f | %12.1f | %10.1f | %10.2f\n",
                    prov, kname, m.core_cycles, m.tsc_cycles, m.ns, m.core_cycles / units);
    };

    const double q8_blocks  = static_cast<double>(ds.nc_gemv / 4) * (ds.n_gemv / RACE_QK8_0);
    const double pq2_blocks = static_cast<double>(ds.nc_gemv / 4) * (ds.n_gemv / RACE_QK_PQ2_0);
    const double q4k_blocks = static_cast<double>(ds.nc_gemv / 4) * (ds.n_gemv / RACE_QK_K);
    const double c14_blocks = static_cast<double>(ds.nc_gemv / 16) * (ds.n_gemv / RACE_QK_PTQ1_0);
    const double fw_blocks  = static_cast<double>(ds.n_fwht / RACE_FWHT_BLK);
    const double gdn_rows   = static_cast<double>(ds.gdn_d);

    struct row_spec {
        const char * name;
        int          kind;
    };
    const row_spec rows[] = {
        { "q8_0_4x4_avx2",       0 },
        { "q8_0_4x4_vnni",       1 },
        { "q8_0_4x4_vnni_int8",  2 },
        { "pq2_0_4x4_avx2",      3 },
        { "pq2_0_4x4_vnni",      4 },
        { "pq2_0_4x4_vnni_int8", 5 },
        { "q4_k_4x4_avx2",       6 },
        { "q4_k_4x4_vnni",       7 },
        { "q4_k_4x4_vnni_int8",  8 },
        { "ptq1_0_c14_x16",      9 },
        { "fwht_512_q8_0",      10 },
        { "gdn_state_128",      11 },
    };

    for (const auto & r : rows) {
        for (const auto * p : providers) {
            bench_metrics m{};
            double units = 1.0;
            switch (r.kind) {
                case 0:
                    m = measure_median(gemv_iters, [&]() {
                        p->q8_0_4x4_avx2(ds.n_gemv, out.data(), ds.w_q8_0.data(), ds.y_q8_0.data(), ds.nc_gemv);
                    });
                    units = q8_blocks;
                    break;
                case 1:
                    m = measure_median(gemv_iters, [&]() {
                        p->q8_0_4x4_vnni(ds.n_gemv, out.data(), ds.w_q8_0.data(), ds.y_q8_0.data(), ds.nc_gemv);
                    });
                    units = q8_blocks;
                    break;
                case 2:
                    m = measure_median(gemv_iters, [&]() {
                        p->q8_0_4x4_vnni_int8(ds.n_gemv, out.data(), ds.w_q8_0.data(), ds.y_q8_0.data(), ds.nc_gemv);
                    });
                    units = q8_blocks;
                    break;
                case 3:
                    m = measure_median(gemv_iters, [&]() {
                        p->pq2_0_4x4_avx2(ds.n_gemv, out.data(), ds.w_pq2_0.data(), ds.y_q8_0.data(), ds.nc_gemv);
                    });
                    units = pq2_blocks;
                    break;
                case 4:
                    m = measure_median(gemv_iters, [&]() {
                        p->pq2_0_4x4_vnni(ds.n_gemv, out.data(), ds.w_pq2_0.data(), ds.y_q8_0.data(), ds.nc_gemv);
                    });
                    units = pq2_blocks;
                    break;
                case 5:
                    m = measure_median(gemv_iters, [&]() {
                        p->pq2_0_4x4_vnni_int8(ds.n_gemv, out.data(), ds.w_pq2_0.data(), ds.y_q8_0.data(), ds.nc_gemv);
                    });
                    units = pq2_blocks;
                    break;
                case 6:
                    m = measure_median(gemv_iters, [&]() {
                        p->q4_k_4x4_avx2(ds.n_gemv, out.data(), ds.w_q4_k.data(), ds.y_q8_K.data(), ds.nc_gemv);
                    });
                    units = q4k_blocks;
                    break;
                case 7:
                    m = measure_median(gemv_iters, [&]() {
                        p->q4_k_4x4_vnni(ds.n_gemv, out.data(), ds.w_q4_k.data(), ds.y_q8_K.data(), ds.nc_gemv);
                    });
                    units = q4k_blocks;
                    break;
                case 8:
                    m = measure_median(gemv_iters, [&]() {
                        p->q4_k_4x4_vnni_int8(ds.n_gemv, out.data(), ds.w_q4_k.data(), ds.y_q8_K.data(), ds.nc_gemv);
                    });
                    units = q4k_blocks;
                    break;
                case 9:
                    m = measure_median(gemv_iters, [&]() {
                        p->ptq1_0_c14_x16(ds.n_gemv, out.data(), ds.w_ptq1_0_c14.data(), ds.y_q8_0.data(), ds.c14_lut.data(), ds.nc_gemv);
                    });
                    units = c14_blocks;
                    break;
                case 10:
                    m = measure_median(elem_iters, [&]() {
                        p->fwht_512_q8_0(ds.n_fwht, fw_q.data(), ds.fwht_src.data(), ds.fwht_signs.data());
                    });
                    units = fw_blocks;
                    break;
                case 11:
                    std::memcpy(S.data(), ds.gdn_S0.data(), ds.gdn_S0.size() * sizeof(float));
                    m = measure_median(elem_iters, [&]() {
                        p->gdn_state_128(ds.gdn_d, S.data(), attn.data(), ds.gdn_k.data(), ds.gdn_v.data(),
                                         ds.gdn_q.data(), 0.99f, 0.25f, 0.088388f);
                    });
                    units = gdn_rows;
                    break;
            }
            report(p->provider_name, r.name, m, units);
        }
        std::printf("----------------------------------------------------------------------------------------------------\n");
    }
}

static bool host_has_arl_isa() {
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
    int info[4] = { 0, 0, 0, 0 };
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool fma     = (info[2] & (1 << 12)) != 0;
    const bool avx     = (info[2] & (1 << 28)) != 0;
    if (!osxsave || !fma || !avx) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6) != 0x6) return false;
    __cpuidex(info, 7, 0);
    const bool avx2 = (info[1] & (1 << 5)) != 0;
    if (!avx2) return false;
    __cpuidex(info, 7, 1);
    const bool avx_vnni      = (info[0] & (1 << 4)) != 0;
    const bool avx_vnni_int8 = (info[3] & (1 << 4)) != 0;
    return avx_vnni && avx_vnni_int8;
#else
    return false;
#endif
}

int main(int argc, char ** argv) {
    bool run_bench = true;
    int pcore_idx  = 0;
    int gemv_iters = 200;
    int elem_iters = 500;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--test-only") == 0) {
            run_bench = false;
        } else if (std::strcmp(argv[i], "--pcore") == 0 && i + 1 < argc) {
            pcore_idx = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--gemv-iters") == 0 && i + 1 < argc) {
            gemv_iters = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--elem-iters") == 0 && i + 1 < argc) {
            elem_iters = std::atoi(argv[++i]);
        }
    }

    if (!host_has_arl_isa()) {
        std::printf("SKIP: host CPU lacks AVX2+FMA+AVX-VNNI+AVX-VNNI-INT8\n");
        return run_bench ? 2 : 0;
    }

    const pinned_core_info pin = pin_to_lion_cove_pcore(pcore_idx);
    std::printf("BEEHIVE Arrow Lake-S 3-Compiler P-Core Tournament (ABI v%u)\n",
                BEEHIVE_WIN_VNNI_RACE_ABI_VERSION);
    std::printf("CPU Pinning: total_cores=%d, max_EfficiencyClass=%d, pcore_count=%d, selected_core=%d (cpu=%d, mask=0x%llx, pinned=%s)\n",
                pin.total_cores, pin.max_efficiency, pin.pcore_count,
                pin.core_index, pin.logical_cpu,
                static_cast<unsigned long long>(pin.affinity_mask),
                pin.pinned ? "YES" : "NO");
    std::printf("NOTE: Intel VTune (vtune.exe) is NOT installed on this workstation; measuring hardware core cycles via QueryThreadCycleTime + RDTSCP.\n");

    const beehive_win_vnni_race_v1 * ref = scalar_arl_get_kernels();
    std::vector<const beehive_win_vnni_race_v1 *> providers;
#ifdef BEEHIVE_WIN_RACE_HAS_MSVC
    providers.push_back(msvc_arl_get_kernels());
#endif
#ifdef BEEHIVE_WIN_RACE_HAS_CLANG
    providers.push_back(clang_arl_get_kernels());
#endif
#ifdef BEEHIVE_WIN_RACE_HAS_GCC
    providers.push_back(gcc_arl_get_kernels());
#endif

    if (providers.empty()) {
        std::fprintf(stderr, "No compiler kernel providers compiled in!\n");
        return 2;
    }

    race_dataset ds;
    init_dataset(ds);

    if (!verify_all_parity(ref, providers, ds)) {
        std::fprintf(stderr, "PARITY FAILURE\n");
        return 1;
    }

    if (run_bench) {
#ifdef _WIN32
        const DWORD cpu_before = GetCurrentProcessorNumber();
#endif
        run_tournament(providers, ds, gemv_iters, elem_iters);
#ifdef _WIN32
        const DWORD cpu_after = GetCurrentProcessorNumber();
        std::printf("Pinning verification: logical_cpu_before=%lu, logical_cpu_after=%lu\n",
                    static_cast<unsigned long>(cpu_before),
                    static_cast<unsigned long>(cpu_after));
#endif
    }
    return 0;
}
