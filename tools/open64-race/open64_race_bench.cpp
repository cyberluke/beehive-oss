#include "open64_race_abi.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
#if defined(_MSC_VER)
#include <intrin.h>
static inline uint64_t race_rdtscp(void) {
    unsigned int aux = 0;
    return __rdtscp(&aux);
}
#else
static inline uint64_t race_rdtscp(void) {
    uint32_t lo = 0, hi = 0;
    __asm__ __volatile__("rdtscp" : "=a"(lo), "=d"(hi) : : "%rcx");
    return ((uint64_t) hi << 32) | lo;
}
#endif
#else
static inline uint64_t race_rdtscp(void) {
    return 0;
}
#endif

static uint32_t g_rng_state = 0x13579BDFu;
static inline uint32_t next_u32(void) {
    uint32_t x = g_rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng_state = x;
    return x;
}
static inline float next_f32(float lo, float hi) {
    return lo + (hi - lo) * ((float) (next_u32() & 0xFFFFFFu) / 16777216.0f);
}

/* Build valid C-27 triplet LUT from block_q8_0[4] (exact match to wukong_c27_build_lut_q8_0) */
static void build_c27_lut_for_block(const race_block_q8_0 * by, race_c27_triplet_lut * out_lut44) {
    static const int8_t trits[27][3] = {
        {-1,-1,-1},{ 0,-1,-1},{ 1,-1,-1},{-1, 0,-1},{ 0, 0,-1},{ 1, 0,-1},{-1, 1,-1},{ 0, 1,-1},{ 1, 1,-1},
        {-1,-1, 0},{ 0,-1, 0},{ 1,-1, 0},{-1, 0, 0},{ 0, 0, 0},{ 1, 0, 0},{-1, 1, 0},{ 0, 1, 0},{ 1, 1, 0},
        {-1,-1, 1},{ 0,-1, 1},{ 1,-1, 1},{-1, 0, 1},{ 0, 0, 1},{ 1, 0, 1},{-1, 1, 1},{ 0, 1, 1},{ 1, 1, 1}
    };
    for (int sb = 0; sb < 4; ++sb) {
        const int8_t * qs = by[sb].qs;
        for (int k = 0; k < 11; ++k) {
            race_c27_triplet_lut * L = &out_lut44[sb * 11 + k];
            int8_t a0 = qs[k * 3 + 0];
            int8_t a1 = (k * 3 + 1 < 32) ? qs[k * 3 + 1] : 0;
            int8_t a2 = (k * 3 + 2 < 32) ? qs[k * 3 + 2] : 0;
            for (int ix = 0; ix < 27; ++ix) {
                int16_t val = (int16_t) (trits[ix][0] * a0 + trits[ix][1] * a1 + trits[ix][2] * a2);
                L->lo[ix] = (uint8_t) ((uint16_t) val & 0xFFu);
                L->hi[ix] = (uint8_t) (((uint16_t) val >> 8) & 0xFFu);
            }
            for (int ix = 27; ix < 32; ++ix) {
                L->lo[ix] = 0;
                L->hi[ix] = 0;
            }
        }
    }
}

static void pack_c27_oct(uint8_t oct[5][16], int r, const uint8_t idx8[8]) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= ((uint64_t) (idx8[i] % 27u)) << (5 * i);
    }
    for (int b = 0; b < 5; ++b) {
        oct[b][r] = (uint8_t) ((v >> (8 * b)) & 0xFFu);
    }
}

static void pack_c27_tail4(uint8_t tail4[3][16], int r, const uint8_t idx4[4]) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        v |= ((uint32_t) (idx4[i] % 27u)) << (5 * i);
    }
    for (int b = 0; b < 3; ++b) {
        tail4[b][r] = (uint8_t) ((v >> (8 * b)) & 0xFFu);
    }
}

struct race_dataset {
    int n_gemv = 2048;
    int nc_gemv = 256;
    int n_fwht = 2048;
    int gqa = 4;
    int gdn_d = 128;

    std::vector<race_block_q8_0>         y_q8_0;
    std::vector<race_block_q8_K>         y_q8_K;
    std::vector<race_block_ptq1_0_c27x16> w_ptq1_0;
    std::vector<race_c27_triplet_lut>    c27_lut;
    std::vector<race_block_pq2_0x4>      w_pq2_0;
    std::vector<race_block_q4_Kx4>       w_q4_k;
    std::vector<race_block_q6_Kx4>       w_q6_k;
    std::vector<race_block_q8_0x4>       w_q8_0;
    std::vector<float>                   fwht_src;
    std::vector<float>                   fwht_signs;
    race_kvarn4_record_128               kv_k_rec;
    race_kvarn4_record_128               kv_v_rec;
    std::vector<float>                   kv_Q_scaled;
    std::vector<int8_t>                  kv_q_i8;
    std::vector<float>                   kv_q_scale;
    std::vector<float>                   kv_k_bias;
    std::vector<float>                   kv_k_other;
    std::vector<float>                   kv_v_scale;
    std::vector<float>                   kv_v_zp;
    std::vector<float>                   gdn_S0;
    std::vector<float>                   gdn_k;
    std::vector<float>                   gdn_v;
    std::vector<float>                   gdn_q;
};

static void init_dataset(race_dataset & ds) {
    g_rng_state = 0x20261206u;

    ds.y_q8_0.resize(ds.n_gemv / RACE_QK8_0);
    for (auto & b : ds.y_q8_0) {
        b.d = race_fp32_to_fp16(next_f32(0.01f, 0.05f));
        for (int i = 0; i < RACE_QK8_0; ++i) b.qs[i] = (int8_t) ((int) (next_u32() % 201u) - 100);
    }

    ds.y_q8_K.resize(ds.n_gemv / RACE_QK_K);
    for (auto & b : ds.y_q8_K) {
        b.d = next_f32(0.01f, 0.05f);
        for (int g = 0; g < RACE_QK_K / 16; ++g) {
            int16_t s = 0;
            for (int j = 0; j < 16; ++j) {
                int8_t q = (int8_t) ((int) (next_u32() % 201u) - 100);
                b.qs[g * 16 + j] = q;
                s += q;
            }
            b.bsums[g] = s;
        }
    }

    const int nb_ptq = ds.n_gemv / RACE_QK_PTQ1_0;
    ds.w_ptq1_0.resize((size_t) (ds.nc_gemv / 16) * (size_t) nb_ptq);
    ds.c27_lut.resize((size_t) nb_ptq * 44);
    for (int b = 0; b < nb_ptq; ++b) {
        build_c27_lut_for_block(&ds.y_q8_0[b * 4], &ds.c27_lut[b * 44]);
    }
    for (auto & blk : ds.w_ptq1_0) {
        for (int r = 0; r < 16; ++r) {
            blk.d[r] = race_fp32_to_fp16(next_f32(0.01f, 0.04f));
            for (int o = 0; o < 5; ++o) {
                uint8_t idx8[8];
                for (int i = 0; i < 8; ++i) idx8[i] = (uint8_t) (next_u32() % 27u);
                pack_c27_oct(blk.octs[o], r, idx8);
            }
            uint8_t idx4[4];
            for (int i = 0; i < 4; ++i) idx4[i] = (uint8_t) (next_u32() % 27u);
            pack_c27_tail4(blk.tail4, r, idx4);
        }
    }

    const int nb_pq2 = ds.n_gemv / RACE_QK_PQ2_0;
    ds.w_pq2_0.resize((size_t) (ds.nc_gemv / 4) * (size_t) nb_pq2);
    for (auto & blk : ds.w_pq2_0) {
        for (int r = 0; r < 4; ++r) blk.d[r] = race_fp32_to_fp16(next_f32(0.01f, 0.04f));
        for (int i = 0; i < 128; ++i) {
            uint8_t byte = 0;
            for (int k = 0; k < 4; ++k) byte |= (uint8_t) ((next_u32() % 3u) << (2 * k));
            blk.qs[i] = byte;
        }
    }

    const int nb_qk = ds.n_gemv / RACE_QK_K;
    ds.w_q4_k.resize((size_t) (ds.nc_gemv / 4) * (size_t) nb_qk);
    for (auto & blk : ds.w_q4_k) {
        for (int r = 0; r < 4; ++r) {
            blk.d[r] = race_fp32_to_fp16(next_f32(0.01f, 0.03f));
            blk.dmin[r] = race_fp32_to_fp16(next_f32(0.005f, 0.02f));
        }
        for (int i = 0; i < 48; ++i) blk.scales[i] = (uint8_t) (next_u32() & 0xFFu);
        for (int i = 0; i < 512; ++i) blk.qs[i] = (uint8_t) (next_u32() & 0xFFu);
    }

    ds.w_q6_k.resize((size_t) (ds.nc_gemv / 4) * (size_t) nb_qk);
    for (auto & blk : ds.w_q6_k) {
        for (int r = 0; r < 4; ++r) blk.d[r] = race_fp32_to_fp16(next_f32(0.005f, 0.02f));
        for (int i = 0; i < 64; ++i) blk.scales[i] = (int8_t) ((int) (next_u32() % 63u) - 31);
        for (int i = 0; i < 512; ++i) blk.ql[i] = (uint8_t) (next_u32() & 0xFFu);
        for (int i = 0; i < 256; ++i) blk.qh[i] = (uint8_t) (next_u32() & 0xFFu);
    }

    const int nb_q8 = ds.n_gemv / RACE_QK8_0;
    ds.w_q8_0.resize((size_t) (ds.nc_gemv / 4) * (size_t) nb_q8);
    for (auto & blk : ds.w_q8_0) {
        for (int r = 0; r < 4; ++r) blk.d[r] = race_fp32_to_fp16(next_f32(0.01f, 0.04f));
        for (int i = 0; i < RACE_QK8_0 * 4; ++i) blk.qs[i] = (int8_t) ((int) (next_u32() % 201u) - 100);
    }

    ds.fwht_src.resize(ds.n_fwht);
    ds.fwht_signs.resize(ds.n_fwht);
    for (int i = 0; i < ds.n_fwht; ++i) {
        ds.fwht_src[i] = next_f32(-1.5f, 1.5f);
        ds.fwht_signs[i] = (next_u32() & 1u) ? 1.0f : -1.0f;
    }

    for (size_t i = 0; i < RACE_KVARN4_PAYLOAD_BYTES; ++i) {
        ds.kv_k_rec.payload[i] = (uint8_t) (next_u32() & 0xFFu);
        ds.kv_v_rec.payload[i] = (uint8_t) (next_u32() & 0xFFu);
    }
    ds.kv_Q_scaled.resize((size_t) ds.gqa * RACE_KVARN_GROUP);
    ds.kv_q_i8.resize((size_t) ds.gqa * RACE_KVARN_GROUP);
    ds.kv_q_scale.resize((size_t) ds.gqa);
    ds.kv_k_bias.resize((size_t) ds.gqa);
    ds.kv_k_other.resize(RACE_KVARN_GROUP);
    ds.kv_v_scale.resize(RACE_KVARN_GROUP);
    ds.kv_v_zp.resize(RACE_KVARN_GROUP);
    for (int g = 0; g < ds.gqa; ++g) {
        ds.kv_q_scale[g] = next_f32(0.005f, 0.02f);
        ds.kv_k_bias[g]  = next_f32(-0.5f, 0.5f);
        for (int d = 0; d < RACE_KVARN_GROUP; ++d) {
            ds.kv_Q_scaled[g * RACE_KVARN_GROUP + d] = next_f32(-0.08f, 0.08f);
            ds.kv_q_i8[g * RACE_KVARN_GROUP + d] = (int8_t) ((int) (next_u32() % 201u) - 100);
        }
    }
    for (int p = 0; p < RACE_KVARN_GROUP; ++p) {
        ds.kv_k_other[p] = next_f32(0.5f, 1.5f);
        ds.kv_v_scale[p] = next_f32(0.05f, 0.2f);
        ds.kv_v_zp[p]    = next_f32(-0.5f, 0.5f);
    }

    ds.gdn_S0.resize((size_t) ds.gdn_d * ds.gdn_d);
    ds.gdn_k.resize(ds.gdn_d);
    ds.gdn_v.resize(ds.gdn_d);
    ds.gdn_q.resize(ds.gdn_d);
    for (float & x : ds.gdn_S0) x = next_f32(-0.2f, 0.2f);
    for (int i = 0; i < ds.gdn_d; ++i) {
        ds.gdn_k[i] = next_f32(-0.15f, 0.15f);
        ds.gdn_v[i] = next_f32(-0.5f, 0.5f);
        ds.gdn_q[i] = next_f32(-0.15f, 0.15f);
    }
}

static float max_abs_diff(const float * a, const float * b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static bool verify_provider(const beehive_race_kernels_v1 * ref, const beehive_race_kernels_v1 * cand, const race_dataset & ds) {
    bool ok = true;
    auto check = [&](const char * kname, float err, float tol) {
        const bool pass = std::isfinite(err) && err <= tol;
        std::printf("  [PARITY] %-14s %-18s max_abs_err=%.3e (tol=%.1e) -> %s\n",
                    cand->provider_name, kname, err, tol, pass ? "PASS" : "FAIL");
        if (!pass) ok = false;
    };

    std::vector<float> r_f(ds.nc_gemv), c_f(ds.nc_gemv);
    ref->gemv_ptq1_0_c27x16(ds.n_gemv, r_f.data(), ds.w_ptq1_0.data(), ds.y_q8_0.data(), ds.c27_lut.data(), ds.nc_gemv);
    cand->gemv_ptq1_0_c27x16(ds.n_gemv, c_f.data(), ds.w_ptq1_0.data(), ds.y_q8_0.data(), ds.c27_lut.data(), ds.nc_gemv);
    check("ptq1_0_c27x16", max_abs_diff(r_f.data(), c_f.data(), ds.nc_gemv), 1e-4f);

    ref->gemv_pq2_0_4x4(ds.n_gemv, r_f.data(), ds.w_pq2_0.data(), ds.y_q8_0.data(), ds.nc_gemv);
    cand->gemv_pq2_0_4x4(ds.n_gemv, c_f.data(), ds.w_pq2_0.data(), ds.y_q8_0.data(), ds.nc_gemv);
    check("pq2_0_4x4", max_abs_diff(r_f.data(), c_f.data(), ds.nc_gemv), 1e-4f);

    ref->gemv_q4_k_4x4(ds.n_gemv, r_f.data(), ds.w_q4_k.data(), ds.y_q8_K.data(), ds.nc_gemv);
    cand->gemv_q4_k_4x4(ds.n_gemv, c_f.data(), ds.w_q4_k.data(), ds.y_q8_K.data(), ds.nc_gemv);
    check("q4_k_4x4", max_abs_diff(r_f.data(), c_f.data(), ds.nc_gemv), 5e-4f);

    ref->gemv_q6_k_4x4(ds.n_gemv, r_f.data(), ds.w_q6_k.data(), ds.y_q8_K.data(), ds.nc_gemv);
    cand->gemv_q6_k_4x4(ds.n_gemv, c_f.data(), ds.w_q6_k.data(), ds.y_q8_K.data(), ds.nc_gemv);
    check("q6_k_4x4", max_abs_diff(r_f.data(), c_f.data(), ds.nc_gemv), 5e-4f);

    ref->gemv_q8_0_4x4(ds.n_gemv, r_f.data(), ds.w_q8_0.data(), ds.y_q8_0.data(), ds.nc_gemv);
    cand->gemv_q8_0_4x4(ds.n_gemv, c_f.data(), ds.w_q8_0.data(), ds.y_q8_0.data(), ds.nc_gemv);
    check("q8_0_4x4", max_abs_diff(r_f.data(), c_f.data(), ds.nc_gemv), 5e-4f);

    std::vector<float> r_fw(ds.n_fwht), c_fw(ds.n_fwht);
    ref->fwht_512_f32(ds.n_fwht, r_fw.data(), ds.fwht_src.data(), ds.fwht_signs.data());
    cand->fwht_512_f32(ds.n_fwht, c_fw.data(), ds.fwht_src.data(), ds.fwht_signs.data());
    check("fwht_512_f32", max_abs_diff(r_fw.data(), c_fw.data(), ds.n_fwht), 1e-5f);

    std::vector<race_block_q8_0> r_fq(ds.n_fwht / RACE_QK8_0), c_fq(ds.n_fwht / RACE_QK8_0);
    ref->fwht_512_q8_0(ds.n_fwht, r_fq.data(), ds.fwht_src.data(), ds.fwht_signs.data());
    cand->fwht_512_q8_0(ds.n_fwht, c_fq.data(), ds.fwht_src.data(), ds.fwht_signs.data());
    float fq_err = 0.0f;
    for (size_t b = 0; b < r_fq.size(); ++b) {
        const float rd = race_fp16_to_fp32(r_fq[b].d);
        const float cd = race_fp16_to_fp32(c_fq[b].d);
        for (int i = 0; i < RACE_QK8_0; ++i) {
            fq_err = std::max(fq_err, std::fabs(rd * r_fq[b].qs[i] - cd * c_fq[b].qs[i]));
        }
    }
    check("fwht_512_q8_0", fq_err, 5e-3f);

    std::vector<float> r_M(ds.gqa, -1e30f), c_M(ds.gqa, -1e30f);
    std::vector<float> r_S(ds.gqa, 0.0f), c_S(ds.gqa, 0.0f);
    std::vector<float> r_zp(ds.gqa, 0.0f), c_zp(ds.gqa, 0.0f);
    std::vector<float> r_acc((size_t) ds.gqa * RACE_KVARN_GROUP, 0.0f);
    std::vector<float> c_acc((size_t) ds.gqa * RACE_KVARN_GROUP, 0.0f);
    for (int pos8 = 0; pos8 < 32; pos8 += 8) {
        ref->kvarn4_rb_qk_pv(&ds.kv_k_rec, &ds.kv_v_rec, pos8, ds.gqa,
                             ds.kv_Q_scaled.data(), ds.kv_k_bias.data(), ds.kv_k_other.data(),
                             ds.kv_v_scale.data(), ds.kv_v_zp.data(),
                             r_M.data(), r_S.data(), r_zp.data(), r_acc.data());
        cand->kvarn4_rb_qk_pv(&ds.kv_k_rec, &ds.kv_v_rec, pos8, ds.gqa,
                              ds.kv_Q_scaled.data(), ds.kv_k_bias.data(), ds.kv_k_other.data(),
                              ds.kv_v_scale.data(), ds.kv_v_zp.data(),
                              c_M.data(), c_S.data(), c_zp.data(), c_acc.data());
    }
    float kv_err = std::max(max_abs_diff(r_acc.data(), c_acc.data(), r_acc.size()),
                            max_abs_diff(r_S.data(), c_S.data(), r_S.size()));
    check("kvarn4_rb_qk_pv", kv_err, 1e-4f);

    std::vector<float> r_iqk((size_t) ds.gqa * 16), c_iqk((size_t) ds.gqa * 16);
    ref->kvarn4_int_qk(&ds.kv_k_rec, 16, ds.gqa, ds.kv_q_i8.data(), ds.kv_q_scale.data(),
                       ds.kv_k_bias.data(), ds.kv_k_other.data(), r_iqk.data());
    cand->kvarn4_int_qk(&ds.kv_k_rec, 16, ds.gqa, ds.kv_q_i8.data(), ds.kv_q_scale.data(),
                        ds.kv_k_bias.data(), ds.kv_k_other.data(), c_iqk.data());
    check("kvarn4_int_qk", max_abs_diff(r_iqk.data(), c_iqk.data(), r_iqk.size()), 1e-4f);

    std::vector<float> r_Sg = ds.gdn_S0, c_Sg = ds.gdn_S0;
    std::vector<float> r_attn(ds.gdn_d), c_attn(ds.gdn_d);
    ref->gdn_state_update(ds.gdn_d, r_Sg.data(), r_attn.data(), ds.gdn_k.data(), ds.gdn_v.data(),
                          ds.gdn_q.data(), 0.92f, 0.35f, 0.088388f);
    cand->gdn_state_update(ds.gdn_d, c_Sg.data(), c_attn.data(), ds.gdn_k.data(), ds.gdn_v.data(),
                           ds.gdn_q.data(), 0.92f, 0.35f, 0.088388f);
    float gdn_err = std::max(max_abs_diff(r_attn.data(), c_attn.data(), r_attn.size()),
                             max_abs_diff(r_Sg.data(), c_Sg.data(), r_Sg.size()));
    check("gdn_state_upd", gdn_err, 1e-5f);

    return ok;
}

template <typename Fn>
static double bench_median_us(int iters, Fn && fn) {
    std::vector<double> samples;
    samples.reserve(7);
    for (int w = 0; w < 2; ++w) fn();
    for (int rep = 0; rep < 7; ++rep) {
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) fn();
        auto t1 = std::chrono::steady_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / (double) iters;
        samples.push_back(us);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static void bench_provider(const beehive_race_kernels_v1 * p, const race_dataset & ds) {
    std::vector<float> out(ds.nc_gemv);
    std::vector<float> fw_f(ds.n_fwht);
    std::vector<race_block_q8_0> fw_q(ds.n_fwht / RACE_QK8_0);
    std::vector<float> M(ds.gqa, -1e30f), S(ds.gqa, 0.0f), zp(ds.gqa, 0.0f);
    std::vector<float> acc((size_t) ds.gqa * RACE_KVARN_GROUP, 0.0f);
    std::vector<float> iqk((size_t) ds.gqa * 16);
    std::vector<float> Sg = ds.gdn_S0;
    std::vector<float> attn(ds.gdn_d);

    const double t_ptq = bench_median_us(200, [&]() {
        p->gemv_ptq1_0_c27x16(ds.n_gemv, out.data(), ds.w_ptq1_0.data(), ds.y_q8_0.data(), ds.c27_lut.data(), ds.nc_gemv);
    });
    const double t_pq2 = bench_median_us(200, [&]() {
        p->gemv_pq2_0_4x4(ds.n_gemv, out.data(), ds.w_pq2_0.data(), ds.y_q8_0.data(), ds.nc_gemv);
    });
    const double t_q4k = bench_median_us(200, [&]() {
        p->gemv_q4_k_4x4(ds.n_gemv, out.data(), ds.w_q4_k.data(), ds.y_q8_K.data(), ds.nc_gemv);
    });
    const double t_q6k = bench_median_us(200, [&]() {
        p->gemv_q6_k_4x4(ds.n_gemv, out.data(), ds.w_q6_k.data(), ds.y_q8_K.data(), ds.nc_gemv);
    });
    const double t_q80 = bench_median_us(200, [&]() {
        p->gemv_q8_0_4x4(ds.n_gemv, out.data(), ds.w_q8_0.data(), ds.y_q8_0.data(), ds.nc_gemv);
    });
    const double t_fwf = bench_median_us(500, [&]() {
        p->fwht_512_f32(ds.n_fwht, fw_f.data(), ds.fwht_src.data(), ds.fwht_signs.data());
    });
    const double t_fwq = bench_median_us(500, [&]() {
        p->fwht_512_q8_0(ds.n_fwht, fw_q.data(), ds.fwht_src.data(), ds.fwht_signs.data());
    });
    const double t_kvrb = bench_median_us(500, [&]() {
        p->kvarn4_rb_qk_pv(&ds.kv_k_rec, &ds.kv_v_rec, 0, ds.gqa,
                           ds.kv_Q_scaled.data(), ds.kv_k_bias.data(), ds.kv_k_other.data(),
                           ds.kv_v_scale.data(), ds.kv_v_zp.data(),
                           M.data(), S.data(), zp.data(), acc.data());
    });
    const double t_kviq = bench_median_us(500, [&]() {
        p->kvarn4_int_qk(&ds.kv_k_rec, 16, ds.gqa, ds.kv_q_i8.data(), ds.kv_q_scale.data(),
                         ds.kv_k_bias.data(), ds.kv_k_other.data(), iqk.data());
    });
    const double t_gdn = bench_median_us(500, [&]() {
        p->gdn_state_update(ds.gdn_d, Sg.data(), attn.data(), ds.gdn_k.data(), ds.gdn_v.data(),
                            ds.gdn_q.data(), 0.99f, 0.25f, 0.088388f);
    });

    std::printf(
        "  [BENCH] %-15s | ptq1=%7.2fus pq2=%7.2fus q4k=%7.2fus q6k=%7.2fus q80=%7.2fus | fwht_f=%6.2fus fwht_q8=%6.2fus | kv_rb=%6.2fus kv_iqk=%6.2fus | gdn=%6.2fus\n",
        p->provider_name, t_ptq, t_pq2, t_q4k, t_q6k, t_q80, t_fwf, t_fwq, t_kvrb, t_kviq, t_gdn);
}

int main(int argc, char ** argv) {
    bool run_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--test-only") == 0) run_bench = false;
    }

    const beehive_race_kernels_v1 * ref = beehive_race_get_kernels_ref();
    std::vector<const beehive_race_kernels_v1 *> providers;
#ifdef BEEHIVE_RACE_HAS_C99
    providers.push_back(beehive_race_get_kernels_c99());
#endif
#ifdef BEEHIVE_RACE_HAS_OPEN64
    providers.push_back(beehive_race_get_kernels_open64());
#endif
#ifdef BEEHIVE_RACE_HAS_CLANG
    providers.push_back(beehive_race_get_kernels_clang());
#endif
#ifdef BEEHIVE_RACE_HAS_GCC
    providers.push_back(beehive_race_get_kernels_gcc());
#endif

    race_dataset ds;
    init_dataset(ds);

    std::printf("BEEHIVE RW2 C-ABI Kernel Harness (ABI v%u) | rdtscp=%llu\n",
                ref->abi_version, (unsigned long long) race_rdtscp());
    bool all_ok = true;
    for (const auto * p : providers) {
        std::printf("\nProvider: %s (%s)\n", p->provider_name, p->compiler_info);
        if (p->abi_version != BEEHIVE_RACE_ABI_VERSION) {
            std::fprintf(stderr, "ABI version mismatch for %s\n", p->provider_name);
            return 2;
        }
        if (!verify_provider(ref, p, ds)) all_ok = false;
    }

    if (!all_ok) {
        std::fprintf(stderr, "PARITY FAILURE\n");
        return 1;
    }

    if (run_bench) {
        std::printf("\nBenchmark (1-thread microbench median us, N=%d NC=%d GQA=%d GDN_D=%d):\n",
                    ds.n_gemv, ds.nc_gemv, ds.gqa, ds.gdn_d);
        bench_provider(ref, ds);
        for (const auto * p : providers) {
            bench_provider(p, ds);
        }
    }
    return 0;
}
