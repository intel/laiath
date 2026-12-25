// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// cpu_expert.cpp -- host-CPU routed-expert math (10-20 WP-C1).
// Needs AVX2 + FMA + F16C + AVX-VNNI (checked in Rust: isa_ok()).
//
// Determinism (§C4): every per-row reduction here is independent of M and of how rows are split across workers.
// rows_int (M>1) and rows_int_m1 (M==1) use the same float operation sequence per row; the integer parts are exact.
#include "cpu_expert.h"

#include <immintrin.h>
#include <algorithm>
#include <cstring>
#include <vector>

#pragma clang fp contract(off)

namespace {

constexpr int QK = CPUEXP_QK;
constexpr int MAXM = CPUEXP_MAXM;
enum { T_Q4K = 12, T_Q5K = 13, T_Q6K = 14 };
constexpr int PF = 8;  // software prefetch distance (blocks), M==1 path

static inline float f16f(const uint8_t* p) { uint16_t h; memcpy(&h, p, 2); return _cvtsh_ss(h); }

// One matrix (one of gate/up/down) of one expert: plane pointers + block geometry. Block b = row*bpr + colblock.
//   Q4_K : pl = {d, dmin, sc, qs}          Q5_K : pl = {d, dmin, sc, qh, qs}          Q6_K : pl = {ql, qh, sc, d}
struct Mat { const uint8_t* pl[5]; int type; size_t nb; int bpr; int rows; };

struct Q4p { const uint8_t *d, *dmin, *sc, *qh, *qs; };
static inline Q4p kptr(const Mat& m, size_t b) {
    if (m.type == T_Q4K) return {m.pl[0] + 2 * b, m.pl[1] + 2 * b, m.pl[2] + 12 * b, nullptr, m.pl[3] + 128 * b};
    return {m.pl[0] + 2 * b, m.pl[1] + 2 * b, m.pl[2] + 12 * b, m.pl[3] + 32 * b, m.pl[4] + 128 * b};
}
struct Q6p { const uint8_t *ql, *qh, *sc, *d; };
static inline Q6p q6ptr(const Mat& m, size_t b) {
    return {m.pl[0] + 128 * b, m.pl[1] + 64 * b, m.pl[2] + 16 * b, m.pl[3] + 2 * b};
}

using Q8K = CpuQ8K;

struct alignas(32) UBlk {
    uint8_t q[QK];
    __m256i S[8];          // per 32-element sub-vector: int16 scale pattern for vpdpwssd
    __m128i m16;           // Q4/Q5: 8 mins (int16) ; Q6: scales 0..7 (int16)
    __m128i m16b;          // Q6: scales 8..15 (int16)
    float d, dmin;
    float sc[16];          // f32 path: Q4/5: d*sc[j] (8), Q6: d*sc[k] (16)
    float mn[8];           // Q4/5: dmin*m[j]
};

template <int TYPE, bool NEED_F>
static inline void unpack(const Mat& m, size_t b, UBlk& u) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    if (TYPE == T_Q4K || TYPE == T_Q5K) {
        Q4p p = kptr(m, b);
        u.d = f16f(p.d); u.dmin = f16f(p.dmin);
        uint32_t ut[4]; memcpy(ut, p.sc, 12);
        const uint32_t k1 = 0x3f3f3f3f, k2 = 0x0f0f0f0f, k3 = 0x03030303;
        ut[3] = ((ut[2] >> 4) & k2) | (((ut[1] >> 6) & k3) << 4);
        const uint32_t ua = ut[1] & k1;
        ut[1] = (ut[2] & k2) | (((ut[0] >> 6) & k3) << 4);
        ut[2] = ua; ut[0] &= k1;
        const uint8_t* sc8 = (const uint8_t*)ut;  // [0..7] scales, [8..15] mins
        for (int j = 0; j < 8; ++j) u.S[j] = _mm256_set1_epi16(sc8[j]);
        u.m16 = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(sc8 + 8)));
        if (NEED_F) for (int j = 0; j < 8; ++j) { u.sc[j] = u.d * sc8[j]; u.mn[j] = u.dmin * sc8[8 + j]; }
        __m256i hb = TYPE == T_Q5K ? _mm256_loadu_si256((const __m256i*)p.qh) : _mm256_setzero_si256();
        const __m256i one = _mm256_set1_epi8(1);
        for (int c = 0; c < 4; ++c) {
            __m256i v = _mm256_loadu_si256((const __m256i*)(p.qs + 32 * c));
            __m256i lo = _mm256_and_si256(v, m4);
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
            if (TYPE == T_Q5K) {
                lo = _mm256_or_si256(lo, _mm256_slli_epi16(_mm256_and_si256(hb, one), 4));
                hi = _mm256_or_si256(hi, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 1), one), 4));
                hb = _mm256_srli_epi16(hb, 2);
            }
            _mm256_store_si256((__m256i*)(u.q + 64 * c), lo);
            _mm256_store_si256((__m256i*)(u.q + 64 * c + 32), hi);
        }
    } else {
        Q6p p = q6ptr(m, b);
        u.d = f16f(p.d);
        const int8_t* sc = (const int8_t*)p.sc;
        const __m256i m3 = _mm256_set1_epi8(3);
        for (int n = 0; n < 2; ++n) {
            __m256i qh = _mm256_loadu_si256((const __m256i*)(p.qh + 32 * n));
            __m256i l0 = _mm256_loadu_si256((const __m256i*)(p.ql + 64 * n));
            __m256i l1 = _mm256_loadu_si256((const __m256i*)(p.ql + 64 * n + 32));
            __m256i u0 = _mm256_or_si256(_mm256_and_si256(l0, m4), _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4));
            __m256i u1 = _mm256_or_si256(_mm256_and_si256(l1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m3), 4));
            __m256i u2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m3), 4));
            __m256i u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m3), 4));
            _mm256_store_si256((__m256i*)(u.q + 128 * n + 0), u0);
            _mm256_store_si256((__m256i*)(u.q + 128 * n + 32), u1);
            _mm256_store_si256((__m256i*)(u.q + 128 * n + 64), u2);
            _mm256_store_si256((__m256i*)(u.q + 128 * n + 96), u3);
        }
        for (int s = 0; s < 8; ++s) u.S[s] = _mm256_set_m128i(_mm_set1_epi16(sc[2 * s + 1]), _mm_set1_epi16(sc[2 * s]));
        __m128i s16 = _mm_loadu_si128((const __m128i*)sc);
        u.m16 = _mm_cvtepi8_epi16(s16);
        u.m16b = _mm_cvtepi8_epi16(_mm_srli_si128(s16, 8));
        if (NEED_F) for (int k = 0; k < 16; ++k) u.sc[k] = u.d * sc[k];
    }
}

static inline float hsum256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s)); s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}
static inline float hsum128(__m128 s) {
    s = _mm_add_ps(s, _mm_movehl_ps(s, s)); s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// out[t*ldo + r] = W[r,:] . act_t for rows [r0,r1), M tokens, act = Q8K [M][bpr]. Generic-M int8 path.
template <int TYPE>
static void rows_int(const Mat& m, int r0, int r1, const Q8K* y, int M, float* out, int ldo) {
    UBlk u;
    __m256 accf[MAXM]; __m128 accm[MAXM];
    const int bpr = m.bpr;
    for (int r = r0; r < r1; ++r) {
        for (int t = 0; t < M; ++t) { accf[t] = _mm256_setzero_ps(); accm[t] = _mm_setzero_ps(); }
        for (int c = 0; c < bpr; ++c) {
            unpack<TYPE, false>(m, (size_t)r * bpr + c, u);
            for (int t = 0; t < M; ++t) {
                const Q8K& q = y[t * bpr + c];
                __m256i s = _mm256_setzero_si256();
#pragma GCC unroll 8
                for (int j = 0; j < 8; ++j) {
                    __m256i p = _mm256_maddubs_epi16(_mm256_load_si256((const __m256i*)(u.q + 32 * j)),
                                                     _mm256_load_si256((const __m256i*)(q.qs + 32 * j)));
                    s = _mm256_dpwssd_avx_epi32(s, p, u.S[j]);
                }
                const float yd = q.d;
                const float dd = yd * u.d;
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dd), _mm256_cvtepi32_ps(s), accf[t]);
                __m256i bs = _mm256_load_si256((const __m256i*)q.bsums);
                if (TYPE == T_Q6K) {
                    __m128i pr = _mm_add_epi32(_mm_madd_epi16(u.m16, _mm256_castsi256_si128(bs)),
                                               _mm_madd_epi16(u.m16b, _mm256_extracti128_si256(bs, 1)));
                    accm[t] = _mm_fmadd_ps(_mm_set1_ps(-32.f * dd), _mm_cvtepi32_ps(pr), accm[t]);
                } else {
                    __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(bs), _mm256_extracti128_si256(bs, 1));
                    __m128i pr = _mm_madd_epi16(u.m16, q8s);
                    accm[t] = _mm_fmadd_ps(_mm_set1_ps(-yd * u.dmin), _mm_cvtepi32_ps(pr), accm[t]);
                }
            }
        }
        for (int t = 0; t < M; ++t) out[(size_t)t * ldo + r] = hsum256(accf[t]) + hsum128(accm[t]);
    }
}

// M == 1 direct path (no unpacked temp): same float op sequence as rows_int, integer parts exact.
template <int TYPE>
static void rows_int_m1(const Mat& m, int r0, int r1, const Q8K* y, float* out) {
    const __m256i m4 = _mm256_set1_epi8(0x0F), one = _mm256_set1_epi8(1), m3 = _mm256_set1_epi8(3);
    alignas(32) static const uint8_t shuf_tab[8][32] = {
#define SH(j) {2*j,2*j+1,2*j,2*j+1,2*j,2*j+1,2*j,2*j+1,2*j,2*j+1,2*j,2*j+1,2*j,2*j+1,2*j,2*j+1, \
               2*j,2*j+1,2*j,2*j+1,2*j,2*j+1,2*j,2*j+1,2*j,2*j+1,2*j,2*j+1,2*j,2*j+1,2*j,2*j+1}
        SH(0), SH(1), SH(2), SH(3), SH(4), SH(5), SH(6), SH(7)
#undef SH
    };
    const int bpr = m.bpr;
    for (int r = r0; r < r1; ++r) {
        __m256 accf = _mm256_setzero_ps(); __m128 accm = _mm_setzero_ps();
        for (int c = 0; c < bpr; ++c) {
            const size_t b = (size_t)r * bpr + c;
            const Q8K& q = y[c];
            const size_t bp = b + PF;
            if (bp < m.nb) {
                if (TYPE == T_Q6K) {
                    Q6p pp = q6ptr(m, bp);
                    _mm_prefetch((const char*)pp.ql, _MM_HINT_T0); _mm_prefetch((const char*)pp.ql + 64, _MM_HINT_T0);
                    _mm_prefetch((const char*)pp.qh, _MM_HINT_T0); _mm_prefetch((const char*)pp.sc, _MM_HINT_T0);
                    _mm_prefetch((const char*)pp.d, _MM_HINT_T0);
                } else {
                    Q4p pp = kptr(m, bp);
                    _mm_prefetch((const char*)pp.qs, _MM_HINT_T0); _mm_prefetch((const char*)pp.qs + 64, _MM_HINT_T0);
                    _mm_prefetch((const char*)pp.sc, _MM_HINT_T0); _mm_prefetch((const char*)pp.d, _MM_HINT_T0);
                    _mm_prefetch((const char*)pp.dmin, _MM_HINT_T0);
                    if (TYPE == T_Q5K) _mm_prefetch((const char*)pp.qh, _MM_HINT_T0);
                }
            }
            __m256i s = _mm256_setzero_si256();
            float dd;
            __m256i bs = _mm256_load_si256((const __m256i*)q.bsums);
            if (TYPE == T_Q4K || TYPE == T_Q5K) {
                Q4p p = kptr(m, b);
                uint32_t ut[4]; memcpy(ut, p.sc, 12);
                const uint32_t k1 = 0x3f3f3f3f, k2 = 0x0f0f0f0f, k3 = 0x03030303;
                ut[3] = ((ut[2] >> 4) & k2) | (((ut[1] >> 6) & k3) << 4);
                const uint32_t ua = ut[1] & k1;
                ut[1] = (ut[2] & k2) | (((ut[0] >> 6) & k3) << 4);
                ut[2] = ua; ut[0] &= k1;
                const __m256i ms = _mm256_cvtepu8_epi16(_mm_set_epi32(ut[3], ut[2], ut[1], ut[0]));
                const __m128i sc128 = _mm256_castsi256_si128(ms);
                const __m256i scl = _mm256_set_m128i(sc128, sc128);
                __m256i hb = TYPE == T_Q5K ? _mm256_loadu_si256((const __m256i*)p.qh) : _mm256_setzero_si256();
#pragma GCC unroll 4
                for (int j = 0; j < 4; ++j) {
                    __m256i v = _mm256_loadu_si256((const __m256i*)(p.qs + 32 * j));
                    __m256i lo = _mm256_and_si256(v, m4), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
                    if (TYPE == T_Q5K) {
                        lo = _mm256_or_si256(lo, _mm256_slli_epi16(_mm256_and_si256(hb, one), 4));
                        hi = _mm256_or_si256(hi, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 1), one), 4));
                        hb = _mm256_srli_epi16(hb, 2);
                    }
                    __m256i pl = _mm256_maddubs_epi16(lo, _mm256_load_si256((const __m256i*)(q.qs + 64 * j)));
                    __m256i ph = _mm256_maddubs_epi16(hi, _mm256_load_si256((const __m256i*)(q.qs + 64 * j + 32)));
                    s = _mm256_dpwssd_avx_epi32(s, pl, _mm256_shuffle_epi8(scl, _mm256_load_si256((const __m256i*)shuf_tab[2 * j])));
                    s = _mm256_dpwssd_avx_epi32(s, ph, _mm256_shuffle_epi8(scl, _mm256_load_si256((const __m256i*)shuf_tab[2 * j + 1])));
                }
                dd = q.d * f16f(p.d);
                __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(bs), _mm256_extracti128_si256(bs, 1));
                __m128i pr = _mm_madd_epi16(_mm256_extracti128_si256(ms, 1), q8s);
                accm = _mm_fmadd_ps(_mm_set1_ps(-q.d * f16f(p.dmin)), _mm_cvtepi32_ps(pr), accm);
            } else {
                Q6p p = q6ptr(m, b);
                const __m128i sc8 = _mm_loadu_si128((const __m128i*)p.sc);
                const __m256i sc16 = _mm256_cvtepi8_epi16(sc8);
                for (int n = 0; n < 2; ++n) {
                    __m256i qh = _mm256_loadu_si256((const __m256i*)(p.qh + 32 * n));
                    __m256i l0 = _mm256_loadu_si256((const __m256i*)(p.ql + 64 * n));
                    __m256i l1 = _mm256_loadu_si256((const __m256i*)(p.ql + 64 * n + 32));
                    __m256i u[4];
                    u[0] = _mm256_or_si256(_mm256_and_si256(l0, m4), _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4));
                    u[1] = _mm256_or_si256(_mm256_and_si256(l1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m3), 4));
                    u[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m3), 4));
                    u[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m3), 4));
#pragma GCC unroll 4
                    for (int k = 0; k < 4; ++k) {
                        const int sv = 4 * n + k;
                        __m256i S = _mm256_set_m128i(_mm_set1_epi16(((const int8_t*)p.sc)[2 * sv + 1]), _mm_set1_epi16(((const int8_t*)p.sc)[2 * sv]));
                        __m256i pp = _mm256_maddubs_epi16(u[k], _mm256_load_si256((const __m256i*)(q.qs + 128 * n + 32 * k)));
                        s = _mm256_dpwssd_avx_epi32(s, pp, S);
                    }
                }
                dd = q.d * f16f(p.d);
                __m128i pr = _mm_add_epi32(_mm_madd_epi16(_mm256_castsi256_si128(sc16), _mm256_castsi256_si128(bs)),
                                           _mm_madd_epi16(_mm256_extracti128_si256(sc16, 1), _mm256_extracti128_si256(bs, 1)));
                accm = _mm_fmadd_ps(_mm_set1_ps(-32.f * dd), _mm_cvtepi32_ps(pr), accm);
            }
            accf = _mm256_fmadd_ps(_mm256_set1_ps(dd), _mm256_cvtepi32_ps(s), accf);
        }
        out[r] = hsum256(accf) + hsum128(accm);
    }
}

template <int TYPE>
static void rows_f32(const Mat& m, int r0, int r1, const float* x, int M, float* out, int ldo) {
    UBlk u;
    alignas(32) float W[QK];
    __m256 accf[MAXM];
    const int bpr = m.bpr, ncols = bpr * QK;
    for (int r = r0; r < r1; ++r) {
        for (int t = 0; t < M; ++t) accf[t] = _mm256_setzero_ps();
        for (int c = 0; c < bpr; ++c) {
            unpack<TYPE, true>(m, (size_t)r * bpr + c, u);
            if (TYPE == T_Q6K) {
                const __m256 off = _mm256_set1_ps(32.f);
                for (int k = 0; k < 16; ++k) {
                    __m256 s = _mm256_set1_ps(u.sc[k]);
                    for (int h = 0; h < 2; ++h) {
                        __m256 v = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(u.q + 16 * k + 8 * h))));
                        _mm256_store_ps(W + 16 * k + 8 * h, _mm256_mul_ps(s, _mm256_sub_ps(v, off)));
                    }
                }
            } else {
                for (int j = 0; j < 8; ++j) {
                    __m256 s = _mm256_set1_ps(u.sc[j]), mn = _mm256_set1_ps(u.mn[j]);
                    for (int h = 0; h < 4; ++h) {
                        __m256 v = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(u.q + 32 * j + 8 * h))));
                        _mm256_store_ps(W + 32 * j + 8 * h, _mm256_fmsub_ps(s, v, mn));
                    }
                }
            }
            for (int t = 0; t < M; ++t) {
                const float* xx = x + (size_t)t * ncols + c * QK;
                __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
                for (int i = 0; i < QK; i += 32) {
                    a0 = _mm256_fmadd_ps(_mm256_load_ps(W + i), _mm256_loadu_ps(xx + i), a0);
                    a1 = _mm256_fmadd_ps(_mm256_load_ps(W + i + 8), _mm256_loadu_ps(xx + i + 8), a1);
                    a2 = _mm256_fmadd_ps(_mm256_load_ps(W + i + 16), _mm256_loadu_ps(xx + i + 16), a2);
                    a3 = _mm256_fmadd_ps(_mm256_load_ps(W + i + 24), _mm256_loadu_ps(xx + i + 24), a3);
                }
                accf[t] = _mm256_add_ps(accf[t], _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
            }
        }
        for (int t = 0; t < M; ++t) out[(size_t)t * ldo + r] = hsum256(accf[t]);
    }
}

// fast vector exp (Cephes-style range reduction + degree-5 polynomial; rel err ~1e-7)
static inline __m256 exp256(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.f)), _mm256_set1_ps(88.f));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 y = _mm256_set1_ps(1.9875691500E-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, _mm256_set1_ps(1.f)));
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}

// Dispatch one matrix on type / numerics / M.
static void mat_rows(const Mat& m, uint32_t numerics, int r0, int r1, const void* act, int M, float* out, int ldo) {
    if (numerics == CPUEXP_NUM_F32) {
        const float* x = (const float*)act;
        if (m.type == T_Q4K) rows_f32<T_Q4K>(m, r0, r1, x, M, out, ldo);
        else if (m.type == T_Q5K) rows_f32<T_Q5K>(m, r0, r1, x, M, out, ldo);
        else rows_f32<T_Q6K>(m, r0, r1, x, M, out, ldo);
        return;
    }
    const Q8K* y = (const Q8K*)act;
    if (M == 1) {
        if (m.type == T_Q4K) rows_int_m1<T_Q4K>(m, r0, r1, y, out);
        else if (m.type == T_Q5K) rows_int_m1<T_Q5K>(m, r0, r1, y, out);
        else rows_int_m1<T_Q6K>(m, r0, r1, y, out);
    } else {
        if (m.type == T_Q4K) rows_int<T_Q4K>(m, r0, r1, y, M, out, ldo);
        else if (m.type == T_Q5K) rows_int<T_Q5K>(m, r0, r1, y, M, out, ldo);
        else rows_int<T_Q6K>(m, r0, r1, y, M, out, ldo);
    }
}

static Mat gateup_mat(const uint64_t* pl4, int hidden, int ff) {
    const int bpr = hidden / QK;
    Mat m{};
    for (int i = 0; i < 4; ++i) m.pl[i] = (const uint8_t*)(uintptr_t)pl4[i];
    m.type = T_Q4K; m.bpr = bpr; m.rows = ff; m.nb = (size_t)ff * bpr;
    return m;
}
static Mat down_mat(const uint64_t* pl, uint32_t dt, int hidden, int ff) {
    const int bpr = ff / QK;
    Mat m{};
    const int np = dt == CPUEXP_DT_Q5K ? 5 : 4;
    for (int i = 0; i < np; ++i) m.pl[i] = (const uint8_t*)(uintptr_t)pl[8 + i];
    m.type = (int)dt; m.bpr = bpr; m.rows = hidden; m.nb = (size_t)hidden * bpr;
    return m;
}

}  // namespace

void cpuexp_quant_q8k(const float* x, CpuQ8K* y, int nblk) {
    const __m256 signbit = _mm256_set1_ps(-0.0f);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int b = 0; b < nblk; ++b) {
        const float* xb = x + b * QK;
        __m256 mx = _mm256_setzero_ps();
        for (int i = 0; i < QK; i += 8) mx = _mm256_max_ps(mx, _mm256_andnot_ps(signbit, _mm256_loadu_ps(xb + i)));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4)); m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        float amax = _mm_cvtss_f32(m4);
        float d = amax / 127.f, id = amax > 0 ? 127.f / amax : 0.f;
        y[b].d = d;
        const __m256 vid = _mm256_set1_ps(id);
        for (int i = 0; i < QK; i += 32) {
            __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + i), vid));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + i + 8), vid));
            __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + i + 16), vid));
            __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + i + 24), vid));
            i0 = _mm256_packs_epi32(i0, i1); i2 = _mm256_packs_epi32(i2, i3);
            i0 = _mm256_packs_epi16(i0, i2); i0 = _mm256_permutevar8x32_epi32(i0, perm);
            _mm256_store_si256((__m256i*)(y[b].qs + i), i0);
            __m256i lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(i0));
            __m256i hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(i0, 1));
            __m256i s = _mm256_madd_epi16(_mm256_hadd_epi16(lo, hi), _mm256_set1_epi16(1));
            alignas(32) int32_t t[8]; _mm256_store_si256((__m256i*)t, s);
            y[b].bsums[i / 16 + 0] = (int16_t)(t[0] + t[1] + t[4] + t[5]);
            y[b].bsums[i / 16 + 1] = (int16_t)(t[2] + t[3] + t[6] + t[7]);
        }
    }
}

void cpuexp_gateup_rows(const uint64_t* planes, uint32_t numerics, int hidden, int ff, int r0, int r1,
                        const void* act, int M, float* g_out, float* u_out) {
    mat_rows(gateup_mat(planes, hidden, ff), numerics, r0, r1, act, M, g_out, ff);
    mat_rows(gateup_mat(planes + 4, hidden, ff), numerics, r0, r1, act, M, u_out, ff);
}

void cpuexp_swiglu(const float* g, const float* u, float* h, int n) {
    for (int i = 0; i < n; i += 8) {
        __m256 G = _mm256_loadu_ps(g + i), U = _mm256_loadu_ps(u + i);
        __m256 e = exp256(_mm256_sub_ps(_mm256_setzero_ps(), G));
        _mm256_storeu_ps(h + i, _mm256_div_ps(_mm256_mul_ps(G, U), _mm256_add_ps(_mm256_set1_ps(1.f), e)));
    }
}

void cpuexp_down_rows(const uint64_t* planes, uint32_t down_dtype, uint32_t numerics, int hidden, int ff, int r0, int r1,
                      const void* act, int M, float* out, int ldo) {
    mat_rows(down_mat(planes, down_dtype, hidden, ff), numerics, r0, r1, act, M, out, ldo);
}

void cpuexp_accum(float* y, const float* z, float weight, int n) {
    const __m256 w = _mm256_set1_ps(weight);
    for (int i = 0; i < n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(w, _mm256_loadu_ps(z + i), _mm256_loadu_ps(y + i)));  // explicit FMA: clang contracts mul+add intrinsics despite the pragma, so make it the contract
}

void cpuexp_flush_lines_nosfence(const void* p, size_t bytes) {
    if (!p || bytes == 0) return;
    const uintptr_t start = reinterpret_cast<uintptr_t>(p) & ~uintptr_t(63);
    const uintptr_t end = reinterpret_cast<uintptr_t>(p) + bytes;
    for (uintptr_t addr = start; addr < end; addr += 64) {
        _mm_clflush(reinterpret_cast<const void*>(addr));
    }
}

void cpuexp_flush_lines(const void* p, size_t bytes) {
    if (!p || bytes == 0) return;
    cpuexp_flush_lines_nosfence(p, bytes);
    _mm_sfence();
}

extern "C" int laiath_cpu_expert_eval(const CpuExpDescHdr* desc, float* y) {
    if (!desc || !y) return -1;
    const int hidden = (int)desc->hidden, ff = (int)desc->ff, M_tok = (int)desc->seq_len;
    const uint32_t num = desc->numerics, dt = desc->down_dtype;
    if (hidden <= 0 || ff <= 0 || hidden % QK || ff % QK || M_tok < 0) return -2;
    if (dt != CPUEXP_DT_Q5K && dt != CPUEXP_DT_Q6K) return -3;
    if (desc->n_slots > desc->cap_slots) return -4;
    const CpuExpSlot* slots = cpuexp_slots(desc);
    const float* x = cpuexp_x(desc);
    const int n = (int)desc->n_slots, nbh = hidden / QK, nbf = ff / QK;
    for (int i = 0; i < n; ++i) if ((int)slots[i].tok >= M_tok) return -5;

    std::vector<float> z((size_t)n * hidden);   // per-slot down output, weight not applied
    std::vector<char> done(n, 0);
    for (int i0 = 0; i0 < n; ++i0) {
        if (done[i0]) continue;
        std::vector<int> grp;                   // slots of this expert, chunked by MAXM
        for (int i = i0; i < n; ++i)
            if (!done[i] && slots[i].expert == slots[i0].expert) { grp.push_back(i); done[i] = 1; }
        for (size_t c0 = 0; c0 < grp.size(); c0 += MAXM) {
            const int M = (int)std::min<size_t>(MAXM, grp.size() - c0);
            const uint64_t* pl = slots[grp[c0]].planes;
            std::vector<float> g((size_t)M * ff), u((size_t)M * ff), h((size_t)M * ff);
            std::vector<Q8K> qa, qh;
            std::vector<float> xa;
            const void* actx; const void* acth;
            if (num == CPUEXP_NUM_F32) {
                xa.resize((size_t)M * hidden);
                for (int k = 0; k < M; ++k)
                    memcpy(&xa[(size_t)k * hidden], x + (size_t)slots[grp[c0 + k]].tok * hidden, sizeof(float) * hidden);
                actx = xa.data(); acth = h.data();
            } else {
                qa.resize((size_t)M * nbh); qh.resize((size_t)M * nbf);
                for (int k = 0; k < M; ++k)
                    cpuexp_quant_q8k(x + (size_t)slots[grp[c0 + k]].tok * hidden, &qa[(size_t)k * nbh], nbh);
                actx = qa.data(); acth = qh.data();
            }
            cpuexp_gateup_rows(pl, num, hidden, ff, 0, ff, actx, M, g.data(), u.data());
            cpuexp_swiglu(g.data(), u.data(), h.data(), M * ff);
            if (num != CPUEXP_NUM_F32)
                for (int k = 0; k < M; ++k) cpuexp_quant_q8k(&h[(size_t)k * ff], &qh[(size_t)k * nbf], nbf);
            std::vector<float> zo((size_t)M * hidden);
            cpuexp_down_rows(pl, dt, num, hidden, ff, 0, hidden, acth, M, zo.data(), hidden);
            for (int k = 0; k < M; ++k)
                memcpy(&z[(size_t)grp[c0 + k] * hidden], &zo[(size_t)k * hidden], sizeof(float) * hidden);
        }
    }
    // §C4: y[t] = sum over the token's slots in ascending j of weight_j * z_j.
    std::vector<int> order(n);
    for (int i = 0; i < n; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return slots[a].j < slots[b].j; });
    std::fill(y, y + (size_t)M_tok * hidden, 0.f);
    for (int i : order) cpuexp_accum(y + (size_t)slots[i].tok * hidden, &z[(size_t)i * hidden], slots[i].weight, hidden);
    return 0;
}

extern "C" void laiath_cpu_expert_layout(uint64_t* out8) {
    out8[0] = sizeof(CpuExpDescHdr);
    out8[1] = sizeof(CpuExpSlot);
    out8[2] = offsetof(CpuExpSlot, weight);
    out8[3] = offsetof(CpuExpSlot, planes);
    out8[4] = sizeof(CpuExpResult);
    out8[5] = sizeof(CpuQ8K);
    out8[6] = CPUEXP_NPLANES;
    out8[7] = CPUEXP_MAXM;
}
