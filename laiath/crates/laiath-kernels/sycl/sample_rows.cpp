// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ============================================================================
// sample_rows.cpp -- full-vocabulary temperature / top-k / top-p draw of m
// logits rows on the device (laiath_sample_rows).
//
// Computes, for each row, the token the host sampler
// (laiath-sampling `sample_row` -> `sample_top_p_with_rand`) returns for the
// same edited row and the same uniform r: the row ordered by probability
// descending (ties by lower id), cut to the top_k best, then to the smallest
// prefix whose probability reaches top_p, renormalised, and the first token
// whose running total exceeds r. No candidate restriction: every token of the
// row takes part in every step.
//
// The order is never materialised. Each selection ("the first position of the
// order whose running total crosses T") is a most-significant-digit radix select
// over the 32-bit key u = ~bits(e), e = exp(x * inv_t - max) in [0, 1] (ascending
// u = descending probability; equal u ordered by id), in 3 passes of 11 / 11 /
// 10 bits, then a rank-by-id among the entries of the selected key.
//
// Mass is exact integer fixed point: q = floor(e * 2^qs), qs = 63 - ceil(log2 n)
// capped at 44, so a row sum never overflows u64 and every sum is exact and
// independent of order. That makes the histograms (SLM u32 atomics on 19-bit
// parts, then global u64 atomics) deterministic with any work split, so each row is spread over
// S = ceil(n / 8192) work-groups. A token whose e is below 2^-qs (relative to
// the row's best token) has q = 0 and is never drawn; its probability is below
// n * 2^-qs = 1.4e-8 of the mass at n = 248320, under the f32 rounding of the
// host sampler's own running total.
//
// Each pass kernel: every work-group adds the members of the current prefix in
// its slice to a 2048-bin SLM histogram (mass; count for top-k), flushes the non-zero
// bins to the row's global histogram, and the last work-group of the row to
// arrive (device-scope acq_rel counter) scans the 2048 bins, picks the first bin
// at which the running total crosses T (strict > for the draw, >= for top-p and
// top-k; only bins with a non-zero value), else the last non-zero bin, and
// writes the row state. The tie kernel counts the entries with the selected
// key per slice; its last work-group finds the wanted rank across slices.
//
// Launches: 1 (copy + edits + slice max) + 4 per selection (top-k if 0 < top_k
// < n, top-p if top_p < 1, the draw). All on the in-order queue, no host sync.
//
// Ownership: element j of slice s is read and written only by lane
// (j - s * SL) % WG of work-group (row, s) in the copy / edit stage, so the
// edited copy in `work` needs no barrier there; later kernels read it after the
// kernel boundary.
//
// Differences from the host sampler (all within the f32 rounding of the host's
// own sums): the host sums f32 probabilities sequentially in sorted order, this
// kernel sums exact fixed-point masses; device exp may differ from the host exp
// by a few ulp; equal probabilities at the top-k boundary are taken by lower id
// (the host takes an unspecified subset). A row whose every logit is -inf (or
// NaN) returns token 0.
// ============================================================================

#include <sycl/sycl.hpp>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <limits>
#include "ffi.h"

extern sycl::queue& get_queue();

namespace laiath_sample_rows_k {

constexpr int WG = 256;                 // lanes per work-group
constexpr int SL = 8192;                // elements per slice (one work-group)
constexpr int NB = 2048;                // histogram bins (11-bit digit)
constexpr int BPL = NB / WG;            // bins per lane in the pick
constexpr int NPASS = 3;  // digits: bits 31..21, 20..10, 9..0

// Per-row state, written by the last work-group of a kernel, read by the next kernels.
struct RowState {
    uint64_t base;    // mass (or count) of the members before the current prefix
    uint64_t T;       // threshold of the current selection
    uint32_t pfx;     // key prefix chosen so far
    uint32_t lu;      // limit of the members: (u, id) <= (lu, lid)
    uint32_t lid;
    uint32_t nt;      // unused
    uint32_t ok;      // 0: the row has no member with a non-zero value
    uint32_t arrive;  // work-groups of the row done with the current kernel
    uint32_t pad[6];
};
static_assert(sizeof(RowState) == 64, "RowState layout");

struct Layout {
    size_t stride;    // bytes per row
    size_t o_hq, o_hc, o_st, o_max, o_cnt;
};

inline Layout layout(int n) {
    const int s = (n + SL - 1) / SL;
    Layout l{};
    l.o_hq = 0;
    l.o_hc = l.o_hq + sizeof(uint64_t) * NB;
    l.o_st = l.o_hc + sizeof(uint32_t) * NB;
    l.o_max = l.o_st + sizeof(RowState);
    l.o_cnt = l.o_max + sizeof(float) * s;
    l.stride = (l.o_cnt + sizeof(uint32_t) * s + 63) / 64 * 64;
    return l;
}

inline int mass_shift(int n) {
    int lg = 0;
    while ((1ll << lg) < static_cast<long long>(n)) ++lg;
    const int qs = 63 - lg;
    return qs < 44 ? qs : 44;
}

inline bool in_lim(uint32_t u, uint32_t id, uint32_t lu, uint32_t lid) {
    return u < lu || (u == lu && id <= lid);
}

// floor(v * f / 2^24) for a 24-bit fraction f, without overflow for v < 2^64.
inline uint64_t mulfrac(uint64_t v, uint32_t f) {
    const uint64_t hi = (v >> 32) * f;            // < 2^56
    const uint64_t lo = (v & 0xffffffffull) * f;  // < 2^56
    return (hi << 8) + (lo >> 24);
}

template <typename T>
using dev_ref = sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>;
template <typename T>
using slm_ref = sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>;

class k_prep;
class k_pass;
class k_tie;

// Selection kinds.
enum : int { SEL_TOPK = 0, SEL_TOPP = 1, SEL_DRAW = 2 };

}  // namespace laiath_sample_rows_k

extern "C" LAIATH_API
size_t laiath_sample_rows_scratch_bytes(int n, int m)
{
    if (n <= 0 || m <= 0) return 0;
    return laiath_sample_rows_k::layout(n).stride * static_cast<size_t>(m);
}

extern "C" LAIATH_API
int laiath_sample_rows(
    const float* logits, float* work, int n, int m,
    const uint32_t* params, float inv_t, float top_p, int top_k,
    uint32_t* out, void* scratch)
{
    using namespace laiath_sample_rows_k;
    try {
        if (m <= 0) return 0;
        if (n <= 0) return -4;
        auto& q = get_queue();
        const int nn = n;
        const int mm = m;
        const int S = (n + SL - 1) / SL;
        const Layout L = layout(n);
        const float invt = inv_t;
        const int qs = mass_shift(n);
        const float qscale = std::ldexp(1.0f, qs);
        uint8_t* scr = static_cast<uint8_t*>(scratch);
        // top_p as a 24-bit fraction (the uniforms are 24-bit already).
        const bool use_topp = top_p < 1.0f;
        const uint32_t topp_f = use_topp ? static_cast<uint32_t>(std::fmax(top_p, 0.0f) * 16777216.0f) : 0u;
        const uint32_t topk = (top_k > 0 && top_k < n) ? static_cast<uint32_t>(top_k) : 0u;
        const sycl::nd_range<1> grid(static_cast<size_t>(mm) * S * WG, WG);

        // ---- copy + edits + slice max; row state and histogram reset ----
        LAIATH_COUNT_SUBMIT();
        q.submit([&](sycl::handler& h) {
            h.parallel_for<k_prep>(grid, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int grp = static_cast<int>(it.get_group(0));
                const int row = grp / S, s = grp % S;
                const int tid = static_cast<int>(it.get_local_id(0));
                const float INF = std::numeric_limits<float>::infinity();
                uint8_t* rs = scr + L.stride * row;
                const float* src = logits + static_cast<size_t>(row) * nn;
                float* w = work + static_cast<size_t>(row) * nn;
                const int j0 = s * SL;
                const int j1 = sycl::min(nn, j0 + SL);
                // work == logits: no row has edits (the caller's contract), the rows are read in place.
                if (w != src) {
                    for (int j = j0 + tid; j < j1; j += WG) w[j] = src[j];
                }
                const uint32_t* off = params + mm;
                const uint32_t ne = off[mm];
                const uint32_t* eids = off + mm + 1;
                const uint32_t* esub = eids + ne;
                for (uint32_t k = off[row]; k < off[row + 1]; ++k) {
                    const uint32_t id = eids[k];
                    if (id >= static_cast<uint32_t>(j0) && id < static_cast<uint32_t>(j1) &&
                        static_cast<int>((id - j0) % WG) == tid) {
                        const float sub = sycl::bit_cast<float>(esub[k]);
                        w[id] = (sub == INF) ? -INF : w[id] - sub;
                    }
                }
                float lmax = -INF;
                for (int j = j0 + tid; j < j1; j += WG) {
                    const float v = w[j] * invt;
                    lmax = (v > lmax) ? v : lmax;
                }
                lmax = sycl::reduce_over_group(it.get_group(), lmax, sycl::maximum<float>());
                if (tid == 0) reinterpret_cast<float*>(rs + L.o_max)[s] = lmax;
                // Histogram reset: work-group s clears its share of the row's bins.
                uint64_t* hq = reinterpret_cast<uint64_t*>(rs + L.o_hq);
                uint32_t* hc = reinterpret_cast<uint32_t*>(rs + L.o_hc);
                for (int b = s * WG + tid; b < NB; b += S * WG) { hq[b] = 0; hc[b] = 0; }
                if (s == 0 && tid == 0) {
                    RowState* st = reinterpret_cast<RowState*>(rs + L.o_st);
                    st->base = 0; st->T = 0; st->pfx = 0; st->lu = ~0u; st->lid = ~0u;
                    st->nt = 0; st->ok = 1; st->arrive = 0;
                }
            });
        });

        // Row max from the slice maxes, the mass and key of element j.
        auto selection = [&](int kind) {
            for (int d = 0; d < NPASS; ++d) {
                const int shift = d == 0 ? 21 : (d == 1 ? 10 : 0);
                const uint32_t dmask = d == 2 ? 1023u : 2047u;
                const uint32_t hi = d == 0 ? 0u : (~0u << (d == 1 ? 21 : 10));
                LAIATH_COUNT_SUBMIT();
                q.submit([&](sycl::handler& h) {
                    // Count mode: s_c = counts. Mass mode: q = s_c + (s_q1 << 19) + (s_q2 << 38); each part of
                    // one element is < 2^19, so a slice's sum (<= 2^13 elements) stays below 2^32 (SLM u64 atomics
                    // are emulated and serialise under contention, u32 ones are native).
                    sycl::local_accessor<uint32_t, 1> s_c(NB, h);
                    sycl::local_accessor<uint32_t, 1> s_q1(NB, h);
                    sycl::local_accessor<uint32_t, 1> s_q2(NB, h);
                    sycl::local_accessor<uint64_t, 1> s_misc(4, h);
                    h.parallel_for<k_pass>(grid, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                        const auto g = it.get_group();
                        const int grp = static_cast<int>(it.get_group(0));
                        const int row = grp / S, s = grp % S;
                        const int tid = static_cast<int>(it.get_local_id(0));
                        uint8_t* rs = scr + L.stride * row;
                        RowState* st = reinterpret_cast<RowState*>(rs + L.o_st);
                        if (st->ok == 0u) return;  // row-uniform
                        const bool count = kind == SEL_TOPK;
                        const uint32_t pfx = st->pfx;
                        const uint32_t lu = st->lu, lid = st->lid;
                        float mx = -std::numeric_limits<float>::infinity();
                        const float* smax = reinterpret_cast<const float*>(rs + L.o_max);
                        for (int k = tid; k < S; k += WG) mx = sycl::fmax(mx, smax[k]);
                        mx = sycl::reduce_over_group(g, mx, sycl::maximum<float>());
                        for (int b = tid; b < NB; b += WG) { s_c[b] = 0; s_q1[b] = 0; s_q2[b] = 0; }
                        sycl::group_barrier(g);
                        const float* w = work + static_cast<size_t>(row) * nn;
                        const int j0 = s * SL;
                        const int j1 = sycl::min(nn, j0 + SL);
                        for (int j = j0 + tid; j < j1; j += WG) {
                            float e = sycl::exp(w[j] * invt - mx);
                            e = (e > 0.0f) ? e : 0.0f;
                            const uint32_t u = ~sycl::bit_cast<uint32_t>(e);
                            if ((u & hi) == pfx && in_lim(u, static_cast<uint32_t>(j), lu, lid)) {
                                const uint32_t dg = (u >> shift) & dmask;
                                if (count) {
                                    slm_ref<uint32_t>(s_c[dg]).fetch_add(1u);
                                } else {
                                    const uint64_t qv = static_cast<uint64_t>(e * qscale);
                                    const uint32_t p0 = static_cast<uint32_t>(qv) & 0x7ffffu;
                                    const uint32_t p1 = static_cast<uint32_t>(qv >> 19) & 0x7ffffu;
                                    const uint32_t p2 = static_cast<uint32_t>(qv >> 38);
                                    if (p0 != 0u) slm_ref<uint32_t>(s_c[dg]).fetch_add(p0);
                                    if (p1 != 0u) slm_ref<uint32_t>(s_q1[dg]).fetch_add(p1);
                                    if (p2 != 0u) slm_ref<uint32_t>(s_q2[dg]).fetch_add(p2);
                                }
                            }
                        }
                        sycl::group_barrier(g);
                        uint64_t* hq = reinterpret_cast<uint64_t*>(rs + L.o_hq);
                        uint32_t* hc = reinterpret_cast<uint32_t*>(rs + L.o_hc);
                        for (int b = tid; b < NB; b += WG) {
                            if (count) {
                                if (s_c[b] != 0u) dev_ref<uint32_t>(hc[b]).fetch_add(s_c[b]);
                            } else {
                                const uint64_t qb = static_cast<uint64_t>(s_c[b]) + (static_cast<uint64_t>(s_q1[b]) << 19) +
                                                    (static_cast<uint64_t>(s_q2[b]) << 38);
                                if (qb != 0u) dev_ref<uint64_t>(hq[b]).fetch_add(qb);
                            }
                        }
                        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
                        sycl::group_barrier(g);
                        if (tid == 0) {
                            const uint32_t old = sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel,
                                sycl::memory_scope::device, sycl::access::address_space::global_space>(st->arrive)
                                .fetch_add(1u);
                            s_misc[0] = (old == static_cast<uint32_t>(S - 1)) ? 1u : 0u;
                        }
                        sycl::group_barrier(g);
                        if (s_misc[0] == 0u) return;  // work-group uniform
                        sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);

                        // ---- last work-group of the row: pick the bin ----
                        uint64_t v[BPL];
                        uint64_t lane_sum = 0;
                        const int b0 = tid * BPL;
#pragma unroll
                        for (int i = 0; i < BPL; ++i) {
                            v[i] = count ? static_cast<uint64_t>(dev_ref<uint32_t>(hc[b0 + i]).load())
                                         : dev_ref<uint64_t>(hq[b0 + i]).load();
                            lane_sum += v[i];
                        }
                        const uint64_t ex = sycl::exclusive_scan_over_group(g, lane_sum, sycl::plus<uint64_t>());
                        const uint64_t base = st->base;
                        uint64_t T = st->T;
                        if (d == 0) {
                            if (kind == SEL_TOPK) {
                                T = topk;
                            } else if (kind == SEL_TOPP) {
                                T = mulfrac(sycl::reduce_over_group(g, lane_sum, sycl::plus<uint64_t>()), topp_f);
                            } else if (!use_topp) {
                                // r has 24 fraction bits: r * 2^24 is exact.
                                const uint32_t rf = static_cast<uint32_t>(sycl::bit_cast<float>(params[row]) * 16777216.0f);
                                T = mulfrac(sycl::reduce_over_group(g, lane_sum, sycl::plus<uint64_t>()), rf);
                            }
                        }
                        const bool strict = kind == SEL_DRAW;
                        int first = NB, last = -1;
                        uint64_t cum = base + ex;
#pragma unroll
                        for (int i = 0; i < BPL; ++i) {
                            if (v[i] != 0) {
                                const uint64_t c2 = cum + v[i];
                                if (first == NB && (strict ? (c2 > T) : (c2 >= T))) first = b0 + i;
                                last = b0 + i;
                                cum = c2;
                            }
                        }
                        int pick = sycl::reduce_over_group(g, first, sycl::minimum<int>());
                        if (pick == NB) pick = sycl::reduce_over_group(g, last, sycl::maximum<int>());
                        if (pick >= b0 && pick < b0 + BPL) {
                            uint64_t before = base + ex;
                            for (int i = 0; i < BPL; ++i) {
                                if (b0 + i == pick) break;
                                before += v[i];
                            }
                            s_misc[1] = before;
                        }
                        sycl::group_barrier(g);
                        // Clear the bins for the next pass (read above; this work-group is the row's last).
#pragma unroll
                        for (int i = 0; i < BPL; ++i) { hc[b0 + i] = 0; hq[b0 + i] = 0; }
                        if (tid == 0) {
                            if (pick < 0) {
                                st->ok = 0;
                            } else {
                                st->base = s_misc[1];
                                st->T = T;
                                st->pfx = pfx | (static_cast<uint32_t>(pick) << shift);
                            }
                            st->arrive = 0;
                        }
                    });
                });
            }

            // ---- tie rank: the want-th smallest id with the selected key ----
            LAIATH_COUNT_SUBMIT();
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<uint32_t, 1> s_misc(4, h);
                h.parallel_for<k_tie>(grid, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    const auto g = it.get_group();
                    const int grp = static_cast<int>(it.get_group(0));
                    const int row = grp / S, s = grp % S;
                    const int tid = static_cast<int>(it.get_local_id(0));
                    uint8_t* rs = scr + L.stride * row;
                    RowState* st = reinterpret_cast<RowState*>(rs + L.o_st);
                    const float* w = work + static_cast<size_t>(row) * nn;
                    if (st->ok == 0u) {
                        if (kind == SEL_DRAW && s == 0 && tid == 0) {
                            out[2 * row] = 0u;
                            out[2 * row + 1] = sycl::bit_cast<uint32_t>(w[0]);
                        }
                        return;
                    }
                    const uint32_t key = st->pfx;
                    const uint32_t lu = st->lu, lid = st->lid;
                    float mx = -std::numeric_limits<float>::infinity();
                    const float* smax = reinterpret_cast<const float*>(rs + L.o_max);
                    for (int k = tid; k < S; k += WG) mx = sycl::fmax(mx, smax[k]);
                    mx = sycl::reduce_over_group(g, mx, sycl::maximum<float>());
                    auto is_tie = [&](int j) {
                        float e = sycl::exp(w[j] * invt - mx);
                        e = (e > 0.0f) ? e : 0.0f;
                        const uint32_t u = ~sycl::bit_cast<uint32_t>(e);
                        return u == key && in_lim(u, static_cast<uint32_t>(j), lu, lid);
                    };
                    const int j0 = s * SL;
                    const int j1 = sycl::min(nn, j0 + SL);
                    uint32_t cnt = 0;
                    for (int j = j0 + tid; j < j1; j += WG) cnt += is_tie(j) ? 1u : 0u;
                    cnt = sycl::reduce_over_group(g, cnt, sycl::plus<uint32_t>());
                    uint32_t* scnt = reinterpret_cast<uint32_t*>(rs + L.o_cnt);
                    if (tid == 0) dev_ref<uint32_t>(scnt[s]).store(cnt);
                    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
                    sycl::group_barrier(g);
                    if (tid == 0) {
                        const uint32_t old = sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel,
                            sycl::memory_scope::device, sycl::access::address_space::global_space>(st->arrive)
                            .fetch_add(1u);
                        s_misc[0] = (old == static_cast<uint32_t>(S - 1)) ? 1u : 0u;
                    }
                    sycl::group_barrier(g);
                    if (s_misc[0] == 0u) return;
                    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);

                    // ---- last work-group: rank within the key, then the slice and the id ----
                    const uint64_t base = st->base;
                    const uint64_t T = st->T;
                    const float ek = sycl::bit_cast<float>(~key);
                    const uint64_t qk = static_cast<uint64_t>(ek * qscale);
                    uint64_t want;
                    if (kind == SEL_TOPK) {
                        want = (T > base) ? T - base - 1 : 0;
                    } else if (T <= base || qk == 0) {
                        want = 0;
                    } else if (kind == SEL_DRAW) {
                        want = (T - base) / qk;                   // first i with base + (i + 1) q > T
                    } else {
                        want = (T - base + qk - 1) / qk - 1;      // first i with base + (i + 1) q >= T
                    }
                    // The slice holding the want-th tie (slices are id ranges in order); past the last tie (a
                    // fallback pick) the last tie.
                    if (tid == 0) {
                        uint64_t nt = 0;
                        for (int k = 0; k < S; ++k) nt += dev_ref<uint32_t>(scnt[k]).load();
                        if (want + 1 > nt) want = nt != 0 ? nt - 1 : 0;
                        uint64_t acc = 0;
                        int ss = S - 1;
                        uint64_t local = 0;
                        for (int k = 0; k < S; ++k) {
                            const uint32_t ck = dev_ref<uint32_t>(scnt[k]).load();
                            if (want < acc + ck) { ss = k; local = want - acc; break; }
                            acc += ck;
                        }
                        s_misc[1] = static_cast<uint32_t>(ss);
                        s_misc[2] = static_cast<uint32_t>(local);
                        s_misc[3] = 0xffffffffu;
                    }
                    sycl::group_barrier(g);
                    const int ss = static_cast<int>(s_misc[1]);
                    const uint32_t local = s_misc[2];
                    const int k0 = ss * SL;
                    const int k1 = sycl::min(nn, k0 + SL);
                    uint32_t running = 0;
                    for (int c0 = k0; c0 < k1; c0 += WG) {
                        const int j = c0 + tid;
                        const bool f = (j < k1) && is_tie(j);
                        const uint32_t fe = f ? 1u : 0u;
                        const uint32_t exs = sycl::exclusive_scan_over_group(g, fe, sycl::plus<uint32_t>());
                        if (f && running + exs == local) s_misc[3] = static_cast<uint32_t>(j);
                        running += sycl::reduce_over_group(g, fe, sycl::plus<uint32_t>());
                    }
                    sycl::group_barrier(g);
                    if (tid != 0) return;
                    uint32_t id = s_misc[3];
                    if (id == 0xffffffffu) id = 0u;  // unreachable: the counts and the scan see the same entries
                    st->arrive = 0;
                    if (kind == SEL_DRAW) {
                        out[2 * row] = id;
                        out[2 * row + 1] = sycl::bit_cast<uint32_t>(w[id]);
                        return;
                    }
                    st->lu = key;
                    st->lid = id;
                    if (kind == SEL_TOPP) {
                        // The draw's threshold: r * (nucleus mass), r with 24 fraction bits.
                        const uint64_t nucleus = base + (want + 1) * qk;
                        const uint32_t rf = static_cast<uint32_t>(sycl::bit_cast<float>(params[row]) * 16777216.0f);
                        st->T = mulfrac(nucleus, rf);
                    }
                    st->base = 0;
                    st->pfx = 0;
                });
            });
        };

        if (topk != 0u) selection(SEL_TOPK);
        if (use_topp) selection(SEL_TOPP);
        selection(SEL_DRAW);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] sample_rows error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] sample_rows error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] sample_rows unknown foreign exception\n");
        return -3;
    }
}
