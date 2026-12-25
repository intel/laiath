// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// dGPU (B70) variant of ple_mix.cpp: b697e0ee9's file (main before PR #373) VERBATIM except for this header and the
// `_dgpu` suffix on every exported entry. The helpers keep their anonymous namespace: their SYCL kernel names equal
// ple_mix.cpp's, so ple_mix.cpp must keep every such kernel byte-identical or rename it (see its PleSnapPtrs7 note).
// Task 12-13-qwen4-dflash2-ptl KD3 (plan.md 19.4 / 19.16): ple_mix.cpp's snap entry
// takes 7 snapshots on the PTL iGPU; every other device keeps main's exact kernels through these symbols (ple.rs picks
// laiath_ple_mix_rows_snap_f32_dgpu when `gpu::q4m_igpu_batch_kernels()` is false). Do not edit the body:
// regenerate from b697e0ee9 if the base kernel changes.
// qwen4exp PLE mix: grouped RMSNorms + sign-sqrt sigmoid gate + depthwise causal
// dilated conv + SiLU + residual add, decode and prefill (one entry point).
//
// Task 11-10-qwen38-flash-next-iq2xs-s1-quality, plan.md section 7 item K7, contract
// C-PLE (section 6.2).  Design doc:
// .trellis/tasks/11-10-qwen38-flash-next-iq2xs-s1-quality/kernels/K7-ple.md
//
// Math, per token t, stream s in [0,S), element i in [0,D), channel c = s*D + i
// (S = 4 hc streams, D = 2560; C = S*D = 10240):
//   kn  = RMSNorm_D(key[t,s,:])    * norm_key[s*D+i]      (grouped: stats per stream)
//   qn  = RMSNorm_D(hidden[t,s,:]) * norm_query[s*D+i]
//   sc  = sum_i(kn*qn) / sqrt(D);   g[t,s] = sigmoid(sgn(sc) * sqrt(|sc|))
//   gv  = g[t,s] * value[t,i]                             (value broadcast to every stream)
//   x   = RMSNorm_D(gv[t,s,:]) * norm_conv[s*D+i]          (conv input)
//   y   = sum_{k<K} w[c*K+k] * x[t-(K-1-k)*dil, c]        (w = ple_conv1d F16 [K, C], ne0 = K)
//   hidden[t,c] += gv + y / (1 + exp(-y))
// x at a position before the call's first token comes from the conv state
// `[C, H]` f32 channels-first, H = (K-1)*dil (= 9), column 0 oldest: column j holds
// x[t0 - H + j, c].  After the call the state holds the last H conv inputs.
//
// Existing entry points considered (plan.md section 7 reuse rule):
//   - laiath_rms_norm / laiath_esimd_rms_norm(_mt): one weight vector [ncols] shared by
//     every row, so the per-stream 2560-slices of the [10240] norm weights would need 4
//     launches per norm per token (x3 norms), and none of them returns the sum of squares
//     the gate dot needs; the gate itself is a further reduction over the normed pair.
//   - laiath_conv1d_depthwise: channels-first [C, seq] input, zero left padding, no
//     dilation and no recurrent state; using it would need a seq-major -> channels-first
//     transpose of [state | x], a dilation parameter, a separate state save
//     (laiath_gdn_save_conv_state), a SiLU and two adds: 6+ launches and two extra
//     [T, C] round trips.  The GDN conv in esimd_gated_delta_net.cpp is fused into the
//     GDN recurrence (fixed kernel 4, no dilation) and has no standalone entry.
//   So this is a new TU with one new laiath_* symbol.
//
// Launches (in-order queue, get_queue()):
//   K1 gate_norm  : nd_range {T, S*WG} / {1, WG}; one work-group per (t, s).  Each work-item
//                   strides i = lid, lid+WG, ...: sub-group reduce + SLM partials summed in a
//                   fixed order (deterministic).  Writes x IN PLACE over key (each work-item
//                   writes exactly the elements it read) and g into gate_scratch[T, S].
//   K2 conv_out   : one work-item per (t, c); reads x (and the old state for t-off < 0),
//                   writes hidden[t, c].  Fixed k order, no reductions across work-items.
//   K3 state_upd  : one work-item per channel; column j <- [state | x] column T+j, j
//                   ascending (reads column T+j > j before any write reaches it), so the
//                   in-place shift is race-free and runs after K2 has read the old state.
// No atomics, no cross-work-group dependency inside a launch -> run-to-run bit-exact.

#include <sycl/sycl.hpp>
#include <cstdio>
#include <algorithm>
#include <cstdint>
#include <utility>
#include "ffi.h"

extern sycl::queue& get_queue();

namespace {

constexpr int PLE_SG = 16;
constexpr int PLE_WG = 256;      // K1 work-group size (16 sub-groups)
constexpr int PLE_EW_WG = 256;   // K2 / K3 work-group size

template <int WG>
void ple_gate_norm(sycl::queue& q, float* key_x, const float* value, const float* hidden,
                   const float* norm_key, const float* norm_query, const float* norm_conv,
                   float* gate, int T, int S, int D, float eps)
{
    // Negative control target: a WG that is not a whole number of sub-groups must not compile.
    static_assert(WG >= PLE_SG && WG <= 1024 && (WG % PLE_SG) == 0,
                  "ple_gate_norm: WG must be a multiple of the sub-group size (16), <= 1024");
    constexpr int NSG = WG / PLE_SG;
    const size_t C = (size_t)S * D;
    const float inv_d = 1.0f / (float)D;
    const float inv_sqrt_d = 1.0f / sycl::sqrt((float)D);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(4 * NSG), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t)T, (size_t)S * WG), sycl::range<2>(1, WG)),
            [=](sycl::nd_item<2> it) [[intel::reqd_sub_group_size(PLE_SG)]] {
                const size_t t = it.get_group(0);
                const int s = (int)it.get_group(1);
                const int lid = (int)it.get_local_id(1);
                const size_t row = t * C + (size_t)s * D;   // key / hidden row of (t, s)
                const size_t vrow = t * (size_t)D;          // value row of t
                const float* wk = norm_key + (size_t)s * D;
                const float* wq = norm_query + (size_t)s * D;
                const float* wc = norm_conv + (size_t)s * D;

                float skk = 0.f, sqq = 0.f, skq = 0.f, svv = 0.f;
                for (int i = lid; i < D; i += WG) {
                    const float k = key_x[row + i];
                    const float qv = hidden[row + i];
                    const float v = value[vrow + i];
                    skk += k * k;
                    sqq += qv * qv;
                    skq += (k * wk[i]) * (qv * wq[i]);
                    svv += v * v;
                }
                auto sg = it.get_sub_group();
                skk = sycl::reduce_over_group(sg, skk, sycl::plus<float>());
                sqq = sycl::reduce_over_group(sg, sqq, sycl::plus<float>());
                skq = sycl::reduce_over_group(sg, skq, sycl::plus<float>());
                svv = sycl::reduce_over_group(sg, svv, sycl::plus<float>());
                const int sgid = (int)sg.get_group_linear_id();
                if (sg.get_local_linear_id() == 0) {
                    part[4 * sgid + 0] = skk;
                    part[4 * sgid + 1] = sqq;
                    part[4 * sgid + 2] = skq;
                    part[4 * sgid + 3] = svv;
                }
                sycl::group_barrier(it.get_group());
                // Every work-item sums the NSG partials in the same fixed order.
                float tk = 0.f, tq = 0.f, tkq = 0.f, tv = 0.f;
#pragma unroll
                for (int j = 0; j < NSG; ++j) {
                    tk += part[4 * j + 0];
                    tq += part[4 * j + 1];
                    tkq += part[4 * j + 2];
                    tv += part[4 * j + 3];
                }
                const float rk = sycl::rsqrt(tk * inv_d + eps);
                const float rq = sycl::rsqrt(tq * inv_d + eps);
                const float sc = tkq * rk * rq * inv_sqrt_d;
                const float sgn = (sc > 0.f) ? 1.f : ((sc < 0.f) ? -1.f : 0.f);
                const float ga = sgn * sycl::sqrt(sycl::fabs(sc));
                const float g = 1.0f / (1.0f + sycl::exp(-ga));
                const float rc = sycl::rsqrt(g * g * tv * inv_d + eps);
                for (int i = lid; i < D; i += WG) {
                    key_x[row + i] = g * value[vrow + i] * rc * wc[i];
                }
                if (lid == 0) gate[t * (size_t)S + s] = g;
            });
    });
}

void ple_conv_out(sycl::queue& q, const float* x, const float* value, const float* gate,
                  const uint16_t* conv_w, const float* state, float* hidden,
                  int T, int S, int D, int K, int dil)
{
    const size_t C = (size_t)S * D;
    const size_t total = (size_t)T * C;
    const size_t global = (total + PLE_EW_WG - 1) / PLE_EW_WG * PLE_EW_WG;
    const int H = (K - 1) * dil;
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(PLE_EW_WG)),
        [=](sycl::nd_item<1> it) {
            const size_t idx = it.get_global_id(0);
            if (idx >= total) return;
            const long t = (long)(idx / C);
            const size_t c = idx % C;
            const int s = (int)(c / D);
            const size_t i = c % D;
            float acc = 0.f;
            for (int k = 0; k < K; ++k) {
                const long tt = t - (long)(K - 1 - k) * dil;
                const float xv = (tt >= 0) ? x[(size_t)tt * C + c]
                                           : state[c * H + (size_t)(H + tt)];
                const float w = (float)sycl::bit_cast<sycl::half>(conv_w[c * K + k]);
                acc += w * xv;
            }
            const float silu = acc / (1.0f + sycl::exp(-acc));
            const float gv = gate[(size_t)t * S + s] * value[(size_t)t * D + i];
            hidden[idx] = hidden[idx] + gv + silu;
        });
}

void ple_state_update(sycl::queue& q, const float* x, float* state, int T, size_t C, int H)
{
    const size_t global = (C + PLE_EW_WG - 1) / PLE_EW_WG * PLE_EW_WG;
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(PLE_EW_WG)),
        [=](sycl::nd_item<1> it) {
            const size_t c = it.get_global_id(0);
            if (c >= C) return;
            float* st = state + c * H;
            for (int j = 0; j < H; ++j) {
                const int src = T + j;   // column of [state | x]
                st[j] = (src < H) ? st[src] : x[(size_t)(src - H) * C + c];
            }
        });
}

// ---- qwen4moe N-row variant (task 12-09-qwen4-35b-a3b-concurrent-decode-s1-quality KD-1, plan.md 7.5
// C-ROWS): T = n_sess * m rows, session-major, each session its own conv state (host array of device
// pointers, captured by value). Row t of session s takes the taps before its session's first row from that
// session's state; per row the arithmetic is ple_conv_out / ple_state_update's, so n_sess == 1 equals
// laiath_ple_mix_f32 and m == 1 equals one laiath_ple_mix_f32 call per session.
constexpr int PLE_ROWS_MAX_SESS = 16;
struct PleTab { uint64_t p[PLE_ROWS_MAX_SESS]; };
// t-64 (kernel-debug-handoff.json): a table entry is picked by a select chain whose every index is a
// compile-time constant (pack expansion), never by a loop index. The earlier `for (i) v = (i == s) ? p[i] : v`
// form reached IGC as a dynamically indexed load of the by-value table: the whole captured table went to
// per-lane private memory (scratch; ple_state_update_rows<true> 21760 B/thread on ptl) and, on the xe
// driver after the cap20 kernels, that scratch access page-faulted near address 0 and reset the engine.
// Constant indices let the table stay in registers (private_size 0). Index out of range -> entry 0.
template <int N, int... I>
inline uint64_t ple_sel(const uint64_t (&p)[N], int s, std::integer_sequence<int, I...>) {
    uint64_t v = p[0];
    ((v = (I == s) ? p[I] : v), ...);
    return v;
}
inline float* ple_tab_at(const PleTab& t, int s) {
    return reinterpret_cast<float*>(ple_sel(t.p, s, std::make_integer_sequence<int, PLE_ROWS_MAX_SESS>{}));
}

void ple_conv_out_rows(sycl::queue& q, const float* x, const float* value, const float* gate,
                       const uint16_t* conv_w, PleTab states, float* hidden,
                       int n_sess, int m, int S, int D, int K, int dil)
{
    const size_t C = (size_t)S * D;
    const size_t total = (size_t)n_sess * m * C;
    const size_t global = (total + PLE_EW_WG - 1) / PLE_EW_WG * PLE_EW_WG;
    const int H = (K - 1) * dil;
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(PLE_EW_WG)),
        [=](sycl::nd_item<1> it) {
            const size_t idx = it.get_global_id(0);
            if (idx >= total) return;
            const long r = (long)(idx / C);           // global row
            const int sess = (int)(r / m);
            const long t = r - (long)sess * m;        // row within its session
            const size_t c = idx % C;
            const int s = (int)(c / D);
            const size_t i = c % D;
            const float* state = ple_tab_at(states, sess);
            float acc = 0.f;
            for (int k = 0; k < K; ++k) {
                const long tt = t - (long)(K - 1 - k) * dil;
                const float xv = (tt >= 0) ? x[(size_t)(r - t + tt) * C + c]
                                           : state[c * H + (size_t)(H + tt)];
                const float w = (float)sycl::bit_cast<sycl::half>(conv_w[c * K + k]);
                acc += w * xv;
            }
            const float silu = acc / (1.0f + sycl::exp(-acc));
            const float gv = gate[(size_t)r * S + s] * value[(size_t)r * D + i];
            hidden[idx] = hidden[idx] + gv + silu;
        });
}

// KD-2 (RT-175) PLE conv snapshot slots, captured by value (SNAP instantiation only): slot t of session s at
// [s][t], t < m - 1 = the conv state after row (s, t) (the solo verify's save_ple slot t).
constexpr int PLE_SNAP_SLOTS = 4;
// Flat [s * PLE_SNAP_SLOTS + t] so one constant-index select picks a slot (see ple_sel).
struct PleSnap { uint64_t p[PLE_ROWS_MAX_SESS * PLE_SNAP_SLOTS]; };

// SNAP = false is the KD-1 kernel unchanged. SNAP = true first writes every slot t < m - 1 of the work-item's
// channel (column j of slot t = column t + 1 + j of [old state | x]; reads only, before the in-place shift below).
template <bool SNAP>
void ple_state_update_rows(sycl::queue& q, const float* x, PleTab states, const PleSnap& snaps, int n_sess, int m,
                           size_t C, int H)
{
    const size_t total = (size_t)n_sess * C;
    const size_t global = (total + PLE_EW_WG - 1) / PLE_EW_WG * PLE_EW_WG;
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(PLE_EW_WG)),
        [=](sycl::nd_item<1> it) {
            const size_t g = it.get_global_id(0);
            if (g >= total) return;
            const int sess = (int)(g / C);
            const size_t c = g % C;
            const float* xs = x + (size_t)sess * m * C;   // the session's first row
            float* st = ple_tab_at(states, sess) + c * H;
            if constexpr (SNAP) {
                const float* old = st;   // the snapshots read the pre-shift state (the shift below runs after)
                for (int t = 0; t + 1 < m; ++t) {
                    const uint64_t v = ple_sel(snaps.p, sess * PLE_SNAP_SLOTS + t,
                                               std::make_integer_sequence<int, PLE_ROWS_MAX_SESS * PLE_SNAP_SLOTS>{});
                    float* sn = reinterpret_cast<float*>(v) + c * H;
                    for (int j = 0; j < H; ++j) {
                        const int src = t + 1 + j;   // column of [state | x]
                        sn[j] = (src < H) ? old[src] : xs[(size_t)(src - H) * C + c];
                    }
                }
            }
            for (int j = 0; j < H; ++j) {
                const int src = m + j;   // column of [state | x]
                st[j] = (src < H) ? st[src] : xs[(size_t)(src - H) * C + c];
            }
        });
}

// K-M13 (qwen4moe MTP verify): ple_state_update over T rows that also writes the state after each row
// t < n_snap into snap[t] (the layout of `state`). The state after row t is column t + 1 + j of
// [old state | x], so every value is the one the per-row calls (T = 1 each, then a copy of the state)
// leave. Each work-item reads its channel's H old columns into registers before any write: race-free,
// in place, no cross-work-item dependency.
constexpr int PLE_SNAP_MAX = 4;
constexpr int PLE_H_MAX = 32;
struct PleSnapPtrs { float* p[PLE_SNAP_MAX]; };

void ple_state_update_snaps(sycl::queue& q, const float* x, float* state, int T, size_t C, int H,
                            PleSnapPtrs snap, int n_snap)
{
    const size_t global = (C + PLE_EW_WG - 1) / PLE_EW_WG * PLE_EW_WG;
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(PLE_EW_WG)),
        [=](sycl::nd_item<1> it) {
            const size_t c = it.get_global_id(0);
            if (c >= C) return;
            float* st = state + c * H;
            float old[PLE_H_MAX];
            for (int j = 0; j < H; ++j) old[j] = st[j];
            auto col = [&](int i) -> float { return (i < H) ? old[i] : x[(size_t)(i - H) * C + c]; };
            for (int t = 0; t < n_snap; ++t) {
                float* sp = snap.p[t] + c * H;
                for (int j = 0; j < H; ++j) sp[j] = col(t + 1 + j);
            }
            for (int j = 0; j < H; ++j) st[j] = col(T + j);
        });
}

// KB6 (task 12-10-qwen4-mtp-batch-ptl, plan.md section 4 "PLE mix", C-FFI ple_mix_rows_snap_sess): the
// K1 + K2 + state-update chain of laiath_ple_mix_rows_snap_f32 for R rows of M sessions in ONE launch.
//
// Chains: row r continues row r - 1 (same session) iff r > 0 and conv_in[r] == conv_out[r - 1] (the C-BUNDLE
// layout: row t > 0 reads slot t - 1, which row t - 1 writes). A row that does not continue starts a chain whose
// old conv state is conv_in[start]; the chain's rows read only that state and the x of the chain's earlier rows,
// exactly what the solo entry reads (it never reads its snapshot slots back), so the per-row conv_in of a
// continuing row is never dereferenced: it only links the chain.
//
// Work split: one work-group of WG work-items per (row r, stream s); a group whose row continues a chain returns
// at once (uniform for the group: every item reads the same table entries). The group of a chain start walks the
// chain's rows in order. For each row it runs the K1 body (strided i = lid, lid + WG, ..., sub-group reduce +
// SLM partials summed in the same fixed order as ple_gate_norm -> bit-equal stats and gate), writes x over key and
// the gate, then the K2 body for channels c = s*D + i of the SAME strided i: the x a channel needs (rows of the
// chain at the same channel) was written by the same work-item, so no cross-item dependency exists for x; the
// barrier at the end of each row only protects the SLM partials of the next row. After the chain each work-item
// loads its channels' H old state columns into registers, then writes every row's output state (conv_out[start +
// t] = columns t + 1 .. t + H of [old | x]) -> the last row may write the live state it read (conv_out[last] ==
// conv_in[start]) race-free; every other conv_out must be disjoint from everything (host check). Distinct chains
// share no buffer (host check), so groups never communicate: no atomics, no cross-group dependency, fixed
// reduction order -> run-to-run bit-exact and bit-equal to the solo entry on each session's rows.
template <int WG>
void ple_mix_sess_fused(sycl::queue& q, float* key_x, const float* value, float* hidden,
                        const float* norm_key, const float* norm_query, const float* norm_conv,
                        const uint16_t* conv_w, const float* const* conv_in, float* const* conv_out,
                        float* gate, int R, int S, int D, int K, int dil, float eps)
{
    // Negative control target: a WG that is not a whole number of sub-groups must not compile.
    static_assert(WG >= PLE_SG && WG <= 1024 && (WG % PLE_SG) == 0,
                  "ple_mix_sess_fused: WG must be a multiple of the sub-group size (16), <= 1024");
    constexpr int NSG = WG / PLE_SG;
    const size_t C = (size_t)S * D;
    const int H = (K - 1) * dil;
    const float inv_d = 1.0f / (float)D;
    const float inv_sqrt_d = 1.0f / sycl::sqrt((float)D);
    LAIATH_COUNT_SUBMIT();
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(4 * NSG), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t)R, (size_t)S * WG), sycl::range<2>(1, WG)),
            [=](sycl::nd_item<2> it) [[intel::reqd_sub_group_size(PLE_SG)]] {
                const int r0 = (int)it.get_group(0);
                const int s = (int)it.get_group(1);
                const int lid = (int)it.get_local_id(1);
                if (r0 > 0 && conv_in[r0] == (const float*)conv_out[r0 - 1]) return;   // continues a chain
                int n = 1;
                while (r0 + n < R && conv_in[r0 + n] == (const float*)conv_out[r0 + n - 1]) ++n;
                const float* st_in = conv_in[r0];
                const float* wk = norm_key + (size_t)s * D;
                const float* wq = norm_query + (size_t)s * D;
                const float* wc = norm_conv + (size_t)s * D;
                auto sg = it.get_sub_group();
                const int sgid = (int)sg.get_group_linear_id();

                for (int t = 0; t < n; ++t) {
                    const size_t rr = (size_t)(r0 + t);
                    const size_t row = rr * C + (size_t)s * D;   // key / hidden row of (r, s)
                    const size_t vrow = rr * (size_t)D;          // value row of r
                    // ---- K1 body (ple_gate_norm) ----
                    float skk = 0.f, sqq = 0.f, skq = 0.f, svv = 0.f;
                    for (int i = lid; i < D; i += WG) {
                        const float k = key_x[row + i];
                        const float qv = hidden[row + i];
                        const float v = value[vrow + i];
                        skk += k * k;
                        sqq += qv * qv;
                        skq += (k * wk[i]) * (qv * wq[i]);
                        svv += v * v;
                    }
                    skk = sycl::reduce_over_group(sg, skk, sycl::plus<float>());
                    sqq = sycl::reduce_over_group(sg, sqq, sycl::plus<float>());
                    skq = sycl::reduce_over_group(sg, skq, sycl::plus<float>());
                    svv = sycl::reduce_over_group(sg, svv, sycl::plus<float>());
                    if (sg.get_local_linear_id() == 0) {
                        part[4 * sgid + 0] = skk;
                        part[4 * sgid + 1] = sqq;
                        part[4 * sgid + 2] = skq;
                        part[4 * sgid + 3] = svv;
                    }
                    sycl::group_barrier(it.get_group());
                    float tk = 0.f, tq = 0.f, tkq = 0.f, tv = 0.f;
#pragma unroll
                    for (int j = 0; j < NSG; ++j) {
                        tk += part[4 * j + 0];
                        tq += part[4 * j + 1];
                        tkq += part[4 * j + 2];
                        tv += part[4 * j + 3];
                    }
                    const float rk = sycl::rsqrt(tk * inv_d + eps);
                    const float rq = sycl::rsqrt(tq * inv_d + eps);
                    const float sc = tkq * rk * rq * inv_sqrt_d;
                    const float sgn = (sc > 0.f) ? 1.f : ((sc < 0.f) ? -1.f : 0.f);
                    const float ga = sgn * sycl::sqrt(sycl::fabs(sc));
                    const float g = 1.0f / (1.0f + sycl::exp(-ga));
                    const float rc = sycl::rsqrt(g * g * tv * inv_d + eps);
                    for (int i = lid; i < D; i += WG) {
                        key_x[row + i] = g * value[vrow + i] * rc * wc[i];
                    }
                    if (lid == 0) gate[rr * (size_t)S + s] = g;
                    // ---- K2 body (ple_conv_out) for this row, same strided i ----
                    for (int i = lid; i < D; i += WG) {
                        const size_t c = (size_t)s * D + i;
                        float acc = 0.f;
                        for (int k = 0; k < K; ++k) {
                            const long tt = (long)t - (long)(K - 1 - k) * dil;
                            const float xv = (tt >= 0) ? key_x[(size_t)(r0 + tt) * C + c]
                                                       : st_in[c * H + (size_t)(H + tt)];
                            const float w = (float)sycl::bit_cast<sycl::half>(conv_w[c * K + k]);
                            acc += w * xv;
                        }
                        const float silu = acc / (1.0f + sycl::exp(-acc));
                        const float gv = g * value[vrow + i];
                        hidden[row + i] = hidden[row + i] + gv + silu;
                    }
                    // The next row rewrites the SLM partials.
                    sycl::group_barrier(it.get_group());
                }
                // ---- state update (ple_state_update_snaps), every row of the chain ----
                for (int i = lid; i < D; i += WG) {
                    const size_t c = (size_t)s * D + i;
                    float old[PLE_H_MAX];
                    for (int j = 0; j < H; ++j) old[j] = st_in[c * H + j];
                    for (int t = 0; t < n; ++t) {
                        float* sp = conv_out[r0 + t] + c * H;
                        for (int j = 0; j < H; ++j) {
                            const int col = t + 1 + j;   // column of [old | x_chain]
                            sp[j] = (col < H) ? old[col] : key_x[(size_t)(r0 + col - H) * C + c];
                        }
                    }
                }
            });
    });
}

#ifdef LAIATH_PLE_NEGATIVE_CONTROL
// Build-time negative control (design doc "Verification"): must fail the static_assert.
template void ple_gate_norm<200>(sycl::queue&, float*, const float*, const float*, const float*,
                                 const float*, const float*, float*, int, int, int, float);
template void ple_mix_sess_fused<200>(sycl::queue&, float*, const float*, float*, const float*, const float*,
                                      const float*, const uint16_t*, const float* const*, float* const*, float*,
                                      int, int, int, int, int, float);
#endif

} // namespace

extern "C" LAIATH_API
int laiath_ple_mix_f32_dgpu(
    float* key_x, const float* value, float* hidden,
    const float* norm_key, const float* norm_query, const float* norm_conv,
    const uint16_t* conv_w_f16, float* conv_state, float* gate_scratch,
    int n_tokens, int n_streams, int dim, int conv_k, int dilation, float eps)
{
    if (!key_x || !value || !hidden || !norm_key || !norm_query || !norm_conv ||
        !conv_w_f16 || !conv_state || !gate_scratch ||
        n_tokens < 1 || n_streams < 1 || dim < 1 || conv_k < 2 || dilation < 1 ||
        (size_t)n_tokens * (size_t)n_streams * (size_t)dim > (size_t)0x7fffffff) {
        std::fprintf(stderr, "[LAIATH] ple_mix_f32: invalid args T=%d S=%d D=%d K=%d dil=%d\n",
                     n_tokens, n_streams, dim, conv_k, dilation);
        return -4;
    }
    try {
        auto& q = get_queue();
        const int H = (conv_k - 1) * dilation;
        ple_gate_norm<PLE_WG>(q, key_x, value, hidden, norm_key, norm_query, norm_conv,
                              gate_scratch, n_tokens, n_streams, dim, eps);
        ple_conv_out(q, key_x, value, gate_scratch, conv_w_f16, conv_state, hidden,
                     n_tokens, n_streams, dim, conv_k, dilation);
        ple_state_update(q, key_x, conv_state, n_tokens, (size_t)n_streams * dim, H);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] ple_mix_f32 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] ple_mix_f32 std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] ple_mix_f32 unknown foreign exception\n");
        return -3;
    }
}

// qwen4moe N-row PLE mix (KD-1): laiath_ple_mix_f32 over n_sess * m session-major rows, session s's conv
// state at sess_state[s] (host array of device pointers, [S*D, (K-1)*dil] f32 each, pairwise distinct),
// all updated in place. Launches: the shared gate/norm (K1 over every row), then the row conv and the
// per-session state shift. KD-2 (RT-175): snap_state null = no snapshot (the KD-1 bytes and kernels); else a host
// array of n_sess * (m - 1) device pointers (entry s * (m - 1) + t, m >= 2), each [S*D, (K-1)*dil] f32, filled
// with session s's conv state after its row t (byte-equal to the solo verify's per-row laiath_ple_mix_f32 +
// save_ple slot t) in the same state-shift launch (launch count unchanged); slots pairwise disjoint and disjoint
// from every session state. Existing entry considered: laiath_ple_mix_f32 has one conv state and treats its
// rows as one sequence (row t reads row t-1 of the same call), so it cannot serve rows of different
// sessions; extending its signature would touch the qwen4exp (Flash Next) and qwen4moe callers.
// 0, -4 bad args (nothing launched), -1/-2/-3 SYCL / std / foreign exception.
extern "C" LAIATH_API
int laiath_q4m_ple_mix_rows_f32_dgpu(
    float* key_x, const float* value, float* hidden,
    const float* norm_key, const float* norm_query, const float* norm_conv,
    const uint16_t* conv_w_f16, const uint64_t* sess_state, const uint64_t* snap_state, float* gate_scratch,
    int n_sess, int m, int n_streams, int dim, int conv_k, int dilation, float eps)
{
    if (!key_x || !value || !hidden || !norm_key || !norm_query || !norm_conv || !conv_w_f16 ||
        !sess_state || !gate_scratch || n_sess < 1 || n_sess > PLE_ROWS_MAX_SESS || m < 1 || m > 5 ||
        n_streams < 1 || dim < 1 || conv_k < 2 || dilation < 1 ||
        (size_t)n_sess * m * (size_t)n_streams * (size_t)dim > (size_t)0x7fffffff) {
        return -4;
    }
    const size_t C = (size_t)n_streams * dim;
    const int H = (conv_k - 1) * dilation;
    const size_t st_bytes = C * (size_t)H * sizeof(float);
    PleTab tab{};
    for (int s = 0; s < n_sess; ++s) {
        if (!sess_state[s] || (sess_state[s] & 3)) return -4;
        for (int j = 0; j < s; ++j) {
            const uint64_t a = sess_state[s], b = sess_state[j];
            if (a < b + st_bytes && b < a + st_bytes) return -4;   // sessions must not share a state
        }
        tab.p[s] = sess_state[s];
    }
    PleSnap snaps{};
    const bool snap = snap_state != nullptr;
    if (snap) {
        if (m < 2) return -4;
        // Every slot: non-null, 4 B aligned, disjoint from every other slot and every session state (sorted sweep).
        struct R { uint64_t a; };
        R rs[PLE_ROWS_MAX_SESS * (PLE_SNAP_SLOTS + 1)];
        int nr = 0;
        for (int s = 0; s < n_sess; ++s) {
            rs[nr++] = {sess_state[s]};
            for (int t = 0; t + 1 < m; ++t) {
                const uint64_t a = snap_state[s * (m - 1) + t];
                if (!a || (a & 3)) return -4;
                snaps.p[s * PLE_SNAP_SLOTS + t] = a;
                rs[nr++] = {a};
            }
        }
        std::sort(rs, rs + nr, [](const R& x, const R& y) { return x.a < y.a; });
        for (int i = 0; i + 1 < nr; ++i)
            if (rs[i + 1].a < rs[i].a + st_bytes) return -4;
    }
    try {
        auto& q = get_queue();
        const int T = n_sess * m;
        ple_gate_norm<PLE_WG>(q, key_x, value, hidden, norm_key, norm_query, norm_conv,
                              gate_scratch, T, n_streams, dim, eps);
        ple_conv_out_rows(q, key_x, value, gate_scratch, conv_w_f16, tab, hidden,
                          n_sess, m, n_streams, dim, conv_k, dilation);
        if (snap)
            ple_state_update_rows<true>(q, key_x, tab, snaps, n_sess, m, C, H);
        else
            ple_state_update_rows<false>(q, key_x, tab, snaps, n_sess, m, C, H);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4m_ple_mix_rows_f32 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] q4m_ple_mix_rows_f32 std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] q4m_ple_mix_rows_f32 unknown foreign exception\n");
        return -3;
    }
}

// K-M13: laiath_ple_mix_f32 over T = n_tokens rows in its three launches that ALSO writes the conv state
// after row t into snap[t] for t < n_snap (n_snap <= min(T - 1, 4); each snap buffer [S*D, H] like
// conv_state). Every output (hidden, key_x, gate, conv_state, the snaps) equals T calls of
// laiath_ple_mix_f32 with n_tokens = 1 on rows 0..T-1 in order, each followed (t < n_snap) by a copy of
// conv_state into snap[t]: K1 and K2 are per-(row, element) with the same expressions (K2 reads the x of an
// earlier row of the call where the per-row call reads the same f32 value from the state). The snap
// buffers must not overlap conv_state, key_x or each other. -4 on a bad argument (nothing launched).
extern "C" LAIATH_API
int laiath_ple_mix_rows_snap_f32_dgpu(
    float* key_x, const float* value, float* hidden,
    const float* norm_key, const float* norm_query, const float* norm_conv,
    const uint16_t* conv_w_f16, float* conv_state, float* gate_scratch,
    int n_tokens, int n_streams, int dim, int conv_k, int dilation, float eps,
    float* const* snap, int n_snap)
{
    const int H = (conv_k >= 2 && dilation >= 1) ? (conv_k - 1) * dilation : 0;
    if (!key_x || !value || !hidden || !norm_key || !norm_query || !norm_conv ||
        !conv_w_f16 || !conv_state || !gate_scratch || (n_snap > 0 && !snap) ||
        n_tokens < 1 || n_streams < 1 || dim < 1 || conv_k < 2 || dilation < 1 ||
        H > PLE_H_MAX || n_snap < 0 || n_snap > PLE_SNAP_MAX || n_snap > n_tokens - 1 ||
        (size_t)n_tokens * (size_t)n_streams * (size_t)dim > (size_t)0x7fffffff) {
        std::fprintf(stderr, "[LAIATH] ple_mix_rows_snap_f32: invalid args T=%d S=%d D=%d K=%d dil=%d snaps=%d\n",
                     n_tokens, n_streams, dim, conv_k, dilation, n_snap);
        return -4;
    }
    const size_t C = (size_t)n_streams * dim;
    const size_t sb = C * (size_t)H * sizeof(float);
    auto overlap = [](const void* a, size_t na, const void* b, size_t nb) {
        const uintptr_t pa = (uintptr_t)a, pb = (uintptr_t)b;
        return pa < pb + nb && pb < pa + na;
    };
    PleSnapPtrs sp{};
    for (int t = 0; t < n_snap; ++t) {
        if (!snap[t] || overlap(snap[t], sb, conv_state, sb)
            || overlap(snap[t], sb, key_x, (size_t)n_tokens * C * sizeof(float))) return -4;
        for (int u = 0; u < t; ++u)
            if (overlap(snap[t], sb, snap[u], sb)) return -4;
        sp.p[t] = snap[t];
    }
    try {
        auto& q = get_queue();
        ple_gate_norm<PLE_WG>(q, key_x, value, hidden, norm_key, norm_query, norm_conv,
                              gate_scratch, n_tokens, n_streams, dim, eps);
        ple_conv_out(q, key_x, value, gate_scratch, conv_w_f16, conv_state, hidden,
                     n_tokens, n_streams, dim, conv_k, dilation);
        ple_state_update_snaps(q, key_x, conv_state, n_tokens, C, H, sp, n_snap);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] ple_mix_f32 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] ple_mix_f32 std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] ple_mix_f32 unknown foreign exception\n");
        return -3;
    }
}

// KB6: laiath_ple_mix_rows_snap_f32 over R = n_tokens rows of up to 16 sessions in ONE launch
// (ple_mix_sess_fused above). Arguments as laiath_ple_mix_rows_snap_f32 with conv_state / snap / n_snap replaced by
// two per-row tables (pinned host or shared USM: read on the host for the checks and in the kernel):
//   conv_in[r]  : the conv state row r reads; a chain start (the session's first row) names the live state, a
//                 continuing row names the previous row's conv_out (the link, never dereferenced);
//   conv_out[r] : where the state after row r goes (the session's slot t, the live state for its last row).
// Per session every output (x over key, hidden, gate, the slots, the live state) equals laiath_ple_mix_rows_snap_f32
// called on that session's rows alone with snap = its slots (bitwise; KB6 test batch_ple_sess_bitident).
// Existing entry considered (plan.md section 4 reuse rule): laiath_ple_mix_rows_snap_f32 holds ONE session's conv
// state and its snaps as scalars / a by-value table, so M sessions would need M calls (a loop over sessions around
// a submit, DA-13); it is kept untouched for the solo path (no table indirection there).
// -4 without launch: a null pointer, R outside 1..=PLE_SESS_ROWS_MAX, H > PLE_H_MAX, a null table entry, a write
// range (every conv_out, key_x, hidden, gate) overlapping another write range, or a chain's old state overlapping a
// write range other than the chain's own last conv_out naming exactly that state.
namespace { constexpr int PLE_SESS_ROWS_MAX = 80; }

extern "C" LAIATH_API
int laiath_ple_mix_rows_snap_sess_f32_dgpu(
    float* key_x, const float* value, float* hidden,
    const float* norm_key, const float* norm_query, const float* norm_conv,
    const uint16_t* conv_w_f16, const float* const* conv_in, float* const* conv_out, float* gate_scratch,
    int n_tokens, int n_streams, int dim, int conv_k, int dilation, float eps)
{
    const int H = (conv_k >= 2 && dilation >= 1) ? (conv_k - 1) * dilation : 0;
    if (!key_x || !value || !hidden || !norm_key || !norm_query || !norm_conv ||
        !conv_w_f16 || !conv_in || !conv_out || !gate_scratch ||
        n_tokens < 1 || n_tokens > PLE_SESS_ROWS_MAX || n_streams < 1 || dim < 1 || conv_k < 2 || dilation < 1 ||
        H > PLE_H_MAX || (size_t)n_tokens * (size_t)n_streams * (size_t)dim > (size_t)0x7fffffff) {
        std::fprintf(stderr, "[LAIATH] ple_mix_rows_snap_sess_f32: invalid args R=%d S=%d D=%d K=%d dil=%d\n",
                     n_tokens, n_streams, dim, conv_k, dilation);
        return -4;
    }
    const int R = n_tokens;
    const size_t C = (size_t)n_streams * dim;
    const size_t sb = C * (size_t)H * sizeof(float);
    struct Rg { uintptr_t a, b; };
    auto rg = [](const void* p, size_t n) { return Rg{(uintptr_t)p, (uintptr_t)p + n}; };
    auto ov = [](Rg x, Rg y) { return x.a < y.b && y.a < x.b; };
    // Write ranges: every conv_out row, key_x, hidden, gate (R + 3 <= 83 ranges, O(R^2) host compares).
    Rg w[PLE_SESS_ROWS_MAX + 3];
    int nw = 0;
    for (int r = 0; r < R; ++r) {
        if (!conv_in[r] || !conv_out[r]) {
            std::fprintf(stderr, "[LAIATH] ple_mix_rows_snap_sess_f32: null conv table entry at row %d\n", r);
            return -4;
        }
        w[nw++] = rg(conv_out[r], sb);
    }
    w[nw++] = rg(key_x, (size_t)R * C * sizeof(float));
    w[nw++] = rg(hidden, (size_t)R * C * sizeof(float));
    w[nw++] = rg(gate_scratch, (size_t)R * n_streams * sizeof(float));
    for (int i = 0; i < nw; ++i)
        for (int j = 0; j < i; ++j)
            if (ov(w[i], w[j])) {
                std::fprintf(stderr, "[LAIATH] ple_mix_rows_snap_sess_f32: write ranges %d and %d overlap\n", i, j);
                return -4;
            }
    // Chains (the kernel's rule): a chain's old state may only be the chain's own last conv_out, exactly.
    for (int r0 = 0; r0 < R;) {
        int n = 1;
        while (r0 + n < R && conv_in[r0 + n] == (const float*)conv_out[r0 + n - 1]) ++n;
        const Rg st = rg(conv_in[r0], sb);
        const int last = r0 + n - 1;
        for (int i = 0; i < nw; ++i) {
            if (i == last && conv_in[r0] == (const float*)conv_out[last]) continue;
            if (ov(st, w[i])) {
                std::fprintf(stderr, "[LAIATH] ple_mix_rows_snap_sess_f32: old state of the chain at row %d overlaps write range %d\n",
                             r0, i);
                return -4;
            }
        }
        r0 += n;
    }
    try {
        auto& q = get_queue();
        ple_mix_sess_fused<PLE_WG>(q, key_x, value, hidden, norm_key, norm_query, norm_conv, conv_w_f16,
                                   conv_in, conv_out, gate_scratch, R, n_streams, dim, conv_k, dilation, eps);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] ple_mix_rows_snap_sess_f32 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] ple_mix_rows_snap_sess_f32 std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] ple_mix_rows_snap_sess_f32 unknown foreign exception\n");
        return -3;
    }
}

// qwen4moe prefill (glue agent): K2 with one work-item per (channel, block of TB tokens) instead of per
// (token, channel): the channel's K f16 taps, stream and value index are computed once per TB tokens and the
// dilated taps of the block come from the work-item's own recent loads. Same per-element math in the same
// order (acc over k ascending, silu, gate * value, hidden + gv + silu): bit-identical to ple_conv_out.
namespace {
int ple_conv_out_tb(sycl::queue& q, const float* x, const float* value, const float* gate, const uint16_t* conv_w,
                    const float* state, float* hidden, int T, int S, int D, int K, int dil) {
  constexpr int TB = 8, KMAX = 8, WG = 256;
  if (!x || !value || !gate || !conv_w || !state || !hidden || T < 1 || S < 1 || D < 1 || K < 2 || K > KMAX ||
      dil < 1)
    return -4;
  {
    const size_t C = (size_t)S * D;
    const size_t nb = ((size_t)T + TB - 1) / TB;
    const size_t total = nb * C;
    const size_t global = (total + WG - 1) / WG * WG;
    const int H = (K - 1) * dil;
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
      const size_t gid = it.get_global_id(0);
      if (gid >= total) return;
      const size_t c = gid % C;
      const long t0 = (long)(gid / C) * TB;
      const int s = (int)(c / D);
      const size_t i = c % D;
      float w[KMAX];
#pragma unroll
      for (int k = 0; k < KMAX; ++k) w[k] = k < K ? (float)sycl::bit_cast<sycl::half>(conv_w[c * K + k]) : 0.f;
      for (int j = 0; j < TB; ++j) {
        const long t = t0 + j;
        if (t >= T) break;
        float acc = 0.f;
        for (int k = 0; k < K; ++k) {
          const long tt = t - (long)(K - 1 - k) * dil;
          const float xv = (tt >= 0) ? x[(size_t)tt * C + c] : state[c * H + (size_t)(H + tt)];
          acc += w[k] * xv;
        }
        const float silu = acc / (1.0f + sycl::exp(-acc));
        const float gv = gate[(size_t)t * S + s] * value[(size_t)t * D + i];
        const size_t idx = (size_t)t * C + c;
        hidden[idx] = hidden[idx] + gv + silu;
      }
    });
  }
  return 0;
}
}  // namespace

extern "C" LAIATH_API
int laiath_ple_mix_f32_tb_dgpu(
    float* key_x, const float* value, float* hidden,
    const float* norm_key, const float* norm_query, const float* norm_conv,
    const uint16_t* conv_w_f16, float* conv_state, float* gate_scratch,
    int n_tokens, int n_streams, int dim, int conv_k, int dilation, float eps)
{
    if (!key_x || !value || !hidden || !norm_key || !norm_query || !norm_conv ||
        !conv_w_f16 || !conv_state || !gate_scratch ||
        n_tokens < 1 || n_streams < 1 || dim < 1 || conv_k < 2 || conv_k > 8 || dilation < 1 ||
        (size_t)n_tokens * (size_t)n_streams * (size_t)dim > (size_t)0x7fffffff) {
        std::fprintf(stderr, "[LAIATH] ple_mix_f32_tb: invalid args T=%d S=%d D=%d K=%d dil=%d\n",
                     n_tokens, n_streams, dim, conv_k, dilation);
        return -4;
    }
    try {
        auto& q = get_queue();
        const int H = (conv_k - 1) * dilation;
        ple_gate_norm<PLE_WG>(q, key_x, value, hidden, norm_key, norm_query, norm_conv,
                              gate_scratch, n_tokens, n_streams, dim, eps);
        const int rc = ple_conv_out_tb(q, key_x, value, gate_scratch, conv_w_f16, conv_state, hidden,
                                       n_tokens, n_streams, dim, conv_k, dilation);
        if (rc != 0) return rc;
        ple_state_update(q, key_x, conv_state, n_tokens, (size_t)n_streams * dim, H);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] ple_mix_f32_tb error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] ple_mix_f32_tb std error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] ple_mix_f32_tb unknown foreign exception\n");
        return -3;
    }
}
