// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ============================================================================
// markov_pruned_argmax.cpp -- WP-P16b: exact DSpark markov step with
// Cauchy-Schwarz candidate pruning.
//
// Replaces, for ONE markov step (dspark.rs markov loop), the sequence
//     laiath_esimd_matvec_bf16(w2[vocab x 256], h) -> bias[vocab]
//     laiath_scaled_add(base_row, bias, 1.0f, vocab)       (in place)
//     laiath_argmax_f32_m(base_row, vocab, 0, 0, out_id, 1)
// with a pruned evaluation that writes the SAME int32 id to `out_id` and does
// NOT modify `base_row`.
//
// Bound (WP-P16a contract, scenarios/p16_markov_bound.py `candidates`):
//   L   = max over top-20(base) of (base_s + bias_s)   -- an achieved value
//   eps = 1e-3 * (|L| + 1)
//   row v is a candidate iff  base_v + n_v * ||h|| + eps >= L,  n_v = ||W2_v||
// Every row that is not a candidate has a final value < L <= max, so it can
// neither be the argmax nor tie with it. Implementation-side inflation (does
// not change P16a's |C| beyond rounding noise): ||h|| is multiplied by
// (1 + 2^-12) to absorb the f32 rounding of the computed dot (tree depth 8,
// ~1e-6 relative) and the 1-ulp tolerance on the host-computed n_v.
//
// Bit-identity with the three-launch reference (reproduced orders):
//   * dot: laiath_esimd_matvec_bf16 at ncols=256 selects
//     submit_esimd_matvec_bf16<ROWS=4, VL=256, K_SPLIT=1>
//     (esimd_elementwise_int4.cpp:377-378): ONE VL iteration per row,
//     w_f/in_f built from 4 x block_load<uint16_t,64> + <<16, then
//     `reduce<float>(w_f * in_f, std::plus<>())` (ESIMD halving tree
//     128,64,...,1 -- math.hpp reduce_single). `markov_dot_f` below is the same
//     source expression on the same types. The reference then adds that dot
//     into an 8-wide zero accumulator and tree-reduces it; x + 0.0f == x for
//     every x except -0.0f (-> +0.0f), which compares equal, so no id can
//     change.
//   * add: kernel_scaled_add computes dst + 1.0f*src == fl(base + bias)
//     (scale is exactly 1, so mul/fma give the same single rounding).
//   * argmax: laiath_argmax_f32_m returns the LOWEST index among elements equal
//     (==) to the row max; per-thread init (-inf, 0) means an all -inf row
//     yields 0; NaN never wins (`>` and `==` are false). Every reduction here
//     uses the same (value desc, index asc) order with the same (-inf, 0) init.
//   * a non-finite L / ||h|| (or cap <= 0) forces dense mode: every row is a
//     candidate, i.e. the full matvec + argmax, on device, no host sync.
//
// Launches (all on get_queue(), in order, no host sync):
//   K1 topk_partial : 16-thread WGs, 1024 base floats/thread -> per-thread
//                     top-20 -> per-WG top-20 (SLM) -> scratch
//   K2 threshold    : 1 WG x 32 threads: global top-20 of the K1 partials,
//                     20 exact dots -> L, ||h||, eps, dense flag -> header
//   K3 eval         : 16-thread WGs, 128 rows/thread: candidate mask from
//                     base + bound, exact dot for each candidate (4 rows in
//                     flight), running argmax -> per-WG (SLM) -> scratch
//   K4 final        : 1 thread: reduce K3 partials -> *out_id, |C| -> header
//
// Scratch layout (bytes, see laiath_markov_pruned_scratch_bytes):
//   [0, 64)          header: u32[0]=L f32 bits, [1]=hs f32 bits, [2]=eps f32
//                    bits, [3]=dense flag, [4]=|C| (rows evaluated), rest 0
//   [64, +4096)      K1 partial values  f32[K1_MAX_WG * SLOT]
//   [.., +4096)      K1 partial ids     i32[K1_MAX_WG * SLOT]
//   then 3 x round64(4 * n3wg): K3 partial values f32, ids i32, counts i32
// The header is a documented diagnostic surface (tests read |C| from it).
// ============================================================================

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdio>
#include <cstdint>
#include <cstddef>
#include <limits>
#include "ffi.h"

namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;
using esimd::simd_mask;

extern sycl::queue& get_queue();

namespace markov_prune {

constexpr int RANK      = 256;
constexpr int TOPN      = 20;
constexpr int SLOT      = 32;     // top-N slot stride (TOPN padded to 32)
constexpr int K1_CHUNK  = 1024;   // base floats per K1 thread
constexpr int K1_WG     = 16;
constexpr int K1_MAX_WG = 32;     // K2 merges <= 32 partials -> vocab <= 524288
constexpr int K2_WG     = 32;
constexpr int K3_SLICE  = 128;    // rows per K3 thread
constexpr int K3_WG     = 16;
constexpr int K3_BATCH  = 4;      // candidate rows in flight per thread
constexpr int MAX_VOCAB = K1_CHUNK * K1_WG * K1_MAX_WG;

constexpr size_t HDR_BYTES = 64;
constexpr size_t OFF_K1V   = HDR_BYTES;
constexpr size_t OFF_K1I   = OFF_K1V + sizeof(float) * K1_MAX_WG * SLOT;
constexpr size_t OFF_K3    = OFF_K1I + sizeof(int) * K1_MAX_WG * SLOT;

inline size_t round64(size_t b) { return (b + 63) / 64 * 64; }
inline int n1wg_for(int vocab) { return (vocab + K1_CHUNK * K1_WG - 1) / (K1_CHUNK * K1_WG); }
inline int n3wg_for(int vocab) {
    const int nthr = (vocab + K3_SLICE - 1) / K3_SLICE;
    return (nthr + K3_WG - 1) / K3_WG;
}
inline size_t k3_region(int vocab) { return round64(sizeof(float) * (size_t)n3wg_for(vocab)); }

// bf16 row/vector -> f32, exactly as submit_esimd_matvec_bf16 builds w_f/in_f.
ESIMD_INLINE simd<float, RANK> bf16x256_to_f32(simd<uint16_t, RANK> raw) {
    simd<float, RANK> f;
#pragma unroll
    for (int c = 0; c < RANK / 64; c++) {
        simd<uint32_t, 64> bits = raw.template select<64, 1>(c * 64);
        bits = bits << 16;
        f.template select<64, 1>(c * 64) = bits.template bit_cast_view<float>();
    }
    return f;
}

ESIMD_INLINE simd<uint16_t, RANK> load_bf16x256(const uint16_t* p) {
    simd<uint16_t, RANK> raw;
#pragma unroll
    for (int c = 0; c < RANK / 64; c++)
        raw.template select<64, 1>(c * 64) = esimd::block_load<uint16_t, 64>(p + c * 64);
    return raw;
}

// The reference's per-row dot (one VL=256 iteration): same expression.
ESIMD_INLINE float markov_dot_f(simd<float, RANK> w_f, simd<float, RANK> in_f) {
    return esimd::reduce<float>(w_f * in_f, std::plus<>());
}

ESIMD_INLINE bool nonfinite_bits(float x) {
    const uint32_t b = sycl::bit_cast<uint32_t>(x);
    return (b & 0x7f800000u) == 0x7f800000u;   // inf or NaN (fast-math safe)
}

// Iterative top-TOPN over NC*32 values (chunk maxima + pack_mask/fbl, S-218).
// Returns values (lanes >= TOPN = -inf) and POSITIONS into `d` (lanes >= TOPN
// = 0). Positions are always valid indices into `d`. `d` is consumed.
template <int NC>
ESIMD_INLINE void top20_pos(simd<float, NC * 32>& d, simd<float, SLOT>& tv, simd<int, SLOT>& tp) {
    static_assert(NC == 8 || NC == 16 || NC == 32, "pack_mask needs 8/16/32");
    constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
    simd<float, NC> cm;
#pragma unroll
    for (int c = 0; c < NC; c++)
        cm[c] = esimd::hmax<float>(simd<float, 32>(d.template select<32, 1>(c * 32)));
    tv = NEG_INF;
    tp = 0;
    simd<int, 32> lane(0, 1);
#pragma unroll
    for (int k = 0; k < TOPN; k++) {
        const float m = esimd::hmax<float>(cm);
        const uint32_t cb = esimd::pack_mask(cm == m);
        if (cb == 0) break;                         // NaN-only remainder
        const int c = (int)esimd::fbl(cb);
        simd<float, 32> ch = d.template select<32, 1>(c * 32);
        const uint32_t pb = esimd::pack_mask(ch == m);
        if (pb == 0) break;
        const int p = (int)esimd::fbl(pb);
        tv[k] = m;
        tp[k] = c * 32 + p;
        ch.merge(simd<float, 32>(NEG_INF), lane == p);
        d.template select<32, 1>(c * 32) = ch;
        cm[c] = esimd::hmax<float>(ch);
    }
}

}  // namespace markov_prune

using namespace markov_prune;

extern "C" LAIATH_API
size_t laiath_markov_pruned_scratch_bytes(int vocab, int /*cap*/)
{
    if (vocab <= 0) return 0;
    return OFF_K3 + 3 * k3_region(vocab);
}

extern "C" LAIATH_API
int laiath_markov_pruned_argmax(
    const float* base_row, const uint16_t* w2_bf16, const float* w2_bound,
    const uint16_t* h_bf16, int vocab, int rank, int bound_kind, int cap,
    int* out_id, void* scratch)
{
    if (!base_row || !w2_bf16 || !w2_bound || !h_bf16 || !out_id || !scratch) {
        std::fprintf(stderr, "[LAIATH] markov_pruned_argmax: null pointer\n");
        return -1;
    }
    if (rank != RANK || vocab <= 0 || vocab > MAX_VOCAB) {
        std::fprintf(stderr, "[LAIATH] markov_pruned_argmax: unsupported vocab=%d rank=%d "
                     "(need rank=256, 0<vocab<=%d)\n", vocab, rank, MAX_VOCAB);
        return -1;
    }
    if (bound_kind != 0) {
        std::fprintf(stderr, "[LAIATH] markov_pruned_argmax: bound_kind=%d not implemented "
                     "(P16a chose cs=0)\n", bound_kind);
        return -1;
    }
    try {
        auto& q = get_queue();
        const int n1wg = n1wg_for(vocab);
        const int n3wg = n3wg_for(vocab);
        uint8_t* sb = static_cast<uint8_t*>(scratch);
        uint32_t* hdr = reinterpret_cast<uint32_t*>(sb);
        float* k1v = reinterpret_cast<float*>(sb + OFF_K1V);
        int*   k1i = reinterpret_cast<int*>(sb + OFF_K1I);
        const size_t r3 = k3_region(vocab);
        float* k3v = reinterpret_cast<float*>(sb + OFF_K3);
        int*   k3i = reinterpret_cast<int*>(sb + OFF_K3 + r3);
        int*   k3c = reinterpret_cast<int*>(sb + OFF_K3 + 2 * r3);
        const int force_dense = cap <= 0 ? 1 : 0;

        // ---- K1: per-WG top-20 of base_row --------------------------------
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>((size_t)n1wg * K1_WG, K1_WG),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
                esimd::slm_init<K1_WG * SLOT * 8>();     // vals | ids
                const int tid = (int)it.get_local_id(0);
                const int wg  = (int)it.get_group(0);
                const int start = (wg * K1_WG + tid) * K1_CHUNK;

                simd<float, K1_CHUNK> d;
                if (start + K1_CHUNK <= vocab) {
#pragma unroll
                    for (int c = 0; c < K1_CHUNK / 128; c++)
                        d.template select<128, 1>(c * 128) =
                            esimd::block_load<float, 128>(base_row + start + c * 128);
                } else {
                    simd<uint32_t, 32> lane(0, 1);
#pragma unroll
                    for (int c = 0; c < K1_CHUNK / 32; c++) {
                        const int off = start + c * 32;
                        simd<float, 32> t(NEG_INF);
                        if (off + 32 <= vocab) {
                            t = esimd::block_load<float, 32>(base_row + off);
                        } else if (off < vocab) {
                            simd_mask<32> m = (lane + (uint32_t)off) < (uint32_t)vocab;
                            simd<float, 32> g = esimd::gather<float, 32>(
                                base_row + off, lane * (uint32_t)sizeof(float), m);
                            t.merge(g, m);
                        }
                        d.template select<32, 1>(c * 32) = t;
                    }
                }

                simd<float, SLOT> tv;
                simd<int, SLOT> tp;
                top20_pos<K1_CHUNK / 32>(d, tv, tp);
                simd<int, SLOT> ids = tp + start;
                ids = esimd::min<int>(ids, simd<int, SLOT>(vocab - 1));  // tail -inf picks

                esimd::slm_block_store<float, SLOT>(tid * SLOT * 4, tv);
                esimd::slm_block_store<int, SLOT>(K1_WG * SLOT * 4 + tid * SLOT * 4, ids);
                esimd::barrier();

                if (tid == 0) {
                    simd<float, K1_WG * SLOT> dv;
#pragma unroll
                    for (int c = 0; c < K1_WG * SLOT / 64; c++)
                        dv.template select<64, 1>(c * 64) =
                            esimd::slm_block_load<float, 64>(c * 64 * 4);
                    simd<float, SLOT> wv;
                    simd<int, SLOT> wp;
                    top20_pos<K1_WG * SLOT / 32>(dv, wv, wp);
                    simd<uint32_t, SLOT> boff =
                        simd<uint32_t, SLOT>(wp) * 4u + (uint32_t)(K1_WG * SLOT * 4);
                    simd<int, SLOT> wid = esimd::slm_gather<int, SLOT>(boff);
                    esimd::block_store<float, SLOT>(k1v + wg * SLOT, wv);
                    esimd::block_store<int, SLOT>(k1i + wg * SLOT, wid);
                }
            });
        });

        // ---- K2: global top-20 -> L, ||h||, eps, dense ---------------------
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(K2_WG, K2_WG),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
                esimd::slm_init<SLOT * 8>();             // ids | vals
                const int tid = (int)it.get_local_id(0);
                const simd<float, RANK> in_f = bf16x256_to_f32(load_bf16x256(h_bf16));

                if (tid == 0) {
                    simd<float, K1_MAX_WG * SLOT> d(NEG_INF);
                    for (int p = 0; p < n1wg; p++)
                        d.template select<SLOT, 1>(p * SLOT) =
                            esimd::block_load<float, SLOT>(k1v + p * SLOT);
                    simd<float, SLOT> tv;
                    simd<int, SLOT> tp;
                    top20_pos<K1_MAX_WG>(d, tv, tp);
                    simd<int, SLOT> ids = esimd::gather<int, SLOT>(
                        k1i, simd<uint32_t, SLOT>(tp) * 4u);
                    ids = esimd::max<int>(esimd::min<int>(ids, simd<int, SLOT>(vocab - 1)),
                                          simd<int, SLOT>(0));
                    esimd::slm_block_store<int, SLOT>(0, ids);
                    esimd::slm_block_store<float, SLOT>(SLOT * 4, simd<float, SLOT>(NEG_INF));
                }
                esimd::barrier();

                if (tid < TOPN) {
                    simd<int, SLOT> ids = esimd::slm_block_load<int, SLOT>(0);
                    const int id = ids[tid];
                    const float dot = markov_dot_f(
                        bf16x256_to_f32(load_bf16x256(w2_bf16 + (size_t)id * RANK)), in_f);
                    const float v = base_row[id] + dot;
                    simd<float, 1> sv = v;
                    esimd::slm_block_store<float, 1>(SLOT * 4 + tid * 4, sv);
                }
                esimd::barrier();

                if (tid == 0) {
                    simd<float, SLOT> vv = esimd::slm_block_load<float, SLOT>(SLOT * 4);
                    float L = NEG_INF;
#pragma unroll
                    for (int j = 0; j < TOPN; j++) {
                        const float x = vv[j];
                        if (x > L) L = x;
                    }
                    const float ss = esimd::reduce<float>(in_f * in_f, std::plus<>());
                    const float hs = esimd::sqrt(ss) * (1.0f + 1.0f / 4096.0f);
                    const float eps = 1e-3f * (esimd::abs(L) + 1.0f);
                    const int dense = (force_dense || nonfinite_bits(L) || nonfinite_bits(hs)
                                       || nonfinite_bits(eps)) ? 1 : 0;
                    simd<uint32_t, 16> hv(0u);
                    hv[0] = sycl::bit_cast<uint32_t>(L);
                    hv[1] = sycl::bit_cast<uint32_t>(hs);
                    hv[2] = sycl::bit_cast<uint32_t>(eps);
                    hv[3] = (uint32_t)dense;
                    esimd::block_store<uint32_t, 16>(hdr, hv);
                }
            });
        });

        // ---- K3: candidate mask + exact dots + running argmax --------------
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>((size_t)n3wg * K3_WG, K3_WG),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
                esimd::slm_init<K3_WG * 12>();           // vals | ids | counts
                const int tid = (int)it.get_local_id(0);
                const int wg  = (int)it.get_group(0);
                const int r0  = (wg * K3_WG + tid) * K3_SLICE;

                float best_v = NEG_INF;
                int best_i = 0;
                int cnt = 0;
                if (r0 < vocab) {
                    simd<uint32_t, 8> hv = esimd::block_load<uint32_t, 8>(hdr);
                    const float L   = sycl::bit_cast<float>((uint32_t)hv[0]);
                    const float hs  = sycl::bit_cast<float>((uint32_t)hv[1]);
                    const float eps = sycl::bit_cast<float>((uint32_t)hv[2]);
                    const bool dense = hv[3] != 0u;

                    simd<uint32_t, K3_SLICE> lane(0, 1);
                    simd_mask<K3_SLICE> inr = (lane + (uint32_t)r0) < (uint32_t)vocab;
                    simd<float, K3_SLICE> b(NEG_INF), n(0.0f);
                    if (r0 + K3_SLICE <= vocab) {
                        b = esimd::block_load<float, K3_SLICE>(base_row + r0);
                        n = esimd::block_load<float, K3_SLICE>(w2_bound + r0);
                    } else {
                        simd<uint32_t, K3_SLICE> bo = lane * (uint32_t)sizeof(float);
                        b.merge(esimd::gather<float, K3_SLICE>(base_row + r0, bo, inr), inr);
                        n.merge(esimd::gather<float, K3_SLICE>(w2_bound + r0, bo, inr), inr);
                    }
                    simd<uint16_t, K3_SLICE> sel(0);
                    if (dense) {
                        sel.merge(simd<uint16_t, K3_SLICE>(1), inr);
                    } else {
                        simd<float, K3_SLICE> ub = b + n * hs + eps;
                        sel.merge(simd<uint16_t, K3_SLICE>(1), ub >= L);
                        sel.merge(simd<uint16_t, K3_SLICE>(0), !inr);
                    }
                    simd<uint32_t, K3_SLICE / 32> words;
#pragma unroll
                    for (int w = 0; w < K3_SLICE / 32; w++) {
                        simd<uint16_t, 32> sw = sel.template select<32, 1>(w * 32);
                        words[w] = esimd::pack_mask(sw != 0);
                        cnt += (int)esimd::cbit((uint32_t)words[w]);
                    }

                    const simd<float, RANK> in_f = bf16x256_to_f32(load_bf16x256(h_bf16));
                    const uint16_t* wbase = w2_bf16 + (size_t)r0 * RANK;
                    int wi = 0;
                    uint32_t cur = words[0];
                    while (true) {
                        int ids[K3_BATCH];
                        int nb = 0;
#pragma unroll
                        for (int j = 0; j < K3_BATCH; j++) {
                            while (cur == 0 && wi < K3_SLICE / 32 - 1) {
                                wi++;
                                cur = words[wi];
                            }
                            if (cur != 0) {
                                ids[j] = wi * 32 + (int)esimd::fbl(cur);
                                cur &= cur - 1;
                                nb++;
                            } else {
                                ids[j] = -1;
                            }
                        }
                        if (nb == 0) break;
                        simd<uint16_t, RANK> raw[K3_BATCH];
#pragma unroll
                        for (int j = 0; j < K3_BATCH; j++) {
                            const int rr = ids[j] >= 0 ? ids[j] : ids[0];  // ids[0] valid
                            raw[j] = load_bf16x256(wbase + (size_t)rr * RANK);
                        }
#pragma unroll
                        for (int j = 0; j < K3_BATCH; j++) {
                            if (ids[j] >= 0) {
                                const float dot = markov_dot_f(bf16x256_to_f32(raw[j]), in_f);
                                const float v = b[ids[j]] + dot;
                                const int gi = r0 + ids[j];
                                if (v > best_v || (v == best_v && gi < best_i)) {
                                    best_v = v;
                                    best_i = gi;
                                }
                            }
                        }
                    }
                }

                {
                    simd<float, 1> sv = best_v;
                    simd<int, 1> si = best_i;
                    simd<int, 1> sc = cnt;
                    esimd::slm_block_store<float, 1>(tid * 4, sv);
                    esimd::slm_block_store<int, 1>(K3_WG * 4 + tid * 4, si);
                    esimd::slm_block_store<int, 1>(K3_WG * 8 + tid * 4, sc);
                }
                esimd::barrier();
                if (tid == 0) {
                    simd<float, K3_WG> vv = esimd::slm_block_load<float, K3_WG>(0);
                    simd<int, K3_WG> ii = esimd::slm_block_load<int, K3_WG>(K3_WG * 4);
                    simd<int, K3_WG> cc = esimd::slm_block_load<int, K3_WG>(K3_WG * 8);
                    const float m = esimd::hmax<float>(vv);
                    simd<int, K3_WG> cand(std::numeric_limits<int>::max());
                    cand.merge(ii, vv == m);
                    const int mi = esimd::hmin<int>(cand);
                    const int tc = esimd::reduce<int>(cc, std::plus<>());
                    k3v[wg] = m;
                    k3i[wg] = mi == std::numeric_limits<int>::max() ? 0 : mi;
                    k3c[wg] = tc;
                }
            });
        });

        // ---- K4: final reduce -> out_id ------------------------------------
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(1, 1),
                [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
                constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
                constexpr int IMAX = std::numeric_limits<int>::max();
                simd<uint32_t, 32> lane(0, 1);
                float m = NEG_INF;
                for (int c = 0; c < n3wg; c += 32) {
                    simd_mask<32> ok = (lane + (uint32_t)c) < (uint32_t)n3wg;
                    simd<float, 32> v(NEG_INF);
                    v.merge(esimd::gather<float, 32>(k3v + c, lane * 4u, ok), ok);
                    const float cm = esimd::hmax<float>(v);
                    if (cm > m) m = cm;
                }
                int mi = IMAX;
                int tc = 0;
                for (int c = 0; c < n3wg; c += 32) {
                    simd_mask<32> ok = (lane + (uint32_t)c) < (uint32_t)n3wg;
                    simd<float, 32> v(NEG_INF);
                    v.merge(esimd::gather<float, 32>(k3v + c, lane * 4u, ok), ok);
                    simd<int, 32> i(IMAX);
                    i.merge(esimd::gather<int, 32>(k3i + c, lane * 4u, ok), ok);
                    simd<int, 32> cn(0);
                    cn.merge(esimd::gather<int, 32>(k3c + c, lane * 4u, ok), ok);
                    simd<int, 32> cand(IMAX);
                    cand.merge(i, (v == m) & ok);
                    const int ci = esimd::hmin<int>(cand);
                    if (ci < mi) mi = ci;
                    tc += esimd::reduce<int>(cn, std::plus<>());
                }
                out_id[0] = mi == IMAX ? 0 : mi;
                hdr[4] = (uint32_t)tc;
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] markov_pruned_argmax error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] markov_pruned_argmax error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] markov_pruned_argmax unknown foreign exception\n");
        return -3;
    }
}
