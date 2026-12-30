// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Muse-Glimmer single-token decode attention, paged bf16 K/V, sigmoid output gate, for the LGRF DLL
// (kernel_optimizer run mg-s1p-r2-attn-a, node 2, config MERGE_DSPLIT 2 / P2_THREADS 4 / CHUNK_PAGES 1 /
// V_EARLY 0, Q as a bf16 hi + lo pair; the sweep switches are fixed to that config here).
// New symbols:
//   laiath_muse_glimmer_decode_attn_gated_lgrf          (argument list of
//       laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged_gated, sdp_decode_multiq_v2_lgrf.cpp)
//   laiath_muse_glimmer_decode_attn_gated_lgrf_span     (same, plus the shortest attended span to serve;
//       the reference / R2R tests and the crossover bench call it with min_span 1)
// dst[h][d] = sigmoid(gate[h][d]) * softmax_j(scale * q[h] . K[j]) V[j], j in [lo, attend_len),
//   attend_len = pos_start + 1, lo = attend_len - window_len when window_len > 0 and attend_len > window_len,
//   else 0 (the band of the existing entry: key kept iff q_pos - k_pos < window_len).
// Shape served: seq_q 1, 32 q heads / 2 kv heads (GQA 16), head_dim 128, page 64, window_len 0 or 2048,
// attend_len 1..8192 (at most 128 pages, the merge capacity), gate non-null. Anything else returns 1 before any
// launch; an attended span (attend_len - lo) shorter than the crossover returns 2 before any launch (the existing
// kernel is faster there). On a non-zero return nothing is written: the caller runs the existing entries.
// Pool layout as the existing paged entry: element (row, kv head, d) at (row * 2 + kv head) * 128 + d,
// row = block_table[pos / 64] * 64 + pos % 64; the caller pre-offsets the pools to the layer (fa_layer_rank unused).
//
// Phase 0: WG per (page, kv head), 8 threads = 2 M-tiles (8 q heads) x 4 token sub-streams (16 tokens each).
//   QK^T on XMX (Q hi + lo bf16 A tiles, K gathered as the VNNI B tile), fp32 exp2 online softmax, PV on XMX
//   (P bf16 A tile, V as a 2D-VNNI B tile); the 4 sub-streams fold in SLM in a fixed order; one partial
//   (o[128], m, l) per (q head, page) goes to part_out / part_max / part_lse at slot (head * nch + page_idx).
// Phase 1: WG per (q head, half of head_dim), 4 threads; each thread loads its partials (strided by 4) first,
//   folds them, the 4 threads fold in SLM in fixed order, then o / L * sigmoid(gate).
// Never reads a key at or past attend_len: K gathers clamp the token to attend_len - 1, the V 2D surface height
// ends at attend_len (rows past it load as zero) and every such token has p = 0.
// part_* need 32 * nch slots (nch <= 128, so 4096 slots: part_out 4096 * 128 floats).
// Deterministic: fixed fold orders, no atomics; each output element written by one work-item.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/common.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>

#if defined(_WIN32)
  #define LAIATH_LGRF_API __declspec(dllexport)
#else
  #define LAIATH_LGRF_API __attribute__((visibility("default")))
#endif

extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);

namespace mgdag {
using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace exn = sycl::ext::intel::experimental::esimd;
namespace sexp = sycl::ext::oneapi::experimental;
namespace iexp = sycl::ext::intel::experimental;
using bf16 = sycl::ext::oneapi::bfloat16;

static sycl::queue& get_queue_lgrf() {
  void* ptr = laiath_get_active_queue_ptr();
  if (!ptr) {
    std::fprintf(stderr, "[LAIATH-LGRF-MGDA] FATAL: main DLL active queue is null (laiath_gpu_init not called)\n");
    std::abort();
  }
  return *reinterpret_cast<sycl::queue*>(ptr);
}

constexpr int HQ = 32, HD = 128, NKV = 2, GQ = 16, PAGE = 64, TILE = 16, NT = 8;
constexpr int SWA_WINDOW = 2048;
constexpr int MAX_ATTEND = 8192;
// Shortest attended span (keys) this kernel serves; shorter spans return 2. Measured on B70 (device-bound loop: a
// 64 MB filler launch before every call, filler-only time subtracted), us per call existing gated entry vs this one:
//   window 2048: span 1 5.79 vs 7.17, 4 6.48 vs 7.20, 8 7.41 vs 7.17, 16 9.35 vs 7.22, 64 21.70 vs 7.44,
//                1024 39.61 vs 8.59, 2048 (context 8101) 74.67 vs 13.06;
//   window 0:    span 1 7.96 vs 7.14, 64 14.73 vs 7.42, 1024 16.55 vs 8.61, 8101 180.12 vs 26.13.
// The existing entry wins only at window-2048 spans below 8.
constexpr int MIN_SPAN_DEFAULT = 8;
constexpr int KV_ROW_BYTES = NKV * HD * 2;             // 512 B between consecutive tokens of one kv head
constexpr uint32_t SLM_O_BYTES = NT * 8 * HD * 4;      // 32768
constexpr uint32_t SLM_META_OFF = SLM_O_BYTES;         // per thread: 8 m, 8 l
constexpr uint32_t SLM_P0 = SLM_O_BYTES + NT * 16 * 4;
constexpr float NEG_INF = -__builtin_inff();
constexpr float kLog2e = 1.4426950408889634f;

constexpr int MERGE_DSPLIT = 2;                        // head-dim slices per q head in the merge grid
constexpr int P2_THREADS = 4;                          // threads per merge WG
constexpr int NPART_MAX = MAX_ATTEND / PAGE;           // 128 partials per head (one per page)
constexpr int P2_ITERS = (NPART_MAX + P2_THREADS - 1) / P2_THREADS;
constexpr int W2 = HD / MERGE_DSPLIT;                  // head-dim slice width of one merge WG
constexpr int E2 = W2 / P2_THREADS;                    // output dims per thread in the final fold
static_assert(W2 % P2_THREADS == 0 && E2 >= 2, "merge slice must give each thread >= 2 dims");
static_assert(P2_ITERS * P2_THREADS >= NPART_MAX, "merge must cover every partial");
constexpr uint32_t P2_SLM = P2_THREADS * W2 * 4 + P2_THREADS * 2 * 4;

struct MgArgs {
  const float* q; const float* gate; const uint16_t* kp; const uint16_t* vp; const int32_t* bt;
  float* dst; float* po; float* pm; float* pl;
  int attend_len, lo, p_lo, p_hi, nch; float sl2;
};

void phase0(sycl::queue& queue, const MgArgs& a) {
  const int nwg = a.nch * NKV;
  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)nwg * NT), sycl::range<1>(NT)),
        sexp::properties{iexp::grf_size<256>},
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      slm_init<SLM_P0>();
      const int wg = (int)it.get_group(0);
      const int lid = (int)it.get_local_id(0);
      const int kvh = wg & 1, c = wg >> 1;
      const int mt = lid >> 2, sub = lid & 3;
      const int head0 = kvh * GQ + mt * 8;
      const int attend_len = a.attend_len, lo = a.lo, nch = a.nch;

      simd<float, 8> mrun = NEG_INF;
      simd<float, 8> lrun = 0.f;
      simd<float, 8 * HD> O = 0.f;                     // [ds][m*16 + dd]

      // block-table entry first: its latency hides under the Q prologue (c < nch, so page <= p_hi)
      const int page = a.p_lo + c;
      const int blk = a.bt[page];
      const int vr = attend_len - page * PAGE;         // valid rows of this page (>= 1)
      const int t0 = sub * TILE;
      // the sub-stream's 16-token tile holds at least one key in [lo, attend_len)
      if (t0 < vr && page * PAGE + t0 + TILE - 1 >= lo) {
        // Q A tiles: qhi/qlo[ks][m*16 + k]
        simd<bf16, 8 * 128> qhi;
        simd<bf16, 8 * 128> qlo;
#pragma unroll
        for (int m = 0; m < 8; m++) {
          simd<float, HD> qr = block_load<float, HD>(a.q + (size_t)(head0 + m) * HD);
          simd<bf16, HD> hi = qr;
          simd<float, HD> hf = hi;
          simd<bf16, HD> lw = qr - hf;
#pragma unroll
          for (int ks = 0; ks < 8; ks++) {
            qhi.template select<16, 1>(ks * 128 + m * 16) = hi.template select<16, 1>(ks * 16);
            qlo.template select<16, 1>(ks * 128 + m * 16) = lw.template select<16, 1>(ks * 16);
          }
        }
        simd<int, 16> idx(0, 1);
        const int j0 = page * PAGE + t0;
        const int nv = (vr - t0) < TILE ? (vr - t0) : TILE;
        const uint16_t* kb = a.kp + ((size_t)blk * PAGE * NKV + kvh) * HD;
        const uint16_t* vb = a.vp + ((size_t)blk * PAGE * NKV + kvh) * HD;

        // K B tiles by gather: lane = token (clamped to the last valid token), dword p = {K[tok][2p], K[tok][2p+1]}
        simd<int, 16> rows = min(idx, nv - 1) + t0;
        simd<uint32_t, 16> offs = simd<uint32_t, 16>(rows) * (uint32_t)KV_ROW_BYTES;
        simd<float, 128> S = 0.f;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
          simd<uint32_t, 128> kr = exn::lsc_gather<uint32_t, 8, exn::lsc_data_size::u32,
              exn::cache_hint::cached, exn::cache_hint::cached, 16, uint32_t>(
              (const uint32_t*)kb, offs + (uint32_t)(ks * 32));
          simd<bf16, 256> Bk = kr.template bit_cast_view<bf16>();
          S = xmx::dpas<8, 8, float, float, bf16, bf16>(S, Bk, simd<bf16, 128>(qhi.template select<128, 1>(ks * 128)));
          S = xmx::dpas<8, 8, float, float, bf16, bf16>(S, Bk, simd<bf16, 128>(qlo.template select<128, 1>(ks * 128)));
        }
        S *= a.sl2;
        simd<int, 16> jpos = idx + j0;
        simd_mask<16> bad = (jpos < lo) | (jpos >= attend_len);
        simd<float, 16> ninf = NEG_INF;
#pragma unroll
        for (int m = 0; m < 8; m++) {
          simd<float, 16> row = S.template select<16, 1>(m * 16);
          S.template select<16, 1>(m * 16) = merge(ninf, row, bad);
        }
        simd<float, 8> tm;
#pragma unroll
        for (int m = 0; m < 8; m++) tm[m] = hmax<float>(simd<float, 16>(S.template select<16, 1>(m * 16)));
        simd<float, 8> nm = max(mrun, tm);
        simd<float, 8> msafe = merge(simd<float, 8>(0.f), nm, nm == NEG_INF);
        simd<float, 8> alpha = exp2(mrun - msafe);
        simd<float, 128> P;
        simd<float, 8> rs;
#pragma unroll
        for (int m = 0; m < 8; m++) {
          simd<float, 16> e = exp2(simd<float, 16>(S.template select<16, 1>(m * 16)) - (float)msafe[m]);
          P.template select<16, 1>(m * 16) = e;
          rs[m] = sum<float>(e);
        }
        lrun = lrun * alpha + rs;
        mrun = nm;
        simd<bf16, 128> Pa = P;
        // V 2D-VNNI tiles: surface height = vr rows, so rows at or past attend_len load as zero
        exn::config_2d_mem_access<uint16_t, 16, 16, 1> pv(vb, HD * 2 - 1, vr - 1, KV_ROW_BYTES - 1, 0, t0);
#pragma unroll
        for (int ds = 0; ds < 8; ds++) {
          pv.set_x(ds * 16);
          simd<uint16_t, 256> vr1 = exn::lsc_load_2d<uint16_t, 16, 16, 1, false, true>(pv);
          simd<bf16, 256> Bv = vr1.template bit_cast_view<bf16>();
          O.template select<128, 1>(ds * 128) = xmx::dpas<8, 8, float, float, bf16, bf16>(
              simd<float, 128>(O.template select<128, 1>(ds * 128)), Bv, Pa);
        }
      }
      // ---- fold sub-streams in SLM (fixed order); every thread stores (empty ones: O 0, m -inf, l 0)
#pragma unroll
      for (int ds = 0; ds < 8; ds++)
        slm_block_store<float, 128>((uint32_t)((lid * 8 + ds) * HD * 4), O.template select<128, 1>(ds * 128));
      slm_block_store<float, 8>(SLM_META_OFF + (uint32_t)lid * 64, mrun);
      slm_block_store<float, 8>(SLM_META_OFF + (uint32_t)lid * 64 + 32, lrun);
      barrier();

      const int cs = lid & 3, mt2 = lid >> 2;
      simd<float, 8> ms[4], ls[4];
#pragma unroll
      for (int s = 0; s < 4; s++) {
        ms[s] = slm_block_load<float, 8>(SLM_META_OFF + (uint32_t)(mt2 * 4 + s) * 64);
        ls[s] = slm_block_load<float, 8>(SLM_META_OFF + (uint32_t)(mt2 * 4 + s) * 64 + 32);
      }
      simd<float, 8> M = max(max(ms[0], ms[1]), max(ms[2], ms[3]));
      simd<float, 8> Ms = merge(simd<float, 8>(0.f), M, M == NEG_INF);
      simd<float, 8> w[4];
      simd<float, 8> L = 0.f;
#pragma unroll
      for (int s = 0; s < 4; s++) { w[s] = exp2(ms[s] - Ms); L += w[s] * ls[s]; }
      const int hb = kvh * GQ + mt2 * 8;
#pragma unroll
      for (int j = 0; j < 2; j++) {
        const int ds = cs * 2 + j;
        simd<float, 128> acc = 0.f;
#pragma unroll
        for (int s = 0; s < 4; s++) {
          simd<float, 128> o = slm_block_load<float, 128>((uint32_t)(((mt2 * 4 + s) * 8 + ds) * HD * 4));
#pragma unroll
          for (int m = 0; m < 8; m++)
            acc.template select<16, 1>(m * 16) += o.template select<16, 1>(m * 16) * (float)w[s][m];
        }
#pragma unroll
        for (int m = 0; m < 8; m++)
          block_store<float, 16>(a.po + ((size_t)(hb + m) * nch + c) * HD + ds * 16, acc.template select<16, 1>(m * 16));
      }
      if (cs == 0) {
#pragma unroll
        for (int m = 0; m < 8; m++) {
          a.pm[(size_t)(hb + m) * nch + c] = M[m];
          a.pl[(size_t)(hb + m) * nch + c] = L[m];
        }
      }
    });
  });
}

void phase1(sycl::queue& queue, const MgArgs& a) {
  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)HQ * MERGE_DSPLIT * P2_THREADS), sycl::range<1>(P2_THREADS)),
        sexp::properties{iexp::grf_size<256>},
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      slm_init<P2_SLM>();
      const int wg = (int)it.get_group(0);
      const int h = wg / MERGE_DSPLIT, ds = wg % MERGE_DSPLIT;
      const int t = (int)it.get_local_id(0);
      const int nch = a.nch;
      const size_t base = (size_t)h * nch;
      // ---- every load first: gate slice, stats, partial rows (index clamped to nch - 1; those lanes get weight 0)
      simd<float, E2> g = block_load<float, E2>(a.gate + (size_t)h * HD + ds * W2 + t * E2);
      simd<int, P2_ITERS> ci = simd<int, P2_ITERS>(t, P2_THREADS);
      simd_mask<P2_ITERS> valid = ci < nch;
      simd<int, P2_ITERS> cc = min(ci, nch - 1);
      simd<uint32_t, P2_ITERS> offs = simd<uint32_t, P2_ITERS>(cc) * 4u;
      simd<float, P2_ITERS> mraw = gather<float, P2_ITERS>(a.pm + base, offs);
      simd<float, P2_ITERS> lraw = gather<float, P2_ITERS>(a.pl + base, offs);
      simd<float, W2> rows[P2_ITERS];
#pragma unroll
      for (int i = 0; i < P2_ITERS; i++) {
        int c = t + P2_THREADS * i;
        c = c < nch ? c : nch - 1;
        rows[i] = block_load<float, W2>(a.po + (base + c) * HD + ds * W2);
      }
      // ---- math
      simd<float, P2_ITERS> mm = merge(mraw, simd<float, P2_ITERS>(NEG_INF), valid);
      simd<float, P2_ITERS> ll = merge(lraw, simd<float, P2_ITERS>(0.f), valid);
      float Mt = hmax<float>(mm);
      float Ms = (Mt == NEG_INF) ? 0.f : Mt;
      simd<float, P2_ITERS> w = exp2(mm - Ms);
      float Lt = sum<float>(w * ll);
      simd<float, W2> acc = 0.f;
#pragma unroll
      for (int i = 0; i < P2_ITERS; i++) acc += rows[i] * (float)w[i];
      slm_block_store<float, W2>((uint32_t)t * W2 * 4, acc);
      simd<float, 2> mt2; mt2[0] = Mt; mt2[1] = Lt;
      slm_block_store<float, 2>(P2_THREADS * W2 * 4 + (uint32_t)t * 8, mt2);
      barrier();
      simd<float, 2 * P2_THREADS> meta = slm_block_load<float, 2 * P2_THREADS>(P2_THREADS * W2 * 4);
      simd<float, P2_THREADS> Mv = meta.template select<P2_THREADS, 2>(0);
      simd<float, P2_THREADS> Lv = meta.template select<P2_THREADS, 2>(1);
      float Mg = hmax<float>(Mv);
      float Mgs = (Mg == NEG_INF) ? 0.f : Mg;
      simd<float, P2_THREADS> wv = exp2(Mv - Mgs);
      float Lg = sum<float>(wv * Lv);
      simd<float, E2> o = 0.f;
#pragma unroll
      for (int s2 = 0; s2 < P2_THREADS; s2++)
        o += slm_block_load<float, E2>((uint32_t)(s2 * W2 * 4 + t * E2 * 4)) * (float)wv[s2];
      o = o / Lg;
      simd<float, E2> sig = 1.0f / (1.0f + exp(-g));
      block_store<float, E2>(a.dst + (size_t)h * HD + ds * W2 + t * E2, o * sig);
    });
  });
}

static bool aligned(const void* p, uintptr_t a) { return ((uintptr_t)p & (a - 1)) == 0; }

static int run(const float* q, float* dst, float* part_out, float* part_max, float* part_lse,
               int seq_q, int seq_k, int n_q_heads, int n_kv_heads, int head_dim, float scale, int pos_start,
               const uint16_t* kv_pool_k, const uint16_t* kv_pool_v, const int32_t* block_table,
               int page_size, int window_len, const float* gate, int min_span) {
  // ---- shape / argument guards: 1 = not served, nothing launched
  if (seq_q != 1 || n_q_heads != HQ || n_kv_heads != NKV || head_dim != HD || page_size != PAGE) return 1;
  if (window_len != 0 && window_len != SWA_WINDOW) return 1;
  if (!q || !dst || !part_out || !part_max || !part_lse || !kv_pool_k || !kv_pool_v || !block_table || !gate) return 1;
  // block loads of q / gate / dst / part_out rows (16 B), 2D V loads (64 B surface base), 4 B K gathers
  if (!aligned(q, 16) || !aligned(gate, 16) || !aligned(dst, 16) || !aligned(part_out, 16)) return 1;
  if (!aligned(kv_pool_v, 64) || !aligned(kv_pool_k, 4)) return 1;
  if (pos_start < 0 || pos_start >= MAX_ATTEND) return 1;
  const int attend_len = pos_start + 1;
  if (attend_len > seq_k) return 1;
  MgArgs a;
  a.attend_len = attend_len;
  a.lo = (window_len > 0 && attend_len > window_len) ? attend_len - window_len : 0;
  a.p_lo = a.lo / PAGE;
  a.p_hi = (attend_len - 1) / PAGE;
  a.nch = a.p_hi - a.p_lo + 1;
  if (a.nch < 1 || a.nch > NPART_MAX) return 1;       // merge capacity (attend_len <= 8192 already bounds it)
  // ---- 2 = span shorter than the crossover: the existing kernel is faster, nothing launched
  if (attend_len - a.lo < min_span) return 2;
  a.q = q; a.gate = gate; a.kp = kv_pool_k; a.vp = kv_pool_v; a.bt = block_table;
  a.dst = dst; a.po = part_out; a.pm = part_max; a.pl = part_lse;
  a.sl2 = scale * kLog2e;
  try {
    auto& queue = get_queue_lgrf();
    phase0(queue, a);
    phase1(queue, a);   // in-order queue: phase 1 sees every partial of phase 0
    return 0;
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[LAIATH-LGRF] muse_glimmer_decode_attn_gated error: %s\n", e.what());
    return -1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[LAIATH-LGRF] muse_glimmer_decode_attn_gated error: %s\n", e.what());
    return -2;
  } catch (...) {
    std::fprintf(stderr, "[LAIATH-LGRF] muse_glimmer_decode_attn_gated unknown foreign exception\n");
    return -3;
  }
}

}  // namespace mgdag

// Production entry (muse_glimmer/layer.rs decode_attention calls it first). Spans shorter than
// MIN_SPAN_DEFAULT (8) return 2: crossover measured on B70 against the existing gated entry (numbers at the constant).
extern "C" LAIATH_LGRF_API
int laiath_muse_glimmer_decode_attn_gated_lgrf(
    const float* q, float* dst, float* part_out, float* part_max, float* part_lse,
    int seq_q, int seq_k, int n_q_heads, int n_kv_heads, int head_dim, float scale, int pos_start,
    int q_head_per_t, int sp_blk_size, int chunk_size,
    const uint16_t* kv_pool_k, const uint16_t* kv_pool_v, const int32_t* block_table,
    int page_size, int fa_layer_rank, int window_len, const float* gate)
{
  (void)q_head_per_t; (void)sp_blk_size; (void)chunk_size; (void)fa_layer_rank;
  return mgdag::run(q, dst, part_out, part_max, part_lse, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale,
                    pos_start, kv_pool_k, kv_pool_v, block_table, page_size, window_len, gate,
                    mgdag::MIN_SPAN_DEFAULT);
}

// Same as above with an explicit shortest span (min_span <= 1 serves every span 1..8192): the reference and
// R2R tests and the crossover bench use it to reach the kernel at short spans.
extern "C" LAIATH_LGRF_API
int laiath_muse_glimmer_decode_attn_gated_lgrf_span(
    const float* q, float* dst, float* part_out, float* part_max, float* part_lse,
    int seq_q, int seq_k, int n_q_heads, int n_kv_heads, int head_dim, float scale, int pos_start,
    const uint16_t* kv_pool_k, const uint16_t* kv_pool_v, const int32_t* block_table,
    int page_size, int window_len, const float* gate, int min_span)
{
  return mgdag::run(q, dst, part_out, part_max, part_lse, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale,
                    pos_start, kv_pool_k, kv_pool_v, block_table, page_size, window_len, gate, min_span);
}
