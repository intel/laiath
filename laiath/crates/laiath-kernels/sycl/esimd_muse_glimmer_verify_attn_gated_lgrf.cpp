// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Muse-Glimmer m-row verify attention, paged bf16 K/V, sigmoid output gate, for the LGRF DLL.
// New symbol:
//   laiath_muse_glimmer_verify_attn_gated_lgrf
// For each query row r in 0..m (absolute position pos_start + r):
//   dst[r][h][d] = sigmoid(gate[r][h][d]) * softmax_j(scale * q[r][h] . K[j]) V[j], j in [lo_r, attend_r),
//   attend_r = pos_start + r + 1, lo_r = attend_r - window_len when window_len > 0 and attend_r > window_len, else 0
//   (causal inside the block: row r never reads a key past pos_start + r; same band as the decode entry).
// Shape served: m 1..16, 32 q heads / 2 kv heads (GQA 16), head_dim 128, page 64, window_len 0 or 2048,
// pos_start >= 0 and pos_start + m <= 131072 (tested to 32768), gate non-null, part_slots >= m * 32 * nchg (nchg =
// the largest chunk count of the block's rows, at most 128; so 4096 slots per row are always enough). Anything else
// returns -1 before any launch and writes nothing. -2 / -3 / -4: sycl / std / foreign exception.
// q, gate, dst: f32 [m][32][128] row-major. Pool layout as the decode entry: element (row, kv head, d) at
// (row * 2 + kv head) * 128 + d, row = block_table[pos / 64] * 64 + pos % 64; pools pre-offset to the layer.
//
// Existing entries considered:
//   laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged_gated (sdp_decode_multiq_v2_lgrf.cpp): at 32/2/128
//     it has phase-1 rows and the gated phase 2 for seq_q 1..4 only (seq_q 5..16 returns 1); widening it to 16 rows
//     is a shared-kernel change (new QLEN instantiations of a kernel other models dispatch). Rejected.
//   laiath_esimd_gqa_attention_bf16_kv_decode_multiq_chunked_paged (MTP verify) and the nsess / nsess_rows forms:
//     no sigmoid gate, not the muse decode arithmetic; nsess is one query row per session. Rejected.
//   prefill sdp entries (sdp_hd128 relbias_sink / causal paged): bf16 Q and O, block tiling over the query rows, so
//     a row's result is not shown independent of m. Rejected (the prefill path is excluded from verify).
//   laiath_muse_glimmer_decode_attn_gated_lgrf (esimd_muse_glimmer_decode_attn_gated_lgrf.cpp): seq_q 1, attend_len
//     <= 8192 (merge capacity 128 pages). Its phase 0 / phase 1 bodies are copied here verbatim and extended by a row
//     axis and a chunk of CP pages per phase-0 work-group; that file is not edited.
//
// Work split per row r (a function of attend_r and window_len only, never of m or of the other rows):
//   np_r = pages touching [lo_r, attend_r), CP_r = ceil(np_r / 128), nch_r = ceil(np_r / CP_r) <= 128.
//   Phase 0: WG per (row, chunk, kv head), 8 threads = 2 M-tiles (8 q heads) x 4 token sub-streams. A WG walks the CP_r
//     pages of its chunk in ascending order with one online softmax (the decode body per page; O is rescaled by
//     alpha from the second processed tile on). With CP_r == 1 (np_r <= 128, i.e. every sliding row and every global
//     row with attend_r <= 8192) the instruction sequence per (row, page) is the decode entry's, so the row equals
//     the decode entry's output for that position bit for bit. Partial (o, m, l) of (row, head, chunk) at slot
//     r * 32 * nchg + head * nch_r + chunk.
//   Phase 1: WG per (row, q head, half of head_dim), 4 threads: the decode merge on the row's nch_r partials.
// Never reads a key at or past attend_r: K gathers clamp the token to the page's last valid token, the V 2D surface
// height ends at attend_r and masked tokens get p = 0.
// Deterministic: fixed fold orders, no atomics, each output element written by one work-item; a row's arithmetic is
// a function of (q row, gate row, K/V, attend_r, window_len) only, so row r is bit-equal across m and run to run.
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

namespace mgvat {
using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace exn = sycl::ext::intel::experimental::esimd;
namespace sexp = sycl::ext::oneapi::experimental;
namespace iexp = sycl::ext::intel::experimental;
using bf16 = sycl::ext::oneapi::bfloat16;

static sycl::queue& get_queue_lgrf() {
  void* ptr = laiath_get_active_queue_ptr();
  if (!ptr) {
    std::fprintf(stderr, "[LAIATH-LGRF-MGVA] FATAL: main DLL active queue is null (laiath_gpu_init not called)\n");
    std::abort();
  }
  return *reinterpret_cast<sycl::queue*>(ptr);
}

constexpr int HQ = 32, HD = 128, NKV = 2, GQ = 16, PAGE = 64, TILE = 16, NT = 8;
constexpr int SWA_WINDOW = 2048;
constexpr int M_MAX = 16;                              // verify rows per call
constexpr int MAX_ATTEND = 131072;                     // pos_start + m bound (2048 pages)
constexpr int KV_ROW_BYTES = NKV * HD * 2;             // 512 B between consecutive tokens of one kv head
constexpr uint32_t SLM_O_BYTES = NT * 8 * HD * 4;      // 32768
constexpr uint32_t SLM_META_OFF = SLM_O_BYTES;         // per thread: 8 m, 8 l
constexpr uint32_t SLM_P0 = SLM_O_BYTES + NT * 16 * 4;
constexpr float NEG_INF = -__builtin_inff();
constexpr float kLog2e = 1.4426950408889634f;

constexpr int MERGE_DSPLIT = 2;                        // head-dim slices per q head in the merge grid
#ifdef LAIATH_MG_VA_NEGATIVE_CONTROL
constexpr int P2_THREADS = 3;                          // negative control: must fail the static_asserts below
#else
constexpr int P2_THREADS = 4;                          // threads per merge WG
#endif
constexpr int NPART_MAX = 128;                         // partials per (row, head): the decode merge capacity
constexpr int P2_ITERS = (NPART_MAX + P2_THREADS - 1) / P2_THREADS;
constexpr int W2 = HD / MERGE_DSPLIT;                  // head-dim slice width of one merge WG
constexpr int E2 = W2 / P2_THREADS;                    // output dims per thread in the final fold
static_assert(W2 % P2_THREADS == 0 && E2 >= 2, "merge slice must give each thread >= 2 dims");
static_assert(P2_ITERS * P2_THREADS >= NPART_MAX, "merge must cover every partial");
static_assert(NPART_MAX % P2_THREADS == 0, "every merge thread loads the same number of partials");
static_assert(HQ == NKV * GQ && GQ == 16, "two 8-head M-tiles per kv head");
constexpr uint32_t P2_SLM = P2_THREADS * W2 * 4 + P2_THREADS * 2 * 4;

// Per-row geometry: a function of (pos_start + r, window) only.
struct Geo { int attend, lo, p_lo, p_hi, cp, nch; };

static inline Geo geo(int pos_start, int r, int window) {
  Geo g;
  g.attend = pos_start + r + 1;
  g.lo = (window > 0 && g.attend > window) ? g.attend - window : 0;
  g.p_lo = g.lo / PAGE;
  g.p_hi = (g.attend - 1) / PAGE;
  const int np = g.p_hi - g.p_lo + 1;
  g.cp = (np + NPART_MAX - 1) / NPART_MAX;
  g.nch = (np + g.cp - 1) / g.cp;
  return g;
}

struct VaArgs {
  const float* q; const float* gate; const uint16_t* kp; const uint16_t* vp; const int32_t* bt;
  float* dst; float* po; float* pm; float* pl;
  int pos_start, window, nchg, row_slots; float sl2;
};

void phase0(sycl::queue& queue, const VaArgs& a, int m) {
  const int nwg = m * a.nchg * NKV;
  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)nwg * NT), sycl::range<1>(NT)),
        sexp::properties{iexp::grf_size<256>},
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      slm_init<SLM_P0>();
      const int wg = (int)it.get_group(0);
      const int lid = (int)it.get_local_id(0);
      const int kvh = wg & 1, rc = wg >> 1;
      const int r = rc / a.nchg, c = rc - r * a.nchg;
      const Geo g = geo(a.pos_start, r, a.window);
      if (c >= g.nch) return;                          // uniform over the WG, before any SLM access or barrier
      const int mt = lid >> 2, sub = lid & 3;
      const int head0 = kvh * GQ + mt * 8;
      const int attend_len = g.attend, lo = g.lo, nch = g.nch;
      const float* qrow = a.q + (size_t)r * HQ * HD;
      float* po = a.po + (size_t)r * a.row_slots * HD;
      float* pm = a.pm + (size_t)r * a.row_slots;
      float* pl = a.pl + (size_t)r * a.row_slots;

      simd<float, 8> mrun = NEG_INF;
      simd<float, 8> lrun = 0.f;
      simd<float, 8 * HD> O = 0.f;                     // [ds][m*16 + dd]
      bool started = false;                            // a tile was processed: later tiles rescale O by alpha

      const int t0 = sub * TILE;
      const int pg0 = g.p_lo + c * g.cp;
      const int pg1 = (pg0 + g.cp - 1) < g.p_hi ? (pg0 + g.cp - 1) : g.p_hi;
      for (int page = pg0; page <= pg1; page++) {
        const int blk = a.bt[page];
        const int vr = attend_len - page * PAGE;       // valid rows from this page on (>= 1)
        // the sub-stream's 16-token tile holds at least one key in [lo, attend_len)
        if (t0 < vr && page * PAGE + t0 + TILE - 1 >= lo) {
          // Q A tiles: qhi/qlo[ks][m*16 + k]
          simd<bf16, 8 * 128> qhi;
          simd<bf16, 8 * 128> qlo;
#pragma unroll
          for (int m = 0; m < 8; m++) {
            simd<float, HD> qr = block_load<float, HD>(qrow + (size_t)(head0 + m) * HD);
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
          if (started) {
            // second and later tiles of a multi-page chunk: rescale the running O (never on a CP 1 chunk, whose
            // single tile per sub-stream keeps the decode entry's instruction sequence)
#pragma unroll
            for (int ds = 0; ds < 8; ds++)
#pragma unroll
              for (int m = 0; m < 8; m++)
                O.template select<16, 1>(ds * 128 + m * 16) =
                    O.template select<16, 1>(ds * 128 + m * 16) * (float)alpha[m];
          }
          started = true;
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
          block_store<float, 16>(po + ((size_t)(hb + m) * nch + c) * HD + ds * 16, acc.template select<16, 1>(m * 16));
      }
      if (cs == 0) {
#pragma unroll
        for (int m = 0; m < 8; m++) {
          pm[(size_t)(hb + m) * nch + c] = M[m];
          pl[(size_t)(hb + m) * nch + c] = L[m];
        }
      }
    });
  });
}

void phase1(sycl::queue& queue, const VaArgs& a, int m) {
  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)m * HQ * MERGE_DSPLIT * P2_THREADS), sycl::range<1>(P2_THREADS)),
        sexp::properties{iexp::grf_size<256>},
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      slm_init<P2_SLM>();
      const int wg = (int)it.get_group(0);
      const int r = wg / (HQ * MERGE_DSPLIT);
      const int hw = wg - r * (HQ * MERGE_DSPLIT);
      const int h = hw / MERGE_DSPLIT, ds = hw % MERGE_DSPLIT;
      const int t = (int)it.get_local_id(0);
      const int nch = geo(a.pos_start, r, a.window).nch;
      const float* po = a.po + (size_t)r * a.row_slots * HD;
      const float* pm = a.pm + (size_t)r * a.row_slots;
      const float* pl = a.pl + (size_t)r * a.row_slots;
      const float* gate = a.gate + (size_t)r * HQ * HD;
      float* dst = a.dst + (size_t)r * HQ * HD;
      const size_t base = (size_t)h * nch;
      // ---- every load first: gate slice, stats, partial rows (index clamped to nch - 1; those lanes get weight 0)
      simd<float, E2> g = block_load<float, E2>(gate + (size_t)h * HD + ds * W2 + t * E2);
      simd<int, P2_ITERS> ci = simd<int, P2_ITERS>(t, P2_THREADS);
      simd_mask<P2_ITERS> valid = ci < nch;
      simd<int, P2_ITERS> cc = min(ci, nch - 1);
      simd<uint32_t, P2_ITERS> offs = simd<uint32_t, P2_ITERS>(cc) * 4u;
      simd<float, P2_ITERS> mraw = gather<float, P2_ITERS>(pm + base, offs);
      simd<float, P2_ITERS> lraw = gather<float, P2_ITERS>(pl + base, offs);
      simd<float, W2> rows[P2_ITERS];
#pragma unroll
      for (int i = 0; i < P2_ITERS; i++) {
        int c = t + P2_THREADS * i;
        c = c < nch ? c : nch - 1;
        rows[i] = block_load<float, W2>(po + (base + c) * HD + ds * W2);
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
      block_store<float, E2>(dst + (size_t)h * HD + ds * W2 + t * E2, o * sig);
    });
  });
}

static bool aligned(const void* p, uintptr_t al) { return ((uintptr_t)p & (al - 1)) == 0; }

static int run(const float* q, float* dst, float* part_out, float* part_max, float* part_lse, int part_slots,
               int m, int n_q_heads, int n_kv_heads, int head_dim, float scale, int pos_start,
               const uint16_t* kv_pool_k, const uint16_t* kv_pool_v, const int32_t* block_table,
               int page_size, int window_len, const float* gate) {
  // ---- argument guards: -1 = declined, nothing launched, nothing written
  if (m < 1 || m > M_MAX) return -1;
  if (n_q_heads != HQ || n_kv_heads != NKV || head_dim != HD || page_size != PAGE) return -1;
  if (window_len != 0 && window_len != SWA_WINDOW) return -1;
  if (!q || !dst || !part_out || !part_max || !part_lse || !kv_pool_k || !kv_pool_v || !block_table || !gate) return -1;
  // block loads of q / gate / dst / part_out rows (16 B), 2D V loads (64 B surface base), 4 B K gathers
  if (!aligned(q, 16) || !aligned(gate, 16) || !aligned(dst, 16) || !aligned(part_out, 16)) return -1;
  if (!aligned(part_max, 4) || !aligned(part_lse, 4)) return -1;
  if (!aligned(kv_pool_v, 64) || !aligned(kv_pool_k, 4)) return -1;
  if (pos_start < 0 || pos_start > MAX_ATTEND - m) return -1;
  int nchg = 0;
  for (int r = 0; r < m; r++) {
    const Geo g = geo(pos_start, r, window_len);
    if (g.nch < 1 || g.nch > NPART_MAX) return -1;    // cannot happen inside MAX_ATTEND; kept as the merge bound
    nchg = g.nch > nchg ? g.nch : nchg;
  }
  const long long need = (long long)m * HQ * nchg;
  if (part_slots < 0 || need > (long long)part_slots) return -1;
  VaArgs a;
  a.q = q; a.gate = gate; a.kp = kv_pool_k; a.vp = kv_pool_v; a.bt = block_table;
  a.dst = dst; a.po = part_out; a.pm = part_max; a.pl = part_lse;
  a.pos_start = pos_start; a.window = window_len; a.nchg = nchg; a.row_slots = HQ * nchg;
  a.sl2 = scale * kLog2e;
  try {
    auto& queue = get_queue_lgrf();
    phase0(queue, a, m);
    phase1(queue, a, m);   // in-order queue: phase 1 sees every partial of phase 0
    return 0;
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[LAIATH-LGRF] muse_glimmer_verify_attn_gated error: %s\n", e.what());
    return -2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[LAIATH-LGRF] muse_glimmer_verify_attn_gated error: %s\n", e.what());
    return -3;
  } catch (...) {
    std::fprintf(stderr, "[LAIATH-LGRF] muse_glimmer_verify_attn_gated unknown foreign exception\n");
    return -4;
  }
}

}  // namespace mgvat

// Verify entry (muse_glimmer/layer.rs, Verify mode attention). part_slots = capacity of part_max / part_lse in
// floats (part_out holds part_slots * 128 floats); m * 4096 slots serve every position.
extern "C" LAIATH_LGRF_API
int laiath_muse_glimmer_verify_attn_gated_lgrf(
    const float* q, float* dst, float* part_out, float* part_max, float* part_lse, int part_slots,
    int m, int n_q_heads, int n_kv_heads, int head_dim, float scale, int pos_start,
    const uint16_t* kv_pool_k, const uint16_t* kv_pool_v, const int32_t* block_table,
    int page_size, int window_len, const float* gate)
{
  return mgvat::run(q, dst, part_out, part_max, part_lse, part_slots, m, n_q_heads, n_kv_heads, head_dim, scale,
                    pos_start, kv_pool_k, kv_pool_v, block_table, page_size, window_len, gate);
}
