// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Muse-Glimmer m-row verify attention with the K/V of a chunk shared by all rows, paged bf16 K/V, sigmoid output
// gate, for the LGRF DLL. New symbol:
//   laiath_muse_glimmer_verify_attn_rows_gated_lgrf
// Same function, arguments, declines and part-buffer sizing as laiath_muse_glimmer_verify_attn_gated_lgrf
// (esimd_muse_glimmer_verify_attn_gated_lgrf.cpp, not edited): for each query row r in 0..m (position pos_start + r)
//   dst[r][h][d] = sigmoid(gate[r][h][d]) * softmax_j(scale * q[r][h] . K[j]) V[j], j in [lo_r, attend_r),
//   attend_r = pos_start + r + 1, lo_r = attend_r - window_len when window_len > 0 and attend_r > window_len, else 0.
// Shape served: m 1..16, 32 q heads / 2 kv heads, head_dim 128, page 64, window_len 0 or 2048, pos_start >= 0 and
// pos_start + m <= 131072, gate non-null, part_slots >= m * 32 * nchg. Anything else returns -1 before any launch.
// -2 / -3 / -4: sycl / std / foreign exception.
//
// Why a second entry: the first entry runs one phase-0 work-group per (row, chunk, kv head), so each of the m rows
// reads the whole K/V of its band on its own (time grows with m x bytes at DRAM peak at long context). Here one
// work-group serves every row of a (row group, chunk, kv head):
//   Rows are grouped by their pages-per-chunk CP_r (a row group = rows with the same CP; at most two groups, since the
//   page count of the m rows differs by at most one). Inside a group every row's chunk c_r covers the same pages
//   (window 0: p_lo_r = 0 for every row; CP 1: one page per chunk), so the group's chunk c is the page range
//   [P0 + c * CP, P0 + c * CP + CP - 1] with P0 = p_lo of the group's first row, and row r takes part as its own
//   chunk c_r = c - (p_lo_r - P0) / CP when 0 <= c_r < nch_r.
//   Phase 0 WG: 8 x S threads, S row slots of the first entry's 8 threads (2 M-tiles of 8 q heads x 4 token
//   sub-streams), serving S x P rows of one (group, chunk, kv head) in P passes of S rows; the 8 S threads of a pass
//   walk the same pages at the same time (each K / V line comes from DRAM once, the other slots hit it in L1), and
//   the row blocks of one chunk are adjacent in the grid (row block, then kv head innermost), so the next block finds
//   the chunk in L2. Shape table (measured on B70, run()): window rows and m <= 6: S 1, P 1 (one row per WG,
//   the rows of a chunk adjacent, so the chunk is read from DRAM once and from L2 by the other rows), window m = 6:
//   S 2, P 1; m >= 7 full rows: S <= 4, every row of the group in one WG. m = 1 and window m = 2 call the first entry (faster there; same
//   rows by definition).
// Per (row, chunk) the arithmetic is the first entry's, instruction for instruction: same chunk partition (geo), the
// same Q hi / lo bf16 split (computed once per row instead of once per page: same values), the same per-page DPAS /
// online softmax / alpha rescale sequence over the same ascending pages, the same fold of the 4 sub-streams in the
// same order (done in two halves of head_dim to halve the SLM, each output element folded by the same expression),
// the same partial slots, and phase 1 copied verbatim. A DPAS output element depends only on its own A row and the B
// tile, so row r is bit-equal to the first entry's row r, hence to that entry at m = 1 at position pos_start + r.
// Never reads a key at or past attend_r: each row's K gathers clamp to its own last valid token, the V 2D surface
// height ends at the row's attend_r.
// Deterministic: fixed fold orders, no atomics, each output element written by one work-item.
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
// The first entry (esimd_muse_glimmer_verify_attn_gated_lgrf.cpp, same LGRF library): m = 1 and window m = 2 calls.
extern "C" int laiath_muse_glimmer_verify_attn_gated_lgrf(
    const float* q, float* dst, float* part_out, float* part_max, float* part_lse, int part_slots,
    int m, int n_q_heads, int n_kv_heads, int head_dim, float scale, int pos_start,
    const uint16_t* kv_pool_k, const uint16_t* kv_pool_v, const int32_t* block_table,
    int page_size, int window_len, const float* gate);

namespace mgvar {
using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace exn = sycl::ext::intel::experimental::esimd;
namespace sexp = sycl::ext::oneapi::experimental;
namespace iexp = sycl::ext::intel::experimental;
using bf16 = sycl::ext::oneapi::bfloat16;

static sycl::queue& get_queue_lgrf() {
  void* ptr = laiath_get_active_queue_ptr();
  if (!ptr) {
    std::fprintf(stderr, "[LAIATH-LGRF-MGVR] FATAL: main DLL active queue is null (laiath_gpu_init not called)\n");
    std::abort();
  }
  return *reinterpret_cast<sycl::queue*>(ptr);
}

constexpr int HQ = 32, HD = 128, NKV = 2, GQ = 16, PAGE = 64, TILE = 16, NT = 8;
constexpr int SWA_WINDOW = 2048;
constexpr int M_MAX = 16;                              // verify rows per call
constexpr int MAX_ATTEND = 131072;                     // pos_start + m bound (2048 pages)
constexpr int KV_ROW_BYTES = NKV * HD * 2;             // 512 B between consecutive tokens of one kv head
#ifdef LAIATH_MG_VR_NEGATIVE_CONTROL
constexpr int SLOT_MAX = 5;                            // negative control: must fail the static_asserts in phase0_t
#else
constexpr int SLOT_MAX = 4;                            // row slots per phase-0 WG (8 threads each)
#endif
constexpr int DS_HALF = 4;                             // head-dim tiles of 16 per fold half (two halves: half the SLM)
static_assert(DS_HALF * 2 == HD / 16 && DS_HALF == 4, "fold half = 4 tiles, one per sub-stream thread");
constexpr float NEG_INF = -__builtin_inff();
constexpr float kLog2e = 1.4426950408889634f;

constexpr int MERGE_DSPLIT = 2;                        // head-dim slices per q head in the merge grid
constexpr int P2_THREADS = 4;                          // threads per merge WG
constexpr int NPART_MAX = 128;                         // partials per (row, head): the decode merge capacity
constexpr int P2_ITERS = (NPART_MAX + P2_THREADS - 1) / P2_THREADS;
constexpr int W2 = HD / MERGE_DSPLIT;                  // head-dim slice width of one merge WG
constexpr int E2 = W2 / P2_THREADS;                    // output dims per thread in the final fold
static_assert(W2 % P2_THREADS == 0 && E2 >= 2, "merge slice must give each thread >= 2 dims");
static_assert(P2_ITERS * P2_THREADS >= NPART_MAX, "merge must cover every partial");
static_assert(NPART_MAX % P2_THREADS == 0, "every merge thread loads the same number of partials");
static_assert(HQ == NKV * GQ && GQ == 16, "two 8-head M-tiles per kv head");
constexpr uint32_t P2_SLM = P2_THREADS * W2 * 4 + P2_THREADS * 2 * 4;

// Per-row geometry: a function of (pos_start + r, window) only (identical to the first entry's).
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

struct VrArgs {
  const float* q; const float* gate; const uint16_t* kp; const uint16_t* vp; const int32_t* bt;
  float* dst; float* po; float* pm; float* pl;
  int pos_start, window, row_slots; float sl2;
  int slots, passes, nrb;                              // row slots per WG, passes per WG, row blocks per chunk
  int g_r0[2], g_rows[2], g_p0[2], g_cp[2], g_nck[2];  // row groups: first row, rows, P0, CP, chunks
};

template <int S>
void phase0_t(sycl::queue& queue, const VrArgs& a) {
  constexpr int NTW = NT * S;                          // WG threads
  constexpr uint32_t SLM_O_BYTES = NTW * DS_HALF * 8 * 16 * 4;   // one fold half of every thread's O
  constexpr uint32_t SLM_META_OFF = SLM_O_BYTES;       // per thread: 8 m, 8 l
  constexpr uint32_t SLM_P0 = SLM_O_BYTES + NTW * 16 * 4;
  static_assert(S >= 1 && NTW <= 32, "phase-0 WG must fit one Xe core in the 256-GRF mode (32 threads)");
  static_assert(SLM_P0 <= 128 * 1024, "phase-0 SLM above the 128 KB WG limit");
  const int nwg = (a.g_nck[0] + a.g_nck[1]) * a.nrb * NKV;
  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)nwg * NTW), sycl::range<1>(NTW)),
        sexp::properties{iexp::grf_size<256>},
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      slm_init<SLM_P0>();
      const int wg = (int)it.get_group(0);
      const int lid = (int)it.get_local_id(0);
      const int kvh = wg & 1, gb = wg >> 1;
      const int gc = gb / a.nrb, rb = gb - gc * a.nrb;
      const int grp = gc < a.g_nck[0] ? 0 : 1;
      const int c = grp == 0 ? gc : gc - a.g_nck[0];
      const int r0 = a.g_r0[grp], nrows = a.g_rows[grp], P0 = a.g_p0[grp], cpg = a.g_cp[grp];
      const int slot = lid >> 3, l8 = lid & 7;
      const int mt = l8 >> 2, sub = l8 & 3;
      const int head0 = kvh * GQ + mt * 8;
      const int t0 = sub * TILE;
      // passes of this WG: uniform over the WG, so every thread meets every barrier
      const int rbase = rb * S * a.passes;
      const int rleft = nrows - rbase;
      const int pneed = (rleft + S - 1) / S;
      const int npass = rleft <= 0 ? 0 : (pneed < a.passes ? pneed : a.passes);

      for (int pass = 0; pass < npass; pass++) {
        const int rl = rbase + pass * S + slot;
        const int r = r0 + rl;
        bool part = false;
        Geo g;
        int cr = 0;
        if (rl < nrows) {
          g = geo(a.pos_start, r, a.window);
          cr = c - (g.p_lo - P0) / cpg;
          part = cr >= 0 && cr < g.nch;
        }
        simd<float, 8> mrun = NEG_INF;
        simd<float, 8> lrun = 0.f;
        simd<float, 8 * HD> O = 0.f;                   // [ds][m*16 + dd]
        if (part) {
          const int attend_len = g.attend, lo = g.lo;
          const float* qrow = a.q + (size_t)r * HQ * HD;
          bool started = false;                        // a tile was processed: later tiles rescale O by alpha
          // Q A tiles: qhi/qlo[ks][m*16 + k] (the first entry builds the same values inside its page loop)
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
          const int pg0 = g.p_lo + cr * g.cp;          // == P0 + c * cpg for every row of the group
          const int pg1 = (pg0 + g.cp - 1) < g.p_hi ? (pg0 + g.cp - 1) : g.p_hi;
          for (int page = pg0; page <= pg1; page++) {
            const int blk = a.bt[page];
            const int vr = attend_len - page * PAGE;   // valid rows from this page on (>= 1)
            if (t0 < vr && page * PAGE + t0 + TILE - 1 >= lo) {
              simd<int, 16> idx(0, 1);
              const int j0 = page * PAGE + t0;
              const int nv = (vr - t0) < TILE ? (vr - t0) : TILE;
              const uint16_t* kb = a.kp + ((size_t)blk * PAGE * NKV + kvh) * HD;
              const uint16_t* vb = a.vp + ((size_t)blk * PAGE * NKV + kvh) * HD;
              // K B tiles by gather: lane = token (clamped to the row's last valid token)
              simd<int, 16> rows = min(idx, nv - 1) + t0;
              simd<uint32_t, 16> offs = simd<uint32_t, 16>(rows) * (uint32_t)KV_ROW_BYTES;
              simd<float, 128> Sc = 0.f;
#pragma unroll
              for (int ks = 0; ks < 8; ks++) {
                simd<uint32_t, 128> kr = exn::lsc_gather<uint32_t, 8, exn::lsc_data_size::u32,
                    exn::cache_hint::cached, exn::cache_hint::cached, 16, uint32_t>(
                    (const uint32_t*)kb, offs + (uint32_t)(ks * 32));
                simd<bf16, 256> Bk = kr.template bit_cast_view<bf16>();
                Sc = xmx::dpas<8, 8, float, float, bf16, bf16>(Sc, Bk, simd<bf16, 128>(qhi.template select<128, 1>(ks * 128)));
                Sc = xmx::dpas<8, 8, float, float, bf16, bf16>(Sc, Bk, simd<bf16, 128>(qlo.template select<128, 1>(ks * 128)));
              }
              Sc *= a.sl2;
              simd<int, 16> jpos = idx + j0;
              simd_mask<16> bad = (jpos < lo) | (jpos >= attend_len);
              simd<float, 16> ninf = NEG_INF;
#pragma unroll
              for (int m = 0; m < 8; m++) {
                simd<float, 16> row = Sc.template select<16, 1>(m * 16);
                Sc.template select<16, 1>(m * 16) = merge(ninf, row, bad);
              }
              simd<float, 8> tm;
#pragma unroll
              for (int m = 0; m < 8; m++) tm[m] = hmax<float>(simd<float, 16>(Sc.template select<16, 1>(m * 16)));
              simd<float, 8> nm = max(mrun, tm);
              simd<float, 8> msafe = merge(simd<float, 8>(0.f), nm, nm == NEG_INF);
              simd<float, 8> alpha = exp2(mrun - msafe);
              simd<float, 128> P;
              simd<float, 8> rs;
#pragma unroll
              for (int m = 0; m < 8; m++) {
                simd<float, 16> e = exp2(simd<float, 16>(Sc.template select<16, 1>(m * 16)) - (float)msafe[m]);
                P.template select<16, 1>(m * 16) = e;
                rs[m] = sum<float>(e);
              }
              lrun = lrun * alpha + rs;
              mrun = nm;
              if (started) {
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
        }
        // ---- fold the 4 sub-streams of each (slot, M-tile) in SLM, fixed order, two halves of head_dim; every
        // thread stores (empty ones: O 0, m -inf, l 0), every thread meets every barrier
        const int cs = l8 & 3, mt2 = l8 >> 2;
        const int tb = slot * 8 + mt2 * 4;             // first sub-stream thread of this (slot, M-tile)
        float* po = a.po + (size_t)r * a.row_slots * HD;
        const int hb = kvh * GQ + mt2 * 8;
        simd<float, 8> M, L;
        simd<float, 8> w[4];
#pragma unroll
        for (int half = 0; half < 2; half++) {
#pragma unroll
          for (int dl = 0; dl < DS_HALF; dl++)
            slm_block_store<float, 128>((uint32_t)((lid * DS_HALF + dl) * 128 * 4),
                                        O.template select<128, 1>((half * DS_HALF + dl) * 128));
          if (half == 0) {
            slm_block_store<float, 8>(SLM_META_OFF + (uint32_t)lid * 64, mrun);
            slm_block_store<float, 8>(SLM_META_OFF + (uint32_t)lid * 64 + 32, lrun);
          }
          barrier();
          if (half == 0) {
            simd<float, 8> ms[4], ls[4];
#pragma unroll
            for (int s = 0; s < 4; s++) {
              ms[s] = slm_block_load<float, 8>(SLM_META_OFF + (uint32_t)(tb + s) * 64);
              ls[s] = slm_block_load<float, 8>(SLM_META_OFF + (uint32_t)(tb + s) * 64 + 32);
            }
            M = max(max(ms[0], ms[1]), max(ms[2], ms[3]));
            simd<float, 8> Ms = merge(simd<float, 8>(0.f), M, M == NEG_INF);
            L = 0.f;
#pragma unroll
            for (int s = 0; s < 4; s++) { w[s] = exp2(ms[s] - Ms); L += w[s] * ls[s]; }
          }
          if (part) {
            const int ds = half * DS_HALF + cs;
            simd<float, 128> acc = 0.f;
#pragma unroll
            for (int s = 0; s < 4; s++) {
              simd<float, 128> o = slm_block_load<float, 128>((uint32_t)(((tb + s) * DS_HALF + cs) * 128 * 4));
#pragma unroll
              for (int m = 0; m < 8; m++)
                acc.template select<16, 1>(m * 16) += o.template select<16, 1>(m * 16) * (float)w[s][m];
            }
#pragma unroll
            for (int m = 0; m < 8; m++)
              block_store<float, 16>(po + ((size_t)(hb + m) * g.nch + cr) * HD + ds * 16, acc.template select<16, 1>(m * 16));
          }
          barrier();
        }
        if (part && cs == 0) {
          float* pm = a.pm + (size_t)r * a.row_slots;
          float* pl = a.pl + (size_t)r * a.row_slots;
#pragma unroll
          for (int m = 0; m < 8; m++) {
            pm[(size_t)(hb + m) * g.nch + cr] = M[m];
            pl[(size_t)(hb + m) * g.nch + cr] = L[m];
          }
        }
      }
    });
  });
}

void phase0(sycl::queue& queue, const VrArgs& a) {
  switch (a.slots) {
    case 1: phase0_t<1>(queue, a); break;
    case 2: phase0_t<2>(queue, a); break;
    case 3: phase0_t<3>(queue, a); break;
    default: phase0_t<SLOT_MAX>(queue, a); break;
  }
}

// Phase 1: the first entry's merge, unchanged.
void phase1(sycl::queue& queue, const VrArgs& a, int m) {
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
  // ---- argument guards (the first entry's): -1 = declined, nothing launched, nothing written
  if (m < 1 || m > M_MAX) return -1;
  if (n_q_heads != HQ || n_kv_heads != NKV || head_dim != HD || page_size != PAGE) return -1;
  if (window_len != 0 && window_len != SWA_WINDOW) return -1;
  if (!q || !dst || !part_out || !part_max || !part_lse || !kv_pool_k || !kv_pool_v || !block_table || !gate) return -1;
  if (!aligned(q, 16) || !aligned(gate, 16) || !aligned(dst, 16) || !aligned(part_out, 16)) return -1;
  if (!aligned(part_max, 4) || !aligned(part_lse, 4)) return -1;
  if (!aligned(kv_pool_v, 64) || !aligned(kv_pool_k, 4)) return -1;
  if (pos_start < 0 || pos_start > MAX_ATTEND - m) return -1;
  int nchg = 0;
  for (int r = 0; r < m; r++) {
    const Geo g = geo(pos_start, r, window_len);
    if (g.nch < 1 || g.nch > NPART_MAX) return -1;
    nchg = g.nch > nchg ? g.nch : nchg;
  }
  const long long need = (long long)m * HQ * nchg;
  if (part_slots < 0 || need > (long long)part_slots) return -1;
  if (m == 1 || (window_len != 0 && m == 2))
    return laiath_muse_glimmer_verify_attn_gated_lgrf(q, dst, part_out, part_max, part_lse, part_slots, m, n_q_heads,
        n_kv_heads, head_dim, scale, pos_start, kv_pool_k, kv_pool_v, block_table, page_size, window_len, gate);
  VrArgs a;
  a.q = q; a.gate = gate; a.kp = kv_pool_k; a.vp = kv_pool_v; a.bt = block_table;
  a.dst = dst; a.po = part_out; a.pm = part_max; a.pl = part_lse;
  a.pos_start = pos_start; a.window = window_len; a.row_slots = HQ * nchg;
  a.sl2 = scale * kLog2e;
  // ---- row groups by CP (rows are in ascending position, CP is non-decreasing in r and changes at most once)
  int ng = 0;
  for (int r = 0; r < m; r++) {
    const Geo g = geo(pos_start, r, window_len);
    if (ng == 0 || g.cp != a.g_cp[ng - 1]) {
      if (ng == 2) return -1;                          // a third CP inside one block: cannot happen, declined
      a.g_r0[ng] = r; a.g_rows[ng] = 0; a.g_p0[ng] = g.p_lo; a.g_cp[ng] = g.cp; a.g_nck[ng] = 0;
      ng++;
    }
    const int k = ng - 1;
    if ((g.p_lo - a.g_p0[k]) % g.cp != 0) return -1;   // chunk pages not shared: cannot happen, declined
    const int ext = (g.p_lo - a.g_p0[k]) / g.cp + g.nch;
    a.g_rows[k]++;
    a.g_nck[k] = ext > a.g_nck[k] ? ext : a.g_nck[k];
  }
  if (ng == 1) { a.g_r0[1] = m; a.g_rows[1] = 0; a.g_p0[1] = 0; a.g_cp[1] = 1; a.g_nck[1] = 0; }
  // ---- WG shape (every shape gives the same rows; picked by the B70 bench, see the header)
  const int rmax = a.g_rows[0] > a.g_rows[1] ? a.g_rows[0] : a.g_rows[1];
  if (window_len != 0 && m == 6) {
    a.slots = 2; a.passes = 1;                         // two rows per WG (one row per WG is 2 % slower here)
  } else if (window_len != 0 || m <= 6) {
    a.slots = 1; a.passes = 1;                         // one row per WG, the rows of a chunk adjacent in the grid
  } else {
    const int np = (rmax + SLOT_MAX - 1) / SLOT_MAX;
    a.slots = (rmax + np - 1) / np;                    // balanced: m 7 -> 4 + 3, m 8 -> 4 + 4, m 16 -> 4 x 4
    a.passes = np;                                     // every row of the group in one WG
  }
  a.nrb = (rmax + a.slots * a.passes - 1) / (a.slots * a.passes);
  try {
    auto& queue = get_queue_lgrf();
    phase0(queue, a);
    phase1(queue, a, m);   // in-order queue: phase 1 sees every partial of phase 0
    return 0;
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "[LAIATH-LGRF] muse_glimmer_verify_attn_rows_gated error: %s\n", e.what());
    return -2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[LAIATH-LGRF] muse_glimmer_verify_attn_rows_gated error: %s\n", e.what());
    return -3;
  } catch (...) {
    std::fprintf(stderr, "[LAIATH-LGRF] muse_glimmer_verify_attn_rows_gated unknown foreign exception\n");
    return -4;
  }
}

}  // namespace mgvar

// Verify entry (muse_glimmer/layer.rs, Verify mode attention, m >= 2). Same arguments and part-buffer sizing as
// laiath_muse_glimmer_verify_attn_gated_lgrf; rows bit-equal to that entry's rows.
extern "C" LAIATH_LGRF_API
int laiath_muse_glimmer_verify_attn_rows_gated_lgrf(
    const float* q, float* dst, float* part_out, float* part_max, float* part_lse, int part_slots,
    int m, int n_q_heads, int n_kv_heads, int head_dim, float scale, int pos_start,
    const uint16_t* kv_pool_k, const uint16_t* kv_pool_v, const int32_t* block_table,
    int page_size, int window_len, const float* gate)
{
  return mgvar::run(q, dst, part_out, part_max, part_lse, part_slots, m, n_q_heads, n_kv_heads, head_dim, scale,
                    pos_start, kv_pool_k, kv_pool_v, block_table, page_size, window_len, gate);
}
