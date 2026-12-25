// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// IQ2_XXS GEMV (M=1) / small-M GEMM (M=8,16), ESIMD v4 -- consolidated best path.
//
//  y[m][n] = sum_k x[m][k] * W[n][k],  W in GGUF IQ2_XXS (SoA split: qs u32 pairs + fp16 d)
//
//  * thread = 16 output rows (DPAS N) x KS k-slice; WG = KT threads along K
//  * qs: one transposed 2D block load = 16 rows x 4 groups, lanes = rows (SoA)
//  * grid: fp16 table in SLM (256 x 16 B); a VS=4 slm_gather returns, for 16 rows,
//    the 4 VNNI dwords of 8 weights -> DPAS B rows with no byte->half conversion
//  * signs on the ALU (no second lookup): S = s7 | s7<<15, dword kp ^= (S << (15-2kp)) &
//    0x80008000, the 8th (parity) sign = cbit(s7) << 31
//  * DPAS: B = dequantized W tile, A = x (RepeatCount = min(M,8), M=16 -> 2 tiles);
//    per-group scale applied after the 2 chained DPASes (one FMA per 16 rows per m)
//  * persistent: a WG walks RB blocks of 16 rows, 2-slot ring prefetch of the weights
//  * x for the thread's K slice preloaded once as ready-made A tiles
//  * per-block K reduction through a double-buffered SLM slot (1 barrier / block)
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include "iq2_common.hpp"

using namespace sycl;
using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using fp16 = sycl::half;

constexpr int N = 4096, K = 4096;
#ifndef KT
#define KT 32
#endif
#ifndef RB
#define RB 8
#endif
#ifndef MM
#define MM 1
#endif
#ifndef D16  // d repacked as [N/16][K/256][16] (see iq2_common.hpp)
#define D16 1
#endif
#ifndef NOD
#define NOD 0
#endif
#ifndef ALOAD
#define ALOAD 0
#endif
#ifndef LSPLIT
#define LSPLIT 4
#endif
#ifndef MB4
#define MB4 0
#endif
#ifndef RSPLIT
#define RSPLIT 1
#endif
#ifndef LATE1
#define LATE1 0
#endif
#ifndef FMALAG
#define FMALAG 1
#endif
#ifndef RTREE
#define RTREE 0
#endif
#ifndef GPIPE  // groups of SLM grid gathers issued ahead (0 = inline)
#define GPIPE 0
#endif
#ifndef NOTRANS  // timing only: non-transposed 2D load (wrong layout)
#define NOTRANS 0
#endif
#ifndef SCALEB
#define SCALEB 0
#endif
#ifndef ABL
#define ABL 0  // 3 = weight loads only (timing floor)
#endif
constexpr int KS = K / KT;
constexpr int GPT = KS / 32;
constexpr int NQ = GPT / 4;
constexpr int ND = (KS + 255) / 256;
constexpr int RC = MM < 8 ? MM : 8;
constexpr int MT = (MM + 7) / 8;
constexpr int NCH = KS / 16;                 // 16-k DPAS chunks per thread
#ifndef TSCALE  // grid pre-scaled by (2s+1) for the 16 group scales: 64 KB, no per-group FMA
#define TSCALE 0
#endif
#ifndef TABG    // 1: gather the table from global memory (L1-cached) instead of SLM
#define TABG 0
#endif
constexpr int TABBYTES = TSCALE ? 65536 : 4096;     // table size
constexpr int TAB = TABG ? 0 : TABBYTES;            // SLM bytes used by the table
constexpr int REDB = KT * MM * 64;           // one reduce slot (bytes)
#ifndef REDALL  // 1: keep every block's partials, reduce once at the end (no per-block barrier)
#define REDALL (RB * KT * MM * 64 <= 65536)  // macros only: usable in #if
#endif
static_assert(KS % 128 == 0, "KS must cover whole 2D loads");

#ifndef DLOAD2D  // 1: d via one transposed 2D load (16 rows x 32 B) instead of a 16-lane gather
#define DLOAD2D 0
#endif
constexpr int DDW = K / 256 / 2;  // dwords of d per row (8 for K=4096)
struct Blk {
  simd<uint32_t, 128> q[NQ];
#if DLOAD2D
  simd<uint32_t, 16 * DDW> dd;    // [dword][row]: halves (2j, 2j+1) of each row's d
#else
  simd<fp16, 16> d[ND];
#endif
};

// fp16 d (16 rows) of super-block sb, widened to float
ESIMD_INLINE simd<float, 16> blk_d(Blk& b, int sb) {
#if DLOAD2D
  simd<uint32_t, 16> w = b.dd.select<16, 1>((sb >> 1) * 16);
  simd<uint16_t, 16> h = (sb & 1) ? simd<uint16_t, 16>(w >> 16) : simd<uint16_t, 16>(w);
  simd<fp16, 16> dh = h.bit_cast_view<fp16>();
  return dh;
#else
  return b.d[sb - 0];
#endif
}

ESIMD_INLINE void load_blk(Blk& b, const uint32_t* qs, const fp16* dptr, int t, int row0) {
  simd<uint32_t, 16> lane(0, 1);
#if DLOAD2D
  b.dd = load_2d<uint32_t, DDW, 16, 1, true, false>((const uint32_t*)dptr, K / 256 * 2 - 1, N - 1,
                                                  K / 256 * 2 - 1, 0, row0);
#else
#pragma unroll
  for (int i = 0; i < ND; i++)
#if NOD  // timing only: no d loads
    b.d[i] = fp16(1.0f);
#elif D16
    b.d[i] = block_load<fp16, 16>(dptr + ((size_t)(row0 / 16) * (K / 256) + (t * KS) / 256 + i) * 16);
#else
    b.d[i] = gather<fp16, 16>(dptr, (lane + row0) * (K / 256 * 2) + ((t * KS) / 256 + i) * 2);
#endif
#endif
#pragma unroll
  for (int i = 0; i < NQ; i++)
    b.q[i] = load_2d<uint32_t, 8, 16, 1, !NOTRANS, false>(qs, K / 16 * 4 - 1, N - 1, K / 16 * 4 - 1,
                                                    t * GPT * 2 + i * 8, row0);
}

// B (16 k x 16 rows, fp16 VNNI) for chunk c (sub-blocks l = 2c, 2c+1) of one group
#ifndef MASKARG  // 1: masks are kernel args, so IGC cannot narrow the chains to 16 bit
#define MASKARG 0
#endif
#if MASKARG
static uint32_t g_mFF0, g_m7F;  // host-side values; device uses the copies below
#define MFF0 mFF0_
#define M7F m7F_
#else
#define MFF0 0xFF0u
#define M7F 127u
#endif
ESIMD_INLINE simd<fp16, 256> make_b(simd<uint32_t, 16> lo, simd<uint32_t, 16> hi, int c,
                                    const uint32_t* tabg = nullptr, uint32_t mFF0_ = 0xFF0u,
                                    uint32_t m7F_ = 127u) {
  simd<fp16, 256> B;
#if ABL == 10 || ABL == 13  // timing only: no dequant at all, B = raw qs words
  {
    auto Bd0 = B.bit_cast_view<uint32_t>();
#pragma unroll
    for (int i = 0; i < 8; i++) Bd0.select<16, 1>(16 * i) = (i & 1) ? hi : lo;
    return B;
  }
#endif
  auto Bd = B.bit_cast_view<uint32_t>();
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int l = 2 * c + h;
    simd<uint32_t, 16> goff = l == 0 ? simd<uint32_t, 16>((lo << 4) & MFF0)
                                     : simd<uint32_t, 16>((lo >> (8 * l - 4)) & MFF0);
#if TSCALE
    goff |= (hi >> 28) << 12;  // pick the (2s+1)-scaled copy
#endif
#if ABL == 6  // no SLM lookups (timing only)
    simd<uint32_t, 64> G;
    G.select<16, 1>(0) = goff; G.select<16, 1>(16) = goff ^ hi; G.select<16, 1>(32) = goff ^ lo; G.select<16, 1>(48) = goff ^ 7;
#elif TABG
    simd<uint32_t, 64> G = gather<uint32_t, 64, 4>(tabg, goff);  // SoA: [kp][row], L1-cached
#elif LSPLIT < 4  // sub-blocks l >= LSPLIT look up a global (L1) copy: second lookup path
    simd<uint32_t, 64> G = l >= LSPLIT ? gather<uint32_t, 64, 4>(tabg, goff)
                                       : slm_gather<uint32_t, 64, 4>(goff);
#else
    simd<uint32_t, 64> G = slm_gather<uint32_t, 64, 4>(goff);  // SoA: [kp][row]
#endif
    simd<uint32_t, 16> s7 = (hi >> (7 * l)) & M7F;
    // parity (8th sign) kept OFF the S chain: folding it into S (S |= cbit<<22) saves 3 instr
    // but makes all 4 masks wait on cbit -- measured 6% slower (latency-bound regime)
    simd<uint32_t, 16> S = s7 | (s7 << 15);
    Bd.select<16, 1>(64 * h + 0) = G.select<16, 1>(0) ^ ((S << 15) & 0x80008000u);
    Bd.select<16, 1>(64 * h + 16) = G.select<16, 1>(16) ^ ((S << 13) & 0x80008000u);
    Bd.select<16, 1>(64 * h + 32) = G.select<16, 1>(32) ^ ((S << 11) & 0x80008000u);
    Bd.select<16, 1>(64 * h + 48) = G.select<16, 1>(48) ^ ((S << 9) & 0x8000u) ^ (cbit(s7) << 31);
  }
  return B;
}

#ifndef PFL2  // L2 prefetch distance in row blocks (0 = off, >= RB = whole WG range up front)
#define PFL2 0
#endif
ESIMD_INLINE void pf_blk(const uint32_t* qs, int t, int row0) {
  namespace ex = sycl::ext::oneapi::experimental;
  constexpr auto props = ex::properties{cache_hint_L1<cache_hint::uncached>,
                                        cache_hint_L2<cache_hint::cached>};
#pragma unroll
  for (int i = 0; i < NQ; i++)
    prefetch_2d<uint32_t, 8, 16, 1>(qs, K / 16 * 4 - 1, N - 1, K / 16 * 4 - 1,
                                    t * GPT * 2 + i * 8, row0, props);
}

// signs + XOR only; G[h] = pre-gathered grid rows of sub-block l = 2c+h
ESIMD_INLINE simd<fp16, 256> make_b_g(simd<uint32_t, 16> hi, int c, simd<uint32_t, 64>* G) {
  simd<fp16, 256> B;
  auto Bd = B.bit_cast_view<uint32_t>();
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int l = 2 * c + h;
    simd<uint32_t, 16> s7 = (hi >> (7 * l)) & 127;
    simd<uint32_t, 16> S = s7 | (s7 << 15);
    Bd.select<16, 1>(64 * h + 0) = G[h].select<16, 1>(0) ^ ((S << 15) & 0x80008000u);
    Bd.select<16, 1>(64 * h + 16) = G[h].select<16, 1>(16) ^ ((S << 13) & 0x80008000u);
    Bd.select<16, 1>(64 * h + 32) = G[h].select<16, 1>(32) ^ ((S << 11) & 0x80008000u);
    Bd.select<16, 1>(64 * h + 48) = G[h].select<16, 1>(48) ^ ((S << 9) & 0x8000u) ^ (cbit(s7) << 31);
  }
  return B;
}

ESIMD_INLINE simd<uint32_t, 64> gather_grid(simd<uint32_t, 16> lo, int l) {
  simd<uint32_t, 16> goff = l == 0 ? simd<uint32_t, 16>((lo << 4) & 0xFF0u)
                                   : simd<uint32_t, 16>((lo >> (8 * l - 4)) & 0xFF0u);
  return slm_gather<uint32_t, 64, 4>(goff);
}

// whole group at once (MB4): both 16-k chunk B tiles; integer work done 64 lanes wide
// ([l][row]) so each op is 2 SIMD32 instructions instead of 4 SIMD16 ones.
ESIMD_INLINE void make_b4(simd<uint32_t, 16> lo, simd<uint32_t, 16> hi, simd<fp16, 256>* Bc,
                          uint32_t mFF0, uint32_t m7F) {
  simd<uint32_t, 64> lo4 = lo.replicate<4>(), hi4 = hi.replicate<4>();
  simd<uint32_t, 64> rv, sv;
#pragma unroll
  for (int l = 0; l < 4; l++) {
    rv.select<16, 1>(16 * l) = (8 * l + 28) & 31;  // ror amount: byte l -> bits 4..11
    sv.select<16, 1>(16 * l) = 7 * l;
  }
  simd<uint32_t, 64> goff = ror<uint32_t>(lo4, rv) & mFF0;
  simd<uint32_t, 64> s7 = (hi4 >> sv) & m7F;
  simd<uint32_t, 64> S = s7 | (s7 << 15);
  simd<uint32_t, 64> par = cbit(s7) << 31;
  simd<uint32_t, 64> mk[4];
  mk[0] = (S << 15) & 0x80008000u;
  mk[1] = (S << 13) & 0x80008000u;
  mk[2] = (S << 11) & 0x80008000u;
  mk[3] = ((S << 9) & 0x8000u) | par;
#pragma unroll
  for (int l = 0; l < 4; l++) {
    simd<uint32_t, 64> G = slm_gather<uint32_t, 64, 4>(goff.select<16, 1>(16 * l));
    auto Bd = Bc[l >> 1].bit_cast_view<uint32_t>();
#pragma unroll
    for (int kp = 0; kp < 4; kp++)
      Bd.select<16, 1>(64 * (l & 1) + 16 * kp) = G.select<16, 1>(16 * kp) ^ mk[kp].select<16, 1>(16 * l);
  }
}

// GW groups at once: lanes [g][l][row]; Bc[g*2 + c]
template <int GW>
ESIMD_INLINE void make_bw(simd<uint32_t, 16 * GW> lo, simd<uint32_t, 16 * GW> hi,
                          simd<fp16, 256>* Bc, uint32_t mFF0, uint32_t m7F) {
  constexpr int L = 64 * GW;
  simd<uint32_t, L> lo4, hi4, rv, sv;
#pragma unroll
  for (int g = 0; g < GW; g++) {
    simd<uint32_t, 16> lg = lo.template select<16, 1>(16 * g), hg = hi.template select<16, 1>(16 * g);
    lo4.template select<64, 1>(64 * g) = lg.replicate<4>();
    hi4.template select<64, 1>(64 * g) = hg.replicate<4>();
#pragma unroll
    for (int l = 0; l < 4; l++) {
      rv.template select<16, 1>(64 * g + 16 * l) = (8 * l + 28) & 31;
      sv.template select<16, 1>(64 * g + 16 * l) = 7 * l;
    }
  }
  simd<uint32_t, L> goff = ror<uint32_t>(lo4, rv) & mFF0;
  simd<uint32_t, L> s7 = (hi4 >> sv) & m7F;
  simd<uint32_t, L> S = s7 | (s7 << 15);
  simd<uint32_t, L> mk[4];
  mk[0] = (S << 15) & 0x80008000u;
  mk[1] = (S << 13) & 0x80008000u;
  mk[2] = (S << 11) & 0x80008000u;
  mk[3] = ((S << 9) & 0x8000u) | (cbit(s7) << 31);
#pragma unroll
  for (int gl = 0; gl < 4 * GW; gl++) {
    simd<uint32_t, 64> G = slm_gather<uint32_t, 64, 4>(goff.template select<16, 1>(16 * gl));
    const int g = gl / 4, l = gl % 4;
    auto Bd = Bc[g * 2 + (l >> 1)].template bit_cast_view<uint32_t>();
#pragma unroll
    for (int kp = 0; kp < 4; kp++)
      Bd.template select<16, 1>(64 * (l & 1) + 16 * kp) =
          G.template select<16, 1>(16 * kp) ^ mk[kp].template select<16, 1>(16 * gl);
  }
}

// MB4==3: like make_b4 but one SIMD32 gather per chunk (sub-blocks l=2c,2c+1 together):
// result [kp][h][row] is written straight into B, so B row r' = 2kp+h holds true k-pair 4h+kp.
// The A tiles are pre-permuted the same way (permute_a), so the dot product is unchanged.
ESIMD_INLINE void make_b4p(simd<uint32_t, 16> lo, simd<uint32_t, 16> hi, simd<fp16, 256>* Bc,
                           uint32_t mFF0, uint32_t m7F) {
  simd<uint32_t, 64> lo4 = lo.replicate<4>(), hi4 = hi.replicate<4>();
  simd<uint32_t, 64> rv, sv;
#pragma unroll
  for (int l = 0; l < 4; l++) {
    rv.select<16, 1>(16 * l) = (8 * l + 28) & 31;
    sv.select<16, 1>(16 * l) = 7 * l;
  }
  simd<uint32_t, 64> goff = ror<uint32_t>(lo4, rv) & mFF0;
  simd<uint32_t, 64> s7 = (hi4 >> sv) & m7F;
  simd<uint32_t, 64> S = s7 | (s7 << 15);
  simd<uint32_t, 64> mk[4];
  mk[0] = (S << 15) & 0x80008000u;
  mk[1] = (S << 13) & 0x80008000u;
  mk[2] = (S << 11) & 0x80008000u;
  mk[3] = ((S << 9) & 0x8000u) | (cbit(s7) << 31);
#pragma unroll
  for (int c = 0; c < 2; c++) {
    simd<uint32_t, 128> G = slm_gather<uint32_t, 128, 4>(goff.select<32, 1>(32 * c));  // [kp][h][row]
    auto Bd = Bc[c].bit_cast_view<uint32_t>();
#pragma unroll
    for (int kp = 0; kp < 4; kp++)
      Bd.select<32, 1>(32 * kp) = G.select<32, 1>(32 * kp) ^ mk[kp].select<32, 1>(32 * c);
  }
}

// A tile [RC][16 halves] = [RC][8 dwords]; new dword column r' = 2kp+h <- old column 4h+kp
template <int R>
ESIMD_INLINE simd<fp16, R * 16> permute_a(simd<fp16, R * 16> a) {
  simd<fp16, R * 16> o;
  auto ad = a.template bit_cast_view<uint32_t>();
  auto od = o.template bit_cast_view<uint32_t>();
#pragma unroll
  for (int kp = 0; kp < 4; kp++)
#pragma unroll
    for (int h = 0; h < 2; h++) od.template select<R, 8>(2 * kp + h) = ad.template select<R, 8>(4 * h + kp);
  return o;
}

#ifndef TSC
#define TSC 0
#endif
#if defined(__SYCL_DEVICE_ONLY__) && TSC
#define TS(k) { simd<uint32_t, 4> v_; __asm__ volatile("mov (M1_NM, 4) %0 %%tsc(0,0)<1;1,0>\n" : "=rw"(v_.data_ref())); tsv[k] = v_[0]; }
#else
#define TS(k)
#endif
ESIMD_INLINE void iq2_v4(const uint32_t* qs, const fp16* dptr, const uint32_t* tab,
                         const fp16* x, fp16* y, uint32_t mFF0, uint32_t m7F, nd_item<1> it,
                         uint32_t* tsb = nullptr) {
  simd<uint32_t, 16> tsv = 0;
  TS(0);
  slm_init<TAB + (REDALL ? RB : 2) * REDB>();
  const int t = it.get_local_id(0);
  const int rowb = it.get_group(0) * RB * 16;
  Blk ring[2];
  load_blk(ring[0], qs, dptr, t, rowb);
#if !LATE1  // LATE1: block 1 (+L2 prefetch) requested only once block 0 has arrived
  if (RB > 1) load_blk(ring[1], qs, dptr, t, rowb + 16);
#if PFL2
#pragma unroll
  for (int i = 2; i < 2 + PFL2 && i < RB; i++) pf_blk(qs, t, rowb + 16 * i);
#endif
#endif
#if !TABG
  {
    constexpr int CH = TAB / KT / 4;  // dwords per thread
#pragma unroll
    for (int o = 0; o < CH; o += 64) {
      constexpr int W = CH < 64 ? CH : 64;
      simd<uint32_t, W> v = block_load<uint32_t, W>(tab + t * CH + o);
      slm_block_store<uint32_t, W>((t * CH + o) * 4, v);
    }
  }
#endif
  // A tiles for every 16-k chunk of this thread's slice: [chunk][mt] = RC x 16 halves
#if ALOAD  // A tiles re-read from L1 per use (frees ~64 GRF at M=16 -> std GRF, 8 thr/EU)
  auto At_ld = [&](int ch, int mt) {
#if MM == 1
    return simd<fp16, RC * 16>(block_load<fp16, 16>(x + t * KS + ch * 16));
#else
    return simd<fp16, RC * 16>(load_2d<fp16, 16, RC, 1, false, false>(x, K * 2 - 1, MM - 1, K * 2 - 1,
                                                                      t * KS + ch * 16, mt * 8));
#endif
  };
#define AT(ch, mt) At_ld(ch, mt)
#else
#define AT(ch, mt) At[ch][mt]
  simd<fp16, RC * 16> At[NCH][MT];
#pragma unroll
  for (int ch = 0; ch < NCH; ch++)
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
#if MM == 1
      At[ch][mt] = block_load<fp16, 16>(x + t * KS + ch * 16);
#else
      At[ch][mt] = load_2d<fp16, 16, RC, 1, false, false>(x, K * 2 - 1, MM - 1, K * 2 - 1,
                                                         t * KS + ch * 16, mt * 8);
#endif
#if MB4 == 3
      At[ch][mt] = permute_a<RC>(At[ch][mt]);
#endif
    }
#endif  // ALOAD
  TS(14);
  barrier();
  TS(1);

#pragma unroll
  for (int rb = 0; rb < RB; rb++) {
    Blk& cb = ring[rb & 1];
    simd<float, RC * 16> acc[MT];
#pragma unroll
    for (int i = 0; i < MT; i++) acc[i] = 0;
#if ABL == 3
    if (LATE1 && rb == 0 && RB > 1) load_blk(ring[1], qs, dptr, t, rowb + 16);
#pragma unroll
    for (int i = 0; i < NQ; i++) acc[0].select<16, 1>(0) += cb.q[i].select<16, 1>(16 * (rb & 7));
    acc[0].select<16, 1>(0) += blk_d(cb, 0);
#else
#if GPIPE  // issue the next GPIPE groups' grid gathers ahead of their sign/DPAS work
    simd<uint32_t, 64> Gq[GPT][4];
#pragma unroll
    for (int g = 0; g < GPIPE && g < GPT; g++)
#pragma unroll
      for (int l = 0; l < 4; l++) Gq[g][l] = gather_grid(cb.q[g / 4].select<16, 1>((g % 4) * 32), l);
#endif
#if TSCALE
    {
      constexpr int GSB = GPT < 8 ? GPT : 8;  // this thread's groups inside one super-block
#pragma unroll
      for (int sb = 0; sb < GPT / GSB; sb++) {
        simd<float, RC * 16> cg[MT];
#pragma unroll
        for (int gs = 0; gs < GSB; gs++) {
          const int g = sb * GSB + gs;
          auto& Q = cb.q[g / 4];
          simd<uint32_t, 16> lo = Q.select<16, 1>((g % 4) * 32), hi = Q.select<16, 1>((g % 4) * 32 + 16);
#pragma unroll
          for (int c = 0; c < 2; c++) {
            simd<fp16, 256> B = make_b(lo, hi, c, tab, mFF0, m7F);
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
              cg[mt] = (gs == 0 && c == 0) ? xmx::dpas<8, RC, float>(B, AT(g * 2 + c, mt))
                                           : xmx::dpas<8, RC, float>(cg[mt], B, AT(g * 2 + c, mt));
          }
        }
        simd<float, 16> d8 = cb.d[(sb * GSB * 32) / 256];
        d8 *= 0.125f;
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
          for (int m = 0; m < RC; m++)
            acc[mt].select<16, 1>(m * 16) += d8 * cg[mt].select<16, 1>(m * 16);
      }
    }
#else
#if MB4 > 1
    simd<fp16, 256> BW[2 * MB4];
#endif
#if FMALAG
    simd<float, 16> dbp;
    simd<float, RC * 16> cgp[MT];
#endif
#pragma unroll
    for (int g = 0; g < GPT; g++) {
      auto& Q = cb.q[g / 4];
      simd<uint32_t, 16> lo = Q.select<16, 1>((g % 4) * 32), hi = Q.select<16, 1>((g % 4) * 32 + 16);
#if GPIPE
      if (g + GPIPE < GPT)
#pragma unroll
        for (int l = 0; l < 4; l++)
          Gq[g + GPIPE][l] = gather_grid(cb.q[(g + GPIPE) / 4].select<16, 1>(((g + GPIPE) % 4) * 32), l);
#endif
#if DLOAD2D
      simd<float, 16> df = blk_d(cb, (t * KS + g * 32) / 256);
#else
      simd<float, 16> df = cb.d[(g * 32) / 256];
#endif
      simd<float, 16> sc = hi >> 28;
      simd<float, 16> db = df * (sc * 0.25f + 0.125f);
#if SCALEB  // scale folded into B (fp16), DPAS accumulates straight into acc: cost independent of M
      simd<fp16, 32> db2 = db.replicate_vs_w_hs<16, 1, 2, 0>(0);
#pragma unroll
      for (int c = 0; c < 2; c++) {
        simd<fp16, 256> B = make_b(lo, hi, c);
#pragma unroll
        for (int kp = 0; kp < 8; kp++) B.select<32, 1>(kp * 32) *= db2;
#pragma unroll
        for (int mt = 0; mt < MT; mt++) acc[mt] = xmx::dpas<8, RC, float>(acc[mt], B, AT(g * 2 + c, mt));
      }
#else
      simd<float, RC * 16> cg[MT];
#if TSC
      if (rb == 0 && g == 0) { simd<uint32_t, 16> d_ = lo; TS(12); tsv[14] = d_[0] & 0; }
      if (rb == 1 && g == 0) { simd<uint32_t, 16> d_ = lo; TS(13); tsv[15] = d_[0] & 0; }
#endif
#if LATE1
      if (rb == 0 && g == 0) {  // block 0's qs is in registers now (lo/hi read above)
        if (RB > 1) load_blk(ring[1], qs, dptr, t, rowb + 16);
#if PFL2
#pragma unroll
        for (int i = 2; i < 2 + PFL2 && i < RB; i++) pf_blk(qs, t, rowb + 16 * i);
#endif
      }
#endif
#if MB4 == 3
      simd<fp16, 256> Bc[2];
      make_b4p(lo, hi, Bc, mFF0, m7F);
#elif MB4 == 1
      simd<fp16, 256> Bc[2];
      make_b4(lo, hi, Bc, mFF0, m7F);
#elif MB4 > 1  // dequant MB4 groups at a time (g % MB4 == 0 builds them)
      if (g % MB4 == 0) {
        simd<uint32_t, 16 * MB4> loW, hiW;
#pragma unroll
        for (int i = 0; i < MB4; i++) {
          loW.select<16, 1>(16 * i) = cb.q[(g + i) / 4].select<16, 1>(((g + i) % 4) * 32);
          hiW.select<16, 1>(16 * i) = cb.q[(g + i) / 4].select<16, 1>(((g + i) % 4) * 32 + 16);
        }
        make_bw<MB4>(loW, hiW, BW, mFF0, m7F);
      }
      simd<fp16, 256>* Bc = &BW[(g % MB4) * 2];
#endif
#pragma unroll
      for (int c = 0; c < 2; c++) {
#if MB4 == 1 || MB4 == 3
        simd<fp16, 256>& B = Bc[c];
#elif GPIPE
        simd<fp16, 256> B = make_b_g(hi, c, &Gq[g][2 * c]);
#else
        simd<fp16, 256> B = make_b(lo, hi, c, tab, mFF0, m7F);
#endif
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
          cg[mt] = c == 0 ? xmx::dpas<8, RC, float>(B, AT(g * 2 + c, mt))
                          : xmx::dpas<8, RC, float>(cg[mt], B, AT(g * 2 + c, mt));
      }
#if FMALAG  // scale-FMA of group g-1 issued after group g's DPASes: hides DPAS latency
      if (g > 0) {
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
          for (int m = 0; m < RC; m++)
            acc[mt].select<16, 1>(m * 16) += dbp * cgp[mt].select<16, 1>(m * 16);
      }
      dbp = db;
#pragma unroll
      for (int mt = 0; mt < MT; mt++) cgp[mt] = cg[mt];
      if (g == GPT - 1) {
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
          for (int m = 0; m < RC; m++)
            acc[mt].select<16, 1>(m * 16) += dbp * cgp[mt].select<16, 1>(m * 16);
      }
#else
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int m = 0; m < RC; m++)
          acc[mt].select<16, 1>(m * 16) += db * cg[mt].select<16, 1>(m * 16);
#endif
#endif
    }
#endif  // TSCALE
#endif
    TS(2 + rb);
    if (rb + 2 < RB) load_blk(cb, qs, dptr, t, rowb + 16 * (rb + 2));
#if PFL2
    if (rb + 2 + PFL2 < RB) pf_blk(qs, t, rowb + 16 * (rb + 2 + PFL2));
#endif
#if REDALL
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
      slm_block_store<float, RC * 16>(TAB + rb * REDB + (t * MM + mt * 8) * 64, acc[mt]);
  }
  TS(10);
  barrier();
#if RTREE
  // all KT threads cooperate: thread t sums partials of item (t % (RB*MM)) over a 1/(KT/(RB*MM))
  // share of the K threads, then a second short pass; keeps the serial tail short
  static_assert(KT % (RB * MM) == 0 || RB * MM >= KT, "RTREE layout");
#endif
#pragma unroll
  for (int j = t; j < RB * MM; j += KT) {
    const int rb = j / MM, m = j % MM;
    simd<float, 16> tot = 0;
#if ABL == 9  // timing only: skip the K reduction
    tot = slm_block_load<float, 16>(TAB + rb * REDB + m * 64);
#else
#pragma unroll
    for (int i = 0; i < KT; i++) tot += slm_block_load<float, 16>(TAB + rb * REDB + (i * MM + m) * 64);
#endif
    simd<fp16, 16> o = tot;
    block_store<fp16, 16>(y + (size_t)m * N + rowb + rb * 16, o);
  }
#if TSC
  TS(11);
  block_store<uint32_t, 16>(tsb + (it.get_group(0) * KT + t) * 16, tsv);
#endif
#else
    // per-block K reduction with a SPLIT barrier, reduction of block rb-1 deferred until
    // block rb is computed: signal(rb-1) .. compute(rb) .. wait(rb-1) .. reduce(rb-1) ..
    // store(rb) .. signal(rb). Slot rb&1 was last read by the reduction of block rb-2,
    // which every thread finished before signal(rb-1), so wait(rb-1) also orders the reuse.
    namespace xesimd = sycl::ext::intel::experimental::esimd;
    auto reduce_blk = [&](int b) {
      const int slot = TAB + (b & 1) * REDB;
#if RSPLIT  // 2*MM half-row items spread over all KT threads (balanced reduction tail)
#pragma unroll
      for (int j = t; j < 2 * MM; j += KT) {
        const int m = j >> 1, h = j & 1;
        simd<float, 8> tot = 0;
#pragma unroll
        for (int i = 0; i < KT; i++) tot += slm_block_load<float, 8>(slot + (i * MM + m) * 64 + h * 32);
        simd<fp16, 8> o = tot;
        block_store<fp16, 8>(y + (size_t)m * N + rowb + b * 16 + h * 8, o);
      }
#else
#pragma unroll
      for (int m = t; m < MM; m += KT) {
        simd<float, 16> tot = 0;
#pragma unroll
        for (int i = 0; i < KT; i++) tot += slm_block_load<float, 16>(slot + (i * MM + m) * 64);
        simd<fp16, 16> o = tot;
        block_store<fp16, 16>(y + (size_t)m * N + rowb + b * 16, o);
      }
#endif
    };
#if ABL == 11 || ABL == 13  // timing only: no K reduction / barriers at all
    if (t < MM) block_store<fp16, 16>(y + (size_t)t * N + rowb + rb * 16, simd<fp16, 16>(acc[t / 8].select<16, 1>((t % RC) * 16)));
    continue;
#endif
    if (rb > 0) {
      xesimd::split_barrier<xesimd::split_barrier_action::wait>();
      reduce_blk(rb - 1);
    }
    {
      const int slot = TAB + (rb & 1) * REDB;
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
        slm_block_store<float, RC * 16>(slot + (t * MM + mt * 8) * 64, acc[mt]);
    }
    fence<memory_kind::local>();
    xesimd::split_barrier<xesimd::split_barrier_action::signal>();
    if (rb == RB - 1) {
      xesimd::split_barrier<xesimd::split_barrier_action::wait>();
      reduce_blk(rb);
    }
  }
#endif
}

int main() {
  queue q(gpu_selector_v, property::queue::enable_profiling{});
  printf("Device: %s  M=%d KT=%d RB=%d KS=%d\n",
         q.get_device().get_info<sycl::info::device::name>().c_str(), MM, KT, RB, KS);
  HostIQ2 w = make_iq2(N, K, 1);
  int copies = env_int("COPIES", 24);
  DevIQ2 dv = upload(q, w, copies, D16);
  std::vector<fp16> xh((size_t)MM * K);
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dx(-1, 1);
  for (auto& v : xh) v = fp16(dx(rng));
  fp16* x = malloc_device<fp16>((size_t)MM * K, q);
  fp16* y = malloc_device<fp16>((size_t)MM * N, q);
  std::vector<fp16> tabh(TABBYTES / 2);
  for (int sc = 0; sc < (TSCALE ? 16 : 1); sc++)
    for (int i = 0; i < 256; i++)
      for (int j = 0; j < 8; j++)
        tabh[sc * 2048 + i * 8 + j] =
            fp16((float)((iq2xxs_grid[i] >> (8 * j)) & 255) * (TSCALE ? 2 * sc + 1 : 1));
  uint32_t* tab = malloc_device<uint32_t>(TABBYTES / 4, q);
  q.memcpy(x, xh.data(), xh.size() * 2);
  q.memcpy(tab, tabh.data(), TABBYTES).wait();

  const int NTHR = N / (16 * RB) * KT;
  uint32_t* tsbp = malloc_shared<uint32_t>(NTHR * 16, q);
  auto launch = [&](int c) {
    const uint32_t* a = dv.qs[c];
    const fp16* b = dv.d[c];
    uint32_t mFF0 = env_int("MASK_FF0", 0xFF0), m7F = env_int("MASK_7F", 127);
    return q.parallel_for(nd_range<1>(N / (16 * RB) * KT, KT), [=](nd_item<1> it) SYCL_ESIMD_KERNEL {
      iq2_v4(a, b, tab, x, y, mFF0, m7F, it, tsbp);
    });
  };
  launch(0).wait();
  std::vector<fp16> yh((size_t)MM * N);
  q.memcpy(yh.data(), y, yh.size() * 2).wait();
  std::vector<double> ref;
  ref_gemm(w, xh, MM, ref);
  check(yh, ref, "esimd_v4");
  report("esimd_v4", w, MM, time_kernel(q, copies, launch));
  if (TSC) tsc_report(tsbp, NTHR, RB);
  return 0;
}
