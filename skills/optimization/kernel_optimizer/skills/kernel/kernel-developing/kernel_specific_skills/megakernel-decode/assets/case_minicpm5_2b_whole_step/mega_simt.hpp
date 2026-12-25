// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// MiniCPM5-2B whole-decode-step megakernel, plain SYCL SIMT version (skill asset, see README.md).
// Same Params / LayerDesc / launch API as the ESIMD mega_kernel.hpp.
// Grid: 32 WG x 512 work-items (32 sub-groups of 16), grf_size 256, all resident.
//
// GEMV mapping: a lane owns one 64-weight "unit" u of a row: block b = u/4, half n = (u>>1)&1,
// lh = u&1; its x values are x[b*256 + 128n + 16lh + 32g + i] (g < 4, i < 16) for both Q4_K and
// Q6_K, so one x register layout serves both types. A row of K = 1024*KS is split over KS
// sub-groups of a WG; the KS partials meet in SLM (fixed order). Rows go in batches with the
// next batch preloaded.
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/intel/experimental/cache_control_properties.hpp>
#include <sycl/ext/oneapi/experimental/prefetch.hpp>
#include <cstdint>

#ifndef MEGA_WAIT_LOG
#define MEGA_WAIT_LOG 20
#endif
// Per-stage opaque zero (volatile load of LayerDesc f[62] == 0 at the start of every stage): index
// math of a stage derives from it, so the compiler can neither hoist it out of the layer loop nor
// CSE it with another stage's identical math (both kept values live across stages -> spill).
#ifdef MEGA_TS
#define TSREC(k) do { if (tid0 == 0) p.ts[((size_t)wg0 * 64 + l) * 16 + (k)] = syclex::clock<syclex::clock_scope::sub_group>(); } while (0)
#define TSREC2(k) do { if (tid0 == 0) p.ts[32 * 64 * 16 + wg0 * 2 + (k)] = syclex::clock<syclex::clock_scope::sub_group>(); } while (0)
#else
#define TSREC(k) do {} while (0)
#define TSREC2(k) do {} while (0)
#endif
#ifndef MEGA_ZASM
#define MEGA_ZASM 0
#endif
#if MEGA_ZASM && defined(__SYCL_DEVICE_ONLY__)
// opaque zero from a volatile asm mov (not hoistable, no memory round trip; the volatile load of T[62] cost one
// dependent L2/DRAM latency at the start of every stage)
static inline int opaque_zero() { int z; __asm__ volatile("mov (M1, 16) %0(0,0)<1> 0x0:d\n" : "=rw"(z)); return z; }
#define STAGE_ZV opaque_zero()
#else
#define STAGE_ZV (int)*(volatile const uint32_t*)(T + 62)
#endif
#define STAGE_Z const int z = STAGE_ZV; const int tid = tid0 + z, wg = wg0 + z, sgid = sgid0 + z, lane = lane0 + z; (void)tid; (void)wg; (void)sgid; (void)lane;
#ifndef GB_A
#define GB_A 1
#endif
#ifndef GB_C
#define GB_C 2
#endif
#ifndef GB_D
#define GB_D 2
#endif
#ifndef GB_E
#define GB_E 1
#endif
#ifndef GB_F
#define GB_F 1
#endif
#ifndef MEGA_MLAST
#define MEGA_MLAST 0
#endif
#ifndef MEGA_FLAGBAR
#define MEGA_FLAGBAR 0
#endif
#ifndef MEGA_CPI
#define MEGA_CPI 0
#endif
#ifndef MEGA_EPI
#define MEGA_EPI 0
#endif
#ifndef MEGA_EPI0
#define MEGA_EPI0 2
#endif
#ifndef MEGA_TB
#define MEGA_TB 2
#endif
#ifndef MEGA_KVIL
#define MEGA_KVIL 0
#endif
#ifndef MEGA_PP
#define MEGA_PP 0
#endif
#ifndef MEGA_LAZY
#define MEGA_LAZY 1
#endif
#ifndef MEGA_KVE
#define MEGA_KVE 0
#endif
#ifndef MEGA_BARFENCE
#define MEGA_BARFENCE 0
#endif
#ifndef MEGA_ATTX
#define MEGA_ATTX 1
#endif
#ifndef MEGA_STAGES
#define MEGA_STAGES 63
#endif
namespace mega {
namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

constexpr int H = 2048, NQ = 16, NKV = 2, HD = 128, FF = 6144, QKV = 2560;
#ifdef MEGA_G128
constexpr int NWG = 32, WGS = 1024, NSG = 64, MEGA_GRF = 128;   // 8 threads / EU
#else
constexpr int NWG = 32, WGS = 512, NSG = 32, MEGA_GRF = 256;    // 4 threads / EU
#endif
constexpr int NTH = NWG * WGS;
constexpr int HANDOFF_PER_LAYER = 5;
constexpr int NG_A = NWG * NSG / 2;  // row groups of a K = 2048 GEMV
constexpr int NG_E = NWG * (NSG / 6); // row groups of the K = 6144 GEMV

struct LayerDesc { uint64_t f[64]; };
struct Params {
  const LayerDesc* layers; int n_layers;
  float* hb; float* ha; float* qkv; float* att_part; float* act;
  float* am_val; int* am_idx; int* out_token;
  uint32_t* cnt; uint32_t call;
  const int32_t* block_table; int page_size; int pos;
  const float* rope_cs;
  const uint8_t* lm_ql; const uint8_t* lm_qh; const uint8_t* lm_sc; const uint8_t* lm_d;
  const float* out_norm; int vocab; int eos_id; int mask_eos;
  float eps;
  int stop;
  int dbg;
#ifdef MEGA_TS
  uint64_t* ts;
#endif
  float theta;     // RoPE base, used when rope_cs == nullptr (cos/sin computed in-kernel like the engine table)
};

// SLM (floats)
constexpr int SX = 0;            // 2048
constexpr int SRED = 2048;       // 2 x 32 x 8 GEMV partials
constexpr int SMISC = 2560;      // 512 misc (norm, m exchange, argmax)
constexpr int SATT = 3072;       // 16 slots x 1040 (attention tree)
constexpr int SACT = SATT + 16 * 1040;  // 6144 (act copy for E)
constexpr int SROPE = SACT + 6144;    // 64 cos + 64 sin of this launch position
constexpr int SLM_FLOATS = SROPE + 128;

using cnt_ref = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>;
using UCP = decltype(syclex::properties{intelex::read_hint<intelex::cache_control<intelex::cache_mode::uncached, syclex::cache_level::L1>>});
template <class T> inline T ucl(const T* p) { syclex::annotated_ptr<const T, UCP> a(p); return *a; }
using f4 = sycl::vec<float, 4>;
using f2 = sycl::vec<float, 2>;
using u4 = sycl::vec<uint32_t, 4>;

#ifdef __SYCL_DEVICE_ONLY__
extern "C" SYCL_EXTERNAL uint32_t __builtin_IB_lsc_load_global_uint(__attribute__((opencl_global)) const uint32_t*, int, int);
typedef uint32_t ocl_uint4 __attribute__((ext_vector_type(4)));
extern "C" SYCL_EXTERNAL ocl_uint4 __builtin_IB_lsc_load_global_uint4(__attribute__((opencl_global)) const ocl_uint4*, int, int);
#endif
// one 16 B L1-uncached (L3-cached) LSC load per lane (annotated_ptr f4 loads became 4 x d32 gathers in the big kernel)
#ifndef MEGA_UCL4
#define MEGA_UCL4 1
#endif
inline sycl::vec<float, 4> ucl4(const float* a) {
#if defined(__SYCL_DEVICE_ONLY__) && MEGA_UCL4
  const auto g = syclex::static_address_cast<sycl::access::address_space::global_space>((const ocl_uint4*)a);
  const ocl_uint4 v = __builtin_IB_lsc_load_global_uint4(g.get_decorated(), 0, 2);
  return sycl::vec<float, 4>(sycl::bit_cast<float>(v.x), sycl::bit_cast<float>(v.y), sycl::bit_cast<float>(v.z), sycl::bit_cast<float>(v.w));
#else
  return ucl((const sycl::vec<float, 4>*)a);
#endif
}
// explicit LSC L1-uncached load (cache_ctrl 2), kept inside the poll loop by the asm memory clobber
inline uint32_t uc_poll(const uint32_t* a) {
#ifdef __SYCL_DEVICE_ONLY__
  const auto g = syclex::static_address_cast<sycl::access::address_space::global_space>(a);
  asm volatile("" ::: "memory");
  return __builtin_IB_lsc_load_global_uint(g.get_decorated(), 0, 2);
#else
  return *a;
#endif
}
inline void wg_bar(sycl::group<1> g) {
#if defined(__SYCL_DEVICE_ONLY__)
  __spirv_ControlBarrier(__spv::Scope::Workgroup, __spv::Scope::Workgroup,
                         __spv::MemorySemanticsMask::AcquireRelease | __spv::MemorySemanticsMask::WorkgroupMemory);
#else
  sycl::group_barrier(g);
#endif
}
struct NoPf { void operator()() const {} };
struct NoPfi { void operator()(int) const {} };
// fence + barrier + one arrival per WG; then pf() (budgeted L2 prefetch of the next stage, issued
// after the fence so no fence waits for it, sized to fit the hand-off window); then the wait.
template <class PF = NoPf>
inline void gsync(sycl::nd_item<1> it, uint32_t* cnt, uint32_t target, int dbg = 0, PF pf = PF{}) {
  if (dbg & 8192) { sycl::group_barrier(it.get_group()); return; }
#if MEGA_BARFENCE
  // one barrier with a device-scope fence instead of a separate release fence + work-group barrier
  sycl::group_barrier(it.get_group(), sycl::memory_scope::device);
#else
#ifndef MEGA_NOFENCE
  sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
#endif
  sycl::group_barrier(it.get_group());
#endif
#if MEGA_FLAGBAR
  // last arriver publishes `target` in a separate flag line (cnt[32]); the others poll that read-only line
  if (it.get_local_linear_id() == 0) {
    const uint32_t old = cnt_ref(*cnt).fetch_add(1u, sycl::memory_order::acq_rel);
    if (old + 1u == target) cnt_ref(cnt[32]).store(target, sycl::memory_order::release);
  }
  pf();
  if (it.get_local_linear_id() == 0) {
    for (uint32_t i = 0;; ++i) {
      if ((int32_t)(uc_poll(cnt + 32) - target) >= 0) break;
#else
  if (it.get_local_linear_id() == 0) cnt_ref(*cnt).fetch_add(1u, sycl::memory_order::release);
  pf();
  if (it.get_local_linear_id() == 0) {
    for (uint32_t i = 0;; ++i) {
      if ((int32_t)(uc_poll(cnt) - target) >= 0) break;
#endif
      if (i > (1u << MEGA_WAIT_LOG)) { cnt_ref(cnt[8]).store(target); break; }
      if ((i & 255) == 255 && uc_poll(cnt + 8)) break;
    }
  }
  sycl::group_barrier(it.get_group());
}

// exp via the hardware exp2 (same as esimd::exp in the ESIMD kernel)
static inline float fexp(float x) { return sycl::native::exp2(x * 1.4426950408889634f); }
static inline float d_h2f(uint32_t h) { return (float)sycl::bit_cast<sycl::half>((uint16_t)h); }
static inline float d_bf2f(uint32_t b) { return sycl::bit_cast<float>(b << 16); }
static inline uint32_t d_f2bf(float f) { uint32_t u = sycl::bit_cast<uint32_t>(f); return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16; }
static inline uint32_t byt(uint32_t w, int k) { return (w >> (8 * k)) & 0xff; }

// One row-unit of weights in flight. A sub-group covers 4 consecutive blocks (1024 weights) starting
// at block bsg; lane l loads the 16 B at 16*l and at 256 + 16*l of each byte array (every load
// message reads 256 contiguous bytes). Lane l, block-pair (l>>3, (l>>3)+2):
//  Q4_K: qs bytes -> chunk j = (l&7)>>1, byte offset 16*(l&1); x groups: base4 + {0, 32, 512, 544}
//  Q6_K: ql bytes -> half n = (l>>2)&1, q-part (l>>1)&1, offset 16*(l&1); qh bytes at 32n + 16*(l&1);
//        x groups: base6 + {0, 64, 512, 576}
struct WR { uint32_t q[16]; uint32_t s[6]; uint32_t dd[2]; };
#ifndef MEGA_L32
#define MEGA_L32 1
#endif
#if MEGA_L32
// lane l owns 32 contiguous bytes of each byte array (512 B per load message): block l>>2, chunk l&3
static inline int base4(int l) { return (l >> 2) * 256 + 64 * (l & 3); }
static inline int base6(int l) { return (l >> 2) * 256 + 128 * ((l >> 1) & 1) + 32 * (l & 1); }
static constexpr int GO4[4] = {0, 32, 16, 48}, GO6[4] = {0, 64, 16, 80};
#else
static inline int base4(int l) { return (l >> 3) * 256 + 64 * ((l & 7) >> 1) + 16 * (l & 1); }
static inline int base6(int l) { return (l >> 3) * 256 + 128 * ((l >> 2) & 1) + 32 * ((l >> 1) & 1) + 16 * (l & 1); }
static constexpr int GO4[4] = {0, 32, 512, 544}, GO6[4] = {0, 64, 512, 576};
#endif

#ifndef MEGA_ICVT
#define MEGA_ICVT 1
#endif
#if MEGA_ICVT && defined(__SYCL_DEVICE_ONLY__) && defined(MEGA_ICVT_ASM)
// word w of v -> float as an unsigned integer (exact); one region mov (word 1 needs one fix-up mov on Xe2)
static inline float hf_lo(uint32_t v) { float r; __asm__("{\n.decl W v_type=G type=uw num_elts=32 align=GRF alias=<%1,0>\nmov (M1, 16) %0(0,0)<1> W(0,0)<2;1,0>\n}\n" : "=rw"(r) : "rw"(v)); return r; }
static inline float hf_hi(uint32_t v) { float r; __asm__("{\n.decl W v_type=G type=uw num_elts=32 align=GRF alias=<%1,0>\nmov (M1, 16) %0(0,0)<1> W(0,1)<2;1,0>\n}\n" : "=rw"(r) : "rw"(v)); return r; }
#define HF_SCALE 1.f
#elif MEGA_ICVT
static inline float hf_lo(uint32_t v) { return (float)(v & 0xffffu); }
static inline float hf_hi(uint32_t v) { return (float)(v >> 16); }
#define HF_SCALE 1.f
#else
static inline float hf_lo(uint32_t v) { return (float)sycl::bit_cast<sycl::half>((uint16_t)(v & 0xffffu)); }
static inline float hf_hi(uint32_t v) { return (float)sycl::bit_cast<sycl::half>((uint16_t)(v >> 16)); }
#define HF_SCALE 16777216.f
#endif
#if MEGA_L32
inline void ld_q4(WR& w, const uint64_t* T, size_t bsg, int l) {
#ifdef MEGA_NOLOAD
  for (int k = 0; k < 16; ++k) w.q[k] = 0x9a5c3e71u * (uint32_t)(bsg + k + l); for (int k = 0; k < 6; ++k) w.s[k] = 0x3f2e1d0cu ^ (uint32_t)(bsg * k); w.dd[0] = 0x14001400u; w.dd[1] = 0x14001400u; return;
#endif
  const sycl::vec<uint32_t, 8> a = *(const sycl::vec<uint32_t, 8>*)((const uint8_t*)T[3] + bsg * 128 + 32 * l);
#pragma unroll
  for (int k = 0; k < 8; ++k) w.q[k] = a[k];
  const size_t bA = bsg + (l >> 2);
  const sycl::vec<uint32_t, 3> sv = *(const sycl::vec<uint32_t, 3>*)((const uint8_t*)T[2] + bA * 12);  // one d32x3 message
  w.s[0] = sv[0]; w.s[1] = sv[1]; w.s[2] = sv[2]; w.s[3] = w.s[0]; w.s[4] = w.s[1]; w.s[5] = w.s[2];
  w.dd[0] = (uint32_t)((const uint16_t*)T[0])[bA] | ((uint32_t)((const uint16_t*)T[1])[bA] << 16);
  w.dd[1] = w.dd[0];
}
inline void ld_q6(WR& w, const uint64_t* T, size_t bsg, int l) {
#ifdef MEGA_NOLOAD
  for (int k = 0; k < 16; ++k) w.q[k] = 0x9a5c3e71u * (uint32_t)(bsg + k + l); for (int k = 0; k < 6; ++k) w.s[k] = 0x3f2e1d0cu ^ (uint32_t)(bsg * k); w.dd[0] = 0x14001400u; w.dd[1] = 0x14001400u; return;
#endif
  const sycl::vec<uint32_t, 8> a = *(const sycl::vec<uint32_t, 8>*)((const uint8_t*)T[0] + bsg * 128 + 32 * l);
  const size_t bA = bsg + (l >> 2);
  const int n = (l >> 1) & 1;
  const sycl::vec<uint32_t, 8> c = *(const sycl::vec<uint32_t, 8>*)((const uint8_t*)T[1] + bA * 64 + 32 * n);
#pragma unroll
  for (int k = 0; k < 8; ++k) { w.q[k] = a[k]; w.q[8 + k] = c[k]; }
  const sycl::vec<uint32_t, 2> scv = *(const sycl::vec<uint32_t, 2>*)((const uint8_t*)T[2] + bA * 16 + 8 * n);
  const uint32_t s0 = scv[0], s1 = scv[1];
  w.s[0] = s0; w.s[1] = s1; w.s[2] = s0 >> 8; w.s[3] = s1 >> 8;
  const uint32_t d = ((const uint16_t*)T[3])[bA];
  w.dd[0] = d | (d << 16);
}
#else
inline void ld_q4(WR& w, const uint64_t* T, size_t bsg, int l) {
#ifdef MEGA_NOLOAD
  for (int k = 0; k < 16; ++k) w.q[k] = 0x9a5c3e71u * (uint32_t)(bsg + k + l); for (int k = 0; k < 6; ++k) w.s[k] = 0x3f2e1d0cu ^ (uint32_t)(bsg * k); w.dd[0] = 0x14001400u; w.dd[1] = 0x14001400u; return;
#endif
  const uint8_t* qs = (const uint8_t*)T[3] + bsg * 128 + 16 * l;
  u4 a = *(const u4*)qs, b = *(const u4*)(qs + 256);
#pragma unroll
  for (int k = 0; k < 4; ++k) { w.q[k] = a[k]; w.q[4 + k] = b[k]; }
  const size_t bA = bsg + (l >> 3);
  const uint32_t* sA = (const uint32_t*)((const uint8_t*)T[2] + bA * 12);
  const uint32_t* sB = (const uint32_t*)((const uint8_t*)T[2] + (bA + 2) * 12);
  w.s[0] = sA[0]; w.s[1] = sA[1]; w.s[2] = sA[2]; w.s[3] = sB[0]; w.s[4] = sB[1]; w.s[5] = sB[2];
  const uint16_t* d = (const uint16_t*)T[0]; const uint16_t* dm = (const uint16_t*)T[1];
  w.dd[0] = (uint32_t)d[bA] | ((uint32_t)dm[bA] << 16);
  w.dd[1] = (uint32_t)d[bA + 2] | ((uint32_t)dm[bA + 2] << 16);
}
inline void ld_q6(WR& w, const uint64_t* T, size_t bsg, int l) {
#ifdef MEGA_NOLOAD
  for (int k = 0; k < 16; ++k) w.q[k] = 0x9a5c3e71u * (uint32_t)(bsg + k + l); for (int k = 0; k < 6; ++k) w.s[k] = 0x3f2e1d0cu ^ (uint32_t)(bsg * k); w.dd[0] = 0x14001400u; w.dd[1] = 0x14001400u; return;
#endif
  const uint8_t* ql = (const uint8_t*)T[0] + bsg * 128 + 16 * l;
  u4 a = *(const u4*)ql, b = *(const u4*)(ql + 256);
  const size_t bA = bsg + (l >> 3);
  const int qo = 32 * ((l >> 2) & 1) + 16 * (l & 1);
  u4 c = *(const u4*)((const uint8_t*)T[1] + bA * 64 + qo), e = *(const u4*)((const uint8_t*)T[1] + (bA + 2) * 64 + qo);
#pragma unroll
  for (int k = 0; k < 4; ++k) { w.q[k] = a[k]; w.q[4 + k] = b[k]; w.q[8 + k] = c[k]; w.q[12 + k] = e[k]; }
  const int slo = 8 * ((l >> 2) & 1) + (l & 3);
  const uint32_t* sA = (const uint32_t*)((const uint8_t*)T[2] + bA * 16 + (slo & ~3));
  const uint32_t* sB = (const uint32_t*)((const uint8_t*)T[2] + (bA + 2) * 16 + (slo & ~3));
  w.s[0] = sA[0]; w.s[1] = sA[1]; w.s[2] = sB[0]; w.s[3] = sB[1];
  const uint16_t* d = (const uint16_t*)T[3];
  w.dd[0] = (uint32_t)d[bA] | ((uint32_t)d[bA + 2] << 16);
}
#endif
// scale/min of sub-blocks 2j, 2j+1 (get_scale_min_k4) from 3 scale dwords s
static inline void q4_scmin(const uint32_t* s, int j, float& sc0, float& m0, float& sc1, float& m1) {
  const int sh = 16 * (j & 1);
  const uint32_t a0 = s[0] >> sh, a1 = s[1] >> sh, a2 = s[2] >> sh;
  if (j < 2) {
    sc0 = (float)(a0 & 63); m0 = (float)(a1 & 63); sc1 = (float)((a0 >> 8) & 63); m1 = (float)((a1 >> 8) & 63);
  } else {
    sc0 = (float)((a2 & 0xF) | (((a0 >> 6) & 3) << 4)); m0 = (float)(((a2 >> 4) & 0xF) | (((a1 >> 6) & 3) << 4));
    sc1 = (float)(((a2 >> 8) & 0xF) | (((a0 >> 14) & 3) << 4)); m1 = (float)(((a2 >> 12) & 0xF) | (((a1 >> 14) & 3) << 4));
  }
}
template <class XA>
inline float dot_q4(const WR& w, const XA& xv, const float* xs, int l) {
#ifdef MEGA_NOALU
  return (float)(w.q[0] ^ w.q[1] ^ w.q[2] ^ w.q[3] ^ w.q[4] ^ w.q[5] ^ w.q[6] ^ w.q[7] ^ w.s[0] ^ w.s[3] ^ w.dd[0] ^ w.dd[1]);
#endif
  float dg[4] = {0.f, 0.f, 0.f, 0.f};
#ifndef MEGA_NOHF
  // two nibbles per op: (q >> s) & 0x000F000F read as two fp16 denormals = n * 2^-24 (exact);
  // 16 independent accumulators (group g, position e) so the fma chains do not serialize
  float ac[4][4];
#pragma unroll
  for (int g = 0; g < 4; ++g)
#pragma unroll
    for (int e = 0; e < 4; ++e) ac[g][e] = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      const uint32_t q = w.q[4 * hb + k];
      const uint32_t m0 = q & 0x000F000Fu, m1 = (q >> 4) & 0x000F000Fu, m2 = (q >> 8) & 0x000F000Fu, m3 = (q >> 12) & 0x000F000Fu;
      const int xo = 32 * hb + 4 * k;
      float* lo = ac[2 * hb]; float* hi = ac[2 * hb + 1];
      lo[0] = sycl::fma(hf_lo(m0), xv[xo], lo[0]); lo[1] = sycl::fma(hf_lo(m2), xv[xo + 1], lo[1]);
      lo[2] = sycl::fma(hf_hi(m0), xv[xo + 2], lo[2]); lo[3] = sycl::fma(hf_hi(m2), xv[xo + 3], lo[3]);
      hi[0] = sycl::fma(hf_lo(m1), xv[xo + 16], hi[0]); hi[1] = sycl::fma(hf_lo(m3), xv[xo + 17], hi[1]);
      hi[2] = sycl::fma(hf_hi(m1), xv[xo + 18], hi[2]); hi[3] = sycl::fma(hf_hi(m3), xv[xo + 19], hi[3]);
    }
#pragma unroll
  for (int g = 0; g < 4; ++g) dg[g] = (ac[g][0] + ac[g][1]) + (ac[g][2] + ac[g][3]);
#pragma unroll
  for (int g = 0; g < 4; ++g) dg[g] *= HF_SCALE;
#else
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int i = 4 * k + e;
      const uint32_t a = w.q[k] >> (8 * e), b = w.q[4 + k] >> (8 * e);
      dg[0] = sycl::fma((float)(a & 0xF), xv[i], dg[0]);
      dg[1] = sycl::fma((float)((a >> 4) & 0xF), xv[16 + i], dg[1]);
      dg[2] = sycl::fma((float)(b & 0xF), xv[32 + i], dg[2]);
      dg[3] = sycl::fma((float)((b >> 4) & 0xF), xv[48 + i], dg[3]);
    }
#endif
  const int j = MEGA_L32 ? (l & 3) : ((l & 7) >> 1);
  float sa0, ma0, sa1, ma1, sb0, mb0, sb1, mb1;
  q4_scmin(w.s, j, sa0, ma0, sa1, ma1);
  q4_scmin(w.s + 3, j, sb0, mb0, sb1, mb1);
  const float dA = d_h2f(w.dd[0] & 0xffff), mA = d_h2f(w.dd[0] >> 16), dB = d_h2f(w.dd[1] & 0xffff), mB = d_h2f(w.dd[1] >> 16);
#if MEGA_L32
  (void)sb0; (void)mb0; (void)sb1; (void)mb1; (void)dB; (void)mB;
  return dA * (sa0 * (dg[0] + dg[2]) + sa1 * (dg[1] + dg[3])) - mA * (ma0 * (xs[0] + xs[2]) + ma1 * (xs[1] + xs[3]));
#else
  return dA * (sa0 * dg[0] + sa1 * dg[1]) - mA * (ma0 * xs[0] + ma1 * xs[1]) + dB * (sb0 * dg[2] + sb1 * dg[3]) - mB * (mb0 * xs[2] + mb1 * xs[3]);
#endif
}
// two Q4_K rows that share the same x (gate and up rows of one pair): x read once (L32 layout)
template <class XA>
inline void dot2_q4(const WR& w0, const WR& w1, const XA& xv, const float* xs, int l, float& y0, float& y1) {
  float a0[4][4], a1[4][4];
#pragma unroll
  for (int g = 0; g < 4; ++g)
#pragma unroll
    for (int e = 0; e < 4; ++e) { a0[g][e] = 0.f; a1[g][e] = 0.f; }
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      const int xo = 32 * hb + 4 * k;
      const float x0 = xv[xo], x1 = xv[xo + 1], x2 = xv[xo + 2], x3 = xv[xo + 3];
      const float x4 = xv[xo + 16], x5 = xv[xo + 17], x6 = xv[xo + 18], x7 = xv[xo + 19];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const uint32_t q = (r ? w1 : w0).q[4 * hb + k];
        float (&ac)[4][4] = r ? a1 : a0;
        const uint32_t m0 = q & 0x000F000Fu, m1 = (q >> 4) & 0x000F000Fu, m2 = (q >> 8) & 0x000F000Fu, m3 = (q >> 12) & 0x000F000Fu;
        float* lo = ac[2 * hb]; float* hi = ac[2 * hb + 1];
        lo[0] = sycl::fma(hf_lo(m0), x0, lo[0]); lo[1] = sycl::fma(hf_lo(m2), x1, lo[1]);
        lo[2] = sycl::fma(hf_hi(m0), x2, lo[2]); lo[3] = sycl::fma(hf_hi(m2), x3, lo[3]);
        hi[0] = sycl::fma(hf_lo(m1), x4, hi[0]); hi[1] = sycl::fma(hf_lo(m3), x5, hi[1]);
        hi[2] = sycl::fma(hf_hi(m1), x6, hi[2]); hi[3] = sycl::fma(hf_hi(m3), x7, hi[3]);
      }
    }
  const int j = MEGA_L32 ? (l & 3) : ((l & 7) >> 1);
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const WR& w = r ? w1 : w0;
    float (&ac)[4][4] = r ? a1 : a0;
    float dg[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) dg[g] = ((ac[g][0] + ac[g][1]) + (ac[g][2] + ac[g][3])) * HF_SCALE;
    float sa0, ma0, sa1, ma1;
    q4_scmin(w.s, j, sa0, ma0, sa1, ma1);
    const float dA = d_h2f(w.dd[0] & 0xffff), mA = d_h2f(w.dd[0] >> 16);
    // L32: both halves are the same block, sub-blocks 2j (g0, g2) and 2j+1 (g1, g3)
    const float y = dA * (sa0 * (dg[0] + dg[2]) + sa1 * (dg[1] + dg[3])) - mA * (ma0 * (xs[0] + xs[2]) + ma1 * (xs[1] + xs[3]));
    if (r) y1 = y; else y0 = y;
  }
}
// two Q6_K rows that share the same x: x read once (L32 layout: one block, one d per row)
template <class XA>
inline void dot2_q6(const WR& w0, const WR& w1, const XA& xv, const float* xs, int l, float& y0, float& y1) {
  const int hs = 2 * (l & 1);
  float a0[4][4], a1[4][4];
#pragma unroll
  for (int g = 0; g < 4; ++g)
#pragma unroll
    for (int e = 0; e < 4; ++e) { a0[g][e] = 0.f; a1[g][e] = 0.f; }
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      const int xo = 32 * hb + 4 * k;
      const float x0 = xv[xo], x1 = xv[xo + 1], x2 = xv[xo + 2], x3 = xv[xo + 3];
      const float x4 = xv[xo + 16], x5 = xv[xo + 17], x6 = xv[xo + 18], x7 = xv[xo + 19];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const WR& w = r ? w1 : w0;
        float (&ac)[4][4] = r ? a1 : a0;
        const uint32_t q = w.q[4 * hb + k], h = w.q[8 + 4 * hb + k] >> hs;
        const uint32_t v0 = (q & 0x000F000Fu) | ((h << 4) & 0x00300030u);
        const uint32_t v1 = ((q >> 4) & 0x000F000Fu) | (h & 0x00300030u);
        const uint32_t v2 = ((q >> 8) & 0x000F000Fu) | ((h >> 4) & 0x00300030u);
        const uint32_t v3 = ((q >> 12) & 0x000F000Fu) | ((h >> 8) & 0x00300030u);
        float* lo = ac[2 * hb]; float* hi = ac[2 * hb + 1];
        lo[0] = sycl::fma(hf_lo(v0), x0, lo[0]); lo[1] = sycl::fma(hf_lo(v2), x1, lo[1]);
        lo[2] = sycl::fma(hf_hi(v0), x2, lo[2]); lo[3] = sycl::fma(hf_hi(v2), x3, lo[3]);
        hi[0] = sycl::fma(hf_lo(v1), x4, hi[0]); hi[1] = sycl::fma(hf_lo(v3), x5, hi[1]);
        hi[2] = sycl::fma(hf_hi(v1), x6, hi[2]); hi[3] = sycl::fma(hf_hi(v3), x7, hi[3]);
      }
    }
  const int sh = 16 * (l & 1);
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const WR& w = r ? w1 : w0;
    float (&ac)[4][4] = r ? a1 : a0;
    float dg[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) dg[g] = ((ac[g][0] + ac[g][1]) + (ac[g][2] + ac[g][3])) * HF_SCALE - 32.f * xs[g];
    const float s0 = (float)(int8_t)((w.s[0] >> sh) & 0xff), s1 = (float)(int8_t)((w.s[1] >> sh) & 0xff);
    const float s2 = (float)(int8_t)((w.s[2] >> sh) & 0xff), s3 = (float)(int8_t)((w.s[3] >> sh) & 0xff);
    const float y = d_h2f(w.dd[0] & 0xffff) * ((s0 * dg[0] + s1 * dg[1]) + (s2 * dg[2] + s3 * dg[3]));
    if (r) y1 = y; else y0 = y;
  }
}
template <class XA>
inline float dot_q6(const WR& w, const XA& xv, const float* xs, int l) {
#ifdef MEGA_NOALU
  return (float)(w.q[0] ^ w.q[1] ^ w.q[2] ^ w.q[3] ^ w.q[4] ^ w.q[5] ^ w.q[6] ^ w.q[7] ^ w.q[8] ^ w.q[12] ^ w.s[0] ^ w.s[2] ^ w.dd[0]);
#endif
  const int hs = MEGA_L32 ? 2 * (l & 1) : 2 * ((l >> 1) & 1);
  float dg[4] = {0.f, 0.f, 0.f, 0.f};
#ifndef MEGA_NOHF
  float ac[4][4];
#pragma unroll
  for (int g = 0; g < 4; ++g)
#pragma unroll
    for (int e = 0; e < 4; ++e) ac[g][e] = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      const uint32_t q = w.q[4 * hb + k], h = w.q[8 + 4 * hb + k] >> hs;
      const uint32_t v0 = (q & 0x000F000Fu) | ((h << 4) & 0x00300030u);
      const uint32_t v1 = ((q >> 4) & 0x000F000Fu) | (h & 0x00300030u);
      const uint32_t v2 = ((q >> 8) & 0x000F000Fu) | ((h >> 4) & 0x00300030u);
      const uint32_t v3 = ((q >> 12) & 0x000F000Fu) | ((h >> 8) & 0x00300030u);
      const int xo = 32 * hb + 4 * k;
      float* lo = ac[2 * hb]; float* hi = ac[2 * hb + 1];
      lo[0] = sycl::fma(hf_lo(v0), xv[xo], lo[0]); lo[1] = sycl::fma(hf_lo(v2), xv[xo + 1], lo[1]);
      lo[2] = sycl::fma(hf_hi(v0), xv[xo + 2], lo[2]); lo[3] = sycl::fma(hf_hi(v2), xv[xo + 3], lo[3]);
      hi[0] = sycl::fma(hf_lo(v1), xv[xo + 16], hi[0]); hi[1] = sycl::fma(hf_lo(v3), xv[xo + 17], hi[1]);
      hi[2] = sycl::fma(hf_hi(v1), xv[xo + 18], hi[2]); hi[3] = sycl::fma(hf_hi(v3), xv[xo + 19], hi[3]);
    }
#pragma unroll
  for (int g = 0; g < 4; ++g) dg[g] = (ac[g][0] + ac[g][1]) + (ac[g][2] + ac[g][3]);
#pragma unroll
  for (int g = 0; g < 4; ++g) dg[g] *= HF_SCALE;
#else
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int i = 4 * k + e;
      const uint32_t a = w.q[k] >> (8 * e), b = w.q[4 + k] >> (8 * e);
      const uint32_t ha = w.q[8 + k] >> (8 * e + hs), hb = w.q[12 + k] >> (8 * e + hs);
      dg[0] = sycl::fma((float)((a & 0xF) | ((ha & 3) << 4)), xv[i], dg[0]);
      dg[1] = sycl::fma((float)(((a >> 4) & 0xF) | (((ha >> 4) & 3) << 4)), xv[16 + i], dg[1]);
      dg[2] = sycl::fma((float)((b & 0xF) | ((hb & 3) << 4)), xv[32 + i], dg[2]);
      dg[3] = sycl::fma((float)(((b >> 4) & 0xF) | (((hb >> 4) & 3) << 4)), xv[48 + i], dg[3]);
    }
#endif
  const int sh = MEGA_L32 ? 16 * (l & 1) : 8 * (l & 3);
  const float s0 = (float)(int8_t)((w.s[0] >> sh) & 0xff), s1 = (float)(int8_t)((w.s[1] >> sh) & 0xff);
  const float s2 = (float)(int8_t)((w.s[2] >> sh) & 0xff), s3 = (float)(int8_t)((w.s[3] >> sh) & 0xff);
  const float dA = d_h2f(w.dd[0] & 0xffff), dB = d_h2f(w.dd[0] >> 16);
  return dA * (s0 * (dg[0] - 32.f * xs[0]) + s1 * (dg[1] - 32.f * xs[1])) + dB * (s2 * (dg[2] - 32.f * xs[2]) + s3 * (dg[3] - 32.f * xs[3]));
}

// L2 prefetch of [p, p + bytes) spread over the WG (64 B per work-item per step)
inline void pf_span(const void* p, uint32_t bytes, int tid) {
  for (uint32_t off = (uint32_t)tid * 64u; off < bytes; off += (uint32_t)WGS * 64u)
    syclex::prefetch((void*)((const uint8_t*)p + off), 64, syclex::properties{syclex::prefetch_hint_L2});
}
// rows [r0, r0 + n) of a tensor (Q4_K or Q6_K SoA), nbk blocks per row
inline void pf_rows(const uint64_t* t, bool q6, int r0, int n, int nbk, int tid) {
  const uint32_t b0 = (uint32_t)r0 * nbk, nb = (uint32_t)n * nbk;
  if (!q6) { pf_span((const uint8_t*)t[3] + (size_t)b0 * 128, nb * 128, tid); pf_span((const uint8_t*)t[2] + (size_t)b0 * 12, nb * 12, tid);
             pf_span((const uint8_t*)t[0] + (size_t)b0 * 2, nb * 2, tid); pf_span((const uint8_t*)t[1] + (size_t)b0 * 2, nb * 2, tid); }
  else { pf_span((const uint8_t*)t[0] + (size_t)b0 * 128, nb * 128, tid); pf_span((const uint8_t*)t[1] + (size_t)b0 * 64, nb * 64, tid);
         pf_span((const uint8_t*)t[2] + (size_t)b0 * 16, nb * 16, tid); pf_span((const uint8_t*)t[3] + (size_t)b0 * 2, nb * 2, tid); }
}
#ifndef MEGA_DPAIR
#define MEGA_DPAIR 1
#endif
#ifndef MEGA_HPT
#ifdef MEGA_G128
#define MEGA_HPT 2
#else
#define MEGA_HPT 8   // one SG = all 8 q heads of the kv head: K/V rows are read once per WG
#endif
#endif
#ifndef MEGA_PRE
#define MEGA_PRE 0
#endif
#ifndef MEGA_SPF
#define MEGA_SPF 0
#endif
#ifndef MEGA_SPFK
#define MEGA_SPFK 4
#endif
#ifndef MEGA_SPFE
#define MEGA_SPFE 4
#endif
#ifndef MEGA_EPF
#define MEGA_EPF 0
#endif
#ifndef MEGA_BPO
#define MEGA_BPO 0
#endif
#ifndef MEGA_CPG
#define MEGA_CPG 0
#endif
#ifndef MEGA_HPF1N
#define MEGA_HPF1N 128
#endif
#ifndef MEGA_HPF2N
#define MEGA_HPF2N 4
#endif
#ifndef MEGA_HPF4N
#define MEGA_HPF4N 2
#endif
#ifndef MEGA_HPF8N
#define MEGA_HPF8N 3
#endif
#ifndef MEGA_HPF32N
#define MEGA_HPF32N 2
#endif
#ifndef MEGA_HPF16N
#define MEGA_HPF16N 1
#endif
#ifndef MEGA_HPF
#define MEGA_HPF 63
#endif

struct MegaSimt {
  Params p;
  sycl::local_accessor<float, 1> slm;
  auto get(syclex::properties_tag) const { return syclex::properties{intelex::grf_size<MEGA_GRF>}; }

  // cos/sin of rotary slots i0..i0+7 (SLM copy filled once per launch)
  inline void rope8(float* cc, float* ssn, int i0, int, const float*) const {
#pragma unroll
    for (int e = 0; e < 8; ++e) { cc[e] = slm[SROPE + i0 + e]; ssn[e] = slm[SROPE + 64 + i0 + e]; }
  }
  // x straight from SLM: element i of the lane's 64 = slm[base + go(i >> 4) + (i & 15)]
  template <bool Q6> struct XSlm {
    const MegaSimt* m; int base;
    float operator[](int i) const {
      const int g = i >> 4;
      const int go = Q6 ? GO6[g] : GO4[g];
      return m->slm[base + go + (i & 15)];
    }
  };
  inline void xsum(float* xs, int region, int ks, int l, bool q6) const {
    const int base = region + ks * 1024 + (q6 ? base6(l) : base4(l));
    const int go[4] = {q6 ? GO6[0] : GO4[0], q6 ? GO6[1] : GO4[1], q6 ? GO6[2] : GO4[2], q6 ? GO6[3] : GO4[3]};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      float s = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) s += slm[base + go[g] + i];
      xs[g] = s;
    }
  }
  // x values of lane l of the K-split ks (layout of Q4_K or Q6_K), from SLM X or global
  inline void xv_slm(float* xv, float* xs, int ks, int l, bool q6) const {
    const int base = ks * 1024 + (q6 ? base6(l) : base4(l));
    const int go[4] = {0, q6 ? 64 : 32, 512, q6 ? 576 : 544};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      float s = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) { xv[16 * g + i] = slm[SX + base + go[g] + i]; s += xv[16 * g + i]; }
      xs[g] = s;
    }
  }
  inline void xv_glob(float* xv, float* xs, int ks, int l, bool q6, const float* src) const {
    const int base = ks * 1024 + (q6 ? base6(l) : base4(l));
    const int go[4] = {0, q6 ? 64 : 32, 512, q6 ? 576 : 544};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      float s = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        f4 v = ucl((const f4*)(src + base + go[g] + 4 * i));
        xv[16 * g + 4 * i] = v[0]; xv[16 * g + 4 * i + 1] = v[1]; xv[16 * g + 4 * i + 2] = v[2]; xv[16 * g + 4 * i + 3] = v[3];
        s += (v[0] + v[1]) + (v[2] + v[3]);
      }
      xs[g] = s;
    }
  }
  // RMSNorm(src) * w -> SLM X (every WG)
  inline void norm_to_slm(sycl::nd_item<1> it, const float* src, const float* w, int z = 0) const {
    if (p.dbg & 2048) return;
    constexpr int PT = 2048 / WGS;
    const int tid = it.get_local_linear_id() + z;
    float v[PT], w4[PT], ss = 0.f;
    if constexpr (PT == 4) {
      const f4 a = ucl4(src + PT * tid), b = *(const f4*)(w + PT * tid);
#pragma unroll
      for (int k = 0; k < 4; ++k) { v[k] = a[k]; w4[k] = b[k]; }
    } else {
#pragma unroll
      for (int k = 0; k < PT; ++k) { v[k] = ucl(src + PT * tid + k); w4[k] = w[PT * tid + k]; }
    }
#pragma unroll
    for (int k = 0; k < PT; ++k) ss += v[k] * v[k];
    ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
    const float rs = sycl::rsqrt(ss / 2048.f + p.eps);
#pragma unroll
    for (int k = 0; k < PT; ++k) slm[SX + PT * tid + k] = v[k] * rs * w4[k];
    sycl::group_barrier(it.get_group());
  }

  // GEMV. info(v, T, bi0, q6) maps virtual row v -> tensor + first block index. Row group G owns
  // v = G + NG*i (i < NI); BATCH rows in flight + BATCH preloaded. Partials go to SLM (SATT area,
  // [sgid][i]); one barrier at the end; then epi(lane, G, NI, fetch) on the ks == 0 sub-group,
  // fetch(i) = fixed-order sum of the KS partials of entry i.
  template <int BATCH> struct GS { WR cur[BATCH] = {}; bool q6c[BATCH] = {}; };
  // first row batch of a GEMV, issued before the stage's norm / merge / copy (weights do not depend on it)
  template <int KS, int BATCH, class Info>
  inline void gemv_pre(sycl::nd_item<1> it, int nrows, Info info, GS<BATCH>& st, int z = 0) const {
    constexpr int NRG = NSG / KS, NG = NWG * NRG;
    auto sg = it.get_sub_group();
    const int sgid = sg.get_group_linear_id() + z, lane = sg.get_local_linear_id() + z, wg = it.get_group(0) + z;
    const int rg = sgid / KS, ks = sgid % KS;
    const bool active = sgid < NRG * KS;
    const int G = wg * NRG + rg;
#pragma unroll
    for (int b = 0; b < BATCH; ++b) {
      const int v = G + NG * b;
      st.q6c[b] = false;
      if (active && v < nrows) {
        const uint64_t* T; size_t bi0; bool is6;
        info(v, T, bi0, is6);
        st.q6c[b] = is6;
        if (is6) ld_q6(st.cur[b], T, bi0 + 4 * ks, lane); else ld_q4(st.cur[b], T, bi0 + 4 * ks, lane);
      }
    }
  }
  template <int KS, int BATCH, bool MIX = false, bool PAIR = false, class Info, class Epi, class PF = NoPf, class PFI = NoPfi>
  inline void gemv(sycl::nd_item<1> it, int nrows, int region, const float* xs4, const float* xs6, Info info, Epi epi, int z = 0, GS<BATCH>* pre = nullptr, PF pf = PF{}, PFI pfi = PFI{}) const {
    constexpr int NRG = NSG / KS, NG = NWG * NRG;
    auto sg = it.get_sub_group();
    const int sgid = sg.get_group_linear_id() + z, lane = sg.get_local_linear_id() + z, wg = it.get_group(0) + z;
    const int rg = sgid / KS, ks = sgid % KS;
    const bool active = sgid < NRG * KS;
    const int G = wg * NRG + rg;
    const int u = ks * 16 + lane;
    const int NI = (nrows + NG - 1) / NG, NBT = (NI + BATCH - 1) / BATCH;
    // zero-init: conditionally-written locals become loop-carried phis across the layer loop
    WR cur[BATCH] = {}, nxt[BATCH] = {};
    bool q6c[BATCH] = {}, q6n[BATCH] = {};
    auto load = [&](WR* w, bool* q6, int bt) {
#pragma unroll
      for (int b = 0; b < BATCH; ++b) {
        const int v = G + NG * (bt * BATCH + b);
        q6[b] = false;
        if (active && v < nrows) {
          const uint64_t* T; size_t bi0; bool is6;
          info(v, T, bi0, is6);
          q6[b] = is6;
          if (is6) ld_q6(w[b], T, bi0 + 4 * ks, lane); else ld_q4(w[b], T, bi0 + 4 * ks, lane);
        }
      }
    };
    if (pre) {
#pragma unroll
      for (int b = 0; b < BATCH; ++b) { cur[b] = pre->cur[b]; q6c[b] = pre->q6c[b]; }
    } else load(cur, q6c, 0);
#if MEGA_PP
    // ping-pong buffers: no cur = nxt register copies (24 dwords per row unit)
    auto process = [&](WR* W, bool* Q, int bt) {
      if constexpr (PAIR && MEGA_L32 && BATCH == 2) {
        const int i = bt * 2, v = G + NG * i;
        float y0 = 0.f, y1 = 0.f;
        const bool ok0 = active && v < nrows, ok1 = active && v + NG < nrows;
        if (ok0 && ok1 && Q[0] == Q[1]) {
          if (Q[0]) dot2_q6(W[0], W[1], XSlm<true>{this, region + ks * 1024 + base6(lane)}, xs6, lane, y0, y1);
          else dot2_q4(W[0], W[1], XSlm<false>{this, region + ks * 1024 + base4(lane)}, xs4, lane, y0, y1);
        } else {
          if (ok0) y0 = Q[0] ? dot_q6(W[0], XSlm<true>{this, region + ks * 1024 + base6(lane)}, xs6, lane)
                               : dot_q4(W[0], XSlm<false>{this, region + ks * 1024 + base4(lane)}, xs4, lane);
          if (ok1) y1 = Q[1] ? dot_q6(W[1], XSlm<true>{this, region + ks * 1024 + base6(lane)}, xs6, lane)
                               : dot_q4(W[1], XSlm<false>{this, region + ks * 1024 + base4(lane)}, xs4, lane);
        }
        y0 = sycl::reduce_over_group(sg, y0, sycl::plus<float>());
        y1 = sycl::reduce_over_group(sg, y1, sycl::plus<float>());
        if (active && lane == 0) { if (i < NI) slm[SATT + sgid * NI + i] = y0; if (i + 1 < NI) slm[SATT + sgid * NI + i + 1] = y1; }
      } else
#pragma unroll
      for (int b = 0; b < BATCH; ++b) {
        const int i = bt * BATCH + b, v = G + NG * i;
        float y = 0.f;
        if (active && v < nrows) {
          if (Q[b]) y = dot_q6(W[b], XSlm<true>{this, region + ks * 1024 + base6(lane)}, xs6, lane);
          else y = dot_q4(W[b], XSlm<false>{this, region + ks * 1024 + base4(lane)}, xs4, lane);
        }
        y = sycl::reduce_over_group(sg, y, sycl::plus<float>());
        if (active && lane == 0 && i < NI) slm[SATT + sgid * NI + i] = y;
      }
    };
    for (int bt = 0; bt < NBT; bt += 2) {
      if (bt + 1 < NBT) load(nxt, q6n, bt + 1);
      process(cur, q6c, bt);
      if (bt + 1 < NBT) {
        if (bt + 2 < NBT) load(cur, q6c, bt + 2);
        process(nxt, q6n, bt + 1);
      }
    }
#else
    for (int bt = 0; bt < NBT; ++bt) {
      if (bt + 1 < NBT) load(nxt, q6n, bt + 1);
      pfi(bt);   // interleaved L2 prefetch of the next stage, queued behind this SG's own weight loads
      if constexpr (PAIR && MEGA_L32 && BATCH == 2) {
        const int i = bt * 2, v = G + NG * i;
        float y0 = 0.f, y1 = 0.f;
        const bool ok0 = active && v < nrows, ok1 = active && v + NG < nrows;
        if (ok0 && ok1 && q6c[0] == q6c[1]) {
          if (q6c[0]) dot2_q6(cur[0], cur[1], XSlm<true>{this, region + ks * 1024 + base6(lane)}, xs6, lane, y0, y1);
          else dot2_q4(cur[0], cur[1], XSlm<false>{this, region + ks * 1024 + base4(lane)}, xs4, lane, y0, y1);
        } else {
          if (ok0) y0 = q6c[0] ? dot_q6(cur[0], XSlm<true>{this, region + ks * 1024 + base6(lane)}, xs6, lane)
                               : dot_q4(cur[0], XSlm<false>{this, region + ks * 1024 + base4(lane)}, xs4, lane);
          if (ok1) y1 = q6c[1] ? dot_q6(cur[1], XSlm<true>{this, region + ks * 1024 + base6(lane)}, xs6, lane)
                               : dot_q4(cur[1], XSlm<false>{this, region + ks * 1024 + base4(lane)}, xs4, lane);
        }
        y0 = sycl::reduce_over_group(sg, y0, sycl::plus<float>());
        y1 = sycl::reduce_over_group(sg, y1, sycl::plus<float>());
        if (active && lane == 0) { if (i < NI) slm[SATT + sgid * NI + i] = y0; if (i + 1 < NI) slm[SATT + sgid * NI + i + 1] = y1; }
      } else
#pragma unroll
      for (int b = 0; b < BATCH; ++b) {
        const int i = bt * BATCH + b, v = G + NG * i;
        float y = 0.f;
        if (active && v < nrows) {
          if (q6c[b]) y = dot_q6(cur[b], XSlm<true>{this, region + ks * 1024 + base6(lane)}, xs6, lane);
          else y = dot_q4(cur[b], XSlm<false>{this, region + ks * 1024 + base4(lane)}, xs4, lane);
        }
        y = sycl::reduce_over_group(sg, y, sycl::plus<float>());
        if (active && lane == 0 && i < NI) slm[SATT + sgid * NI + i] = y;
      }
#pragma unroll
      for (int b = 0; b < BATCH; ++b) { cur[b] = nxt[b]; q6c[b] = q6n[b]; }
    }
#endif
    pf();   // early L2 prefetch of the next stage (this SG's rows are done; DRAM is draining)
    wg_bar(it.get_group());
    if (active && ks == 0) {
      auto fetch = [&](int i) {
        float v = 0.f;
#pragma unroll
        for (int k = 0; k < KS; ++k) v += slm[SATT + (rg * KS + k) * NI + i];
        return v;
      };
      epi(lane, G, NI, fetch);
    }
    wg_bar(it.get_group());
  }

  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    auto sg = it.get_sub_group();
    const int tid0 = it.get_local_linear_id(), wg0 = it.get_group(0);
    const int sgid0 = sg.get_group_linear_id(), lane0 = sg.get_local_linear_id();
    const int nst = (p.stop >= 1 && p.stop <= 5) ? p.stop - 1 : 5;
    const bool work = p.stop != 10;
    uint32_t sync_k = p.call;
    const float scale = 0.08838834764831845f;
    { const int l = 0; (void)l; TSREC2(0); }
    // RoPE cos/sin of this launch position: the host table, or the engine formula (f32 pow/cos/sin)
    if (tid0 < 64) {
      if (p.rope_cs) { slm[SROPE + tid0] = p.rope_cs[tid0]; slm[SROPE + 64 + tid0] = p.rope_cs[64 + tid0]; }
      else {
        const float freq = (float)p.pos * sycl::pow(p.theta, -2.0f * (float)tid0 / 128.0f);
        slm[SROPE + tid0] = sycl::cos(freq); slm[SROPE + 64 + tid0] = sycl::sin(freq);
      }
    }
    sycl::group_barrier(it.get_group());

    for (int l = 0; l < p.n_layers; ++l) {
      const uint64_t* T = p.layers[l].f;
      if (p.dbg & 16384) continue;
      if ((MEGA_STAGES >> 0) & 1) if (nst >= 1) {
        STAGE_Z
        TSREC(0);
        // ---- A: norm + QKV (2560 rows) ----
#ifndef MEGA_KVPF
#define MEGA_KVPF 0
#endif
        if (MEGA_KVPF && work) {
          // L2 prefetch of this WG's KV history for stage B (DRAM is idle-ish during the small A stage)
          const int32_t* bt = (const int32_t*)T[33] + z;
          const int ps = p.page_size + z, Tn = p.pos + z, h = wg & 1, part = wg >> 1;
          const int wlo = (int)((long)Tn * part / 16), whi = (int)((long)Tn * (part + 1) / 16);
          const uint16_t* kv = (const uint16_t*)T[(tid & 4) ? 32 : 31];
          for (int t = wlo + (tid >> 3); t < whi; t += WGS / 8) {
            const size_t row = (size_t)bt[t / ps] * ps + t % ps;
            syclex::prefetch((void*)(kv + row * 256 + h * 128 + (tid & 3) * 32), 64,
                             syclex::properties{syclex::prefetch_hint_L2});
          }
        }
        const bool v6 = T[28] & 1;
        auto infoA = [&](int v, const uint64_t*& t, size_t& bi0, bool& is6) {
          if (v < 2048) { t = T; bi0 = (size_t)v * 8; is6 = false; }
          else if (v < 2304) { t = T + 4; bi0 = (size_t)(v - 2048) * 8; is6 = false; }
          else { t = T + 8; bi0 = (size_t)(v - 2304) * 8; is6 = v6; }
        };
        GS<GB_A> preA; if (MEGA_PRE && work) gemv_pre<2, GB_A>(it, QKV, infoA, preA, z);
        auto pfA = [&]() { if (MEGA_HPF & 1) {
            const int32_t* bt = (const int32_t*)T[33] + z; const int ps = p.page_size + z, Tn = p.pos + z, h = wg & 1, part = wg >> 1;
            const int wlo = (int)((long)Tn * part / 16), whi = (int)((long)Tn * (part + 1) / 16), wend = sycl::min(whi, wlo + MEGA_HPF1N);
            const uint16_t* kv = (const uint16_t*)T[(tid & 4) ? 32 : 31];
            for (int t = wlo + (tid >> 3); t < wend; t += WGS / 8) {
              const size_t row = (size_t)bt[t / ps] * ps + t % ps;
              syclex::prefetch((void*)(kv + row * 256 + h * 128 + (tid & 3) * 32), 64, syclex::properties{syclex::prefetch_hint_L2});
            } } };
        norm_to_slm(it, p.hb, (const float*)T[29], z);
        TSREC(10);
        if (work) {
          float xs4[4], xs6[4]; xsum(xs4, SX, sgid & 1, lane, false); xsum(xs6, SX, sgid & 1, lane, true);
          gemv<2, GB_A, true, MEGA_DPAIR>(it, QKV, SX, xs4, xs6, infoA,
              [&](int ln, int G, int NI, auto fetch) { for (int i = ln; i < NI; i += 16) { const int v = G + NG_A * i; if (v < QKV) p.qkv[v] = fetch(i); } }, z, MEGA_PRE ? &preA : nullptr, [&]() { if (MEGA_EPF & 1) pfA(); });
        }
        TSREC(1);
        ++sync_k; gsync(it, p.cnt, NWG * sync_k, p.dbg, [&]() { if (!(MEGA_EPF & 1)) pfA(); });
      }
      if ((MEGA_STAGES >> 1) & 1) if (nst >= 2) {
        STAGE_Z
        TSREC(2);
        // ---- B: attention; WG -> kv head wg&1, part wg>>1 of 16; SG -> token sub-range ----
        if (MEGA_SPF & 1) for (int i = 0; i < 4; ++i) pf_rows(T + 12, false, wg * 16 + 512 * i, 16, 8, tid);
        if (MEGA_SPF & 2) for (int k = 0; k < MEGA_SPFK; ++k) { pf_rows(T + 16, false, wg * 16 + 512 * k, 16, 8, tid); pf_rows(T + 20, false, wg * 16 + 512 * k, 16, 8, tid); }
        if (work && !(p.dbg & 64)) {
          const float* rope_cs = p.rope_cs + z;
          const int32_t* block_table = (const int32_t*)T[33] + z;
          const int page_size = p.page_size + z, pos = p.pos + z;
          // QHPT 4: sub-group = (head group hg = sgid & 1: q heads 4hg..4hg+3 of kv head h, token slice sgid >> 1 of 16)
          constexpr int HPT = MEGA_HPT, NHG = 8 / HPT, NSL = NSG / NHG;   // q heads per SG, head groups, token slices
          const int h = wg & 1, part = wg >> 1, Tn = pos, d0 = lane * 8, hg = sgid % NHG, slice = sgid / NHG;
          const int wlo = (int)((long)Tn * part / 16), whi = (int)((long)Tn * (part + 1) / 16);
          const int n_w = whi - wlo;
#if MEGA_KVIL
          // interleaved: SG `slice` takes the 2-token chunks slice, slice + NSL, ... of the WG range (all SGs advance
          // on the same front); every SG of the last part knows the new token's k / v
          (void)n_w;
          const int tlo = wlo + MEGA_TB * slice, thi = whi;
          const bool has_new = (part == 15);
#else
          const int tlo = wlo + (int)((long)n_w * slice / NSL), thi = wlo + (int)((long)n_w * (slice + 1) / NSL);
          const bool has_new = (part == 15 && slice == NSL - 1);
#endif
          const uint16_t* kp = (const uint16_t*)T[31];
          const uint16_t* vp = (const uint16_t*)T[32];
          uint32_t knb[4] = {0, 0, 0, 0}, vnb[4] = {0, 0, 0, 0};  // new token, packed bf16 pairs
          if ((has_new || (wg == 0 && sgid < 2)) && !(p.dbg & 262144)) {
            const int hh = has_new ? h : sgid;
            const int i0 = d0 & 63;
            const float* kb = p.qkv + 2048 + hh * 128 + i0;
            f4 a0 = ucl((const f4*)kb), a1 = ucl((const f4*)(kb + 4)), b0 = ucl((const f4*)(kb + 64)), b1 = ucl((const f4*)(kb + 68));
            float x0[8] = {a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3]};
            float x1[8] = {b0[0], b0[1], b0[2], b0[3], b1[0], b1[1], b1[2], b1[3]};
            const float* vb = p.qkv + 2304 + hh * 128 + d0;
            f4 v0 = ucl((const f4*)vb), v1 = ucl((const f4*)(vb + 4));
            float vv[8] = {v0[0], v0[1], v0[2], v0[3], v1[0], v1[1], v1[2], v1[3]};
            float rc[8], rs[8];
            rope8(rc, rs, i0, pos, p.rope_cs ? rope_cs : nullptr);
#pragma unroll
            for (int e = 0; e < 8; e += 2) {
              const float c_0 = rc[e], s_0 = rs[e], c_1 = rc[e + 1], s_1 = rs[e + 1];
              const float k0 = lane < 8 ? x0[e] * c_0 - x1[e] * s_0 : x0[e] * s_0 + x1[e] * c_0;
              const float k1 = lane < 8 ? x0[e + 1] * c_1 - x1[e + 1] * s_1 : x0[e + 1] * s_1 + x1[e + 1] * c_1;
              knb[e / 2] = d_f2bf(k0) | (d_f2bf(k1) << 16);
              vnb[e / 2] = d_f2bf(vv[e]) | (d_f2bf(vv[e + 1]) << 16);
            }
            if (wg == 0 && sgid < 2) {
              const int pg = block_table[pos / page_size];
              const size_t row = (size_t)pg * page_size + pos % page_size;
              *(u4*)((uint16_t*)kp + row * 256 + sgid * 128 + d0) = u4(knb[0], knb[1], knb[2], knb[3]);
              *(u4*)((uint16_t*)vp + row * 256 + sgid * 128 + d0) = u4(vnb[0], vnb[1], vnb[2], vnb[3]);
            }
          }
          float m[HPT], ls[HPT], acc[HPT][8];
#pragma unroll
          for (int j = 0; j < HPT; ++j) { m[j] = -1e30f; ls[j] = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[j][e] = 0.f; }
          const int tend = thi + (has_new ? 1 : 0);
          // the slice spans at most 2 pages in practice: look the block table up once per page
          const int pfirst = tlo / page_size;
          const int pg0 = block_table[pfirst];
          const int pg1 = ((pfirst + 1) * page_size < Tn) ? block_table[pfirst + 1] : pg0;
#if MEGA_KVIL
          // block-table entries of this WG's token range -> SLM (the q block's barrier publishes them)
          const int wp0 = wlo / page_size;
          const int wpn = (sycl::min(whi, Tn) - 1) / page_size - wp0 + 1;
          if (tid < wpn && tid < 64) slm[SMISC + 256 + tid] = sycl::bit_cast<float>(block_table[wp0 + tid]);
#endif
          constexpr int TB = MEGA_TB;
          u4 kc[TB] = {}, vc[TB] = {}, kx[TB] = {}, vx[TB] = {};
          auto ldb = [&](u4* kr, u4* vr, int t0) {
#pragma unroll
            for (int t = 0; t < TB; ++t) {
              const int tok = t0 + t;
              if (tok < tend && tok < Tn) {
                const int pi = tok / page_size;
#if MEGA_KVIL
                const int pg = (pi - wp0 < 64) ? sycl::bit_cast<int>(slm[SMISC + 256 + pi - wp0]) : block_table[pi];
#else
                const int pg = pi == pfirst ? pg0 : (pi == pfirst + 1 ? pg1 : block_table[pi]);
#endif
                const size_t row = (size_t)pg * page_size + tok % page_size;
                kr[t] = *(const u4*)(kp + row * 256 + h * 128 + d0);
                vr[t] = *(const u4*)(vp + row * 256 + h * 128 + d0);
              } else {
                kr[t] = u4(knb[0], knb[1], knb[2], knb[3]);
                vr[t] = u4(vnb[0], vnb[1], vnb[2], vnb[3]);
              }
            }
          };
#ifndef MEGA_ATT2
#define MEGA_ATT2 0
#endif
#ifndef MEGA_KVPD
#define MEGA_KVPD 0
#endif
#ifndef MEGA_ATT8
#define MEGA_ATT8 0
#endif
          if (MEGA_KVE) ldb(kc, vc, tlo);   // K/V history does not depend on q: start its latency before the q setup
          float qf[HPT][8] = {};
#if MEGA_ATTX
          if (!(p.dbg & 32768)) {
            // roped + scaled q of the 8 heads of kv head h, once per WG, into SLM (SACT area)
            const int j = tid >> 6, i = tid & 63;
            const float* qb = p.qkv + (h * 8 + j) * 128 + i;
            const float x0 = ucl(qb), x1 = ucl(qb + 64), c = slm[SROPE + i], sn = slm[SROPE + 64 + i];
            slm[SACT + j * 128 + i] = (x0 * c - x1 * sn) * scale;
            slm[SACT + j * 128 + 64 + i] = (x0 * sn + x1 * c) * scale;
            wg_bar(it.get_group());
#pragma unroll
            for (int jj = 0; jj < HPT; ++jj)
#pragma unroll
              for (int e = 0; e < 8; ++e) qf[jj][e] = slm[SACT + (hg * HPT + jj) * 128 + d0 + e];
          }
#else
          if (!(p.dbg & 32768)) {
            const int i0 = d0 & 63;
            float cc[8], ssn[8];
            rope8(cc, ssn, i0, pos, p.rope_cs ? rope_cs : nullptr);
#pragma unroll
            for (int j = 0; j < HPT; ++j) {
              const float* qb = p.qkv + (h * 8 + hg * HPT + j) * 128 + i0;
              f4 a0 = ucl((const f4*)qb), a1 = ucl((const f4*)(qb + 4)), b0 = ucl((const f4*)(qb + 64)), b1 = ucl((const f4*)(qb + 68));
              float x0[8] = {a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3]};
              float x1[8] = {b0[0], b0[1], b0[2], b0[3], b1[0], b1[1], b1[2], b1[3]};
#pragma unroll
              for (int e = 0; e < 8; ++e)
                qf[j][e] = (lane < 8 ? (x0[e] * cc[e] - x1[e] * ssn[e]) : (x0[e] * ssn[e] + x1[e] * cc[e])) * scale;
            }
          }
#endif
#if MEGA_ATT2
          // 4 heads x 4 tokens = 16 partial dots per lane -> one butterfly reduce-scatter (lane L ends with
          // head L>>2, token L&3); one max / exp / rescale per 4-token batch (online softmax per batch).
          static_assert(HPT == 4 && TB == 4, "ATT2 needs HPT 4, TB 4");
          float md = -1e30f, lsd = 0.f;   // per lane: running max / sum of head lane>>2
          ldb(kc, vc, tlo);
          for (int t0 = tlo; t0 < tend; t0 += TB) {
            if (t0 + TB < tend) ldb(kx, vx, t0 + TB);
            float pv[16], vf[4][8];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
              float kf[8];
#pragma unroll
              for (int e = 0; e < 4; ++e) {
                kf[2 * e] = d_bf2f(kc[t][e] & 0xffff); kf[2 * e + 1] = d_bf2f(kc[t][e] >> 16);
                vf[t][2 * e] = d_bf2f(vc[t][e] & 0xffff); vf[t][2 * e + 1] = d_bf2f(vc[t][e] >> 16);
              }
#pragma unroll
              for (int h2 = 0; h2 < 4; ++h2) {
                float sv = 0.f;
#pragma unroll
                for (int e = 0; e < 8; ++e) sv = sycl::fma(qf[h2][e], kf[e], sv);
                pv[h2 * 4 + t] = sv;
              }
            }
            float a8[8], a4[4], a2[2];
            { const bool up = lane & 8;
#pragma unroll
              for (int i = 0; i < 8; ++i) { const float snd = up ? pv[i] : pv[i + 8], kp = up ? pv[i + 8] : pv[i]; a8[i] = kp + sycl::permute_group_by_xor(sg, snd, 8); } }
            { const bool up = lane & 4;
#pragma unroll
              for (int i = 0; i < 4; ++i) { const float snd = up ? a8[i] : a8[i + 4], kp = up ? a8[i + 4] : a8[i]; a4[i] = kp + sycl::permute_group_by_xor(sg, snd, 4); } }
            { const bool up = lane & 2;
#pragma unroll
              for (int i = 0; i < 2; ++i) { const float snd = up ? a4[i] : a4[i + 2], kp = up ? a4[i + 2] : a4[i]; a2[i] = kp + sycl::permute_group_by_xor(sg, snd, 2); } }
            float sL;
            { const bool up = lane & 1; const float snd = up ? a2[0] : a2[1], kp = up ? a2[1] : a2[0]; sL = kp + sycl::permute_group_by_xor(sg, snd, 1); }
            if (t0 + (lane & 3) >= tend) sL = -1e30f;
            float bm = sycl::fmax(sL, sycl::permute_group_by_xor(sg, sL, 1));
            bm = sycl::fmax(bm, sycl::permute_group_by_xor(sg, bm, 2));
            const float mn = sycl::fmax(md, bm), corr = fexp(md - mn), pL = fexp(sL - mn);
            float ps = pL + sycl::permute_group_by_xor(sg, pL, 1);
            ps += sycl::permute_group_by_xor(sg, ps, 2);
            lsd = lsd * corr + ps; md = mn;
#pragma unroll
            for (int h2 = 0; h2 < 4; ++h2) {
              const float ch = sycl::select_from_group(sg, corr, 4 * h2);
              const float p0 = sycl::select_from_group(sg, pL, 4 * h2), p1 = sycl::select_from_group(sg, pL, 4 * h2 + 1);
              const float p2 = sycl::select_from_group(sg, pL, 4 * h2 + 2), p3 = sycl::select_from_group(sg, pL, 4 * h2 + 3);
#pragma unroll
              for (int e = 0; e < 8; ++e)
                acc[h2][e] = sycl::fma(p3, vf[3][e], sycl::fma(p2, vf[2][e], sycl::fma(p1, vf[1][e], sycl::fma(p0, vf[0][e], acc[h2][e] * ch))));
            }
#pragma unroll
            for (int t = 0; t < TB; ++t) { kc[t] = kx[t]; vc[t] = vx[t]; }
          }
#pragma unroll
          for (int j = 0; j < 4; ++j) { m[j] = sycl::select_from_group(sg, md, 4 * j); ls[j] = sycl::select_from_group(sg, lsd, 4 * j); }
#elif MEGA_ATT8
          // 8 heads x 2 tokens = 16 partial dots per lane -> one butterfly reduce-scatter (lane L ends with head L>>1,
          // token L&1); online softmax once per 2-token block; p broadcast per (head, token) for P.V
          static_assert(HPT == 8 && TB == 2, "ATT8 needs HPT 8, TB 2");
          TSREC(11);
          float md = -1e30f, lsd = 0.f;
          ldb(kc, vc, tlo);
          for (int t0 = tlo; t0 < tend; t0 += 2) {
            if (t0 + 2 < tend) ldb(kx, vx, t0 + 2);
            float pv[16], vf[2][8];
#pragma unroll
            for (int t = 0; t < 2; ++t) {
              float kf[8];
#pragma unroll
              for (int e = 0; e < 4; ++e) {
                kf[2 * e] = d_bf2f(kc[t][e] & 0xffff); kf[2 * e + 1] = d_bf2f(kc[t][e] >> 16);
                vf[t][2 * e] = d_bf2f(vc[t][e] & 0xffff); vf[t][2 * e + 1] = d_bf2f(vc[t][e] >> 16);
              }
#pragma unroll
              for (int h2 = 0; h2 < 8; ++h2) {
                float sv = 0.f;
#pragma unroll
                for (int e = 0; e < 8; ++e) sv = sycl::fma(qf[h2][e], kf[e], sv);
                pv[h2 * 2 + t] = sv;
              }
            }
            float a8[8], a4[4], a2[2];
            { const bool up = lane & 8;
#pragma unroll
              for (int i = 0; i < 8; ++i) { const float snd = up ? pv[i] : pv[i + 8], kp = up ? pv[i + 8] : pv[i]; a8[i] = kp + sycl::permute_group_by_xor(sg, snd, 8); } }
            { const bool up = lane & 4;
#pragma unroll
              for (int i = 0; i < 4; ++i) { const float snd = up ? a8[i] : a8[i + 4], kp = up ? a8[i + 4] : a8[i]; a4[i] = kp + sycl::permute_group_by_xor(sg, snd, 4); } }
            { const bool up = lane & 2;
#pragma unroll
              for (int i = 0; i < 2; ++i) { const float snd = up ? a4[i] : a4[i + 2], kp = up ? a4[i + 2] : a4[i]; a2[i] = kp + sycl::permute_group_by_xor(sg, snd, 2); } }
            float sL;
            { const bool up = lane & 1; const float snd = up ? a2[0] : a2[1], kp = up ? a2[1] : a2[0]; sL = kp + sycl::permute_group_by_xor(sg, snd, 1); }
            if (t0 + (lane & 1) >= tend) sL = -1e30f;
            const float bm = sycl::fmax(sL, sycl::permute_group_by_xor(sg, sL, 1));
            const float mn = sycl::fmax(md, bm), corr = fexp(md - mn), pL = fexp(sL - mn);
            const float ps = pL + sycl::permute_group_by_xor(sg, pL, 1);
            lsd = lsd * corr + ps; md = mn;
#pragma unroll
            for (int h2 = 0; h2 < 8; ++h2) {
              const float ch = sycl::select_from_group(sg, corr, 2 * h2);
              const float p0 = sycl::select_from_group(sg, pL, 2 * h2), p1 = sycl::select_from_group(sg, pL, 2 * h2 + 1);
#pragma unroll
              for (int e = 0; e < 8; ++e) acc[h2][e] = sycl::fma(p1, vf[1][e], sycl::fma(p0, vf[0][e], acc[h2][e] * ch));
            }
#pragma unroll
            for (int t = 0; t < 2; ++t) { kc[t] = kx[t]; vc[t] = vx[t]; }
          }
#pragma unroll
          for (int j = 0; j < 8; ++j) { m[j] = sycl::select_from_group(sg, md, 2 * j); ls[j] = sycl::select_from_group(sg, lsd, 2 * j); }
#else
          TSREC(11);
          // L1 prefetch of the K/V rows MEGA_KVPD tokens ahead (same bytes as the later loads, no registers)
          auto pfb = [&](int t0p) {
#pragma unroll
            for (int t = 0; t < TB; ++t) {
              const int tok = t0p + t;
              if (tok < tend && tok < Tn) {
                const int pi = tok / page_size;
                const int pg = pi == pfirst ? pg0 : (pi == pfirst + 1 ? pg1 : block_table[pi]);
                const size_t row = (size_t)pg * page_size + tok % page_size;
                syclex::prefetch((void*)(kp + row * 256 + h * 128 + d0), 16, syclex::properties{syclex::prefetch_hint_L1});
                syclex::prefetch((void*)(vp + row * 256 + h * 128 + d0), 16, syclex::properties{syclex::prefetch_hint_L1});
              }
            }
          };
          if (MEGA_KVPD) for (int t0p = tlo + TB; t0p < sycl::min(tend, tlo + TB + MEGA_KVPD); t0p += TB) pfb(t0p);
          if (!MEGA_KVE) ldb(kc, vc, tlo);
          constexpr int TSTEP = MEGA_KVIL ? TB * NSL : TB;
          if (!(p.dbg & 2)) for (int t0 = tlo; t0 < tend; t0 += TSTEP) {
            if (MEGA_KVPD && t0 + TB + MEGA_KVPD < tend) pfb(t0 + TB + MEGA_KVPD);
            if (t0 + TSTEP < tend) ldb(kx, vx, t0 + TSTEP);
#if MEGA_LAZY
            // 2-token block, lazy rescale: the (sub-group uniform) block max only rescales acc / l when it exceeds
            // the running max; p = exp(s - m) <= 1 otherwise
            static_assert(TB == 2, "LAZY needs TB 2");
            if (!(p.dbg & 4096)) {
              float kf[2][8], vf[2][8];
#pragma unroll
              for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                  kf[t][2 * e] = d_bf2f(kc[t][e] & 0xffff); kf[t][2 * e + 1] = d_bf2f(kc[t][e] >> 16);
                  vf[t][2 * e] = d_bf2f(vc[t][e] & 0xffff); vf[t][2 * e + 1] = d_bf2f(vc[t][e] >> 16);
                }
              const bool ok1 = t0 + 1 < tend;
#pragma unroll
              for (int j = 0; j < HPT; ++j) {
                float s0 = 0.f, s1 = 0.f;
#pragma unroll
                for (int e = 0; e < 8; ++e) { s0 = sycl::fma(qf[j][e], kf[0][e], s0); s1 = sycl::fma(qf[j][e], kf[1][e], s1); }
                s0 = sycl::reduce_over_group(sg, s0, sycl::plus<float>());
                s1 = sycl::reduce_over_group(sg, s1, sycl::plus<float>());
                if (!ok1) s1 = -1e30f;
                const float bm = sycl::fmax(s0, s1);
                if (bm > m[j]) {
                  const float c = fexp(m[j] - bm);
                  ls[j] *= c;
#pragma unroll
                  for (int e = 0; e < 8; ++e) acc[j][e] *= c;
                  m[j] = bm;
                }
                const float p0 = fexp(s0 - m[j]), p1 = fexp(s1 - m[j]);
                ls[j] += p0 + p1;
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[j][e] = sycl::fma(p1, vf[1][e], sycl::fma(p0, vf[0][e], acc[j][e]));
              }
            } else {
#pragma unroll
              for (int t = 0; t < TB; ++t) acc[0][0] += (float)(kc[t][0] ^ vc[t][1]);
            }
            if (0)
#endif
#pragma unroll
            for (int t = 0; t < TB; ++t) {
              if (p.dbg & 4096) { acc[0][0] += (float)(kc[t][0] ^ vc[t][1]); continue; }
              if (t0 + t < tend) {
                float kf[8], vf[8];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                  kf[2 * e] = d_bf2f(kc[t][e] & 0xffff); kf[2 * e + 1] = d_bf2f(kc[t][e] >> 16);
                  vf[2 * e] = d_bf2f(vc[t][e] & 0xffff); vf[2 * e + 1] = d_bf2f(vc[t][e] >> 16);
                }
#pragma unroll
                for (int j = 0; j < HPT; ++j) {
                  float sv = 0.f;
#pragma unroll
                  for (int e = 0; e < 8; ++e) sv = sycl::fma(qf[j][e], kf[e], sv);
                  sv = sycl::reduce_over_group(sg, sv, sycl::plus<float>());
                  const float mn = sycl::fmax(m[j], sv), corr = fexp(m[j] - mn), pj = fexp(sv - mn);
                  ls[j] = ls[j] * corr + pj; m[j] = mn;
#pragma unroll
                  for (int e = 0; e < 8; ++e) acc[j][e] = sycl::fma(pj, vf[e], acc[j][e] * corr);
                }
              }
            }
#pragma unroll
            for (int t = 0; t < TB; ++t) { kc[t] = kx[t]; vc[t] = vx[t]; }
          }
#endif
          TSREC(12);
          if (MEGA_BPO) for (int i = 0; i < MEGA_HPF2N; ++i) pf_rows(T + 12, false, wg * 16 + 512 * i, 16, 8, tid);
          // WG max per head (over the 16 slices of the head group)
          float M[HPT];
          if (!(p.dbg & 524288)) {
          if (lane == 0)
#pragma unroll
            for (int j = 0; j < HPT; ++j) slm[SMISC + sgid * HPT + j] = m[j];
          wg_bar(it.get_group());
          {
            float mm = -1e30f;
            if (lane < HPT) for (int s2 = 0; s2 < NSL; ++s2) mm = sycl::fmax(mm, slm[SMISC + (NHG * s2 + hg) * HPT + lane]);
#pragma unroll
            for (int j = 0; j < HPT; ++j) M[j] = sycl::select_from_group(sg, mm, j);
          }
#pragma unroll
          for (int j = 0; j < HPT; ++j) {
            const float f = fexp(m[j] - M[j]);
            ls[j] *= f;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[j][e] *= f;
          }
          } else {
#pragma unroll
            for (int j = 0; j < HPT; ++j) M[j] = m[j];
          }
#if MEGA_ATTX
          {
            static_assert(HPT == 8 && NSL == NSG, "ATTX needs HPT 8");
            // transposed reduce: 2 rounds of 16 partial slots; SG s owns head s>>2, dims 32*(s&3) + 2*lane + {0,1}
            const int oj = sgid >> 2, od = 32 * (sgid & 3) + 2 * lane;
            float r0 = 0.f, r1 = 0.f, rl = 0.f, oM = 0.f;
#pragma unroll
            for (int j = 0; j < HPT; ++j) if (j == oj) oM = M[j];
            if (!(p.dbg & 65536))
#pragma unroll
            for (int rd = 0; rd < 2; ++rd) {
              if ((sgid >> 4) == rd) {
                const int o = SATT + (sgid & 15) * 1032;
                if (lane == 0)
#pragma unroll
                  for (int j = 0; j < HPT; ++j) slm[o + j] = ls[j];
#pragma unroll
                for (int j = 0; j < HPT; ++j)
#pragma unroll
                  for (int e = 0; e < 8; ++e) slm[o + 8 + j * 128 + d0 + e] = acc[j][e];
              }
              wg_bar(it.get_group());
#pragma unroll
              for (int k2 = 0; k2 < 16; ++k2) {
                const int o = SATT + k2 * 1032;
                rl += slm[o + oj];
                r0 += slm[o + 8 + oj * 128 + od]; r1 += slm[o + 8 + oj * 128 + od + 1];
              }
              if (rd == 0) wg_bar(it.get_group());
            }
            if (!(p.dbg & 131072)) {
              float* dst = p.att_part + wg * 1040;
              if ((sgid & 3) == 0 && lane == 0) { dst[oj] = oM; dst[8 + oj] = rl; }
              dst[16 + oj * 128 + od] = r0; dst[16 + oj * 128 + od + 1] = r1;
            }
#if MEGA_MLAST
            // the last of the 16 WGs of kv head h merges its 8 q heads -> p.act[0..2047] (same math/order as C)
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
            wg_bar(it.get_group());
            if (tid == 0) { const uint32_t old = cnt_ref(p.cnt[4 + h]).fetch_add(1u, sycl::memory_order::acq_rel); slm[SMISC + 400] = ((old & 15u) == 15u) ? 1.f : 0.f; }
            wg_bar(it.get_group());
            if (slm[SMISC + 400] != 0.f) {
              sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
              const int j = tid >> 6, dd = (tid & 63) * 2;
              float mm[16], ll[16], MX = -1e30f;
#pragma unroll
              for (int pp = 0; pp < 16; ++pp) {
                const float* src = p.att_part + (2 * pp + h) * 1040;
                mm[pp] = ucl(src + j); ll[pp] = ucl(src + 8 + j); MX = sycl::fmax(MX, mm[pp]);
              }
              float o0 = 0.f, o1 = 0.f, den = 0.f;
#pragma unroll
              for (int pp = 0; pp < 16; ++pp) {
                const float f = fexp(mm[pp] - MX);
                const f2 w = ucl((const f2*)(p.att_part + (2 * pp + h) * 1040 + 16 + j * 128 + dd));
                o0 += w[0] * f; o1 += w[1] * f;
                den += ll[pp] * f;
              }
              *(f2*)(p.act + (h * 8 + j) * 128 + dd) = f2(o0 / den, o1 / den);
            }
#endif
          }
#else
          // tree sum over the 16 slices of each head group (fixed order); slot = 520 floats
          if (!(p.dbg & 65536)) for (int s2 = NSL / 2; s2 >= 1; s2 >>= 1) {
            if (slice >= s2 && slice < 2 * s2) {
              const int o = SATT + (hg * (NSL / 2) + slice - s2) * (HPT * 128 + 8);
              if (lane == 0)
#pragma unroll
                for (int j = 0; j < HPT; ++j) slm[o + j] = ls[j];
#pragma unroll
              for (int j = 0; j < HPT; ++j)
#pragma unroll
                for (int e = 0; e < 8; ++e) slm[o + 8 + j * 128 + d0 + e] = acc[j][e];
            }
            wg_bar(it.get_group());
            if (slice < s2) {
              const int o = SATT + (hg * (NSL / 2) + slice) * (HPT * 128 + 8);
#pragma unroll
              for (int j = 0; j < HPT; ++j) {
                ls[j] += slm[o + j];
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[j][e] += slm[o + 8 + j * 128 + d0 + e];
              }
            }
            wg_bar(it.get_group());
          }
          if (slice == 0 && !(p.dbg & 131072)) {
            float* dst = p.att_part + wg * 1040;
            if (lane == 0)
#pragma unroll
              for (int j = 0; j < HPT; ++j) { dst[HPT * hg + j] = M[j]; dst[8 + HPT * hg + j] = ls[j]; }
#pragma unroll
            for (int j = 0; j < HPT; ++j) {
              *(f4*)(dst + 16 + (HPT * hg + j) * 128 + d0) = f4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
              *(f4*)(dst + 16 + (HPT * hg + j) * 128 + d0 + 4) = f4(acc[j][4], acc[j][5], acc[j][6], acc[j][7]);
            }
          }
#endif
        }
        TSREC(3);
        ++sync_k; gsync(it, p.cnt, NWG * sync_k, p.dbg, [&]() { if ((MEGA_HPF & 2) && !MEGA_BPO) for (int i = 0; i < MEGA_HPF2N; ++i) pf_rows(T + 12, false, wg * 16 + 512 * i, 16, 8, tid); });
      }
      if ((MEGA_STAGES >> 2) & 1) if (nst >= 3) {
        STAGE_Z
        TSREC(4);
        // ---- C: merge the 16 parts per head -> SLM X; o rows + residual ----
        if (MEGA_CPG && !MEGA_CPI) for (int k = 0; k < MEGA_CPG; ++k) { pf_rows(T + 16, false, wg * 16 + 512 * k, 16, 8, tid); pf_rows(T + 20, false, wg * 16 + 512 * k, 16, 8, tid); }
        auto infoC = [&](int v, const uint64_t*& t, size_t& bi0, bool& is6) { t = T + 12; bi0 = (size_t)v * 8; is6 = false; };
        GS<GB_C> preC; if (MEGA_PRE && work) gemv_pre<2, GB_C>(it, 2048, infoC, preC, z);
        auto pfC = [&]() { if (MEGA_HPF & 4) for (int i = MEGA_CPG; i < MEGA_CPG + MEGA_HPF4N; ++i) { pf_rows(T + 16, false, wg * 16 + 512 * i, 16, 8, tid); pf_rows(T + 20, false, wg * 16 + 512 * i, 16, 8, tid); } };
        if (MEGA_SPF & 4) for (int k = ((MEGA_SPF & 2) ? MEGA_SPFK : 0); k < 12; ++k) { pf_rows(T + 16, false, wg * 16 + 512 * k, 16, 8, tid); pf_rows(T + 20, false, wg * 16 + 512 * k, 16, 8, tid); }
        {
#if MEGA_MLAST
          { const f4 v = ucl((const f4*)(p.act + 4 * tid)); slm[SX + 4 * tid] = v[0]; slm[SX + 4 * tid + 1] = v[1]; slm[SX + 4 * tid + 2] = v[2]; slm[SX + 4 * tid + 3] = v[3]; }
          if (0) {
#else
          const int nrep = (p.dbg & (1 << 20)) ? 2 : 1;
          for (int rep = 0; rep < nrep; ++rep)
          if (!(p.dbg & 4096)) {
            if (rep == 1) { sycl::group_barrier(it.get_group()); TSREC(13); }
#endif
          constexpr int TPH = WGS / 16, DPT = 128 / TPH;   // threads per head, dims per thread
          const int hq = tid / TPH, dd = (tid % TPH) * DPT, hk = hq >> 3, j = hq & 7;
          float mm[16], ll[16], M = -1e30f;
#pragma unroll
          for (int pp = 0; pp < 16; ++pp) {
            const float* src = p.att_part + (2 * pp + hk) * 1040;
            mm[pp] = ucl(src + j); ll[pp] = ucl(src + 8 + j); M = sycl::fmax(M, mm[pp]);
          }
          float o[DPT] = {}; float den = 0.f;
#pragma unroll
          for (int pp = 0; pp < 16; ++pp) {
            const float f = fexp(mm[pp] - M);
            if constexpr (DPT == 4) { const f4 w4 = ucl4(p.att_part + (2 * pp + hk) * 1040 + 16 + j * 128 + dd);
              for (int k = 0; k < DPT; ++k) o[k] += w4[k] * f; }
            else { for (int k = 0; k < DPT; ++k) o[k] += ucl(p.att_part + (2 * pp + hk) * 1040 + 16 + j * 128 + dd + k) * f; }
            den += ll[pp] * f;
          }
#pragma unroll
          for (int k = 0; k < DPT; ++k) slm[SX + hq * 128 + dd + k] = o[k] / den;
          }
          sycl::group_barrier(it.get_group());
          TSREC(13);
          if (work) {
            float xs4[4]; xsum(xs4, SX, sgid & 1, lane, false);
            gemv<2, GB_C, false, MEGA_DPAIR>(it, 2048, SX, xs4, xs4, infoC,
                [&](int ln, int G, int NI, auto fetch) { for (int i = ln; i < NI; i += 16) { const int v = G + NG_A * i; if (v < 2048) p.ha[v] = ucl(p.hb + v) + fetch(i); } }, z, MEGA_PRE ? &preC : nullptr, [&]() { if (MEGA_EPF & 4) pfC(); },
                [&](int bt) { if (MEGA_CPI) for (int k = bt * MEGA_CPI; k < (bt + 1) * MEGA_CPI && k < MEGA_CPG; ++k) {
                  pf_rows(T + 16, false, wg * 16 + 512 * k, 16, 8, tid); pf_rows(T + 20, false, wg * 16 + 512 * k, 16, 8, tid); } });
          }
        }
        TSREC(5);
        ++sync_k; gsync(it, p.cnt, NWG * sync_k, p.dbg, [&]() { if (!(MEGA_EPF & 4)) pfC(); });
      }
      if ((MEGA_STAGES >> 3) & 1) if (nst >= 4) {
        STAGE_Z
        TSREC(6);
        // ---- D: norm + gate/up + SiLU*up; virtual rows 2r = gate r, 2r+1 = up r ----
        if (MEGA_SPF & 8) { const bool d6n = T[28] & 2; for (int i = 0; i < MEGA_SPFE; ++i) pf_rows(T + 24, d6n, wg * 5 + 160 * i, 5, 24, tid); }
        constexpr int NG = NG_A;
        auto infoD = [&](int v, const uint64_t*& t, size_t& bi0, bool& is6) {
          // v = G + NG*i -> pair r = G + NG*(i>>1), tensor i&1 (gate, up)
          const int G = v % NG, i = v / NG;
          t = (i & 1) ? T + 20 : T + 16; bi0 = (size_t)(G + NG * (i >> 1)) * 8; is6 = false;
        };
        GS<GB_D> preD; if (MEGA_PRE && work) gemv_pre<2, GB_D>(it, 2 * FF, infoD, preD, z);
        auto pfD = [&]() { if (MEGA_HPF & 8) { const bool d6n = T[28] & 2; for (int i = 0; i < MEGA_HPF8N; ++i) pf_rows(T + 24, d6n, wg * 5 + 160 * i, 5, 24, tid); } };
        norm_to_slm(it, p.ha, (const float*)T[30], z);
        TSREC(14);
        if (work) {
          float xs4[4]; xsum(xs4, SX, sgid & 1, lane, false);
          gemv<2, GB_D, false, MEGA_DPAIR>(it, 2 * FF, SX, xs4, xs4, infoD,
              [&](int ln, int G, int NI, auto fetch) {
                for (int i = ln; 2 * i < NI; i += 16) {
                  const float g = fetch(2 * i), up = fetch(2 * i + 1);
                  p.act[G + NG * i] = g / (1.f + fexp(-g)) * up;
                }
              }, z, MEGA_PRE ? &preD : nullptr, [&]() { if (MEGA_EPF & 8) pfD(); });
        }
        TSREC(7);
        ++sync_k; gsync(it, p.cnt, NWG * sync_k, p.dbg, [&]() { if (!(MEGA_EPF & 8)) pfD(); });
      }
      if ((MEGA_STAGES >> 4) & 1) if (nst >= 5) {
        STAGE_Z
        TSREC(8);
        // ---- E: down (K = 6144, 6 sub-groups per row) + residual ----
        const bool d6 = T[28] & 2;
        auto infoE = [&](int v, const uint64_t*& t, size_t& bi0, bool& is6) { t = T + 24; bi0 = (size_t)v * 24; is6 = d6; };
        GS<GB_E> preE; if (MEGA_PRE && work) gemv_pre<6, GB_E>(it, 2048, infoE, preE, z);
        auto pfE = [&]() {
          if ((MEGA_HPF & 32) && l + 1 == p.n_layers) {   // last layer: first lm_head rows (Q6_K, 8 blocks per row)
            const uint64_t LMp[4] = {(uint64_t)p.lm_ql, (uint64_t)p.lm_qh, (uint64_t)p.lm_sc, (uint64_t)p.lm_d};
            for (int i = 0; i < MEGA_HPF32N; ++i) pf_rows(LMp, true, wg * 16 + 512 * i, 16, 8, tid);
          }
          if ((MEGA_HPF & 16) && l + 1 < p.n_layers) { const uint64_t* Tn = p.layers[l + 1].f;
            if (!MEGA_EPI) for (int i = 0; i < MEGA_HPF16N; ++i) pf_rows(Tn, false, wg * 16 + 512 * i, 16, 8, tid);
            if (MEGA_HPF16N >= 4) { if (wg < 16) pf_rows(Tn + 4, false, wg * 16, 16, 8, tid); else pf_rows(Tn + 8, Tn[28] & 1, (wg - 16) * 16, 16, 8, tid); } } };
        if (work) {
          const int ks = sgid % 6;
          for (int i = tid; i < 6144 / 4; i += WGS) {
            const f4 v = ucl4(p.act + 4 * i);
            slm[SACT + 4 * i] = v[0]; slm[SACT + 4 * i + 1] = v[1]; slm[SACT + 4 * i + 2] = v[2]; slm[SACT + 4 * i + 3] = v[3];
          }
          sycl::group_barrier(it.get_group());
          TSREC(15);
          float xs[4] = {}; if (sgid < 6 * (NSG / 6)) xsum(xs, SACT, ks, lane, d6);
          gemv<6, GB_E, false, MEGA_DPAIR>(it, 2048, SACT, xs, xs, infoE,
              [&](int ln, int G, int NI, auto fetch) { for (int i = ln; i < NI; i += 16) { const int v = G + NG_E * i; if (v < 2048) p.hb[v] = ucl(p.ha + v) + fetch(i); } }, z, MEGA_PRE ? &preE : nullptr, [&]() { if (MEGA_EPF & 16) pfE(); },
              [&](int bt) { if (MEGA_EPI && l + 1 < p.n_layers) { const uint64_t* Tn = p.layers[l + 1].f;
                const int b0 = bt - MEGA_EPI0;
                if (b0 >= 0 && b0 < 4) pf_rows(Tn, false, wg * 16 + 512 * b0, 16, 8, tid);
                else if (b0 == 4) { if (wg < 16) pf_rows(Tn + 4, false, wg * 16, 16, 8, tid); else pf_rows(Tn + 8, Tn[28] & 1, (wg - 16) * 16, 16, 8, tid); } } });
        }
        TSREC(9);
        ++sync_k; gsync(it, p.cnt, NWG * sync_k, p.dbg, [&]() { if (!(MEGA_EPF & 16)) pfE(); });
      }
    }

    const int tid = tid0, wg = wg0, sgid = sgid0, lane = lane0;
    // ---- final norm + lm_head + argmax ----
    float best = -3.4e38f; int bix = 0x7fffffff;
    if constexpr ((MEGA_STAGES >> 5) & 1) {
    const uint64_t LM[4] = {(uint64_t)p.lm_ql, (uint64_t)p.lm_qh, (uint64_t)p.lm_sc, (uint64_t)p.lm_d};
    auto infoF = [&](int v, const uint64_t*& t, size_t& bi0, bool& is6) { t = LM; bi0 = (size_t)v * 8; is6 = true; };
    GS<GB_F> preF; if (MEGA_PRE) gemv_pre<2, GB_F>(it, p.vocab, infoF, preF);
    norm_to_slm(it, p.hb, p.out_norm);
    {
      float xs6[4]; xsum(xs6, SX, sgid & 1, lane, true);
      gemv<2, GB_F, false, MEGA_DPAIR>(it, p.vocab, SX, xs6, xs6, infoF,
          [&](int ln, int G, int NI, auto fetch) {
            for (int i = ln; i < NI; i += 16) {
              const int v = G + NG_A * i;
              if (v < p.vocab && !(p.mask_eos && v == p.eos_id)) {
                const float val = fetch(i);
                if (val > best || (val == best && v < bix)) { best = val; bix = v; }
              }
            }
          }, 0, MEGA_PRE ? &preF : nullptr);
    }
    }
#pragma unroll
    for (int o = 8; o >= 1; o >>= 1) {
      const float ov = sycl::permute_group_by_xor(sg, best, o);
      const int oi = sycl::permute_group_by_xor(sg, bix, o);
      if (ov > best || (ov == best && oi < bix)) { best = ov; bix = oi; }
    }
    if (lane == 0) { slm[SMISC + 256 + sgid] = best; slm[SMISC + 320 + sgid] = sycl::bit_cast<float>(bix); }
    sycl::group_barrier(it.get_group());
    if (tid == 0) {
      float bv = slm[SMISC + 256]; int bx = sycl::bit_cast<int>(slm[SMISC + 320]);
      for (int i = 1; i < NSG; ++i) {
        const float v = slm[SMISC + 256 + i]; const int x = sycl::bit_cast<int>(slm[SMISC + 320 + i]);
        if (v > bv || (v == bv && x < bx)) { bv = v; bx = x; }
      }
      p.am_val[wg] = bv; p.am_idx[wg] = bx;
    }
    ++sync_k; gsync(it, p.cnt, NWG * sync_k, p.dbg);
    if (wg == 0 && tid == 0) {
      float bv = ucl(p.am_val); int bx = ucl(p.am_idx);
      for (int i = 1; i < NWG; ++i) {
        const float v = ucl(p.am_val + i); const int x = ucl(p.am_idx + i);
        if (v > bv || (v == bv && x < bx)) { bv = v; bx = x; }
      }
      p.out_token[0] = bx;
    }
    { const int l = 0; (void)l; TSREC2(1); }
  }
};

inline uint32_t n_handoffs(const Params& prm) {
  const int nst = (prm.stop >= 1 && prm.stop <= 5) ? prm.stop - 1 : 5;
  int k = 0; for (int i = 0; i < nst; ++i) k += (MEGA_STAGES >> i) & 1;
  return (uint32_t)prm.n_layers * k + 1;
}
inline sycl::event launch(sycl::queue& q, const Params& prm) {
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> slm(SLM_FLOATS, h);
    h.parallel_for(sycl::nd_range<1>(NTH, WGS), MegaSimt{prm, slm});
  });
}
}  // namespace mega
