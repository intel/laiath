// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// IQ2_XXS GEMV / small-M GEMM, sycl-tla version (SYCL SPMD + CuTe Xe atoms).
//
// Same algorithm as esimd_iq2_v3.cpp, expressed per work-item:
//   sub-group (16 WIs) = one 16-row block, WI n = output row n  (row -> sub-group mapping)
//   * qs tile 16 rows x 8 dwords: CuTe XE_2D_U32x16x8_LD_T (transposed 2D block load),
//     WI n receives row n's 4 groups (lo,hi)
//   * fp16 grid table in SLM: each WI loads its 16 B entry (uint4) -> one SLM gather/sub-group
//   * signs on the ALU (same S = s7 | s7<<15 trick), giving WI n's 8 VNNI dwords = exactly
//     its column of the DPAS B fragment
//   * CuTe XE_DPAS_TT<RC, float, half_t, half_t>: B = dequantized weights, A = x (M rows)
//   * per-group scale after the DPAS, persistent row blocks with a 2-slot prefetch ring,
//     K split across KT sub-groups of a work-group, SLM reduction.
#include <cute/tensor.hpp>
#include "iq2_common.hpp"

using namespace sycl;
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
constexpr int KS = K / KT;
constexpr int GPT = KS / 32;
constexpr int NQ = GPT / 4;
constexpr int RC = MM < 8 ? MM : 8;
constexpr int MT = (MM + 7) / 8;
#ifndef MBV
#define MBV 0
#endif
// 4 KB fp16 grid table (+ 2 KB fp16 sign-bit mask table for MBV==5), in uint32
constexpr int TABW = MBV == 5 ? 1536 : 1024;
#ifndef RBUNROLL  // row-block loop unroll (code size vs. scheduling)
#define RBUNROLL RB
#endif
#ifndef RED2
#define RED2 0
#endif
#ifndef RTL
#define RTL 0
#endif
#ifndef PFUC
#define PFUC 1
#endif
#ifndef ALOAD
#define ALOAD 0
#endif
#ifndef A2D
#define A2D 1
#endif
#ifndef SBW
#define SBW 0
#endif
#ifndef ABL
#define ABL 0
#endif
#ifndef MBV
#define MBV 0
#endif
#ifndef SCALEB
#define SCALEB 0
#endif
#ifndef SMUL
#define SMUL 0
#endif
#ifndef LATEG  // group of block 0 after which block 1 is requested
#define LATEG 0
#endif
#ifndef LATE1
#define LATE1 1
#endif
#ifndef PFL2
#define PFL2 0
#endif
#ifndef FMALAG
#define FMALAG (MM > 1)
#endif
#ifndef SGFENCE
#define SGFENCE 0
#endif
#ifndef NRING
#define NRING 2
#endif
#ifndef NORED
#define NORED 0
#endif
#ifndef REDBL
#define REDBL 0
#endif
#ifndef REDAT  // 1: K reduction by SLM float atomic adds into [RB][MM][16] (no per-block barrier)
#define REDAT 0
#endif
#ifndef RROT
#define RROT 0
#endif
#ifndef REFG  // group of block rb at which block rb+2's refill is issued (-1: after the block)
#define REFG -1
#endif
#ifndef D16
#define D16 1
#endif
#ifndef REDALL  // 1: all blocks' partials kept, one reduction at the end
#define REDALL (RB * KT * MM * 64 <= 65536)
#endif
#ifndef RALL8  // 1: REDALL with unpadded [rb][t][m][16] partials filling all 128 KB of SLM; the
#define RALL8 0  // grid table sits in the last 4 KB, overlaid by the last block's partials (stored
#endif           // after a barrier). One final reduction, no per-block barriers.
#if RALL8
constexpr int REDW = RB * KT * MM * 16 - TABW;  // + TABW = RB*KT*MM*16 floats total
constexpr int TABOFF = RB * KT * MM * 16 - TABW;  // table offset (uint32 units)
static_assert((RB * KT * MM * 16) * 4 <= 131072, "RALL8 needs <= 128 KB");
#else
constexpr int REDW = (REDALL ? RB : 2) * (KT + 1) * MM * 16 + 2 * (KT / 8) * MM * 16;  // reduce area (+pad, +RED2 scratch)
constexpr int TABOFF = 0;
#endif
constexpr int NCH = KS / 16;
static_assert(KS % 128 == 0, "KS must cover whole 2D loads");

#ifdef __SYCL_DEVICE_ONLY__
// B fragment as uint8 per WI: dword e of WI n = VNNI (B[2e][n], B[2e+1][n]) -- i.e. WI n owns
// output row n's 16 weights. CuTe's XE_DPAS_TT types B as ushort16, whose SPMD register
// layout interleaves each dword across 2 WIs; same dpas, B re-typed as UD (alias is UD anyway).
using Bvec = cute::intel::vector_t<uint32_t, 8>;
struct Dpas {
  template <bool NoAcc = false, class D, class A>
  static inline void fma(D& d, A const& a, Bvec const& b, D const& c) {
    if constexpr (NoAcc) {
      asm("{\n"
          ".decl DST     v_type=G type=f num_elts=%5 alias=<%0,0>\n"
          ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,0>\n"
          ".decl SRC2_UD v_type=G type=UD num_elts=%4 alias=<%1,0>\n"
          "dpas.hf.hf.8.%3 (M1, 16) DST.0 %%null.0 SRC1_UD.0 SRC2_UD(0,0)\n"
          "}\n"
          : "=rw"(d) : "rw"(a), "rw"(b), "P"(RC), "P"(RC * 8), "P"(RC * 16));
    } else {
      d = c;
      asm("{\n"
          ".decl DST     v_type=G type=f num_elts=%5 alias=<%0,0>\n"
          ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,0>\n"
          ".decl SRC2_UD v_type=G type=UD num_elts=%4 alias=<%1,0>\n"
          "dpas.hf.hf.8.%3 (M1, 16) DST.0 DST.0 SRC1_UD.0 SRC2_UD(0,0)\n"
          "}\n"
          : "+rw"(d) : "rw"(a), "rw"(b), "P"(RC), "P"(RC * 8), "P"(RC * 16));
    }
  }
};
using Avec = cute::intel::vector_t<cute::half_t, RC>;
using Dvec = cute::intel::vector_t<float, RC>;

// sub-group block read (one message for 16 lanes x 2 B), WI i gets p[i]
// work-group barrier with an SLM-only fence: group_barrier() also fences global memory
// (send.ugm), which waits on the in-flight weight prefetch loads
static inline void wg_barrier_local() {
  __spirv_ControlBarrier(__spv::Scope::Workgroup, __spv::Scope::Workgroup,
                         __spv::MemorySemanticsMask::SequentiallyConsistent |
                             __spv::MemorySemanticsMask::WorkgroupMemory);
}

// sub-group block write of 8 dwords per WI to SLM: element e of WI i -> p[e*16 + i]
static inline void sg_write_slm8(__attribute__((opencl_local)) float* p,
                                 const cute::intel::vector_t<float, 8>& v) {
  __spirv_SubgroupBlockWriteINTEL((__attribute__((opencl_local)) uint32_t*)p,
                                  __builtin_bit_cast(cute::intel::vector_t<uint32_t, 8>, v));
}

// per-lane 8-dword SLM vector load (each lane its own address), as CuTe XE_1D_LDSM
static inline cute::intel::vector_t<uint32_t, 4> slm_load4(uint32_t byte_off) {
  cute::intel::vector_t<uint32_t, 4> v;
  asm volatile("lsc_load.slm (M1, 16) %0:d32x4 flat[%1]:a32\n" : "=rw"(v) : "rw"(byte_off) : "memory");
  return v;
}

// SIMD1 transposed SLM block messages with a uniform byte address (as ESIMD slm_block_*):
// the address is copied into a GRF-aligned temp inside the asm (IGC "rw.u" sub-register
// packing workaround, see skills/.../sycl-tla-sdp-prefill overlay).
using V4u = cute::intel::vector_t<uint32_t, 4>;
static inline void slm_ld64(uint32_t addr, V4u& v) {  // 64 dwords: element r = dword 16r+lane
  asm volatile("{\n.decl XA v_type=G type=ud num_elts=1 align=GRF\nmov (M1_NM, 1) XA(0,0)<1> %1(0,0)<0;1,0>\n"
               "lsc_load.slm (M1_NM, 1) %0:d32x64t flat[XA]:a32\n}\n" : "=rw"(v) : "rw.u"(addr));
}
// 16 dwords at a uniform SLM byte address, dword lane -> WI lane (as ESIMD slm_block_load<.,16>)
static inline uint32_t slm_ld16(uint32_t addr) {
  uint32_t v;
  asm volatile("{\n.decl XA v_type=G type=ud num_elts=1 align=GRF\nmov (M1_NM, 1) XA(0,0)<1> %1(0,0)<0;1,0>\n"
               "lsc_load.slm (M1_NM, 1) %0:d32x16t flat[XA]:a32\n}\n" : "=rw"(v) : "rw.u"(addr));
  return v;
}
static inline void slm_st16(uint32_t addr, uint32_t v) {  // 16 dwords: dword lane = v
  asm volatile("{\n.decl XA v_type=G type=ud num_elts=1 align=GRF\nmov (M1_NM, 1) XA(0,0)<1> %0(0,0)<0;1,0>\n"
               "lsc_store.slm (M1_NM, 1) flat[XA]:a32 %1:d32x16t\n}\n" :: "rw.u"(addr), "rw"(v));
}

static inline uint16_t sg_read_u16(const void* p) {
  return __spirv_SubgroupBlockReadINTEL<uint16_t>(
      (const __attribute__((opencl_global)) uint16_t*)p);
}

struct Blk {
  uint32_t q[NQ][8];
  fp16 d[(KS + 255) / 256];
};

static inline void load_blk(Blk& b, const uint32_t* qs, const fp16* dptr, int t, int row0,
                            int lane) {
#pragma unroll
  for (int i = 0; i < NQ; i++)
    cute::XE_2D_U32x16x8_LD_T::copy(qs, K / 16 * 4, N, K / 16 * 4,
                                    cute::intel::coord_t{t * GPT * 2 + i * 8, row0}, b.q[i]);
#pragma unroll
  for (int i = 0; i < (KS + 255) / 256; i++)
#if D16  // d repacked [N/16][K/256][16]: the sub-group's 16 scales are one 32 B block read
    b.d[i] = sycl::bit_cast<fp16>(sg_read_u16(dptr + ((size_t)(row0 / 16) * (K / 256) + (t * KS) / 256 + i) * 16));
#else
    b.d[i] = dptr[(size_t)(row0 + lane) * (K / 256) + (t * KS) / 256 + i];
#endif
}

// L2 prefetch of a block's qs via CuTe's inline-vISA XE_PREFETCH_2D (the legacy
// XE_2D_U32x16x8_LD_T::PREFETCH builtin is not lowered by this IGC: "Undefined function")
static inline void pf_blk(const uint32_t* qs, int t, int row0) {
#pragma unroll
  for (int i = 0; i < NQ; i++) {
    int* pl = __builtin_IB_subgroup_createBlock2DAddressPayload(
        (long)qs, K / 16 * 4 - 1, N - 1, K / 16 * 4 - 1, t * GPT * 2 + i * 8, row0, 8, 16, 1);
#if PFUC  // L1-uncached / L2-cached prefetch (what ESIMD's prefetch_2d with those hints emits)
    asm volatile("lsc_load_block2d.ugm.uc.ca (M1, 1)  %%null:d32.8x16nn flat[%0+(0,0)]" ::"rw.u"(pl));
#else
    cute::XE_PREFETCH_2D<32, 16, 8, 0>::copy(pl);
#endif
  }
}

// MBV: one group's integer dequant work in inline vISA, SIMD32 over per-WI vectors
// (row e of a uintN-per-WI value = GRF e). goff[l] = byte offset of grid entry of sub-block l,
// mk[4*kp + l] = sign mask of VNNI dword kp of sub-block l (bits 15 / 31).
using U4 = cute::intel::vector_t<uint32_t, 4>;
using U16 = cute::intel::vector_t<uint32_t, 16>;
// rv: per-lane constants (lane 0..3: ror amounts 28,4,12,20; lane 4..7: 0,7,14,21), built once
static inline void group_masks(uint32_t lo, uint32_t hi, uint32_t rv, U4& goff, U16& mk) {
  asm volatile(
      "{\n"
      ".decl LO v_type=G type=UD num_elts=16 alias=<%2,0>\n"
      ".decl HI v_type=G type=UD num_elts=16 alias=<%3,0>\n"
      ".decl RV v_type=G type=UD num_elts=16 alias=<%4,0>\n"
      ".decl GO v_type=G type=UD num_elts=64 alias=<%0,0>\n"
      ".decl MK v_type=G type=UD num_elts=256 alias=<%1,0>\n"
      ".decl T4 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl S7 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl S4 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl PR v_type=G type=UD num_elts=64 align=GRF\n"
      // goff[l] = ror(lo, RV[l]) & 0xff0
      "ror (M1_NM, 32) T4(0,0)<1> LO(0,0)<0;16,1> RV(0,0)<1;16,0>\n"
      "ror (M1_NM, 32) T4(2,0)<1> LO(0,0)<0;16,1> RV(0,2)<1;16,0>\n"
      "and (M1_NM, 32) GO(0,0)<1> T4(0,0)<1;1,0> 0xff0:ud\n"
      "and (M1_NM, 32) GO(2,0)<1> T4(2,0)<1;1,0> 0xff0:ud\n"
      // s7[l] = (hi >> 7l) & 127 ; S = s7 | s7 << 15 ; PR = cbit(s7) << 31
      "shr (M1_NM, 32) T4(0,0)<1> HI(0,0)<0;16,1> RV(0,4)<1;16,0>\n"
      "shr (M1_NM, 32) T4(2,0)<1> HI(0,0)<0;16,1> RV(0,6)<1;16,0>\n"
      "and (M1_NM, 32) S7(0,0)<1> T4(0,0)<1;1,0> 0x7f:ud\n"
      "and (M1_NM, 32) S7(2,0)<1> T4(2,0)<1;1,0> 0x7f:ud\n"
      "shl (M1_NM, 32) T4(0,0)<1> S7(0,0)<1;1,0> 0xf:ud\n"
      "shl (M1_NM, 32) T4(2,0)<1> S7(2,0)<1;1,0> 0xf:ud\n"
      "or (M1_NM, 32) S4(0,0)<1> T4(0,0)<1;1,0> S7(0,0)<1;1,0>\n"
      "or (M1_NM, 32) S4(2,0)<1> T4(2,0)<1;1,0> S7(2,0)<1;1,0>\n"
      "cbit (M1_NM, 32) PR(0,0)<1> S7(0,0)<1;1,0>\n"
      "cbit (M1_NM, 32) PR(2,0)<1> S7(2,0)<1;1,0>\n"
      "shl (M1_NM, 32) PR(0,0)<1> PR(0,0)<1;1,0> 0x1f:ud\n"
      "shl (M1_NM, 32) PR(2,0)<1> PR(2,0)<1;1,0> 0x1f:ud\n"
      // mk[kp] = (S << (15-2kp)) & 0x80008000 ; kp3: (S << 9) & 0x8000 | PR
      "shl (M1_NM, 32) T4(0,0)<1> S4(0,0)<1;1,0> 0xf:ud\n"
      "shl (M1_NM, 32) T4(2,0)<1> S4(2,0)<1;1,0> 0xf:ud\n"
      "and (M1_NM, 32) MK(0,0)<1> T4(0,0)<1;1,0> 0x80008000:ud\n"
      "and (M1_NM, 32) MK(2,0)<1> T4(2,0)<1;1,0> 0x80008000:ud\n"
      "shl (M1_NM, 32) T4(0,0)<1> S4(0,0)<1;1,0> 0xd:ud\n"
      "shl (M1_NM, 32) T4(2,0)<1> S4(2,0)<1;1,0> 0xd:ud\n"
      "and (M1_NM, 32) MK(4,0)<1> T4(0,0)<1;1,0> 0x80008000:ud\n"
      "and (M1_NM, 32) MK(6,0)<1> T4(2,0)<1;1,0> 0x80008000:ud\n"
      "shl (M1_NM, 32) T4(0,0)<1> S4(0,0)<1;1,0> 0xb:ud\n"
      "shl (M1_NM, 32) T4(2,0)<1> S4(2,0)<1;1,0> 0xb:ud\n"
      "and (M1_NM, 32) MK(8,0)<1> T4(0,0)<1;1,0> 0x80008000:ud\n"
      "and (M1_NM, 32) MK(10,0)<1> T4(2,0)<1;1,0> 0x80008000:ud\n"
      "shl (M1_NM, 32) T4(0,0)<1> S4(0,0)<1;1,0> 0x9:ud\n"
      "shl (M1_NM, 32) T4(2,0)<1> S4(2,0)<1;1,0> 0x9:ud\n"
      "and (M1_NM, 32) T4(0,0)<1> T4(0,0)<1;1,0> 0x8000:ud\n"
      "and (M1_NM, 32) T4(2,0)<1> T4(2,0)<1;1,0> 0x8000:ud\n"
      "or (M1_NM, 32) MK(12,0)<1> T4(0,0)<1;1,0> PR(0,0)<1;1,0>\n"
      "or (M1_NM, 32) MK(14,0)<1> T4(2,0)<1;1,0> PR(2,0)<1;1,0>\n"
      "}\n"
      : "=rw"(goff), "=rw"(mk)
      : "rw"(lo), "rw"(hi), "rw"(rv));
}

// both 16-k chunk B fragments of one group from the vISA masks
// MBV==2: the whole group (masks + 4 SLM grid gathers + XOR into both B fragments) in vISA
static inline void group_full(uint32_t lo, uint32_t hi, uint32_t rv, uint32_t tb, Bvec& B0,
                              Bvec& B1) {
  asm volatile(
      "{\n"
      ".decl LO v_type=G type=UD num_elts=16 alias=<%2,0>\n"
      ".decl HI v_type=G type=UD num_elts=16 alias=<%3,0>\n"
      ".decl RV v_type=G type=UD num_elts=16 alias=<%4,0>\n"
      ".decl TB v_type=G type=UD num_elts=16 alias=<%5,0>\n"
      ".decl BA v_type=G type=UD num_elts=128 alias=<%0,0>\n"
      ".decl BB v_type=G type=UD num_elts=128 alias=<%1,0>\n"
      ".decl GO v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl GO0 v_type=G type=UD num_elts=16 alias=<GO,0>\n"
      ".decl GO1 v_type=G type=UD num_elts=16 alias=<GO,64>\n"
      ".decl GO2 v_type=G type=UD num_elts=16 alias=<GO,128>\n"
      ".decl GO3 v_type=G type=UD num_elts=16 alias=<GO,192>\n"
      ".decl MK v_type=G type=UD num_elts=256 align=GRF\n"
      ".decl T4 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl S7 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl S4 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl PR v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl G0 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl G1 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl G2 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl G3 v_type=G type=UD num_elts=64 align=GRF\n"
      "ror (M1_NM, 32) T4(0,0)<1> LO(0,0)<0;16,1> RV(0,0)<1;16,0>\n"
      "ror (M1_NM, 32) T4(2,0)<1> LO(0,0)<0;16,1> RV(0,2)<1;16,0>\n"
      "and (M1_NM, 32) T4(0,0)<1> T4(0,0)<1;1,0> 0xff0:ud\n"
      "and (M1_NM, 32) T4(2,0)<1> T4(2,0)<1;1,0> 0xff0:ud\n"
      "add (M1_NM, 32) GO(0,0)<1> T4(0,0)<1;1,0> TB(0,0)<0;1,0>\n"
      "add (M1_NM, 32) GO(2,0)<1> T4(2,0)<1;1,0> TB(0,0)<0;1,0>\n"
      "lsc_load.slm (M1, 16) G0:d32x4 flat[GO0]:a32\n"
      "lsc_load.slm (M1, 16) G1:d32x4 flat[GO1]:a32\n"
      "lsc_load.slm (M1, 16) G2:d32x4 flat[GO2]:a32\n"
      "lsc_load.slm (M1, 16) G3:d32x4 flat[GO3]:a32\n"
      "shr (M1_NM, 32) T4(0,0)<1> HI(0,0)<0;16,1> RV(0,4)<1;16,0>\n"
      "shr (M1_NM, 32) T4(2,0)<1> HI(0,0)<0;16,1> RV(0,6)<1;16,0>\n"
      "and (M1_NM, 32) S7(0,0)<1> T4(0,0)<1;1,0> 0x7f:ud\n"
      "and (M1_NM, 32) S7(2,0)<1> T4(2,0)<1;1,0> 0x7f:ud\n"
      "shl (M1_NM, 32) T4(0,0)<1> S7(0,0)<1;1,0> 0xf:ud\n"
      "shl (M1_NM, 32) T4(2,0)<1> S7(2,0)<1;1,0> 0xf:ud\n"
      "or (M1_NM, 32) S4(0,0)<1> T4(0,0)<1;1,0> S7(0,0)<1;1,0>\n"
      "or (M1_NM, 32) S4(2,0)<1> T4(2,0)<1;1,0> S7(2,0)<1;1,0>\n"
      "cbit (M1_NM, 32) PR(0,0)<1> S7(0,0)<1;1,0>\n"
      "cbit (M1_NM, 32) PR(2,0)<1> S7(2,0)<1;1,0>\n"
      "shl (M1_NM, 32) PR(0,0)<1> PR(0,0)<1;1,0> 0x1f:ud\n"
      "shl (M1_NM, 32) PR(2,0)<1> PR(2,0)<1;1,0> 0x1f:ud\n"
      "shl (M1_NM, 32) T4(0,0)<1> S4(0,0)<1;1,0> 0xf:ud\n"
      "shl (M1_NM, 32) T4(2,0)<1> S4(2,0)<1;1,0> 0xf:ud\n"
      "and (M1_NM, 32) MK(0,0)<1> T4(0,0)<1;1,0> 0x80008000:ud\n"
      "and (M1_NM, 32) MK(2,0)<1> T4(2,0)<1;1,0> 0x80008000:ud\n"
      "shl (M1_NM, 32) T4(0,0)<1> S4(0,0)<1;1,0> 0xd:ud\n"
      "shl (M1_NM, 32) T4(2,0)<1> S4(2,0)<1;1,0> 0xd:ud\n"
      "and (M1_NM, 32) MK(4,0)<1> T4(0,0)<1;1,0> 0x80008000:ud\n"
      "and (M1_NM, 32) MK(6,0)<1> T4(2,0)<1;1,0> 0x80008000:ud\n"
      "shl (M1_NM, 32) T4(0,0)<1> S4(0,0)<1;1,0> 0xb:ud\n"
      "shl (M1_NM, 32) T4(2,0)<1> S4(2,0)<1;1,0> 0xb:ud\n"
      "and (M1_NM, 32) MK(8,0)<1> T4(0,0)<1;1,0> 0x80008000:ud\n"
      "and (M1_NM, 32) MK(10,0)<1> T4(2,0)<1;1,0> 0x80008000:ud\n"
      "shl (M1_NM, 32) T4(0,0)<1> S4(0,0)<1;1,0> 0x9:ud\n"
      "shl (M1_NM, 32) T4(2,0)<1> S4(2,0)<1;1,0> 0x9:ud\n"
      "and (M1_NM, 32) T4(0,0)<1> T4(0,0)<1;1,0> 0x8000:ud\n"
      "and (M1_NM, 32) T4(2,0)<1> T4(2,0)<1;1,0> 0x8000:ud\n"
      "or (M1_NM, 32) MK(12,0)<1> T4(0,0)<1;1,0> PR(0,0)<1;1,0>\n"
      "or (M1_NM, 32) MK(14,0)<1> T4(2,0)<1;1,0> PR(2,0)<1;1,0>\n"
      // B_c row 4h+kp = G_{2c+h}[kp] ^ MK[4kp + 2c+h]
      "xor (M1, 16) BA(0,0)<1> G0(0,0)<1;1,0> MK(0,0)<1;1,0>\n"
      "xor (M1, 16) BA(1,0)<1> G0(1,0)<1;1,0> MK(4,0)<1;1,0>\n"
      "xor (M1, 16) BA(2,0)<1> G0(2,0)<1;1,0> MK(8,0)<1;1,0>\n"
      "xor (M1, 16) BA(3,0)<1> G0(3,0)<1;1,0> MK(12,0)<1;1,0>\n"
      "xor (M1, 16) BA(4,0)<1> G1(0,0)<1;1,0> MK(1,0)<1;1,0>\n"
      "xor (M1, 16) BA(5,0)<1> G1(1,0)<1;1,0> MK(5,0)<1;1,0>\n"
      "xor (M1, 16) BA(6,0)<1> G1(2,0)<1;1,0> MK(9,0)<1;1,0>\n"
      "xor (M1, 16) BA(7,0)<1> G1(3,0)<1;1,0> MK(13,0)<1;1,0>\n"
      "xor (M1, 16) BB(0,0)<1> G2(0,0)<1;1,0> MK(2,0)<1;1,0>\n"
      "xor (M1, 16) BB(1,0)<1> G2(1,0)<1;1,0> MK(6,0)<1;1,0>\n"
      "xor (M1, 16) BB(2,0)<1> G2(2,0)<1;1,0> MK(10,0)<1;1,0>\n"
      "xor (M1, 16) BB(3,0)<1> G2(3,0)<1;1,0> MK(14,0)<1;1,0>\n"
      "xor (M1, 16) BB(4,0)<1> G3(0,0)<1;1,0> MK(3,0)<1;1,0>\n"
      "xor (M1, 16) BB(5,0)<1> G3(1,0)<1;1,0> MK(7,0)<1;1,0>\n"
      "xor (M1, 16) BB(6,0)<1> G3(2,0)<1;1,0> MK(11,0)<1;1,0>\n"
      "xor (M1, 16) BB(7,0)<1> G3(3,0)<1;1,0> MK(15,0)<1;1,0>\n"
      "}\n"
      : "=rw"(B0), "=rw"(B1)
      : "rw"(lo), "rw"(hi), "rw"(rv), "rw"(tb));
}

// MBV==5: grid rows AND sign masks both from SLM tables (VS=4 gathers, same SoA layout),
// so B = G ^ MK elementwise; ~half the integer ALU of the computed-sign path.
// rv lanes 0..3 = grid ror {28,4,12,20}, lanes 4..7 = sign ror {28,3,10,17}
static inline void group_tab2(uint32_t lo, uint32_t hi, uint32_t rv, uint32_t tb, Bvec& B0,
                              Bvec& B1) {
  asm volatile(
      "{\n"
      ".decl LO v_type=G type=UD num_elts=16 alias=<%2,0>\n"
      ".decl HI v_type=G type=UD num_elts=16 alias=<%3,0>\n"
      ".decl RV v_type=G type=UD num_elts=16 alias=<%4,0>\n"
      ".decl TB v_type=G type=UD num_elts=16 alias=<%5,0>\n"
      ".decl BA v_type=G type=UD num_elts=128 alias=<%0,0>\n"
      ".decl BB v_type=G type=UD num_elts=128 alias=<%1,0>\n"
      ".decl GO v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl GO0 v_type=G type=UD num_elts=16 alias=<GO,0>\n"
      ".decl GO1 v_type=G type=UD num_elts=16 alias=<GO,64>\n"
      ".decl GO2 v_type=G type=UD num_elts=16 alias=<GO,128>\n"
      ".decl GO3 v_type=G type=UD num_elts=16 alias=<GO,192>\n"
      ".decl SO v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl SO0 v_type=G type=UD num_elts=16 alias=<SO,0>\n"
      ".decl SO1 v_type=G type=UD num_elts=16 alias=<SO,64>\n"
      ".decl SO2 v_type=G type=UD num_elts=16 alias=<SO,128>\n"
      ".decl SO3 v_type=G type=UD num_elts=16 alias=<SO,192>\n"
      ".decl T4 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl G0 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl G1 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl G2 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl G3 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl M0 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl M1 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl M2 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl M3 v_type=G type=UD num_elts=64 align=GRF\n"
      "ror (M1_NM, 32) T4(0,0)<1> LO(0,0)<0;16,1> RV(0,0)<1;16,0>\n"
      "ror (M1_NM, 32) T4(2,0)<1> LO(0,0)<0;16,1> RV(0,2)<1;16,0>\n"
      "and (M1_NM, 32) T4(0,0)<1> T4(0,0)<1;1,0> 0xff0:ud\n"
      "and (M1_NM, 32) T4(2,0)<1> T4(2,0)<1;1,0> 0xff0:ud\n"
      "add (M1_NM, 32) GO(0,0)<1> T4(0,0)<1;1,0> TB(0,0)<0;1,0>\n"
      "add (M1_NM, 32) GO(2,0)<1> T4(2,0)<1;1,0> TB(0,0)<0;1,0>\n"
      "lsc_load.slm (M1, 16) G0:d32x4 flat[GO0]:a32\n"
      "lsc_load.slm (M1, 16) G1:d32x4 flat[GO1]:a32\n"
      "lsc_load.slm (M1, 16) G2:d32x4 flat[GO2]:a32\n"
      "lsc_load.slm (M1, 16) G3:d32x4 flat[GO3]:a32\n"
      "ror (M1_NM, 32) T4(0,0)<1> HI(0,0)<0;16,1> RV(0,4)<1;16,0>\n"
      "ror (M1_NM, 32) T4(2,0)<1> HI(0,0)<0;16,1> RV(0,6)<1;16,0>\n"
      "and (M1_NM, 32) T4(0,0)<1> T4(0,0)<1;1,0> 0x7f0:ud\n"
      "and (M1_NM, 32) T4(2,0)<1> T4(2,0)<1;1,0> 0x7f0:ud\n"
      "add (M1_NM, 32) SO(0,0)<1> T4(0,0)<1;1,0> TB(0,1)<0;1,0>\n"
      "add (M1_NM, 32) SO(2,0)<1> T4(2,0)<1;1,0> TB(0,1)<0;1,0>\n"
      "lsc_load.slm (M1, 16) M0:d32x4 flat[SO0]:a32\n"
      "lsc_load.slm (M1, 16) M1:d32x4 flat[SO1]:a32\n"
      "lsc_load.slm (M1, 16) M2:d32x4 flat[SO2]:a32\n"
      "lsc_load.slm (M1, 16) M3:d32x4 flat[SO3]:a32\n"
      "xor (M1, 32) BA(0,0)<1> G0(0,0)<1;1,0> M0(0,0)<1;1,0>\n"
      "xor (M1, 32) BA(2,0)<1> G0(2,0)<1;1,0> M0(2,0)<1;1,0>\n"
      "xor (M1, 32) BA(4,0)<1> G1(0,0)<1;1,0> M1(0,0)<1;1,0>\n"
      "xor (M1, 32) BA(6,0)<1> G1(2,0)<1;1,0> M1(2,0)<1;1,0>\n"
      "xor (M1, 32) BB(0,0)<1> G2(0,0)<1;1,0> M2(0,0)<1;1,0>\n"
      "xor (M1, 32) BB(2,0)<1> G2(2,0)<1;1,0> M2(2,0)<1;1,0>\n"
      "xor (M1, 32) BB(4,0)<1> G3(0,0)<1;1,0> M3(0,0)<1;1,0>\n"
      "xor (M1, 32) BB(6,0)<1> G3(2,0)<1;1,0> M3(2,0)<1;1,0>\n"
      "}\n"
      : "=rw"(B0), "=rw"(B1)
      : "rw"(lo), "rw"(hi), "rw"(rv), "rw"(tb));
}

static inline void group_full_bfn(uint32_t lo, uint32_t hi, uint32_t rv, uint32_t tb, Bvec& B0,
                              Bvec& B1) {
  asm volatile(
      "{\n"
      ".decl LO v_type=G type=UD num_elts=16 alias=<%2,0>\n"
      ".decl HI v_type=G type=UD num_elts=16 alias=<%3,0>\n"
      ".decl RV v_type=G type=UD num_elts=16 alias=<%4,0>\n"
      ".decl TB v_type=G type=UD num_elts=16 alias=<%5,0>\n"
      ".decl BA v_type=G type=UD num_elts=128 alias=<%0,0>\n"
      ".decl BB v_type=G type=UD num_elts=128 alias=<%1,0>\n"
      ".decl GO v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl GO0 v_type=G type=UD num_elts=16 alias=<GO,0>\n"
      ".decl GO1 v_type=G type=UD num_elts=16 alias=<GO,64>\n"
      ".decl GO2 v_type=G type=UD num_elts=16 alias=<GO,128>\n"
      ".decl GO3 v_type=G type=UD num_elts=16 alias=<GO,192>\n"
      ".decl MK v_type=G type=UD num_elts=256 align=GRF\n"
      ".decl T4 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl S7 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl S4 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl PR v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl G0 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl G1 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl G2 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl G3 v_type=G type=UD num_elts=64 align=GRF\n"
      "ror (M1_NM, 32) T4(0,0)<1> LO(0,0)<0;16,1> RV(0,0)<1;16,0>\n"
      "ror (M1_NM, 32) T4(2,0)<1> LO(0,0)<0;16,1> RV(0,2)<1;16,0>\n"
      "and (M1_NM, 32) T4(0,0)<1> T4(0,0)<1;1,0> 0xff0:ud\n"
      "and (M1_NM, 32) T4(2,0)<1> T4(2,0)<1;1,0> 0xff0:ud\n"
      "add (M1_NM, 32) GO(0,0)<1> T4(0,0)<1;1,0> TB(0,0)<0;1,0>\n"
      "add (M1_NM, 32) GO(2,0)<1> T4(2,0)<1;1,0> TB(0,0)<0;1,0>\n"
      "lsc_load.slm (M1, 16) G0:d32x4 flat[GO0]:a32\n"
      "lsc_load.slm (M1, 16) G1:d32x4 flat[GO1]:a32\n"
      "lsc_load.slm (M1, 16) G2:d32x4 flat[GO2]:a32\n"
      "lsc_load.slm (M1, 16) G3:d32x4 flat[GO3]:a32\n"
      "shr (M1_NM, 32) T4(0,0)<1> HI(0,0)<0;16,1> RV(0,4)<1;16,0>\n"
      "shr (M1_NM, 32) T4(2,0)<1> HI(0,0)<0;16,1> RV(0,6)<1;16,0>\n"
      "and (M1_NM, 32) S7(0,0)<1> T4(0,0)<1;1,0> 0x7f:ud\n"
      "and (M1_NM, 32) S7(2,0)<1> T4(2,0)<1;1,0> 0x7f:ud\n"
      "shl (M1_NM, 32) T4(0,0)<1> S7(0,0)<1;1,0> 0xf:ud\n"
      "shl (M1_NM, 32) T4(2,0)<1> S7(2,0)<1;1,0> 0xf:ud\n"
      "or (M1_NM, 32) S4(0,0)<1> T4(0,0)<1;1,0> S7(0,0)<1;1,0>\n"
      "or (M1_NM, 32) S4(2,0)<1> T4(2,0)<1;1,0> S7(2,0)<1;1,0>\n"
      "cbit (M1_NM, 32) PR(0,0)<1> S7(0,0)<1;1,0>\n"
      "cbit (M1_NM, 32) PR(2,0)<1> S7(2,0)<1;1,0>\n"
      "shl (M1_NM, 32) PR(0,0)<1> PR(0,0)<1;1,0> 0x1f:ud\n"
      "shl (M1_NM, 32) PR(2,0)<1> PR(2,0)<1;1,0> 0x1f:ud\n"
      "shl (M1_NM, 32) MK(0,0)<1> S4(0,0)<1;1,0> 0xf:ud\n"
      "shl (M1_NM, 32) MK(2,0)<1> S4(2,0)<1;1,0> 0xf:ud\n"
      "shl (M1_NM, 32) MK(4,0)<1> S4(0,0)<1;1,0> 0xd:ud\n"
      "shl (M1_NM, 32) MK(6,0)<1> S4(2,0)<1;1,0> 0xd:ud\n"
      "shl (M1_NM, 32) MK(8,0)<1> S4(0,0)<1;1,0> 0xb:ud\n"
      "shl (M1_NM, 32) MK(10,0)<1> S4(2,0)<1;1,0> 0xb:ud\n"
      "shl (M1_NM, 32) T4(0,0)<1> S4(0,0)<1;1,0> 0x9:ud\n"
      "shl (M1_NM, 32) T4(2,0)<1> S4(2,0)<1;1,0> 0x9:ud\n"
      "and (M1_NM, 32) T4(0,0)<1> T4(0,0)<1;1,0> 0x8000:ud\n"
      "and (M1_NM, 32) T4(2,0)<1> T4(2,0)<1;1,0> 0x8000:ud\n"
      "or (M1_NM, 32) MK(12,0)<1> T4(0,0)<1;1,0> PR(0,0)<1;1,0>\n"
      "or (M1_NM, 32) MK(14,0)<1> T4(2,0)<1;1,0> PR(2,0)<1;1,0>\n"
      // B_c row 4h+kp = G_{2c+h}[kp] ^ MK[4kp + 2c+h]
      "bfn.x6a (M1, 16) BA(0,0)<1> G0(0,0)<1;1,0> MK(0,0)<1;1,0> 0x80008000:ud\n"
      "bfn.x6a (M1, 16) BA(1,0)<1> G0(1,0)<1;1,0> MK(4,0)<1;1,0> 0x80008000:ud\n"
      "bfn.x6a (M1, 16) BA(2,0)<1> G0(2,0)<1;1,0> MK(8,0)<1;1,0> 0x80008000:ud\n"
      "xor (M1, 16) BA(3,0)<1> G0(3,0)<1;1,0> MK(12,0)<1;1,0>\n"
      "bfn.x6a (M1, 16) BA(4,0)<1> G1(0,0)<1;1,0> MK(1,0)<1;1,0> 0x80008000:ud\n"
      "bfn.x6a (M1, 16) BA(5,0)<1> G1(1,0)<1;1,0> MK(5,0)<1;1,0> 0x80008000:ud\n"
      "bfn.x6a (M1, 16) BA(6,0)<1> G1(2,0)<1;1,0> MK(9,0)<1;1,0> 0x80008000:ud\n"
      "xor (M1, 16) BA(7,0)<1> G1(3,0)<1;1,0> MK(13,0)<1;1,0>\n"
      "bfn.x6a (M1, 16) BB(0,0)<1> G2(0,0)<1;1,0> MK(2,0)<1;1,0> 0x80008000:ud\n"
      "bfn.x6a (M1, 16) BB(1,0)<1> G2(1,0)<1;1,0> MK(6,0)<1;1,0> 0x80008000:ud\n"
      "bfn.x6a (M1, 16) BB(2,0)<1> G2(2,0)<1;1,0> MK(10,0)<1;1,0> 0x80008000:ud\n"
      "xor (M1, 16) BB(3,0)<1> G2(3,0)<1;1,0> MK(14,0)<1;1,0>\n"
      "bfn.x6a (M1, 16) BB(4,0)<1> G3(0,0)<1;1,0> MK(3,0)<1;1,0> 0x80008000:ud\n"
      "bfn.x6a (M1, 16) BB(5,0)<1> G3(1,0)<1;1,0> MK(7,0)<1;1,0> 0x80008000:ud\n"
      "bfn.x6a (M1, 16) BB(6,0)<1> G3(2,0)<1;1,0> MK(11,0)<1;1,0> 0x80008000:ud\n"
      "xor (M1, 16) BB(7,0)<1> G3(3,0)<1;1,0> MK(15,0)<1;1,0>\n"
      "}\n"
      : "=rw"(B0), "=rw"(B1)
      : "rw"(lo), "rw"(hi), "rw"(rv), "rw"(tb));
}

// MBV==7: group_full_bfn split in two so the grid gathers of group g+1 can be placed (in
// source order) before group g's DPASes -- the SYCL finalizer runs with -nodpsendreorder,
// so it never hoists a send above a dpas by itself (the ESIMD/VC path does).
static inline void grid_gather(uint32_t lo, uint32_t rv, uint32_t tb, U4& G0, U4& G1, U4& G2, U4& G3) {
  asm volatile(
      "{\n"
      ".decl LO v_type=G type=UD num_elts=16 alias=<%4,0>\n"
      ".decl RV v_type=G type=UD num_elts=16 alias=<%5,0>\n"
      ".decl TB v_type=G type=UD num_elts=16 alias=<%6,0>\n"
      ".decl GO v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl GO0 v_type=G type=UD num_elts=16 alias=<GO,0>\n"
      ".decl GO1 v_type=G type=UD num_elts=16 alias=<GO,64>\n"
      ".decl GO2 v_type=G type=UD num_elts=16 alias=<GO,128>\n"
      ".decl GO3 v_type=G type=UD num_elts=16 alias=<GO,192>\n"
      ".decl T4 v_type=G type=UD num_elts=64 align=GRF\n"
      "ror (M1_NM, 32) T4(0,0)<1> LO(0,0)<0;16,1> RV(0,0)<1;16,0>\n"
      "ror (M1_NM, 32) T4(2,0)<1> LO(0,0)<0;16,1> RV(0,2)<1;16,0>\n"
      "and (M1_NM, 32) T4(0,0)<1> T4(0,0)<1;1,0> 0xff0:ud\n"
      "and (M1_NM, 32) T4(2,0)<1> T4(2,0)<1;1,0> 0xff0:ud\n"
      "add (M1_NM, 32) GO(0,0)<1> T4(0,0)<1;1,0> TB(0,0)<0;1,0>\n"
      "add (M1_NM, 32) GO(2,0)<1> T4(2,0)<1;1,0> TB(0,0)<0;1,0>\n"
      "lsc_load.slm (M1, 16) %0:d32x4 flat[GO0]:a32\n"
      "lsc_load.slm (M1, 16) %1:d32x4 flat[GO1]:a32\n"
      "lsc_load.slm (M1, 16) %2:d32x4 flat[GO2]:a32\n"
      "lsc_load.slm (M1, 16) %3:d32x4 flat[GO3]:a32\n"
      "}\n"
      : "=rw"(G0), "=rw"(G1), "=rw"(G2), "=rw"(G3)
      : "rw"(lo), "rw"(rv), "rw"(tb));
}
static inline void sign_bfn(uint32_t hi, uint32_t rv, const U4& G0, const U4& G1, const U4& G2,
                            const U4& G3, Bvec& B0, Bvec& B1) {
  asm volatile(
      "{\n"
      ".decl HI v_type=G type=UD num_elts=16 alias=<%2,0>\n"
      ".decl RV v_type=G type=UD num_elts=16 alias=<%3,0>\n"
      ".decl G0 v_type=G type=UD num_elts=64 alias=<%4,0>\n"
      ".decl G1 v_type=G type=UD num_elts=64 alias=<%5,0>\n"
      ".decl G2 v_type=G type=UD num_elts=64 alias=<%6,0>\n"
      ".decl G3 v_type=G type=UD num_elts=64 alias=<%7,0>\n"
      ".decl BA v_type=G type=UD num_elts=128 alias=<%0,0>\n"
      ".decl BB v_type=G type=UD num_elts=128 alias=<%1,0>\n"
      ".decl MK v_type=G type=UD num_elts=256 align=GRF\n"
      ".decl T4 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl S7 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl S4 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl PR v_type=G type=UD num_elts=64 align=GRF\n"
      "shr (M1_NM, 32) T4(0,0)<1> HI(0,0)<0;16,1> RV(0,4)<1;16,0>\n"
      "shr (M1_NM, 32) T4(2,0)<1> HI(0,0)<0;16,1> RV(0,6)<1;16,0>\n"
      "and (M1_NM, 32) S7(0,0)<1> T4(0,0)<1;1,0> 0x7f:ud\n"
      "and (M1_NM, 32) S7(2,0)<1> T4(2,0)<1;1,0> 0x7f:ud\n"
      "shl (M1_NM, 32) T4(0,0)<1> S7(0,0)<1;1,0> 0xf:ud\n"
      "shl (M1_NM, 32) T4(2,0)<1> S7(2,0)<1;1,0> 0xf:ud\n"
      "or (M1_NM, 32) S4(0,0)<1> T4(0,0)<1;1,0> S7(0,0)<1;1,0>\n"
      "or (M1_NM, 32) S4(2,0)<1> T4(2,0)<1;1,0> S7(2,0)<1;1,0>\n"
      "cbit (M1_NM, 32) PR(0,0)<1> S7(0,0)<1;1,0>\n"
      "cbit (M1_NM, 32) PR(2,0)<1> S7(2,0)<1;1,0>\n"
      "shl (M1_NM, 32) PR(0,0)<1> PR(0,0)<1;1,0> 0x1f:ud\n"
      "shl (M1_NM, 32) PR(2,0)<1> PR(2,0)<1;1,0> 0x1f:ud\n"
      "shl (M1_NM, 32) MK(0,0)<1> S4(0,0)<1;1,0> 0xf:ud\n"
      "shl (M1_NM, 32) MK(2,0)<1> S4(2,0)<1;1,0> 0xf:ud\n"
      "shl (M1_NM, 32) MK(4,0)<1> S4(0,0)<1;1,0> 0xd:ud\n"
      "shl (M1_NM, 32) MK(6,0)<1> S4(2,0)<1;1,0> 0xd:ud\n"
      "shl (M1_NM, 32) MK(8,0)<1> S4(0,0)<1;1,0> 0xb:ud\n"
      "shl (M1_NM, 32) MK(10,0)<1> S4(2,0)<1;1,0> 0xb:ud\n"
      "shl (M1_NM, 32) T4(0,0)<1> S4(0,0)<1;1,0> 0x9:ud\n"
      "shl (M1_NM, 32) T4(2,0)<1> S4(2,0)<1;1,0> 0x9:ud\n"
      "and (M1_NM, 32) T4(0,0)<1> T4(0,0)<1;1,0> 0x8000:ud\n"
      "and (M1_NM, 32) T4(2,0)<1> T4(2,0)<1;1,0> 0x8000:ud\n"
      "or (M1_NM, 32) MK(12,0)<1> T4(0,0)<1;1,0> PR(0,0)<1;1,0>\n"
      "or (M1_NM, 32) MK(14,0)<1> T4(2,0)<1;1,0> PR(2,0)<1;1,0>\n"
      "bfn.x6a (M1, 16) BA(0,0)<1> G0(0,0)<1;1,0> MK(0,0)<1;1,0> 0x80008000:ud\n"
      "bfn.x6a (M1, 16) BA(1,0)<1> G0(1,0)<1;1,0> MK(4,0)<1;1,0> 0x80008000:ud\n"
      "bfn.x6a (M1, 16) BA(2,0)<1> G0(2,0)<1;1,0> MK(8,0)<1;1,0> 0x80008000:ud\n"
      "xor (M1, 16) BA(3,0)<1> G0(3,0)<1;1,0> MK(12,0)<1;1,0>\n"
      "bfn.x6a (M1, 16) BA(4,0)<1> G1(0,0)<1;1,0> MK(1,0)<1;1,0> 0x80008000:ud\n"
      "bfn.x6a (M1, 16) BA(5,0)<1> G1(1,0)<1;1,0> MK(5,0)<1;1,0> 0x80008000:ud\n"
      "bfn.x6a (M1, 16) BA(6,0)<1> G1(2,0)<1;1,0> MK(9,0)<1;1,0> 0x80008000:ud\n"
      "xor (M1, 16) BA(7,0)<1> G1(3,0)<1;1,0> MK(13,0)<1;1,0>\n"
      "bfn.x6a (M1, 16) BB(0,0)<1> G2(0,0)<1;1,0> MK(2,0)<1;1,0> 0x80008000:ud\n"
      "bfn.x6a (M1, 16) BB(1,0)<1> G2(1,0)<1;1,0> MK(6,0)<1;1,0> 0x80008000:ud\n"
      "bfn.x6a (M1, 16) BB(2,0)<1> G2(2,0)<1;1,0> MK(10,0)<1;1,0> 0x80008000:ud\n"
      "xor (M1, 16) BB(3,0)<1> G2(3,0)<1;1,0> MK(14,0)<1;1,0>\n"
      "bfn.x6a (M1, 16) BB(4,0)<1> G3(0,0)<1;1,0> MK(3,0)<1;1,0> 0x80008000:ud\n"
      "bfn.x6a (M1, 16) BB(5,0)<1> G3(1,0)<1;1,0> MK(7,0)<1;1,0> 0x80008000:ud\n"
      "bfn.x6a (M1, 16) BB(6,0)<1> G3(2,0)<1;1,0> MK(11,0)<1;1,0> 0x80008000:ud\n"
      "xor (M1, 16) BB(7,0)<1> G3(3,0)<1;1,0> MK(15,0)<1;1,0>\n"
      "}\n"
      : "=rw"(B0), "=rw"(B1)
      : "rw"(hi), "rw"(rv), "rw"(G0), "rw"(G1), "rw"(G2), "rw"(G3));
}

using LTab = const __attribute__((opencl_local)) sycl::uint4;
struct GStage {  // one group's looked-up grid rows + sign masks (software-pipeline stage)
  sycl::uint4 G[4];
  U16 mk;
};
static inline void stage_gather(uint32_t lo, uint32_t hi, uint32_t rv, LTab* tabl, GStage& st) {
  U4 goff;
  group_masks(lo, hi, rv, goff, st.mk);
#pragma unroll
  for (int l = 0; l < 4; l++) st.G[l] = tabl[goff[l] >> 4];
}
static inline void stage_xor(const GStage& st, Bvec* Bc) {
#pragma unroll
  for (int l = 0; l < 4; l++)
#pragma unroll
    for (int kp = 0; kp < 4; kp++) Bc[l >> 1][4 * (l & 1) + kp] = st.G[l][kp] ^ st.mk[4 * kp + l];
}


static inline void make_b_group(uint32_t lo, uint32_t hi, uint32_t rv, LTab* tabl, Bvec* Bc) {
  U4 goff;
  U16 mk;
  group_masks(lo, hi, rv, goff, mk);
#pragma unroll
  for (int l = 0; l < 4; l++) {
    const sycl::uint4 G = tabl[goff[l] >> 4];
#pragma unroll
    for (int kp = 0; kp < 4; kp++) Bc[l >> 1][4 * (l & 1) + kp] = G[kp] ^ mk[4 * kp + l];
  }
}

static inline Bvec make_b(uint32_t lo, uint32_t hi, int c, const uint32_t* tab) {
  uint32_t bd[8];
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int l = 2 * c + h;
    const uint32_t gi = (lo >> (8 * l)) & 255;
    const sycl::uint4 G = *reinterpret_cast<const sycl::uint4*>(tab + gi * 4);
    const uint32_t s7 = (hi >> (7 * l)) & 127;
#if SMUL
    const uint32_t S = s7 * 0x8001u;  // == s7 | s7 << 15 (no overlap), one op
#else
    const uint32_t S = s7 | (s7 << 15);  // parity kept off this chain (see esimd_iq2_v4.cpp)
#endif
    bd[4 * h + 0] = G[0] ^ ((S << 15) & 0x80008000u);
    bd[4 * h + 1] = G[1] ^ ((S << 13) & 0x80008000u);
    bd[4 * h + 2] = G[2] ^ ((S << 11) & 0x80008000u);
    bd[4 * h + 3] = G[3] ^ ((S << 9) & 0x8000u) ^ ((uint32_t)sycl::popcount(s7) << 31);
  }
  Bvec B;
#pragma unroll
  for (int i = 0; i < 8; i++) B[i] = bd[i];
  return B;
}
#endif

#ifndef TSCI
#define TSCI 0
#endif
#if defined(__SYCL_DEVICE_ONLY__) && TSCI
#define TSTAMP(k, dep) asm volatile("mov (M1, 16) %0(0,0)<1> %%tsc(0,0)<0;1,0>\n" : "=rw"(tsv[k]) : "rw"(dep))
#else
#define TSTAMP(k, dep)
#endif
struct IQ2Kernel {
  const uint32_t* qs;
  const fp16* dptr;
  const uint32_t* tabg;
  const fp16* x;
  fp16* y;
  local_accessor<uint32_t, 1> slm;
  float* dbg;
  uint32_t* tsb;

  [[sycl::reqd_sub_group_size(16)]] void operator()(nd_item<1> it) const {
#ifdef __SYCL_DEVICE_ONLY__
    auto sg = it.get_sub_group();
    const int lane = sg.get_local_id()[0];
    const int t = sg.get_group_linear_id();  // provably uniform (needed for block reads)
#ifndef RBI  // 1: row blocks interleaved across WGs (block rb of WG w = rows (rb*NWG + w)*16)
#define RBI 0
#endif
#if RBI
    const int rowb = it.get_group(0) * 16;
#define RBOFF(r) ((r) * (N / RB))
#else
    const int rowb = it.get_group(0) * RB * 16;
#define RBOFF(r) ((r) * 16)
#endif
    uint32_t* tab = &slm[TABOFF];
    LTab* tabl = reinterpret_cast<LTab*>(
        slm.template get_multi_ptr<sycl::access::decorated::yes>().get() + TABOFF);
    const uint32_t tb = cute::cast_smem_ptr_to_uint(tab) + (lane == 1 ? 4096u : 0u);
#if MBV == 5
    const uint32_t rv = lane < 4 ? (uint32_t)((8 * lane + 28) & 31) : (uint32_t)((7 * (lane - 4) + 28) & 31);
#else
    const uint32_t rv = lane < 4 ? (uint32_t)((8 * lane + 28) & 31) : (uint32_t)(7 * (lane - 4));
#endif
#if TSCI
    uint32_t tsv[16];
    TSTAMP(0, lane);
#endif
    using LF = __attribute__((opencl_local)) float;
#if RALL8
    LF* red = reinterpret_cast<LF*>(slm.template get_multi_ptr<sycl::access::decorated::yes>().get());
#else
    LF* red = reinterpret_cast<LF*>(slm.template get_multi_ptr<sycl::access::decorated::yes>().get()) + TABW;
#endif

    Blk ring[NRING];
    load_blk(ring[0], qs, dptr, t, rowb, lane);
#if !LATE1  // LATE1: block 1 (+L2 prefetch) requested only once block 0 has arrived
    if (RB > 1) load_blk(ring[1], qs, dptr, t, rowb + RBOFF(1), lane);
#if PFL2
    for (int i = 2; i < 2 + PFL2 && i < RB; i++) pf_blk(qs, t, rowb + RBOFF(i));
#endif
#endif
#ifndef TABV  // 1: table copy = all loads first, then all SLM stores (one global round trip)
#define TABV 0
#endif
#if TABV
    constexpr int TPW = (TABW + KT * 16 - 1) / (KT * 16);
    uint32_t tv[TPW];
#if TABV == 2  // table loads issued before the x loads, stored after them
#pragma unroll
    for (int j = 0; j < TPW; j++) {
      const int i = it.get_local_linear_id() + j * KT * 16;
      tv[j] = i < TABW ? tabg[i] : 0u;
    }
#endif
#else
    for (int i = it.get_local_linear_id(); i < TABW; i += KT * 16) tab[i] = tabg[i];
#endif
#ifndef XBR
#define XBR 0
#endif
#ifndef AAFTER  // 1: x / A fragments loaded after the table barrier (IGC otherwise waits for
#define AAFTER 0  // them before signalling it: a second serial global latency at start-up)
#endif
#if !AAFTER
    // A fragments for every 16-k chunk of the thread's slice: WI k holds x[m][k0 + k], m < RC
    const uint16_t* xu = reinterpret_cast<const uint16_t*>(x);
#if ALOAD  // A fragment re-read per use (2D block load, L1-hit): frees NCH*MT*RC regs
    auto AT = [&](int ch, int mt) {
      Avec a;
      uint16_t tmp[8];
      cute::XE_2D_U16x8x16_LD_N::copy(x, K * 2, MM, K * 2,
                                      cute::intel::coord_t{t * KS + ch * 16, mt * 8}, tmp);
#pragma unroll
      for (int m = 0; m < 8; m++) a[m] = tmp[m];
      return a;
    };
#else
#define AT(ch, mt) At[ch][mt]
    Avec At[NCH][MT];
#pragma unroll
    for (int ch = 0; ch < NCH; ch++)
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
      {
#if MM >= 8 && A2D  // one 8x16 2D block load = the DPAS A fragment (WI k gets column k of each row)
        uint16_t tmp[8];
        cute::XE_2D_U16x8x16_LD_N::copy(x, K * 2, MM, K * 2,
                                        cute::intel::coord_t{t * KS + ch * 16, mt * 8}, tmp);
#pragma unroll
        for (int m = 0; m < 8; m++) At[ch][mt][m] = tmp[m];
#elif XBR  // filled below by one block read per row
#else
#pragma unroll
        for (int m = 0; m < RC; m++) At[ch][mt][m] = sg_read_u16(xu + (size_t)(mt * 8 + m) * K + t * KS + ch * 16);
#endif
      }
#if XBR && !(MM >= 8 && A2D)  // one sub-group block read of NCH u16 per row: element ch = x[m][t*KS + 16ch + lane]
#pragma unroll
    for (int m = 0; m < RC; m++) {
      auto v = __spirv_SubgroupBlockReadINTEL<cute::intel::vector_t<uint16_t, NCH>>(
          (const __attribute__((opencl_global)) uint16_t*)(xu + (size_t)m * K + t * KS));
#pragma unroll
      for (int ch = 0; ch < NCH; ch++) At[ch][0][m] = v[ch];  // Avec elements are raw 16-bit (as sg_read_u16)
    }
#endif
#endif  // ALOAD
#endif
#if TABV
    {
#if TABV == 3  // one sub-group block read of TPW dwords per WI: element e = tabg[sg*16*TPW + 16e + lane]
      {
        auto v = __spirv_SubgroupBlockReadINTEL<cute::intel::vector_t<uint32_t, TPW>>(
            (const __attribute__((opencl_global)) uint32_t*)(tabg + t * 16 * TPW));
#pragma unroll
        for (int j = 0; j < TPW; j++) tv[j] = v[j];
      }
#pragma unroll
      for (int j = 0; j < TPW; j++) tab[t * 16 * TPW + 16 * j + lane] = tv[j];
#endif
#if TABV == 1
#pragma unroll
      for (int j = 0; j < TPW; j++) {
        const int i = it.get_local_linear_id() + j * KT * 16;
        tv[j] = i < TABW ? tabg[i] : 0u;
      }
#endif
#pragma unroll
      for (int j = 0; j < TPW && TABV != 3; j++) {
        const int i = it.get_local_linear_id() + j * KT * 16;
        if (i < TABW) tab[i] = tv[j];
      }
    }
#endif
#if REDAT
    for (int i = it.get_local_linear_id(); i < RB * MM * 16; i += KT * 16) red[i] = 0.f;
#endif
    TSTAMP(14, lane);
    wg_barrier_local();
    TSTAMP(1, lane);
#if AAFTER
    // A fragments for every 16-k chunk of the thread's slice: WI k holds x[m][k0 + k], m < RC
    const uint16_t* xu = reinterpret_cast<const uint16_t*>(x);
#if ALOAD  // A fragment re-read per use (2D block load, L1-hit): frees NCH*MT*RC regs
    auto AT = [&](int ch, int mt) {
      Avec a;
      uint16_t tmp[8];
      cute::XE_2D_U16x8x16_LD_N::copy(x, K * 2, MM, K * 2,
                                      cute::intel::coord_t{t * KS + ch * 16, mt * 8}, tmp);
#pragma unroll
      for (int m = 0; m < 8; m++) a[m] = tmp[m];
      return a;
    };
#else
#define AT(ch, mt) At[ch][mt]
    Avec At[NCH][MT];
#pragma unroll
    for (int ch = 0; ch < NCH; ch++)
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
      {
#if MM >= 8 && A2D  // one 8x16 2D block load = the DPAS A fragment (WI k gets column k of each row)
        uint16_t tmp[8];
        cute::XE_2D_U16x8x16_LD_N::copy(x, K * 2, MM, K * 2,
                                        cute::intel::coord_t{t * KS + ch * 16, mt * 8}, tmp);
#pragma unroll
        for (int m = 0; m < 8; m++) At[ch][mt][m] = tmp[m];
#elif XBR  // filled below by one block read per row
#else
#pragma unroll
        for (int m = 0; m < RC; m++) At[ch][mt][m] = sg_read_u16(xu + (size_t)(mt * 8 + m) * K + t * KS + ch * 16);
#endif
      }
#if XBR && !(MM >= 8 && A2D)  // one sub-group block read of NCH u16 per row: element ch = x[m][t*KS + 16ch + lane]
#pragma unroll
    for (int m = 0; m < RC; m++) {
      auto v = __spirv_SubgroupBlockReadINTEL<cute::intel::vector_t<uint16_t, NCH>>(
          (const __attribute__((opencl_global)) uint16_t*)(xu + (size_t)m * K + t * KS));
#pragma unroll
      for (int ch = 0; ch < NCH; ch++) At[ch][0][m] = v[ch];  // Avec elements are raw 16-bit (as sg_read_u16)
    }
#endif
#endif  // ALOAD
#endif

#pragma unroll RBUNROLL
    for (int rb = 0; rb < RB; rb++) {
      Blk& cbr = ring[rb % NRING];
#if REFG >= 0  // snapshot (SSA, free), so the ring slot can be refilled mid-block
      Blk cb = cbr;
#else
      Blk& cb = cbr;
#endif
#if NRING == 3  // refill BEFORE compute into the free slot (IGC otherwise sinks it into the next block)
      if (rb + 2 < RB) load_blk(ring[(rb + 2) % 3], qs, dptr, t, rowb + RBOFF(rb + 2), lane);
#endif
      Dvec acc[MT];
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int m = 0; m < RC; m++) acc[mt][m] = 0.f;
#if FMALAG
      float dbb[2];
      Dvec cgb[2][MT];
#endif
#if MBV == 3
      GStage stg[2];
#endif
#if MBV == 4
      sycl::uint4 Gc[4];
#endif
#if MBV == 8  // whole block dequantized up front: all gathers, then all signs, then the DPASes
      Bvec Bblk[GPT][2];
      {
        U4 Ga[GPT][4];
#pragma unroll
        for (int g = 0; g < GPT; g++)
          grid_gather(cb.q[g / 4][2 * (g % 4)], rv, tb, Ga[g][0], Ga[g][1], Ga[g][2], Ga[g][3]);
#pragma unroll
        for (int g = 0; g < GPT; g++)
          sign_bfn(cb.q[g / 4][2 * (g % 4) + 1], rv, Ga[g][0], Ga[g][1], Ga[g][2], Ga[g][3], Bblk[g][0], Bblk[g][1]);
      }
#endif
#if MBV == 7  // gathers GPD groups ahead (within the block)
#ifndef GPD
#define GPD 1
#endif
      U4 Gp[GPD + 1][4];
#pragma unroll
      for (int g = 0; g < GPD && g < GPT; g++)
        grid_gather(cb.q[g / 4][2 * (g % 4)], rv, tb, Gp[g][0], Gp[g][1], Gp[g][2], Gp[g][3]);
#endif
#if ABL == 15  // timing only: weight loads (+ LATE1 block 1 request) and reduction, no compute
      if (rb == 0 && RB > 1 && LATE1) load_blk(ring[1], qs, dptr, t, rowb + RBOFF(1), lane);
#pragma unroll
      for (int i = 0; i < NQ; i++) acc[0][0] += __builtin_bit_cast(float, cb.q[i][rb & 7]) + (float)cb.d[0];
#else
#pragma unroll
      for (int g = 0; g < GPT; g++) {
        const uint32_t lo = cb.q[g / 4][2 * (g % 4)], hi = cb.q[g / 4][2 * (g % 4) + 1];
        if (rb == 0 && g == 0) TSTAMP(12, lo);
        if (rb == 1 && g == 0) TSTAMP(13, lo);
#if LATE1
        if (rb == 0 && g == LATEG) {
          if (RB > 1) load_blk(ring[1], qs, dptr, t, rowb + RBOFF(1), lane);
#if PFL2
          for (int i = 2; i < 2 + PFL2 && i < RB; i++) pf_blk(qs, t, rowb + RBOFF(i));
#endif
        }
#endif
#if REFG >= 0 && NRING == 2
        if (g == REFG && rb + 2 < RB) load_blk(cbr, qs, dptr, t, rowb + RBOFF(rb + 2), lane);
#endif
        const float db = (float)cb.d[(g * 32) / 256] * ((float)(hi >> 28) * 0.25f + 0.125f);
#if FMALAG  // DPAS results double-buffered by group parity: no cg -> cgp copy (that copy
            // waited on the DPAS result right after issue, i.e. an SBID stall per group)
        Dvec* cg = cgb[g & 1];
        dbb[g & 1] = db;
#else
        Dvec cg[MT];
#endif
#ifndef NOCHAIN  // 1: the 2 DPASes of a group into separate accumulators (no c0 -> c1 dependency)
#define NOCHAIN 0
#endif
#if NOCHAIN
        Dvec cg2[MT];
#endif
#if ABL == 10 || ABL == 11  // timing only: no dequant
        Bvec Bg[2];
#pragma unroll
        for (int i = 0; i < 8; i++) { Bg[0][i] = (i & 1) ? hi : lo; Bg[1][i] = (i & 1) ? lo : hi; }
#elif MBV == 3  // lookups of group g+1 issued before group g's XOR/DPAS
        if (g == 0) stage_gather(lo, hi, rv, tabl, stg[0]);
        if (g + 1 < GPT)
          stage_gather(cb.q[(g + 1) / 4][2 * ((g + 1) % 4)], cb.q[(g + 1) / 4][2 * ((g + 1) % 4) + 1], rv,
                       tabl, stg[(g + 1) & 1]);
        Bvec Bg[2];
        stage_xor(stg[g & 1], Bg);
#elif MBV == 8
        Bvec* Bg = Bblk[g];
#elif MBV == 7
        if (g + GPD < GPT)
          grid_gather(cb.q[(g + GPD) / 4][2 * ((g + GPD) % 4)], rv, tb, Gp[(g + GPD) % (GPD + 1)][0],
                      Gp[(g + GPD) % (GPD + 1)][1], Gp[(g + GPD) % (GPD + 1)][2], Gp[(g + GPD) % (GPD + 1)][3]);
        Bvec Bg[2];
        {
          U4* Gc = Gp[g % (GPD + 1)];
          sign_bfn(hi, rv, Gc[0], Gc[1], Gc[2], Gc[3], Bg[0], Bg[1]);
        }
#elif MBV == 2 || MBV == 6
        Bvec Bg[2];
#if MBV == 6  // bfn-fused (G ^ (S<<k & 0x80008000)) variant
        group_full_bfn(lo, hi, rv, tb, Bg[0], Bg[1]);
#else
        group_full(lo, hi, rv, tb, Bg[0], Bg[1]);
#endif
#elif MBV
        Bvec Bg[2];
        make_b_group(lo, hi, rv, tabl, Bg);
#endif
#pragma unroll
        for (int c = 0; c < 2; c++) {
#if MBV || ABL == 10 || ABL == 11
          Bvec B = Bg[c];
#else
          Bvec B = make_b(lo, hi, c, tab);
#endif
#if SCALEB  // group scale folded into B (packed fp16), DPAS accumulates straight into acc
          {
            using H16 = _Float16 __attribute__((ext_vector_type(16)));
            H16 bh = __builtin_bit_cast(H16, B);
            bh *= (_Float16)db;
            B = __builtin_bit_cast(Bvec, bh);
          }
#endif
          const int k0 = g * 32 + c * 16;
#pragma unroll
          for (int mt = 0; mt < MT; mt++) {
#if SCALEB
            Dpas::fma(acc[mt], AT(k0 / 16, mt), B, acc[mt]);
#elif ABL == 12  // timing only: no DPAS
#pragma unroll
            for (int m = 0; m < RC; m++)
              cg[mt][m] = (c ? cg[mt][m] : 0.f) + __builtin_bit_cast(float, B[m & 7] ^ (uint32_t)AT(k0 / 16, mt)[m]);
#else
#if NOCHAIN
            if (c == 0) Dpas::fma<true>(cg[mt], AT(k0 / 16, mt), B, cg[mt]);
            else Dpas::fma<true>(cg2[mt], AT(k0 / 16, mt), B, cg2[mt]);
#else
            if (c == 0) Dpas::fma<true>(cg[mt], AT(k0 / 16, mt), B, cg[mt]);
            else Dpas::fma(cg[mt], AT(k0 / 16, mt), B, cg[mt]);
#endif
#endif
          }
        }
#if SCALEB
      }
#elif FMALAG  // scale-FMA of group g-1 after group g's DPASes (hides DPAS latency)
        if (g > 0) {
#pragma unroll
          for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int m = 0; m < RC; m++) acc[mt][m] += dbb[(g - 1) & 1] * cgb[(g - 1) & 1][mt][m];
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int m = 0; m < RC; m++) acc[mt][m] += dbb[(GPT - 1) & 1] * cgb[(GPT - 1) & 1][mt][m];
#endif
#if !SCALEB && !FMALAG
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
#if NOCHAIN
          for (int m = 0; m < RC; m++) acc[mt][m] += db * (cg[mt][m] + cg2[mt][m]);
#else
          for (int m = 0; m < RC; m++) acc[mt][m] += db * cg[mt][m];
#endif
      }
#endif
#endif  // ABL == 15
    TSTAMP(2 + rb, acc[0][0]);
#if PFL2
      if (rb + 2 + PFL2 < RB) pf_blk(qs, t, rowb + RBOFF(rb + 2 + PFL2));
#endif
#if NRING == 2
#if SGFENCE  // keep IGC from sinking the refill into the next block's DPAS stream
      sycl::group_barrier(sg);
#endif
      if (REFG < 0 && rb + 2 < RB) load_blk(cbr, qs, dptr, t, rowb + RBOFF(rb + 2), lane);
#endif
#if REDAT
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int m = 0; m < RC; m++) {
          sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                           sycl::access::address_space::local_space>
              a(red[(rb * MM + mt * 8 + m) * 16 + lane]);
          a.fetch_add(acc[mt][m]);
        }
    }
    wg_barrier_local();
    for (int j = t; j < RB * MM; j += KT) {
      const int rb = j / MM, m = j % MM;
      y[(size_t)m * N + rowb + RBOFF(rb) + lane] = fp16(red[j * 16 + lane]);
    }
#elif REDALL
#if RALL8
      if (rb == RB - 1) wg_barrier_local();  // everyone is done with the table
#endif
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int m = 0; m < RC; m++)
          red[((rb * KT + t) * MM + mt * 8 + m) * 16 + lane] = acc[mt][m];
#ifndef SYNCB  // 1: loose per-block WG sync (split barrier, one block of slack) -- keeps the
#define SYNCB 0  // sub-groups' weight requests together (same 16 KB chunk per block)
#endif
#if SYNCB
      if (rb > 0) cute::barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);
      if (rb < RB - 1) cute::barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);
#endif
    }
    TSTAMP(10, lane);
    wg_barrier_local();
#ifndef RED4  // 1: final reduction spread over all KT sub-groups (item x row-quarter), cross-lane sum
#define RED4 0
#endif
#if RED4
    {
      constexpr int ITEMS = RB * MM, TPI = KT / ITEMS, RPT = 16 / TPI, PPL = KT / TPI;
      static_assert(KT % ITEMS == 0 && 16 % TPI == 0, "RED4 split");
      const int j = t / TPI, rq = t % TPI;          // item (rb, m), row group
      const int rb = j / MM, m = j % MM;
      const int q = lane / RPT, row = rq * RPT + lane % RPT;  // partial phase, row
      float tot = 0;
#pragma unroll
      for (int k = 0; k < (ABL == 16 ? 1 : PPL); k++) tot += red[((rb * KT + k * TPI + q) * MM + m) * 16 + row];
#pragma unroll
      for (int o = RPT; o < 16; o <<= 1) tot += sycl::permute_group_by_xor(sg, tot, o);
      if (q == 0) y[(size_t)m * N + rowb + RBOFF(rb) + row] = fp16(tot);
    }
    if (false)
#endif
    for (int j = t; j < RB * MM; j += KT) {
      const int rb = j / MM, m = j % MM;
      float tot = 0;
#pragma unroll
      for (int i = 0; i < (ABL == 16 || NORED ? 1 : KT); i++)
#if REDBL  // uniform-address block load (no per-lane address math, one transposed message)
        tot += __builtin_bit_cast(float, slm_ld16(cute::cast_smem_ptr_to_uint(red) + ((rb * KT + i) * MM + m) * 64));
#else
        tot += red[((rb * KT + i) * MM + m) * 16 + lane];
#endif
      y[(size_t)m * N + rowb + RBOFF(rb) + lane] = fp16(tot);
    }
#if TSCI
    TSTAMP(11, lane);
    if (lane == 0)
      for (int k = 0; k < 16; k++) tsb[(it.get_group(0) * KT + t) * 16 + k] = tsv[k];
#endif
#else
      // split barrier, reduction of block rb-1 deferred past block rb's compute (see the ESIMD
      // version): wait(rb-1) .. reduce(rb-1) .. store(rb) .. arrive(rb)
#if ABL == 10 || ABL == 11
      if (ABL == 11 || ABL == 10 && false) {}
#endif
#if ABL == 11 || ABL == 14  // timing only: no K reduction / barriers
      if (t < MM) y[(size_t)t * N + rowb + RBOFF(rb) + lane] = fp16(acc[t / 8][t % RC]);
      continue;
#endif
      auto reduce_blk = [&](int b) {
        LF* sl = red + (b & 1) * (KT + 1) * MM * 16;
#if RROT  // reducer sub-groups rotate with the block (t0 = b*MM mod KT): spreads the tail work
        const int mr = (t - (b * MM) % KT + KT) % KT;
        for (int m = mr; m < MM; m += KT) {
#else
        for (int m = t; m < MM; m += KT) {
#endif
          float tot = 0;
#if RTL  // [m][i][16] layout: the KT partials of row m are contiguous -> KT/8 block reads
#if RTL == 5  // [m][i][16] layout, KT/4 uniform-address 64-dword transposed loads per row
          {
            const uint32_t base = cute::cast_smem_ptr_to_uint(sl) + m * KT * 64;
#pragma unroll
            for (int i = 0; i < KT; i += 4) {
              V4u v;
              slm_ld64(base + i * 64, v);
#pragma unroll
              for (int r = 0; r < 4; r++) tot += __builtin_bit_cast(float, v[r]);
            }
          }
#elif RTL == 4  // [m][lane][KT+1 pad]: each lane's KT partials contiguous -> KT/8 vector loads
          {
            const uint32_t base = cute::cast_smem_ptr_to_uint(sl) + ((m * 16 + lane) * (KT + 1)) * 4;
#pragma unroll
            for (int i = 0; i < KT; i += 4) {
              auto v = slm_load4(base + i * 4);
#pragma unroll
              for (int e = 0; e < 4; e++) tot += __builtin_bit_cast(float, v[e]);
            }
          }
#elif RTL == 2  // layout check: same layout, per-lane loads
#pragma unroll
          for (int i = 0; i < KT; i++) tot += sl[(m * KT + i) * 16 + lane];
#else
#pragma unroll
          for (int i = 0; i < KT; i += 8) {
            auto v = __spirv_SubgroupBlockReadINTEL<cute::intel::vector_t<uint32_t, 8>>(
                (const __attribute__((opencl_local)) uint32_t*)(sl + (m * KT + i) * 16));
#pragma unroll
            for (int e = 0; e < 8; e++) tot += __builtin_bit_cast(float, v[e]);
          }
#endif
#elif REDBL
#pragma unroll
          for (int i = 0; i < KT; i++)
            tot += __builtin_bit_cast(float, slm_ld16(cute::cast_smem_ptr_to_uint(sl) + (i * MM + m) * 64));
#else
#pragma unroll
          for (int i = 0; i < KT; i++) tot += sl[(i * MM + m) * 16 + lane];
#endif
#if RTL == 3  // debug: block-read sum vs per-lane sum
          {
            float t2 = 0;
            for (int i = 0; i < KT; i++) t2 += sl[(m * KT + i) * 16 + lane];
            if (rowb == 0 && b == 0 && m == 0) {
              dbg[lane] = tot; dbg[16 + lane] = t2;
              auto v = __spirv_SubgroupBlockReadINTEL<cute::intel::vector_t<uint32_t, 8>>(
                  (const __attribute__((opencl_local)) uint32_t*)(sl));
              for (int e = 0; e < 8; e++) dbg[32 + e * 16 + lane] = __builtin_bit_cast(float, v[e]);
              for (int e = 0; e < 8; e++) dbg[160 + e * 16 + lane] = sl[e * 16 + lane];
            }
            tot = t2;
          }
#endif
          y[(size_t)m * N + rowb + RBOFF(b) + lane] = fp16(tot);
        }
      };
#if RED2
      // two-stage K reduction riding the same split-barrier rhythm: stage A (all KT threads,
      // 8 partials each) for block rb-1, stage B (MM threads, KT/8 values each) for rb-2
      constexpr int QP = KT / 8;
      LF* scr = red + 2 * (KT + 1) * MM * 16;
      auto stageA = [&](int b) {
        LF* sl = red + (b & 1) * (KT + 1) * MM * 16;
        for (int j = t; j < MM * QP; j += KT) {
          const int m = j % MM, qq = j / MM;
          float sum = 0;
#pragma unroll
          for (int i = 0; i < 8; i++) sum += sl[((qq * 8 + i) * MM + m) * 16 + lane];
          scr[(((b & 1) * QP + qq) * MM + m) * 16 + lane] = sum;
        }
      };
      auto stageB = [&](int b) {
        for (int m = t; m < MM; m += KT) {
          float sum = 0;
#pragma unroll
          for (int qq = 0; qq < QP; qq++) sum += scr[(((b & 1) * QP + qq) * MM + m) * 16 + lane];
          y[(size_t)m * N + rowb + RBOFF(b) + lane] = fp16(sum);
        }
      };
      if (rb > 0) {
        cute::barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);
        if (rb > 1) stageB(rb - 2);
        stageA(rb - 1);
      }
#else
      if (rb > 0) {
        cute::barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);
#if RTL == 1  // block reads are not ordered by the split-barrier wait on their own
        sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::work_group);
#endif
        reduce_blk(rb - 1);
      }
#endif
      LF* slot = red + (rb & 1) * (KT + 1) * MM * 16;
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
#if MM >= 8 && SBW  // one 512 B block write per accumulator tile (rows m are contiguous 64 B lines)
        sg_write_slm8(slot + (t * MM + mt * 8) * 16, acc[mt]);
#else
#pragma unroll
        for (int m = 0; m < RC; m++)
#if RTL == 5
          slm_st16(cute::cast_smem_ptr_to_uint(slot) + ((mt * 8 + m) * KT + t) * 64,
                   __builtin_bit_cast(uint32_t, (float)acc[mt][m]));
#elif RTL == 4
          slot[((mt * 8 + m) * 16 + lane) * (KT + 1) + t] = acc[mt][m];
#elif RTL  // written as uint32 so the uint32 block reads of the reduction alias it (TBAA)
          reinterpret_cast<__attribute__((opencl_local)) uint32_t*>(slot)[((mt * 8 + m) * KT + t) * 16 + lane] =
              __builtin_bit_cast(uint32_t, (float)acc[mt][m]);
#else
          slot[(t * MM + mt * 8 + m) * 16 + lane] = acc[mt][m];
#endif
#endif
      }
      cute::barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);
      if (rb == RB - 1) {
        cute::barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);
#if RED2
        if (rb > 0) stageB(rb - 1);
        stageA(rb);
        cute::barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);
        cute::barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);
        stageB(rb);
#else
#if RTL == 1
        sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::work_group);
#endif
        reduce_blk(rb);
#endif
      }
    }
#endif
#endif
  }
};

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
  std::vector<fp16> tabh(TABW * 2);
  for (int i = 0; i < 256; i++)
    for (int j = 0; j < 8; j++) tabh[i * 8 + j] = fp16((float)((iq2xxs_grid[i] >> (8 * j)) & 255));
  if (MBV == 5)  // fp16 sign-bit masks per 7-bit sign index (8th sign = even parity)
    for (int s7 = 0; s7 < 128; s7++) {
      uint8_t sb = ksign(s7);
      for (int j = 0; j < 8; j++)
        reinterpret_cast<uint16_t*>(tabh.data())[2048 + s7 * 8 + j] = ((sb >> j) & 1) ? 0x8000 : 0;
    }
  uint32_t* tab = malloc_device<uint32_t>(TABW, q);
  q.memcpy(x, xh.data(), xh.size() * 2);
  q.memcpy(tab, tabh.data(), TABW * 4).wait();

  float* dbgp = malloc_shared<float>(512, q);
  const int NTHR = N / (16 * RB) * KT;
  uint32_t* tsbp = malloc_shared<uint32_t>(NTHR * 16, q);
  auto launch = [&](int c) {
    return q.submit([&](handler& h) {
      local_accessor<uint32_t, 1> slm(TABW + REDW, h);
      h.parallel_for(nd_range<1>(N / (16 * RB) * KT * 16, KT * 16),
                     IQ2Kernel{dv.qs[c], dv.d[c], tab, x, y, slm, dbgp, tsbp});
    });
  };
  launch(0).wait();
  std::vector<fp16> yh((size_t)MM * N);
  q.memcpy(yh.data(), y, yh.size() * 2).wait();
  std::vector<double> ref;
  ref_gemm(w, xh, MM, ref);
  check(yh, ref, "sycltla_v1");
  if (getenv("DBG")) {
    printf("blk sum: "); for (int i = 0; i < 4; i++) printf("%.4f ", dbgp[i]);
    printf("\nlane sum: "); for (int i = 0; i < 4; i++) printf("%.4f ", dbgp[16 + i]);
    printf("\nblk rows e0..3 lane0: "); for (int e = 0; e < 4; e++) printf("%.4f ", dbgp[32 + e * 16]);
    printf("\nlane rows e0..3 lane0: "); for (int e = 0; e < 4; e++) printf("%.4f ", dbgp[160 + e * 16]);
    printf("\n");
  }
  report("sycltla_v1", w, MM, time_kernel(q, copies, launch));
  if (TSCI) tsc_report(tsbp, NTHR, RB);
  return 0;
}
