// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// dGPU (B70) XMX m-row Q8_0 GEMV for the speculative-verify rows (q4m-dec-E, 12-22): the verify FA projections
// (Q+gate, fused K/V, o_proj; bf16 input) and the verify LM head (f32 input, fused per-row argmax), m = 1..8 rows in ONE
// launch over the weight. New symbols; the callers keep the decode-order / aosparity kernels as the fallback and A/B base
// (engine switches LAIATH_Q4M_VERIFY_PROJ_DPAS / LAIATH_Q4M_VERIFY_HEAD_DPAS).
//
// DPAS orientation (KO dpas-operand-patterns "weights as B at tiny M"; same operand scheme as
// dgpu_esimd_qwen4moe_hc_mix_mrow_dpas.cpp): B = 16 weight rows x 16 k from a transposed 2D load ([8 dw][32 rows] = one
// Q8_0 block of 32 rows), the int8 q values enter as their exact bf16 values (no shuffle: VNNI pairs are (byte 0, byte 2)
// / (byte 1, byte 3) of each dword, so A takes the k order x0 x2 x1 x3 in every group of 4); A = the token rows, repeat
// count fixed at 8 for every m (rows m..7 read as zero: 2D-load surface height = m, out-of-bounds rows are zero);
// C = [8 tokens][16 weight rows] f32.
//
// NUMERICS (verify-row contract, docs/features/model-forward-contract.md 5.6: row r independent of m, of its position
// and of the other rows; run-to-run deterministic; tolerance, not bit-equality, vs the m = 1 kernel):
//   per Q8_0 block b: c_b = DPAS chain over the block's two 16-k steps (and the XP input parts, in a fixed order) from
//   zero, then acc = acc + c_b * d_b (fp16 scale of the weight row, applied to the f32 block result: s * sum(q * x)
//   instead of sum((q * s) * x)); blocks in increasing order inside a thread's k range; KS k ranges summed in SLM in
//   increasing order. Every (token, weight row) value is one DPAS lane chain + per-lane XVE ops: nothing depends on m or
//   on another token's data (an out-of-range token is a zero A row, which only feeds its own C row).
//   bf16 input (XP = 1): x exact. f32 input (XP = 3, LM head): x = hi + mid + lo, three bf16 parts (RNE of x, of
//   x - hi, of x - hi - mid; ~27 bits of x kept, no precision loss vs f32), each product exact in the DPAS.
//   No activation quantization, no weight format change (the Q8_0 SOA planes are read as stored).
// ARGMAX (LM head): per thread, per token: max over its NR rows (NaN never taken; ties -> lowest row; no value > -inf ->
//   (-inf, row 0)), then the 2-stage finalize with the total order (v greater, or equal and index lower) of
//   dgpu_esimd_qwen4moe_lm_head_rows.cpp: the result is the lowest index of the maximum logit of this kernel.
//
// Layouts: sc fp16 [nrows][ncols / 32], va int8 [nrows][ncols] (weights.rs Q8_0 SOA), x [m][ncols] (bf16 or f32),
// outputs [m][nrows]. Requirements (else -5, nothing launched, caller falls back): nrows % NR == 0, ncols % (32 * KS * SB)
// == 0, va / x 64 B aligned, ncols * elem >= 64. -4 bad args, -1/-2/-3 SYCL / std / foreign exception.
// Split 12-22 (E2): the kernel templates live in dgpu_esimd_q8_0_dpas_rows.hpp; the LM head kernel (grf 256) is in the
// LGRF DLL (dgpu_esimd_q8_0_dpas_head_lgrf.cpp), reached by dlsym from laiath_qwen4moe_lm_head_rows_q8_0_dpas_dgpu.
#include "dgpu_esimd_q8_0_dpas_rows.hpp"
#include "ffi.h"
#if !defined(_WIN32)
#include <dlfcn.h>
#endif

extern sycl::queue& get_queue();

namespace q8dp {
// bf16-in projection schedule by shape (never by m)
template <int OM, int NSET>
static int proj(const uint16_t* const* sc, const int8_t* const* va, const uint16_t* x, void* const* out, float* out2,
                int nrows, int ncols, int m) {
  auto& q = get_queue();
  auto mk = [&](auto kk) {
    for (int s = 0; s < NSET; ++s) { kk.sc[s] = sc[s]; kk.va[s] = va[s]; kk.out[s] = out[s]; }
    kk.x = x; kk.out2 = out2; kk.pv = nullptr; kk.pi = nullptr;
    kk.nrows = nrows; kk.ncols = ncols; kk.m = m;
    return kk;
  };
  // rows per thread NR, KS k-split threads per work-group, SB blocks per scale gather, PF prefetch distance (blocks).
  // Chosen from (nrows, ncols) only, never from m (row bits must not depend on the verify width).
  auto go = [&](auto kk, int ks, auto grf_tag) {
    kk = mk(kk);
    using KT = decltype(kk);
    constexpr int nr = KT::kNR;
    if (nrows % nr != 0 || (ncols / 32) % (ks * KT::kSB) != 0 || (ncols / 32 / ks) % 2 != 0) return -5;
    kk.ngroups = nrows / nr;
    launch<decltype(grf_tag)::value>(q, kk, ks, NSET);
    return 0;
  };
  using G1 = std::integral_constant<int, 128>;
  using G2 = std::integral_constant<int, 256>;
  const int sv = sched_env();
  if (sv == 1) return go(Q8DpasK<32, 4, 1, 8, OM, NSET, 0>{}, 4, G1{});
  if (sv == 2) return go(Q8DpasK<32, 8, 1, 4, OM, NSET, 0>{}, 8, G1{});
  if (sv == 3) return go(Q8DpasK<32, 8, 1, 4, OM, NSET, 4>{}, 8, G1{});
  if (sv == 4) return go(Q8DpasK<32, 16, 1, 2, OM, NSET, 0>{}, 16, G1{});
  if (sv == 5) return go(Q8DpasK<32, 4, 1, 8, OM, NSET, 4>{}, 4, G1{});
  if (sv == 6) return go(Q8DpasK<32, 16, 1, 4, OM, NSET, 0>{}, 16, G1{});
  if (sv == 7) return go(Q8DpasK<64, 8, 1, 4, OM, NSET, 0>{}, 8, G2{});
  if (sv == 8) return go(Q8DpasK<64, 16, 1, 4, OM, NSET, 0>{}, 16, G2{});
  if (sv == 9) return go(Q8DpasK<64, 4, 1, 8, OM, NSET, 0>{}, 4, G2{});
  if (sv == 10) return go(Q8DpasK<64, 16, 1, 2, OM, NSET, 0>{}, 16, G2{});
  if (sv == 21) return go(Q8DpasK<32, 4, 1, 8, OM, NSET, 0, 0>{}, 4, G1{});
  if (sv == 22) return go(Q8DpasK<32, 8, 1, 4, OM, NSET, 0, 0>{}, 8, G1{});
  if (sv == 23) return go(Q8DpasK<32, 16, 1, 2, OM, NSET, 0, 0>{}, 16, G1{});
  if (sv == 24) return go(Q8DpasK<32, 16, 1, 4, OM, NSET, 0, 0>{}, 16, G1{});
  if (sv == 25) return go(Q8DpasK<32, 2, 1, 8, OM, NSET, 0, 0>{}, 2, G1{});
  // shipped (59 GPU1 ULT sweep 12-22, m = 5): Q+gate 8192 x 2048 v1 KS 4; K/V 2 x 512 x 2048 v1 KS 16; o 2048 x 4096 v1 KS 8
  if (ncols == 2048 && nrows >= 4096) return go(Q8DpasK<32, 4, 1, 8, OM, NSET, 0, 0>{}, 4, G1{});   // Q+gate
  if (ncols == 2048) return go(Q8DpasK<32, 16, 1, 4, OM, NSET, 0, 0>{}, 16, G1{});                   // K/V
  if (ncols == 4096) return go(Q8DpasK<32, 8, 1, 4, OM, NSET, 0, 0>{}, 8, G1{});                     // o_proj
  return -5;
}

}  // namespace q8dp

#define Q8DP_TRY(tag, ...)                                                          \
  try {                                                                             \
    __VA_ARGS__                                                                     \
  } catch (const sycl::exception& e) {                                              \
    std::fprintf(stderr, "[LAIATH] %s error: %s\n", tag, e.what());                 \
    return -1;                                                                      \
  } catch (const std::exception& e) {                                               \
    std::fprintf(stderr, "[LAIATH] %s error: %s\n", tag, e.what());                 \
    return -2;                                                                      \
  } catch (...) {                                                                   \
    std::fprintf(stderr, "[LAIATH] %s unknown foreign exception\n", tag);           \
    return -3;                                                                      \
  }

// bf16 x [m, ncols] -> f32 out [m, nrows].
extern "C" LAIATH_API int laiath_q8_0_dpas_rows_bf16in_dgpu(const void* sc, const void* va, const uint16_t* x,
                                                            float* out, int nrows, int ncols, int m) {
  using namespace q8dp;
  if (!sc || !va || !x || !out || m < 1 || m > MT || nrows <= 0 || ncols <= 0) return -4;
  if (!al64(va) || !al64(x)) return -5;
  const uint16_t* s[1] = {(const uint16_t*)sc};
  const int8_t* v[1] = {(const int8_t*)va};
  void* o[1] = {out};
  Q8DP_TRY("q8_0_dpas_rows_bf16in", return proj<OUT_F32, 1>(s, v, x, o, nullptr, nrows, ncols, m);)
}

// bf16 x -> bf16 out [m, nrows] + the same values widened to f32 in out_f32 (the K-M20 dual output).
extern "C" LAIATH_API int laiath_q8_0_dpas_rows_bf16io_f32_dgpu(const void* sc, const void* va, const uint16_t* x,
                                                                uint16_t* out, float* out_f32, int nrows, int ncols,
                                                                int m) {
  using namespace q8dp;
  if (!sc || !va || !x || !out || !out_f32 || m < 1 || m > MT || nrows <= 0 || ncols <= 0) return -4;
  if (!al64(va) || !al64(x)) return -5;
  const uint16_t* s[1] = {(const uint16_t*)sc};
  const int8_t* v[1] = {(const int8_t*)va};
  void* o[1] = {out};
  Q8DP_TRY("q8_0_dpas_rows_bf16io_f32", return proj<OUT_BF16_F32, 1>(s, v, x, o, out_f32, nrows, ncols, m);)
}

// fused K / V: same x, two Q8_0 weights of nrows rows each, f32 outputs.
extern "C" LAIATH_API int laiath_q8_0_dpas_rows_bf16in_kv_dgpu(const void* ksc, const void* kva, const void* vsc,
                                                               const void* vva, const uint16_t* x, float* k_out,
                                                               float* v_out, int nrows, int ncols, int m) {
  using namespace q8dp;
  if (!ksc || !kva || !vsc || !vva || !x || !k_out || !v_out || m < 1 || m > MT || nrows <= 0 || ncols <= 0) return -4;
  if (!al64(kva) || !al64(vva) || !al64(x)) return -5;
  const uint16_t* s[2] = {(const uint16_t*)ksc, (const uint16_t*)vsc};
  const int8_t* v[2] = {(const int8_t*)kva, (const int8_t*)vva};
  void* o[2] = {k_out, v_out};
  Q8DP_TRY("q8_0_dpas_rows_bf16in_kv", return proj<OUT_F32, 2>(s, v, x, o, nullptr, nrows, ncols, m);)
}

// LM head: f32 x [m, ncols] (m = 1..8) -> argmax [m] (+ logits [m, nrows] when non-null). The kernel runs in the LGRF
// DLL (laiath_qwen4moe_lm_head_rows_q8_0_dpas_lgrf, same queue): absent -> -5, the caller falls back.
typedef int (*Q8dpHeadFn)(const uint16_t*, const int8_t*, const float*, float*, int32_t*, int, int, int);
extern "C" LAIATH_API int laiath_qwen4moe_lm_head_rows_q8_0_dpas_dgpu(const uint16_t* sc, const int8_t* va,
                                                                      const float* x, float* logits, int32_t* argmax,
                                                                      int nrows, int ncols, int m) {
#if defined(_WIN32)
  (void)sc; (void)va; (void)x; (void)logits; (void)argmax; (void)nrows; (void)ncols; (void)m;
  return -5;
#else
  static const Q8dpHeadFn f = (Q8dpHeadFn)dlsym(RTLD_DEFAULT, "laiath_qwen4moe_lm_head_rows_q8_0_dpas_lgrf");
  if (!f) return -5;
  return f(sc, va, x, logits, argmax, nrows, ncols, m);
#endif
}
