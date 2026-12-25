// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// kv-gemm on DPAS with sycl-tla Xe atoms: O[bh] (HD x HD) = K[bh]^T @ V[bh], fp16 in, fp32 accumulate, fp16 out.
//   A = K^T tile [8 d][16 tokens]: a transposed d32 2D load of 16 tokens x 8 dwords (XE_2D_U32x16x8_LD_T) gives
//       lane = token and 16 d per lane = two A tiles (d 0..7 / 8..15), no shuffle;
//   B = V tile [16 tokens][16 d] VNNI (XE_2D_U16x16x32_LD_V, 2 tiles per message);
//   WG = 8 sub-groups = one (bh, token range of KO_T); sub-group (rq, cq) owns O rows rq*32 .. +32, cols cq*64 .. +64
//       (4 x 4 DPAS tiles); loads 2 steps (of 16 tokens) ahead in a 4-slot ring.
//   Split-K over token ranges: fp32 partials [split][bh][HD*HD] + a reduce kernel (fp16 out); nsplit = 1 writes O
//   directly from the main kernel.
// Bytes / flops as the template harness. Build: see qk_gqa_v3_tla_bench.cpp (sycl-tla include + SPIR-V exts).
#include "bench_common.hpp"
#include <cute/tensor.hpp>
#ifdef printf
#undef printf
#endif
#ifndef KO_T
#define KO_T 0  // tokens per work-group (split-K granularity); 0 = clamp(kv_len / 2, 2048, 8192) (measured best)
#endif
using bench::h2f;
using sycl::half;
static const char* SKILL = "intel-esimd-kv-gemm-tla";
constexpr int NH = 32, HD = 128;

namespace kvt {
using F8 = float __attribute__((ext_vector_type(8)));
using S8 = short __attribute__((ext_vector_type(8)));
using I8 = int __attribute__((ext_vector_type(8)));
using I16 = int __attribute__((ext_vector_type(16)));
inline F8 dpas(F8 acc, S8 a, I8 b) {
  using A = cute::XE_8x16x16_F32F16F16F32_TT;
  using DR = std::remove_extent_t<typename A::DRegisters>;
  DR d, c = sycl::bit_cast<DR>(acc);
  A::fma(d, sycl::bit_cast<std::remove_extent_t<typename A::ARegisters>>(a),
         sycl::bit_cast<std::remove_extent_t<typename A::BRegisters>>(b), c);
  return sycl::bit_cast<F8>(d);
}
}  // namespace kvt

static float* g_part = nullptr;
static size_t g_part_n = 0;

template <int NH_, int HD_>
std::pair<sycl::event, sycl::event> kv_gemm_tla(sycl::queue& q, const half* K, const half* V, half* O, int bsz, int kv_len) {
  using namespace kvt;
  static_assert(HD_ == 128, "HD 128");
  const int nbh = bsz * NH_;
  const int T = KO_T ? KO_T : std::min(8192, std::max(2048, (kv_len / 2 + 127) / 128 * 128));
  const int nsplit = (kv_len + T - 1) / T;
  const size_t need = (size_t)nsplit * nbh * HD_ * HD_;
  if (nsplit > 1 && need > g_part_n) { if (g_part) sycl::free(g_part, q); g_part = sycl::malloc_device<float>(need, q); g_part_n = need; }
  float* P = g_part;
  sycl::event e0 = q.parallel_for(sycl::nd_range<1>((size_t)nbh * nsplit * 8 * 16, 8 * 16),
                                  [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const int lane = (int)it.get_sub_group().get_local_linear_id();
    const int sgid = (int)it.get_sub_group().get_group_linear_id();
    const int rq = sgid >> 1, cq = sgid & 1;
    const int wg = (int)it.get_group(0);
    const int bh = wg / nsplit, sp = wg - bh * nsplit;
    const half* Kb = K + (size_t)bh * kv_len * HD_;
    const half* Vb = V + (size_t)bh * kv_len * HD_;
    const int t0 = sp * T;
    const int t1 = t0 + T < kv_len ? t0 + T : kv_len;
    F8 acc[4][4];
#pragma unroll
    for (int rb = 0; rb < 4; rb++)
#pragma unroll
      for (int nt = 0; nt < 4; nt++) acc[rb][nt] = 0.f;
    I8 kb[4][2];   // 4-slot ring: 8 steps per outer iteration keep the slot phase (8 % 4 == 0)
    I16 vb[4][2];
    auto ld = [&](int slot_unused, I8 (&k2)[2], I16 (&v2)[2], int t) {
#pragma unroll
      for (int h = 0; h < 2; h++)
        cute::XE_2D_U32x16x8_LD_T::copy(Kb, HD_ * 2, kv_len, HD_ * 2, cute::intel::coord_t{rq * 16 + h * 8, t},
                                        reinterpret_cast<uint32_t*>(&k2[h]));
#pragma unroll
      for (int h = 0; h < 2; h++)
        cute::XE_2D_U16x16x32_LD_V::copy(Vb, HD_ * 2, kv_len, HD_ * 2, cute::intel::coord_t{cq * 64 + h * 32, t},
                                         reinterpret_cast<uint16_t*>(&v2[h]));
    };
    ld(0, kb[0], vb[0], t0);
    ld(1, kb[1], vb[1], t0 + 16);
    for (int tb = t0; tb < t1; tb += 128) {   // 8 steps of 16 tokens, ring indices compile-time
#pragma unroll
      for (int st = 0; st < 8; st++) {
        const int t = tb + st * 16;
        ld(0, kb[(st + 2) % 4], vb[(st + 2) % 4], t + 32);   // rows past kv_len read 0 (bounds-checked 2D load)
        if (t < t1) {
          S8 a[4];
#pragma unroll
          for (int h = 0; h < 2; h++) {
            a[2 * h] = sycl::bit_cast<S8>(kb[st % 4][h].lo);
            a[2 * h + 1] = sycl::bit_cast<S8>(kb[st % 4][h].hi);
          }
#pragma unroll
          for (int nt = 0; nt < 4; nt++) {
            const I8 bt = (nt & 1) ? vb[st % 4][nt >> 1].hi : vb[st % 4][nt >> 1].lo;
#pragma unroll
            for (int rb = 0; rb < 4; rb++) acc[rb][nt] = dpas(acc[rb][nt], a[rb], bt);
          }
        }
      }
    }
    // tile (rb, nt): rows rq*32 + rb*8 + c, col cq*64 + nt*16 + lane
#pragma unroll
    for (int rb = 0; rb < 4; rb++)
#pragma unroll
      for (int nt = 0; nt < 4; nt++)
#pragma unroll
        for (int c = 0; c < 8; c++) {
          const int e = (rq * 32 + rb * 8 + c) * HD_ + cq * 64 + nt * 16 + lane;
          if (nsplit == 1) O[(size_t)bh * HD_ * HD_ + e] = (half)acc[rb][nt][c];
          else P[((size_t)sp * nbh + bh) * HD_ * HD_ + e] = acc[rb][nt][c];
        }
  });
  if (nsplit == 1) return {e0, e0};
  const size_t nout = (size_t)nbh * HD_ * HD_;
  sycl::event e1 = q.parallel_for(sycl::nd_range<1>(nout / 4, 256), [=](sycl::nd_item<1> it) {
    const size_t i = it.get_global_id(0) * 4;
    sycl::float4 s = *reinterpret_cast<const sycl::float4*>(P + i);
    for (int k = 1; k < nsplit; k++) s += *reinterpret_cast<const sycl::float4*>(P + (size_t)k * nout + i);
    sycl::vec<half, 4> h4 = s.convert<half>();
    *reinterpret_cast<sycl::vec<half, 4>*>(O + i) = h4;
  });
  return {e0, e1};
}
static void check(sycl::queue& q, int bsz, int kv_len) {
    size_t nkv = (size_t)bsz * NH * kv_len * HD, no = (size_t)bsz * NH * HD * HD;
    std::vector<half> hK(nkv), hV(nkv), hO(no);
    bench::fill_uniform(hK, -0.5f, 0.5f, 1);
    bench::fill_uniform(hV, -0.5f, 0.5f, 2);
    half *K = sycl::malloc_device<half>(nkv, q), *V = sycl::malloc_device<half>(nkv, q),
         *O = sycl::malloc_device<half>(no, q);
    q.memcpy(K, hK.data(), nkv * 2); q.memcpy(V, hV.data(), nkv * 2); q.wait();
    { auto ev = kv_gemm_tla<NH, HD>(q, K, V, O, bsz, kv_len); ev.second.wait(); }
    q.memcpy(hO.data(), O, no * 2).wait();
    double max_err = 0; bool ok = true;
    std::vector<float> ref(HD * HD);
    for (int bh = 0; bh < bsz * NH; bh++) {
        std::fill(ref.begin(), ref.end(), 0.f);
        const half* k = hK.data() + (size_t)bh * kv_len * HD;
        const half* v = hV.data() + (size_t)bh * kv_len * HD;
        for (int t = 0; t < kv_len; t++)
            for (int i = 0; i < HD; i++) {
                float ki = h2f(k[(size_t)t * HD + i]);
                for (int j = 0; j < HD; j++) ref[i * HD + j] += ki * h2f(v[(size_t)t * HD + j]);
            }
        for (int e = 0; e < HD * HD; e++) {
            double err = std::fabs(h2f(hO[(size_t)bh * HD * HD + e]) - ref[e]);
            max_err = std::max(max_err, err);
            if (!(err <= 0.02 + 0.005 * std::fabs(ref[e]))) ok = false;  // fp32 accumulate, fp16 out
        }
    }
    char what[64]; std::snprintf(what, sizeof what, "b%d_h%d_kv%d_d%d", bsz, NH, kv_len, HD);
    bench::print_check(SKILL, what, ok, max_err);
    sycl::free(K, q); sycl::free(V, q); sycl::free(O, q);
}

static void perf(sycl::queue& q, int bsz, int kv_len) {
    size_t nkv = (size_t)bsz * NH * kv_len * HD, no = (size_t)bsz * NH * HD * HD;
    double bytes = 2.0 * nkv * 2 + (double)no * 2;
    double flops = 2.0 * bsz * NH * (double)kv_len * HD * HD;
    int nc = bench::num_copies((size_t)bytes);
    std::vector<half> hK(nkv);
    bench::fill_uniform(hK, -0.5f, 0.5f, 3);
    auto K = bench::alloc_copies(q, nkv, nc, &hK);
    auto V = bench::alloc_copies(q, nkv, nc, &hK);
    auto O = bench::alloc_copies<half>(q, no, nc, nullptr);
    double us = bench::time_us(q, [&](int i) {
        int c = i % nc;
        return kv_gemm_tla<NH, HD>(q, K[c], V[c], O[c], bsz, kv_len);
    });
    char shape[96]; std::snprintf(shape, sizeof shape, "T%d_b%d_h%d_kv%d_d%d_copies%d", KO_T ? KO_T : std::min(8192, std::max(2048, (kv_len / 2 + 127) / 128 * 128)), bsz, NH, kv_len, HD, nc);
    bench::print_result(SKILL, shape, us, bytes, flops, /*flops_primary=*/false);
    bench::free_copies(q, K); bench::free_copies(q, V); bench::free_copies(q, O);
}

int main() {
    sycl::queue q = bench::make_queue();
    check(q, 1, 256);
    check(q, 2, 64);
    for (int kv : {4096, 8192, 16384, 32768}) perf(q, 1, kv);   // 16384 = SKILL.md config
    perf(q, 4, 8192);
    perf(q, 4, 32768);
    return 0;
}
