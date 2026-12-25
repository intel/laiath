// SPDX-License-Identifier: Apache-2.0
// Layout probe: routed-MoE weight reads of the Qwen3.5/3.6 monokernel (1-row path), old row-major
// layout (A: [E][N][K], K contiguous) vs Layout-B ([E][K][N], N contiguous), same work split as the
// kernel: 32 WGs x 32 SGs x 16 lanes, w13 [E][512][2048] fp8 + w2 [E][2048][256] fp8 per rank, 8
// experts per layer; one launch runs L layers (experts drawn from a pool much larger than the cache).
// Reports GB/s of weight bytes. M = activation rows (1 or 8): ALU / register cost of the dot products.
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <random>
#include <algorithm>

constexpr int NE = 256, INTER = 256, HID = 2048, N13 = 2 * INTER, TOPK = 8;
constexpr size_t W13_E = (size_t)N13 * HID, W2_E = (size_t)HID * INTER;

static inline float f8(uint8_t b) {  // e4m3 -> float via fp16 bits (cheap, like the kernels)
  uint16_t h = (uint16_t)((b & 0x80) << 8) | (uint16_t)((b & 0x7f) << 7);
  return (float)sycl::bit_cast<sycl::half>(h) * 256.f;
}

template <int M, bool LB>
struct K;

template <int M, bool LB>
double run(sycl::queue& q, const uint8_t* w13, const uint8_t* w2, const int* experts, const float* x, const float* y,
           float* out, int L, int iters) {
  sycl::range<1> g(32 * 512), l(512);
  auto launch = [&]() {
    return q.submit([&](sycl::handler& h) {
      sycl::local_accessor<float, 1> slm(32 * 64 * M, h);
      h.parallel_for<K<M, LB>>(sycl::nd_range<1>(g, l), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group();
        const int wg = it.get_group(0), s = sg.get_group_id()[0], lane = sg.get_local_id()[0];
        float acc_all = 0.f;
        for (int layer = 0; layer < L; ++layer) {
          const int* ex = experts + layer * TOPK;
          // ---- w13: WG = (slot j = wg/4, quarter q4): gate rows q4*64..+64 and up rows (+256)
          {
            const int j = wg >> 2, q4 = wg & 3, e = ex[j];
            const uint8_t* base = w13 + (size_t)e * W13_E;
            float acc[M] = {};
            if constexpr (!LB) {
              // A: SG s: gate (s<16) / up (s>=16), 4 rows, lane reads 8 x 16 B of a 2048-B row
              const int r0 = (s >> 4) * INTER + q4 * 64 + (s & 15) * 4;
#pragma unroll
              for (int b = 0; b < 4; ++b) {
                const sycl::uint4* p = (const sycl::uint4*)(base + (size_t)(r0 + b) * HID);
                float d[M] = {};
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                  sycl::uint4 v = p[c * 16 + lane];
                  const int k0 = (c * 16 + lane) * 16;
#pragma unroll
                  for (int w = 0; w < 4; ++w)
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                      float f = f8((v[w] >> (8 * t)) & 0xff);
#pragma unroll
                      for (int m = 0; m < M; ++m) d[m] += f * x[m * HID + k0 + w * 4 + t];
                    }
                }
#pragma unroll
                for (int m = 0; m < M; ++m) acc[m] += sycl::reduce_over_group(sg, d[m], sycl::plus<>());
              }
            } else {
              // B: per k-row the tile is two 64-B segments (gate cols q4*64, up cols 256+q4*64).
              // SG s takes k rows s*64..+64; lane -> (k-row lane/4 of a group of 4, 16 cols (lane&3)*16)
              const int kb = s * 64;
              float d[M][16] = {};
              for (int kk = 0; kk < 64; kk += 4) {
                const int k = kb + kk + (lane >> 2);
#pragma unroll
                for (int gu = 0; gu < 2; ++gu) {
                  const sycl::uint4 v =
                      *(const sycl::uint4*)(base + (size_t)k * N13 + gu * INTER + q4 * 64 + (lane & 3) * 16);
#pragma unroll
                  for (int w = 0; w < 4; ++w)
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                      float f = f8((v[w] >> (8 * t)) & 0xff);
#pragma unroll
                      for (int m = 0; m < M; ++m) d[m][(gu * 8 + w * 2 + t) & 15] += f * x[m * HID + k];
                    }
                }
              }
#pragma unroll
              for (int m = 0; m < M; ++m)
#pragma unroll
                for (int c = 0; c < 16; ++c) acc[m] += d[m][c];
            }
#pragma unroll
            for (int m = 0; m < M; ++m) acc_all += acc[m];
          }
          // ---- w2: WG wg covers outputs n in [wg*64, +64) of all 8 experts; SG s: slot s/4
          {
            const int jd = s >> 2, e = ex[jd];
            const uint8_t* base = w2 + (size_t)e * W2_E;
            float acc[M] = {};
            if constexpr (!LB) {
              // A: lane = output row n, reads its whole 256-B row (16 x 16 B)
              const int n = wg * 64 + (s & 3) * 16 + lane;
              const sycl::uint4* p = (const sycl::uint4*)(base + (size_t)n * INTER);
#pragma unroll
              for (int c = 0; c < 16; ++c) {
                sycl::uint4 v = p[c];
#pragma unroll
                for (int w = 0; w < 4; ++w)
#pragma unroll
                  for (int t = 0; t < 4; ++t) {
                    float f = f8((v[w] >> (8 * t)) & 0xff);
#pragma unroll
                    for (int m = 0; m < M; ++m) acc[m] += f * y[(m * TOPK + jd) * INTER + c * 16 + w * 4 + t];
                  }
              }
            } else {
              // B: the 64 outputs are one 64-B segment per k-row (stride 2048 B); the 4 SGs of a slot split
              // k in 4 x 64 rows; lane -> (k-row lane/4 of a group of 4, 16 cols)
              const int kb = (s & 3) * 64;
              float d[M][16] = {};
              for (int kk = 0; kk < 64; kk += 4) {
                const int k = kb + kk + (lane >> 2);
                const sycl::uint4 v = *(const sycl::uint4*)(base + (size_t)k * HID + wg * 64 + (lane & 3) * 16);
#pragma unroll
                for (int w = 0; w < 4; ++w)
#pragma unroll
                  for (int t = 0; t < 4; ++t) {
                    float f = f8((v[w] >> (8 * t)) & 0xff);
#pragma unroll
                    for (int m = 0; m < M; ++m) d[m][w * 4 + t] += f * y[(m * TOPK + jd) * INTER + k];
                  }
              }
#pragma unroll
              for (int m = 0; m < M; ++m)
#pragma unroll
                for (int c = 0; c < 16; ++c) acc[m] += d[m][c];
            }
#pragma unroll
            for (int m = 0; m < M; ++m) acc_all += acc[m];
          }
        }
        out[it.get_global_id(0)] = acc_all;
      });
    });
  };
  launch().wait();  // warm-up
  double best = 1e30, sum = 0;
  for (int i = 0; i < iters; ++i) {
    sycl::event ev = launch();
    ev.wait();
    double t = (ev.get_profiling_info<sycl::info::event_profiling::command_end>() -
                ev.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-9;
    best = std::min(best, t);
    sum += t;
  }
  const double bytes = (double)L * TOPK * (W13_E + W2_E);
  printf("%-8s M=%d  L=%d  best %8.1f us  mean %8.1f us  -> best %6.1f GB/s  (%.1f us per layer)\n", LB ? "LayoutB" : "LayoutA",
         M, L, best * 1e6, sum / iters * 1e6, bytes / best * 1e-9, best * 1e6 / L);
  return best;
}

int main() {
  sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::enable_profiling{}};
  printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  const int POOL = 4;  // 4 copies of 256 experts: 1.5 GiB of weights, far beyond the cache
  const int L = 40 * 4;
  uint8_t* w13 = sycl::malloc_device<uint8_t>(W13_E * NE * POOL, q);
  uint8_t* w2 = sycl::malloc_device<uint8_t>(W2_E * NE * POOL, q);
  {  // random bytes (a constant memset compresses and fakes the bandwidth); keep e4m3 finite
    std::vector<uint8_t> h(W13_E * NE * POOL);
    std::mt19937 r(7);
    for (auto& b : h) b = (uint8_t)(r() & 0x77);
    q.memcpy(w13, h.data(), h.size()).wait();
    q.memcpy(w2, h.data(), W2_E * NE * POOL).wait();
  }
  std::vector<int> ex(L * TOPK);
  std::mt19937 rng(1);
  for (int l = 0; l < L; ++l) {  // 8 distinct experts per layer, from pool copy l % POOL
    std::vector<int> p(NE);
    for (int i = 0; i < NE; ++i) p[i] = i;
    std::shuffle(p.begin(), p.end(), rng);
    for (int j = 0; j < TOPK; ++j) ex[l * TOPK + j] = (l % POOL) * NE + p[j];
  }
  int* dex = sycl::malloc_device<int>(ex.size(), q);
  q.memcpy(dex, ex.data(), ex.size() * sizeof(int));
  std::vector<float> hx(8 * HID, 0.01f), hy(8 * TOPK * INTER, 0.01f);
  float* x = sycl::malloc_device<float>(hx.size(), q);
  float* y = sycl::malloc_device<float>(hy.size(), q);
  float* out = sycl::malloc_device<float>(32 * 512, q);
  q.memcpy(x, hx.data(), hx.size() * 4);
  q.memcpy(y, hy.data(), hy.size() * 4).wait();
  for (int rep = 0; rep < 2; ++rep) {  // interleaved, twice (clock drift)
    run<1, false>(q, w13, w2, dex, x, y, out, L, 20);
    run<1, true>(q, w13, w2, dex, x, y, out, L, 20);
    run<8, false>(q, w13, w2, dex, x, y, out, L, 20);
    run<8, true>(q, w13, w2, dex, x, y, out, L, 20);
  }
  return 0;
}
