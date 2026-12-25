// Standalone single-card bench of the one-row long-context top-k select.
// 32 persistent WGs x 512, real Grid.sync, scores L2-resident (as after the score phase).
//   VAR=0 baseline : select_keys<true> (WG 0 runs select_radix, 31 WGs wait) + grid.sync
//   VAR=1 new      : select_keys_distributed (select_dist.h, pass 0 from a host-built ghist) + grid.sync
//   VAR=2 floor    : grid.sync only
//   VAR=3 short    : select_keys_m1 (select_fast, every WG, n <= 8448) + WG0 copy + grid.sync
// usage: bench <n> <tail> <dist> <iters> [check_only]
//   dist: 0 realistic relu-sum, 1 bf16-rounded realistic, 2 all equal, 3 mostly zero,
//         4 low-bit near ties, 5 small integers, 6 random positive bits, 7 512 distinct + ties,
//         8 = mixed: set s uses dist s % 8 (correctness sweep)
#ifdef DIST_STAMPS
#define Q4_STAMPS 1
#endif
#include "qsa.h"
#include "select_dist.h"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace vllm::xpu::qwen4_mono;

#ifndef VAR
#define VAR 1
#endif
#ifndef BENCH_GRF
#define BENCH_GRF 128
#endif
constexpr int NB = 16;

class BenchKernel;

static float bf16r(float x) {
  uint32_t u;
  memcpy(&u, &x, 4);
  u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
  memcpy(&x, &u, 4);
  return x;
}

static void gen(std::vector<float>& s, int n, int dist, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::uniform_real_distribution<float> ud(0.f, 1.f);
  s.assign(n, 0.f);
  if (dist == 0 || dist == 1) {
    constexpr int D = IndexDim, H = IndexHeads;
    std::vector<float> q(H * D), topic(D);
    for (auto& x : q) x = bf16r(nd(rng));
    for (auto& x : topic) x = nd(rng);
    // topic aligned with head 0/1 a bit so relevant keys score high
    for (int d = 0; d < D; ++d) topic[d] = 0.6f * topic[d] + 0.4f * (q[d] + q[D + d]);
    std::vector<float> key(D);
    float hot = 0;
    for (int i = 0; i < n; ++i) {
      if (i % 64 == 0) hot = ud(rng) < 0.05f ? 1.5f * ud(rng) : 0.f;  // locally relevant chunks
      const float a = hot + 0.3f * std::exp(nd(rng) * 0.5f) - 0.3f;
      float ss = 0;
      for (int d = 0; d < D; ++d) {
        key[d] = nd(rng) + a * topic[d];
        ss += key[d] * key[d];
      }
      const float inv = 1.f / std::sqrt(ss / D + 1e-6f);
      for (int d = 0; d < D; ++d) key[d] = bf16r(key[d] * inv);
      float score = 0;
      for (int h = 0; h < H; ++h) {
        float acc = 0;
        for (int d = 0; d < D; ++d) acc += q[h * D + d] * key[d];
        score += std::fmax(acc, 0.f);
      }
      s[i] = dist == 1 ? bf16r(score) : score;
    }
  } else if (dist == 2) {
    for (auto& x : s) x = 1.25f;
  } else if (dist == 3) {
    for (int i = 0; i < n; ++i) s[i] = ud(rng) < 0.01f ? ud(rng) * 10.f : 0.f;
  } else if (dist == 4) {
    // 1.0 + a few ulps: differences only in the low 8 bits (needs the last pass)
    for (int i = 0; i < n; ++i) {
      uint32_t u = 0x3f800000u + (rng() % 300u);
      memcpy(&s[i], &u, 4);
    }
  } else if (dist == 5) {
    for (int i = 0; i < n; ++i) s[i] = float(rng() % 64u);
  } else if (dist == 6) {
    for (int i = 0; i < n; ++i) {
      uint32_t u = rng() & 0x7f7fffffu;
      memcpy(&s[i], &u, 4);
    }
  } else if (dist == 7) {
    for (int i = 0; i < n; ++i) s[i] = 2.f;
    for (int k = 0; k < 511 && k < n; ++k) s[rng() % n] = 3.f + k;  // < 512 strictly better
  }
}

static void reference(const std::vector<float>& s, int n, int tail, int32_t* out) {
  const int length = n * Compress + tail;
  const int kept = std::min(n, BlocksSelected);
  std::vector<int> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  auto bits = [&](int i) { uint32_t u; memcpy(&u, &s[i], 4); return u; };
  if (n > BlocksSelected) {
    std::partial_sort(idx.begin(), idx.begin() + kept, idx.end(), [&](int a, int b) {
      const uint32_t x = bits(a), y = bits(b);
      return x != y ? x > y : a < b;
    });
    std::sort(idx.begin(), idx.begin() + kept);
  }
  for (int k = 0; k < kept; ++k)
    for (int c = 0; c < Compress; ++c) out[k * Compress + c] = idx[k] * Compress + c;
  for (int t = 0; t < tail; ++t) out[kept * Compress + t] = n * Compress + t;
  for (int i = kept * Compress + tail; i < SelectionWidth - 1; ++i) out[i] = -1;
  out[SelectionWidth - 1] = kept * Compress + tail;
  (void)length;
}

int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 32768;
  const int tail = argc > 2 ? atoi(argv[2]) : 0;
  const int dist = argc > 3 ? atoi(argv[3]) : 0;
  const int iters = argc > 4 ? atoi(argv[4]) : 200;
  sycl::queue q{sycl::gpu_selector_v,
                sycl::property_list{sycl::property::queue::enable_profiling{}, sycl::property::queue::in_order{}}};
  const int stride = (n + 1 + 63) / 64 * 64;
  if (VAR == 3 && n > IndexColumns) { printf("VAR 3 needs n <= %d\n", IndexColumns); return 1; }

  std::vector<float> hs(size_t(stride) * NB, 0.f);
  std::vector<int32_t> ref(size_t(SelectionWidth) * NB);
  for (int b = 0; b < NB; ++b) {
    std::vector<float> s;
    const int d = VAR == 3 ? dist : (dist == 8 ? b % 8 : dist);
    gen(s, n, d, 1234 + 77 * b);
    std::copy(s.begin(), s.end(), hs.begin() + size_t(b) * stride);
    reference(s, n, tail, ref.data() + size_t(b) * SelectionWidth);
  }
  float* scores = sycl::malloc_device<float>(hs.size(), q);
  int32_t* sel = sycl::malloc_device<int32_t>(size_t(SelectionWidth) * NB, q);
  int64_t* logical = sycl::malloc_device<int64_t>(4, q);
  int32_t* requests = sycl::malloc_device<int32_t>(4, q);
  auto* work = static_cast<Workspace*>(sycl::malloc_device(sizeof(Workspace), q));
  auto* control = sycl::malloc_device<Control>(1, q);
  auto* health = sycl::malloc_device<int32_t>(16, q);
  uint32_t* drows = sycl::malloc_device<uint32_t>(DistScratchWords, q);
  q.memset(drows, 0, DistScratchWords * 4);
  std::vector<uint32_t> hg(size_t(NB) * 4096, 0);
  for (int b = 0; b < NB; ++b)
    for (int i = 0; i < n; ++i) {
      uint32_t u; memcpy(&u, &hs[size_t(b) * stride + i], 4);
      hg[size_t(b) * 4096 + (u >> 20)]++;
    }
  uint32_t* ghist = sycl::malloc_device<uint32_t>(hg.size(), q);
  q.memcpy(ghist, hg.data(), hg.size() * 4);
  q.memcpy(scores, hs.data(), hs.size() * 4);
  q.memset(sel, 0x7f, size_t(SelectionWidth) * NB * 4);
  const int64_t lg[4] = {int64_t(n) * Compress + tail - 1, 0, 0, 0};
  q.memcpy(logical, lg, sizeof(lg));
  q.memset(requests, 0, 16);
  q.memset(work, 0, sizeof(Workspace));
  q.memset(control, 0, sizeof(Control));
  q.memset(health, 0, 64);
  if (VAR == 3) q.memcpy(work->scores[0], hs.data(), n * 4);
  q.wait();

  Step step{};
  step.rows = 1;
  step.work = work;
  step.control = control;
  step.health = health;
  step.qsa.logical = logical;
  step.qsa.requests = requests;
  step.qsa.active_rows = 1;
  step.qsa.selection_stride = SelectionWidth;
  step.qsa.long_scores = scores;
  step.qsa.score_stride = stride;

  const int SI = 64;  // stamped iterations
  uint64_t* stamps = sycl::malloc_device<uint64_t>(size_t(SI) * Groups * 64, q);
  q.memset(stamps, 0, size_t(SI) * Groups * 64 * 8).wait();
  bool stamped = false;
  uint32_t epoch_base = 0;
  auto run = [&](int count) {
    const uint32_t e0 = epoch_base;
    epoch_base += count;
    const bool st = stamped;
    return q.submit([&](sycl::handler& h) {
      sycl::local_accessor<float> local(SlmFloats, h);
      h.parallel_for<BenchKernel>(
          sycl::nd_range<1>(Groups * Threads, Threads), sx::properties{ix::grf_size<BENCH_GRF>},
          [=](Item item) [[sycl::reqd_sub_group_size(Subgroup)]] {
            auto p = step;
            auto* slm = local.get_multi_ptr<sycl::access::decorated::no>().get();
            Grid grid{item, p};
            for (int it = 0; it < count; ++it) {
              const uint32_t e = e0 + it;
              const int b = int(e % NB);
              p.qsa.long_scores = scores + size_t(b) * stride;
              p.qsa.selection = sel + size_t(b) * SelectionWidth;
              p.stamps = st && it < SI ? stamps + size_t(it) * Groups * 64 : nullptr;
              Q4_STAMP(item, p, 31);
#if VAR == 0
              select_keys<true>(item, slm, p);
#elif VAR == 1
              if (!select_keys_distributed(grid, slm, p.qsa.long_scores, visible<true>(p.qsa, 0), ghist + size_t(b) * 4096, drows,
                                           (e & 0x7fffu) + 1u, p.qsa.selection)) return;
#elif VAR == 3
              {
                auto* s = reinterpret_cast<int32_t*>(slm + M1SelectionOffset);
                select_keys_m1(item, slm, p, s);
                if (item.get_group_linear_id() == 0)
                  for (int i = item.get_local_linear_id(); i < SelectionWidth; i += Threads) p.qsa.selection[i] = s[i];
              }
#endif
              Q4_STAMP(item, p, 30);
              if (!grid.sync()) return;
              Q4_STAMP(item, p, 29);
            }
          });
    });
  };

  // correctness: one pass over all NB sets
  run(NB).wait();
  int32_t hh = 0;
  q.memcpy(&hh, health, 4).wait();
  if (hh) { printf("health failure %d\n", hh); return 1; }
  std::vector<int32_t> out(size_t(SelectionWidth) * NB);
  q.memcpy(out.data(), sel, out.size() * 4).wait();
  int bad = 0;
  for (int b = 0; b < (VAR == 3 ? 1 : NB); ++b) {
    if (VAR == 2) break;
    const int32_t* o = out.data() + size_t(b) * SelectionWidth;
    const int32_t* r = ref.data() + size_t(b) * SelectionWidth;
    for (int i = 0; i < SelectionWidth; ++i)
      if (o[i] != r[i]) {
        if (bad < 5) printf("MISMATCH set %d at %d: got %d want %d\n", b, i, o[i], r[i]);
        ++bad;
        break;
      }
  }
  printf("VAR=%d n=%d tail=%d dist=%d check %s\n", VAR, n, tail, dist, VAR == 2 ? "n/a" : bad ? "FAIL" : "OK");
  if (argc > 5) return bad ? 2 : 0;

  for (int i = 0; i < 15; ++i) run(iters);
  q.wait();
  std::vector<double> evs;
  const int reps = getenv("REPS") ? atoi(getenv("REPS")) : 7;
  for (int r = 0; r < reps; ++r) {
    auto ev = run(iters);
    ev.wait();
    evs.push_back((ev.get_profiling_info<sycl::info::event_profiling::command_end>() -
                   ev.get_profiling_info<sycl::info::event_profiling::command_start>()) /
                  1000.0 / iters);
  }
  q.memcpy(&hh, health, 4).wait();
  if (hh) { printf("health failure %d\n", hh); return 1; }
  if (getenv("REPS")) { for (double e : evs) printf("%.2f ", e); printf("\n"); }
  std::sort(evs.begin(), evs.end());
  // re-check after the timing runs (parity buffers kept consistent)
  run(NB).wait();
  q.memcpy(out.data(), sel, out.size() * 4).wait();
  int bad2 = 0;
  for (int b = 0; b < (VAR == 3 ? 1 : NB) && VAR != 2; ++b)
    if (memcmp(out.data() + size_t(b) * SelectionWidth, ref.data() + size_t(b) * SelectionWidth, SelectionWidth * 4)) ++bad2;
  printf("RESULT VAR=%d n=%d dist=%d us/iter min %.3f med %.3f max %.3f recheck %s\n", VAR, n, dist, evs[0], evs[evs.size() / 2],
         evs.back(), VAR == 2 ? "n/a" : bad2 ? "FAIL" : "OK");
#ifdef DIST_STAMPS
  stamped = true;
  run(SI).wait();
  std::vector<uint64_t> hs2(size_t(SI) * Groups * 64);
  q.memcpy(hs2.data(), stamps, hs2.size() * 8).wait();
  auto S = [&](int it, int g, int k) { return hs2[(size_t(it) * Groups + g) * 64 + k]; };
  const double tick = 1.0 / 2780.0;  // us per tick (2.78 ticks/ns)
  for (int k = 29; k < 64; ++k) {
    bool any = false;
    for (int g = 0; g < Groups; ++g) any |= S(SI - 2, g, k) != 0;
    if (!any) continue;
    std::vector<double> mn, mx;
    for (int it = 4; it < SI - 1; ++it) {
      uint64_t t0 = 0;
      for (int g = 0; g < Groups; ++g) t0 = std::max<uint64_t>(t0, S(it, g, 31));
      double a = 1e30, b = -1e30;
      for (int g = 0; g < Groups; ++g) {
        const uint64_t v = S(it, g, k);
        if (!v) continue;
        const double d = double(int64_t(v - t0)) * tick;
        a = std::min(a, d), b = std::max(b, d);
      }
      if (a < 1e29) mn.push_back(a), mx.push_back(b);
    }
    if (mn.empty()) continue;
    std::sort(mn.begin(), mn.end());
    std::sort(mx.begin(), mx.end());
    printf("  stamp %2d: min-WG %7.2f max-WG %7.2f us\n", k, mn[mn.size() / 2], mx[mx.size() / 2]);
  }
#endif
  return bad || bad2 ? 2 : 0;
}
