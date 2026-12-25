// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// WP0 multi-card probe: raw Level Zero push transport, event sharing, SYCL interop, 2-rank all-reduce.
// Standalone (no LAIATH engine code). PUSH ONLY: every copy is executed by the SOURCE device's list and writes
// into the peer's memory; no program here reads peer memory with a peer-executed copy or kernel load, except
// the kernel poll of the LOCAL flag in row `order` (local memory written by the peer's push).
// Rows print `MC-PROBE <row> PASS|FAIL|INFO <k=v ...>`. See README.md for what each row proves.
#include <level_zero/ze_api.h>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <spawn.h>
#include <sys/wait.h>
extern char** environ;

static constexpr auto ZB = sycl::backend::ext_oneapi_level_zero;
namespace zo = sycl::ext::oneapi::level_zero;

struct Err : std::runtime_error { using std::runtime_error::runtime_error; };
#define CK(x) do { ze_result_t r_ = (x); if (r_ != ZE_RESULT_SUCCESS) { \
  char b_[160]; std::snprintf(b_, sizeof b_, "%s -> 0x%x (line %d)", #x, (unsigned)r_, __LINE__); throw Err(b_); } } while (0)

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double pct(std::vector<double> v, double p) {
  if (v.empty()) return 0; std::sort(v.begin(), v.end());
  size_t i = (size_t)(p * (v.size() - 1) + 0.5); return v[i];
}
static std::string fmt(const char* f, ...) {
  char b[512]; va_list a; va_start(a, f); std::vsnprintf(b, sizeof b, f, a); va_end(a); return b;
}

// ---------------------------------------------------------------- setup
struct Card {
  sycl::device sd; ze_device_handle_t zd = nullptr;
  uint32_t cmp = ~0u, cpy = ~0u;
  std::unique_ptr<sycl::queue> q;
  ze_command_list_handle_t util = nullptr;  // compute immediate list for fills / host copies on this card
};
static Card C[2];
static std::unique_ptr<sycl::context> SC;
static ze_context_handle_t ZC = nullptr;
static std::vector<void*> g_allocs;

static ze_command_list_handle_t mkimm(int d, uint32_t ord) {
  ze_command_queue_desc_t qd = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};
  qd.ordinal = ord; qd.index = 0; qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS; qd.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
  ze_command_list_handle_t cl = nullptr;
  CK(zeCommandListCreateImmediate(ZC, C[d].zd, &qd, &cl));
  return cl;
}
static void setup() {
  std::vector<sycl::device> found;
  for (auto& p : sycl::platform::get_platforms()) {
    if (p.get_backend() != ZB) continue;
    for (auto& d : p.get_devices(sycl::info::device_type::gpu)) {
      auto zd = sycl::get_native<ZB>(d);
      ze_device_properties_t pr = {ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES};
      zeDeviceGetProperties(zd, &pr);
      if (pr.deviceId == 0xe223) found.push_back(d);
    }
  }
  if (found.size() < 2) throw Err(fmt("need 2 B70 (deviceId 0xe223), found %zu", found.size()));
  SC.reset(new sycl::context(std::vector<sycl::device>{found[0], found[1]}));
  ZC = sycl::get_native<ZB>(*SC);
  for (int i = 0; i < 2; i++) {
    C[i].sd = found[i]; C[i].zd = sycl::get_native<ZB>(found[i]);
    C[i].q.reset(new sycl::queue(*SC, found[i], sycl::property_list{sycl::property::queue::in_order{}}));
    uint32_t n = 0; CK(zeDeviceGetCommandQueueGroupProperties(C[i].zd, &n, nullptr));
    std::vector<ze_command_queue_group_properties_t> g(n, {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES});
    CK(zeDeviceGetCommandQueueGroupProperties(C[i].zd, &n, g.data()));
    for (uint32_t k = 0; k < n; k++) {
      if ((g[k].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) && C[i].cmp == ~0u) C[i].cmp = k;
      if ((g[k].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) && !(g[k].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) && C[i].cpy == ~0u) C[i].cpy = k;
    }
    if (C[i].cmp == ~0u) throw Err("no compute ordinal");
    C[i].util = mkimm(i, C[i].cmp);
  }
}
static void* dalloc(int d, size_t n) {
  ze_device_mem_alloc_desc_t md = {ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC}; void* p = nullptr;
  CK(zeMemAllocDevice(ZC, &md, n, 4096, C[d].zd, &p)); g_allocs.push_back(p); return p;
}
static void* halloc(size_t n) {
  ze_host_mem_alloc_desc_t hd = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC}; void* p = nullptr;
  CK(zeMemAllocHost(ZC, &hd, n, 4096, &p)); g_allocs.push_back(p); return p;
}
static void free_all() { for (void* p : g_allocs) zeMemFree(ZC, p); g_allocs.clear(); }
static void usync(int d) { CK(zeCommandListHostSynchronize(C[d].util, UINT64_MAX)); }
static void h2d(int d, void* dst, const void* src, size_t n) {
  CK(zeCommandListAppendMemoryCopy(C[d].util, dst, src, n, nullptr, 0, nullptr)); usync(d);
}
static void d2h(int d, void* dst, const void* src, size_t n) {
  CK(zeCommandListAppendMemoryCopy(C[d].util, dst, src, n, nullptr, 0, nullptr)); usync(d);
}
static void dfill(int d, void* dst, unsigned char b, size_t n) {
  CK(zeCommandListAppendMemoryFill(C[d].util, dst, &b, 1, n, nullptr, 0, nullptr)); usync(d);
}
static uint32_t ord_of(int d, int engine) { return engine ? C[d].cpy : C[d].cmp; }
static const char* eng_name(int e) { return e ? "copy" : "compute"; }

struct Pool { ze_event_pool_handle_t p = nullptr; std::vector<ze_event_handle_t> e; ze_event_pool_flags_t flags = 0; };
// Printed from the flags value actually passed to zeEventPoolCreate (Pool::flags), never a literal.
static std::string pool_flags_str(ze_event_pool_flags_t f) {
  std::string s;
  auto add = [&](ze_event_pool_flags_t bit, const char* name) { if (f & bit) { if (!s.empty()) s += "|"; s += name; } };
  add(ZE_EVENT_POOL_FLAG_HOST_VISIBLE, "host_visible");
  add(ZE_EVENT_POOL_FLAG_IPC, "ipc");
  add(ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP, "kernel_timestamp");
  return s.empty() ? "none" : s;
}
static Pool mkpool(uint32_t n) {
  Pool P; ze_event_pool_desc_t pd = {ZE_STRUCTURE_TYPE_EVENT_POOL_DESC};
  pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE; pd.count = n; P.flags = pd.flags;
  ze_device_handle_t ds[2] = {C[0].zd, C[1].zd};
  CK(zeEventPoolCreate(ZC, &pd, 2, ds, &P.p));
  for (uint32_t i = 0; i < n; i++) {
    ze_event_desc_t ed = {ZE_STRUCTURE_TYPE_EVENT_DESC}; ed.index = i;
    ed.signal = ZE_EVENT_SCOPE_FLAG_HOST; ed.wait = ZE_EVENT_SCOPE_FLAG_HOST;
    ze_event_handle_t e = nullptr; CK(zeEventCreate(P.p, &ed, &e)); P.e.push_back(e);
  }
  return P;
}
static void killpool(Pool& P) { for (auto e : P.e) zeEventDestroy(e); if (P.p) zeEventPoolDestroy(P.p); P.e.clear(); P.p = nullptr; }
static sycl::event wrap_ev(ze_event_handle_t e) {
  return sycl::make_event<ZB>({e, zo::ownership::keep}, *SC);
}

struct Row { bool pass = true; bool info = false; std::string msg; };
static std::map<std::string, std::string> g_res;  // row -> PASS/FAIL/INFO
static double g_lat8k[2] = {0, 0};                // p50 us at 8 KB 0->1 per engine (compute, copy)
static double g_sweep_bw64[2] = {0, 0}, g_sweep_lat8k = 0; static bool g_sweep_ok = true;
static bool g_stuck = false;  // a device wait never resolved: runtime teardown would block on it, exit with _Exit
static int finish(int rc) { std::fflush(stdout); if (g_stuck) std::_Exit(rc); return rc; }

static std::vector<unsigned char> pattern(size_t n, unsigned seed) {
  std::vector<unsigned char> v(n); for (size_t i = 0; i < n; i++) v[i] = (unsigned char)((i * 131 + seed * 17 + 7) ^ (i >> 8)); return v;
}

// ---------------------------------------------------------------- cap
static Row row_cap() {
  Row r; int acc = 1, atom = 1;
  for (int a = 0; a < 2; a++) {
    int b = 1 - a; ze_bool_t can = 0; CK(zeDeviceCanAccessPeer(C[a].zd, C[b].zd, &can));
    ze_device_p2p_properties_t pp = {ZE_STRUCTURE_TYPE_DEVICE_P2P_PROPERTIES};
    CK(zeDeviceGetP2PProperties(C[a].zd, C[b].zd, &pp));
    if (!can) acc = 0;
    if (!(pp.flags & ZE_DEVICE_P2P_PROPERTY_FLAG_ACCESS)) acc = 0;
    if (!(pp.flags & ZE_DEVICE_P2P_PROPERTY_FLAG_ATOMICS)) atom = 0;
  }
  r.pass = acc == 1; r.msg = fmt("access=%d atomics=%d", acc, atom); return r;
}

// ---------------------------------------------------------------- push helpers
struct PushRun { double gbps = 0, p50 = 0, p99 = 0; bool valid = true; };
// push `n` bytes from card s to card (1-s) with the engine's immediate list on s; lat_iters timed individually,
// bw batch of bw_iters; validates a single copy (after a 0xEE poison) and the state after all loops.
static PushRun push_run(int s, int engine, size_t n, int lat_iters, int bw_iters, bool do_bw) {
  PushRun R; int d = 1 - s;
  auto host = pattern(n, (unsigned)(n + s)); std::vector<unsigned char> back(n);
  void* src = dalloc(s, n); void* dst = dalloc(d, n);
  h2d(s, src, host.data(), n);
  ze_command_list_handle_t cl = mkimm(s, ord_of(s, engine));
  dfill(d, dst, 0xEE, n);
  CK(zeCommandListAppendMemoryCopy(cl, dst, src, n, nullptr, 0, nullptr)); CK(zeCommandListHostSynchronize(cl, UINT64_MAX));
  d2h(d, back.data(), dst, n); if (memcmp(back.data(), host.data(), n) != 0) R.valid = false;
  std::vector<double> lat; lat.reserve(lat_iters);
  for (int i = 0; i < lat_iters; i++) {
    double t0 = now(); CK(zeCommandListAppendMemoryCopy(cl, dst, src, n, nullptr, 0, nullptr));
    CK(zeCommandListHostSynchronize(cl, UINT64_MAX)); lat.push_back((now() - t0) * 1e6);
  }
  R.p50 = pct(lat, 0.5); R.p99 = pct(lat, 0.99);
  if (do_bw) {
    double t0 = now();
    for (int i = 0; i < bw_iters; i++) CK(zeCommandListAppendMemoryCopy(cl, dst, src, n, nullptr, 0, nullptr));
    CK(zeCommandListHostSynchronize(cl, UINT64_MAX)); R.gbps = (double)n * bw_iters / (now() - t0) / 1e9;
  }
  dfill(d, dst, 0xEE, n);
  CK(zeCommandListAppendMemoryCopy(cl, dst, src, n, nullptr, 0, nullptr)); CK(zeCommandListHostSynchronize(cl, UINT64_MAX));
  d2h(d, back.data(), dst, n); if (memcmp(back.data(), host.data(), n) != 0) R.valid = false;
  zeCommandListDestroy(cl); free_all();
  return R;
}

static Row row_sweep() {
  Row r; const size_t sizes[] = {4u << 10, 8u << 10, 64u << 10, 1u << 20, 4u << 20, 64u << 20};
  bool allvalid = true; double lat8 = 1e30;
  for (size_t n : sizes) for (int e = 0; e < 2; e++) {
    if (e == 1 && C[0].cpy == ~0u) { std::printf("MC-PEER-SWEEP size=%zu engine=copy dir=skip gbps=0 p50_us=0 validate=skip\n", n); continue; }
    for (int s = 0; s < 2; s++) {
      int it = n <= (64u << 10) ? 1000 : 100;
      PushRun p = push_run(s, e, n, it, it, true);
      std::printf("MC-PEER-SWEEP size=%zu engine=%s dir=%dto%d gbps=%.2f p50_us=%.2f validate=%s\n", n, eng_name(e), s, 1 - s, p.gbps, p.p50, p.valid ? "pass" : "fail");
      std::fflush(stdout);
      if (!p.valid) allvalid = false;
      if (n == (64u << 20)) { int k = s; if (p.gbps > g_sweep_bw64[k]) g_sweep_bw64[k] = p.gbps; }
      if (n == (8u << 10) && s == 0 && p.p50 < lat8) lat8 = p.p50;
    }
  }
  std::printf("MC-PEER-SWEEP-SUMMARY bw_64M_0to1=%.2f bw_64M_1to0=%.2f lat_8K_us=%.2f validate=%s\n",
              g_sweep_bw64[0], g_sweep_bw64[1], lat8 < 1e29 ? lat8 : 0.0, allvalid ? "pass" : "fail");
  r.pass = allvalid; r.msg = "see MC-PEER-SWEEP lines"; g_sweep_ok = allvalid; return r;
}

static Row row_lat() {
  Row r; r.info = true; const size_t sizes[] = {4u << 10, 8u << 10, 64u << 10, 4u << 20};
  for (size_t n : sizes) for (int e = 0; e < 2; e++) {
    if (e == 1 && C[0].cpy == ~0u) continue;
    PushRun p = push_run(0, e, n, 10000, 0, false);
    if (n == (8u << 10)) g_lat8k[e] = p.p50;
    std::printf("MC-PROBE lat INFO size=%zu engine=%s p50_us=%.2f p99_us=%.2f valid=%d\n", n, eng_name(e), p.p50, p.p99, (int)p.valid);
  }
  r.msg = fmt("lat8k_compute_us=%.2f lat8k_copy_us=%.2f", g_lat8k[0], g_lat8k[1]); return r;
}

static Row row_bidir() {
  Row r; size_t n = 64u << 20; int iters = 10; int e = C[0].cpy != ~0u ? 1 : 0;
  void *s[2], *rx[2]; std::vector<unsigned char> hp[2];
  for (int i = 0; i < 2; i++) { s[i] = dalloc(i, n); rx[i] = dalloc(i, n); hp[i] = pattern(n, 5 + i); h2d(i, s[i], hp[i].data(), n); dfill(i, rx[i], 0xEE, n); }
  ze_command_list_handle_t cl[2] = {mkimm(0, ord_of(0, e)), mkimm(1, ord_of(1, e))};
  double t0 = now();
  for (int k = 0; k < iters; k++) { for (int i = 0; i < 2; i++) CK(zeCommandListAppendMemoryCopy(cl[i], rx[1 - i], s[i], n, nullptr, 0, nullptr)); }
  for (int i = 0; i < 2; i++) CK(zeCommandListHostSynchronize(cl[i], UINT64_MAX));
  double dt = now() - t0; std::vector<unsigned char> back(n); bool ok = true;
  for (int i = 0; i < 2; i++) { d2h(1 - i, back.data(), rx[1 - i], n); if (memcmp(back.data(), hp[i].data(), n) != 0) ok = false; }
  r.pass = ok; r.msg = fmt("agg_gbps=%.2f engine=%s validate=%s", 2.0 * n * iters / dt / 1e9, eng_name(e), ok ? "pass" : "fail");
  for (auto c : cl) zeCommandListDestroy(c); free_all(); return r;
}

// ---------------------------------------------------------------- events
static Row row_evt_l0() {
  Row r; size_t n = 16u << 20; Pool P = mkpool(4);
  auto host = pattern(n, 3); void* src0 = dalloc(0, n); void* rx1 = dalloc(1, n);
  h2d(0, src0, host.data(), n); dfill(1, rx1, 0xEE, n);
  ze_command_list_handle_t w1 = mkimm(1, C[1].cmp), c0 = mkimm(0, C[0].cmp);
  unsigned char* back = new unsigned char[n]();  // leaked if the d1 wait never resolves (the copy may still land)
  // d1 list waits first (enqueued before the signal exists), then d0 pushes and signals
  CK(zeCommandListAppendMemoryCopy(w1, back, rx1, n, nullptr, 1, &P.e[0]));
  CK(zeCommandListAppendMemoryCopy(c0, rx1, src0, n, P.e[0], 0, nullptr));
  CK(zeCommandListHostSynchronize(c0, UINT64_MAX));
  // Bounded wait: on this box a d1 wait appended before the d0 signal never resolves even though the host sees the
  // event signalled. Report FAIL (m1=no) instead of hanging; the stuck list, pool and buffers are leaked, not freed.
  const uint64_t to_ns = 10000000000ull;
  ze_result_t ws = zeCommandListHostSynchronize(w1, to_ns);
  if (ws == ZE_RESULT_NOT_READY) {
    ze_result_t es = zeEventQueryStatus(P.e[0]);
    zeEventHostSignal(P.e[0]);
    ze_result_t ws2 = zeCommandListHostSynchronize(w1, to_ns);
    if (ws2 != ZE_RESULT_SUCCESS) {
      g_allocs.erase(std::remove_if(g_allocs.begin(), g_allocs.end(), [&](void* p) { return p == src0 || p == rx1; }), g_allocs.end());
      zeCommandListDestroy(c0); free_all();
      r.pass = false; g_stuck = true;
      r.msg = fmt("pool_flags=%s data=timeout wait_s=%.0f evt_status=%s host_resignal=no_release", pool_flags_str(P.flags).c_str(), to_ns / 1e9,
                  es == ZE_RESULT_SUCCESS ? "signalled" : "not_signalled");
      return r;
    }
  } else CK(ws);
  bool ok = memcmp(back, host.data(), n) == 0; delete[] back;
  r.pass = ok; r.msg = fmt("pool_flags=%s data=%s", pool_flags_str(P.flags).c_str(), ok ? "match" : "mismatch");
  zeCommandListDestroy(w1); zeCommandListDestroy(c0); killpool(P); free_all(); return r;
}

template <class T> static std::vector<ze_event_handle_t> evs_of(const T& v) {
  if constexpr (std::is_convertible_v<T, ze_event_handle_t>) { return {static_cast<ze_event_handle_t>(v)}; }
  else { return std::vector<ze_event_handle_t>(v.begin(), v.end()); }
}

static Row row_evt_sycl_wait() {
  Row r; const size_t n = 1u << 20; sycl::queue& q = *C[0].q;
  uint32_t* out = (uint32_t*)dalloc(0, n * 4);
  auto gen = [](uint32_t i) { uint32_t x = i; for (int k = 0; k < 2000; k++) x = x * 1664525u + 1013904223u; return x ^ i; };
  sycl::event ev = q.submit([&](sycl::handler& h) { h.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { out[i] = gen((uint32_t)i[0]); }); });
  std::vector<ze_event_handle_t> evs; std::string fb;
  try { evs = evs_of(sycl::get_native<ZB>(ev)); } catch (const std::exception&) { evs.clear(); }
  evs.erase(std::remove(evs.begin(), evs.end(), nullptr), evs.end());
  if (evs.empty()) {
    fb = " fallback=barrier";
    sycl::event b = q.ext_oneapi_submit_barrier();
    evs = evs_of(sycl::get_native<ZB>(b)); evs.erase(std::remove(evs.begin(), evs.end(), nullptr), evs.end());
    if (evs.empty()) throw Err("no native event from kernel event or barrier");
  }
  std::vector<uint32_t> back(n, 0xDEADBEEF);
  ze_command_list_handle_t cl = mkimm(0, C[0].cmp);
  CK(zeCommandListAppendMemoryCopy(cl, back.data(), out, n * 4, nullptr, (uint32_t)evs.size(), evs.data()));
  CK(zeCommandListHostSynchronize(cl, UINT64_MAX)); q.wait();
  size_t bad = 0; for (size_t i = 0; i < n; i++) if (back[i] != gen((uint32_t)i)) bad++;
  r.pass = bad == 0; r.msg = fmt("bad=%zu nevents=%zu%s", bad, evs.size(), fb.c_str());
  zeCommandListDestroy(cl); free_all(); return r;
}

// one round of (c): d0 pool event signalled by a d0 push, a d1 SYCL kernel depending on it sums local + rx.
struct DepCtx {
  size_t n; Pool P; uint32_t *loc, *rx, *src0, *res; ze_command_list_handle_t c0; uint32_t* hp;
};
static DepCtx dep_setup(size_t n) {
  DepCtx D; D.n = n; D.P = mkpool(2);
  D.loc = (uint32_t*)dalloc(1, n * 4); D.rx = (uint32_t*)dalloc(1, n * 4); D.src0 = (uint32_t*)dalloc(0, n * 4);
  D.hp = (uint32_t*)halloc(n * 4);
  D.res = sycl::malloc_host<uint32_t>(n, *C[1].q);
  std::vector<uint32_t> l(n); for (size_t i = 0; i < n; i++) l[i] = (uint32_t)(i * 2654435761u);
  h2d(1, D.loc, l.data(), n * 4);
  D.c0 = mkimm(0, C[0].cmp); return D;
}
// returns mismatches
static size_t dep_iter(DepCtx& D, uint32_t it) {
  size_t n = D.n;
  for (size_t i = 0; i < n; i++) D.hp[i] = it * 40503u + (uint32_t)i * 7u;
  CK(zeEventHostReset(D.P.e[0]));
  CK(zeCommandListAppendMemoryCopy(D.c0, D.src0, D.hp, n * 4, nullptr, 0, nullptr));
  CK(zeCommandListAppendMemoryCopy(D.c0, D.rx, D.src0, n * 4, D.P.e[0], 0, nullptr));
  sycl::event se = wrap_ev(D.P.e[0]);
  uint32_t *loc = D.loc, *rx = D.rx, *res = D.res;
  sycl::event k = C[1].q->submit([&](sycl::handler& h) {
    h.depends_on(se); h.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { res[i] = loc[i] + rx[i]; }); });
  k.wait();
  size_t bad = 0; for (size_t i = 0; i < n; i++) if (res[i] != (uint32_t)(i * 2654435761u) + D.hp[i]) bad++;
  return bad;
}
static void dep_free(DepCtx& D) { zeCommandListDestroy(D.c0); sycl::free(D.res, *C[1].q); killpool(D.P); free_all(); }

static Row row_evt_sycl_dep() {
  Row r; DepCtx D = dep_setup(1u << 20); size_t bad = dep_iter(D, 1); dep_free(D);
  r.pass = bad == 0; r.msg = fmt("bad=%zu", bad); return r;
}
static Row row_visible() {
  Row r; DepCtx D = dep_setup(4096); size_t bad = 0, badit = 0; const int N = 100000;
  for (int it = 1; it <= N; it++) { size_t b = dep_iter(D, (uint32_t)it); if (b) { bad += b; badit++; } }
  dep_free(D); r.pass = bad == 0; r.msg = fmt("iters=%d bad_iters=%zu bad_words=%zu", N, badit, bad); return r;
}
static Row row_host_sync() {
  Row r; r.info = true; Pool P = mkpool(2); void* a = dalloc(0, 4096); void* b = dalloc(1, 4096);
  dfill(0, a, 1, 4096); ze_command_list_handle_t c0 = mkimm(0, C[0].cmp); std::vector<double> t;
  for (int i = 0; i < 2000; i++) {
    CK(zeEventHostReset(P.e[0])); double t0 = now();
    CK(zeCommandListAppendMemoryCopy(c0, b, a, 4096, P.e[0], 0, nullptr));
    CK(zeEventHostSynchronize(P.e[0], UINT64_MAX)); t.push_back((now() - t0) * 1e6);
  }
  r.msg = fmt("p50_us=%.2f p99_us=%.2f", pct(t, 0.5), pct(t, 0.99));
  zeCommandListDestroy(c0); killpool(P); free_all(); return r;
}

// ---------------------------------------------------------------- 2-rank all-reduce
static std::string ar_run(bool contended, size_t bytes, int iters, bool& ok) {
  size_t n = bytes / 4; Pool P = mkpool(8); ok = true;
  struct Rk { float *P, *O, *base, *peerbase, *rx[2]; int* cnt; ze_command_list_handle_t comm; } rk[2];
  int eng = C[0].cpy != ~0u && C[1].cpy != ~0u ? 1 : 0;
  std::vector<float> hb[2]; for (int r = 0; r < 2; r++) { hb[r].resize(n); for (size_t i = 0; i < n; i++) hb[r][i] = (float)((i * (2 * r + 3)) % 251); }
  for (int r = 0; r < 2; r++) {
    rk[r].P = (float*)dalloc(r, bytes); rk[r].O = contended ? rk[r].P : (float*)dalloc(r, bytes);
    rk[r].base = (float*)dalloc(r, bytes); rk[r].peerbase = (float*)dalloc(r, bytes);
    rk[r].rx[0] = (float*)dalloc(r, bytes); rk[r].rx[1] = (float*)dalloc(r, bytes);
    rk[r].cnt = sycl::malloc_host<int>(1, *C[r].q); rk[r].comm = mkimm(r, ord_of(r, eng));
    h2d(r, rk[r].base, hb[r].data(), bytes); h2d(r, rk[r].peerbase, hb[1 - r].data(), bytes);
  }
  size_t big = 64u << 20; void *big0 = nullptr, *big1 = nullptr;
  if (contended) { big0 = dalloc(0, big); big1 = dalloc(0, big); dfill(0, big0, 3, big); }
  long long bad = 0;
  for (int k = 0; k < iters; k++) {
    int s = k & 1; float add = (float)(k & 7);
    for (int r = 0; r < 2; r++) { float *Pp = rk[r].P, *bs = rk[r].base;
      C[r].q->submit([&](sycl::handler& h) { h.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { Pp[i] = bs[i] + add; }); }); }
    for (int r = 0; r < 2; r++) C[r].q->wait();
    CK(zeEventHostReset(P.e[0 * 2 + s])); CK(zeEventHostReset(P.e[1 * 2 + s]));
    if (contended) CK(zeCommandListAppendMemoryCopy(rk[0].comm, big1, big0, big, nullptr, 0, nullptr));
    for (int r = 0; r < 2; r++) CK(zeCommandListAppendMemoryCopy(rk[r].comm, rk[1 - r].rx[s], rk[r].P, bytes, P.e[r * 2 + s], 0, nullptr));
    for (int r = 0; r < 2; r++) {
      std::vector<sycl::event> deps{wrap_ev(P.e[(1 - r) * 2 + s])};
      if (contended) deps.push_back(wrap_ev(P.e[r * 2 + s]));
      float *Pp = rk[r].P, *Op = rk[r].O, *rxp = rk[r].rx[s], *bs = rk[r].base, *pb = rk[r].peerbase; int* cnt = rk[r].cnt;
      *cnt = 0;
      C[r].q->submit([&](sycl::handler& h) {
        h.depends_on(deps);
        if (contended) h.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { Pp[i] = Pp[i] + rxp[i]; });
        else h.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { Op[i] = Pp[i] + rxp[i]; });
      });
      C[r].q->submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
          float want = bs[i] + pb[i] + 2.0f * add;
          if (Op[i] != want) { sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space> a(*cnt); a.fetch_add(1); }
        });
      });
    }
    for (int r = 0; r < 2; r++) { C[r].q->wait(); bad += *rk[r].cnt; }
    if (bad) { ok = false; break; }
  }
  for (int r = 0; r < 2; r++) { zeCommandListDestroy(rk[r].comm); sycl::free(rk[r].cnt, *C[r].q); }
  killpool(P); free_all();
  return fmt("bytes=%zu iters=%d engine=%s bad_words=%lld", bytes, iters, eng_name(eng), bad);
}
static Row row_allreduce() {
  Row r; std::string m; for (size_t b : {size_t(8) << 10, size_t(4) << 20}) { bool ok; m += ar_run(false, b, 10000, ok) + " "; if (!ok) r.pass = false; }
  r.msg = m; return r;
}
static Row row_allreduce_contended() {
  Row r; std::string m; for (size_t b : {size_t(4) << 20, size_t(16) << 20}) { bool ok; m += ar_run(true, b, 10000, ok) + " "; if (!ok) r.pass = false; }
  r.msg = m; return r;
}

// ---------------------------------------------------------------- order (h) and kstore (g), INFO
static Row row_order() {
  Row r; r.info = true; const size_t n = 1u << 20; const int trials = 50;
  uint32_t* pay0 = (uint32_t*)dalloc(0, n * 4); uint32_t* rx1 = (uint32_t*)dalloc(1, n * 4);
  uint32_t* fl0 = (uint32_t*)dalloc(0, 4); uint32_t* fl1 = (uint32_t*)dalloc(1, 4);
  int* seen = sycl::malloc_host<int>(1, *C[1].q); int* stale = sycl::malloc_host<int>(1, *C[1].q);
  ze_command_list_handle_t cl = mkimm(0, C[0].cmp); int seen_n = 0, stale_n = 0; sycl::queue& q1 = *C[1].q;
  for (int t = 1; t <= trials; t++) {
    std::vector<uint32_t> hp(n); for (size_t i = 0; i < n; i++) hp[i] = (uint32_t)t * 7919u + (uint32_t)i;
    h2d(0, pay0, hp.data(), n * 4); uint32_t fv = (uint32_t)t; h2d(0, fl0, &fv, 4);
    uint32_t zero = 0; h2d(1, fl1, &zero, 4);
    *seen = 0; *stale = 0; uint32_t want = (uint32_t)t;
    q1.submit([&](sycl::handler& h) { h.single_task([=]() {
      volatile uint32_t* f = fl1; int s = 0;
      for (long long k = 0; k < 20000000LL; k++) { if (*f == want) { s = 1; break; } }
      *seen = s; }); });
    q1.submit([&](sycl::handler& h) { h.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
      if (*seen) { if (rx1[i] != want * 7919u + (uint32_t)i[0]) { sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space> a(*stale); a.fetch_add(1); } } }); });
    CK(zeCommandListAppendMemoryCopy(cl, rx1, pay0, n * 4, nullptr, 0, nullptr));   // push A (payload)
    CK(zeCommandListAppendMemoryCopy(cl, fl1, fl0, 4, nullptr, 0, nullptr));        // push B (flag), same in-order list
    CK(zeCommandListHostSynchronize(cl, UINT64_MAX)); q1.wait();
    seen_n += *seen; if (*stale) stale_n++;
  }
  r.msg = fmt("trials=%d flag_seen=%d stale_payload_trials=%d", trials, seen_n, stale_n);
  zeCommandListDestroy(cl); free_all(); return r;
}
static Row row_kstore() {
  Row r; r.info = true; const size_t n = 1u << 20;
  uint32_t* peer = (uint32_t*)dalloc(1, n * 4); dfill(1, peer, 0xEE, n * 4);
  size_t bad = 0; std::string note;
  try {
    C[0].q->submit([&](sycl::handler& h) { h.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { peer[i] = (uint32_t)i[0] * 3u + 1u; }); }).wait();
    std::vector<uint32_t> back(n); d2h(1, back.data(), peer, n * 4);
    for (size_t i = 0; i < n; i++) if (back[i] != (uint32_t)i * 3u + 1u) bad++;
  } catch (const std::exception& e) { note = std::string(" exception=") + e.what(); bad = n; }
  r.msg = fmt("ok=%d bad_words=%zu%s", bad == 0 ? 1 : 0, bad, note.c_str()); free_all(); return r;
}

// ---------------------------------------------------------------- driver
static void run_row(const std::string& name, std::function<Row()> f) {
  Row r;
  try { r = f(); }
  catch (const std::exception& e) { r.pass = false; r.msg = std::string("error=") + e.what(); }
  const char* st = r.info && r.pass ? "INFO" : (r.pass ? "PASS" : "FAIL");
  g_res[name] = st;
  std::printf("MC-PROBE %s %s %s\n", name.c_str(), st, r.msg.c_str()); std::fflush(stdout);
  free_all();
}

// evt_l0 runs in a child process (`--only evt_l0`): a d1 wait that never resolves blocks every later d1 submission
// of the process that owns it, so it must not share a process with the other rows. The child prints its own line.
static void run_isolated(const std::string& name) {
  std::fflush(stdout);
  std::string only = name; char a0[] = "/proc/self/exe", a1[] = "--only";
  char* av[] = {a0, a1, &only[0], nullptr}; pid_t pid = 0; int st = 0;
  int e = posix_spawn(&pid, "/proc/self/exe", nullptr, nullptr, av, environ);
  if (e == 0 && waitpid(pid, &st, 0) == pid && WIFEXITED(st) && WEXITSTATUS(st) <= 1) { g_res[name] = WEXITSTATUS(st) == 0 ? "PASS" : "FAIL"; return; }
  g_res[name] = "FAIL";
  std::printf("MC-PROBE %s FAIL error=child spawn=%d status=0x%x\n", name.c_str(), e, (unsigned)st); std::fflush(stdout);
}

int main(int argc, char** argv) {
  std::string only; bool sweep = false;
  for (int i = 1; i < argc; i++) {
    if (!std::strcmp(argv[i], "--only") && i + 1 < argc) only = argv[++i];
    else if (!std::strcmp(argv[i], "--sweep")) sweep = true;
    else { std::fprintf(stderr, "usage: %s [--only <row>] [--sweep]\n", argv[0]); return 2; }
  }
  try { CK(zeInit(0)); setup(); }
  catch (const std::exception& e) { std::printf("MC-PROBE setup FAIL error=%s\n", e.what()); return 2; }
  const std::vector<std::pair<std::string, std::function<Row()>>> rows = {
    {"cap", row_cap}, {"lat", row_lat}, {"evt_l0", row_evt_l0}, {"evt_sycl_wait", row_evt_sycl_wait},
    {"evt_sycl_dep", row_evt_sycl_dep}, {"visible", row_visible}, {"host_sync", row_host_sync}, {"bidir", row_bidir},
    {"allreduce", row_allreduce}, {"allreduce_contended", row_allreduce_contended}, {"order", row_order}, {"kstore", row_kstore}};
  if (sweep) { run_row("sweep", row_sweep); return g_sweep_ok ? 0 : 1; }
  if (!only.empty()) {
    for (auto& r : rows) if (r.first == only) { run_row(r.first, r.second); return finish(g_res[only] == "FAIL" ? 1 : 0); }
    std::fprintf(stderr, "unknown row %s\n", only.c_str()); return 2;
  }
  for (auto& r : rows) { if (r.first == "evt_l0") run_isolated(r.first); else run_row(r.first, r.second); }
  bool m1 = true; for (const char* k : {"evt_l0", "evt_sycl_wait", "evt_sycl_dep", "visible"}) if (g_res[k] != "PASS") m1 = false;
  bool compute = g_lat8k[0] > 0 && g_lat8k[1] > 1.5 * g_lat8k[0];
  std::printf("MC-PROBE-SUMMARY m1=%s engine=%s\n", m1 ? "yes" : "no", compute ? "compute" : "copy");
  int rc = 0; for (const char* k : {"cap", "bidir", "allreduce", "allreduce_contended"}) if (g_res[k] == "FAIL") rc = 1;
  return finish(rc);
}
