// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
// TP2 in-kernel all-reduce stress test with three transports; run it and use whichever passes on the platform.
//   p2p     : mailbox in each GPU's device memory, shared by IPC handle (needs P2P); poll own memory with atomics
//   hostipc : mailbox in host USM allocated by rank 0, shared by IPC handle (no P2P); uncached LSC send / poll
//   memfd   : mailbox in a memfd page, each process imports its mapping with zexDriverImportExternalPointer
//             (no P2P); uncached LSC send / poll
// Each all-reduce sends `words` fp32 values as 8 B words [tag16|hi16][tag16|lo16] into a parity slot, polls the
// peer's words, adds in fixed order (rank0 + rank1) and checks every element against the exact expected sum.
// Usage: tp2_allreduce_transports <p2p|hostipc|memfd> [words=2048] [iters=100000] [gpuA=0] [gpuB=1]
// Build: icpx -fsycl -O2 -std=c++20 tp2_allreduce_transports.cpp -o tp2_allreduce_transports -lze_loader
//        (without level_zero/ze_api.h the memfd transport is left out and -lze_loader is not needed)
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/ipc_memory.hpp>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#if __has_include(<level_zero/ze_api.h>)
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#define HAVE_ZE 1
#endif
namespace ipc = sycl::ext::oneapi::experimental::ipc_memory;
using u64 = uint64_t;
typedef uint64_t v4 __attribute__((ext_vector_type(4)));  // the register type inline vISA accepts

inline void uc_store4(u64* p, v4 v) {
#if defined(__SYCL_DEVICE_ONLY__)
  const u64 a = reinterpret_cast<u64>(p);
  asm volatile("{\n lsc_store.ugm.uc.uc (M1, 16) flat[%0]:a64 %1:d64x4\n}\n" : : "rw"(a), "rw"(v) : "memory");
#else
  (void)p; (void)v;
#endif
}
inline v4 uc_load4(const u64* p) {
  v4 v;
#if defined(__SYCL_DEVICE_ONLY__)
  const u64 a = reinterpret_cast<u64>(p);
  asm volatile("{\n lsc_load.ugm.uc.uc (M1, 16) %0:d64x4 flat[%1]:a64\n}\n" : "=rw"(v) : "rw"(a) : "memory");
#else
  (void)p;
#endif
  return v;
}
inline v4 at_load4(u64* p) {  // device-memory mailbox: inbound P2P writes may not refresh L2, so atomic loads
  v4 v;
  for (int k = 0; k < 4; ++k)
    v[k] = sycl::atomic_ref<u64, sycl::memory_order::relaxed, sycl::memory_scope::system,
                            sycl::access::address_space::global_space>(p[k]).load();
  return v;
}

static std::vector<sycl::device> gpus() {
  std::vector<sycl::device> v;
  for (auto& p : sycl::platform::get_platforms())
    if (p.get_backend() == sycl::backend::ext_oneapi_level_zero)
      for (auto& d : p.get_devices(sycl::info::device_type::gpu)) v.push_back(d);
  return v;
}
static void send_handle(int sock, const std::vector<std::byte>& h) {  // the handle starts with a dmabuf fd
  int fd; memcpy(&fd, h.data(), 4);
  uint32_t n = h.size();
  char cbuf[CMSG_SPACE(sizeof(int))] = {};
  iovec iov[2] = {{&n, 4}, {(void*)h.data(), h.size()}};
  msghdr m{}; m.msg_iov = iov; m.msg_iovlen = 2; m.msg_control = cbuf; m.msg_controllen = sizeof cbuf;
  cmsghdr* c = CMSG_FIRSTHDR(&m); c->cmsg_level = SOL_SOCKET; c->cmsg_type = SCM_RIGHTS; c->cmsg_len = CMSG_LEN(sizeof(int));
  memcpy(CMSG_DATA(c), &fd, sizeof(int));
  if (sendmsg(sock, &m, 0) < 0) { perror("sendmsg"); exit(3); }
}
static std::vector<std::byte> recv_handle(int sock) {
  uint32_t n = 0; std::vector<std::byte> h(256);
  char cbuf[CMSG_SPACE(sizeof(int))] = {};
  iovec iov[2] = {{&n, 4}, {h.data(), h.size()}};
  msghdr m{}; m.msg_iov = iov; m.msg_iovlen = 2; m.msg_control = cbuf; m.msg_controllen = sizeof cbuf;
  if (recvmsg(sock, &m, 0) <= 0 || !CMSG_FIRSTHDR(&m)) { fprintf(stderr, "no handle from the peer\n"); exit(3); }
  h.resize(n);
  int fd; memcpy(&fd, CMSG_DATA(CMSG_FIRSTHDR(&m)), sizeof(int));
  memcpy(h.data(), &fd, 4);
  return h;
}

// iterations [first, first + n): every work-item owns 4 words; region layout: 2 parity slots of `words` words
template <bool UC>
void allreduce(sycl::queue& q, u64* mine, u64* theirs, int words, u64 first, int n, int rank, int* err, u64* wrong) {
  const u64 cap = 3000000;  // polls before giving up
  const bool corrupt = rank == 1 && getenv("CORRUPT");  // negative control: one wrong value, once
  q.parallel_for(sycl::nd_range<1>(words / 4, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
     auto sg = it.get_sub_group();
     const size_t w0 = it.get_global_id(0) * 4;
     u64 bad = 0;
     for (u64 i = first; i < first + n; ++i) {
       const size_t slot = (i & 1) * words + w0;
       const u64 t = i & 0xffff;
       v4 out;
       for (int k = 0; k < 4; ++k) {
         const float x = (float)(rank * 100000 + (int)(i % 997) * 7 + (int)((w0 + k) % 1013));
         const uint32_t b = sycl::bit_cast<uint32_t>(corrupt && i == 100 && w0 == 0 && k == 1 ? x + 1.f : x);
         out[k] = (t << 48) | ((u64)(b >> 16) << 32) | (t << 16) | (b & 0xffffu);
       }
       uc_store4(theirs + slot, out);
       v4 in;
       u64 polls = 0;
       for (;;) {
         if constexpr (UC) in = uc_load4(mine + slot);
         else in = at_load4(mine + slot);
         bool all = true;
         for (int k = 0; k < 4; ++k) all &= (in[k] >> 48) == t && ((in[k] >> 16) & 0xffff) == t;
         if (sycl::all_of_group(sg, all)) break;
         if (sycl::any_of_group(sg, ++polls > cap)) { *err = 1; return; }
       }
       for (int k = 0; k < 4; ++k) {
         const float peer = sycl::bit_cast<float>((uint32_t)(((in[k] >> 32) << 16) | (in[k] & 0xffffu)));
         const int base = (int)(i % 997) * 7 + (int)((w0 + k) % 1013);
         const float me = (float)(rank * 100000 + base);
         const float sum = rank == 0 ? me + peer : peer + me;
         bad += sum != (float)(100000 + 2 * base);
       }
     }
     if (bad) sycl::atomic_ref<u64, sycl::memory_order::relaxed, sycl::memory_scope::device,
                               sycl::access::address_space::global_space>(*wrong).fetch_add(bad);
   }).wait();
}

int main(int argc, char** argv) {
  if (argc < 2) { puts("usage: tp2_allreduce_transports <p2p|hostipc|memfd> [words] [iters] [gpuA] [gpuB]"); return 2; }
  const std::string mode = argv[1];
  const int words = argc > 2 ? atoi(argv[2]) : 2048, iters = argc > 3 ? atoi(argv[3]) : 100000;
  const int a = argc > 4 ? atoi(argv[4]) : 0, b = argc > 5 ? atoi(argv[5]) : 1;
  if (words % 64 || words < 64) { puts("words must be a multiple of 64"); return 2; }
  setvbuf(stdout, nullptr, _IONBF, 0);
  const size_t region = 2 * (size_t)words;                    // u64 words one rank writes
  const size_t bytes = (2 * region * 8 + 4095) / 4096 * 4096;  // host page: both regions
  int sv[2]; socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
  const int mfd = memfd_create("allreduce_mailbox", 0);
  if (mfd < 0 || ftruncate(mfd, bytes) < 0) { perror("memfd"); return 2; }
  pid_t pid = fork();  // before any SYCL call
  const int rank = pid == 0 ? 1 : 0, sock = sv[rank];
  close(sv[1 - rank]);  // so that a dead peer gives EOF, not a hang
  alarm(150);           // never leave a spinning orphan on a GPU
  auto sync = [&] { char c = 1; if (write(sock, &c, 1) != 1 || read(sock, &c, 1) != 1) exit(3); };
  int status = 0;
  try {
    auto g = gpus();
    sycl::device dev = g.at(rank ? b : a);
    sycl::context ctx(dev);
    sycl::queue q(ctx, dev, sycl::property::queue::in_order());
    u64 *mine = nullptr, *theirs = nullptr;
    if (mode == "p2p") {
      mine = sycl::malloc_device<u64>(region, dev, ctx);
      q.memset(mine, 0, region * 8).wait();
      auto h = ipc::get(mine, ctx);
      send_handle(sock, h.data());
      theirs = (u64*)ipc::open(recv_handle(sock), ctx, dev);
    } else if (mode == "hostipc") {
      u64* page;
      if (rank == 0) {
        page = sycl::malloc_host<u64>(bytes / 8, ctx);
        memset(page, 0, bytes);
        auto h = ipc::get(page, ctx);
        send_handle(sock, h.data());
      } else {
        page = (u64*)ipc::open(recv_handle(sock), ctx, dev);
      }
      mine = page + (1 - rank) * region;
      theirs = page + rank * region;
    } else if (mode == "memfd") {
#if defined(HAVE_ZE)
      u64* page = (u64*)mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
      ze_driver_handle_t drv = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev.get_platform());
      ze_result_t (*imp)(ze_driver_handle_t, void*, size_t) = nullptr;
      zeDriverGetExtensionFunctionAddress(drv, "zexDriverImportExternalPointer", (void**)&imp);
      if (!imp || imp(drv, page, bytes) != ZE_RESULT_SUCCESS) throw std::runtime_error("import of the memfd page failed");
      mine = page + (1 - rank) * region;
      theirs = page + rank * region;
#else
      throw std::runtime_error("built without level_zero/ze_api.h");
#endif
    } else {
      throw std::runtime_error("unknown transport " + mode);
    }
    int* err = sycl::malloc_host<int>(1, ctx);
    u64* wrong = sycl::malloc_shared<u64>(1, dev, ctx);
    *err = 0; *wrong = 0;
    auto run = [&](u64 first, int n) {
      if (mode == "p2p") allreduce<false>(q, mine, theirs, words, first, n, rank, err, wrong);
      else allreduce<true>(q, mine, theirs, words, first, n, rank, err, wrong);
    };
    sync();
    run(1, 4);  // warm-up (JIT); iteration numbers start at 1 so that a zeroed word matches no tag
    sync();
    u64 next = 5;
    const auto t0 = std::chrono::steady_clock::now();
    for (int done = 0; done < iters && !*err; done += 1000) {
      const int n = iters - done < 1000 ? iters - done : 1000;
      run(next, n);
      next += n;
    }
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    status = *err || *wrong;
    printf("[rank %d] %-7s words %5d (%5.1f KB per direction), %d all-reduces: %s, wrong values %llu, %.2f us each\n", rank,
           mode.c_str(), words, words * 8 / 1024.0, iters, *err ? "TIMEOUT" : "done", (unsigned long long)*wrong,
           *err ? 0.0 : us);
  } catch (std::exception& e) {
    printf("[rank %d] %s FAILED: %s\n", rank, mode.c_str(), e.what());
    status = 1;
  }
  if (pid == 0) _exit(status);
  close(sock);
  int cs = 0; waitpid(pid, &cs, 0);
  status |= WIFEXITED(cs) ? WEXITSTATUS(cs) : 1;
  printf("RESULT %s words %d: %s\n", mode.c_str(), words, status ? "FAIL" : "PASS");
  return status;
}
