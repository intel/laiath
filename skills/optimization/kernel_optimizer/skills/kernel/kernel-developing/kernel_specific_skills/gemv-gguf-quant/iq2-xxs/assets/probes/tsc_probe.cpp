// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// does %tsc work in ESIMD and SYCL inline vISA?
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>
#include <cstdio>
using namespace sycl;
using namespace sycl::ext::intel::esimd;
int main() {
  queue q;
  uint32_t* o = malloc_shared<uint32_t>(64, q);
  q.parallel_for(nd_range<1>(16, 16), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    uint32_t a = 0, b = 0;
    float x = it.get_local_id(0);
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("mov (M1, 16) %0(0,0)<1> %%tsc(0,0)<0;1,0>\n" : "=rw"(a));
    for (int i = 0; i < 100; i++) x = x * 1.0001f + 0.5f;
    asm volatile("mov (M1, 16) %0(0,0)<1> %%tsc(0,0)<0;1,0>\n" : "=rw"(b) : "rw"(x));
#endif
    o[it.get_local_id(0)] = b - a;
    o[16 + it.get_local_id(0)] = (uint32_t)x;
  }).wait();
  q.parallel_for(nd_range<1>(1, 1), [=](nd_item<1> it) SYCL_ESIMD_KERNEL {
    simd<uint32_t, 4> a = 0, b = 0;
#ifdef __SYCL_DEVICE_ONLY__
    __asm__ volatile("mov (M1_NM, 4) %0 %%tsc(0,0)<1;1,0>\n" : "=rw"(a.data_ref()));
#endif
    simd<float, 16> x(0, 1);
    for (int i = 0; i < 100; i++) x = x * 1.0001f + 0.5f;
#ifdef __SYCL_DEVICE_ONLY__
    __asm__ volatile("mov (M1_NM, 4) %0 %%tsc(0,0)<1;1,0>\n" : "=rw"(b.data_ref()) : "rw"(x.data_ref()));
#endif
    simd<uint32_t, 16> r = 0;
    r.select<4, 1>(0) = b - a;
    r.select<4, 1>(4) = a;
    block_store<uint32_t, 16>(o + 32, r);
  }).wait();
  printf("sycl dt lane0..3: %u %u %u %u\n", o[0], o[1], o[2], o[3]);
  printf("esimd dt: %u %u %u %u  a: %u %u\n", o[32], o[33], o[34], o[35], o[36], o[37]);
}
