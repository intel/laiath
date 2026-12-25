// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Cost of a cross-WG hand-off inside one resident kernel (32 WG x 512, 256 GRF on a 32-Xe-core B70):
// nsync = 0 / 10 / 100 hand-offs per launch (release fence + barrier + counter fetch_add, lid0 polls
// until 32*k arrivals). Per hand-off cost = (t(100) - t(0)) / 100. All WGs arrive together here, so
// this is the floor; in a real kernel the wait also absorbs the slowest WG of the previous stage.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdio>
#include <chrono>
namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;
using cref = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>;
int main(){
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
  uint32_t* c = sycl::malloc_device<uint32_t>(64*16, q); q.memset(c,0,64*16*4).wait();
  for (int nsync : {0, 10, 100}) {
    uint32_t call = 0;
    auto launch=[&](){ uint32_t cl = ++call; q.submit([&](sycl::handler& h){
      syclex::properties props{intelex::grf_size<256>};
      h.parallel_for(sycl::nd_range<1>(32*512,512), props, [=](sycl::nd_item<1> it)[[sycl::reqd_sub_group_size(16)]]{
        for (int k=0;k<nsync;++k){
          uint32_t* cc = c + (k%8)*16;
          sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
          sycl::group_barrier(it.get_group());
          if (it.get_local_linear_id()==0) cref(*cc).fetch_add(1u, sycl::memory_order::release);
          uint32_t target = 32u * ((cl-1)*((nsync+7-(k%8))/8) + (k/8) + 1);
          if (it.get_local_linear_id()==0) while (cref(*cc).load(sycl::memory_order::relaxed) < target) {}
          sycl::group_barrier(it.get_group());
          sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
        }
      });});};
    q.memset(c,0,64*16*4).wait(); call=0;
    for(int i=0;i<5;i++) launch(); q.wait();
    auto t0=std::chrono::steady_clock::now(); for(int i=0;i<200;i++) launch(); q.wait();
    double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count()/200;
    printf("nsync=%d: %.2f us per launch\n", nsync, us);
  }
}
