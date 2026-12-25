// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Compile check for handoff.hpp (built with -fsyntax-only by build.sh).
#include "handoff.hpp"
int main() {
  sycl::queue q;
  uint32_t* c = sycl::malloc_device<uint32_t>(64, q);
  const uint32_t call = 1;
  q.parallel_for(sycl::nd_range<1>(32 * 512, 512), [=](sycl::nd_item<1> it) {
    handoff::signal(it, c);
    handoff::wait_for(it, c, 32u * call);
    handoff::wg_bar(it.get_group());
    (void)handoff::uc_load32(c + 16);
  });
  q.wait();
}
