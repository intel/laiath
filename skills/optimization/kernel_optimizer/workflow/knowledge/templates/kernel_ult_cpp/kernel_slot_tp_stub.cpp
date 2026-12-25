// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ============================================================================
// kernel_slot.cpp (TP variant) — THE ONLY MUTABLE FILE OF A TP GOLDEN ULT BUILD
// ============================================================================
// Stub for contracts with platform.tp, built against ult_framework_tp.cpp
// (materialized as ult_framework.cpp). Copy it to kernel_slot.cpp and fill
// in the bodies. Contract with the framework (read its header first):
//
//   * ONE PROCESS PER RANK, as in serving: every function below runs in rank
//     `rank`'s own process, on its own card, with its own in-order queue q.
//   * kernel_slot_tp_alloc_intermediates(q, rank, world) runs once before
//     warmup on every rank. Get cross-rank buffers (mailboxes, flags) with
//     ult_tp_alloc_symmetric(bytes, peers) -- collective, same calls in the
//     same order on every rank; peers[rank] is your buffer, peers[s] rank s's
//     buffer mapped through Level Zero IPC. Keep them in statics. Private
//     scratch: sycl::malloc_device on q as usual.
//   * kernel_slot_tp_run(q, rank, world, dev_ptrs, n) is ONE call of the
//     module on THIS rank: dev_ptrs[0..ULT_N_IN-1] are this rank's inputs
//     (its shards / the replicated tensors), dev_ptrs[ULT_N_IN..] its outputs
//     (an output with inplace_of IS its input's buffer). Launch on q, no host
//     waits, no allocation.
//   * Cross-rank data moves by STORES into the receiving rank's buffer
//     (peers[s]); poll your OWN buffer. The framework's start-up check prints
//     whether peer loads work (ULT_TP_IPC ... load=); do not rely on them.
//     Tag every cross-rank word with the call's epoch (tag in the data word,
//     no clearing, see in-kernel-p2p-allreduce/references/protocol.md) and
//     bound every wait (spin limit + fail flag): a missing peer must fail the
//     call, not hang the box.
//   * Sum partials in the same order on every rank (e.g. rank 0's first):
//     replicated outputs must be byte-identical across ranks.
//   * kernel.capture_safe: per-call values (epochs, parity) live in device
//     memory and the kernel advances them -- not host arguments.
//   * fusion_scope 'one_kernel' means ONE kernel launch per rank per call,
//     'mega' (kernel.mega / kernel.mono) at most kernel.max_kernels_per_call
//     (default 8), every queue counted by workflow/tools/count_launches.py --
//     an epoch bump in an extra single_task, or a memset of the mailbox, is an
//     extra launch.
//   * A working TP2 example (row-parallel GEMV + in-kernel all-reduce, one
//     kernel per rank) is multi-gpu-tp-kernel-testing/assets/tp2_gemv_allreduce_slot.cpp.
// ============================================================================

#include <sycl/sycl.hpp>
#include "ult_config.h"

void kernel_slot_tp_run(sycl::queue& q, int rank, int world, void** dev_ptrs, int n) {
  // ---- EMPTY STUB: launch this rank's part of the module on q ----
  (void)q; (void)rank; (void)world; (void)dev_ptrs; (void)n;
}

int kernel_slot_tp_alloc_intermediates(sycl::queue& q, int rank, int world) {
  // ---- EMPTY STUB: ult_tp_alloc_symmetric(...) for mailboxes; return how many ----
  (void)q; (void)rank; (void)world;
  return 0;
}

void kernel_slot_tp_free_intermediates(sycl::queue& q, int rank, int world) {
  (void)q; (void)rank; (void)world;
}
