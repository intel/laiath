// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ============================================================================
// kernel_slot.cpp — THE ONLY MUTABLE FILE IN A GOLDEN ULT BUILD
// ============================================================================
// This is the stub template. Agents COPY it into their own scratch and turn
// the stub into the real kernel solution. The framework (ult_framework.cpp)
// and ult_config.h are read-only — never edit them.
//
// Contract with the framework:
//   * kernel_slot_run(q, dev_ptrs, n) is called once per timed iteration on
//     the run's in-order queue. dev_ptrs order = inputs[0..ULT_N_IN-1] then
//     outputs[0..ULT_N_OUT-1] (sizes in ult_config.h). Inputs are already
//     H2D; the solution must leave results in the output buffer(s) by the
//     time it returns. Use the in-order queue for all launches; no host-side
//     waits inside (the framework owns the q.wait() timing boundaries).
//   * A solution MAY be a multi-phase pipeline (several kernels launched in
//     order inside kernel_slot_run) — the framework is phase-transparent.
//   * Intermediate buffers (scratch carriers between phases) MUST NOT be
//     allocated inside kernel_slot_run. Allocate them in
//     kernel_slot_alloc_intermediates (called once, before warmup) and free
//     them in kernel_slot_free_intermediates (called once, after outputs are
//     read back). Intermediate requirements legitimately DIFFER between
//     optimization attempts — that is exactly why these hooks live in the
//     mutable file.
//   * Multi-phase solutions: each phase body is its own exported
//     <kernel.name>__phase<i> symbol (plain C linkage, one q.submit(...)
//     .wait() each); kernel_slot_run calls them in order. Profile builds
//     (build.bat flavor=profile) time the whole pipeline — per-phase
//     attribution comes from VTune's -group-by=computing-task export, which
//     splits one collect per kernel symbol. There is NO per-phase build
//     variant; the slot needs no ULT_PROFILE_PHASE-style conditional code.
//     See README's "Multi-phase authorship + per-phase profiling".
//
// Who puts what here:
//   * benchmark_agent — two cases:
//       - baseline IS already SYCL/SYCL-ESIMD: place the existing baseline
//         kernel into kernel_slot_run (+ hooks if it needs intermediates);
//         benchmark_agent then runs the golden ULT as the baseline's own
//         func+perf measurement.
//       - baseline is anything else (PyTorch op, other-language kernel,
//         future pipeline): leave the bodies EMPTY (ULT_EMPTY_STUB=1 build)
//         — the golden ULT only needs to compile and run; the baseline is
//         measured via benchmark_agent's own pipeline-specific path.
//   * impl_agent / verify_agent — replace the bodies with the candidate
//     solution (same contract as the baseline-kernel case above).
// ============================================================================

#include <sycl/sycl.hpp>
#include "ult_config.h"

// One timed iteration: launch ALL phase kernels this solution needs.
void kernel_slot_run(sycl::queue& q, void** dev_ptrs, int n) {
  // ---- EMPTY STUB: replace this body with the real kernel solution -------
  // Example of what the real body looks like (impl_agent fills this in from
  // the candidate's ffi_signature):
  //
  //   float* q_in       = static_cast<float*>(dev_ptrs[0]);
  //   uint8_t* k_packed = static_cast<uint8_t*>(dev_ptrs[1]);
  //   ...
  //   float* output     = static_cast<float*>(dev_ptrs[ULT_N_IN]);
  //   // multi-phase example: phase0 then phase1, intermediates from the
  //   // alloc hook below, all on the in-order queue, no host waits:
  //   q.submit([&](sycl::handler& h) { h.parallel_for(..., [=](auto it) [[intel::sycl_explicit_simd]] { ... }); });
  //   q.submit([&](sycl::handler& h) { h.parallel_for(..., [=](auto it) [[intel::sycl_explicit_simd]] { ... }); });
  //   // multi-phase: call each exported <kernel.name>__phase<i> symbol in
  //   // order, the SAME code the profile build runs — no #ifdefs needed.
  //   kernel_<name>__phase0(q, dev_ptrs);
  //   kernel_<name>__phase1(q, dev_ptrs);
  (void)q; (void)dev_ptrs; (void)n;
}

// Allocate intermediate buffers this solution needs (multi-phase scratch).
// Called ONCE by the framework before warmup. Return the number allocated
// (0 = none). Store the pointers somewhere the run/free can reach — a
// file-static vector is the convention:
//   static std::vector<void*> g_inter;
//   g_inter.push_back(sycl::malloc_device(bytes, q));
// MUST NOT touch in/out buffers (the framework owns those, in sweep copies).
int kernel_slot_alloc_intermediates(sycl::queue& q) {
  // ---- EMPTY STUB: return 0 when the solution needs no intermediates ----
  (void)q;
  return 0;
}

// Free whatever kernel_slot_alloc_intermediates allocated. Called ONCE by
// the framework after outputs are read back (before it frees in/out).
void kernel_slot_free_intermediates(sycl::queue& q) {
  // ---- EMPTY STUB: loop over g_inter and sycl::free each ----
  (void)q;
}
