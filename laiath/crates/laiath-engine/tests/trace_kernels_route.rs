// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! δ-3.l route-assertion test scaffolding (Task 05-04, commit 1).
//!
//! ## Contract under test
//!
//! When `laiath-api` boots with a Q4_0 GGUF and dispatches through
//! `EngineRootRef`, the request path MUST land in
//! `laiath_engine::*` (the engine cdylib) and exercise the
//! int4 kernel family — not the default Q4_K_M path. The
//! `LAIATH_TRACE_KERNELS=1` environment variable activates a
//! per-dispatch trace inside the worker; this test asserts:
//!
//! 1. At least one `laiath_esimd_dequant_matvec_q4_0_*` dispatch is
//!    recorded (proves the int4 path is live).
//! 2. ZERO `laiath_esimd_dequant_matvec_q4_k_*` /
//!    `laiath_esimd_dequant_matvec_q5_k_*` /
//!    `laiath_esimd_dequant_matvec_q6_k_*` dispatches are recorded
//!    (proves the default Q4_K_M / Q5_K / Q6_K path is NOT
//!    cross-routed).
//!
//! This defends against worker mis-routing — i.e. the int4-pure cdylib
//! accidentally calling into a default forward helper that drags in
//! Q4_K kernels. Per DT-002 (verification-evidence rule), this
//! is the structural test that proves the int4-pure cdylib's separate
//! existence is functionally meaningful, not just a Cargo-feature
//! relabel.
//!
//! ## Status (commit 1: SCAFFOLDING ONLY)
//!
//! The test below is `#[ignore]`d. The real assertions land in
//! commit 4 (δ-3.h) when the worker body in
//! `laiath-engine/src/worker.rs::run_inner` is wired to
//! call into `laiath_engine_base::*` for real generation. The
//! scaffolding is checked in here so the file exists with the right
//! name and the contract is documented in source form ahead of the
//! wiring — reviewers can read this file as the spec for what
//! commit 4 must deliver.
//!
//! See `.laiath/tasks/05-04-05-04-delta3-engine-dll-flip/plan.md`
//! §Recommended Commit Ordering Commit 1 (δ-3.l scaffolding) and
//! Commit 6 (δ-3.l enabled) for the full lifecycle.

#![cfg(test)]

use std::sync::atomic::{AtomicUsize, Ordering};

/// Per-kernel dispatch counter. Commit 4 wires worker `run_inner` to
/// increment the counter for the kernel family it dispatches when
/// `LAIATH_TRACE_KERNELS=1` is set. The counter is process-global so
/// the test must reset it between runs (see `reset_trace()`).
///
/// Commit 1 leaves these as zeroed atomics — no producer increments
/// them yet. The test below reads them after a no-op `engine_open` /
/// `engine_close` cycle and asserts nothing about their values
/// (the assertion lands in commit 4).
pub static TRACE_Q4_0_DISPATCHES: AtomicUsize = AtomicUsize::new(0);
pub static TRACE_Q4_K_DISPATCHES: AtomicUsize = AtomicUsize::new(0);
pub static TRACE_Q5_K_DISPATCHES: AtomicUsize = AtomicUsize::new(0);
pub static TRACE_Q6_K_DISPATCHES: AtomicUsize = AtomicUsize::new(0);
pub static TRACE_Q8_0_DISPATCHES: AtomicUsize = AtomicUsize::new(0);

fn reset_trace() {
    TRACE_Q4_0_DISPATCHES.store(0, Ordering::SeqCst);
    TRACE_Q4_K_DISPATCHES.store(0, Ordering::SeqCst);
    TRACE_Q5_K_DISPATCHES.store(0, Ordering::SeqCst);
    TRACE_Q6_K_DISPATCHES.store(0, Ordering::SeqCst);
    TRACE_Q8_0_DISPATCHES.store(0, Ordering::SeqCst);
}

/// δ-3.l route-assertion: int4-pure cdylib MUST dispatch only Q4_0
/// kernels (no cross-routing into Q4_K/Q5_K/Q6_K).
///
/// IGNORED until commit 4 (δ-3.h) wires the worker bodies. When this
/// test is enabled it must:
///   1. Set `LAIATH_TRACE_KERNELS=1` for the worker process
///      (the worker is the one that increments the counters).
///   2. Build a small `REngineRequest` with a short prompt + 4 max
///      decode tokens.
///   3. `engine_open` → drain `engine_poll_event` until terminal →
///      `engine_close`.
///   4. Read TRACE_Q4_0_DISPATCHES.load(SeqCst) > 0.
///   5. Read TRACE_{Q4_K,Q5_K,Q6_K}_DISPATCHES.load(SeqCst) == 0
///      for each. Q8_0 may be > 0 (laiath-engine-base SOA conversion
///      retains Q8_0 for some non-MoE layers) — that is allowed.
///
/// The wiring contract for commit 4: each worker calls
/// `LAIATH_TRACE_KERNELS_RECORD!(<family>)` immediately before
/// invoking the SYCL kernel; the macro is a no-op when the env var
/// is unset, and `TRACE_*_DISPATCHES.fetch_add(1, AcqRel)` when it
/// is set. The macro lives in `laiath-engine-base` (since both
/// cdylibs need it).
#[test]
#[ignore = "δ-3.l scaffolding only; real assertions land in commit 4 (δ-3.h)"]
fn int4_pure_routes_to_q4_0_kernels_only() {
    reset_trace();

    // commit 4 fills in:
    //   std::env::set_var("LAIATH_TRACE_KERNELS", "1");
    //   let req = build_test_request("hello", 4);
    //   let h = engine_open(&req).expect("open");
    //   loop { match engine_poll_event(&h, 5_000) { Done(_) => break, _ => {} } }
    //   engine_close(h);
    //
    //   assert!(TRACE_Q4_0_DISPATCHES.load(SeqCst) > 0,
    //           "expected at least one Q4_0 dispatch under int4-pure");
    //   assert_eq!(TRACE_Q4_K_DISPATCHES.load(SeqCst), 0,
    //           "int4-pure must not cross-route to Q4_K kernels");
    //   assert_eq!(TRACE_Q5_K_DISPATCHES.load(SeqCst), 0,
    //           "int4-pure must not cross-route to Q5_K kernels");
    //   assert_eq!(TRACE_Q6_K_DISPATCHES.load(SeqCst), 0,
    //           "int4-pure must not cross-route to Q6_K kernels");

    // commit 1: scaffolding placeholder so the file compiles.
    let _ = (
        TRACE_Q4_0_DISPATCHES.load(Ordering::SeqCst),
        TRACE_Q4_K_DISPATCHES.load(Ordering::SeqCst),
        TRACE_Q5_K_DISPATCHES.load(Ordering::SeqCst),
        TRACE_Q6_K_DISPATCHES.load(Ordering::SeqCst),
        TRACE_Q8_0_DISPATCHES.load(Ordering::SeqCst),
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
