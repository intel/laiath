// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Process-exit quiesce gate for engine background threads.
//!
//! The engine runs GPU work on detached threads (the `laiath-engine-driver`
//! thread, plus helper threads it spawns) that are never joined: the api
//! returns from `main` while they are still alive. On Linux, `exit()` then runs
//! the C++ static destructors of `liblaiath_kernels.so` (e.g. the
//! `g_usm_tracker` map that `laiath_gpu_free` updates) and the SYCL runtime
//! teardown while those threads keep running. A driver thread that is still
//! dropping a finished request's GPU buffers (`finalize` drops the slot AFTER
//! sending `Done`, so the client already has its response) then walks freed
//! memory: SIGSEGV in `laiath_gpu_free`, or glibc `corrupted size vs.
//! prev_size`.
//!
//! Threads that touch the GPU runtime hold an [`ActiveGuard`] while they work.
//! An `atexit` handler, registered on the first [`enter`], closes the gate,
//! waits for every active guard to drop, and from then on blocks any thread
//! that tries to start new work. Handlers and static destructors run in
//! reverse order of registration, so it runs before the destructors of
//! statics the kernels library constructed earlier (the global
//! `g_usm_tracker`). It does NOT run before the destructor of a function-local
//! static that is first initialised after this registration; such a static is
//! torn down first.
//!
//! Windows needs none of this: `ExitProcess` terminates the other threads
//! before DLL static destructors run, so the handler is not installed there.

use std::sync::{Condvar, Mutex};
use std::time::Duration;

/// Upper bound on how long process exit waits for in-flight engine work.
#[cfg(unix)]
const EXIT_WAIT: Duration = Duration::from_secs(10);

struct GateState {
    active: usize,
    closed: bool,
}

pub(crate) struct ExitGate {
    state: Mutex<GateState>,
    cv: Condvar,
}

impl ExitGate {
    pub(crate) const fn new() -> Self {
        Self {
            state: Mutex::new(GateState { active: 0, closed: false }),
            cv: Condvar::new(),
        }
    }

    /// Mark one unit of GPU-touching work as in flight. Blocks forever once
    /// the gate is closed (the process is exiting).
    fn enter(&self) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while s.closed {
            s = self.cv.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        s.active += 1;
    }

    fn leave(&self) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.active = s.active.saturating_sub(1);
        self.cv.notify_all();
    }

    /// Close the gate and wait until at most `own_held` guards remain (the
    /// guards held by the calling thread itself, which cannot drop while it
    /// waits). Returns `true` if the work drained within `timeout`.
    #[cfg_attr(not(unix), allow(dead_code))]
    pub(crate) fn quiesce(&self, own_held: usize, timeout: Duration) -> bool {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.closed = true;
        let (s, res) = self
            .cv
            .wait_timeout_while(s, timeout, |s| s.active > own_held)
            .unwrap_or_else(|e| e.into_inner());
        drop(s);
        !res.timed_out()
    }
}

static GATE: ExitGate = ExitGate::new();

thread_local! {
    /// Guards held by the current thread (so an `exit()` called from a
    /// guarded thread does not wait on itself).
    static HELD: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// RAII marker for in-flight GPU work; see the module docs.
pub(crate) struct ActiveGuard(());

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        let _ = HELD.try_with(|h| h.set(h.get().saturating_sub(1)));
        GATE.leave();
    }
}

/// Enter the exit gate (installing the `atexit` handler on first use).
pub(crate) fn enter() -> ActiveGuard {
    install();
    GATE.enter();
    let _ = HELD.try_with(|h| h.set(h.get() + 1));
    ActiveGuard(())
}

fn install() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        unsafe extern "C" {
            fn atexit(cb: extern "C" fn()) -> i32;
        }
        // SAFETY: registering a plain `extern "C"` callback with libc; the
        // callback only touches statics that are never destroyed.
        let _ = unsafe { atexit(at_exit) };
    });
}

extern "C" fn at_exit() {
    #[cfg(unix)]
    {
        let own = HELD.try_with(|h| h.get()).unwrap_or(0);
        if !GATE.quiesce(own, EXIT_WAIT) {
            eprintln!(
                "[laiath] exit: engine work still in flight after {}s; continuing teardown",
                EXIT_WAIT.as_secs()
            );
        }
    }
    // C-ECHO-RV: final rotated-verify route counts (the driver reads the last
    // counts line). Windows has no quiesce, but the DLL's atexit chain runs at
    // DLL_PROCESS_DETACH, so this still fires there.
    #[cfg(feature = "sycl")]
    laiath_engine_base::model::forward::qwen::verify::rot_verify_dump_counts();
}

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL": process-exit teardown gate, no workload coupling.
    use super::ExitGate;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn enter_guard_tracks_thread_local_held_count() {
        // The public `enter()` path: the calling thread's HELD count is what
        // `at_exit` passes as `own_held`, so it must follow guard lifetime.
        let base = super::HELD.with(|h| h.get());
        let a = super::enter();
        let b = super::enter();
        assert_eq!(super::HELD.with(|h| h.get()), base + 2);
        drop(a);
        assert_eq!(super::HELD.with(|h| h.get()), base + 1);
        drop(b);
        assert_eq!(super::HELD.with(|h| h.get()), base);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn quiesce_returns_immediately_when_idle() {
        let g = ExitGate::new();
        g.enter();
        g.leave();
        assert!(g.quiesce(0, Duration::from_secs(5)));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn quiesce_waits_for_active_work_on_another_thread() {
        let g = Arc::new(ExitGate::new());
        g.enter();
        let g2 = Arc::clone(&g);
        let t0 = Instant::now();
        let worker = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            g2.leave();
        });
        assert!(g.quiesce(0, Duration::from_secs(5)));
        assert!(t0.elapsed() >= Duration::from_millis(150));
        assert!(worker.join().is_ok(), "joined thread panicked");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn quiesce_ignores_guards_held_by_the_calling_thread() {
        let g = ExitGate::new();
        g.enter();
        let t0 = Instant::now();
        assert!(g.quiesce(1, Duration::from_secs(5)));
        assert!(t0.elapsed() < Duration::from_secs(1));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn quiesce_times_out_on_stuck_work() {
        let g = ExitGate::new();
        g.enter();
        assert!(!g.quiesce(0, Duration::from_millis(50)));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn closed_gate_blocks_new_work() {
        let g = Arc::new(ExitGate::new());
        assert!(g.quiesce(0, Duration::from_secs(1)));
        let g2 = Arc::clone(&g);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            g2.enter();
            let _ = tx.send(());
        });
        assert!(rx.recv_timeout(Duration::from_millis(200)).is_err());
    }
}

#[cfg(test)]
mod cov_tests {
    // Local `ExitGate::new()` only; never the process-global `GATE` (W2-GLOBAL).
    use super::{ExitGate, GateState};
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::Arc;
    use std::time::Duration;

    fn poison(g: &ExitGate) {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            let _s = g.state.lock().unwrap();
            panic!("wp25a: deliberate poison");
        }));
        assert!(g.state.is_poisoned());
    }

    fn active_of(g: &ExitGate) -> usize {
        let s: std::sync::MutexGuard<'_, GateState> = g.state.lock().unwrap_or_else(|e| e.into_inner());
        s.active
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp25a_gate_recovers_from_poisoned_state() {
        let g = ExitGate::new();
        poison(&g);
        g.enter(); // enter's lock-poison closure
        assert_eq!(active_of(&g), 1);
        // active 1 > own_held 0: waits on the poisoned mutex, times out, returns false.
        assert!(!g.quiesce(0, Duration::from_millis(50)));
        g.leave(); // leave's lock-poison closure
        assert_eq!(active_of(&g), 0);
        assert!(g.quiesce(0, Duration::from_secs(1)));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp25a_blocked_enter_recovers_when_wait_is_poisoned() {
        let g = Arc::new(ExitGate::new());
        assert!(g.quiesce(0, Duration::from_secs(1))); // closes the local gate
        let g2 = Arc::clone(&g);
        let t = std::thread::spawn(move || g2.enter());
        std::thread::sleep(Duration::from_millis(200)); // let it block in cv.wait
        let _ = catch_unwind(AssertUnwindSafe(|| {
            let mut s = g.state.lock().unwrap();
            s.closed = false;
            g.cv.notify_all();
            panic!("wp25a: deliberate poison");
        }));
        assert!(t.join().is_ok(), "joined thread panicked");
        assert_eq!(active_of(&g), 1);
    }
}
