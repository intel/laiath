// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Handle registry — per-cdylib handle space for engine sessions.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use abi_stable::nonexhaustive_enum::NonExhaustive;
use abi_stable::std_types::RString;

use laiath_engine_abi::{
    EngineCloseStats, EngineError, EngineErrorKindVariant, REngineHandle, RPollOutcome,
    RPollOutcomeVariant,
};

use crate::{error_internal, ROptionExt};

pub(crate) struct Session {
    pub cancel_flag: Arc<AtomicBool>,
    /// Behind its own mutex so a blocking `poll` waits here and not on the registry lock:
    /// `cancel`/`take`/`insert` for every other handle must never queue behind a poll's wait.
    pub events: Arc<Mutex<std::sync::mpsc::Receiver<RPollOutcome>>>,
    pub stats: EngineCloseStats,
    pub worker: Option<std::thread::JoinHandle<()>>,
    /// Driver request id; keys the route record (`record_route`). `0` = none.
    pub req_id: u64,
}

/// Route of each in-flight qwen4moe request, set by the driver where it decides the route and
/// merged into the terminal outcome's `feature_trace` by `Registry::poll`.
static ROUTES: Mutex<Option<HashMap<u64, (String, String)>>> = Mutex::new(None);

/// Record (last write wins) the route and reason of request `req_id` (the values the route log line prints).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn record_route(req_id: u64, route: &str, reason: &str) {
    ROUTES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get_or_insert_with(HashMap::new)
        .insert(req_id, (route.to_string(), reason.to_string()));
}

pub(crate) fn take_route(req_id: u64) -> Option<(String, String)> {
    ROUTES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_mut()?.remove(&req_id)
}

/// Write the recorded route of `req_id` into a terminal outcome; other events pass through.
pub(crate) fn merge_route(mut ev: RPollOutcome, req_id: u64) -> RPollOutcome {
    if req_id != 0 {
        if let Ok(RPollOutcomeVariant::Done(out)) = ev.as_enum_mut() {
            if let Some((route, reason)) = take_route(req_id) {
                out.feature_trace.route = laiath_engine_abi::pack_route_str(&route);
                out.feature_trace.route_reason = laiath_engine_abi::pack_route_str(&reason);
            }
        }
    }
    ev
}

pub(crate) struct Registry {
    /// Monotonic handle source. Only consulted by `insert`, which is
    /// only called from the sycl-gated `engine_open` path; suppressed
    /// here so non-sycl builds (mock-kernels-only test builds) don't
    /// warn.
    #[cfg_attr(not(feature = "sycl"), allow(dead_code))]
    next: AtomicU64,
    sessions: Mutex<HashMap<u64, Session>>,
}

impl Registry {
    fn new() -> Self {
        Self {
            next: AtomicU64::new(1),
            sessions: Mutex::new(HashMap::new()),
        }
    }

    /// Sycl-only call site (`engine_open`). Suppressed in non-sycl
    /// builds so it doesn't warn — see field-level note above.
    #[cfg_attr(not(feature = "sycl"), allow(dead_code))]
    pub fn insert(&self, session: Session) -> REngineHandle {
        let h = self.next.fetch_add(1, Ordering::Relaxed);
        self.sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(h, session);
        h
    }

    pub fn take(&self, h: REngineHandle) -> Result<Session, EngineError> {
        self.sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&h)
            .ok_or_else(|| EngineError {
                kind: EngineErrorKindVariant::InvalidHandle_NE(),
                message: RString::from(format!("handle {h} not in registry")),
                source: ROptionExt::none(),
            })
    }

    pub fn cancel(&self, h: REngineHandle) -> Result<(), EngineError> {
        let guard = self.sessions.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let session = guard.get(&h).ok_or_else(|| EngineError {
            kind: EngineErrorKindVariant::InvalidHandle_NE(),
            message: RString::from(format!("handle {h} not in registry")),
            source: ROptionExt::none(),
        })?;
        // Relaxed is enough — the worker thread does an Acquire load
        // at every per-token / per-chunk dispatch site (state.rs
        // driver loop) and at finalize before the radix-tree insert,
        // which establishes the happens-before edge for cancel
        // observation (DT-006).
        session.cancel_flag.store(true, Ordering::Relaxed);
        Ok(())
    }

    pub fn poll(
        &self,
        h: REngineHandle,
        deadline_ms: u32,
    ) -> Result<RPollOutcome, EngineError> {
        let timeout = match deadline_ms {
            0 => Some(std::time::Duration::ZERO),
            u32::MAX => None,
            n => Some(std::time::Duration::from_millis(n as u64)),
        };

        let (events, req_id) = {
            let guard = self.sessions.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let session = guard.get(&h).ok_or_else(|| EngineError {
                kind: EngineErrorKindVariant::InvalidHandle_NE(),
                message: RString::from(format!("handle {h} not in registry")),
                source: ROptionExt::none(),
            })?;
            (session.events.clone(), session.req_id)
        };
        let rx = events.lock().unwrap_or_else(std::sync::PoisonError::into_inner);

        match timeout {
            None => rx.recv().map_err(|_| {
                error_internal("worker channel closed before terminal event")
            }),
            Some(d) if d.is_zero() => {
                use std::sync::mpsc::TryRecvError;
                rx.try_recv().map_err(|e| match e {
                    TryRecvError::Empty => timeout_marker(),
                    TryRecvError::Disconnected => {
                        error_internal("worker channel closed before terminal event")
                    }
                })
            }
            Some(d) => {
                use std::sync::mpsc::RecvTimeoutError;
                rx.recv_timeout(d).map_err(|e| match e {
                    RecvTimeoutError::Timeout => timeout_marker(),
                    RecvTimeoutError::Disconnected => {
                        error_internal("worker channel closed before terminal event")
                    }
                })
            }
        }
        .or_else(|e| {
            if e.message.as_str() == TIMEOUT_OUTCOME_SENTINEL {
                Ok(NonExhaustive::new(RPollOutcomeVariant::Timeout))
            } else {
                Err(e)
            }
        })
        .map(|ev| merge_route(ev, req_id))
    }
}

const TIMEOUT_OUTCOME_SENTINEL: &str = "__TIMEOUT_OUTCOME_NOT_AN_ERROR__";
fn timeout_marker() -> EngineError {
    EngineError {
        kind: EngineErrorKindVariant::EngineInternal_NE(),
        message: RString::from(TIMEOUT_OUTCOME_SENTINEL),
        source: ROptionExt::none(),
    }
}

pub(crate) fn registry() -> &'static Registry {
    use std::sync::OnceLock;
    static REG: OnceLock<Registry> = OnceLock::new();
    REG.get_or_init(Registry::new)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn session() -> (Session, std::sync::mpsc::Sender<RPollOutcome>) {
        let (tx, rx) = std::sync::mpsc::channel();
        let s = Session {
            cancel_flag: Arc::new(AtomicBool::new(false)),
            events: Arc::new(Mutex::new(rx)),
            stats: EngineCloseStats { flushed_sessions: 0 },
            worker: None,
            req_id: 0,
        };
        (s, tx)
    }

    /// A cancel must not wait behind other handles' blocking polls (group cancel race, V07).
    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn cancel_is_not_blocked_by_polls_of_other_handles() {
        let reg = Arc::new(Registry::new());
        let (a, _ta) = session();
        let (b, _tb) = session();
        let flag_b = b.cancel_flag.clone();
        let ha = reg.insert_for_test(a);
        let hb = reg.insert_for_test(b);
        let stop = Arc::new(AtomicBool::new(false));
        let pollers: Vec<_> = (0..4)
            .map(|_| {
                let (reg, stop) = (reg.clone(), stop.clone());
                std::thread::spawn(move || {
                    while !stop.load(Ordering::Relaxed) {
                        let _ = reg.poll(ha, 200);
                    }
                })
            })
            .collect();
        std::thread::sleep(Duration::from_millis(100));
        // Each cancel runs on its own thread so a starved cancel fails the test (bounded wait)
        // instead of hanging it.
        let mut worst = Duration::ZERO;
        let mut starved = false;
        for _ in 0..10 {
            let (done_tx, done_rx) = std::sync::mpsc::channel();
            let reg2 = reg.clone();
            let t = Instant::now();
            std::thread::spawn(move || {
                let _ = done_tx.send(reg2.cancel(hb));
            });
            match done_rx.recv_timeout(Duration::from_secs(2)) {
                Ok(r) => {
                    r.expect("cancel");
                    worst = worst.max(t.elapsed());
                }
                Err(_) => {
                    starved = true;
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        stop.store(true, Ordering::Relaxed);
        for p in pollers {
            assert!(p.join().is_ok(), "joined thread panicked");
        }
        assert!(!starved, "cancel starved >2s behind polls of another handle");
        assert!(flag_b.load(Ordering::Relaxed));
        assert!(worst < Duration::from_millis(50), "cancel waited {worst:?} behind polls of another handle");
    }

    impl Registry {
        fn insert_for_test(&self, session: Session) -> REngineHandle {
            let h = self.next.fetch_add(1, Ordering::Relaxed);
            self.sessions.lock().expect("poisoned").insert(h, session);
            h
        }
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    fn wp25a_session() -> (Session, std::sync::mpsc::Sender<RPollOutcome>) {
        let (tx, rx) = std::sync::mpsc::channel();
        let s = Session {
            cancel_flag: Arc::new(AtomicBool::new(false)),
            events: Arc::new(Mutex::new(rx)),
            stats: EngineCloseStats { flushed_sessions: 0 },
            worker: None,
            req_id: 0,
        };
        (s, tx)
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn wp25a_unknown_handle_errors() {
        let reg = Registry::new();
        let e = reg.take(99).err().expect("take of unknown handle");
        assert_eq!(e.message.as_str(), "handle 99 not in registry");
        let e = reg.cancel(98).expect_err("cancel of unknown handle");
        assert_eq!(e.message.as_str(), "handle 98 not in registry");
        let e = reg.poll(97, 0).expect_err("poll of unknown handle");
        assert_eq!(e.message.as_str(), "handle 97 not in registry");
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn wp25a_poll_disconnected_worker_errors_per_deadline() {
        let reg = Registry::new();
        // blocking (u32::MAX), try_recv (0) and recv_timeout (50 ms) branches.
        for deadline in [u32::MAX, 0, 50] {
            let (s, tx) = wp25a_session();
            drop(tx);
            let h = reg.insert(s);
            let e = reg.poll(h, deadline).expect_err("disconnected channel is an error");
            assert_eq!(
                e.message.as_str(),
                "worker channel closed before terminal event",
                "deadline {deadline}"
            );
        }
        // A connected, empty channel with deadline 0 / 20 is a Timeout outcome, not an error.
        let (s, _tx) = wp25a_session();
        let h = reg.insert(s);
        assert!(reg.poll(h, 0).is_ok());
        assert!(reg.poll(h, 20).is_ok());
    }
}

#[cfg(test)]
mod route_tests {
    use super::*;
    use abi_stable::std_types::{ROption, RVec};
    use laiath_engine_abi::{route_str, RFeatureTrace, RFinishReasonVariant, ROutcome};

    fn done() -> RPollOutcome {
        NonExhaustive::new(RPollOutcomeVariant::Done(ROutcome {
            completion_tokens: 1,
            prompt_tokens: 1,
            prefill_ms: 0,
            decode_ms: 0,
            ttft_ms: 0,
            finish_reason: NonExhaustive::new(RFinishReasonVariant::Stop),
            histograms: RVec::new(),
            feature_trace: RFeatureTrace::default(),
            cache_events: RVec::new(),
            actual_prefill_tokens: 1,
            error_detail: ROption::RNone,
            session_slot: 0,
        }))
    }

    fn trace_of(mut ev: RPollOutcome) -> Option<RFeatureTrace> {
        match ev.as_enum_mut() {
            Ok(RPollOutcomeVariant::Done(o)) => Some(o.feature_trace),
            _ => None,
        }
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn recorded_route_reaches_the_terminal_outcome_once() {
        record_route(900_001, "ar", "stop_strings");
        record_route(900_001, "ar", "images"); // last write wins
        let t = trace_of(merge_route(done(), 900_001)).expect("done");
        assert_eq!(route_str(&t.route).as_deref(), Some("ar"));
        assert_eq!(route_str(&t.route_reason).as_deref(), Some("images"));
        // taken: a second merge, an unrecorded id and the no-id session report nothing
        for id in [900_001, 900_002, 0] {
            let t = trace_of(merge_route(done(), id)).expect("done");
            assert_eq!(route_str(&t.route), None, "id {id}");
        }
    }
}
