// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe strict batched-verify rule (R18, plan 19.2 / 19.11.2): on the PTL iGPU a snapshot verify of m = 2..=8
//! rows runs every op through its m-row entry; a per-row loop is refused (an error), unless an explicit env knob
//! allows it. This module holds the pure rule, the process counters and the totals line. It has no device code and
//! builds without `--features sycl` (the refuse helper that reads the device gate lives in `qwen4moe_verify.rs`).

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Widest verify run the rule covers (equal to `qwen4moe_verify::VERIFY_M_MAX`, asserted there).
pub const VERIFY_M_MAX_RULE: usize = 8;

/// `true` when a per-row loop at this site must be refused: the iGPU, a verify, m in 2..=8 and no env knob.
pub fn verify_rowloop_refused(igpu: bool, verify: bool, m: usize, knob: bool) -> bool {
    igpu && verify && (2..=VERIFY_M_MAX_RULE).contains(&m) && !knob
}

/// `true` when a per-row loop is allowed AND counts as a verify row-loop hit (iGPU verify, m >= 2, not refused).
pub fn verify_rowloop_counted(igpu: bool, verify: bool, m: usize, knob: bool) -> bool {
    igpu && verify && m >= 2 && !verify_rowloop_refused(igpu, verify, m, knob)
}

static CALLS: AtomicU64 = AtomicU64::new(0);
static M_HIST: [AtomicU64; VERIFY_M_MAX_RULE] = [const { AtomicU64::new(0) }; VERIFY_M_MAX_RULE];
static ROWLOOP_HITS: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);

/// One `verify_qwen4moe_snap` call of `m` rows (every device; atomics only).
pub fn note_verify_call(m: usize) {
    CALLS.fetch_add(1, Ordering::Relaxed);
    if (1..=VERIFY_M_MAX_RULE).contains(&m) {
        M_HIST[m - 1].fetch_add(1, Ordering::Relaxed);
    }
}

/// A per-row loop the helper allowed (or a scoped note) in an iGPU verify.
pub fn note_rowloop() {
    ROWLOOP_HITS.fetch_add(1, Ordering::Relaxed);
}

/// A per-row loop the helper refused (counted before the bail).
pub fn note_refused() {
    REFUSED.fetch_add(1, Ordering::Relaxed);
}

/// Process totals of the verify counters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyTotals {
    pub calls: u64,
    /// Calls per verify width, index 0 = m 1 ... index 7 = m 8.
    pub m_hist: [u64; VERIFY_M_MAX_RULE],
    pub rowloop_hits: u64,
    pub refused: u64,
}

pub fn verify_totals() -> VerifyTotals {
    VerifyTotals {
        calls: CALLS.load(Ordering::Relaxed),
        m_hist: std::array::from_fn(|i| M_HIST[i].load(Ordering::Relaxed)),
        rowloop_hits: ROWLOOP_HITS.load(Ordering::Relaxed),
        refused: REFUSED.load(Ordering::Relaxed),
    }
}

fn format_totals(t: &VerifyTotals) -> String {
    let hist: Vec<String> = t.m_hist.iter().map(|c| c.to_string()).collect();
    format!(
        "[q4m_verify] totals calls={} m_hist={} rowloop_hits={} refused={}",
        t.calls, hist.join(","), t.rowloop_hits, t.refused
    )
}

/// `[q4m_verify] totals calls=<n> m_hist=<c1>,<c2>,...,<c8> rowloop_hits=<k> refused=<r>` (process-cumulative).
pub fn verify_totals_line() -> String {
    format_totals(&verify_totals())
}

/// `true` the first time `(kind, op)` is seen in this process (one log line per op per process).
pub fn first_rowloop_line(kind: &str, op: &str) -> bool {
    static SEEN: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    SEEN.get_or_init(|| Mutex::new(HashSet::new())).lock().map_or(false, |mut s| s.insert(format!("{kind}:{op}")))
}

thread_local! {
    static IN_VERIFY: Cell<bool> = const { Cell::new(false) };
}

/// RAII verify scope: `enter(active)` sets the thread-local flag, `Drop` restores the previous value.
pub struct VerifyScope {
    prev: bool,
}

impl VerifyScope {
    pub fn enter(active: bool) -> Self {
        let prev = IN_VERIFY.with(|c| c.replace(active));
        VerifyScope { prev }
    }
}

impl Drop for VerifyScope {
    fn drop(&mut self) {
        IN_VERIFY.with(|c| c.set(self.prev));
    }
}

/// `true` inside an iGPU verify scope (`verify_qwen4moe_snap` with m >= 2).
pub fn in_verify_scope() -> bool {
    IN_VERIFY.with(|c| c.get())
}

/// A host row loop that launches per row, reached inside an iGPU verify scope: counts it and prints one
/// `[q4m_verify] rowloop op=<op> m=<m> knob=scoped` line per op per process. `m` is the row count (or the trip
/// count of a chunk loop); outside a scope or with `m < 2` it does nothing.
pub fn note_scoped_rowloop(op: &'static str, m: usize) {
    if in_verify_scope() && m >= 2 {
        note_rowloop();
        if first_rowloop_line("scoped", op) {
            eprintln!("[q4m_verify] rowloop op={op} m={m} knob=scoped");
        }
    }
}

/// Test-only fault hook (`LAIATH_Q4M_VERIFY_FAULT`, comma list of op names, read once, default empty).
pub fn fault_decline(op: &str) -> bool {
    static OPS: OnceLock<Vec<String>> = OnceLock::new();
    OPS.get_or_init(|| {
        laiath_diag::diag_env!("LAIATH_Q4M_VERIFY_FAULT")
            .map(|v| v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect())
            .unwrap_or_default()
    })
    .iter()
    .any(|o| o == op)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn verify_rowloop_rule_table() {
        // (igpu, verify, m, knob) -> (refused, counted)
        let rows: [((bool, bool, usize, bool), (bool, bool)); 13] = [
            ((true, true, 0, false), (false, false)),
            ((true, true, 1, false), (false, false)),
            ((true, true, 2, false), (true, false)),
            ((true, true, 8, false), (true, false)),
            ((true, true, 9, false), (false, true)),
            ((false, true, 8, false), (false, false)), // dGPU
            ((true, false, 8, false), (false, false)), // prefill
            ((true, true, 8, true), (false, true)),    // knob
            ((true, true, 5, true), (false, true)),
            ((true, true, 2, true), (false, true)),
            ((false, false, 8, false), (false, false)),
            ((true, false, 8, true), (false, false)),  // S7 with n_ch == 1 outside verify
            ((false, true, 2, true), (false, false)),
        ];
        for ((igpu, verify, m, knob), (refused, counted)) in rows {
            assert_eq!(verify_rowloop_refused(igpu, verify, m, knob), refused, "refused {igpu} {verify} {m} {knob}");
            assert_eq!(verify_rowloop_counted(igpu, verify, m, knob), counted, "counted {igpu} {verify} {m} {knob}");
        }
        // positive control: the rule is not vacuous (a refusal exists, and flipping the knob lifts it)
        assert!(verify_rowloop_refused(true, true, 4, false) && !verify_rowloop_refused(true, true, 4, true));
        // totals line format
        let t = VerifyTotals { calls: 9, m_hist: [0, 1, 2, 3, 4, 5, 6, 7], rowloop_hits: 3, refused: 1 };
        assert_eq!(
            format_totals(&t),
            "[q4m_verify] totals calls=9 m_hist=0,1,2,3,4,5,6,7 rowloop_hits=3 refused=1"
        );
        let line = verify_totals_line();
        assert!(line.starts_with("[q4m_verify] totals calls=") && line.contains(" m_hist=") && line.contains(" refused="));
        assert_eq!(line.split("m_hist=").nth(1).unwrap().split(' ').next().unwrap().split(',').count(), 8);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn verify_scope_counts_only_inside() {
        let before = verify_totals().rowloop_hits;
        note_scoped_rowloop("t", 8); // outside a scope
        assert_eq!(verify_totals().rowloop_hits, before);
        {
            let _s = VerifyScope::enter(true);
            note_scoped_rowloop("t", 1); // inside, m 1
            assert_eq!(verify_totals().rowloop_hits, before);
            note_scoped_rowloop("t", 8); // inside, m 8: the positive control
            assert_eq!(verify_totals().rowloop_hits, before + 1);
            {
                let _n = VerifyScope::enter(false); // a nested inactive scope restores on drop
                note_scoped_rowloop("t", 8);
                assert_eq!(verify_totals().rowloop_hits, before + 1);
            }
            assert!(in_verify_scope());
        }
        assert!(!in_verify_scope());
        note_scoped_rowloop("t", 8);
        assert_eq!(verify_totals().rowloop_hits, before + 1);
    }
}
