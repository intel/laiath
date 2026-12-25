// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Error-routing helpers for the Qwen N-session batched AR decode (S3 FIX8).
//!
//! Pure host logic with no GPU/SYCL dependency (unconditional, so the decision
//! table runs under `cargo test` without the `sycl` feature).
//!
//! The batched round writes per-session state (GDN, conv, KV) from the first
//! layer on. An `Err` after that point cannot be replayed sequentially without
//! double-advancing the state (on any engine, DSpine or not), so the round tags
//! such an error with [`BatchedStateAdvanced`] and the scheduler arm picks its
//! action with [`batched_ar_err_action`]: error-finish when advanced, replay
//! only when the round failed before the state advanced.

use std::fmt;

/// Typed context attached to an error that left the batched round after session
/// state may have advanced. Its Display names the marker only; log sites format
/// the whole chain with `{e:#}`.
#[derive(Debug, Clone, Copy)]
pub struct BatchedStateAdvanced;

impl fmt::Display for BatchedStateAdvanced {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "batched round failed after session state advanced")
    }
}

/// Add the [`BatchedStateAdvanced`] context to `e` iff `advanced`.
pub fn attach_advanced(e: anyhow::Error, advanced: bool) -> anyhow::Error {
    if advanced {
        e.context(BatchedStateAdvanced)
    } else {
        e
    }
}

/// What the scheduler does with a failed batched AR round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchedArErrAction {
    /// Fall back to the sequential per-request decode step (today's behaviour).
    Replay,
    /// Finish every request of the round with `Error`, no replay.
    ErrorFinish,
}

/// Decision table: a round whose session state advanced never replays (any
/// engine); a DSpine engine also finishes with `Error` on a device fault. A
/// round that failed before the state advanced replays sequentially.
pub fn batched_ar_err_action(is_dspine: bool, advanced: bool, fault: bool) -> BatchedArErrAction {
    if advanced || (is_dspine && fault) {
        BatchedArErrAction::ErrorFinish
    } else {
        BatchedArErrAction::Replay
    }
}

/// True when an `anyhow` error chain bottoms out in a device-level
/// `laiath_kernels::gpu::GpuError` (allocation / memcpy failure, i.e. a
/// Level-Zero `OUT_OF_DEVICE_MEMORY` / `DEVICE_LOST` class fault). Such a fault
/// leaves the in-order SYCL queue unusable until `GpuDevice::reset`.
pub fn gpu_error_in_chain(e: &anyhow::Error) -> bool {
    e.chain()
        .any(|c| c.downcast_ref::<laiath_kernels::gpu::GpuError>().is_some())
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
    fn batched_err_no_replay_rows() {
        use BatchedArErrAction::{ErrorFinish, Replay};
        // (is_dspine, advanced, fault) -> action
        let rows: [(bool, bool, bool, BatchedArErrAction); 8] = [
            (true, false, false, Replay),
            (true, true, false, ErrorFinish),
            (true, false, true, ErrorFinish),
            (true, true, true, ErrorFinish),
            (false, false, false, Replay),
            (false, true, false, ErrorFinish),
            (false, false, true, Replay),
            (false, true, true, ErrorFinish),
        ];
        for (d, a, f, want) in rows {
            assert_eq!(
                batched_ar_err_action(d, a, f),
                want,
                "is_dspine={d} advanced={a} fault={f}"
            );
        }

        // attach_advanced marks only when advanced.
        let marked = attach_advanced(anyhow::anyhow!("inner rc=1"), true);
        assert!(marked.downcast_ref::<BatchedStateAdvanced>().is_some());
        let unmarked = attach_advanced(anyhow::anyhow!("inner rc=1"), false);
        assert!(unmarked.downcast_ref::<BatchedStateAdvanced>().is_none());

        // The alternate format keeps the inner message.
        let text = format!("{:#}", attach_advanced(anyhow::anyhow!("inner rc=1"), true));
        assert!(text.contains("inner rc=1"), "{text}");

        // A GpuError survives the marker (fault detection through the chain).
        let gpu_err = anyhow::Error::from(laiath_kernels::gpu::GpuError::AllocFailed(16));
        assert!(gpu_error_in_chain(&gpu_err));
        let marked_gpu = attach_advanced(gpu_err, true);
        assert!(marked_gpu.downcast_ref::<BatchedStateAdvanced>().is_some());
        assert!(gpu_error_in_chain(&marked_gpu));
        assert!(!gpu_error_in_chain(&anyhow::anyhow!("plain")));
    }
}
