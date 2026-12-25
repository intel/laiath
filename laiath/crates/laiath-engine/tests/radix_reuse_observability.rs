// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Phase 2.6-f reuse-observability scaffolding (ignored by default).
//!
//! ## Contract under test
//!
//! When the engine cdylib boots with a Q4_0 GGUF, two consecutive requests
//! sharing a common prompt prefix MUST exercise the radix-hit fast path on
//! the second request:
//!
//!   1. Turn 1: prompt P1 is cold-prefilled; at finalize the session's
//!      BlockIds and final GDN state are captured into a `PrefixEntry`
//!      keyed by the full token sequence (prompt + generated).
//!   2. Turn 2: prompt P2 = P1-prefix + suffix (shares at least
//!      `page_size` tokens of P1 at the front). `handle_open` matches
//!      against the radix tree, picks a snapshot at
//!      `snap_pos <= aligned_matched_len`, and `run_prefill_chunk`
//!      calls `from_radix_hit + prefill_from_pos(prompt[snap_pos..],
//!      snap_pos)` — NOT `prefill_with_cache(session_pos=0)`.
//!
//! Observable signals on Turn 2:
//!   - `ROutcome.cache_events` contains an entry with `tier == 4, hit == 1`.
//!   - `tracing::info!(event = "radix_reuse_eligible")` fires (captured
//!     via the tracing subscriber used in this test).
//!   - Turn 2's prefill wall-clock is noticeably shorter than Turn 1's
//!     for the shared prefix portion (quantitative gate — not implemented
//!     here, needs calibrated baselines).
//!
//! ## Status (scaffolding only)
//!
//! Ignored by default because:
//!   - Requires a real Q4_0 GGUF (~20 GB) and working SYCL runtime.
//!   - The engine-API harness (`laiath_api::engine_open / engine_poll /
//!     engine_close`) isn't set up as a reusable fixture here yet.
//!
//! Enable with `cargo test -p laiath-engine --features sycl --release
//! radix_reuse_observability -- --ignored --nocapture` after setting
//! `LAIATH_MODEL_PATH`.
//!
//! ## Status (implementation of fast path)
//!
//! The fast path itself IS wired as of commit 706de69c:
//!   - `handle_open` (laiath-engine/src/state.rs): picks
//!     `radix_snap_pos` from the matched entry's `gdn_slot_ids`.
//!   - `run_prefill_chunk`: branches to
//!     `GpuSessionCache::from_radix_hit + prefill_from_pos` when
//!     `radix_snap_pos.is_some()`.
//!   - `finalize`: populates `PrefixEntry.gdn_slot_ids` via
//!     `GdnStatePool::capture_from_buffers` (state.rs:1395..1425).
//!
//! The scaffolding below documents what this test must verify when
//! turned on; the actual `#[ignore]`-lifted body will share a test
//! fixture with `engine_autodetect_e2e_test.rs` once that refactor
//! lands.

#![cfg(test)]

/// BLOCKED scaffold: the body is a `panic!`, there is no engine-API fixture yet (see module doc).
/// It is registered as `status="blocked"` so the catalog does not count it as a working guard.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="blocked", needs_gpu="inference",
    model="qwen3.6", feature="M1-cache-l1,M2-cache-l2", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn radix_reuse_fires_on_shared_prefix_turn_2() {
    // Pseudo-flow (real impl deferred):
    //
    // 1. engine_init(config_with_q4_0_path)
    // 2. Turn 1: engine_open(prompt = "Explain the derivative of x^2 sin(x)")
    //    collect all RPollOutcome events; on Done, confirm no tier=4 hit
    //    (empty radix tree at turn 1).
    // 3. Turn 2: engine_open(prompt = "Explain the derivative of x^2 sin(x). Now for x^3:")
    //    collect events; confirm:
    //      - cache_events contains { tier: 4, hit: 1, _pad: 0 }
    //      - Assistant's generated tokens are deterministic + non-empty
    //      - (optional) `radix_snap_pos` metric was non-None via a test
    //        harness that reads tracing events.
    // 4. engine_close both requests; engine shutdown.
    panic!("scaffolding only — see module doc");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
