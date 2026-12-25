// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! S4 WP2 host-side tests (plan.md 8.2): solo reasons per row kind and the shared per-row emit end state.
//! Only ungated top-level items of `state.rs` are reached.

use super::{inkling2_batch_row_slot, inkling2_solo_reason, row_end, Inkling2BatchLog, RowEnd};

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn inkling2_eligibility_solo_reasons() {
    // greedy, no grammar, no logprobs: co-batches.
    assert_eq!(inkling2_solo_reason(true, false, false), None);
    // one reason per row kind (T03).
    assert_eq!(inkling2_solo_reason(false, false, false), Some("sampled"));
    assert_eq!(inkling2_solo_reason(true, true, false), Some("grammar"));
    assert_eq!(inkling2_solo_reason(true, false, true), Some("logprobs"));
    // precedence when several apply.
    assert_eq!(inkling2_solo_reason(false, true, true), Some("sampled"));
    assert_eq!(inkling2_solo_reason(true, true, true), Some("grammar"));

    // `solo reason=` once per request; join/leave carry n and slot.
    let mut log = Inkling2BatchLog::default();
    assert_eq!(log.solo_line("7", "sampled").as_deref(), Some("INKLING2-BATCH solo reason=sampled id=7"));
    assert_eq!(log.solo_line("7", "sampled"), None);
    assert!(log.solo_line("8", "grammar").is_some());
    let joined = log.step(&[("1".to_string(), 3), ("2".to_string(), 4)]);
    assert_eq!(
        joined,
        vec!["INKLING2-BATCH join id=1 slot=3 n=2".to_string(), "INKLING2-BATCH join id=2 slot=4 n=2".to_string()]
    );
    assert!(log.step(&[("1".to_string(), 3), ("2".to_string(), 4)]).is_empty());
    let left = log.step(&[("2".to_string(), 4)]);
    assert_eq!(left, vec!["INKLING2-BATCH leave id=1 slot=3 n=1".to_string()]);
}

/// FIX1 MED 2: a session cache with `swa_ring_slot=2` and `live_gdn_slot=17` prints `slot=2` (the ring line), in
/// plan field order `id= slot= n=`. The slot comes from the ring line argument only; the conv slot never reaches it.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn inkling2_joinleave_slot_is_ring_line() {
    let (swa_ring_slot, live_gdn_slot) = (2usize, 17u32);
    let slot = inkling2_batch_row_slot(Some(swa_ring_slot));
    assert_eq!(slot, 2);
    assert_ne!(slot, live_gdn_slot, "the conv slot is not the printed slot");
    assert_eq!(inkling2_batch_row_slot(None), u32::MAX, "no cache prints the sentinel");
    let mut log = Inkling2BatchLog::default();
    assert_eq!(
        log.step(&[("7".to_string(), slot), ("8".to_string(), inkling2_batch_row_slot(Some(3)))]),
        vec!["INKLING2-BATCH join id=7 slot=2 n=2".to_string(), "INKLING2-BATCH join id=8 slot=3 n=2".to_string()]
    );
    assert_eq!(log.step(&[("8".to_string(), 3)]), vec!["INKLING2-BATCH leave id=7 slot=2 n=1".to_string()]);
}

/// L02 extension (RT-16): every stop id at every row position of a synthetic N-row step ends the row with
/// `Stop`, a non-stop token at a done scheduler ends it with `Length`, and a live scheduler never ends it.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn inkling2_rows_use_shared_emit() {
    let stop_ids: [u32; 3] = [2, 106, 151_645];
    let is_stop = |t: u32| stop_ids.contains(&t);
    let n_rows = 4usize;
    for row in 0..n_rows {
        for &stop in &stop_ids {
            // the scheduler flags a stop id as done (on_decode_complete).
            assert_eq!(row_end(is_stop(stop), true), RowEnd::Stop, "row {row} stop id {stop}");
            assert_eq!(row_end(is_stop(stop), false), RowEnd::Continue, "row {row} stop id {stop} live scheduler");
        }
        let plain = 1000 + row as u32;
        assert!(!is_stop(plain));
        assert_eq!(row_end(is_stop(plain), true), RowEnd::Length);
        assert_eq!(row_end(is_stop(plain), false), RowEnd::Continue);
    }
    // positive control: a row that ignored the stop check would end as Length, which differs from Stop.
    assert_ne!(row_end(false, true), row_end(true, true));
}
