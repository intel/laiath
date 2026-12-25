// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! S4 WP5 host-side tests (plan.md 8.5): chunk capture keyed by session, release frees the slot set.
//! Only ungated top-level items of `state.rs` are reached.

use super::{
    inkling2_chunk_line, inkling2_free_slot_sets, inkling2_free_slot_sets_with_spec, inkling2_spec_route_has_slot,
    Inkling2ChunkLog,
};

/// FIX1 HIGH 1(a): live spec jobs count against the slot-set bound; the set returns when the job ends.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn inkling2_free_sets_count_spec_jobs() {
    assert_eq!(inkling2_free_slot_sets_with_spec(4, 1, 3), 0);
    assert_eq!(inkling2_free_slot_sets_with_spec(4, 1, 2), 1);
    assert_eq!(inkling2_free_slot_sets_with_spec(4, 3, 3), 0, "saturating");
    // A job ends: spec 3 -> 2 gives one set back.
    assert_eq!(inkling2_free_slot_sets_with_spec(4, 1, 3) + 1, inkling2_free_slot_sets_with_spec(4, 1, 2));
    // Control: ignoring the spec jobs (the old count) would still report 3 free at spec=3.
    assert_eq!(inkling2_free_slot_sets(4, 1), 3);
}

/// FIX1 HIGH 1(b): with no free slot set the spec arm routes to AR (no job started); with one it starts.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn inkling2_spec_route_no_slot_goes_ar() {
    assert!(!inkling2_spec_route_has_slot(4, 1, 3), "no free slot set: AR / no-slot");
    assert!(!inkling2_spec_route_has_slot(1, 1, 0));
    assert!(!inkling2_spec_route_has_slot(2, 0, 2), "spec jobs alone can fill the bound");
    assert!(inkling2_spec_route_has_slot(4, 1, 2));
    assert!(inkling2_spec_route_has_slot(1, 0, 0));
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn inkling2_chunk_capture_keyed_by_session() {
    assert_eq!(
        inkling2_chunk_line("7", 4096, 4096, true),
        "INKLING2-CHUNK sess=7 start=4096 len=4096 interleaved=1"
    );
    assert_eq!(
        inkling2_chunk_line("8", 0, 4096, false),
        "INKLING2-CHUNK sess=8 start=0 len=4096 interleaved=0"
    );
    // Two sessions chunking at once keep separate boundaries.
    let mut log = Inkling2ChunkLog::default();
    log.record("7", 4096);
    log.record("8", 4096);
    log.record("7", 8192);
    assert_eq!(log.ends("7"), &[4096, 8192]);
    assert_eq!(log.ends("8"), &[4096]);
    assert!(log.ends("9").is_empty());
    assert_eq!(log.live_sessions(), 2);
}

/// L02 extension (RT-5): a release while a chunk is pending drops that session's captures and returns its
/// slot set; the other session is untouched.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn inkling2_release_frees_slot_set() {
    let total = 4usize;
    assert_eq!(inkling2_free_slot_sets(total, 4), 0);
    assert_eq!(inkling2_free_slot_sets(total, 3), 1);
    assert_eq!(inkling2_free_slot_sets(total, 9), 0, "never negative");

    let mut log = Inkling2ChunkLog::default();
    log.record("a", 4096); // chunk captured, the next one still pending
    log.record("b", 4096);
    let mut in_use = 4usize;
    assert_eq!(inkling2_free_slot_sets(total, in_use), 0);
    assert_eq!(log.release("a"), 1);
    in_use -= 1;
    assert_eq!(inkling2_free_slot_sets(total, in_use), 1);
    assert!(log.ends("a").is_empty());
    assert_eq!(log.ends("b"), &[4096]);
    assert_eq!(log.release("a"), 0, "second release is a no-op");
    assert_eq!(log.live_sessions(), 1);
}
