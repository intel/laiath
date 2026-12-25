// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Baseline benchmark tests for the scheduler's chunked-prefill primitive under
// concurrent mixed-length submission.
//
// Purpose: produce a deterministic, GPU-free, fast-to-run record of the
// *current* scheduler behavior (per-chunk slicing + decode-priority ordering)
// before the wall-clock-based prefill budget lands. After that change, these
// tests should either stay green unchanged (behavioral invariant preserved) or
// a specific assertion should tighten in a way that localizes the effect.
//
// These tests are strictly a measurement harness — NOT a perf regression gate,
// NOT a GPU-driven bench, NOT a full end-to-end HTTP test. They assert on
// structural properties (action counts, chunk counts, decode priority,
// interleaving) derivable from the action sequence alone.
//
// Co-located with `scheduler_cache_integration.rs`; follows the same helper
// patterns (`make_coordinator`, `make_request`, `mock_session`).  Uses `std`
// only — no new dependencies.
//
// Run:  cargo test -p laiath-core --test scheduler_concurrent_chunking_test

use laiath_core::cache::{KVCacheCoordinator, ReqId};
use laiath_core::memory::BlockPool;
use laiath_core::model::weights::LayerType;
use laiath_core::scheduler::{
    CapacityPolicy, RequestState, ScheduledAction, Scheduler, SchedulerRequest, ThinkBudget,
};

// ---------------------------------------------------------------------------
// Shared helpers (follow scheduler_cache_integration.rs patterns)
// ---------------------------------------------------------------------------

fn layer_types() -> Vec<LayerType> {
    vec![LayerType::Gdn, LayerType::FullAttention, LayerType::Gdn]
}

/// Coordinator sized for a 4096-token prompt plus headroom.
///
/// Per-request block cost with `tokens_per_block = 16` and one FA layer:
///   fa_blocks = ceil(prompt_len / 16)          (one FA layer, ~256 for 4096)
///   gdn_blocks = 2                              (two GDN layers, one block each)
/// For the three-request mix (128 + 1024 + 4096) the worst-case footprint is
/// 10 + 66 + 258 = 334 blocks. 512 blocks leaves ~178 blocks of headroom,
/// enough for decode-phase FA growth without tripping `can_admit()`.
fn make_coordinator() -> KVCacheCoordinator {
    let pool = BlockPool::with_blocks(512, 512, 16);
    KVCacheCoordinator::new(pool, layer_types())
}

fn make_request(id: ReqId, prompt_len: usize) -> SchedulerRequest {
    SchedulerRequest {
        req_id: id,
        state: RequestState::Queued,
        think_budget: ThinkBudget::NoThink,
        prompt_tokens: vec![id as u32 + 1; prompt_len],
        prefilled_tokens: 0,
        generated_tokens: Vec::new(),
        // Small decode budget keeps tests fast; non-EOS sentinel lets us
        // stop via the length limit rather than EOS.
        max_new_tokens: 3,
        stop_on_eos: true,
        eos_token_id: 248046,
        extra_stop_tokens: Vec::new(),
        speculative: false,
        draft_size: 2,
        completion_reason: None,
    }
}

/// Compact textual trace of a scheduled action for assertion messages.
fn describe(a: &ScheduledAction) -> String {
    match a {
        ScheduledAction::Prefill { req_id, token_ids } => {
            format!("Prefill(req={}, chunk_len={})", req_id, token_ids.len())
        }
        ScheduledAction::Decode { req_id, input_token } => {
            format!("Decode(req={req_id}, in_tok={input_token})")
        }
        ScheduledAction::SpecDraft { req_id, draft_size } => {
            format!("SpecDraft(req={req_id}, k={draft_size})")
        }
        ScheduledAction::SpecVerify { req_id } => {
            format!("SpecVerify(req={req_id})")
        }
        ScheduledAction::PrefillGroup { .. } => "PrefillGroup".to_string(),
    }
}

// ---------------------------------------------------------------------------
// Test 1: Three concurrent requests of mixed prompt length interleave via
// chunked prefill + decode priority.
//
// Submission order: R1 (128), R2 (1024), R3 (4096) — all admitted together,
// chunk_size = 512 (default). Expected per-request chunk counts:
//   R1: ceil(128 / 512)  = 1 chunk
//   R2: ceil(1024 / 512) = 2 chunks
//   R3: ceil(4096 / 512) = 8 chunks
// Total prefill chunks = 11. Plus max_new_tokens = 3 decodes per request (all
// returning a non-EOS sentinel so the length limit triggers completion on the
// third token). Total decode actions = 9. Grand total = 20 actions across the
// scheduling loop.
//
// Invariants checked:
//   * Total action count matches the arithmetic above.
//   * Each request's prefill splits into the expected number of chunks whose
//     individual lengths sum to the full prompt length.
//   * Once a request enters Decoding, subsequent steps emit its Decode action
//     before any still-Prefilling request's next chunk (scheduler.rs:211-227).
//   * `metrics().chunked_prefill_iterations` stays at 0 (counter currently
//     unused by schedule_step; this is a baseline anchor for Task B to
//     compare against).
//   * `metrics().admitted` increments exactly 3 times (once per request).
// ---------------------------------------------------------------------------
#[test]
fn three_request_mixed_length_interleaving() {
    // Use Conservative with zero reserve so admission isn't gated by a
    // fractional free-block threshold — we want all three to enter together.
    let mut coord = make_coordinator();
    let mut sched = Scheduler::new(CapacityPolicy::Conservative { reserved_ratio: 0.0 }, 8);
    sched.set_prefill_chunk_size(512);

    let prompt_lens = [128usize, 1024, 4096];
    let expected_chunks = [1usize, 2, 8]; // ceil(len / 512)
    // `on_decode_complete` checks the at-limit condition after pushing the
    // token, so `max_new_tokens = 3` produces 3 Decode actions (the 3rd
    // transitions to Completed).
    let decodes_per_req = 3usize; // max_new_tokens

    for (i, &len) in prompt_lens.iter().enumerate() {
        let id = (i + 1) as ReqId;
        sched.submit(SchedulerRequest {
            req_id: id,
            prompt_tokens: vec![id as u32 + 1; len],
            ..make_request(id, len)
        });
        coord.allocate(id, len).expect("allocate");
    }

    // Capture every action emitted across the entire scheduling loop for
    // post-hoc analysis.  String form keeps failure diagnostics readable.
    let mut full_trace: Vec<String> = Vec::new();
    // Separate counts per req for assertion arithmetic.
    let mut prefill_chunks: [Vec<usize>; 3] = Default::default();
    let mut decodes: [usize; 3] = [0, 0, 0];
    // Step at which each request first transitioned to Decoding.
    let mut first_decode_step: [Option<usize>; 3] = [None, None, None];

    // Safety cap: 64 steps is vastly more than the ~14 we expect; guards
    // against a scheduler bug that would otherwise hang the test.
    let max_steps = 64;
    let mut step = 0usize;
    loop {
        let out = sched.schedule_step(&coord);
        if out.actions.is_empty() {
            break;
        }

        for action in &out.actions {
            full_trace.push(format!("step{}: {}", step, describe(action)));
            match action {
                ScheduledAction::Prefill { req_id, token_ids } => {
                    let chunk_len = token_ids.len();
                    prefill_chunks[(*req_id - 1) as usize].push(chunk_len);
                    sched.on_prefill_complete(*req_id, chunk_len);
                }
                ScheduledAction::Decode { req_id, .. } => {
                    // Record the first step at which this req entered decode.
                    let idx = (*req_id - 1) as usize;
                    if first_decode_step[idx].is_none() {
                        first_decode_step[idx] = Some(step);
                    }
                    decodes[idx] += 1;
                    // Feed a non-EOS sentinel. on_decode_complete will flip
                    // the state to Completed when max_new_tokens is hit.
                    coord.append(*req_id, 1).expect("append decode token");
                    sched.on_decode_complete(*req_id, 42);
                }
                _ => {}
            }
        }

        step += 1;
        if step >= max_steps {
            panic!(
                "scheduler did not drain within {} steps; trace:\n  {}",
                max_steps,
                full_trace.join("\n  ")
            );
        }
    }

    // ---- Chunk count per request ------------------------------------------
    for i in 0..3 {
        assert_eq!(
            prefill_chunks[i].len(),
            expected_chunks[i],
            "R{} prefill chunk count mismatch: expected {}, got {}, chunks={:?}\nfull trace:\n  {}",
            i + 1,
            expected_chunks[i],
            prefill_chunks[i].len(),
            prefill_chunks[i],
            full_trace.join("\n  ")
        );
        let sum: usize = prefill_chunks[i].iter().sum();
        assert_eq!(
            sum, prompt_lens[i],
            "R{} prefill chunks sum {} must equal prompt_len {}; chunks={:?}",
            i + 1,
            sum,
            prompt_lens[i],
            prefill_chunks[i]
        );
    }

    // ---- Decode count per request -----------------------------------------
    for (i, &decode) in decodes.iter().enumerate().take(3) {
        assert_eq!(
            decode, decodes_per_req,
            "R{} decode count mismatch: expected {}, got {}",
            i + 1,
            decodes_per_req,
            decode
        );
    }

    // ---- Total action count -----------------------------------------------
    let expected_total = expected_chunks.iter().sum::<usize>() + decodes_per_req * 3;
    assert_eq!(
        full_trace.len(),
        expected_total,
        "total action count mismatch: expected {} (sum chunks + 3*decodes), got {}\nfull trace:\n  {}",
        expected_total,
        full_trace.len(),
        full_trace.join("\n  ")
    );

    // ---- Decode priority: once any request is Decoding, its Decode must
    //      precede any subsequent Prefill chunks from other requests. --------
    // R1 is shortest and reaches Decoding first. After first_decode_step[0],
    // every step that still contains R2 or R3 Prefills must place R1's (and
    // later R2's) Decode BEFORE those Prefills in the same step.
    let r1_first = first_decode_step[0]
        .expect("R1 must eventually enter decode");

    // Re-run the trace search: within each step at or after R1's first decode,
    // any Prefill must come after any Decode.
    // full_trace stores "stepN: ...", so we parse back for this check.
    let mut per_step: std::collections::BTreeMap<usize, Vec<&str>> =
        std::collections::BTreeMap::new();
    for line in &full_trace {
        let colon = line.find(':').expect("trace line format");
        let step_num: usize = line[4..colon].parse().expect("parse step num");
        per_step.entry(step_num).or_default().push(&line[colon + 2..]);
    }
    for (step_num, actions_in_step) in per_step.range(r1_first..) {
        let mut saw_prefill = false;
        for a in actions_in_step {
            if a.starts_with("Prefill(") {
                saw_prefill = true;
            } else if a.starts_with("Decode(") && saw_prefill {
                panic!(
                    "decode priority violated at step {}: Decode appeared after Prefill in the same step.\nstep actions: {:?}\nfull trace:\n  {}",
                    step_num,
                    actions_in_step,
                    full_trace.join("\n  ")
                );
            }
        }
    }

    // ---- Metrics baseline --------------------------------------------------
    let (admitted, rej_cap, rej_budget, chunked_iters) = sched.metrics().snapshot();
    assert_eq!(admitted, 3, "exactly 3 admissions expected, got {admitted}");
    assert_eq!(
        rej_cap, 0,
        "no capacity rejections expected with 512-block pool + zero reserve, got {rej_cap}"
    );
    assert_eq!(rej_budget, 0, "rejected_budget must stay 0 (unused today), got {rej_budget}");
    // Baseline: the chunked_prefill_iterations counter is declared but not
    // yet incremented by schedule_step. Task B is expected to start writing
    // to it — at which point this assertion will tighten.
    assert_eq!(
        chunked_iters, 0,
        "chunked_prefill_iterations is currently unused; expected 0, got {chunked_iters}. If Task B wired this counter, update the assertion to reflect the new count."
    );

    // Cleanup.
    for id in 1u64..=3 {
        coord.free(id).expect("free");
    }
}

// ---------------------------------------------------------------------------
// Test 3 (arithmetic-only): chunk count scales as ceil(prompt_len / chunk_size)
// across a small parameter grid. Pure arithmetic verification with no timing.
// ---------------------------------------------------------------------------
#[test]
fn chunk_size_parameterized() {
    let prompt_len = 2048usize;
    let cases = [64usize, 256, 512, 1024];

    for &chunk_size in &cases {
        let mut coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::Conservative { reserved_ratio: 0.0 }, 4);
        sched.set_prefill_chunk_size(chunk_size);

        sched.submit(SchedulerRequest {
            req_id: 1,
            prompt_tokens: vec![7u32; prompt_len],
            ..make_request(1, prompt_len)
        });
        coord.allocate(1, prompt_len).expect("allocate");

        let expected_chunks = prompt_len.div_ceil(chunk_size);
        let mut observed_chunks = 0usize;
        let mut observed_sum = 0usize;

        let max_steps = 256;
        let mut step = 0usize;
        loop {
            let out = sched.schedule_step(&coord);
            if out.actions.is_empty() {
                break;
            }
            for action in &out.actions {
                match action {
                    ScheduledAction::Prefill { req_id: 1, token_ids } => {
                        observed_chunks += 1;
                        observed_sum += token_ids.len();
                        let chunk_len = token_ids.len();
                        sched.on_prefill_complete(1, chunk_len);
                    }
                    ScheduledAction::Decode { req_id: 1, .. } => {
                        // Stop once we reach decode — prefill is fully done.
                        coord.append(1, 1).expect("append");
                        sched.on_decode_complete(1, 248046); // EOS to finish
                    }
                    other => panic!("unexpected action: {}", describe(other)),
                }
            }
            step += 1;
            if step >= max_steps {
                panic!("parameterized chunk test did not drain: chunk_size={chunk_size}");
            }
            if sched.get_request(1).map(|r| r.state) == Some(RequestState::Completed) {
                break;
            }
        }

        assert_eq!(
            observed_chunks, expected_chunks,
            "chunk_size={chunk_size}: expected ceil({prompt_len}/{chunk_size}) = {expected_chunks} chunks, got {observed_chunks}"
        );
        assert_eq!(
            observed_sum, prompt_len,
            "chunk_size={chunk_size}: sum of chunk lengths ({observed_sum}) must equal prompt_len ({prompt_len})"
        );

        coord.free(1).expect("free");
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
